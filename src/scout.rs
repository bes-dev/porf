//! Разведка источников: фабрика, которая сама находит ленты по теме издания,
//! проверяет каждую на живость и релевантность и подключает прошедшие в Пульс.
//!   audit -> search (агент) -> probe -> found? -> connect -> done | idle
use crate::prelude::*;
use factory::guard::{Scalar, ScalarBus};
use factory::ir::{FactoryGraph, StateKind};
use factory::router::{self, CallOptions};
use factory::runtime::{
    AgentOutcome, BoxFuture, FactoryExecutor, NodeCtx, read_stage_json, run_graph, write_stage_json,
};
use std::{collections::HashSet, path::PathBuf, sync::Arc};

#[derive(Clone, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Запускать разведку раз в неделю по расписанию.
    pub enabled: bool,
    /// Подключать прошедшие проверку источники сразу; иначе все ждут решения как кандидаты.
    pub auto_connect: bool,
    /// Сколько источников за прогон подключается само; остальные принятые становятся кандидатами.
    pub max_new: usize,
    /// Глушить источник, если за неделю он не ответил ни разу при стольких попытках.
    pub mute_after: u32,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            enabled: false,
            auto_connect: true,
            max_new: 5,
            mute_after: 40,
        }
    }
}
#[derive(Serialize, Deserialize)]
struct Candidate {
    url: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    why: String,
}
#[derive(Serialize, Deserialize)]
struct Verdict {
    url: String,
    title: String,
    accepted: bool,
    note: String,
}

pub fn graph() -> FactoryGraph {
    let code = |handler: &str, contract: &str, next: &str, writes: &[&str]| StateKind::Code {
        handler: handler.into(),
        contract: contract.into(),
        next: next.into(),
        writes: writes.iter().map(|s| (*s).into()).collect(),
    };
    FactoryGraph::new("porf-scout", "audit")
        .state(
            "audit",
            code(
                "audit",
                "Заглушить источники, которые неделю не отвечают, и собрать список уже известных",
                "search",
                &["muted", "known"],
            ),
        )
        .state(
            "search",
            StateKind::Agent {
                role: "reporter".into(),
                contract: "Найти новые ленты и запросы по теме издания, которых ещё нет в Пульсе"
                    .into(),
                tools: vec![],
                max_steps: 12,
                next: "probe".into(),
            },
        )
        .state(
            "probe",
            code(
                "probe",
                "Загрузить каждого кандидата, разобрать и проверить свежесть и попадание в темы",
                "found",
                &["accepted"],
            ),
        )
        .state(
            "found",
            StateKind::Check {
                expr: "data.accepted > 0".into(),
                on_true: "connect".into(),
                on_false: "idle".into(),
            },
        )
        .state(
            "connect",
            code(
                "connect",
                "Занести прошедшие проверку источники в реестр",
                "done",
                &["connected"],
            ),
        )
        .state("done", StateKind::Final { success: true })
        .state("idle", StateKind::Final { success: true })
}

struct Scout {
    cfg: Config,
}
impl Scout {
    fn settings(&self) -> Result<&pulse::Settings> {
        self.cfg.pulse.as_ref().context("Нет раздела pulse")
    }
    fn known(&self) -> Result<HashSet<String>> {
        Ok(pulse::lineup(&self.cfg)?
            .into_iter()
            .map(|l| l.url)
            .chain(channels::all()?.into_iter().map(|c| c.url))
            .collect())
    }
    async fn probe(&self, cl: &reqwest::Client, c: &Candidate) -> Verdict {
        let (url, kind, label) = channels::classify(&c.url);
        let line = pulse::Line {
            url: url.clone(),
            kind: kind.into(),
            label,
        };
        let checked = async {
            let items = pulse::read(cl, &line).await?;
            let month = pulse::now() - 30 * 86400;
            let fresh: Vec<_> = items.iter().filter(|i| i.at >= month).collect();
            ensure!(!fresh.is_empty(), "нет записей за 30 дней");
            let p = self.settings()?;
            let hits = fresh
                .iter()
                .filter(|i| !pulse::tags(i, p).is_empty())
                .count();
            ensure!(
                p.topics.is_empty() || hits > 0,
                "ни одна из {} свежих записей не попала в темы",
                fresh.len()
            );
            Ok(format!(
                "{} · свежих {}, по темам {hits}",
                c.why,
                fresh.len()
            ))
        }
        .await;
        let (accepted, note) = match checked {
            Ok(note) => (true, note),
            Err(e) => (false, format!("{e:#}")),
        };
        info!(
            "scout",
            "{url}: {} — {note}",
            if accepted {
                "принят"
            } else {
                "отклонён"
            }
        );
        Verdict {
            url: c.url.clone(),
            title: c.title.clone(),
            accepted,
            note,
        }
    }
}
impl FactoryExecutor for Scout {
    fn run_code<'a>(&'a self, handler: &'a str, ctx: &'a mut NodeCtx) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            match handler {
                "audit" => {
                    let limit = self.settings()?.scout.mute_after;
                    let week = Local::now().timestamp_millis() - 7 * 86_400_000;
                    let mut muted = 0;
                    for s in journal::sources(week)? {
                        if s.ok == 0 && s.total >= limit {
                            channels::put(
                                &s.url,
                                "",
                                "muted",
                                "config",
                                &format!("не ответил ни разу за {} попыток", s.total),
                            )?;
                            muted += 1;
                        }
                    }
                    let known = self.known()?;
                    ctx.bus.set_data("muted", Scalar::Int(muted));
                    ctx.bus.set_data("known", Scalar::Int(known.len() as i64));
                    write_stage_json(&ctx.out_dir(), "known.json", &known)
                }
                "probe" => {
                    let found: Vec<Candidate> = read_stage_json(
                        &ctx.dir("search").context("Нет ответа разведчика")?,
                        "candidates.json",
                    )?;
                    let known = self.known()?;
                    let cl = desk::client()?;
                    let mut verdicts = vec![];
                    for c in found.iter().take(20) {
                        if !known.contains(&channels::classify(&c.url).0) {
                            verdicts.push(self.probe(&cl, c).await);
                        }
                    }
                    let accepted = verdicts.iter().filter(|v| v.accepted).count();
                    ctx.bus.set_data("accepted", Scalar::Int(accepted as i64));
                    write_stage_json(&ctx.out_dir(), "verdicts.json", &verdicts)
                }
                "connect" => {
                    let verdicts: Vec<Verdict> = read_stage_json(
                        &ctx.dir("probe").context("Нет проверки")?,
                        "verdicts.json",
                    )?;
                    let s = &self.settings()?.scout;
                    let quota = if s.auto_connect { s.max_new } else { 0 };
                    let accepted = verdicts.iter().filter(|v| v.accepted);
                    for (n, v) in accepted.enumerate() {
                        let state = if n < quota { "active" } else { "candidate" };
                        channels::put(&v.url, &v.title, state, "agent", &v.note)?;
                    }
                    let connected = quota.min(verdicts.iter().filter(|v| v.accepted).count());
                    ctx.bus.set_data("connected", Scalar::Int(connected as i64));
                    Ok(())
                }
                _ => bail!("Неизвестный шаг разведки {handler}"),
            }
        })
    }
    fn run_agent<'a>(
        &'a self,
        role: &'a str,
        contract: &'a str,
        _tools: &'a [String],
        _max_steps: u32,
        ctx: &'a NodeCtx,
    ) -> BoxFuture<'a, Result<AgentOutcome>> {
        Box::pin(async move {
            let p = self.settings()?;
            let known: Vec<String> = read_stage_json(
                &ctx.dir("audit").context("Нет списка известных")?,
                "known.json",
            )?;
            let prompt = format!(
                r#"Ты разведчик источников издания. Задача: {contract}.
Интересы издания: {}
Темы и ключевые слова: {}
Уже подключено, не повторяй: {}
Ищи в сети, если у тебя есть поиск. Нужны машиночитаемые источники, которые обновляются не реже раза в месяц и соответствуют интересам и темам издания. Годятся:
- RSS или Atom-ленты профильных изданий, официальных институтов, регуляторов, блогов, исследовательских центров и рассылок;
- Google News: https://news.google.com/rss/search?q=ЗАПРОС
- Reddit: https://www.reddit.com/r/РАЗДЕЛ/.rss
- при уместности темы: репозитории GitHub в виде owner/repo (релизы), arXiv (https://export.arxiv.org/api/query?search_query=all:ЗАПРОС&sortBy=submittedDate&max_results=30) или Hacker News (https://hn.algolia.com/api/v1/search_by_date?tags=story&query=ЗАПРОС&numericFilters=points>20).
Каждый адрес проверят программно: мёртвые и нерелевантные отбросят, поэтому не выдумывай адреса. Предложи до {} источников, разных по типу и взгляду, первоисточники важнее пересказов.
Ответ — только JSON-массив: [{{"url":"адрес или owner/repo","title":"короткое имя","why":"что даёт изданию, до 12 слов"}}]"#,
                self.cfg.interests,
                json!(p.topics),
                json!(known),
                p.scout.max_new * 3
            );
            let (found, comp): (Vec<Candidate>, _) = router::complete_json(
                &self.cfg,
                CallOptions {
                    role,
                    system: "",
                    cwd: std::path::Path::new("var/jobs"),
                    mcp_servers: &[],
                    tool_work_dir: None,
                    timeout: Duration::from_secs(480),
                    strip_markdown_json: true,
                    cancel: Some(ctx.cancel.clone()),
                },
                &prompt,
                |kind, text| ctx.emit(kind, text),
            )
            .await
            .context("Разведчик вернул не JSON-массив")?;
            write_stage_json(&ctx.out_dir(), "candidates.json", &found)?;
            Ok(AgentOutcome {
                summary: format!("Предложено источников: {}", found.len()),
                input_tokens: comp.usage.input_tokens,
                output_tokens: comp.usage.output_tokens,
                requests: comp.usage.requests,
                cost_usd: comp.cost_usd,
            })
        })
    }
}

pub async fn run() -> Result<()> {
    let run_id = format!("scout-{}", Local::now().format("%Y%m%d-%H%M%S"));
    resume(&run_id).await
}

pub async fn resume(run_id: &str) -> Result<()> {
    let _lock = ops::lock("scout")?;
    let cfg = config()?;
    let done = run_graph(
        Arc::new(graph()),
        Arc::new(Scout { cfg }),
        run_id.to_owned(),
        "Разведка источников".into(),
        ScalarBus::default(),
        PathBuf::from("var/factory").join(run_id),
        PathBuf::from("var/porf.sqlite"),
    )
    .await?;
    ensure!(
        done.success,
        "Разведка остановилась на шаге {}",
        done.final_state
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn graph_passes_static_analysis() {
        let report = crate::factory::check::analyze(&super::graph()).unwrap();
        assert!(report.finals.contains("done") && report.finals.contains("idle"));
    }
}
