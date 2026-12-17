//! Номер как фабрика: каждый этап сборки — состояние графа с записью прогона,
//! возобновлением с места сбоя и событиями в журнале.
//!   gather -> ideas -> plan -> write -> extras -> cover -> publish -> done
use super::*;
use factory::guard::{Scalar, ScalarBus};
use factory::ir::{FactoryGraph, NodePolicy, StateKind};
use factory::runtime::{
    AgentOutcome, BoxFuture, FactoryExecutor, NodeCtx, read_stage_json, run_graph, write_stage_json,
};
use std::{path::PathBuf, sync::Arc};

const STEPS: [(&str, &str, &[&str]); 7] = [
    ("gather", "Обновить источники и научный каталог", &[]),
    (
        "ideas",
        "Провести планёрку: двадцать вопросов по четырём группам",
        &["ideas"],
    ),
    (
        "plan",
        "Разложить сюжеты по рубрикам и зафиксировать план на день",
        &["stories"],
    ),
    (
        "write",
        "По каждому сюжету провести расследование, написать и проверить статью",
        &[],
    ),
    (
        "extras",
        "Добавить очерки по инициативе редактора и разбор по лайкам",
        &[],
    ),
    (
        "cover",
        "Общая вычитка: название, письмо редактора, заголовки и лиды",
        &[],
    ),
    (
        "publish",
        "Проверить цитаты и ссылки, записать номер и индекс одной транзакцией",
        &[],
    ),
];
pub fn graph() -> FactoryGraph {
    let mut g = FactoryGraph::new("porf-edition", STEPS[0].0).version(2);
    for (i, (name, contract, writes)) in STEPS.iter().enumerate() {
        g = g.state(
            *name,
            StateKind::Code {
                handler: (*name).into(),
                contract: (*contract).into(),
                next: STEPS.get(i + 1).map_or("done", |s| s.0).into(),
                writes: writes.iter().map(|w| (*w).into()).collect(),
            },
        );
    }
    g.state("done", StateKind::Final { success: true })
        .policy(
            "write",
            NodePolicy {
                required_files: vec!["articles.json".into()],
                ..Default::default()
            },
        )
        .policy(
            "cover",
            NodePolicy {
                required_files: vec!["issue.json".into()],
                ..Default::default()
            },
        )
}

struct Edition {
    cfg: Config,
    date: String,
}
impl Edition {
    /// Планёрка и план фиксируются на день сборки, поэтому повторный вызов модель не тревожит.
    async fn board(&self) -> Result<Option<ideas::Board>> {
        Ok(if self.cfg.editorial_initiative {
            Some(ideas::board(&self.cfg, &self.date).await?)
        } else {
            None
        })
    }
    async fn plan(&self) -> Result<(Plan, BTreeMap<String, Source>)> {
        checkpoint(&self.cfg, &self.date, self.board().await?.as_ref()).await
    }
    async fn write(&self) -> Result<Vec<Article>> {
        let (p, available) = self.plan().await?;
        let planned = p.stories.len();
        let cl = client()?;
        let mut jobs = tokio::task::JoinSet::new();
        let permits = Arc::new(tokio::sync::Semaphore::new(3));
        for (index, b) in p.stories.into_iter().enumerate() {
            info!("desk", "{} · {}", index + 1, b.angle);
            let mut docs = Vec::new();
            for id in &b.ids {
                let mut s = available
                    .get(id)
                    .with_context(|| format!("Источник '{id}' отсутствует в подборке"))?
                    .clone();
                if !s.url.starts_with("https://doi.org/") && s.text.chars().count() < 4001 {
                    match page(&cl, s.clone()).await {
                        Ok(full) => s = full,
                        Err(e) => warn!("desk", "{e}"),
                    }
                }
                ensure!(
                    s.text.chars().count() >= 200,
                    "Недостаточно текста по адресу {}",
                    s.url
                );
                docs.push(s)
            }
            let c = self.cfg.clone();
            let date = self.date.clone();
            let parent_id = format!("issue-{date}");
            let permits = permits.clone();
            jobs.spawn(journal::carry(async move {
                let _token = permits.acquire().await?;
                let brief = story_brief(&c, &b.section);
                let min_sources = c
                    .section_rules
                    .get(&b.section)
                    .and_then(|r| r.min_sources)
                    .unwrap_or(1)
                    .max(1);
                let child_id = format!("issue-{date}-story{index}");
                let res = newsroom::article_for_issue(
                    &c,
                    newsroom::Assignment {
                        run_id: child_id.clone(),
                        topic: &b.angle,
                        thread: &b.thread,
                        section: &b.section,
                        brief: &brief,
                        words: story_words(&c, &b.section, index),
                        date: &date,
                        docs: &docs,
                        min_sources,
                    },
                )
                .await;
                if let Ok(d) = db() {
                    let _ = factory::runtime::set_parent(&d, &child_id, &parent_id);
                    let _ = factory::runtime::rollup_children(&d, &parent_id);
                }
                let res = res?;
                if res.is_none() {
                    warn!(
                        "desk",
                        "Сюжет «{}» отклонён проверкой и не пойдёт в номер", b.angle
                    );
                }
                Ok::<_, anyhow::Error>((index, res))
            }));
        }
        let mut articles = BTreeMap::new();
        let mut failures: Vec<String> = Vec::new();
        let mut first_err = None;
        while let Some(done) = jobs.join_next().await {
            match done? {
                Ok((i, Some(a))) => {
                    articles.insert(i, a);
                }
                Ok((_, None)) => {}
                Err(e) => {
                    warn!("desk", "{e:#}");
                    failures.push(e.to_string());
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        let min_required = (planned.max(1)).div_ceil(2);
        if planned > 1 && articles.len() >= min_required {
            if !failures.is_empty() {
                let summary = format!(
                    "Выпуск {}: готово {}/{} материалов; сбоев: {} ({})",
                    self.date,
                    articles.len(),
                    planned,
                    failures.len(),
                    cut(&failures.join("; "), 180)
                );
                warn!("desk", "{summary}");
                ops::alert(
                    &self.cfg,
                    &format!("edition-degraded:{}", self.date),
                    "Частичная сборка выпуска",
                    &summary,
                )
                .await;
            }
            return Ok(articles.into_values().collect());
        }
        match first_err {
            Some(e) => Err(e),
            None => {
                ensure!(!articles.is_empty(), "Ни один сюжет не прошёл проверку");
                Ok(articles.into_values().collect())
            }
        }
    }
}
type Extras = (Vec<Article>, Vec<String>);
fn made<T: serde::de::DeserializeOwned>(ctx: &NodeCtx, step: &str, file: &str) -> Result<T> {
    read_stage_json(
        &ctx.dir(step).with_context(|| format!("Нет шага {step}"))?,
        file,
    )
}
impl FactoryExecutor for Edition {
    fn run_code<'a>(&'a self, handler: &'a str, ctx: &'a mut NodeCtx) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            let (c, date) = (&self.cfg, &self.date);
            match handler {
                "gather" => scout(c).await,
                "ideas" => {
                    let asked = self.board().await?.map_or(0, |b| b.record().len());
                    ctx.bus.set_data("ideas", Scalar::Int(asked as i64));
                    Ok(())
                }
                "plan" => {
                    let stories = self.plan().await?.0.stories.len();
                    ctx.bus.set_data("stories", Scalar::Int(stories as i64));
                    Ok(())
                }
                "write" => write_stage_json(&ctx.out_dir(), "articles.json", &self.write().await?),
                "extras" => {
                    let mut articles: Vec<Article> = made(ctx, "write", "articles.json")?;
                    if let Some(b) = self.board().await? {
                        articles.extend(ideas::write(c, date, &b).await?);
                    }
                    let mut requests = vec![];
                    match from_likes(c, date, &articles).await {
                        Ok(Some((article, ids))) => {
                            articles.push(article);
                            requests = ids;
                        }
                        Ok(None) => (),
                        Err(e) => ops::event("likes", &e.to_string())?,
                    }
                    write_stage_json(&ctx.out_dir(), "extras.json", &(articles, requests))
                }
                "cover" => {
                    let (articles, _): Extras = made(ctx, "extras", "extras.json")?;
                    let p = self.plan().await?.0;
                    let mut edition = Issue {
                        title: p.title,
                        ideas: self
                            .board()
                            .await?
                            .as_ref()
                            .map(ideas::Board::record)
                            .unwrap_or_default(),
                        date: date.clone(),
                        letter: p.letter,
                        articles,
                    };
                    if !c.sections.is_empty() {
                        voice::finish(c, &mut edition).await?;
                    }
                    write_stage_json(&ctx.out_dir(), "issue.json", &edition)
                }
                "publish" => {
                    let edition: Issue = made(ctx, "cover", "issue.json")?;
                    let (_, requests): Extras = made(ctx, "extras", "extras.json")?;
                    publish(&edition, &requests)?;
                    let num = db()?
                        .query_row("SELECT max(num) FROM issues", [], |r| r.get::<_, i64>(0))
                        .unwrap_or(1);
                    if let Ok(sent) = delivery::send_email_issue(c, num, &edition).await
                        && sent > 0
                    {
                        info!("email", "Выпуск №{num:03} отправлен {sent} подписчикам");
                    }
                    ops::export(&edition)
                }
                _ => bail!("Неизвестный шаг номера {handler}"),
            }
        })
    }
    fn run_agent<'a>(
        &'a self,
        _role: &'a str,
        _contract: &'a str,
        _tools: &'a [String],
        _max_steps: u32,
        ctx: &'a NodeCtx,
    ) -> BoxFuture<'a, Result<AgentOutcome>> {
        Box::pin(async move {
            bail!("В графе номера нет агентного шага {}", ctx.state)
        })
    }
}

pub(super) async fn run(cfg: Config, date: &str) -> Result<()> {
    let run_id = format!("issue-{date}");
    let done = run_graph(
        Arc::new(graph()),
        Arc::new(Edition {
            cfg,
            date: date.to_owned(),
        }),
        run_id.clone(),
        format!("Номер {date}"),
        ScalarBus::default(),
        PathBuf::from("var/factory").join(&run_id),
        PathBuf::from("var/porf.sqlite"),
    )
    .await?;
    ensure!(
        done.success,
        "Номер остановился на шаге {}",
        done.final_state
    );
    info!("desk", "Выпуск готов");
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn graph_passes_static_analysis() {
        let report = crate::factory::check::analyze(&super::graph()).unwrap();
        assert!(report.finals.contains("done") && report.reachable.contains("publish"));
    }
}
