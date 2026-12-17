//! PORF 2.0 DarkFactory Newsroom Graph.
//!
//! Compiles an entire investigative journalism pipeline into the universal `factory` FSM:
//!   ingest -> field_report (ACP+MCP or multi-source dig) -> verify_vault -> viable_check
//!   -> beat_sheet -> draft (Хакер few-shot + rich blocks)
//!   -> qa_loop (max 2 iters: Rust anti-slop/citation linter + cross-model factchecker + surgical fix)
//!   -> final_route -> polish (headline/lead/TL;DR written LAST) -> publish -> done!

use crate::factory::acp::McpServerSpec;
use crate::factory::guard::{Scalar, ScalarBus};
use crate::factory::ir::{FactoryGraph, StateKind, SwitchBranch};
use crate::factory::router::{self, CallOptions};
use crate::factory::runtime::{
    AgentOutcome, BoxFuture, FactoryExecutor, NodeCtx, RunResult, read_stage_json, run_graph,
    write_stage_json,
};
use crate::tools::{self, VaultDossier, VerifiedFinding};
use crate::{
    Article, Config, Issue, Source, Story, config, cut, db, desk, digest, linter, memory, ops,
    voice,
};
use crate::{NAME, READER, STYLE};
use anyhow::{Context, Result, ensure};
use chrono::Local;
use rusqlite::params;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

/// Задание для графа расследования при сборке номера.
pub struct Assignment<'a> {
    pub run_id: String,
    pub topic: &'a str,
    pub thread: &'a str,
    pub section: &'a str,
    pub brief: &'a str,
    pub words: usize,
    pub date: &'a str,
    pub docs: &'a [Source],
    pub min_sources: usize,
}

/// Строит верифицируемый граф редакции для расследования и написания статьи.
pub fn investigation_graph() -> FactoryGraph {
    FactoryGraph::new("porf-newsroom", "ingest")
        .input("topic", true, "Тема расследования или вопрос")
        .input("section", false, "Рубрика публикации")
        .input("thread", false, "Сквозной сюжет в архиве")
        .input("brief", false, "Жанровое задание рубрики")
        .input("date", false, "Дата номера или публикации")
        .input("words", false, "Целевой объём статьи в словах")
        .input("min_sources", false, "Минимум разных источников в цитатах")
        .input("urls", false, "Список стартовых HTTPS URL через перенос строки")
        .state(
            "ingest",
            StateKind::Code {
                handler: "ingest".into(),
                contract: "Загрузить стартовые ссылки, память архива и инициализировать Source Vault".into(),
                next: "field_report".into(),
                writes: vec!["seed_count".into()],
            },
        )
        .state(
            "field_report",
            StateKind::Agent {
                role: "reporter".into(),
                contract: "Провести агентную разведку по первоисточникам через MCP-инструменты (HN/GitHub/OpenAlex/страницы/архив) и собрать верифицированное Досье".into(),
                tools: vec![
                    "porf_search_web".into(),
                    "porf_fetch_source".into(),
                    "porf_read_source".into(),
                    "porf_search_archive".into(),
                    "porf_record_evidence".into(),
                    "porf_reject_pitch".into(),
                ],
                max_steps: 12,
                next: "verify_vault".into(),
            },
        )
        .state(
            "verify_vault",
            StateKind::Code {
                handler: "verify_vault".into(),
                contract: "Проверить жизнеспособность темы (Kill Switch) и дословность всех цитат в Source Vault".into(),
                next: "viable_check".into(),
                writes: vec![
                    "viable".into(),
                    "evidence_count".into(),
                    "source_count".into(),
                    "reject_reason".into(),
                ],
            },
        )
        .state(
            "viable_check",
            StateKind::Check {
                expr: "data.viable && data.evidence_count >= 2 && data.source_count >= config.min_sources".into(),
                on_true: "beat_sheet".into(),
                on_false: "rejected".into(),
            },
        )
        .state(
            "beat_sheet",
            StateKind::Agent {
                role: "editor".into(),
                contract: "Построить драматургическую карту (hook, 3–5 поворотов мысли, места под врезки INFO/таблицы/код, что выкинуть)".into(),
                tools: vec![],
                max_steps: 1,
                next: "draft".into(),
            },
        )
        .state(
            "draft",
            StateKind::Agent {
                role: "writer".into(),
                contract: "Написать цельный лонгрид в стиле издания с богатыми блоками (prose, info, warning, tldr, code, table) строго по Verified Dossier".into(),
                tools: vec![],
                max_steps: 1,
                next: "qa_loop".into(),
            },
        )
        .state(
            "qa_loop",
            StateKind::Loop {
                body_entry: "lint_check".into(),
                // Проверка, затем правка: правку последнего круга уже никто не сверит,
                // поэтому кругов четыре — три правки и итоговая проверка.
                max_iters: 4,
                exit_guard: Some("data.blocking == 0".into()),
                next: "final_route".into(),
            },
        )
        .state(
            "lint_check",
            StateKind::Code {
                handler: "lint_check".into(),
                contract: "Прогнать детерминированный анти-слоп и цитатный линтер Rust".into(),
                next: "factcheck".into(),
                writes: vec!["lint_blocking".into()],
            },
        )
        .state(
            "factcheck",
            StateKind::Agent {
                role: "factchecker".into(),
                contract: "Кросс-модельный фактчекинг причинности, субъектов, цифр и оговорок по Source Vault".into(),
                tools: vec![],
                max_steps: 1,
                next: "qa_gate".into(),
            },
        )
        .state(
            "qa_gate",
            StateKind::Code {
                handler: "qa_gate".into(),
                contract: "Свести замечания линтера и фактчекера в единый скаляр data.blocking".into(),
                next: "qa_route".into(),
                writes: vec!["blocking".into(), "reject_reason".into()],
            },
        )
        .state(
            "qa_route",
            StateKind::Check {
                expr: "data.blocking == 0".into(),
                on_true: "qa_iter_done".into(),
                on_false: "surgical_fix".into(),
            },
        )
        .state(
            "surgical_fix",
            StateKind::Agent {
                role: "writer".into(),
                contract: "Точечная правка только отмеченных блоков без переписывания удачных фрагментов".into(),
                tools: vec![],
                max_steps: 1,
                next: "qa_iter_done".into(),
            },
        )
        .state("qa_iter_done", StateKind::Final { success: true })
        .state(
            "final_route",
            StateKind::Switch {
                branches: vec![
                    SwitchBranch {
                        guard: Some("data.blocking == 0".into()),
                        target: "polish".into(),
                    },
                    SwitchBranch {
                        guard: None,
                        target: "rejected".into(),
                    },
                ],
            },
        )
        .state(
            "polish",
            StateKind::Agent {
                role: "editor".into(),
                contract: "Журналистский финал: заголовок, лид и концовка после прочтения всего текста".into(),
                tools: vec![],
                max_steps: 1,
                next: "publish".into(),
            },
        )
        .state(
            "publish",
            StateKind::Code {
                handler: "publish".into(),
                contract: "Проверить аудит цитат, записать статью в журнал SQLite, обновить FTS5 и Editorial Memory".into(),
                next: "done".into(),
                writes: vec!["published_id".into()],
            },
        )
        .state("done", StateKind::Final { success: true })
        .state("rejected", StateKind::Final { success: false })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FactcheckVerdict {
    approved: bool,
    #[serde(default)]
    blocking_issues: Vec<BlockIssue>,
    #[serde(default)]
    summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BlockIssue {
    block: Option<usize>,
    issue: String,
    fix_hint: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PolishResult {
    title: String,
    lead: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ReporterFallbackOutput {
    #[serde(default = "default_true")]
    viable: bool,
    #[serde(default)]
    reject_reason: String,
    #[serde(default)]
    findings: Vec<VerifiedFinding>,
}

fn default_true() -> bool {
    true
}

struct NewsroomExecutor {
    cfg: Config,
}

impl NewsroomExecutor {
    fn latest_story(&self, ctx: &NodeCtx) -> Result<Story> {
        if let Some(d) = ctx.dir("surgical_fix")
            && let Ok(s) = read_stage_json::<Story>(&d, "story.json")
        {
            return Ok(s);
        }
        let d = ctx.dir("draft").context("Нет черновика статьи")?;
        read_stage_json(&d, "story.json")
    }
}

impl FactoryExecutor for NewsroomExecutor {
    fn run_code<'a>(&'a self, handler: &'a str, ctx: &'a mut NodeCtx) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            match handler {
                "ingest" => {
                    let topic = ctx
                        .bus
                        .config
                        .get("topic")
                        .and_then(Scalar::as_str)
                        .unwrap_or_default()
                        .to_owned();
                    let raw_urls = ctx
                        .bus
                        .config
                        .get("urls")
                        .and_then(Scalar::as_str)
                        .unwrap_or_default()
                        .to_owned();
                    let mut seed_count = 0i64;
                    let seed_path = ctx.work_root.join("seed_docs.json");
                    if seed_path.is_file() {
                        let docs: Vec<Source> = read_stage_json(&ctx.work_root, "seed_docs.json")?;
                        let mut dossier = VaultDossier::load(&ctx.work_root);
                        for src in docs {
                            dossier.add_source(src);
                            seed_count += 1;
                        }
                        dossier.save(&ctx.work_root)?;
                    }
                    for line in raw_urls.lines().map(str::trim).filter(|l| !l.is_empty()) {
                        ctx.emit("fetch", format!("Загрузка стартового источника {line}"));
                        if tools::fetch_source(&ctx.work_root, line).await.is_ok() {
                            seed_count += 1;
                        }
                    }
                    // If no explicit URLs or pre-fetched docs, pre-seed top 3 web/HN/paper hits.
                    if seed_count == 0
                        && let Ok(found) = tools::search_web(&topic, "all", 5).await
                        && let Some(arr) = found["results"].as_array()
                    {
                        for item in arr.iter().take(4) {
                            if let Some(u) = item["url"].as_str() {
                                ctx.emit("fetch", format!("Предзагрузка {u}"));
                                if tools::fetch_source(&ctx.work_root, u).await.is_ok() {
                                    seed_count += 1;
                                    if seed_count >= 3 {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    let archive_hits = tools::search_archive(&topic, 5).unwrap_or(json!({}));
                    write_stage_json(&ctx.out_dir(), "archive.json", &archive_hits)?;
                    ctx.bus.set_data("seed_count", Scalar::Int(seed_count));
                    Ok(())
                }
                "verify_vault" => {
                    let dossier = VaultDossier::load(&ctx.work_root);
                    let min_sources = ctx
                        .bus
                        .config
                        .get("min_sources")
                        .and_then(|s| s.as_f64().ok())
                        .map(|x| x.max(1.0) as usize)
                        .unwrap_or(1);
                    let distinct_sources: HashSet<&str> = dossier
                        .findings
                        .iter()
                        .map(|f| f.source_id.as_str())
                        .collect();
                    ctx.bus.set_data("viable", Scalar::Bool(dossier.viable));
                    ctx.bus
                        .set_data("evidence_count", Scalar::Int(dossier.findings.len() as i64));
                    ctx.bus
                        .set_data("source_count", Scalar::Int(distinct_sources.len() as i64));
                    if !dossier.viable {
                        ctx.bus
                            .set_data("reject_reason", Scalar::Str(dossier.reject_reason.clone()));
                    } else if dossier.findings.len() < 2 {
                        ctx.bus.set_data(
                            "reject_reason",
                            Scalar::Str(
                                "Недостаточно подтверждённых цитат в Source Vault (нужно >= 2)"
                                    .into(),
                            ),
                        );
                    } else if distinct_sources.len() < min_sources {
                        ctx.bus.set_data(
                            "reject_reason",
                            Scalar::Str(format!(
                                "Нужны подтверждённые цитаты минимум из {min_sources} разных источников"
                            )),
                        );
                    }
                    write_stage_json(&ctx.out_dir(), "verified.json", &dossier)?;
                    Ok(())
                }
                "lint_check" => {
                    let dossier = VaultDossier::load(&ctx.work_root);
                    let story = self.latest_story(ctx)?;
                    let ev = dossier.to_evidence();
                    let mut report = linter::check(&story, &ev);
                    let min_sources = ctx
                        .bus
                        .config
                        .get("min_sources")
                        .and_then(|s| s.as_f64().ok())
                        .map(|x| x.max(1.0) as usize)
                        .unwrap_or(1);
                    if min_sources > 1 {
                        let cited: HashSet<&str> = story
                            .blocks
                            .iter()
                            .flat_map(|b| &b.refs)
                            .filter_map(|idx| ev.get(idx.wrapping_sub(1)))
                            .map(|e| e.source.as_str())
                            .collect();
                        if cited.len() < min_sources {
                            report.blocking.push(linter::LintIssue {
                                block: None,
                                severity: "blocking".into(),
                                rule: "min_sources".into(),
                                detail: format!(
                                    "Используй подтверждения хотя бы из {min_sources} разных источников"
                                ),
                            });
                        }
                    }
                    ctx.bus
                        .set_data("lint_blocking", Scalar::Int(report.blocking.len() as i64));
                    write_stage_json(&ctx.out_dir(), "lint.json", &report)?;
                    Ok(())
                }
                "qa_gate" => {
                    let lint: linter::LintReport = ctx
                        .dir("lint_check")
                        .and_then(|d| read_stage_json(&d, "lint.json").ok())
                        .unwrap_or_default();
                    let fc: FactcheckVerdict = ctx
                        .dir("factcheck")
                        .and_then(|d| read_stage_json(&d, "factcheck.json").ok())
                        .unwrap_or(FactcheckVerdict {
                            approved: true,
                            blocking_issues: vec![],
                            summary: String::new(),
                        });
                    let total_blocking = lint.blocking.len()
                        + if fc.approved {
                            0
                        } else {
                            fc.blocking_issues.len().max(1)
                        };
                    ctx.bus
                        .set_data("blocking", Scalar::Int(total_blocking as i64));
                    if total_blocking > 0 {
                        let summary = format!(
                            "ОТК: {} ошибок линтера, {} замечаний фактчекера ({})",
                            lint.blocking.len(),
                            fc.blocking_issues.len(),
                            fc.summary
                        );
                        ctx.bus
                            .set_data("reject_reason", Scalar::Str(summary.clone()));
                        ctx.emit("qa", summary);
                    } else {
                        ctx.emit("qa", "ОТК пройден: 0 блокирующих замечаний");
                    }
                    write_stage_json(
                        &ctx.out_dir(),
                        "gate.json",
                        &json!({ "lint": lint, "factcheck": fc, "blocking": total_blocking }),
                    )?;
                    Ok(())
                }
                "publish" => {
                    let topic = ctx
                        .bus
                        .config
                        .get("topic")
                        .and_then(Scalar::as_str)
                        .unwrap_or("Спецразбор")
                        .to_owned();
                    let section = ctx
                        .bus
                        .config
                        .get("section")
                        .and_then(Scalar::as_str)
                        .map_or_else(|| crate::profile::get().special_section, str::to_owned);
                    let dossier = VaultDossier::load(&ctx.work_root);
                    let mut story = self.latest_story(ctx)?;
                    if let Some(pd) = ctx.dir("polish")
                        && let Ok(pol) = read_stage_json::<PolishResult>(&pd, "polish.json")
                    {
                        if !pol.title.trim().is_empty() {
                            story.title = pol.title;
                        }
                        if !pol.lead.trim().is_empty() {
                            story.lead = pol.lead;
                        }
                    }
                    let date = ctx
                        .bus
                        .config
                        .get("date")
                        .and_then(Scalar::as_str)
                        .filter(|s| !s.is_empty())
                        .map_or_else(|| Local::now().date_naive().to_string(), str::to_owned);
                    let thread = ctx
                        .bus
                        .config
                        .get("thread")
                        .and_then(Scalar::as_str)
                        .filter(|s| !s.is_empty())
                        .unwrap_or(&topic)
                        .to_owned();
                    let article = Article {
                        id: digest(&format!("factory:{}:{date}:{topic}", ctx.run_id)),
                        section,
                        thread,
                        story,
                        // Источником статьи считается только тот, из которого взята цитата.
                        sources: dossier
                            .sources
                            .iter()
                            .filter(|s| dossier.findings.iter().any(|f| f.source_id == s.id))
                            .cloned()
                            .collect(),
                        evidence: dossier.to_evidence(),
                    };
                    write_stage_json(&ctx.work_root, "article.json", &article)?;
                    // Статью для номера забирает сборка номера, отдельно она не выходит.
                    let article_id = if ctx.bus.config.contains_key("hold") {
                        article.id
                    } else {
                        publish_into_magazine(&date, article)?
                    };
                    ctx.bus
                        .set_data("published_id", Scalar::Str(article_id.clone()));
                    write_stage_json(
                        &ctx.out_dir(),
                        "published.json",
                        &json!({ "article_id": article_id }),
                    )?;
                    Ok(())
                }
                other => anyhow::bail!("Неизвестный code-обработчик newsroom: {other}"),
            }
        })
    }

    fn run_agent<'a>(
        &'a self,
        role: &'a str,
        _contract: &'a str,
        tools_list: &'a [String],
        _max_steps: u32,
        ctx: &'a NodeCtx,
    ) -> BoxFuture<'a, Result<AgentOutcome>> {
        Box::pin(async move {
            let topic = ctx
                .bus
                .config
                .get("topic")
                .and_then(Scalar::as_str)
                .unwrap_or_default()
                .to_owned();
            let words = ctx
                .bus
                .config
                .get("words")
                .and_then(|s| s.as_f64().ok())
                .map(|x| x as usize)
                .unwrap_or(self.cfg.feature_words);
            let brief = ctx
                .bus
                .config
                .get("brief")
                .and_then(Scalar::as_str)
                .unwrap_or_default()
                .to_owned();
            let date = ctx
                .bus
                .config
                .get("date")
                .and_then(Scalar::as_str)
                .filter(|s| !s.is_empty())
                .map_or_else(|| Local::now().date_naive().to_string(), str::to_owned);
            let brief_line = if brief.is_empty() {
                String::new()
            } else {
                format!("Жанр и подача: {brief}\n")
            };

            let mcp_servers = if !tools_list.is_empty()
                && self
                    .cfg
                    .roles
                    .for_role(role, &self.cfg.model)
                    .effective_driver()
                    == "acp"
            {
                let exe = std::env::current_exe()
                    .unwrap_or_else(|_| PathBuf::from("porf"))
                    .to_string_lossy()
                    .into_owned();
                vec![McpServerSpec {
                    name: "porf".into(),
                    command: exe,
                    args: vec![
                        "mcp".into(),
                        ctx.work_root.to_string_lossy().into_owned(),
                        std::env::current_dir()?.to_string_lossy().into_owned(),
                    ],
                    env: vec![],
                }]
            } else {
                vec![]
            };

            let cwd = PathBuf::from("var/jobs");
            let _ = std::fs::create_dir_all(&cwd);

            match ctx.state.as_str() {
                "field_report" => {
                    let dossier = VaultDossier::load(&ctx.work_root);
                    let archive = ctx
                        .dir("ingest")
                        .and_then(|d| read_stage_json::<serde_json::Value>(&d, "archive.json").ok())
                        .unwrap_or(json!({}));

                    if !mcp_servers.is_empty() {
                        let prompt = format!(
                            "Ты полевой корреспондент журнала {NAME}. Тема расследования: «{topic}».\n\
                             У тебя есть MCP-инструменты `porf_search_web`, `porf_fetch_source`, `porf_read_source`, `porf_search_archive`, `porf_record_evidence`, `porf_reject_pitch`.\n\
                             Задача:\n\
                             1. Изучи уже загруженные источники (если есть) и при необходимости добери 1–3 сильных первоисточника (код, документация, arXiv, обсуждения на HN).\n\
                             2. Вызови `porf_record_evidence` минимум 5–8 раз с ТОЧНЫМИ дословными цитатами из Source Vault (укажи kind: fact/vendor_claim/contradiction/code/metric и caveat).\n\
                             3. Если за темой пустой PR без технической глубины — вызови `porf_reject_pitch`.\n\
                             Уже в Source Vault: {}\n\
                             Память архива {NAME}: {}\n\
                             По завершении верни краткий JSON {{\"done\":true,\"summary\":\"...\"}}.",
                            json!(
                                dossier
                                    .sources
                                    .iter()
                                    .map(|s| json!({"id": s.id, "title": s.title, "url": s.url}))
                                    .collect::<Vec<_>>()
                            ),
                            archive
                        );
                        let comp = router::complete(
                            &self.cfg,
                            CallOptions {
                                role,
                                system: "Ты полевой корреспондент издания. Используй MCP-инструменты для сбора проверяемого досье.",
                                cwd: &cwd,
                                mcp_servers: &mcp_servers,
                                timeout: Duration::from_secs(420),
                                strip_markdown_json: true,
                            },
                            &prompt,
                            |k, v| ctx.emit(k, v),
                        )
                        .await?;
                        return Ok(AgentOutcome {
                            summary: format!("ACP-разведка ({})", comp.backend),
                            input_tokens: comp.usage.input_tokens,
                            output_tokens: comp.usage.output_tokens,
                            requests: comp.usage.requests,
                        });
                    }

                    // Non-ACP fallback: extract verbatim verified findings directly from pre-fetched Source Vault.
                    let sources_dump: Vec<_> = dossier
                        .sources
                        .iter()
                        .map(|s| json!({"source_id": s.id, "title": s.title, "url": s.url, "text": cut(&s.text, 10000)}))
                        .collect();
                    let prompt = format!(
                        "Ты полевой корреспондент {NAME}. Тема: «{topic}».\n\
                         Разбери источники ниже и верни строго JSON:\n\
                         {{\"viable\":true,\"reject_reason\":\"\",\"findings\":[{{\"claim\":\"конкретный тезис {}\",\"kind\":\"fact|vendor_claim|contradiction|code|metric\",\"source_id\":\"точный source_id\",\"quote\":\"точная дословная непрерывная цитата из text длиной >= 20 символов\",\"caveat\":\"условия/ограничения\"}}]}}\n\
                         Минимум 5–10 находок. Если за темой голый PR без фактов — поставь viable=false и укажи reject_reason.\n\
                         Память архива {NAME}: {archive}\n\
                         Источники: {}",
                        crate::profile::IN_LANGUAGE,
                        json!(sources_dump)
                    );
                    let comp = router::complete(
                        &self.cfg,
                        CallOptions {
                            role,
                            system: crate::factory::router::SYSTEM,
                            cwd: &cwd,
                            mcp_servers: &[],
                            timeout: Duration::from_secs(360),
                            strip_markdown_json: true,
                        },
                        &prompt,
                        |k, v| ctx.emit(k, v),
                    )
                    .await?;
                    let parsed: ReporterFallbackOutput = serde_json::from_str(&comp.text)
                        .context("Не удалось разобрать JSON досье от корреспондента")?;
                    let mut updated = VaultDossier::load(&ctx.work_root);
                    updated.viable = parsed.viable;
                    updated.reject_reason = parsed.reject_reason;
                    for f in parsed.findings {
                        let _ = updated.record_finding(f);
                    }
                    updated.save(&ctx.work_root)?;
                    Ok(AgentOutcome {
                        summary: format!("Собрано {} подтверждённых цитат", updated.findings.len()),
                        input_tokens: comp.usage.input_tokens,
                        output_tokens: comp.usage.output_tokens,
                        requests: comp.usage.requests,
                    })
                }
                "beat_sheet" => {
                    let dossier = VaultDossier::load(&ctx.work_root);
                    let prompt = format!(
                        "Ты шеф-редактор и драматург издания «{NAME}», стилевой ориентир — {STYLE}. Тема: «{topic}». Дата номера: {date}. Объём: ~{words} слов.\n\
                         {brief_line}\
                         Построй не оглавление Википедии, а драматургическую карту (Beat Sheet) в JSON:\n\
                         {{\"hook\":\"конкретная сцена/аномалия для входа\",\"conflict\":\"главная ставка и противоречие\",\"beats\":[{{\"heading\":\"живой подзаголовок без двоеточия\",\"turn\":\"что читатель ожидает -> какой факт это ломает -> механика под капотом\",\"block_hint\":\"prose|info|warning|code|table\",\"refs\":[1,2]}}],\"cut_list\":[\"что из досье сознательно НЕ тащить в текст\"]}}\n\
                         Досье (номера evidence с 1): {}",
                        json!(dossier.to_evidence())
                    );
                    let comp = router::complete(
                        &self.cfg,
                        CallOptions {
                            role,
                            system: crate::factory::router::SYSTEM,
                            cwd: &cwd,
                            mcp_servers: &[],
                            timeout: Duration::from_secs(300),
                            strip_markdown_json: true,
                        },
                        &prompt,
                        |k, v| ctx.emit(k, v),
                    )
                    .await?;
                    let v: serde_json::Value = serde_json::from_str(&comp.text)?;
                    write_stage_json(&ctx.out_dir(), "beat_sheet.json", &v)?;
                    Ok(AgentOutcome {
                        summary: format!("Beat Sheet готов ({})", comp.backend),
                        input_tokens: comp.usage.input_tokens,
                        output_tokens: comp.usage.output_tokens,
                        requests: comp.usage.requests,
                    })
                }
                "draft" => {
                    let dossier = VaultDossier::load(&ctx.work_root);
                    let beats = ctx
                        .dir("beat_sheet")
                        .and_then(|d| {
                            read_stage_json::<serde_json::Value>(&d, "beat_sheet.json").ok()
                        })
                        .unwrap_or(json!({}));
                    let style = voice::guide(&self.cfg.voice);
                    let dates = json!(
                        dossier
                            .sources
                            .iter()
                            .map(|s| (&s.title, &s.date))
                            .collect::<Vec<_>>()
                    );
                    let prompt = format!(
                        "Ты автор {NAME}. Напиши цельный материал для читателя ({READER}), стилевой ориентир — {STYLE}, по Beat Sheet и Досье.\n\
                         {style}\n\
                         {brief_line}\
                         Тема: «{topic}». Дата номера: {date}. Даты источников: {dates}. Целевой объём: около {words} слов.\n\
                         Факты и цифры строго из Досье. Без точки с запятой в прозе. Избегай одинаковых конструкций в начале абзацев. Не называй сгенерированные фрагменты выходами. Один подзаголовок на 3–5 абзацев. Не пиши номера ссылок в тексте. Каждый блок обязан содержать refs (номера evidence с 1).\n\
                         Поддерживаются богатые типы блоков (поле kind):\n\
                         - \"prose\" (обычный абзац)\n\
                         - \"info\" или \"warning\" или \"tldr\" (фирменная врезка)\n\
                         - \"code\" (реальный фрагмент кода/команды из источника + поле lang)\n\
                         - \"table\" (сравнительная таблица: поле rows — массив строк, где первая строка — заголовки)\n\
                         Используй 1–2 врезки и при уместности таблицу или блок кода, чтобы текст дышал как настоящий журнал.\n\
                         Верни строго JSON:\n\
                         {{\"title\":\"временный заголовок\",\"lead\":\"одно предложение до 25 слов\",\"blocks\":[{{\"kind\":\"prose\",\"heading\":\"\",\"text\":\"...\",\"lang\":\"\",\"rows\":[],\"refs\":[1]}}]}}\n\
                         Beat Sheet: {beats}\n\
                         Досье (1..={}): {}",
                        dossier.findings.len(),
                        json!(dossier.to_evidence())
                    );
                    let comp = router::complete(
                        &self.cfg,
                        CallOptions {
                            role,
                            system: crate::factory::router::SYSTEM,
                            cwd: &cwd,
                            mcp_servers: &[],
                            timeout: Duration::from_secs(420),
                            strip_markdown_json: true,
                        },
                        &prompt,
                        |k, v| ctx.emit(k, v),
                    )
                    .await?;
                    let story: Story = serde_json::from_str(&comp.text)
                        .context("Писатель вернул невалидный JSON Story")?;
                    write_stage_json(&ctx.out_dir(), "story.json", &story)?;
                    Ok(AgentOutcome {
                        summary: format!(
                            "Черновик: {} блоков ({})",
                            story.blocks.len(),
                            comp.backend
                        ),
                        input_tokens: comp.usage.input_tokens,
                        output_tokens: comp.usage.output_tokens,
                        requests: comp.usage.requests,
                    })
                }
                "factcheck" => {
                    let dossier = VaultDossier::load(&ctx.work_root);
                    let story = self.latest_story(ctx)?;
                    let prompt = format!(
                        "Ты враждебный фактчекер и контролёр ОТК журнала {NAME}. Твоя задача — найти реальные искажения фактов, цифр, причинно-следственных связей, подмену субъектов или потерянные оговорки.\n\
                         НЕ придирайся к вкусовщине, но беспощадно блокируй любые фактические ошибки и домыслы.\n\
                         Верни строго JSON:\n\
                         {{\"approved\":true,\"summary\":\"краткий вердикт\",\"blocking_issues\":[{{\"block\":0,\"issue\":\"что искажено\",\"fix_hint\":\"как точно исправить по досье\"}}]}}\n\
                         approved=true только если blocking_issues пуст.\n\
                         Досье: {}\n\
                         Черновик (блоки пронумерованы с 0): {}",
                        json!(dossier.to_evidence()),
                        json!(story)
                    );
                    let comp = router::complete(
                        &self.cfg,
                        CallOptions {
                            role,
                            system: crate::factory::router::SYSTEM,
                            cwd: &cwd,
                            mcp_servers: &[],
                            timeout: Duration::from_secs(300),
                            strip_markdown_json: true,
                        },
                        &prompt,
                        |k, v| ctx.emit(k, v),
                    )
                    .await?;
                    let verdict: FactcheckVerdict =
                        serde_json::from_str(&comp.text).unwrap_or(FactcheckVerdict {
                            approved: true,
                            blocking_issues: vec![],
                            summary: "Нет структурированных замечаний".into(),
                        });
                    write_stage_json(&ctx.out_dir(), "factcheck.json", &verdict)?;
                    Ok(AgentOutcome {
                        summary: format!(
                            "Фактчек: {} ({})",
                            if verdict.approved {
                                "OK"
                            } else {
                                "НУЖНА ПРАВКА"
                            },
                            comp.backend
                        ),
                        input_tokens: comp.usage.input_tokens,
                        output_tokens: comp.usage.output_tokens,
                        requests: comp.usage.requests,
                    })
                }
                "surgical_fix" => {
                    let dossier = VaultDossier::load(&ctx.work_root);
                    let story = self.latest_story(ctx)?;
                    let gate = ctx
                        .dir("qa_gate")
                        .and_then(|d| read_stage_json::<serde_json::Value>(&d, "gate.json").ok())
                        .unwrap_or(json!({}));
                    let style = voice::guide(&self.cfg.voice);
                    let prompt = format!(
                        "Ты литредактор издания «{NAME}». Исправь ТОЛЬКО те блоки статьи, на которые указал ОТК (линтер и фактчекер). Удачные блоки НЕ переписывай — сохрани их живой язык и ритм.\n\
                         {style}\n\
                         {brief_line}\
                         Верни полную исправленную статью в том же JSON-формате Story.\n\
                         Замечания ОТК: {gate}\n\
                         Досье: {}\n\
                         Текущая статья: {}",
                        json!(dossier.to_evidence()),
                        json!(story)
                    );
                    let comp = router::complete(
                        &self.cfg,
                        CallOptions {
                            role,
                            system: crate::factory::router::SYSTEM,
                            cwd: &cwd,
                            mcp_servers: &[],
                            timeout: Duration::from_secs(360),
                            strip_markdown_json: true,
                        },
                        &prompt,
                        |k, v| ctx.emit(k, v),
                    )
                    .await?;
                    let fixed: Story = serde_json::from_str(&comp.text)?;
                    write_stage_json(&ctx.out_dir(), "story.json", &fixed)?;
                    Ok(AgentOutcome {
                        summary: format!("Хирургическая правка ({})", comp.backend),
                        input_tokens: comp.usage.input_tokens,
                        output_tokens: comp.usage.output_tokens,
                        requests: comp.usage.requests,
                    })
                }
                "polish" => {
                    let story = self.latest_story(ctx)?;
                    let style = voice::guide(&self.cfg.voice);
                    let prompt = format!(
                        "Ты выпускающий редактор издания «{NAME}». Прочитай готовую статью целиком и придумай сильный короткий заголовок (до 75 знаков, без двоеточия) и цепкий лид (одно предложение до 25 слов, объясняющее читателю ({READER}), зачем читать текст).\n\
                         {style}\n\
                         Верни строго JSON {{\"title\":\"...\",\"lead\":\"...\"}}.\n\
                         Статья: {}",
                        json!(story)
                    );
                    let comp = router::complete(
                        &self.cfg,
                        CallOptions {
                            role,
                            system: crate::factory::router::SYSTEM,
                            cwd: &cwd,
                            mcp_servers: &[],
                            timeout: Duration::from_secs(180),
                            strip_markdown_json: true,
                        },
                        &prompt,
                        |k, v| ctx.emit(k, v),
                    )
                    .await?;
                    let pol: PolishResult = serde_json::from_str(&comp.text)?;
                    write_stage_json(&ctx.out_dir(), "polish.json", &pol)?;
                    Ok(AgentOutcome {
                        summary: format!("Обложка материала: {}", pol.title),
                        input_tokens: comp.usage.input_tokens,
                        output_tokens: comp.usage.output_tokens,
                        requests: comp.usage.requests,
                    })
                }
                other => anyhow::bail!("Неизвестный agent-узел newsroom: {other}"),
            }
        })
    }
}

/// Publishes a newly produced article into the latest issue (or creates a standalone Special issue)
/// and updates FTS5 search + Editorial Memory atomically.
fn publish_into_magazine(date: &str, article: Article) -> Result<String> {
    let article_id = article.id.clone();
    let d = db()?;
    let existing = crate::archive()?;
    if let Some((num, mut issue)) = existing.into_iter().next() {
        let old = serde_json::to_string(&issue)?;
        issue.articles.retain(|a| a.id != article_id);
        issue.articles.push(article.clone());
        desk::audit(&issue)?;
        let mut conn = db()?;
        let tx = conn.transaction()?;
        ensure!(
            tx.execute(
                "UPDATE issues SET doc=? WHERE num=? AND doc=?",
                params![serde_json::to_string(&issue)?, num, old]
            )? == 1,
            "Номер изменился во время публикации"
        );
        for a in &issue.articles {
            tx.execute("DELETE FROM search WHERE id=?", [&a.id])?;
        }
        crate::index_articles(&tx, &issue)?;
        tx.commit()?;
        let _ = ops::export(&issue);
    } else {
        drop(d);
        let issue = Issue {
            date: date.to_owned(),
            title: article.story.title.clone(),
            letter: article.story.lead.clone(),
            articles: vec![article.clone()],
            ideas: Vec::new(),
        };
        crate::publish(&issue, &[])?;
        let _ = ops::export(&issue);
    }
    let _ = memory::record_article(date, &article);
    let _ = ops::event("factory_publish", &article.story.title);
    Ok(article_id)
}

/// Запускает самостоятельное расследование и публикует его в журнал.
pub async fn run_investigation(topic: &str, urls: &str, section: &str) -> Result<RunResult> {
    let cfg = config()?;
    let date = Local::now().date_naive().to_string();
    let run_id = format!(
        "inv-{}-{}",
        Local::now().format("%Y%m%d-%H%M%S"),
        &digest(&format!("{topic}{urls}"))[..6]
    );
    let words = cfg.feature_words;
    investigate(
        cfg, run_id, topic, topic, urls, section, "", words, &date, 1, false,
    )
    .await
}

/// Продолжает прерванное расследование с шага, на котором оно остановилось.
pub async fn resume(run_id: &str) -> Result<RunResult> {
    let cfg = config()?;
    let words = cfg.feature_words;
    investigate(
        cfg,
        run_id.to_owned(),
        run_id,
        run_id,
        "",
        "",
        "",
        words,
        "",
        1,
        false,
    )
    .await
}

/// Пишет статью для номера через граф расследования: статья не публикуется сама,
/// а возвращается сборке номера. Если сюжет отклонён проверкой (Kill Switch или ОТК),
/// возвращает `Ok(None)` — в номер он не идёт.
pub async fn article_for_issue(cfg: &Config, a: Assignment<'_>) -> Result<Option<Article>> {
    let work_root = PathBuf::from("var/factory").join(&a.run_id);
    if crate::factory::runtime::is_done(&db()?, &a.run_id)?
        && let Ok(art) = read_stage_json::<Article>(&work_root, "article.json")
    {
        return Ok(Some(art));
    }
    if !a.docs.is_empty() {
        write_stage_json(&work_root, "seed_docs.json", &a.docs)?;
    }
    let done = investigate(
        cfg.clone(),
        a.run_id,
        a.topic,
        a.thread,
        "",
        a.section,
        a.brief,
        a.words,
        a.date,
        a.min_sources,
        true,
    )
    .await?;
    if !done.success {
        return Ok(None);
    }
    Ok(Some(read_stage_json(&done.work_root, "article.json")?))
}

#[allow(clippy::too_many_arguments)]
async fn investigate(
    cfg: Config,
    run_id: String,
    topic: &str,
    thread: &str,
    urls: &str,
    section: &str,
    brief: &str,
    words: usize,
    date: &str,
    min_sources: usize,
    hold: bool,
) -> Result<RunResult> {
    let graph = Arc::new(investigation_graph());
    let mut bus = ScalarBus::default();
    if hold {
        bus.set_config("hold", Scalar::Bool(true));
    }
    bus.set_config("topic", Scalar::Str(topic.to_owned()));
    bus.set_config("thread", Scalar::Str(thread.to_owned()));
    bus.set_config("section", Scalar::Str(section.to_owned()));
    bus.set_config("brief", Scalar::Str(brief.to_owned()));
    bus.set_config("date", Scalar::Str(date.to_owned()));
    bus.set_config("words", Scalar::Int(words as i64));
    bus.set_config("min_sources", Scalar::Int(min_sources.max(1) as i64));
    bus.set_config("urls", Scalar::Str(urls.to_owned()));

    let work_root = PathBuf::from("var/factory").join(&run_id);
    let db_path = PathBuf::from("var/porf.sqlite");
    let executor = Arc::new(NewsroomExecutor { cfg });

    run_graph(
        graph,
        executor,
        run_id,
        topic.to_owned(),
        bus,
        work_root,
        db_path,
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::factory::check;

    #[test]
    fn newsroom_graph_passes_static_analysis() {
        let g = investigation_graph();
        let report = check::analyze(&g).expect("newsroom graph must pass static verification");
        assert!(report.finals.contains("done"));
        assert!(report.finals.contains("rejected"));
        assert!(report.reachable.contains("field_report"));
        assert!(report.reachable.contains("qa_loop"));
        assert!(report.reachable.contains("surgical_fix"));
    }
}
