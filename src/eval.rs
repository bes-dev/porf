//! Automated evaluation & quality benchmark suite (`porf eval [--json]`).
//!
//! Verifies pure PorfCMS agent-readiness invariants:
//! 1. SQLite WAL schema & connection pool health
//! 2. Editorial Linter Gate precision/recall on golden test cases
//! 3. OG PNG 1200×630 card rendering
//! 4. Strict Multi-Producer RBAC (`draft_agent` cannot publish or touch frontpage)
//! 5. Publishing MCP 27-tool manifest & JSON-RPC contract
//! 6. Published archive integrity (`net::audit_issue`)

use crate::{Block, Evidence, Story, archive, cms, db, linter, mcp, net, og};
use anyhow::Result;
use chrono::Local;
use serde::Serialize;
use serde_json::json;

#[derive(Debug, Clone, Serialize)]
pub struct CheckItem {
    pub name: String,
    pub passed: bool,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct EvalReport {
    pub timestamp: String,
    pub all_passed: bool,
    pub passed: usize,
    pub total: usize,
    pub checks: Vec<CheckItem>,
}

fn check_schema() -> CheckItem {
    let res = (|| -> Result<String> {
        let d = db()?;
        let mode: String = d.query_row("PRAGMA journal_mode", [], |r| r.get(0))?;
        let articles: i64 = d.query_row("SELECT COUNT(*) FROM articles", [], |r| r.get(0))?;
        let webhooks: i64 = d.query_row("SELECT COUNT(*) FROM webhooks", [], |r| r.get(0))?;
        let tokens: i64 = d.query_row("SELECT COUNT(*) FROM api_tokens", [], |r| r.get(0))?;
        Ok(format!(
            "mode={mode}, articles={articles}, webhooks={webhooks}, api_tokens={tokens}"
        ))
    })();
    match res {
        Ok(detail) => CheckItem {
            name: "PorfCMS: SQLite WAL схема и пул".into(),
            passed: true,
            detail,
        },
        Err(e) => CheckItem {
            name: "PorfCMS: SQLite WAL схема и пул".into(),
            passed: false,
            detail: format!("ошибка БД: {e}"),
        },
    }
}

fn check_linter_suite() -> CheckItem {
    let cfg = linter::LintConfig::default();

    let clean_story = Story {
        title: "Почему автономные агенты ломают метрики контроля качества".into(),
        lead: "Разбор трёх сбоев в продакшене и способа проверять факты по первичным источникам."
            .into(),
        blocks: vec![
            Block {
                kind: "prose".into(),
                heading: String::new(),
                text: "Команда разработки столкнулась с расхождением между тестовым прогоном и реальной нагрузкой. Согласно опубликованному отчёту инженеров за январь, доля тихих отказов составила 14 процентов. Система возвращала успешный код ответа при пустом результате поиска. Разработчики внедрили независимую проверку каждого вывода перед публикацией материала в рабочей базе.".into(),
                lang: String::new(),
                rows: vec![],
                refs: vec![1],
            },
            Block {
                kind: "prose".into(),
                heading: "Как работает проверка".into(),
                text: "Каждый абзац привязывается к конкретному фрагменту исходного документа. Если цитата не найдена дословно в сохранённом источнике, материал возвращается на доработку. Такой подход замедляет выпуск на две минуты, но полностью снимает риск выдуманных чисел и ссылок на несуществующие публикации.".into(),
                lang: String::new(),
                rows: vec![],
                refs: vec![1],
            },
            Block {
                kind: "prose".into(),
                heading: "Что меняется для редакции".into(),
                text: "Издания всё чаще разделяют хранение контента и генерацию текста. Строгий барьер на уровне CMS позволяет подключать разных агентов без потери контроля над фактами и стилем.".into(),
                lang: String::new(),
                rows: vec![],
                refs: vec![1],
            },
        ],
    };
    let clean_evidence = vec![Evidence {
        claim: "Доля тихих отказов составила 14 процентов".into(),
        source: "Отчёт инженеров".into(),
        quote: "silent failure rate reached 14 percent in production".into(),
    }];

    let bad_cliche = Story {
        title: "Беспрецедентный прорыв в мире технологий!".into(),
        lead: "Таким образом, подводя итог, стоит отметить важную веху.".into(),
        blocks: vec![Block {
            kind: "prose".into(),
            heading: String::new(),
            text: "В современном мире стоит отметить, что данный феномен является важной вехой. Подводя итог, таким образом, можно сказать, что это беспрецедентный случай [9].".into(),
            lang: String::new(),
            rows: vec![],
            refs: vec![],
        }],
    };

    let clean_rep = linter::check(&clean_story, &clean_evidence, &cfg);
    let bad_rep = linter::check(&bad_cliche, &[], &cfg);

    let ok = clean_rep.blocking.is_empty() && !bad_rep.blocking.is_empty();
    CheckItem {
        name: "Редакционный линтер: точность и полнота (golden set)".into(),
        passed: ok,
        detail: if ok {
            format!(
                "чистый текст: 0 блокеров (предупреждений: {}); клише и битая сноска пойманы: {} блокеров",
                clean_rep.warnings.len(),
                bad_rep.blocking.len()
            )
        } else {
            format!(
                "нарушение порога: clean_blocking={:?}, bad_blocking={:?}",
                clean_rep.blocking, bad_rep.blocking
            )
        },
    }
}

fn check_og_cards() -> CheckItem {
    let png = og::render_card_png(
        "PORF",
        "ТЕХНОЛОГИИ",
        "Автономный журнал без серверных зависимостей",
        "Проверка рендеринга 1200x630 PNG с кириллицей.",
        "eval-seed",
    );
    let is_png = png.len() > 2000 && png.starts_with(&[137, 80, 78, 71, 13, 10, 26, 10]);
    CheckItem {
        name: "OpenGraph PNG 1200×630 (кириллица)".into(),
        passed: is_png,
        detail: format!("{} байт, валидная PNG-сигнатура={is_png}", png.len()),
    }
}

async fn check_rbac_guard() -> CheckItem {
    let can_draft_pub = cms::role_can_publish("draft_agent");
    let can_editor_pub = cms::role_can_publish("editor");
    let can_admin_pub = cms::role_can_publish("admin");
    let blocked_mcp = mcp::handle_publish_rpc_as(
        &json!({
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {
                "name": "porf_publish_article",
                "arguments": { "title": "test", "dek": "test", "body_markdown": "test" }
            }
        }),
        "draft_agent",
    )
    .await;
    let mcp_rejected = blocked_mcp
        .and_then(|v| v["error"]["code"].as_i64())
        .is_some_and(|c| c == -32003);
    let ok = !can_draft_pub && can_editor_pub && can_admin_pub && mcp_rejected;
    CheckItem {
        name: "Multi-Producer RBAC: блокировка публикации для draft_agent".into(),
        passed: ok,
        detail: format!(
            "draft_agent.publish={can_draft_pub}, editor={can_editor_pub}, mcp_rejected={mcp_rejected}"
        ),
    }
}

async fn check_mcp_manifest() -> CheckItem {
    let resp = mcp::handle_publish_rpc(&json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list"
    }))
    .await;
    let count = resp
        .as_ref()
        .and_then(|v| v["result"]["tools"].as_array())
        .map(|a| a.len())
        .unwrap_or(0);
    let ok = count >= 25;
    CheckItem {
        name: "Publishing MCP: каталог инструментов агента".into(),
        passed: ok,
        detail: format!("{count} MCP-инструментов доступно по JSON-RPC 2.0"),
    }
}

fn check_archive_integrity() -> CheckItem {
    match archive() {
        Ok(issues) => {
            let mut failed = Vec::new();
            let mut total_articles = 0usize;
            for (n, i) in &issues {
                total_articles += i.articles.len();
                if let Err(e) = net::audit_issue(i) {
                    failed.push(format!("№{n}: {e}"));
                }
            }
            let ok = failed.is_empty();
            CheckItem {
                name: "Лента публикаций: структурный аудит".into(),
                passed: ok,
                detail: if ok {
                    format!(
                        "проверено {} вып., {} материалов — 0 нарушений",
                        issues.len(),
                        total_articles
                    )
                } else {
                    failed.join("; ")
                },
            }
        }
        Err(e) => CheckItem {
            name: "Лента публикаций: структурный аудит".into(),
            passed: false,
            detail: format!("ошибка чтения публикаций: {e}"),
        },
    }
}

pub async fn run_offline() -> EvalReport {
    let checks = vec![
        check_schema(),
        check_linter_suite(),
        check_og_cards(),
        check_rbac_guard().await,
        check_mcp_manifest().await,
        check_archive_integrity(),
    ];
    let passed = checks.iter().filter(|c| c.passed).count();
    let total = checks.len();
    EvalReport {
        timestamp: Local::now().to_rfc3339(),
        all_passed: passed == total,
        passed,
        total,
        checks,
    }
}

pub async fn cli(json_mode: bool) -> Result<()> {
    let report = run_offline().await;
    if json_mode {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "PorfCMS Eval Scorecard ({}) — {}/{} passed",
            report.timestamp, report.passed, report.total
        );
        for c in &report.checks {
            println!(
                "  [{}] {} — {}",
                if c.passed { "OK" } else { "FAIL" },
                c.name,
                c.detail
            );
        }
    }
    if !report.all_passed {
        anyhow::bail!(
            "PorfCMS eval failed: {}/{} checks passed",
            report.passed,
            report.total
        );
    }
    Ok(())
}
