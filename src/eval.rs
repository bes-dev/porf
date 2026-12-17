//! Automated evaluation & quality benchmark suite (`porf eval [--json]`).
//!
//! Verifies static invariants of all Dark Factory graphs, linter precision/recall on
//! golden editorial cases, Source Vault verbatim citation & Kill Switch guarantees,
//! OG PNG encoding, published archive audit, and 30-day live factory telemetry.

use crate::{
    Block, Evidence, Source, Story, archive, db, desk, factory, journal, linter, newsroom, og,
    scout, tools,
};
use anyhow::Result;
use chrono::Local;
use serde::Serialize;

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
    pub factory_30d: factory::runtime::EvalStats,
    pub cost_24h_usd: f64,
}

fn check_graphs() -> CheckItem {
    let graphs = [
        newsroom::investigation_graph(),
        desk::edition::graph(),
        scout::graph(),
    ];
    let mut parts = Vec::new();
    for g in &graphs {
        match factory::check::analyze(g) {
            Ok(rep) => parts.push(format!(
                "{}@v{} ({} узлов, {} фин.)",
                g.id,
                g.version,
                rep.reachable.len(),
                rep.finals.len()
            )),
            Err(e) => {
                return CheckItem {
                    name: "Dark Factory: статический анализ графов".into(),
                    passed: false,
                    detail: format!("{} провалил проверку: {e}", g.id),
                };
            }
        }
    }
    CheckItem {
        name: "Dark Factory: статический анализ графов".into(),
        passed: true,
        detail: parts.join(" · "),
    }
}

fn check_linter_golden() -> CheckItem {
    let cfg = linter::LintConfig::default();
    let ev = vec![Evidence {
        claim: "Задержка снижена".into(),
        source: "s1".into(),
        quote: "latency dropped 3x".into(),
    }];
    let mk_block = |text: &str, refs: Vec<usize>| Block {
        kind: String::new(),
        heading: String::new(),
        text: text.to_owned(),
        lang: String::new(),
        rows: Vec::new(),
        refs,
    };

    // 1. Clean journalistic article (3 blocks, valid refs -> 0 blocking errors)
    let clean = Story {
        title: "Как устроен планировщик задач в Rust".into(),
        lead: "Разбираем механику очередей и точки отказа в однопроцессном движке.".into(),
        blocks: vec![
            mk_block(
                "Авторы системы перевели очередь на SQLite в режиме WAL и сократили задержку записи в три раза по сравнению с прошлой версией.",
                vec![1],
            ),
            mk_block(
                "При перезапуске процесса незавершённые шаги не теряются, потому что состояние графа фиксируется на диске после каждого этапа.",
                vec![1],
            ),
            mk_block(
                "Такой подход упрощает эксплуатацию на одном сервере и убирает лишнюю зависимость от внешнего брокера сообщений.",
                vec![1],
            ),
        ],
    };
    let r_clean = linter::check(&clean, &ev, &cfg);

    // 2. AI-slop phrases + semicolon overload (must trigger blocking)
    let slop = Story {
        title: "Революция в ИИ".into(),
        lead: "Важно понимать, что в современном мире всё меняется.".into(),
        blocks: vec![
            mk_block(
                "Важно понимать, что данное решение меняет правила; подводя итог, данный подход является ключевым для того чтобы расти.",
                vec![1],
            ),
            mk_block(
                "В конечном счёте это не просто инструмент; данная технология работает стабильно.",
                vec![1],
            ),
            mk_block(
                "Резюмируя вышесказанное, этот шаг остаётся важным для команды.",
                vec![1],
            ),
        ],
    };
    let r_slop = linter::check(&slop, &ev, &cfg);

    // 3. Invalid citation ref out of bounds (must trigger blocking)
    let bad_ref = Story {
        title: "Тест ссылок".into(),
        lead: "Проверка границ ссылок на досье.".into(),
        blocks: vec![
            mk_block(
                "В отчёте указано снижение задержки после смены индекса.",
                vec![99],
            ),
            mk_block("Второй абзац со ссылкой на существующий пункт.", vec![1]),
            mk_block("Третий абзац со ссылкой на существующий пункт.", vec![1]),
        ],
    };
    let r_ref = linter::check(&bad_ref, &ev, &cfg);

    let ok =
        r_clean.blocking.is_empty() && !r_slop.blocking.is_empty() && !r_ref.blocking.is_empty();
    CheckItem {
        name: "Линтер редакции: golden-набор (precision/recall)".into(),
        passed: ok,
        detail: format!(
            "clean={} ош., slop={} ош., bad_ref={} ош.",
            r_clean.blocking.len(),
            r_slop.blocking.len(),
            r_ref.blocking.len()
        ),
    }
}

fn check_source_vault_integrity() -> CheckItem {
    let mut vault = tools::VaultDossier {
        viable: true,
        ..Default::default()
    };
    vault.add_source(Source {
        id: "s1".into(),
        title: "Spec".into(),
        url: "https://example.org/spec".into(),
        date: "2026-12-17".into(),
        text: "The runtime executes bounded loops with deterministic SQLite checkpoints.".into(),
    });
    let good = vault.record_finding(tools::VerifiedFinding {
        claim: "Рантайм ограничивает циклы и пишет чекпоинты в SQLite".into(),
        kind: "fact".into(),
        source_id: "s1".into(),
        quote: "bounded loops with deterministic SQLite checkpoints".into(),
        caveat: String::new(),
    });
    let fabricated = vault.record_finding(tools::VerifiedFinding {
        claim: "Выдуманный факт".into(),
        kind: "fact".into(),
        source_id: "s1".into(),
        quote: "this quote does not exist anywhere in the source text".into(),
        caveat: String::new(),
    });
    let ok = good.is_ok() && fabricated.is_err() && vault.findings.len() == 1;
    CheckItem {
        name: "Source Vault: дословность цитат и отсев галлюцинаций".into(),
        passed: ok,
        detail: format!(
            "verbatim_ok={}, fabricated_blocked={}",
            good.is_ok(),
            fabricated.is_err()
        ),
    }
}

fn check_og_encoder() -> CheckItem {
    let png = og::render_card_png(
        "PORF",
        "EVAL",
        "Проверка генерации OpenGraph-карточек",
        "1200x630 PNG без внешних зависимостей",
        "eval",
    );
    let ok = png.starts_with(b"\x89PNG\r\n\x1a\n") && png.len() > 256 && png.len() < 150_000;
    CheckItem {
        name: "OpenGraph PNG: 1200x630 кодирование и сжатие".into(),
        passed: ok,
        detail: format!("{} КБ", png.len() / 1024),
    }
}

fn check_archive_audit() -> CheckItem {
    match archive() {
        Ok(issues) => {
            for (n, i) in &issues {
                if let Err(e) = desk::audit(i) {
                    return CheckItem {
                        name: "Архив изданий: аудит цитат и ссылок".into(),
                        passed: false,
                        detail: format!("Выпуск №{n} ({}): {e}", i.date),
                    };
                }
            }
            CheckItem {
                name: "Архив изданий: аудит цитат и ссылок".into(),
                passed: true,
                detail: format!("Проверено выпусков: {}", issues.len()),
            }
        }
        Err(e) => CheckItem {
            name: "Архив изданий: аудит цитат и ссылок".into(),
            passed: false,
            detail: e.to_string(),
        },
    }
}

pub fn run_suite() -> Result<EvalReport> {
    let checks = vec![
        check_graphs(),
        check_linter_golden(),
        check_source_vault_integrity(),
        check_og_encoder(),
        check_archive_audit(),
    ];
    let passed = checks.iter().filter(|c| c.passed).count();
    let total = checks.len();
    let now_s = Local::now().timestamp();
    let factory_30d = db()
        .ok()
        .and_then(|d| factory::runtime::eval_stats(&d, now_s - 30 * 86400).ok())
        .unwrap_or_default();
    let day_ms = Local::now().timestamp_millis() - 86_400_000;
    let cost_24h_usd: f64 = journal::models(day_ms)
        .unwrap_or_default()
        .iter()
        .map(|m| m.cost_usd)
        .sum();
    Ok(EvalReport {
        timestamp: Local::now().to_rfc3339(),
        all_passed: passed == total,
        passed,
        total,
        checks,
        factory_30d,
        cost_24h_usd,
    })
}

pub async fn cli(json_mode: bool, live_topic: Option<&str>) -> Result<()> {
    let mut rep = run_suite()?;
    if let Some(topic) = live_topic {
        let started = std::time::Instant::now();
        let cfg = crate::config()?;
        let run_id = format!("eval-{}", Local::now().format("%Y%m%d-%H%M%S"));
        let res = newsroom::article_for_issue(
            &cfg,
            newsroom::Assignment {
                run_id: run_id.clone(),
                topic,
                thread: "eval",
                section: &crate::profile::get().special_section,
                brief: "Бенчмарк качества редакции без публикации",
                words: 900,
                date: &Local::now().date_naive().to_string(),
                docs: &[],
                min_sources: 2,
            },
        )
        .await;
        let secs = started.elapsed().as_secs_f64();
        let item = match res {
            Ok(Some(art)) => CheckItem {
                name: format!("Live LLM Eval: «{topic}»"),
                passed: true,
                detail: format!(
                    "OK за {secs:.1} с · {} блоков · {} цитат · {} источников ({run_id})",
                    art.story.blocks.len(),
                    art.evidence.len(),
                    art.sources.len()
                ),
            },
            Ok(None) => CheckItem {
                name: format!("Live LLM Eval: «{topic}»"),
                passed: false,
                detail: format!("Отклонено ОТК/Kill Switch за {secs:.1} с ({run_id})"),
            },
            Err(e) => CheckItem {
                name: format!("Live LLM Eval: «{topic}»"),
                passed: false,
                detail: format!("Ошибка за {secs:.1} с: {e:#}"),
            },
        };
        if item.passed {
            rep.passed += 1;
        }
        rep.total += 1;
        rep.all_passed = rep.passed == rep.total;
        rep.checks.push(item);
    }
    if json_mode {
        println!("{}", serde_json::to_string_pretty(&rep)?);
    } else {
        println!(
            "PORF Eval Scorecard · {}/{} пройдено",
            rep.passed, rep.total
        );
        for c in &rep.checks {
            println!(
                "  [{}] {} — {}",
                if c.passed { "OK" } else { "FAIL" },
                c.name,
                c.detail
            );
        }
        let st = &rep.factory_30d;
        println!(
            "  Фабрика (30 дн.): прогонов {} (готово {}, отклонено {}, сбоев {}, ждут проверки {}) · запросов {} · токенов {} · расход 24ч ${:.4}",
            st.total_runs,
            st.done_runs,
            st.rejected_runs,
            st.error_runs,
            st.waiting_runs,
            st.total_requests,
            st.total_tokens,
            rep.cost_24h_usd
        );
    }
    anyhow::ensure!(rep.all_passed, "Часть eval-проверок не пройдена");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eval_core_checks_all_pass() {
        assert!(check_graphs().passed);
        assert!(check_linter_golden().passed);
        assert!(check_source_vault_integrity().passed);
        assert!(check_og_encoder().passed);
    }
}
