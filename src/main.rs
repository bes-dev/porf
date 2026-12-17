//! Точка входа CLI для **PORF** — Personal Observatory for Research & Features.

use anyhow::{Context, Result, bail, ensure};
use chrono::{Datelike, Local, Timelike};
use profile::{
    IN_LANGUAGE, LANG, NAME, PERSONA, PERSONA_OF, POLICY, READER, STYLE, TAGLINE, TAGLINE_LINES,
    TO_LANGUAGE,
};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{fs, time::Duration};

#[macro_use]
mod journal;
pub use millwright_core::atomic;

mod channels;
mod config;
mod delivery;
mod desk;
mod entities;
mod essays;
mod eval;
mod factory;
mod i18n;
mod linter;
mod mcp;
mod memory;
mod newsroom;
mod og;
mod ops;
mod presets;
mod profile;
mod pulse;
mod reader;
mod scout;
mod signals;
mod store;
mod stories;
mod tools;
mod topics;
mod voice;

pub use config::{AlertsConfig, ServerConfig};
pub(crate) use config::{Config, config, default_bind, invalidate_config_cache, parse};
pub(crate) use store::{
    Article, Block, Correction, Evidence, Issue, Source, Story, archive, cut, db, digest,
    find_article, get_issue, graph_for_id, publish, record_pageview, replace_issue,
};
pub use store::{esc, flush_pageviews};

#[tokio::main]
async fn main() -> Result<()> {
    let mut raw_args: Vec<String> = std::env::args().skip(1).collect();
    // Глобальный флаг рабочего каталога издания: `porf --dir /path/to/outlet run` или `-C /path`.
    let mut args = Vec::new();
    let mut it = raw_args.drain(..);
    while let Some(arg) = it.next() {
        if args.is_empty() && (arg == "--dir" || arg == "-C") {
            let dir = it.next().context("Укажите путь после --dir / -C")?;
            std::env::set_current_dir(&dir)
                .with_context(|| format!("Не удалось перейти в каталог {dir}"))?;
            continue;
        }
        if args.is_empty()
            && let Some(dir) = arg.strip_prefix("--dir=")
        {
            std::env::set_current_dir(dir)
                .with_context(|| format!("Не удалось перейти в каталог {dir}"))?;
            continue;
        }
        args.push(arg);
    }
    if args.first().map(String::as_str) == Some("init") {
        let force = args.iter().skip(1).any(|a| a == "--force");
        let preset = args
            .iter()
            .skip(1)
            .find(|a| !a.starts_with('-'))
            .map(String::as_str)
            .unwrap_or("general");
        return presets::init(preset, force);
    }
    fs::create_dir_all("var/jobs")?;
    db()?;
    std::panic::set_hook(Box::new(|p| error!("panic", "{p}")));

    match args.first().map(String::as_str).unwrap_or("serve") {
        "check" => println!(
            "{}",
            desk::model(&config()?, "Return only {\"ok\":true}").await?
        ),
        "search" | "research" => {
            let topic = args[1..].join(" ");
            ensure!(!topic.trim().is_empty(), "Укажите тему");
            if args[0] == "search" {
                desk::search(&topic).await?;
            } else {
                config()?;
                let res = newsroom::run_investigation(&topic, "", &profile::get().special_section)
                    .await?;
                println!(
                    "{} · {} (запросов: {}, токенов: {})",
                    res.run_id,
                    if res.success {
                        "опубликовано"
                    } else if res.paused {
                        "ждёт утверждения"
                    } else {
                        "отклонено ОТК"
                    },
                    res.requests,
                    res.tokens
                );
            }
        }
        "mcp" => {
            let dir = args.get(1).context("Укажите каталог Source Vault")?;
            if let Some(home) = args.get(2) {
                std::env::set_current_dir(home)?;
            }
            mcp::serve_stdio(std::path::Path::new(dir)).await?;
        }
        "mcp-pulse" => {
            if let Some(home) = args.get(1) {
                std::env::set_current_dir(home)?;
            }
            mcp::serve_pulse_stdio().await?;
        }
        "graph" => {
            let gid = args.get(1).map(String::as_str).unwrap_or("porf-newsroom");
            let fmt = args.get(2).map(String::as_str).unwrap_or("mermaid");
            let g = graph_for_id(gid).with_context(|| {
                format!(
                    "Неизвестный граф '{gid}' (доступны: porf-newsroom, porf-edition, porf-scout)"
                )
            })?;
            factory::check::analyze(&g)?;
            if fmt == "dot" {
                print!("{}", factory::check::export_dot(&g));
            } else {
                print!("{}", factory::check::export_mermaid(&g));
            }
        }
        "fork" => {
            let src = args
                .get(1)
                .context("Использование: porf fork <SRC_RUN> <NEW_RUN> <STATE>")?;
            let dst = args
                .get(2)
                .context("Использование: porf fork <SRC_RUN> <NEW_RUN> <STATE>")?;
            let state = args
                .get(3)
                .context("Использование: porf fork <SRC_RUN> <NEW_RUN> <STATE>")?;
            let d = db()?;
            let detail = factory::runtime::get_run(&d, src)?
                .with_context(|| format!("Прогон '{src}' не найден"))?;
            let g = graph_for_id(&detail.summary.graph_id)
                .with_context(|| format!("Неизвестный граф '{}'", detail.summary.graph_id))?;
            factory::runtime::fork_run(&d, &g, src, dst, state, &Default::default())?;
            println!("Форк создан: {src} -> {dst} (с этапа {state})");
        }
        "diff" => {
            let a = args
                .get(1)
                .context("Использование: porf diff <RUN_A> <RUN_B>")?;
            let b = args
                .get(2)
                .context("Использование: porf diff <RUN_A> <RUN_B>")?;
            let d = db()?;
            let diff = factory::runtime::diff_runs(&d, a, b)?;
            println!("{}", serde_json::to_string_pretty(&diff)?);
        }
        "essays" => essays::refresh(&config()?).await?,
        "translate" => essays::translate(args.get(1).context("Укажите ID текста")?).await?,
        "backup" => {
            let c = config()?;
            ops::backup(&c)?;
            ops::upload_latest_backup_s3(&c).await?;
        }
        "scout" => desk::scout(&config()?).await?,
        "tick" => ops::once().await?,
        "pause" => ops::toggle_pause(true)?,
        "resume" => ops::toggle_pause(false)?,
        "retry" => {
            let run = args.get(1).context("Укажите идентификатор прогона")?;
            let done = newsroom::resume(run).await?;
            println!("{} · {}", done.run_id, done.final_state);
        }
        "replay" => {
            let run = args.get(1).context("Укажите идентификатор прогона")?;
            let state = args.get(2).context("Укажите имя этапа для перезапуска")?;
            let d = db()?;
            let detail = factory::runtime::get_run(&d, run)?
                .with_context(|| format!("Прогон '{run}' не найден"))?;
            let g = graph_for_id(&detail.summary.graph_id)
                .with_context(|| format!("Неизвестный граф '{}'", detail.summary.graph_id))?;
            factory::runtime::rewind_run(&d, &g, run, state)?;
            drop(d);
            match detail.summary.graph_id.as_str() {
                "porf-newsroom" => {
                    let done = newsroom::resume(run).await?;
                    println!("{} · {}", done.run_id, done.final_state);
                }
                "porf-edition" => desk::issue_resume(run).await?,
                "porf-scout" => scout::resume(run).await?,
                other => bail!("Неизвестный граф {other}"),
            }
        }
        "brief" => pulse::brief(&config()?).await?,
        "weekly" => ops::weekly(&config()?).await?,
        "pulse" => pulse::sweep(&config()?).await?,
        "column" => voice::column().await?,
        "proof" => voice::reproof().await?,
        "issue" => desk::issue().await?,
        "serve" => reader::serve(false).await?,
        "run" => reader::serve(true).await?,
        "eval" => {
            let json_mode = args.iter().skip(1).any(|a| a == "--json");
            let live_topic = args
                .iter()
                .position(|a| a == "--live")
                .and_then(|i| args.get(i + 1))
                .map(String::as_str);
            eval::cli(json_mode, live_topic).await?;
        }
        "audit" => {
            for (n, i) in archive()? {
                desk::audit(&i)?;
                println!(
                    "№{n} · {} · материалов {} · цитат {}",
                    i.date,
                    i.articles.len(),
                    i.articles.iter().map(|a| a.evidence.len()).sum::<usize>()
                );
            }
        }
        "export" => {
            let (_, i) = archive()?.into_iter().next().context("Нет выпусков")?;
            atomic::write_json(std::path::Path::new(&format!("var/{}.json", i.date)), &i)?;
            reader::export(&i)?
        }
        _ => bail!(
            "porf [init [PRESET]|check|eval [--json] [--live TOPIC]|graph ID [dot|mermaid]|fork SRC DST STATE|diff A B|audit|pause|resume|tick|retry RUN|replay RUN STATE|backup|column|pulse|brief|weekly|essays|translate ID|proof|serve|run|scout|issue|export|mcp DIR|mcp-pulse|search QUERY|research TOPIC]"
        ),
    }
    Ok(())
}
