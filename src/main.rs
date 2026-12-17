//! Точка входа CLI для **PorfCMS** — Agent-Native Publishing Platform (zero-LLM CMS).

use anyhow::{Context, Result, bail};
use std::fs;

#[macro_use]
mod journal;
pub mod atomic;

mod cms;
mod config;
mod delivery;
mod essays;
mod eval;
mod i18n;
mod linter;
mod mcp;
mod memory;
mod net;
mod og;
mod ops;
mod prelude;
mod presets;
mod profile;
mod pulse;
mod reader;
mod store;
mod topics;
mod voice;

pub use config::{AlertsConfig, ServerConfig};
pub(crate) use config::{Config, config};
pub(crate) use store::{
    Article, Block, Evidence, Issue, Story, archive, cut, db, digest, replace_issue,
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
        "mcp-publish" => {
            if let Some(home) = args.get(1) {
                std::env::set_current_dir(home)?;
            }
            mcp::serve_publish_stdio().await?;
        }
        "acp" => {
            if let Some(home) = args.get(1) {
                std::env::set_current_dir(home)?;
            }
            mcp::serve_acp_stdio().await?;
        }
        "backup" => {
            let c = config()?;
            ops::backup(&c)?;
            ops::upload_latest_backup_s3(&c).await?;
        }
        "tick" => ops::once().await?,
        "pause" => ops::toggle_pause(true)?,
        "resume" => ops::toggle_pause(false)?,
        "pulse" => {
            let n = pulse::sync_seismograph(&config()?).await?;
            println!("Синхронизировано сигналов из Seismograph: {n}");
        }
        "serve" => reader::serve(false).await?,
        "run" => reader::serve(true).await?,
        "eval" => {
            let json_mode = args.iter().skip(1).any(|a| a == "--json");
            eval::cli(json_mode).await?;
        }
        "audit" => {
            for (n, i) in archive()? {
                net::audit_issue(&i)?;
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
            "porf [init [PRESET]|serve|run|mcp-publish|acp|eval [--json]|audit|pulse|backup|tick|pause|resume|export]"
        ),
    }
    Ok(())
}
