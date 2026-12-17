//! Граф редакции PORF (единственный конвейер написания статей):
//!   ingest -> field_report (ACP+MCP или разбор Source Vault) -> verify_vault -> viable_check
//!   -> beat_sheet -> draft (few-shot + журнальные блоки)
//!   -> qa_loop (до 4 кругов: Rust-линтер + кросс-модельный фактчекер + точечная правка)
//!   -> final_route -> polish (заголовок и лид в конце) -> publish -> done!

use crate::factory::acp::McpServerSpec;
use crate::factory::guard::{Scalar, ScalarBus};
use crate::factory::ir::{FactoryGraph, NodePolicy, StateKind, SwitchBranch};
use crate::factory::router::{self, CallOptions};
use crate::factory::runtime::{
    AgentOutcome, BoxFuture, FactoryExecutor, NodeCtx, RunResult, read_stage_json, run_graph,
    write_stage_json,
};
use crate::tools::{self, VaultDossier, VerifiedFinding};
use crate::{
    Article, Config, Issue, Source, Story, config, cut, db, digest, linter, memory, ops, voice,
};
use crate::{NAME, READER, STYLE};
use anyhow::{Context, Result};
use chrono::Local;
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

mod executor;
mod graph;

use executor::*;
pub use graph::investigation_graph;

/// Добавляет статью в последний выпуск (или создаёт новый) и обновляет индекс и память.
pub(crate) fn publish_article(date: &str, article: Article) -> Result<String> {
    publish_into_magazine(date, article)
}

fn publish_into_magazine(date: &str, article: Article) -> Result<String> {
    let article_id = article.id.clone();
    if let Some((num, mut issue)) = crate::archive()?.into_iter().next() {
        let old = serde_json::to_string(&issue)?;
        issue.articles.retain(|a| a.id != article_id);
        issue.articles.push(article.clone());
        crate::replace_issue(num, &old, &issue)?;
        let _ = memory::record_article(date, &article);
    } else {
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
    if crate::factory::runtime::is_done(&*db()?, &a.run_id)?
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
    bus.set_config(
        "require_approval",
        Scalar::Bool(!hold && cfg.require_approval),
    );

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
