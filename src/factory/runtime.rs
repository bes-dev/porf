//! Тонкий PORF-адаптер поверх `millwright_core::runtime`:
//! - Автоматически регистрирует `EventSink`, пишущий события фабрики в `crate::journal`.
//! - Сохраняет удобные обёртки `rewind_run` (с путём `var/factory/<run_id>`) и `eval_stats`
//!   (со счётчиками `newsroom_done` / `avg_qa_iters` для редакции PORF).

pub use millwright_core::runtime::{
    AgentOutcome, BoxFuture, EventHub, EventSink, FactoryEvent, FactoryExecutor, NodeCtx,
    RunDetail, RunResult, StepLog, approve_run, cancel_all_active, cancel_run, diff_runs,
    ensure_schema, get_run, is_done, list_runs, mark_interrupted, read_stage_json, rollup_children,
    set_parent, write_stage_json,
};

use anyhow::Result;
use millwright_core::{FactoryGraph, ScalarBus};
use rusqlite::Connection;
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Once};

struct PorfJournalSink;

impl EventSink for PorfJournalSink {
    fn on_event(&self, ev: &FactoryEvent) {
        crate::journal::write(
            if ev.kind == "error" { "error" } else { "info" },
            "factory",
            &format!("{} · {} · {}: {}", ev.run_id, ev.state, ev.kind, ev.message),
            serde_json::Value::Null,
            "",
        );
    }
}

fn ensure_sink() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        millwright_core::hub().register_sink(Arc::new(PorfJournalSink));
    });
}

pub fn hub() -> &'static EventHub {
    ensure_sink();
    millwright_core::hub()
}

pub async fn run_graph(
    graph: Arc<FactoryGraph>,
    executor: Arc<dyn FactoryExecutor>,
    run_id: String,
    title: String,
    initial_bus: ScalarBus,
    work_root: PathBuf,
    db_path: PathBuf,
) -> Result<RunResult> {
    ensure_sink();
    millwright_core::run_graph(
        graph,
        executor,
        run_id,
        title,
        initial_bus,
        work_root,
        db_path,
    )
    .await
}

pub fn rewind_run(
    conn: &Connection,
    graph: &FactoryGraph,
    run_id: &str,
    target_state: &str,
) -> Result<()> {
    let work_root = Path::new("var/factory").join(run_id);
    millwright_core::rewind_run(conn, graph, run_id, target_state, &work_root)
}

pub fn fork_run(
    conn: &Connection,
    graph: &FactoryGraph,
    source_run_id: &str,
    new_run_id: &str,
    from_state: &str,
    overrides: &std::collections::BTreeMap<String, millwright_core::Scalar>,
) -> Result<()> {
    let src_root = Path::new("var/factory").join(source_run_id);
    let dst_root = Path::new("var/factory").join(new_run_id);
    millwright_core::fork_run(
        conn,
        graph,
        source_run_id,
        new_run_id,
        from_state,
        &src_root,
        &dst_root,
        overrides,
    )
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct EvalStats {
    pub total_runs: usize,
    pub done_runs: usize,
    pub rejected_runs: usize,
    pub error_runs: usize,
    pub waiting_runs: usize,
    pub newsroom_done: usize,
    pub first_pass_done: usize,
    pub avg_qa_iters: f64,
    pub total_requests: u64,
    pub total_tokens: u64,
}

/// Сводка качества и телеметрии фабрики PORF за период (`since_secs`), включая метрики `porf-newsroom`.
pub fn eval_stats(conn: &Connection, since_secs: i64) -> Result<EvalStats> {
    let all = millwright_core::eval_stats(conn, since_secs, None)?;
    let news = millwright_core::eval_stats(conn, since_secs, Some("porf-newsroom"))?;
    Ok(EvalStats {
        total_runs: all.total_runs,
        done_runs: all.done_runs,
        rejected_runs: all.rejected_runs,
        error_runs: all.error_runs,
        waiting_runs: all.waiting_runs,
        newsroom_done: news.done_runs,
        first_pass_done: news.first_pass_done,
        avg_qa_iters: news.avg_loop_iters,
        total_requests: all.total_requests,
        total_tokens: all.total_tokens,
    })
}
