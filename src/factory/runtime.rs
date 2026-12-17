//! Resumable Run-to-Completion (RTC) executor for `FactoryGraph` with SQLite persistence
//! and a live broadcast event bus for UI streaming.

use super::check;
use super::guard::{self, Scalar, ScalarBus};
use super::ir::{FactoryGraph, InstanceVec, StateKind, stage_dir};
use anyhow::{Context, Result, ensure};
use chrono::Local;
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, Mutex, OnceLock};
use tokio::sync::broadcast;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FactoryEvent {
    pub seq: u64,
    pub stamp: i64,
    pub run_id: String,
    pub graph_id: String,
    pub state: String,
    pub kind: String,
    pub message: String,
}

pub struct EventHub {
    tx: broadcast::Sender<FactoryEvent>,
    recent: Mutex<Vec<FactoryEvent>>,
    seq: std::sync::atomic::AtomicU64,
}

impl EventHub {
    fn new() -> Self {
        let (tx, _) = broadcast::channel(256);
        Self {
            tx,
            recent: Mutex::new(Vec::new()),
            seq: std::sync::atomic::AtomicU64::new(1),
        }
    }

    pub fn emit(
        &self,
        run_id: &str,
        graph_id: &str,
        state: &str,
        kind: &str,
        message: impl Into<String>,
    ) {
        let seq = self.seq.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let message = message.into();
        crate::journal::write(
            if kind == "error" { "error" } else { "info" },
            "factory",
            &format!("{run_id} · {state} · {kind}: {message}"),
            serde_json::Value::Null,
            "",
        );
        let ev = FactoryEvent {
            seq,
            stamp: Local::now().timestamp(),
            run_id: run_id.to_owned(),
            graph_id: graph_id.to_owned(),
            state: state.to_owned(),
            kind: kind.to_owned(),
            message,
        };
        if let Ok(mut buf) = self.recent.lock() {
            buf.push(ev.clone());
            if buf.len() > 200 {
                let drop = buf.len() - 200;
                buf.drain(..drop);
            }
        }
        let _ = self.tx.send(ev);
    }

    pub fn since(&self, last_seq: u64) -> Vec<FactoryEvent> {
        self.recent
            .lock()
            .map(|buf| buf.iter().filter(|e| e.seq > last_seq).cloned().collect())
            .unwrap_or_default()
    }

    pub fn subscribe(&self) -> broadcast::Receiver<FactoryEvent> {
        self.tx.subscribe()
    }
}

pub fn hub() -> &'static EventHub {
    static HUB: OnceLock<EventHub> = OnceLock::new();
    HUB.get_or_init(EventHub::new)
}

/// Execution context passed into every `Code` and `Agent` node.
#[derive(Clone)]
pub struct NodeCtx {
    pub run_id: String,
    pub graph_id: String,
    pub state: String,
    pub instance: InstanceVec,
    pub work_root: PathBuf,
    pub bus: ScalarBus,
    pub produced: BTreeMap<String, Vec<InstanceVec>>,
}

impl NodeCtx {
    /// Canonical output directory for this `(state, instance)`.
    pub fn out_dir(&self) -> PathBuf {
        let dir = stage_dir(&self.work_root, &self.state, &self.instance);
        let _ = std::fs::create_dir_all(&dir);
        dir
    }

    /// Reads the single latest artifact directory of producer `stage` visible to this node.
    pub fn dir(&self, stage: &str) -> Option<PathBuf> {
        let list = self.produced.get(stage)?;
        // Prefer instance sharing the longest prefix with our own instance vector.
        let mut best: Option<&InstanceVec> = None;
        let mut best_prefix = 0usize;
        for cand in list {
            let pref = cand
                .iter()
                .zip(self.instance.iter())
                .take_while(|(a, b)| a == b)
                .count();
            if best.is_none() || pref >= best_prefix {
                best = Some(cand);
                best_prefix = pref;
            }
        }
        best.map(|v| stage_dir(&self.work_root, stage, v))
    }

    pub fn emit(&self, kind: &str, msg: impl Into<String>) {
        hub().emit(&self.run_id, &self.graph_id, &self.state, kind, msg);
    }
}

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Domain-provided executors for `Code` and `Agent` leaves.
pub trait FactoryExecutor: Send + Sync {
    fn run_code<'a>(&'a self, handler: &'a str, ctx: &'a mut NodeCtx) -> BoxFuture<'a, Result<()>>;

    fn run_agent<'a>(
        &'a self,
        role: &'a str,
        contract: &'a str,
        tools: &'a [String],
        max_steps: u32,
        ctx: &'a NodeCtx,
    ) -> BoxFuture<'a, Result<AgentOutcome>>;
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AgentOutcome {
    pub summary: String,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub requests: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunSummary {
    pub run_id: String,
    pub graph_id: String,
    pub parent_run_id: String,
    pub title: String,
    pub state: String,
    pub status: String,
    pub note: String,
    pub requests: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub tokens: u64,
    pub started_at: i64,
    pub updated_at: i64,
    #[serde(default)]
    pub published_id: String,
    #[serde(default)]
    pub completed: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepLog {
    pub id: i64,
    pub state: String,
    pub instance: String,
    pub status: String,
    pub note: String,
    pub stamp: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunDetail {
    pub summary: RunSummary,
    pub bus: ScalarBus,
    pub produced: BTreeMap<String, Vec<InstanceVec>>,
    pub steps: Vec<StepLog>,
    pub children: Vec<RunSummary>,
}

fn cancelled_set() -> &'static Mutex<std::collections::HashSet<String>> {
    static SET: OnceLock<Mutex<std::collections::HashSet<String>>> = OnceLock::new();
    SET.get_or_init(Default::default)
}

pub fn cancel_run(run_id: &str) {
    if let Ok(mut set) = cancelled_set().lock() {
        set.insert(run_id.to_owned());
    }
}

pub fn is_cancelled(run_id: &str) -> bool {
    cancelled_set().lock().is_ok_and(|set| set.contains(run_id))
}

fn clear_cancel(run_id: &str) {
    if let Ok(mut set) = cancelled_set().lock() {
        set.remove(run_id);
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunResult {
    pub run_id: String,
    pub success: bool,
    pub paused: bool,
    pub final_state: String,
    pub bus: ScalarBus,
    pub work_root: PathBuf,
    pub requests: u64,
    pub tokens: u64,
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

/// Утверждает прогон, остановленный на шаге `WaitHuman`, чтобы `resume` продолжил выполнение.
pub fn approve_run(conn: &Connection, run_id: &str) -> Result<bool> {
    ensure_schema(conn)?;
    let row: Option<(String, String)> = conn
        .query_row(
            "SELECT status, bus FROM factory_runs WHERE run_id=?",
            [run_id],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .optional()?;
    let Some((status, bus_raw)) = row else {
        return Ok(false);
    };
    if status != "waiting_human" {
        return Ok(false);
    }
    let mut bus: ScalarBus = serde_json::from_str(&bus_raw).unwrap_or_default();
    bus.set_data("human_approved", Scalar::Bool(true));
    conn.execute(
        "UPDATE factory_runs SET status='approved', bus=?, note='Утверждено редактором', updated_at=? WHERE run_id=?",
        params![serde_json::to_string(&bus)?, Local::now().timestamp(), run_id],
    )?;
    Ok(true)
}

/// Сводка качества и телеметрии Тёмной Фабрики за период (с метки времени `since_secs`).
pub fn eval_stats(conn: &Connection, since_secs: i64) -> Result<EvalStats> {
    ensure_schema(conn)?;
    let mut stmt = conn.prepare(
        "SELECT graph_id, status, bus, requests, tokens FROM factory_runs WHERE started_at >= ?",
    )?;
    let mut st = EvalStats::default();
    let mut qa_iters_sum = 0usize;
    for row in stmt.query_map([since_secs], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, String>(1)?,
            r.get::<_, String>(2)?,
            r.get::<_, i64>(3)?,
            r.get::<_, i64>(4)?,
        ))
    })? {
        let (graph_id, status, bus_raw, req, tok) = row?;
        st.total_runs += 1;
        st.total_requests += req.max(0) as u64;
        st.total_tokens += tok.max(0) as u64;
        match status.as_str() {
            "done" => st.done_runs += 1,
            "rejected" => st.rejected_runs += 1,
            "error" | "interrupted" => st.error_runs += 1,
            "waiting_human" => st.waiting_runs += 1,
            _ => {}
        }
        if graph_id == "porf-newsroom" && status == "done" {
            st.newsroom_done += 1;
            let bus: ScalarBus = serde_json::from_str(&bus_raw).unwrap_or_default();
            let iters = bus
                .data
                .get("loop_iter")
                .and_then(|s| s.as_f64().ok())
                .map(|x| x as usize + 1)
                .unwrap_or(1);
            qa_iters_sum += iters;
            if iters <= 1 {
                st.first_pass_done += 1;
            }
        }
    }
    if st.newsroom_done > 0 {
        st.avg_qa_iters = qa_iters_sum as f64 / st.newsroom_done as f64;
    }
    Ok(st)
}

pub fn ensure_schema(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS factory_runs(
            run_id TEXT PRIMARY KEY,
            graph_id TEXT NOT NULL,
            title TEXT NOT NULL,
            state TEXT NOT NULL,
            status TEXT NOT NULL,
            bus TEXT NOT NULL,
            produced TEXT NOT NULL,
            note TEXT NOT NULL DEFAULT '',
            requests INTEGER NOT NULL DEFAULT 0,
            tokens INTEGER NOT NULL DEFAULT 0,
            started_at INTEGER NOT NULL,
            updated_at INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS factory_steps(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            state TEXT NOT NULL,
            instance TEXT NOT NULL,
            status TEXT NOT NULL,
            note TEXT NOT NULL,
            stamp INTEGER NOT NULL
        );",
    )?;
    for sql in [
        "ALTER TABLE factory_runs ADD COLUMN parent_run_id TEXT NOT NULL DEFAULT ''",
        "ALTER TABLE factory_runs ADD COLUMN input_tokens INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE factory_runs ADD COLUMN output_tokens INTEGER NOT NULL DEFAULT 0",
    ] {
        let _ = conn.execute(sql, []);
    }
    Ok(())
}

pub fn set_parent(conn: &Connection, run_id: &str, parent_run_id: &str) -> Result<()> {
    conn.execute(
        "UPDATE factory_runs SET parent_run_id=? WHERE run_id=?",
        params![parent_run_id, run_id],
    )?;
    Ok(())
}

pub fn rollup_children(conn: &Connection, parent_run_id: &str) -> Result<()> {
    let (req, in_t, out_t, tok): (i64, i64, i64, i64) = conn.query_row(
        "SELECT coalesce(sum(requests),0), coalesce(sum(input_tokens),0), coalesce(sum(output_tokens),0), coalesce(sum(tokens),0) FROM factory_runs WHERE parent_run_id=?",
        [parent_run_id],
        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
    )?;
    if req > 0 || tok > 0 {
        conn.execute(
            "UPDATE factory_runs SET requests=max(requests,?1), input_tokens=max(input_tokens,?2), output_tokens=max(output_tokens,?3), tokens=max(tokens,?4) WHERE run_id=?5",
            params![req, in_t, out_t, tok, parent_run_id],
        )?;
    }
    Ok(())
}

fn map_summary(r: &rusqlite::Row) -> rusqlite::Result<RunSummary> {
    let pub_id: String = r
        .get::<_, Option<String>>(13)
        .unwrap_or(None)
        .unwrap_or_default();
    let prod_raw: String = r
        .get::<_, Option<String>>(14)
        .unwrap_or(None)
        .unwrap_or_default();
    let completed: Vec<String> =
        serde_json::from_str::<BTreeMap<String, serde_json::Value>>(&prod_raw)
            .map(|m| m.into_keys().collect())
            .unwrap_or_default();
    Ok(RunSummary {
        run_id: r.get(0)?,
        graph_id: r.get(1)?,
        parent_run_id: r.get(2)?,
        title: r.get(3)?,
        state: r.get(4)?,
        status: r.get(5)?,
        note: r.get(6)?,
        requests: r.get::<_, i64>(7)?.max(0) as u64,
        input_tokens: r.get::<_, i64>(8)?.max(0) as u64,
        output_tokens: r.get::<_, i64>(9)?.max(0) as u64,
        tokens: r.get::<_, i64>(10)?.max(0) as u64,
        started_at: r.get(11)?,
        updated_at: r.get(12)?,
        published_id: pub_id,
        completed,
    })
}

pub fn list_runs(conn: &Connection, limit: usize) -> Result<Vec<RunSummary>> {
    ensure_schema(conn)?;
    let mut stmt = conn.prepare(
        "SELECT run_id,graph_id,parent_run_id,title,state,status,note,requests,input_tokens,output_tokens,tokens,started_at,updated_at,
                coalesce(json_extract(bus,'$.data.published_id'),''), produced
         FROM factory_runs ORDER BY updated_at DESC LIMIT ?",
    )?;
    let rows = stmt
        .query_map([limit as i64], map_summary)?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

pub fn get_run(conn: &Connection, run_id: &str) -> Result<Option<RunDetail>> {
    ensure_schema(conn)?;
    let row: Option<(RunSummary, String, String)> = conn
        .query_row(
            "SELECT run_id,graph_id,parent_run_id,title,state,status,note,requests,input_tokens,output_tokens,tokens,started_at,updated_at,
                    coalesce(json_extract(bus,'$.data.published_id'),''), produced, bus
             FROM factory_runs WHERE run_id=?",
            [run_id],
            |r| Ok((map_summary(r)?, r.get(15)?, r.get(14)?)),
        )
        .optional()?;
    let Some((summary, bus_raw, prod_raw)) = row else {
        return Ok(None);
    };
    let mut st_stmt = conn.prepare(
        "SELECT id,state,instance,status,note,stamp FROM factory_steps WHERE run_id=? ORDER BY id ASC",
    )?;
    let steps = st_stmt
        .query_map([run_id], |r| {
            Ok(StepLog {
                id: r.get(0)?,
                state: r.get(1)?,
                instance: r.get(2)?,
                status: r.get(3)?,
                note: r.get(4)?,
                stamp: r.get(5)?,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let mut ch_stmt = conn.prepare(
        "SELECT run_id,graph_id,parent_run_id,title,state,status,note,requests,input_tokens,output_tokens,tokens,started_at,updated_at,
                coalesce(json_extract(bus,'$.data.published_id'),''), produced
         FROM factory_runs WHERE parent_run_id=? ORDER BY started_at ASC",
    )?;
    let children = ch_stmt
        .query_map([run_id], map_summary)?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(Some(RunDetail {
        summary,
        bus: serde_json::from_str(&bus_raw).unwrap_or_default(),
        produced: serde_json::from_str(&prod_raw).unwrap_or_default(),
        steps,
        children,
    }))
}

pub fn is_done(conn: &Connection, run_id: &str) -> Result<bool> {
    ensure_schema(conn)?;
    let status: Option<String> = conn
        .query_row(
            "SELECT status FROM factory_runs WHERE run_id=?",
            [run_id],
            |r| r.get(0),
        )
        .optional()?;
    Ok(status.as_deref() == Some("done"))
}

fn open_db(db_path: &Path) -> Result<Connection> {
    static INIT: OnceLock<Mutex<std::collections::HashSet<PathBuf>>> = OnceLock::new();
    let conn = Connection::open(db_path)?;
    conn.busy_timeout(std::time::Duration::from_secs(5))?;
    let key = db_path
        .canonicalize()
        .unwrap_or_else(|_| db_path.to_path_buf());
    let mut done = INIT
        .get_or_init(|| Mutex::new(std::collections::HashSet::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if !done.contains(&key) {
        let _ = conn.execute_batch("PRAGMA journal_mode=WAL;");
        ensure_schema(&conn)?;
        done.insert(key);
    }
    Ok(conn)
}

/// Помечает незавершённые `running`-прогоны как `interrupted` при запуске/остановке сервера.
pub fn mark_interrupted(conn: &Connection) -> Result<usize> {
    ensure_schema(conn)?;
    let n = conn.execute(
        "UPDATE factory_runs SET status='interrupted', note='Прервано перезапуском сервера', updated_at=? WHERE status='running'",
        [Local::now().timestamp()],
    )?;
    Ok(n)
}

#[allow(clippy::too_many_arguments)]
fn persist_run(
    db_path: &Path,
    run_id: &str,
    graph_id: &str,
    title: &str,
    state: &str,
    status: &str,
    bus: &ScalarBus,
    produced: &BTreeMap<String, Vec<InstanceVec>>,
    note: &str,
    requests: u64,
    input_tokens: u64,
    output_tokens: u64,
) -> Result<()> {
    let conn = open_db(db_path)?;
    let now = Local::now().timestamp();
    let tokens = input_tokens + output_tokens;
    conn.execute(
        "INSERT INTO factory_runs(run_id,graph_id,title,state,status,bus,produced,note,requests,input_tokens,output_tokens,tokens,started_at,updated_at)
         VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?13)
         ON CONFLICT(run_id) DO UPDATE SET
           state=excluded.state,
           status=excluded.status,
           bus=excluded.bus,
           produced=excluded.produced,
           note=excluded.note,
           requests=excluded.requests,
           input_tokens=excluded.input_tokens,
           output_tokens=excluded.output_tokens,
           tokens=excluded.tokens,
           updated_at=excluded.updated_at",
        params![
            run_id,
            graph_id,
            title,
            state,
            status,
            serde_json::to_string(bus)?,
            serde_json::to_string(produced)?,
            note,
            requests as i64,
            input_tokens as i64,
            output_tokens as i64,
            tokens as i64,
            now
        ],
    )?;
    Ok(())
}

fn log_step(
    db_path: &Path,
    run_id: &str,
    state: &str,
    instance: &[usize],
    status: &str,
    note: &str,
) {
    if let Ok(conn) = open_db(db_path) {
        let _ = conn.execute(
            "INSERT INTO factory_steps(run_id,state,instance,status,note,stamp) VALUES(?,?,?,?,?,?)",
            params![
                run_id,
                state,
                serde_json::to_string(instance).unwrap_or_default(),
                status,
                note,
                Local::now().timestamp()
            ],
        );
    }
}

/// Runs (or resumes) a statically verified `FactoryGraph` to completion.
pub async fn run_graph(
    graph: Arc<FactoryGraph>,
    executor: Arc<dyn FactoryExecutor>,
    run_id: String,
    title: String,
    initial_bus: ScalarBus,
    work_root: PathBuf,
    db_path: PathBuf,
) -> Result<RunResult> {
    check::analyze(&graph)?;
    for input in &graph.inputs {
        if input.required {
            ensure!(
                initial_bus.config.contains_key(&input.name),
                "Отсутствует обязательный аргумент фабрики config.{}",
                input.name
            );
        }
    }
    std::fs::create_dir_all(&work_root)?;

    clear_cancel(&run_id);
    // Resume from persisted state if present and incomplete.
    let (mut cur_state, mut bus, mut produced, mut requests, mut input_tokens, mut output_tokens) = {
        let conn = open_db(&db_path)?;
        let saved: Option<(String, String, String, String, i64, i64, i64)> = conn
            .query_row(
                "SELECT state,status,bus,produced,requests,input_tokens,output_tokens FROM factory_runs WHERE run_id=?",
                [&run_id],
                |r| {
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        r.get(3)?,
                        r.get(4)?,
                        r.get(5)?,
                        r.get(6)?,
                    ))
                },
            )
            .optional()?;
        if let Some((st, status, b_raw, p_raw, req, in_t, out_t)) = saved
            && status != "done"
        {
            (
                st,
                serde_json::from_str::<ScalarBus>(&b_raw).unwrap_or(initial_bus),
                serde_json::from_str::<BTreeMap<String, Vec<InstanceVec>>>(&p_raw)
                    .unwrap_or_default(),
                req.max(0) as u64,
                in_t.max(0) as u64,
                out_t.max(0) as u64,
            )
        } else {
            (graph.initial.clone(), initial_bus, BTreeMap::new(), 0, 0, 0)
        }
    };

    hub().emit(
        &run_id,
        &graph.id,
        &cur_state,
        "run_started",
        format!("Запуск фабрики: {title}"),
    );

    let res = execute_scope(
        graph.clone(),
        executor,
        &run_id,
        &title,
        &mut cur_state,
        Vec::new(),
        &mut bus,
        &mut produced,
        &mut requests,
        &mut input_tokens,
        &mut output_tokens,
        &work_root,
        &db_path,
        true,
    )
    .await;

    let tokens = input_tokens + output_tokens;
    match res {
        Ok(ScopeOutcome::Paused(prompt)) => {
            persist_run(
                &db_path,
                &run_id,
                &graph.id,
                &title,
                &cur_state,
                "waiting_human",
                &bus,
                &produced,
                &prompt,
                requests,
                input_tokens,
                output_tokens,
            )?;
            hub().emit(&run_id, &graph.id, &cur_state, "waiting_human", &prompt);
            Ok(RunResult {
                run_id,
                success: false,
                paused: true,
                final_state: cur_state,
                bus,
                work_root,
                requests,
                tokens,
            })
        }
        Ok(ScopeOutcome::Done(success)) => {
            let status = if success { "done" } else { "rejected" };
            let note = if success {
                "Готово"
            } else {
                bus.data
                    .get("reject_reason")
                    .and_then(Scalar::as_str)
                    .unwrap_or("Отклонено ОТК")
            }
            .to_owned();
            persist_run(
                &db_path,
                &run_id,
                &graph.id,
                &title,
                &cur_state,
                status,
                &bus,
                &produced,
                &note,
                requests,
                input_tokens,
                output_tokens,
            )?;
            hub().emit(&run_id, &graph.id, &cur_state, status, &note);
            Ok(RunResult {
                run_id,
                success,
                paused: false,
                final_state: cur_state,
                bus,
                work_root,
                requests,
                tokens,
            })
        }
        Err(e) => {
            let cancelled = is_cancelled(&run_id);
            clear_cancel(&run_id);
            let status = if cancelled { "cancelled" } else { "error" };
            let msg = if cancelled {
                "Отменено вручную".to_owned()
            } else {
                e.to_string()
            };
            let _ = persist_run(
                &db_path,
                &run_id,
                &graph.id,
                &title,
                &cur_state,
                status,
                &bus,
                &produced,
                &msg,
                requests,
                input_tokens,
                output_tokens,
            );
            hub().emit(&run_id, &graph.id, &cur_state, status, &msg);
            Err(e)
        }
    }
}

enum ScopeOutcome {
    Done(bool),
    Paused(String),
}

#[allow(clippy::too_many_arguments)]
fn execute_scope<'a>(
    graph: Arc<FactoryGraph>,
    executor: Arc<dyn FactoryExecutor>,
    run_id: &'a str,
    title: &'a str,
    cur_state: &'a mut String,
    instance: InstanceVec,
    bus: &'a mut ScalarBus,
    produced: &'a mut BTreeMap<String, Vec<InstanceVec>>,
    requests: &'a mut u64,
    input_tokens: &'a mut u64,
    output_tokens: &'a mut u64,
    work_root: &'a Path,
    db_path: &'a Path,
    top_level: bool,
) -> BoxFuture<'a, Result<ScopeOutcome>> {
    Box::pin(async move {
        let mut guard_steps = 0usize;
        loop {
            ensure!(!is_cancelled(run_id), "Прогон отменён вручную");
            guard_steps += 1;
            ensure!(
                guard_steps <= 256,
                "Превышен лимит переходов в графе '{}' (возможен цикл без Loop)",
                graph.id
            );

            let def = graph
                .get(cur_state)
                .with_context(|| format!("Неизвестное состояние '{cur_state}'"))?
                .clone();

            if top_level {
                persist_run(
                    db_path,
                    run_id,
                    &graph.id,
                    title,
                    &def.name,
                    "running",
                    bus,
                    produced,
                    "",
                    *requests,
                    *input_tokens,
                    *output_tokens,
                )?;
            }

            match def.kind {
                StateKind::Final { success } => {
                    log_step(
                        db_path,
                        run_id,
                        &def.name,
                        &instance,
                        if success { "done" } else { "rejected" },
                        "",
                    );
                    return Ok(ScopeOutcome::Done(success));
                }
                StateKind::WaitHuman { prompt, next } => {
                    let approved =
                        matches!(bus.data.get("human_approved"), Some(Scalar::Bool(true)));
                    if approved {
                        bus.data.remove("human_approved");
                        log_step(
                            db_path,
                            run_id,
                            &def.name,
                            &instance,
                            "done",
                            "Утверждено человеком",
                        );
                        *cur_state = next;
                    } else {
                        log_step(
                            db_path,
                            run_id,
                            &def.name,
                            &instance,
                            "waiting_human",
                            &prompt,
                        );
                        return Ok(ScopeOutcome::Paused(prompt));
                    }
                }
                StateKind::Code {
                    handler,
                    contract: _,
                    next,
                    ..
                } => {
                    hub().emit(
                        run_id,
                        &graph.id,
                        &def.name,
                        "step",
                        format!("Выполняется {handler}"),
                    );
                    let mut ctx = NodeCtx {
                        run_id: run_id.to_owned(),
                        graph_id: graph.id.clone(),
                        state: def.name.clone(),
                        instance: instance.clone(),
                        work_root: work_root.to_path_buf(),
                        bus: bus.clone(),
                        produced: produced.clone(),
                    };
                    executor.run_code(&handler, &mut ctx).await?;
                    *bus = ctx.bus;
                    produced
                        .entry(def.name.clone())
                        .or_default()
                        .push(instance.clone());
                    log_step(db_path, run_id, &def.name, &instance, "done", &handler);
                    *cur_state = next;
                }
                StateKind::Agent {
                    role,
                    contract,
                    tools,
                    max_steps,
                    next,
                } => {
                    hub().emit(
                        run_id,
                        &graph.id,
                        &def.name,
                        "agent",
                        format!("Агент [{role}] в работе"),
                    );
                    let ctx = NodeCtx {
                        run_id: run_id.to_owned(),
                        graph_id: graph.id.clone(),
                        state: def.name.clone(),
                        instance: instance.clone(),
                        work_root: work_root.to_path_buf(),
                        bus: bus.clone(),
                        produced: produced.clone(),
                    };
                    let outcome = executor
                        .run_agent(&role, &contract, &tools, max_steps, &ctx)
                        .await?;
                    *requests += outcome.requests;
                    *input_tokens += outcome.input_tokens;
                    *output_tokens += outcome.output_tokens;
                    produced
                        .entry(def.name.clone())
                        .or_default()
                        .push(instance.clone());
                    log_step(
                        db_path,
                        run_id,
                        &def.name,
                        &instance,
                        "done",
                        &outcome.summary,
                    );
                    *cur_state = next;
                }
                StateKind::Check {
                    expr,
                    on_true,
                    on_false,
                } => {
                    let ok = guard::eval_bool(&expr, bus)?;
                    log_step(
                        db_path,
                        run_id,
                        &def.name,
                        &instance,
                        "done",
                        &format!("{expr} => {ok}"),
                    );
                    *cur_state = if ok { on_true } else { on_false };
                }
                StateKind::Switch { branches } => {
                    let mut chosen = None;
                    for br in branches {
                        let matched = match &br.guard {
                            Some(g) => guard::eval_bool(g, bus)?,
                            None => true,
                        };
                        if matched {
                            chosen = Some(br.target);
                            break;
                        }
                    }
                    let target = chosen.with_context(|| {
                        format!("Ни один guard не сработал в Switch '{}'", def.name)
                    })?;
                    log_step(
                        db_path,
                        run_id,
                        &def.name,
                        &instance,
                        "done",
                        &format!("-> {target}"),
                    );
                    *cur_state = target;
                }
                StateKind::Loop {
                    body_entry,
                    max_iters,
                    exit_guard,
                    next,
                } => {
                    let start_iter = bus.retries.get(&def.name).copied().unwrap_or(0) as usize;
                    for iter in start_iter..max_iters {
                        let mut sub_state = body_entry.clone();
                        let mut sub_vec = instance.clone();
                        sub_vec.push(iter);
                        bus.set_data("loop_iter", Scalar::Int(iter as i64));
                        hub().emit(
                            run_id,
                            &graph.id,
                            &def.name,
                            "loop",
                            format!("Итерация {}/{}", iter + 1, max_iters),
                        );
                        let sub_out = execute_scope(
                            graph.clone(),
                            executor.clone(),
                            run_id,
                            title,
                            &mut sub_state,
                            sub_vec,
                            bus,
                            produced,
                            requests,
                            input_tokens,
                            output_tokens,
                            work_root,
                            db_path,
                            false,
                        )
                        .await?;
                        if let ScopeOutcome::Paused(p) = sub_out {
                            return Ok(ScopeOutcome::Paused(p));
                        }
                        bus.bump_retry(&def.name);
                        if top_level {
                            let _ = persist_run(
                                db_path,
                                run_id,
                                &graph.id,
                                title,
                                &def.name,
                                "running",
                                bus,
                                produced,
                                &format!("Итерация {}/{} завершена", iter + 1, max_iters),
                                *requests,
                                *input_tokens,
                                *output_tokens,
                            );
                        }
                        if let Some(ref g) = exit_guard
                            && guard::eval_bool(g, bus)?
                        {
                            break;
                        }
                    }
                    bus.retries.remove(&def.name);
                    *cur_state = next;
                }
            }
        }
    })
}

/// Helper to read a JSON file from a stage directory if present.
pub fn read_stage_json<T: serde::de::DeserializeOwned>(dir: &Path, file: &str) -> Result<T> {
    let raw = std::fs::read_to_string(dir.join(file))?;
    Ok(serde_json::from_str(&raw)?)
}

/// Helper to write a JSON file atomically into a stage directory.
pub fn write_stage_json<T: Serialize>(dir: &Path, file: &str, value: &T) -> Result<()> {
    Ok(crate::atomic::write_json(&dir.join(file), value)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct NoopExec;
    impl FactoryExecutor for NoopExec {
        fn run_code<'a>(
            &'a self,
            _handler: &'a str,
            _ctx: &'a mut NodeCtx,
        ) -> BoxFuture<'a, Result<()>> {
            Box::pin(async { Ok(()) })
        }
        fn run_agent<'a>(
            &'a self,
            _role: &'a str,
            _contract: &'a str,
            _tools: &'a [String],
            _max_steps: u32,
            _ctx: &'a NodeCtx,
        ) -> BoxFuture<'a, Result<AgentOutcome>> {
            Box::pin(async { Ok(AgentOutcome::default()) })
        }
    }

    #[tokio::test]
    async fn wait_human_pauses_then_resumes_after_approval() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("porf-hitl-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let db_path = dir.join("test.sqlite");
        let work = dir.join("work");
        let g = Arc::new(
            FactoryGraph::new("hitl-test", "review")
                .state(
                    "review",
                    StateKind::WaitHuman {
                        prompt: "Confirm publish".into(),
                        next: "done".into(),
                    },
                )
                .state("done", StateKind::Final { success: true }),
        );
        let exec = Arc::new(NoopExec);
        let first = run_graph(
            g.clone(),
            exec.clone(),
            "run-hitl-1".into(),
            "Test HITL".into(),
            ScalarBus::default(),
            work.clone(),
            db_path.clone(),
        )
        .await?;
        assert!(first.paused);
        assert!(!first.success);
        assert_eq!(first.final_state, "review");

        let conn = Connection::open(&db_path)?;
        assert!(approve_run(&conn, "run-hitl-1")?);
        drop(conn);

        let second = run_graph(
            g,
            exec,
            "run-hitl-1".into(),
            "Test HITL".into(),
            ScalarBus::default(),
            work,
            db_path,
        )
        .await?;
        assert!(!second.paused);
        assert!(second.success);
        assert_eq!(second.final_state, "done");
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
