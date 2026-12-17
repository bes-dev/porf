//! Resumable Run-to-Completion (RTC) executor for `FactoryGraph` with SQLite persistence
//! and a live broadcast event bus for UI streaming.

use super::check;
use super::guard::{self, Scalar, ScalarBus};
use super::ir::{FactoryGraph, InstanceVec, NodePolicy, StateKind, stage_dir};
use anyhow::{Context, Result, bail, ensure};
use chrono::Local;
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{
    Arc, Mutex, OnceLock,
    atomic::{AtomicBool, Ordering},
};
use std::time::{Duration, Instant};
use tokio::sync::{Notify, broadcast};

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

/// Cooperative + reactive cancellation handle propagated into every node and LLM/ACP call.
#[derive(Clone, Default)]
pub struct CancelSignal {
    flag: Arc<AtomicBool>,
    notify: Arc<Notify>,
}

impl CancelSignal {
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }

    pub async fn cancelled(&self) {
        if self.is_cancelled() {
            return;
        }
        loop {
            let notified = self.notify.notified();
            if self.is_cancelled() {
                return;
            }
            notified.await;
            if self.is_cancelled() {
                return;
            }
        }
    }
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
    pub cancel: CancelSignal,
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
    #[serde(default)]
    pub duration_ms: i64,
    #[serde(default)]
    pub attempt: i64,
    #[serde(default)]
    pub artifact_hash: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunDetail {
    pub summary: RunSummary,
    pub bus: ScalarBus,
    pub produced: BTreeMap<String, Vec<InstanceVec>>,
    pub steps: Vec<StepLog>,
    pub children: Vec<RunSummary>,
}

fn cancel_signals() -> &'static Mutex<BTreeMap<String, CancelSignal>> {
    static MAP: OnceLock<Mutex<BTreeMap<String, CancelSignal>>> = OnceLock::new();
    MAP.get_or_init(Default::default)
}

pub fn cancel_signal(run_id: &str) -> CancelSignal {
    let mut map = cancel_signals().lock().unwrap_or_else(|e| e.into_inner());
    map.entry(run_id.to_owned()).or_default().clone()
}

pub fn cancel_run(run_id: &str) {
    let sig = cancel_signal(run_id);
    sig.cancel();
}

/// Signals immediate cancellation to all currently active runs (used on graceful shutdown).
pub fn cancel_all_active() {
    if let Ok(map) = cancel_signals().lock() {
        for sig in map.values() {
            sig.cancel();
        }
    }
}

pub fn is_cancelled(run_id: &str) -> bool {
    cancel_signals()
        .lock()
        .is_ok_and(|map| map.get(run_id).is_some_and(CancelSignal::is_cancelled))
}

fn reset_cancel(run_id: &str) -> CancelSignal {
    let mut map = cancel_signals().lock().unwrap_or_else(|e| e.into_inner());
    let sig = CancelSignal::default();
    map.insert(run_id.to_owned(), sig.clone());
    sig
}

fn clear_cancel(run_id: &str) {
    if let Ok(mut map) = cancel_signals().lock() {
        map.remove(run_id);
    }
}

/// Time-travel replay: rewinds a finished/failed/interrupted/waiting run back to `target_state`,
/// pruning only downstream `produced` artifacts so upstream verified stages (e.g. Source Vault)
/// are preserved and reused on the next `run_graph` call.
pub fn rewind_run(
    conn: &Connection,
    graph: &FactoryGraph,
    run_id: &str,
    target_state: &str,
) -> Result<()> {
    ensure_schema(conn)?;
    ensure!(
        graph.states.contains_key(target_state),
        "Состояние '{target_state}' не найдено в графе '{}'",
        graph.id
    );
    let inner_loops = check::loop_body_states(graph);
    if let Some(enclosing) = inner_loops.get(target_state) {
        bail!(
            "Этап '{target_state}' находится внутри цикла '{enclosing}': делайте перезапуск с этапа '{enclosing}'"
        );
    }
    let row: Option<(String, String, String, String)> = conn
        .query_row(
            "SELECT graph_id, status, bus, produced FROM factory_runs WHERE run_id=?",
            [run_id],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
        )
        .optional()?;
    let Some((gid, status, bus_raw, prod_raw)) = row else {
        bail!("Прогон '{run_id}' не найден");
    };
    ensure!(
        gid == graph.id,
        "Прогон '{run_id}' принадлежит графу '{gid}', а не '{}'",
        graph.id
    );
    ensure!(
        status != "running",
        "Сначала остановите активный прогон '{run_id}', затем делайте перезапуск с этапа"
    );
    let downstream = check::downstream_states(graph, target_state);
    let mut bus: ScalarBus = serde_json::from_str(&bus_raw).unwrap_or_default();
    let mut produced: BTreeMap<String, Vec<InstanceVec>> =
        serde_json::from_str(&prod_raw).unwrap_or_default();
    for st in &downstream {
        produced.remove(st);
        bus.retries.remove(st);
        let stage_path = Path::new("var/factory").join(run_id).join(st);
        if stage_path.is_dir() {
            let _ = std::fs::remove_dir_all(&stage_path);
        }
    }
    if target_state == graph.initial {
        let vault = Path::new("var/factory").join(run_id).join("vault");
        if vault.is_dir() {
            let _ = std::fs::remove_dir_all(&vault);
        }
    }
    bus.data.remove("human_approved");
    bus.data.remove("reject_reason");
    let now = Local::now().timestamp();
    conn.execute(
        "UPDATE factory_runs SET state=?1, status='rewound', bus=?2, produced=?3, note=?4, updated_at=?5 WHERE run_id=?6",
        params![
            target_state,
            serde_json::to_string(&bus)?,
            serde_json::to_string(&produced)?,
            format!("Перезапуск с этапа {target_state}"),
            now,
            run_id
        ],
    )?;
    conn.execute(
        "INSERT INTO factory_steps(run_id,state,instance,status,note,stamp,duration_ms,attempt,artifact_hash) VALUES(?,?,'[]','rewind',?,?,0,1,'')",
        params![run_id, target_state, format!("Откат к этапу {target_state}"), now],
    )?;
    Ok(())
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
        "ALTER TABLE factory_runs ADD COLUMN graph_version INTEGER NOT NULL DEFAULT 1",
        "ALTER TABLE factory_steps ADD COLUMN duration_ms INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE factory_steps ADD COLUMN attempt INTEGER NOT NULL DEFAULT 1",
        "ALTER TABLE factory_steps ADD COLUMN artifact_hash TEXT NOT NULL DEFAULT ''",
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
        "SELECT id,state,instance,status,note,stamp,duration_ms,attempt,artifact_hash FROM factory_steps WHERE run_id=? ORDER BY id ASC",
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
                duration_ms: r.get(6)?,
                attempt: r.get(7)?,
                artifact_hash: r.get(8)?,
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
    graph_version: u32,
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
        "INSERT INTO factory_runs(run_id,graph_id,graph_version,title,state,status,bus,produced,note,requests,input_tokens,output_tokens,tokens,started_at,updated_at)
         VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?14)
         ON CONFLICT(run_id) DO UPDATE SET
           graph_version=excluded.graph_version,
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
            i64::from(graph_version),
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

#[allow(clippy::too_many_arguments)]
fn log_step(
    db_path: &Path,
    run_id: &str,
    state: &str,
    instance: &[usize],
    status: &str,
    note: &str,
    duration_ms: u64,
    attempt: u32,
    artifact_hash: &str,
) {
    if let Ok(conn) = open_db(db_path) {
        let _ = conn.execute(
            "INSERT INTO factory_steps(run_id,state,instance,status,note,stamp,duration_ms,attempt,artifact_hash) VALUES(?,?,?,?,?,?,?,?,?)",
            params![
                run_id,
                state,
                serde_json::to_string(instance).unwrap_or_default(),
                status,
                note,
                Local::now().timestamp(),
                duration_ms as i64,
                i64::from(attempt),
                artifact_hash
            ],
        );
    }
}

/// Validates declarative `NodePolicy` artifact contracts and computes a deterministic SHA-256
/// digest over the files produced in `dir`.
fn verify_and_hash_artifacts(dir: &Path, policy: &NodePolicy, state: &str) -> Result<String> {
    for file in &policy.required_files {
        let p = dir.join(file);
        let meta = std::fs::metadata(&p).with_context(|| {
            format!("Нарушен контракт узла '{state}': отсутствует обязательный файл '{file}'")
        })?;
        ensure!(
            meta.len() > 0,
            "Нарушен контракт узла '{state}': обязательный файл '{file}' пуст"
        );
    }
    for spec in &policy.required_json_keys {
        let Some((file, key)) = spec.split_once(':') else {
            continue;
        };
        let p = dir.join(file);
        let raw = std::fs::read_to_string(&p).with_context(|| {
            format!(
                "Нарушен контракт узла '{state}': не найден JSON-файл '{file}' для ключа '{key}'"
            )
        })?;
        let val: serde_json::Value = serde_json::from_str(&raw).with_context(|| {
            format!("Нарушен контракт узла '{state}': невалидный JSON в '{file}'")
        })?;
        let has_key = val
            .as_object()
            .and_then(|o| o.get(key))
            .is_some_and(|v| !v.is_null());
        ensure!(
            has_key,
            "Нарушен контракт узла '{state}': в '{file}' отсутствует обязательный ключ '{key}'"
        );
    }
    if !dir.is_dir() {
        return Ok(String::new());
    }
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    entries.sort();
    if entries.is_empty() {
        return Ok(String::new());
    }
    let mut h = Sha256::new();
    for p in entries {
        if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
            h.update(name.as_bytes());
            h.update([0]);
        }
        if let Ok(bytes) = std::fs::read(&p) {
            h.update(&bytes);
            h.update([0]);
        }
    }
    let hex = format!("{:x}", h.finalize());
    Ok(hex[..12].to_owned())
}

async fn sleep_cancelable(dur: Duration, cancel: &CancelSignal) -> bool {
    tokio::select! {
        _ = tokio::time::sleep(dur) => false,
        _ = cancel.cancelled() => true,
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

    let cancel = reset_cancel(&run_id);
    // Resume from persisted state if present and incomplete.
    let (mut cur_state, mut bus, mut produced, mut requests, mut input_tokens, mut output_tokens) = {
        let conn = open_db(&db_path)?;
        struct SavedRun {
            state: String,
            status: String,
            bus: String,
            produced: String,
            req: i64,
            in_t: i64,
            out_t: i64,
            ver: i64,
        }
        let saved: Option<SavedRun> = conn
            .query_row(
                "SELECT state,status,bus,produced,requests,input_tokens,output_tokens,graph_version FROM factory_runs WHERE run_id=?",
                [&run_id],
                |r| {
                    Ok(SavedRun {
                        state: r.get(0)?,
                        status: r.get(1)?,
                        bus: r.get(2)?,
                        produced: r.get(3)?,
                        req: r.get(4)?,
                        in_t: r.get(5)?,
                        out_t: r.get(6)?,
                        ver: r.get(7)?,
                    })
                },
            )
            .optional()?;
        if let Some(s) = saved
            && s.status != "done"
        {
            if s.ver as u32 != graph.version {
                ensure!(
                    graph.states.contains_key(&s.state),
                    "Несовместимая версия графа '{}': прогон сохранён на v{} в состоянии '{}', которого нет в v{}",
                    graph.id,
                    s.ver,
                    s.state,
                    graph.version
                );
                hub().emit(
                    &run_id,
                    &graph.id,
                    &s.state,
                    "version_notice",
                    format!(
                        "Возобновление прогона v{} на графе v{}",
                        s.ver, graph.version
                    ),
                );
            }
            (
                s.state,
                serde_json::from_str::<ScalarBus>(&s.bus).unwrap_or(initial_bus),
                serde_json::from_str::<BTreeMap<String, Vec<InstanceVec>>>(&s.produced)
                    .unwrap_or_default(),
                s.req.max(0) as u64,
                s.in_t.max(0) as u64,
                s.out_t.max(0) as u64,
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
        cancel.clone(),
        true,
    )
    .await;

    let tokens = input_tokens + output_tokens;
    match res {
        Ok(ScopeOutcome::Paused(prompt)) => {
            clear_cancel(&run_id);
            persist_run(
                &db_path,
                &run_id,
                &graph.id,
                graph.version,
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
            clear_cancel(&run_id);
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
                graph.version,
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
            let cancelled = cancel.is_cancelled() || is_cancelled(&run_id);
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
                graph.version,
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
    cancel: CancelSignal,
    top_level: bool,
) -> BoxFuture<'a, Result<ScopeOutcome>> {
    Box::pin(async move {
        let mut guard_steps = 0usize;
        loop {
            ensure!(
                !cancel.is_cancelled() && !is_cancelled(run_id),
                "Прогон отменён вручную"
            );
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
                    graph.version,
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

            let policy = def.policy.clone();
            match def.kind {
                StateKind::Final { success } => {
                    log_step(
                        db_path,
                        run_id,
                        &def.name,
                        &instance,
                        if success { "done" } else { "rejected" },
                        "",
                        0,
                        1,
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
                            0,
                            1,
                            "",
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
                            0,
                            1,
                            "",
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
                    let max_attempts = policy.retries.saturating_add(1);
                    let base_backoff = if policy.backoff_ms > 0 {
                        policy.backoff_ms
                    } else {
                        500
                    };
                    let mut attempt = 0u32;
                    loop {
                        attempt += 1;
                        ensure!(!cancel.is_cancelled(), "Прогон отменён вручную");
                        hub().emit(
                            run_id,
                            &graph.id,
                            &def.name,
                            if attempt == 1 { "step" } else { "retry" },
                            if attempt == 1 {
                                format!("Выполняется {handler}")
                            } else {
                                format!("Повтор {attempt}/{max_attempts}: {handler}")
                            },
                        );
                        let started = Instant::now();
                        let mut ctx = NodeCtx {
                            run_id: run_id.to_owned(),
                            graph_id: graph.id.clone(),
                            state: def.name.clone(),
                            instance: instance.clone(),
                            work_root: work_root.to_path_buf(),
                            bus: bus.clone(),
                            produced: produced.clone(),
                            cancel: cancel.clone(),
                        };
                        let call = async {
                            if policy.timeout_secs > 0 {
                                tokio::time::timeout(
                                    Duration::from_secs(policy.timeout_secs),
                                    executor.run_code(&handler, &mut ctx),
                                )
                                .await
                                .map_err(|_| {
                                    anyhow::anyhow!(
                                        "Таймаут узла '{}' ({} с)",
                                        def.name,
                                        policy.timeout_secs
                                    )
                                })?
                            } else {
                                executor.run_code(&handler, &mut ctx).await
                            }
                        };
                        let res = tokio::select! {
                            r = call => r,
                            _ = cancel.cancelled() => Err(anyhow::anyhow!("Прогон отменён вручную")),
                        };
                        let dur_ms = started.elapsed().as_millis() as u64;
                        let validated = match res {
                            Ok(()) => {
                                let dir = stage_dir(work_root, &def.name, &instance);
                                verify_and_hash_artifacts(&dir, &policy, &def.name)
                            }
                            Err(e) => Err(e),
                        };
                        match validated {
                            Ok(hash) => {
                                *bus = ctx.bus;
                                produced
                                    .entry(def.name.clone())
                                    .or_default()
                                    .push(instance.clone());
                                log_step(
                                    db_path, run_id, &def.name, &instance, "done", &handler,
                                    dur_ms, attempt, &hash,
                                );
                                break;
                            }
                            Err(e) => {
                                if cancel.is_cancelled() || attempt >= max_attempts {
                                    log_step(
                                        db_path,
                                        run_id,
                                        &def.name,
                                        &instance,
                                        if cancel.is_cancelled() {
                                            "cancelled"
                                        } else {
                                            "error"
                                        },
                                        &e.to_string(),
                                        dur_ms,
                                        attempt,
                                        "",
                                    );
                                    return Err(e);
                                }
                                log_step(
                                    db_path,
                                    run_id,
                                    &def.name,
                                    &instance,
                                    "retry",
                                    &e.to_string(),
                                    dur_ms,
                                    attempt,
                                    "",
                                );
                                let wait = Duration::from_millis(
                                    base_backoff.saturating_mul(1u64 << (attempt - 1).min(6)),
                                );
                                if sleep_cancelable(wait, &cancel).await {
                                    bail!("Прогон отменён вручную");
                                }
                            }
                        }
                    }
                    *cur_state = next;
                }
                StateKind::Agent {
                    role,
                    contract,
                    tools,
                    max_steps,
                    next,
                } => {
                    let max_attempts = policy.retries.saturating_add(1);
                    let base_backoff = if policy.backoff_ms > 0 {
                        policy.backoff_ms
                    } else {
                        1000
                    };
                    let mut attempt = 0u32;
                    loop {
                        attempt += 1;
                        ensure!(!cancel.is_cancelled(), "Прогон отменён вручную");
                        hub().emit(
                            run_id,
                            &graph.id,
                            &def.name,
                            if attempt == 1 { "agent" } else { "retry" },
                            if attempt == 1 {
                                format!("Агент [{role}] в работе")
                            } else {
                                format!("Повтор {attempt}/{max_attempts}: агент [{role}]")
                            },
                        );
                        let started = Instant::now();
                        let ctx = NodeCtx {
                            run_id: run_id.to_owned(),
                            graph_id: graph.id.clone(),
                            state: def.name.clone(),
                            instance: instance.clone(),
                            work_root: work_root.to_path_buf(),
                            bus: bus.clone(),
                            produced: produced.clone(),
                            cancel: cancel.clone(),
                        };
                        let call = async {
                            if policy.timeout_secs > 0 {
                                tokio::time::timeout(
                                    Duration::from_secs(policy.timeout_secs),
                                    executor.run_agent(&role, &contract, &tools, max_steps, &ctx),
                                )
                                .await
                                .map_err(|_| {
                                    anyhow::anyhow!(
                                        "Таймаут агента '{}' ({} с)",
                                        def.name,
                                        policy.timeout_secs
                                    )
                                })?
                            } else {
                                executor
                                    .run_agent(&role, &contract, &tools, max_steps, &ctx)
                                    .await
                            }
                        };
                        let res = tokio::select! {
                            r = call => r,
                            _ = cancel.cancelled() => Err(anyhow::anyhow!("Прогон отменён вручную")),
                        };
                        let dur_ms = started.elapsed().as_millis() as u64;
                        let validated = match res {
                            Ok(outcome) => {
                                *requests += outcome.requests;
                                *input_tokens += outcome.input_tokens;
                                *output_tokens += outcome.output_tokens;
                                let dir = stage_dir(work_root, &def.name, &instance);
                                verify_and_hash_artifacts(&dir, &policy, &def.name)
                                    .map(|hash| (outcome, hash))
                            }
                            Err(e) => Err(e),
                        };
                        match validated {
                            Ok((outcome, hash)) => {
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
                                    dur_ms,
                                    attempt,
                                    &hash,
                                );
                                break;
                            }
                            Err(e) => {
                                if cancel.is_cancelled() || attempt >= max_attempts {
                                    log_step(
                                        db_path,
                                        run_id,
                                        &def.name,
                                        &instance,
                                        if cancel.is_cancelled() {
                                            "cancelled"
                                        } else {
                                            "error"
                                        },
                                        &e.to_string(),
                                        dur_ms,
                                        attempt,
                                        "",
                                    );
                                    return Err(e);
                                }
                                log_step(
                                    db_path,
                                    run_id,
                                    &def.name,
                                    &instance,
                                    "retry",
                                    &e.to_string(),
                                    dur_ms,
                                    attempt,
                                    "",
                                );
                                let wait = Duration::from_millis(
                                    base_backoff.saturating_mul(1u64 << (attempt - 1).min(6)),
                                );
                                if sleep_cancelable(wait, &cancel).await {
                                    bail!("Прогон отменён вручную");
                                }
                            }
                        }
                    }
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
                        0,
                        1,
                        "",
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
                        0,
                        1,
                        "",
                    );
                    *cur_state = target;
                }
                StateKind::Parallel {
                    branches,
                    min_success,
                    next,
                } => {
                    let required = if min_success == 0 {
                        branches.len()
                    } else {
                        min_success
                    };
                    let started = Instant::now();
                    hub().emit(
                        run_id,
                        &graph.id,
                        &def.name,
                        "parallel",
                        format!(
                            "Параллельный запуск {} веток (минимум {required})",
                            branches.len()
                        ),
                    );
                    let mut set = tokio::task::JoinSet::new();
                    for (idx, entry) in branches.iter().enumerate() {
                        let g = graph.clone();
                        let ex = executor.clone();
                        let rid = run_id.to_owned();
                        let ttl = title.to_owned();
                        let entry_name = entry.clone();
                        let mut sub_state = entry.clone();
                        let mut sub_vec = instance.clone();
                        sub_vec.push(idx);
                        let mut sub_bus = bus.clone();
                        let mut sub_prod = produced.clone();
                        let wr = work_root.to_path_buf();
                        let dbp = db_path.to_path_buf();
                        let cnl = cancel.clone();
                        set.spawn(async move {
                            let mut r = 0u64;
                            let mut it = 0u64;
                            let mut ot = 0u64;
                            let out = execute_scope(
                                g,
                                ex,
                                &rid,
                                &ttl,
                                &mut sub_state,
                                sub_vec,
                                &mut sub_bus,
                                &mut sub_prod,
                                &mut r,
                                &mut it,
                                &mut ot,
                                &wr,
                                &dbp,
                                cnl,
                                false,
                            )
                            .await;
                            (idx, entry_name, out, sub_bus, sub_prod, r, it, ot)
                        });
                    }
                    let base_data = bus.data.clone();
                    let mut ok_count = 0usize;
                    let mut last_err: Option<anyhow::Error> = None;
                    let mut paused_prompt: Option<String> = None;
                    while let Some(joined) = set.join_next().await {
                        let (_idx, entry, out, sub_bus, sub_prod, r, it, ot) = joined?;
                        *requests += r;
                        *input_tokens += it;
                        *output_tokens += ot;
                        for (k, vs) in sub_prod {
                            let target = produced.entry(k).or_default();
                            for v in vs {
                                if !target.contains(&v) {
                                    target.push(v);
                                }
                            }
                        }
                        match out {
                            Ok(ScopeOutcome::Done(true)) => {
                                ok_count += 1;
                                for (k, v) in sub_bus.data {
                                    if base_data.get(&k) != Some(&v) {
                                        bus.data.insert(k, v);
                                    }
                                }
                            }
                            Ok(ScopeOutcome::Done(false)) => {
                                hub().emit(
                                    run_id,
                                    &graph.id,
                                    &def.name,
                                    "parallel_branch",
                                    format!("Ветка '{entry}' завершена с отказом"),
                                );
                            }
                            Ok(ScopeOutcome::Paused(p)) => {
                                paused_prompt = Some(p);
                            }
                            Err(e) => {
                                hub().emit(
                                    run_id,
                                    &graph.id,
                                    &def.name,
                                    "parallel_branch",
                                    format!("Сбой ветки '{entry}': {e}"),
                                );
                                last_err = Some(e);
                            }
                        }
                    }
                    if let Some(p) = paused_prompt {
                        return Ok(ScopeOutcome::Paused(p));
                    }
                    let dur_ms = started.elapsed().as_millis() as u64;
                    if ok_count < required {
                        let msg = format!(
                            "Parallel '{}': успешно {ok_count}/{} (требуется {required}){}",
                            def.name,
                            branches.len(),
                            last_err
                                .as_ref()
                                .map(|e| format!(" — {e}"))
                                .unwrap_or_default()
                        );
                        log_step(
                            db_path, run_id, &def.name, &instance, "error", &msg, dur_ms, 1, "",
                        );
                        bail!(msg);
                    }
                    bus.set_data("parallel_ok", Scalar::Int(ok_count as i64));
                    log_step(
                        db_path,
                        run_id,
                        &def.name,
                        &instance,
                        "done",
                        &format!("Успешно {ok_count}/{}", branches.len()),
                        dur_ms,
                        1,
                        "",
                    );
                    *cur_state = next;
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
                            cancel.clone(),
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
                                graph.version,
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

    #[tokio::test]
    async fn node_policy_retries_and_validates_artifact_contract() -> Result<()> {
        struct FlakyExec(std::sync::atomic::AtomicU32);
        impl FactoryExecutor for FlakyExec {
            fn run_code<'a>(
                &'a self,
                _handler: &'a str,
                ctx: &'a mut NodeCtx,
            ) -> BoxFuture<'a, Result<()>> {
                Box::pin(async move {
                    let n = self.0.fetch_add(1, Ordering::SeqCst);
                    if n == 0 {
                        bail!("transient error");
                    }
                    // Second attempt writes valid contract file.
                    write_stage_json(&ctx.out_dir(), "out.json", &serde_json::json!({"ok": true}))?;
                    Ok(())
                })
            }
            fn run_agent<'a>(
                &'a self,
                _r: &'a str,
                _c: &'a str,
                _t: &'a [String],
                _m: u32,
                _ctx: &'a NodeCtx,
            ) -> BoxFuture<'a, Result<AgentOutcome>> {
                Box::pin(async { Ok(AgentOutcome::default()) })
            }
        }
        let dir = std::env::temp_dir().join(format!("porf-retry-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let g = Arc::new(
            FactoryGraph::new("retry-test", "work")
                .version(2)
                .state(
                    "work",
                    StateKind::Code {
                        handler: "work".into(),
                        contract: "produce out.json".into(),
                        next: "done".into(),
                        writes: vec![],
                    },
                )
                .policy(
                    "work",
                    NodePolicy {
                        retries: 2,
                        backoff_ms: 10,
                        timeout_secs: 5,
                        required_files: vec!["out.json".into()],
                        required_json_keys: vec!["out.json:ok".into()],
                    },
                )
                .state("done", StateKind::Final { success: true }),
        );
        let res = run_graph(
            g,
            Arc::new(FlakyExec(std::sync::atomic::AtomicU32::new(0))),
            "run-retry-1".into(),
            "Retry Test".into(),
            ScalarBus::default(),
            dir.join("work"),
            dir.join("db.sqlite"),
        )
        .await?;
        assert!(res.success);
        let conn = Connection::open(dir.join("db.sqlite"))?;
        let detail = get_run(&conn, "run-retry-1")?.unwrap();
        assert!(detail.steps.iter().any(|s| s.status == "retry"));
        let done_step = detail
            .steps
            .iter()
            .find(|s| s.state == "work" && s.status == "done")
            .unwrap();
        assert_eq!(done_step.attempt, 2);
        assert_eq!(done_step.artifact_hash.len(), 12);
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[tokio::test]
    async fn live_cancel_aborts_inflight_node_immediately() -> Result<()> {
        struct SlowExec;
        impl FactoryExecutor for SlowExec {
            fn run_code<'a>(
                &'a self,
                _h: &'a str,
                _ctx: &'a mut NodeCtx,
            ) -> BoxFuture<'a, Result<()>> {
                Box::pin(async {
                    tokio::time::sleep(Duration::from_secs(30)).await;
                    Ok(())
                })
            }
            fn run_agent<'a>(
                &'a self,
                _r: &'a str,
                _c: &'a str,
                _t: &'a [String],
                _m: u32,
                _ctx: &'a NodeCtx,
            ) -> BoxFuture<'a, Result<AgentOutcome>> {
                Box::pin(async { Ok(AgentOutcome::default()) })
            }
        }
        let dir = std::env::temp_dir().join(format!("porf-cancel-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let g = Arc::new(
            FactoryGraph::new("cancel-test", "slow")
                .state(
                    "slow",
                    StateKind::Code {
                        handler: "slow".into(),
                        contract: "".into(),
                        next: "done".into(),
                        writes: vec![],
                    },
                )
                .state("done", StateKind::Final { success: true }),
        );
        let started = Instant::now();
        let h = tokio::spawn(async {
            tokio::time::sleep(Duration::from_millis(50)).await;
            cancel_run("run-cancel-1");
        });
        let err = run_graph(
            g,
            Arc::new(SlowExec),
            "run-cancel-1".into(),
            "Cancel Test".into(),
            ScalarBus::default(),
            dir.join("work"),
            dir.join("db.sqlite"),
        )
        .await;
        h.await?;
        assert!(err.is_err());
        assert!(started.elapsed() < Duration::from_secs(2));
        let conn = Connection::open(dir.join("db.sqlite"))?;
        let detail = get_run(&conn, "run-cancel-1")?.unwrap();
        assert_eq!(detail.summary.status, "cancelled");
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[tokio::test]
    async fn parallel_fanout_and_rewind_replay_preserve_upstream() -> Result<()> {
        struct ParExec(std::sync::atomic::AtomicU32);
        impl FactoryExecutor for ParExec {
            fn run_code<'a>(
                &'a self,
                h: &'a str,
                ctx: &'a mut NodeCtx,
            ) -> BoxFuture<'a, Result<()>> {
                let h = h.to_owned();
                Box::pin(async move {
                    if h == "setup" {
                        self.0.fetch_add(1, Ordering::SeqCst);
                        write_stage_json(
                            &ctx.out_dir(),
                            "seed.json",
                            &serde_json::json!({"v": 42}),
                        )?;
                        Ok(())
                    } else if h == "fail_branch" {
                        bail!("branch boom");
                    } else {
                        assert!(ctx.dir("setup").is_some());
                        write_stage_json(
                            &ctx.out_dir(),
                            "res.json",
                            &serde_json::json!({"ok": true}),
                        )?;
                        Ok(())
                    }
                })
            }
            fn run_agent<'a>(
                &'a self,
                _r: &'a str,
                _c: &'a str,
                _t: &'a [String],
                _m: u32,
                _ctx: &'a NodeCtx,
            ) -> BoxFuture<'a, Result<AgentOutcome>> {
                Box::pin(async { Ok(AgentOutcome::default()) })
            }
        }
        let dir = std::env::temp_dir().join(format!("porf-par-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let db_path = dir.join("db.sqlite");
        let work = dir.join("work");
        let g = Arc::new(
            FactoryGraph::new("par-test", "setup")
                .state(
                    "setup",
                    StateKind::Code {
                        handler: "setup".into(),
                        contract: "".into(),
                        next: "fanout".into(),
                        writes: vec![],
                    },
                )
                .state(
                    "fanout",
                    StateKind::Parallel {
                        branches: vec!["br_ok".into(), "br_fail".into()],
                        min_success: 1,
                        next: "done".into(),
                    },
                )
                .state(
                    "br_ok",
                    StateKind::Code {
                        handler: "ok_branch".into(),
                        contract: "".into(),
                        next: "br_end".into(),
                        writes: vec![],
                    },
                )
                .state(
                    "br_fail",
                    StateKind::Code {
                        handler: "fail_branch".into(),
                        contract: "".into(),
                        next: "br_end".into(),
                        writes: vec![],
                    },
                )
                .state("br_end", StateKind::Final { success: true })
                .state("done", StateKind::Final { success: true }),
        );
        let exec = Arc::new(ParExec(std::sync::atomic::AtomicU32::new(0)));
        let r1 = run_graph(
            g.clone(),
            exec.clone(),
            "run-par-1".into(),
            "Par Test".into(),
            ScalarBus::default(),
            work.clone(),
            db_path.clone(),
        )
        .await?;
        assert!(r1.success);
        assert_eq!(exec.0.load(Ordering::SeqCst), 1);

        // Rewind to `fanout`: `setup` MUST NOT re-run and its artifact MUST remain visible!
        let conn = Connection::open(&db_path)?;
        rewind_run(&conn, &g, "run-par-1", "fanout")?;
        drop(conn);
        let r2 = run_graph(
            g,
            exec.clone(),
            "run-par-1".into(),
            "Par Test".into(),
            ScalarBus::default(),
            work,
            db_path,
        )
        .await?;
        assert!(r2.success);
        assert_eq!(exec.0.load(Ordering::SeqCst), 1);
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
