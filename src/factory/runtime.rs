//! Resumable Run-to-Completion (RTC) executor for `FactoryGraph` with SQLite persistence
//! and a live broadcast event bus for UI streaming.

use super::check;
use super::guard::{self, Scalar, ScalarBus};
use super::ir::{FactoryGraph, InstanceVec, StateKind, Visibility, stage_dir};
use anyhow::{Context, Result, ensure};
use chrono::Local;
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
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
    pub graph: Arc<FactoryGraph>,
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

    /// Reads all artifact directories of producer `stage` visible to this node (polyhedral rule).
    pub fn dirs(&self, stage: &str) -> Vec<PathBuf> {
        match self.graph.visibility(stage, &self.state) {
            Visibility::Single => self.dir(stage).into_iter().collect(),
            Visibility::Collection => self
                .produced
                .get(stage)
                .map(|list| {
                    list.iter()
                        .map(|v| stage_dir(&self.work_root, stage, v))
                        .collect()
                })
                .unwrap_or_default(),
        }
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
    pub title: String,
    pub state: String,
    pub status: String,
    pub note: String,
    pub requests: u64,
    pub tokens: u64,
    pub started_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunResult {
    pub run_id: String,
    pub success: bool,
    pub final_state: String,
    pub bus: ScalarBus,
    pub work_root: PathBuf,
    pub requests: u64,
    pub tokens: u64,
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
    Ok(())
}

pub fn list_runs(conn: &Connection, limit: usize) -> Result<Vec<RunSummary>> {
    ensure_schema(conn)?;
    let mut stmt = conn.prepare(
        "SELECT run_id,graph_id,title,state,status,note,requests,tokens,started_at,updated_at
         FROM factory_runs ORDER BY updated_at DESC LIMIT ?",
    )?;
    let rows = stmt
        .query_map([limit as i64], |r| {
            Ok(RunSummary {
                run_id: r.get(0)?,
                graph_id: r.get(1)?,
                title: r.get(2)?,
                state: r.get(3)?,
                status: r.get(4)?,
                note: r.get(5)?,
                requests: r.get::<_, i64>(6)?.max(0) as u64,
                tokens: r.get::<_, i64>(7)?.max(0) as u64,
                started_at: r.get(8)?,
                updated_at: r.get(9)?,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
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
    tokens: u64,
) -> Result<()> {
    let conn = Connection::open(db_path)?;
    conn.busy_timeout(std::time::Duration::from_secs(5))?;
    ensure_schema(&conn)?;
    let now = Local::now().timestamp();
    conn.execute(
        "INSERT INTO factory_runs(run_id,graph_id,title,state,status,bus,produced,note,requests,tokens,started_at,updated_at)
         VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?11)
         ON CONFLICT(run_id) DO UPDATE SET
           state=excluded.state,
           status=excluded.status,
           bus=excluded.bus,
           produced=excluded.produced,
           note=excluded.note,
           requests=excluded.requests,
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
    if let Ok(conn) = Connection::open(db_path) {
        let _ = ensure_schema(&conn);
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

    // Resume from persisted state if present and incomplete.
    let (mut cur_state, mut bus, mut produced, mut requests, mut tokens) =
        {
            let conn = Connection::open(&db_path)?;
            ensure_schema(&conn)?;
            let saved: Option<(String, String, String, String, i64, i64)> = conn
            .query_row(
                "SELECT state,status,bus,produced,requests,tokens FROM factory_runs WHERE run_id=?",
                [&run_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?)),
            )
            .optional()?;
            if let Some((st, status, b_raw, p_raw, req, tok)) = saved
                && status != "done"
            {
                (
                    st,
                    serde_json::from_str::<ScalarBus>(&b_raw).unwrap_or(initial_bus),
                    serde_json::from_str::<BTreeMap<String, Vec<InstanceVec>>>(&p_raw)
                        .unwrap_or_default(),
                    req.max(0) as u64,
                    tok.max(0) as u64,
                )
            } else {
                (graph.initial.clone(), initial_bus, BTreeMap::new(), 0, 0)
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
        &mut tokens,
        &work_root,
        &db_path,
        true,
    )
    .await;

    match res {
        Ok(success) => {
            let status = if success { "done" } else { "rejected" };
            // Причина отказа относится только к отклонённому прогону: после удачной
            // правки она устарела.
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
                &db_path, &run_id, &graph.id, &title, &cur_state, status, &bus, &produced, &note,
                requests, tokens,
            )?;
            hub().emit(&run_id, &graph.id, &cur_state, status, &note);
            Ok(RunResult {
                run_id,
                success,
                final_state: cur_state,
                bus,
                work_root,
                requests,
                tokens,
            })
        }
        Err(e) => {
            let msg = e.to_string();
            let _ = persist_run(
                &db_path, &run_id, &graph.id, &title, &cur_state, "error", &bus, &produced, &msg,
                requests, tokens,
            );
            hub().emit(&run_id, &graph.id, &cur_state, "error", &msg);
            Err(e)
        }
    }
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
    tokens: &'a mut u64,
    work_root: &'a Path,
    db_path: &'a Path,
    top_level: bool,
) -> BoxFuture<'a, Result<bool>> {
    Box::pin(async move {
        let mut guard_steps = 0usize;
        loop {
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
                    db_path, run_id, &graph.id, title, &def.name, "running", bus, produced, "",
                    *requests, *tokens,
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
                    return Ok(success);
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
                        graph: graph.clone(),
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
                        graph: graph.clone(),
                        produced: produced.clone(),
                    };
                    let outcome = executor
                        .run_agent(&role, &contract, &tools, max_steps, &ctx)
                        .await?;
                    *requests += outcome.requests;
                    *tokens += outcome.input_tokens + outcome.output_tokens;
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
                    for iter in 0..max_iters {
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
                        let _ = execute_scope(
                            graph.clone(),
                            executor.clone(),
                            run_id,
                            title,
                            &mut sub_state,
                            sub_vec,
                            bus,
                            produced,
                            requests,
                            tokens,
                            work_root,
                            db_path,
                            false,
                        )
                        .await?;
                        bus.bump_retry(&def.name);
                        if let Some(ref g) = exit_guard
                            && guard::eval_bool(g, bus)?
                        {
                            break;
                        }
                    }
                    *cur_state = next;
                }
                StateKind::Parallel {
                    over,
                    branch_entry,
                    concurrency,
                    next,
                } => {
                    let val = guard::eval(&guard::parse(&over)?, bus)?;
                    let items = val
                        .as_list()
                        .with_context(|| {
                            format!("Parallel '{}' ожидал список в '{over}'", def.name)
                        })?
                        .to_vec();
                    let sem = Arc::new(tokio::sync::Semaphore::new(concurrency.max(1)));
                    let mut set = tokio::task::JoinSet::new();
                    for (idx, item) in items.into_iter().enumerate() {
                        let sem = sem.clone();
                        let g = graph.clone();
                        let ex = executor.clone();
                        let rid = run_id.to_owned();
                        let ttl = title.to_owned();
                        let entry = branch_entry.clone();
                        let mut b_bus = bus.clone();
                        b_bus.set_data("item", Scalar::Str(item));
                        b_bus.set_data("branch_idx", Scalar::Int(idx as i64));
                        let mut b_vec = instance.clone();
                        b_vec.push(idx);
                        let mut b_prod = produced.clone();
                        let wr = work_root.to_path_buf();
                        let dp = db_path.to_path_buf();
                        set.spawn(async move {
                            let _permit = sem.acquire().await?;
                            let mut st = entry;
                            let mut req = 0u64;
                            let mut tok = 0u64;
                            execute_scope(
                                g,
                                ex,
                                &rid,
                                &ttl,
                                &mut st,
                                b_vec,
                                &mut b_bus,
                                &mut b_prod,
                                &mut req,
                                &mut tok,
                                &wr,
                                &dp,
                                false,
                            )
                            .await?;
                            Ok::<_, anyhow::Error>((b_prod, req, tok))
                        });
                    }
                    while let Some(res) = set.join_next().await {
                        let (b_prod, req, tok) = res??;
                        *requests += req;
                        *tokens += tok;
                        for (stage, vecs) in b_prod {
                            let entry = produced.entry(stage).or_default();
                            for v in vecs {
                                if !entry.contains(&v) {
                                    entry.push(v);
                                }
                            }
                        }
                    }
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
    std::fs::create_dir_all(dir)?;
    let path = dir.join(file);
    let tmp = dir.join(format!(".{file}.tmp"));
    std::fs::write(&tmp, serde_json::to_vec_pretty(value)?)?;
    std::fs::rename(tmp, path)?;
    Ok(())
}

/// Helper to expose `FactoryEvent` list as JSON.
pub fn recent_events_json(since: u64) -> Value {
    json!(hub().since(since))
}
