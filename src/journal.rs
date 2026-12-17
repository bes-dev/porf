//! Журнал: всё, что делает сервер, — в SQLite и на stderr.
use crate::prelude::*;
use serde_json::Value;
use std::sync::{
    Mutex, OnceLock,
    atomic::{AtomicU64, Ordering},
};

macro_rules! info {
    ($scope:expr, $($a:tt)*) => {
        $crate::journal::write("info", $scope, &format!($($a)*), serde_json::Value::Null, "")
    };
}
macro_rules! warn {
    ($scope:expr, $($a:tt)*) => {
        $crate::journal::write("warn", $scope, &format!($($a)*), serde_json::Value::Null, "")
    };
}
macro_rules! error {
    ($scope:expr, $($a:tt)*) => {
        $crate::journal::write("error", $scope, &format!($($a)*), serde_json::Value::Null, "")
    };
}

tokio::task_local! { static CTX: String; }

/// Цепочка «задача › этап», в рамках которой идёт работа.
pub fn context() -> String {
    CTX.try_with(Clone::clone).unwrap_or_default()
}
pub async fn within<F: Future>(name: &str, work: F) -> F::Output {
    let ctx = match context() {
        p if p.is_empty() => name.to_owned(),
        p => format!("{p} › {name}"),
    };
    CTX.scope(ctx, work).await
}

/// Переносит текущую цепочку в задачу, которую запускают через spawn.
pub fn carry<F: Future>(work: F) -> impl Future<Output = F::Output> {
    CTX.scope(context(), work)
}

fn store() -> Option<&'static Mutex<Connection>> {
    static DB: OnceLock<Option<Mutex<Connection>>> = OnceLock::new();
    DB.get_or_init(|| {
        let d = Connection::open("var/porf.sqlite").ok()?;
        d.busy_timeout(Duration::from_secs(5)).ok()?;
        d.execute_batch(
            "PRAGMA journal_mode=WAL;
 CREATE TABLE IF NOT EXISTS journal(id INTEGER PRIMARY KEY,at INTEGER NOT NULL,level TEXT NOT NULL,scope TEXT NOT NULL,ctx TEXT NOT NULL,msg TEXT NOT NULL,data TEXT NOT NULL,body TEXT NOT NULL);
 CREATE INDEX IF NOT EXISTS journal_scope ON journal(scope,at);
 CREATE INDEX IF NOT EXISTS journal_at ON journal(at);",
        )
        .ok()?;
        Some(Mutex::new(d))
    })
    .as_ref()
}

const KEEP_DAYS: i64 = 30;
const KEEP_BODY_DAYS: i64 = 3;

#[derive(Clone, Serialize)]
pub struct LiveEntry {
    pub id: i64,
    pub at: i64,
    pub level: String,
    pub scope: String,
    pub ctx: String,
    pub msg: String,
    pub detail: bool,
}

fn live_tx() -> &'static tokio::sync::broadcast::Sender<LiveEntry> {
    static TX: OnceLock<tokio::sync::broadcast::Sender<LiveEntry>> = OnceLock::new();
    TX.get_or_init(|| tokio::sync::broadcast::channel(256).0)
}

pub fn subscribe() -> tokio::sync::broadcast::Receiver<LiveEntry> {
    live_tx().subscribe()
}

enum JournalCmd {
    Write {
        at: i64,
        level: String,
        scope: String,
        ctx: String,
        msg: String,
        data: String,
        body: String,
    },
    Flush(std::sync::mpsc::SyncSender<()>),
}

fn writer_tx() -> &'static std::sync::mpsc::SyncSender<JournalCmd> {
    static TX: OnceLock<std::sync::mpsc::SyncSender<JournalCmd>> = OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<JournalCmd>(1024);
        let _ = std::thread::Builder::new()
            .name("porf-journal".into())
            .spawn(move || {
                while let Ok(cmd) = rx.recv() {
                    match cmd {
                        JournalCmd::Write {
                            at,
                            level,
                            scope,
                            ctx,
                            msg,
                            data,
                            body,
                        } => {
                            let Some(Ok(d)) = store().map(Mutex::lock) else {
                                continue;
                            };
                            let has_detail = !data.is_empty() || !body.is_empty();
                            let _ = d.execute(
                                "INSERT INTO journal(at,level,scope,ctx,msg,data,body) VALUES(?,?,?,?,?,?,?)",
                                params![at, level, scope, ctx, msg, data, body],
                            );
                            let row_id = d.last_insert_rowid();
                            let _ = live_tx().send(LiveEntry {
                                id: row_id,
                                at,
                                level,
                                scope,
                                ctx,
                                msg,
                                detail: has_detail,
                            });
                            if row_id % 500 == 0 {
                                let day = 86_400_000;
                                let _ =
                                    d.execute("DELETE FROM journal WHERE at<?", [at - KEEP_DAYS * day]);
                                let _ = d.execute(
                                    "UPDATE journal SET body='' WHERE body!='' AND at<?",
                                    [at - KEEP_BODY_DAYS * day],
                                );
                            }
                        }
                        JournalCmd::Flush(ack) => {
                            let _ = ack.send(());
                        }
                    }
                }
            });
        tx
    })
}

pub fn flush() {
    if cfg!(test) {
        return;
    }
    let (ack_tx, ack_rx) = std::sync::mpsc::sync_channel(1);
    if writer_tx().try_send(JournalCmd::Flush(ack_tx)).is_ok() {
        let _ = ack_rx.recv_timeout(Duration::from_secs(2));
    }
}

pub fn write(level: &str, scope: &str, msg: &str, data: Value, body: &str) {
    let ctx = context();
    let now = Local::now();
    let lead = if ctx.is_empty() {
        String::new()
    } else {
        format!("{ctx}: ")
    };
    eprintln!("{} {level:5} [{scope}] {lead}{msg}", now.format("%F %T"));
    if cfg!(test) {
        return;
    }
    let at = now.timestamp_millis();
    let data = if data.is_null() {
        String::new()
    } else {
        data.to_string()
    };
    let short_msg = cut(msg, 2000);
    let _ = writer_tx().try_send(JournalCmd::Write {
        at,
        level: level.to_owned(),
        scope: scope.to_owned(),
        ctx,
        msg: short_msg,
        data,
        body: cut(body, 400_000),
    });
}

type Op = (u64, i64, String, String);
fn running() -> &'static Mutex<Vec<Op>> {
    static OPS: OnceLock<Mutex<Vec<Op>>> = OnceLock::new();
    OPS.get_or_init(Default::default)
}
/// Операция, которая идёт прямо сейчас; исчезает из списка при выходе из области.
pub struct Running(u64);
impl Drop for Running {
    fn drop(&mut self) {
        if let Ok(mut v) = running().lock() {
            v.retain(|o| o.0 != self.0)
        }
    }
}
pub fn begin(scope: &str, what: &str) -> Running {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let what = match context() {
        c if c.is_empty() => what.to_owned(),
        c => format!("{c} › {what}"),
    };
    if let Ok(mut v) = running().lock() {
        v.push((id, Local::now().timestamp(), scope.to_owned(), what))
    }
    Running(id)
}
/// (начало в секундах, область, описание)
pub fn active() -> Vec<(i64, String, String)> {
    running()
        .lock()
        .map(|v| v.iter().map(|o| (o.1, o.2.clone(), o.3.clone())).collect())
        .unwrap_or_default()
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub struct Filter {
    pub after: i64,
    pub level: String,
    pub scope: String,
    pub q: String,
}
pub struct Row {
    pub id: i64,
    pub at: i64,
    pub level: String,
    pub scope: String,
    pub ctx: String,
    pub msg: String,
    pub detail: bool,
}
fn query<T>(
    sql: &str,
    args: impl rusqlite::Params,
    map: impl FnMut(&rusqlite::Row) -> rusqlite::Result<T>,
) -> Result<Vec<T>> {
    let d = store()
        .context("Журнал недоступен")?
        .lock()
        .map_err(|_| anyhow::anyhow!("Журнал занят"))?;
    let mut q = d.prepare(sql)?;
    Ok(q.query_map(args, map)?.collect::<rusqlite::Result<_>>()?)
}
pub fn rows(f: &Filter) -> Result<Vec<Row>> {
    query(
        "SELECT id,at,level,scope,ctx,msg,data!='' OR body!='' FROM journal
 WHERE id>?1 AND (?2='' OR level=?2 OR ?2='warn' AND level='error') AND (?3='' OR scope=?3)
 AND (?4='' OR msg LIKE '%'||?4||'%' OR ctx LIKE '%'||?4||'%') ORDER BY id DESC LIMIT 200",
        params![f.after, f.level, f.scope, f.q],
        |r| {
            Ok(Row {
                id: r.get(0)?,
                at: r.get(1)?,
                level: r.get(2)?,
                scope: r.get(3)?,
                ctx: r.get(4)?,
                msg: r.get(5)?,
                detail: r.get(6)?,
            })
        },
    )
}
pub fn scopes() -> Result<Vec<String>> {
    query("SELECT DISTINCT scope FROM journal ORDER BY 1", [], |r| {
        r.get(0)
    })
}
/// (data, body)
pub fn detail(id: i64) -> Result<(String, String)> {
    query("SELECT data,body FROM journal WHERE id=?", [id], |r| {
        Ok((r.get(0)?, r.get(1)?))
    })?
    .pop()
    .context("Нет записи")
}
/// Последняя запись области, чьё сообщение начинается с `prefix`: (время, уровень, текст).
pub fn last(scope: &str, prefix: &str) -> Result<Option<(i64, String, String)>> {
    Ok(query(
        "SELECT at,level,msg FROM journal WHERE scope=? AND instr(msg,?)=1 ORDER BY id DESC LIMIT 1",
        [scope, prefix],
        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
    )?
    .pop())
}
pub struct SourceHealth {
    pub url: String,
    pub total: u32,
    pub ok: u32,
    pub ms: u32,
    pub last_at: i64,
    pub last_ok: bool,
    pub last_msg: String,
}
/// Здоровье источников с момента `since` (мс): сначала те, что падают.
pub fn sources(since: i64) -> Result<Vec<SourceHealth>> {
    query(
        "SELECT json_extract(data,'$.url'),count(*),sum(level='info'),cast(avg(json_extract(data,'$.ms')) AS INTEGER),max(at),level,msg
 FROM journal WHERE scope='fetch' AND at>=? AND json_extract(data,'$.url') IS NOT NULL GROUP BY 1 ORDER BY level='info',count(*)-sum(level='info') DESC,1",
        [since],
        |r| {
            Ok(SourceHealth {
                url: r.get(0)?,
                total: r.get(1)?,
                ok: r.get(2)?,
                ms: r.get(3)?,
                last_at: r.get(4)?,
                last_ok: r.get::<_, String>(5)? == "info",
                last_msg: r.get(6)?,
            })
        },
    )
}
pub struct ModelLoad {
    pub role: String,
    pub backend: String,
    pub calls: u32,
    pub failed: u32,
    pub ms: u32,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub tokens: u64,
    pub cost_usd: f64,
}
pub fn models(since: i64) -> Result<Vec<ModelLoad>> {
    query(
        "SELECT coalesce(json_extract(data,'$.role'),''),coalesce(json_extract(data,'$.backend'),''),count(*),sum(level!='info'),cast(avg(json_extract(data,'$.ms')) AS INTEGER),coalesce(sum(json_extract(data,'$.input_tokens')),0),coalesce(sum(json_extract(data,'$.output_tokens')),0),coalesce(sum(json_extract(data,'$.tokens')),0),coalesce(sum(json_extract(data,'$.cost_usd')),0.0)
 FROM journal WHERE scope='llm' AND at>=? GROUP BY 1,2 ORDER BY 3 DESC",
        [since],
        |r| {
            Ok(ModelLoad {
                role: r.get(0)?,
                backend: r.get(1)?,
                calls: r.get(2)?,
                failed: r.get(3)?,
                ms: r.get(4)?,
                input_tokens: r.get(5)?,
                output_tokens: r.get(6)?,
                tokens: r.get(7)?,
                cost_usd: r.get(8)?,
            })
        },
    )
}
