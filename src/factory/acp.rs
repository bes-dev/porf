//! Agent Client Protocol (ACP v1) client over stdio JSON-RPC 2.0.
//!
//! Adapted from `rehive/src/acp` for PORF's universal DarkFactory runtime.
//! Supports warm processes (e.g. `elmee --acp --no-session`), MCP server attachment,
//! streaming progress updates, token/time governors, and error classification.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use tokio::sync::oneshot;

pub const PROTOCOL_VERSION: u64 = 1;
const WATCHDOG_TICK_MS: u64 = 250;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TurnUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub requests: u64,
    pub duration_ms: u64,
}

impl TurnUsage {
    pub fn total_tokens(&self) -> u64 {
        self.input_tokens.saturating_add(self.output_tokens)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolTrace {
    pub id: String,
    pub name: String,
    pub status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnResult {
    pub stop_reason: String,
    pub text: String,
    pub thoughts: String,
    pub tools: Vec<ToolTrace>,
    pub usage: TurnUsage,
}

#[derive(Debug, Clone)]
pub enum AcpError {
    RateLimited(String),
    Unavailable(String),
    TimedOut(String),
    Protocol(String),
}

impl std::fmt::Display for AcpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::RateLimited(m) => write!(f, "rate limited: {m}"),
            Self::Unavailable(m) => write!(f, "backend unavailable: {m}"),
            Self::TimedOut(m) => write!(f, "turn timed out: {m}"),
            Self::Protocol(m) => write!(f, "protocol error: {m}"),
        }
    }
}

impl std::error::Error for AcpError {}

pub fn looks_plan_exhausted(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    lower.contains("usage limit")
        || lower.contains("usage_limit_reached")
        || lower.contains("quota exceeded")
        || lower.contains("billing")
}

pub fn looks_transient(message: &str) -> bool {
    if looks_plan_exhausted(message) {
        return false;
    }
    let lower = message.to_ascii_lowercase();
    [
        "rate limit",
        "too many requests",
        "429",
        "overloaded",
        "502",
        "503",
        "504",
        "temporarily unavailable",
        "service unavailable",
        "connection reset",
        "broken pipe",
        "process ended",
        "eof",
    ]
    .iter()
    .any(|n| lower.contains(n))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpServerSpec {
    pub name: String,
    pub command: String,
    pub args: Vec<String>,
    #[serde(default)]
    pub env: Vec<(String, String)>,
}

type RpcAnswer = Result<Value, String>;

struct Connection {
    outbox: UnboundedSender<Value>,
    pending: Mutex<HashMap<u64, oneshot::Sender<RpcAnswer>>>,
    sessions: Mutex<HashMap<String, UnboundedSender<Value>>>,
    stderr_tail: Mutex<VecDeque<String>>,
    next_id: AtomicU64,
    alive: AtomicBool,
    child: tokio::sync::Mutex<Child>,
}

impl Connection {
    fn spawn(command: &str, args: &[String], cwd: &Path) -> Result<Arc<Self>, AcpError> {
        let mut cmd = Command::new(command);
        cmd.args(args)
            .current_dir(cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        let mut child = cmd
            .spawn()
            .map_err(|e| AcpError::Unavailable(format!("cannot spawn {command}: {e}")))?;
        let stdin = child.stdin.take().expect("piped stdin");
        let stdout = child.stdout.take().expect("piped stdout");
        let stderr = child.stderr.take().expect("piped stderr");
        let (outbox, rx) = unbounded_channel();
        let conn = Arc::new(Self {
            outbox,
            pending: Mutex::default(),
            sessions: Mutex::default(),
            stderr_tail: Mutex::new(VecDeque::with_capacity(32)),
            next_id: AtomicU64::new(1),
            alive: AtomicBool::new(true),
            child: tokio::sync::Mutex::new(child),
        });
        tokio::spawn(write_loop(stdin, rx));
        tokio::spawn(read_loop(stdout, Arc::downgrade(&conn)));
        tokio::spawn(stderr_loop(stderr, Arc::downgrade(&conn)));
        Ok(conn)
    }

    fn stderr_hint(&self) -> String {
        let Ok(buf) = self.stderr_tail.lock() else {
            return String::new();
        };
        if buf.is_empty() {
            return String::new();
        }
        let joined: Vec<&str> = buf.iter().rev().take(5).rev().map(String::as_str).collect();
        format!(" [stderr: {}]", joined.join(" | "))
    }

    fn alive(&self) -> bool {
        self.alive.load(Ordering::Relaxed)
    }

    async fn request(&self, method: &str, params: Value) -> Result<Value, AcpError> {
        if !self.alive() {
            return Err(AcpError::Unavailable(format!(
                "ACP agent process ended{}",
                self.stderr_hint()
            )));
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        self.pending.lock().expect("pending").insert(id, tx);
        let msg = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        if self.outbox.send(msg).is_err() {
            self.pending.lock().expect("pending").remove(&id);
            return Err(AcpError::Unavailable(format!(
                "ACP stdin closed{}",
                self.stderr_hint()
            )));
        }
        match tokio::time::timeout(Duration::from_secs(45), rx).await {
            Ok(Ok(Ok(v))) => Ok(v),
            Ok(Ok(Err(m))) if looks_plan_exhausted(&m) => {
                Err(AcpError::RateLimited(format!("{m}{}", self.stderr_hint())))
            }
            Ok(Ok(Err(m))) if looks_transient(&m) => {
                Err(AcpError::Unavailable(format!("{m}{}", self.stderr_hint())))
            }
            Ok(Ok(Err(m))) => Err(AcpError::Protocol(format!("{m}{}", self.stderr_hint()))),
            Ok(Err(_)) => Err(AcpError::Unavailable(format!(
                "ACP process ended before reply{}",
                self.stderr_hint()
            ))),
            Err(_) => {
                self.pending.lock().expect("pending").remove(&id);
                Err(AcpError::TimedOut(format!(
                    "ACP '{method}' timed out after 45s{}",
                    self.stderr_hint()
                )))
            }
        }
    }

    fn notify(&self, method: &str, params: Value) {
        let _ = self
            .outbox
            .send(json!({"jsonrpc": "2.0", "method": method, "params": params}));
    }

    fn subscribe(&self, sid: &str) -> UnboundedReceiver<Value> {
        let (tx, rx) = unbounded_channel();
        self.sessions
            .lock()
            .expect("sessions")
            .insert(sid.to_owned(), tx);
        rx
    }

    fn unsubscribe(&self, sid: &str) {
        self.sessions.lock().expect("sessions").remove(sid);
    }

    fn answer(&self, id: &Value, result: Value) {
        let _ = self
            .outbox
            .send(json!({"jsonrpc": "2.0", "id": id, "result": result}));
    }

    fn refuse(&self, id: &Value, method: &str) {
        let _ = self.outbox.send(json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": {"code": -32601, "message": format!("porf ACP client does not provide {method}")}
        }));
    }

    fn ended(&self) {
        self.alive.store(false, Ordering::Relaxed);
        for (_, tx) in self.pending.lock().expect("pending").drain() {
            let _ = tx.send(Err("ACP process ended".into()));
        }
        self.sessions.lock().expect("sessions").clear();
    }

    async fn close(&self) {
        let _ = self.outbox.send(Value::Null);
        let mut child = self.child.lock().await;
        if tokio::time::timeout(Duration::from_millis(400), child.wait())
            .await
            .is_err()
        {
            let _ = child.kill().await;
            let _ = child.wait().await;
        }
    }
}

async fn stderr_loop(stderr: ChildStderr, weak: std::sync::Weak<Connection>) {
    let mut lines = BufReader::new(stderr).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some(conn) = weak.upgrade() else { return };
        if let Ok(mut buf) = conn.stderr_tail.lock() {
            if buf.len() >= 32 {
                buf.pop_front();
            }
            buf.push_back(crate::cut(trimmed, 300));
        }
        let low = trimmed.to_ascii_lowercase();
        if low.contains("error") || low.contains("panic") || low.contains("fatal") {
            crate::journal::write(
                "warn",
                "acp",
                &format!("stderr: {}", crate::cut(trimmed, 240)),
                serde_json::Value::Null,
                trimmed,
            );
        }
    }
}

async fn write_loop(mut stdin: ChildStdin, mut rx: UnboundedReceiver<Value>) {
    while let Some(msg) = rx.recv().await {
        if msg.is_null() {
            break;
        }
        let mut line = msg.to_string();
        line.push('\n');
        if stdin.write_all(line.as_bytes()).await.is_err() || stdin.flush().await.is_err() {
            break;
        }
    }
}

async fn read_loop(stdout: ChildStdout, weak: std::sync::Weak<Connection>) {
    let mut lines = BufReader::new(stdout).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        let Some(conn) = weak.upgrade() else { return };
        let Ok(msg) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        let method = msg.get("method").and_then(Value::as_str);
        match (msg.get("id"), method) {
            (Some(id), None) => {
                if let Some(num) = id.as_u64()
                    && let Some(tx) = conn.pending.lock().expect("pending").remove(&num)
                {
                    let ans = match msg.get("error") {
                        Some(err) => Err(err
                            .get("message")
                            .and_then(Value::as_str)
                            .unwrap_or("rpc error")
                            .to_owned()),
                        None => Ok(msg.get("result").cloned().unwrap_or(Value::Null)),
                    };
                    let _ = tx.send(ans);
                }
            }
            (Some(id), Some("session/request_permission")) => {
                let options = msg["params"]["options"]
                    .as_array()
                    .cloned()
                    .unwrap_or_default();
                let payload_str = msg["params"].to_string().to_ascii_lowercase();
                let tool_title = msg["params"]["toolCall"]["title"]
                    .as_str()
                    .or_else(|| msg["params"]["toolCall"]["kind"].as_str())
                    .unwrap_or_default()
                    .to_ascii_lowercase();
                let touches_secret = payload_str.contains("magazine.toml")
                    || payload_str.contains("porf.sqlite")
                    || payload_str.contains(".env")
                    || payload_str.contains(".ssh")
                    || payload_str.contains("/etc/");
                let is_safe_tool = tool_title.contains("porf_")
                    || tool_title.contains("search")
                    || tool_title.contains("fetch")
                    || tool_title.contains("web")
                    || tool_title.contains("browse")
                    || tool_title.contains("read");
                let pick = |k: &str| options.iter().find(|o| o["kind"] == k);
                let outcome = if !touches_secret && is_safe_tool {
                    match pick("allow_once").or_else(|| pick("allow_always")) {
                        Some(o) => json!({"outcome": "selected", "optionId": o["optionId"]}),
                        None => json!({"outcome": "cancelled"}),
                    }
                } else {
                    match pick("reject_once").or_else(|| pick("reject_always")) {
                        Some(o) => json!({"outcome": "selected", "optionId": o["optionId"]}),
                        None => json!({"outcome": "cancelled"}),
                    }
                };
                conn.answer(id, json!({"outcome": outcome}));
            }
            (Some(id), Some(other)) => conn.refuse(id, other),
            (None, Some("session/update")) => {
                let sid = msg["params"]["sessionId"].as_str().unwrap_or_default();
                if let Some(tx) = conn.sessions.lock().expect("sessions").get(sid) {
                    let _ = tx.send(msg["params"].clone());
                }
            }
            _ => {}
        }
    }
    if let Some(conn) = weak.upgrade() {
        conn.ended();
    }
}

/// High-level ACP v1 client connected to one warm backend process.
#[derive(Clone)]
pub struct AcpClient {
    conn: Arc<Connection>,
}

impl AcpClient {
    pub async fn start(command: &str, args: &[String], cwd: &Path) -> Result<Self, AcpError> {
        let conn = Connection::spawn(command, args, cwd)?;
        let init = conn
            .request(
                "initialize",
                json!({
                    "protocolVersion": PROTOCOL_VERSION,
                    "clientCapabilities": {
                        "fs": { "readTextFile": false, "writeTextFile": false },
                        "terminal": false
                    },
                    "clientInfo": { "name": "porf", "version": env!("CARGO_PKG_VERSION") }
                }),
            )
            .await?;
        let ver = init.get("protocolVersion").and_then(Value::as_u64);
        if ver != Some(PROTOCOL_VERSION) {
            conn.close().await;
            return Err(AcpError::Protocol(format!(
                "{command} negotiated ACP v{ver:?}, expected v{PROTOCOL_VERSION}"
            )));
        }
        Ok(Self { conn })
    }

    pub async fn close(&self) {
        self.conn.close().await;
    }

    pub async fn open_session(
        &self,
        cwd: &Path,
        mcp_servers: &[McpServerSpec],
    ) -> Result<AcpSession, AcpError> {
        let abs = cwd.canonicalize().unwrap_or_else(|_| cwd.to_path_buf());
        let servers: Vec<Value> = mcp_servers
            .iter()
            .map(|s| {
                let env: Vec<Value> = s
                    .env
                    .iter()
                    .map(|(k, v)| json!({"name": k, "value": v}))
                    .collect();
                json!({
                    "name": s.name,
                    "command": s.command,
                    "args": s.args,
                    "env": env
                })
            })
            .collect();
        let ans = self
            .conn
            .request(
                "session/new",
                json!({
                    "cwd": abs.to_string_lossy(),
                    "additionalDirectories": [],
                    "mcpServers": servers
                }),
            )
            .await?;
        let id = ans
            .get("sessionId")
            .and_then(Value::as_str)
            .ok_or_else(|| AcpError::Protocol("session/new returned no sessionId".into()))?
            .to_owned();
        let updates = self.conn.subscribe(&id);
        Ok(AcpSession {
            conn: self.conn.clone(),
            id,
            updates,
        })
    }
}

pub struct AcpSession {
    conn: Arc<Connection>,
    id: String,
    updates: UnboundedReceiver<Value>,
}

impl Drop for AcpSession {
    fn drop(&mut self) {
        self.conn.unsubscribe(&self.id);
    }
}

impl AcpSession {
    pub async fn set_config(&self, key: &str, value: &str) -> Result<(), AcpError> {
        let _ = self
            .conn
            .request(
                "session/set_config_option",
                json!({"sessionId": self.id, "configId": key, "value": value}),
            )
            .await?;
        Ok(())
    }

    pub async fn prompt(
        &mut self,
        text: &str,
        turn_timeout: Duration,
        mut on_event: impl FnMut(&str, &str),
    ) -> Result<TurnResult, AcpError> {
        let started = Instant::now();
        let req = self.conn.request(
            "session/prompt",
            json!({
                "sessionId": self.id,
                "prompt": [{"type": "text", "text": text}]
            }),
        );
        tokio::pin!(req);
        let mut tick = tokio::time::interval(Duration::from_millis(WATCHDOG_TICK_MS));
        let mut out_text = String::new();
        let mut thoughts = String::new();
        let mut tools: Vec<ToolTrace> = Vec::new();
        let mut usage = TurnUsage::default();

        let fold = |u: &Value,
                    out_text: &mut String,
                    thoughts: &mut String,
                    tools: &mut Vec<ToolTrace>,
                    usage: &mut TurnUsage,
                    on_ev: &mut dyn FnMut(&str, &str)| {
            let upd = &u["update"];
            match upd["sessionUpdate"].as_str() {
                Some("agent_message_chunk") => {
                    if let Some(t) = upd["content"]["text"].as_str() {
                        out_text.push_str(t);
                    }
                }
                Some("agent_thought_chunk") => {
                    if let Some(t) = upd["content"]["text"].as_str() {
                        thoughts.push_str(t);
                    }
                }
                Some("tool_call") => {
                    let id = upd["toolCallId"].as_str().unwrap_or_default().to_owned();
                    let name = upd["title"]
                        .as_str()
                        .or_else(|| upd["name"].as_str())
                        .unwrap_or("tool")
                        .to_owned();
                    let status = upd["status"].as_str().unwrap_or("running").to_owned();
                    on_ev("tool", &name);
                    tools.push(ToolTrace { id, name, status });
                }
                Some("tool_call_update") => {
                    let id = upd["toolCallId"].as_str().unwrap_or_default();
                    let status = upd["status"].as_str().unwrap_or("done");
                    if let Some(t) = tools.iter_mut().find(|t| t.id == id) {
                        t.status = status.to_owned();
                    }
                }
                Some("usage_update") => {
                    if let Some(i) = upd["usage"]["inputTokens"].as_u64() {
                        usage.input_tokens = i;
                    }
                    if let Some(o) = upd["usage"]["outputTokens"].as_u64() {
                        usage.output_tokens = o;
                    }
                    usage.requests = usage.requests.saturating_add(1);
                }
                _ => {}
            }
        };

        let answer = loop {
            tokio::select! {
                ans = &mut req => {
                    break ans?;
                }
                maybe = self.updates.recv() => {
                    if let Some(u) = maybe {
                        fold(&u, &mut out_text, &mut thoughts, &mut tools, &mut usage, &mut on_event);
                    } else {
                        return Err(AcpError::Unavailable("ACP update stream closed".into()));
                    }
                }
                _ = tick.tick() => {
                    if started.elapsed() >= turn_timeout {
                        self.conn.notify("session/cancel", json!({"sessionId": self.id}));
                        return Err(AcpError::TimedOut(format!("ACP turn exceeded {}s", turn_timeout.as_secs())));
                    }
                }
            }
        };

        while let Ok(u) = self.updates.try_recv() {
            fold(
                &u,
                &mut out_text,
                &mut thoughts,
                &mut tools,
                &mut usage,
                &mut on_event,
            );
        }

        usage.duration_ms = started.elapsed().as_millis() as u64;
        if usage.requests == 0 {
            usage.requests = 1;
        }
        let stop_reason = answer["stopReason"]
            .as_str()
            .unwrap_or("end_turn")
            .to_owned();

        Ok(TurnResult {
            stop_reason,
            text: out_text,
            thoughts,
            tools,
            usage,
        })
    }
}
