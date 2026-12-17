//! Multi-provider role router with ACP v1, OpenAI-compatible (local MLX/Ollama/LM Studio),
//! Codex OAuth direct, and Elmee CLI backends — plus automatic fallback & rate-limit cooldown.

use super::acp::{AcpClient, AcpError, McpServerSpec, TurnUsage, looks_plan_exhausted};
use crate::{Config, auth, ops, transport};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::HashMap;
use std::path::Path;
use std::process::Stdio;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};
use tokio::io::AsyncWriteExt;
use tokio::process::Command;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BackendSpec {
    /// Driver: `"acp"`, `"openai"`, `"codex"`, or `"elmee"` (auto-inferred if empty).
    #[serde(default)]
    pub driver: String,
    /// Model name (e.g. `"codex/gpt-6.2-sol"`, `"lmstudio/unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M"`).
    pub model: String,
    /// Optional binary command for `"acp"` (default: `PORF_ELMEE` or `"elmee"`).
    #[serde(default)]
    pub command: String,
    /// Optional extra args for `"acp"` (default: `["--acp", "--no-session"]`).
    #[serde(default)]
    pub args: Vec<String>,
    /// Optional OpenAI-compatible base URL (e.g. `"http://127.0.0.1:1234/v1"`).
    #[serde(default)]
    pub base_url: String,
    /// Optional API key env var name for OpenAI-compatible endpoint.
    #[serde(default)]
    pub api_key_env: String,
    /// Optional reasoning effort (`"low"`, `"medium"`, `"high"`).
    #[serde(default)]
    pub effort: String,
}

impl BackendSpec {
    pub fn key(&self) -> String {
        format!(
            "{}:{}:{}",
            self.effective_driver(),
            self.command,
            self.model
        )
    }

    pub fn effective_driver(&self) -> &str {
        if !self.driver.is_empty() {
            return &self.driver;
        }
        if !self.base_url.is_empty() {
            return "openai";
        }
        if self.model.starts_with("codex/") && auth::path().is_some_and(|p| p.exists()) {
            return "codex";
        }
        "elmee"
    }

    pub fn is_local(&self) -> bool {
        self.effective_driver() == "openai"
            && (self.base_url.contains("127.0.0.1") || self.base_url.contains("localhost"))
            || self.model.starts_with("lmstudio/")
            || self.model.starts_with("ollama/")
            || self.model.starts_with("mlx/")
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RolePolicy {
    /// Ordered list of backends to try (primary first, then fallbacks).
    #[serde(default)]
    pub chain: Vec<BackendSpec>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RolesConfig {
    /// Optional fallback list applied after a role's primary backend.
    #[serde(default)]
    pub fallback: Vec<BackendSpec>,
    #[serde(default)]
    pub scout: Option<RolePolicy>,
    #[serde(default)]
    pub reporter: Option<RolePolicy>,
    #[serde(default)]
    pub writer: Option<RolePolicy>,
    #[serde(default)]
    pub factchecker: Option<RolePolicy>,
    #[serde(default)]
    pub editor: Option<RolePolicy>,
    #[serde(default)]
    pub fast: Option<RolePolicy>,
}

impl RolesConfig {
    pub fn chain_for(&self, role: &str, default_model: &str) -> Vec<BackendSpec> {
        let policy = match role {
            "scout" => self.scout.as_ref().or(self.fast.as_ref()),
            "fast" => self.fast.as_ref().or(self.scout.as_ref()),
            "reporter" => self.reporter.as_ref().or(self.writer.as_ref()),
            "writer" => self.writer.as_ref(),
            "factchecker" => self.factchecker.as_ref().or(self.editor.as_ref()),
            "editor" => self.editor.as_ref().or(self.writer.as_ref()),
            _ => None,
        };
        let mut out = policy.map(|p| p.chain.clone()).unwrap_or_default();
        if out.is_empty() {
            out.push(BackendSpec {
                model: default_model.to_owned(),
                ..Default::default()
            });
        }
        for fb in &self.fallback {
            if !out.iter().any(|x| x.key() == fb.key()) {
                out.push(fb.clone());
            }
        }
        out
    }
}

pub struct CallOptions<'a> {
    pub role: &'a str,
    pub system: &'a str,
    pub cwd: &'a Path,
    pub mcp_servers: &'a [McpServerSpec],
    pub timeout: Duration,
    pub strip_markdown_json: bool,
}

#[derive(Debug, Clone)]
pub struct Completion {
    pub text: String,
    pub backend: String,
    pub usage: TurnUsage,
}

struct CooldownTable {
    until: Mutex<HashMap<String, Instant>>,
}

impl CooldownTable {
    fn new() -> Self {
        Self {
            until: Mutex::new(HashMap::new()),
        }
    }

    fn is_cooling(&self, key: &str) -> bool {
        let mut map = self.until.lock().expect("cooldown");
        if let Some(&t) = map.get(key) {
            if Instant::now() < t {
                return true;
            }
            map.remove(key);
        }
        false
    }

    fn set(&self, key: &str, dur: Duration) {
        self.until
            .lock()
            .expect("cooldown")
            .insert(key.to_owned(), Instant::now() + dur);
    }

    pub fn snapshot(&self) -> Vec<(String, u64)> {
        let now = Instant::now();
        self.until
            .lock()
            .expect("cooldown")
            .iter()
            .filter_map(|(k, &v)| {
                if v > now {
                    Some((k.clone(), (v - now).as_secs()))
                } else {
                    None
                }
            })
            .collect()
    }
}

fn cooldowns() -> &'static CooldownTable {
    static CD: OnceLock<CooldownTable> = OnceLock::new();
    CD.get_or_init(CooldownTable::new)
}

pub fn active_cooldowns() -> Vec<(String, u64)> {
    cooldowns().snapshot()
}

pub fn clear_cooldowns() {
    if let Ok(mut map) = cooldowns().until.lock() {
        map.clear();
    }
}

/// Tests a single backend specification with a tiny ping prompt and returns latency + reply.
pub async fn ping_backend(c: &Config, spec: &BackendSpec) -> Result<(u64, String)> {
    let started = Instant::now();
    let cwd = Path::new("var/jobs");
    let _ = std::fs::create_dir_all(cwd);
    let opts = CallOptions {
        role: "ping",
        system: "Reply with a short JSON {\"ok\":true}.",
        cwd,
        mcp_servers: &[],
        timeout: Duration::from_secs(60),
        strip_markdown_json: true,
    };
    let mut noop = |_: &str, _: &str| {};
    match dispatch(c, spec, &opts, "Return only {\"ok\":true}", &mut noop).await {
        Ok(comp) => Ok((started.elapsed().as_millis() as u64, comp.text)),
        Err(DispatchErr::RateLimited(m)) => anyhow::bail!("Лимит провайдера: {m}"),
        Err(DispatchErr::Transient(m)) => anyhow::bail!("Временная ошибка: {m}"),
        Err(DispatchErr::Fatal(e)) => Err(e),
    }
}

pub fn strip_json_fence(raw: &str) -> String {
    let trimmed = raw.trim();
    let body = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```JSON"))
        .or_else(|| trimmed.strip_prefix("```"))
        .unwrap_or(trimmed);
    let body = body.strip_suffix("```").unwrap_or(body).trim();
    // If the model wrapped JSON with brief commentary, extract outermost object/array.
    if (body.starts_with('{') && body.ends_with('}'))
        || (body.starts_with('[') && body.ends_with(']'))
    {
        return body.to_owned();
    }
    if let (Some(a), Some(b)) = (body.find('{'), body.rfind('}'))
        && a < b
    {
        return body[a..=b].to_owned();
    }
    if let (Some(a), Some(b)) = (body.find('['), body.rfind(']'))
        && a < b
    {
        return body[a..=b].to_owned();
    }
    body.to_owned()
}

/// Complete a prompt using the role's backend chain with automatic fallback and
/// fair quota accounting (rate-limited/unavailable attempts never burn daily quota!).
pub async fn complete(
    c: &Config,
    opts: CallOptions<'_>,
    prompt: &str,
    mut on_event: impl FnMut(&str, &str),
) -> Result<Completion> {
    static LIMIT: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(3);
    let _permit = LIMIT.acquire().await?;

    let chain = c.roles.chain_for(opts.role, &c.model);
    let mut last_err: Option<anyhow::Error> = None;
    let prompt = &crate::profile::localized(prompt);

    for spec in &chain {
        let key = spec.key();
        if cooldowns().is_cooling(&key) {
            continue;
        }
        // Only check daily limit for cloud calls; local MLX/LM Studio/Ollama is free!
        if !spec.is_local() {
            ops::check_quota(c.daily_calls)?;
        }

        let _op = crate::journal::begin("llm", &format!("{} → {key}", opts.role));
        let started = Instant::now();
        let attempt = dispatch(c, spec, &opts, prompt, &mut on_event).await;
        let ms = started.elapsed().as_millis() as u64;
        let (level, note, reply, tokens) = match &attempt {
            Ok(comp) => (
                "info",
                format!("{} ток.", comp.usage.total_tokens()),
                comp.text.as_str(),
                comp.usage.total_tokens(),
            ),
            Err(DispatchErr::RateLimited(m)) => ("warn", format!("лимит — {m}"), "", 0),
            Err(DispatchErr::Transient(m)) => ("warn", format!("сбой — {m}"), "", 0),
            Err(DispatchErr::Fatal(e)) => ("error", format!("ошибка — {e:#}"), "", 0),
        };
        crate::journal::write(
            level,
            "llm",
            &format!(
                "{} → {key} · {:.1} с · {note}",
                opts.role,
                ms as f64 / 1000.0
            ),
            json!({"role":opts.role,"backend":key,"ms":ms,"tokens":tokens,"prompt_chars":prompt.chars().count(),"reply_chars":reply.chars().count()}),
            &format!("=== ЗАПРОС ===\n{prompt}\n\n=== ОТВЕТ ===\n{reply}"),
        );
        match attempt {
            Ok(mut comp) => {
                if !spec.is_local() {
                    let _ = ops::commit_call(c.daily_calls);
                }
                if opts.strip_markdown_json {
                    comp.text = strip_json_fence(&comp.text);
                }
                return Ok(comp);
            }
            Err(DispatchErr::RateLimited(msg)) => {
                cooldowns().set(&key, Duration::from_secs(900));
                let _ = ops::event("cooldown", &format!("{key}: {msg}"));
                last_err = Some(anyhow::anyhow!("{key}: {msg}"));
            }
            Err(DispatchErr::Transient(msg)) => {
                last_err = Some(anyhow::anyhow!("{key}: {msg}"));
            }
            Err(DispatchErr::Fatal(e)) => {
                // If there's a fallback left, try it; otherwise return immediately.
                last_err = Some(e);
            }
        }
    }

    Err(last_err.unwrap_or_else(|| {
        anyhow::anyhow!(
            "Все провайдеры для роли '{}' сейчас на паузе по лимиту",
            opts.role
        )
    }))
}

enum DispatchErr {
    RateLimited(String),
    Transient(String),
    Fatal(anyhow::Error),
}

async fn dispatch(
    c: &Config,
    spec: &BackendSpec,
    opts: &CallOptions<'_>,
    prompt: &str,
    on_event: &mut impl FnMut(&str, &str),
) -> Result<Completion, DispatchErr> {
    match spec.effective_driver() {
        "acp" => call_acp(spec, opts, prompt, on_event).await,
        "agy" => call_agy_cli(spec, opts, prompt).await,
        "claude" => call_claude_cli(spec, opts, prompt).await,
        "codex_cli" => call_codex_cli(spec, opts, prompt).await,
        "openai" => call_openai_compat(spec, opts, prompt).await,
        "codex" => {
            let mut tmp = c.clone();
            tmp.model = spec.model.clone();
            match transport::complete(&tmp, prompt).await {
                Ok(text) => Ok(Completion {
                    text,
                    backend: spec.key(),
                    usage: TurnUsage {
                        requests: 1,
                        ..Default::default()
                    },
                }),
                Err(e) => {
                    let msg = e.to_string();
                    if looks_plan_exhausted(&msg) || msg.contains("429") {
                        Err(DispatchErr::RateLimited(msg))
                    } else {
                        Err(DispatchErr::Fatal(e))
                    }
                }
            }
        }
        _ => call_elmee_cli(spec, opts, prompt).await,
    }
}

async fn call_acp(
    spec: &BackendSpec,
    opts: &CallOptions<'_>,
    prompt: &str,
    on_event: &mut impl FnMut(&str, &str),
) -> Result<Completion, DispatchErr> {
    let cmd = if !spec.command.is_empty() {
        spec.command.clone()
    } else {
        std::env::var("PORF_ELMEE").unwrap_or_else(|_| "elmee".into())
    };
    let bin_name = Path::new(&cmd)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(&cmd);
    let is_elmee = bin_name == "elmee";
    let is_agy = bin_name == "agy" || bin_name == "antigravity";

    let mut args = if !spec.args.is_empty() {
        spec.args.clone()
    } else if is_agy {
        vec!["acp".into(), "--dangerously-skip-permissions".into()]
    } else {
        vec!["--acp".into(), "--no-session".into()]
    };
    let has_model = !spec.model.is_empty() && spec.model != "default";
    if is_elmee && has_model && !args.iter().any(|a| a == "-m" || a == "--model") {
        args.push("-m".into());
        args.push(spec.model.clone());
    }
    if is_elmee && !spec.effort.is_empty() && !args.iter().any(|a| a == "--reasoning-effort") {
        args.push("--reasoning-effort".into());
        args.push(spec.effort.clone());
    }
    let client = AcpClient::start(&cmd, &args, opts.cwd)
        .await
        .map_err(map_acp_err)?;
    let mut session = client
        .open_session(opts.cwd, opts.mcp_servers)
        .await
        .map_err(map_acp_err)?;
    if has_model {
        let _ = session.set_config("model", &spec.model).await;
    }
    if !spec.effort.is_empty() {
        let _ = session
            .set_config(
                if is_agy { "effort" } else { "reasoning_effort" },
                &spec.effort,
            )
            .await;
    }
    let full_prompt = if opts.system.is_empty() {
        prompt.to_owned()
    } else {
        format!("{}\n\n{prompt}", opts.system)
    };
    let turn = session
        .prompt(&full_prompt, opts.timeout, |k, v| on_event(k, v))
        .await;
    drop(session);
    client.close().await;
    let turn = turn.map_err(map_acp_err)?;
    Ok(Completion {
        text: turn.text,
        backend: spec.key(),
        usage: turn.usage,
    })
}

async fn run_stdin_cli(
    label: &str,
    bin: &str,
    args: &[String],
    cwd: &Path,
    timeout: Duration,
    stdin_payload: &str,
    backend_key: String,
) -> Result<Completion, DispatchErr> {
    let mut child = Command::new(bin)
        .args(args)
        .current_dir(cwd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .with_context(|| format!("Не удалось запустить {label} ({bin})"))
        .map_err(DispatchErr::Fatal)?;
    let output = tokio::time::timeout(timeout, async {
        let mut stdin = child.stdin.take().unwrap();
        stdin.write_all(stdin_payload.as_bytes()).await?;
        drop(stdin);
        child.wait_with_output().await
    })
    .await
    .map_err(|_| DispatchErr::Transient(format!("{label} timeout")))?
    .map_err(|e| DispatchErr::Transient(e.to_string()))?;

    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    if !output.status.success() {
        let combined = format!("{} {}", stderr.trim(), stdout.trim());
        if looks_plan_exhausted(&combined) || output.status.code() == Some(75) {
            return Err(DispatchErr::RateLimited(format!(
                "{label} {}: {}",
                output.status,
                stderr.trim()
            )));
        }
        return Err(DispatchErr::Fatal(anyhow::anyhow!(
            "{label} {}: {}",
            output.status,
            stderr.trim()
        )));
    }
    let text = stdout.trim().to_owned();
    if text.is_empty() {
        return Err(DispatchErr::Transient(format!("Пустой ответ {label}")));
    }
    Ok(Completion {
        text,
        backend: backend_key,
        usage: TurnUsage {
            requests: 1,
            ..Default::default()
        },
    })
}

async fn call_agy_cli(
    spec: &BackendSpec,
    opts: &CallOptions<'_>,
    prompt: &str,
) -> Result<Completion, DispatchErr> {
    let bin = if spec.command.is_empty() {
        "agy"
    } else {
        &spec.command
    };
    let mut args = vec![
        "-p".into(),
        "--output-format".into(),
        "text".into(),
        "--dangerously-skip-permissions".into(),
        "--disable-slash-commands".into(),
    ];
    if !spec.model.is_empty() && spec.model != "default" {
        args.push("--model".into());
        args.push(spec.model.clone());
    }
    if !spec.effort.is_empty() {
        args.push("--effort".into());
        args.push(spec.effort.clone());
    }
    let full = if opts.system.is_empty() {
        prompt.to_owned()
    } else {
        format!("{}\n\n{prompt}", opts.system)
    };
    args.push(full);
    run_stdin_cli("agy", bin, &args, opts.cwd, opts.timeout, "", spec.key()).await
}

async fn call_claude_cli(
    spec: &BackendSpec,
    opts: &CallOptions<'_>,
    prompt: &str,
) -> Result<Completion, DispatchErr> {
    let bin = if spec.command.is_empty() {
        "claude"
    } else {
        &spec.command
    };
    let mut args = vec![
        "-p".into(),
        "--bare".into(),
        "--dangerously-skip-permissions".into(),
    ];
    if !spec.model.is_empty() && spec.model != "default" {
        args.push("--model".into());
        args.push(spec.model.clone());
    }
    if !opts.system.is_empty() {
        args.push("--append-system-prompt".into());
        args.push(opts.system.to_owned());
    }
    run_stdin_cli(
        "claude",
        bin,
        &args,
        opts.cwd,
        opts.timeout,
        prompt,
        spec.key(),
    )
    .await
}

async fn call_codex_cli(
    spec: &BackendSpec,
    opts: &CallOptions<'_>,
    prompt: &str,
) -> Result<Completion, DispatchErr> {
    let bin = if spec.command.is_empty() {
        "codex"
    } else {
        &spec.command
    };
    let mut args = vec!["exec".into(), "--skip-git-repo-check".into()];
    if !spec.model.is_empty() && spec.model != "default" {
        args.push("-m".into());
        args.push(spec.model.clone());
    }
    args.push("-".into());
    let full = if opts.system.is_empty() {
        prompt.to_owned()
    } else {
        format!("{}\n\n{prompt}", opts.system)
    };
    run_stdin_cli(
        "codex",
        bin,
        &args,
        opts.cwd,
        opts.timeout,
        &full,
        spec.key(),
    )
    .await
}

fn map_acp_err(e: AcpError) -> DispatchErr {
    match e {
        AcpError::RateLimited(m) => DispatchErr::RateLimited(m),
        AcpError::Unavailable(m) | AcpError::TimedOut(m) => DispatchErr::Transient(m),
        AcpError::Protocol(m) => DispatchErr::Fatal(anyhow::anyhow!(m)),
    }
}

async fn call_openai_compat(
    spec: &BackendSpec,
    opts: &CallOptions<'_>,
    prompt: &str,
) -> Result<Completion, DispatchErr> {
    let base = spec.base_url.trim_end_matches('/');
    let url = format!("{base}/chat/completions");
    let client = reqwest::Client::builder()
        .timeout(opts.timeout)
        .build()
        .map_err(|e| DispatchErr::Fatal(e.into()))?;
    let mut req = client.post(&url).json(&json!({
        "model": spec.model,
        "messages": [
            {"role": "system", "content": opts.system},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.4
    }));
    if !spec.api_key_env.is_empty()
        && let Ok(key) = std::env::var(&spec.api_key_env)
        && !key.is_empty()
    {
        req = req.bearer_auth(key);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| DispatchErr::Transient(e.to_string()))?;
    let status = resp.status();
    let body = resp
        .text()
        .await
        .map_err(|e| DispatchErr::Transient(e.to_string()))?;
    if status == reqwest::StatusCode::TOO_MANY_REQUESTS || looks_plan_exhausted(&body) {
        return Err(DispatchErr::RateLimited(format!("{status}: {body}")));
    }
    if !status.is_success() {
        return Err(DispatchErr::Transient(format!("{status}: {body}")));
    }
    let v: serde_json::Value =
        serde_json::from_str(&body).map_err(|e| DispatchErr::Fatal(e.into()))?;
    let text = v["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_default()
        .to_owned();
    let usage = TurnUsage {
        input_tokens: v["usage"]["prompt_tokens"].as_u64().unwrap_or_default(),
        output_tokens: v["usage"]["completion_tokens"].as_u64().unwrap_or_default(),
        requests: 1,
        duration_ms: 0,
    };
    Ok(Completion {
        text,
        backend: spec.key(),
        usage,
    })
}

async fn call_elmee_cli(
    spec: &BackendSpec,
    opts: &CallOptions<'_>,
    prompt: &str,
) -> Result<Completion, DispatchErr> {
    let effort = if spec.effort.is_empty() {
        "low"
    } else {
        &spec.effort
    };
    let bin = if !spec.command.is_empty() {
        spec.command.clone()
    } else {
        std::env::var("PORF_ELMEE").unwrap_or_else(|_| "elmee".into())
    };
    let mut child = Command::new(&bin)
        .args([
            "--no-session",
            "--reasoning-effort",
            effort,
            "--tools",
            "",
            "--skills",
            "",
            "--max-steps",
            "1",
            "--system-prompt",
            opts.system,
            "-m",
            &spec.model,
            "-",
        ])
        .current_dir(opts.cwd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .context("Выполните porf login или настройте Elmee")
        .map_err(DispatchErr::Fatal)?;
    let output = tokio::time::timeout(opts.timeout, async {
        let mut stdin = child.stdin.take().unwrap();
        stdin.write_all(prompt.as_bytes()).await?;
        drop(stdin);
        child.wait_with_output().await
    })
    .await
    .map_err(|_| DispatchErr::Transient("Elmee timeout".into()))?
    .map_err(|e| DispatchErr::Transient(e.to_string()))?;

    let stderr = String::from_utf8_lossy(&output.stderr);
    if !stderr.is_empty() {
        eprint!("{stderr}");
    }
    if !output.status.success() {
        if looks_plan_exhausted(&stderr) || output.status.code() == Some(75) {
            return Err(DispatchErr::RateLimited(format!(
                "Elmee {}: {}",
                output.status,
                stderr.trim()
            )));
        }
        return Err(DispatchErr::Fatal(anyhow::anyhow!(
            "Elmee: {}",
            output.status
        )));
    }
    let text = String::from_utf8(output.stdout).map_err(|e| DispatchErr::Fatal(e.into()))?;
    if text.trim().is_empty() {
        return Err(DispatchErr::Transient("Пустой ответ Elmee".into()));
    }
    Ok(Completion {
        text,
        backend: spec.key(),
        usage: TurnUsage {
            requests: 1,
            ..Default::default()
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_json_fence_handles_codeblocks_and_prose_wrapper() {
        assert_eq!(
            strip_json_fence("```json\n{\"ok\":true}\n```"),
            "{\"ok\":true}"
        );
        assert_eq!(
            strip_json_fence("Вот ответ:\n{\"a\":1}\nГотово."),
            "{\"a\":1}"
        );
    }

    #[test]
    fn role_chain_falls_back_to_default_and_global_fallbacks() {
        let roles = RolesConfig {
            fallback: vec![BackendSpec {
                driver: "openai".into(),
                base_url: "http://127.0.0.1:1234/v1".into(),
                model: "qwen4".into(),
                ..Default::default()
            }],
            ..Default::default()
        };
        let chain = roles.chain_for("writer", "codex/gpt-6.2-sol");
        assert_eq!(chain.len(), 2);
        assert_eq!(chain[0].model, "codex/gpt-6.2-sol");
        assert!(chain[1].is_local());
    }
}
