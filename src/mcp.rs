//! Built-in stdio MCP (Model Context Protocol) JSON-RPC 2.0 server (`porf mcp <work_dir>`).
//!
//! Attached automatically to ACP reporter sessions so any ACP-compatible agent
//! (`elmee --acp`, Claude, Codex, etc.) gets native, Rust-verified editorial tools.

use crate::tools::{self, VaultDossier, VerifiedFinding};
use anyhow::Result;
use serde_json::{Value, json};
use std::path::Path;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

pub async fn serve_stdio(work_dir: &Path) -> Result<()> {
    let stdin = BufReader::new(tokio::io::stdin());
    let mut lines = stdin.lines();
    let mut stdout = tokio::io::stdout();

    while let Some(line) = lines.next_line().await? {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(msg) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        let Some(id) = msg.get("id").cloned() else {
            // Notification (e.g. notifications/initialized) — no reply required.
            continue;
        };
        let method = msg["method"].as_str().unwrap_or_default();
        let params = &msg["params"];
        let resp = match method {
            "initialize" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": { "tools": {} },
                    "serverInfo": { "name": "porf-newsroom", "version": env!("CARGO_PKG_VERSION") }
                }
            }),
            "ping" => json!({ "jsonrpc": "2.0", "id": id, "result": {} }),
            "tools/list" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": { "tools": tool_definitions() }
            }),
            "tools/call" => {
                let name = params["name"].as_str().unwrap_or_default();
                let args = &params["arguments"];
                match dispatch_tool(work_dir, name, args).await {
                    Ok(val) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "content": [{ "type": "text", "text": val.to_string() }],
                            "isError": false
                        }
                    }),
                    Err(e) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "content": [{ "type": "text", "text": format!("Ошибка: {e:#}") }],
                            "isError": true
                        }
                    }),
                }
            }
            _ => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32601, "message": format!("Unknown MCP method: {method}") }
            }),
        };
        let mut out = resp.to_string();
        out.push('\n');
        stdout.write_all(out.as_bytes()).await?;
        stdout.flush().await?;
    }
    Ok(())
}

pub(crate) fn tool_definitions() -> Value {
    json!([
        {
            "name": "porf_search_web",
            "description": "Поиск по Hacker News (с обсуждениями), GitHub-репозиториям и научным статьям OpenAlex.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Поисковый запрос на английском или русском" },
                    "scope": { "type": "string", "enum": ["all", "hn", "github", "papers"], "default": "all" },
                    "limit": { "type": "integer", "default": 5 }
                },
                "required": ["query"]
            }
        },
        {
            "name": "porf_fetch_source",
            "description": "Скачать HTTPS-страницу (поддерживает arXiv /abs/ -> /html/), сохранить полный текст в Source Vault и вернуть source_id и текст.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "url": { "type": "string", "description": "HTTPS URL первоисточника" }
                },
                "required": ["url"]
            }
        },
        {
            "name": "porf_read_source",
            "description": "Дочитать следующий фрагмент уже сохранённого источника из Source Vault по source_id и смещению offset.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "source_id": { "type": "string" },
                    "offset": { "type": "integer", "default": 0 },
                    "limit": { "type": "integer", "default": 6000 }
                },
                "required": ["source_id"]
            }
        },
        {
            "name": "porf_search_archive",
            "description": "Поиск по прошлому архиву статей и памяти сюжетов (Editorial Memory) издания.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string" },
                    "limit": { "type": "integer", "default": 5 }
                },
                "required": ["query"]
            }
        },
        {
            "name": "porf_record_evidence",
            "description": "Сохранить проверенное свидетельство в Досье. Цитата проверяется на точное вхождение в источник в Source Vault.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "claim": { "type": "string", "description": "Конкретный тезис на языке издания" },
                    "kind": { "type": "string", "enum": ["fact", "vendor_claim", "contradiction", "code", "metric"] },
                    "source_id": { "type": "string", "description": "ID источника из porf_fetch_source" },
                    "quote": { "type": "string", "description": "Точная дословная цитата (>= 16 символов) из источника" },
                    "caveat": { "type": "string", "description": "Условия измерения, ограничения или оговорка" }
                },
                "required": ["claim", "kind", "source_id", "quote"]
            }
        },
        {
            "name": "porf_reject_pitch",
            "description": "Kill Switch: отклонить тему, если после проверки первоисточников за ней нет технической глубины (голый PR/маркетинг).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "reason": { "type": "string", "description": "Конкретная причина отказа" }
                },
                "required": ["reason"]
            }
        }
    ])
}

pub(crate) async fn dispatch_tool(work_dir: &Path, name: &str, args: &Value) -> Result<Value> {
    match name {
        "porf_search_web" => {
            let q = args["query"].as_str().unwrap_or_default();
            let scope = args["scope"].as_str().unwrap_or("all");
            let limit = args["limit"].as_u64().unwrap_or(5) as usize;
            tools::search_web(q, scope, limit).await
        }
        "porf_fetch_source" => {
            let url = args["url"].as_str().unwrap_or_default();
            tools::fetch_source(work_dir, url).await
        }
        "porf_read_source" => {
            let sid = args["source_id"].as_str().unwrap_or_default();
            let offset = args["offset"].as_u64().unwrap_or(0) as usize;
            let limit = args["limit"].as_u64().unwrap_or(6000) as usize;
            tools::read_vault_source(work_dir, sid, offset, limit)
        }
        "porf_search_archive" => {
            let q = args["query"].as_str().unwrap_or_default();
            let limit = args["limit"].as_u64().unwrap_or(5) as usize;
            tools::search_archive(q, limit)
        }
        "porf_record_evidence" => {
            let finding = VerifiedFinding {
                claim: args["claim"].as_str().unwrap_or_default().to_owned(),
                kind: args["kind"].as_str().unwrap_or("fact").to_owned(),
                source_id: args["source_id"].as_str().unwrap_or_default().to_owned(),
                quote: args["quote"].as_str().unwrap_or_default().to_owned(),
                caveat: args["caveat"].as_str().unwrap_or_default().to_owned(),
            };
            let mut dossier = VaultDossier::load(work_dir);
            dossier.record_finding(finding)?;
            dossier.save(work_dir)?;
            Ok(json!({ "ok": true, "total_findings": dossier.findings.len() }))
        }
        "porf_reject_pitch" => {
            let reason = args["reason"].as_str().unwrap_or("Недостаточно глубины");
            let mut dossier = VaultDossier::load(work_dir);
            dossier.viable = false;
            dossier.reject_reason = reason.to_owned();
            dossier.save(work_dir)?;
            Ok(json!({ "ok": true, "viable": false, "reason": reason }))
        }
        _ => anyhow::bail!("Неизвестный инструмент MCP: {name}"),
    }
}

/// Read-only MCP stdio сервер для Пульса (`porf mcp-pulse [DIR]`):
/// позволяет внешним агентам запрашивать кластеры, сигналы, сущности и поиск по ленте.
pub async fn serve_pulse_stdio() -> Result<()> {
    let stdin = BufReader::new(tokio::io::stdin());
    let mut lines = stdin.lines();
    let mut stdout = tokio::io::stdout();

    while let Some(line) = lines.next_line().await? {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(msg) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        let Some(id) = msg.get("id").cloned() else {
            continue;
        };
        let method = msg["method"].as_str().unwrap_or_default();
        let params = &msg["params"];
        let resp = match method {
            "initialize" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": { "tools": {} },
                    "serverInfo": { "name": "porf-pulse", "version": env!("CARGO_PKG_VERSION") }
                }
            }),
            "ping" => json!({ "jsonrpc": "2.0", "id": id, "result": {} }),
            "tools/list" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": { "tools": pulse_tool_definitions() }
            }),
            "tools/call" => {
                let name = params["name"].as_str().unwrap_or_default();
                let args = &params["arguments"];
                match dispatch_pulse_tool(name, args) {
                    Ok(val) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "content": [{ "type": "text", "text": val.to_string() }],
                            "isError": false
                        }
                    }),
                    Err(e) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "content": [{ "type": "text", "text": format!("Ошибка: {e:#}") }],
                            "isError": true
                        }
                    }),
                }
            }
            _ => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32601, "message": format!("Unknown MCP method: {method}") }
            }),
        };
        let mut out = resp.to_string();
        out.push('\n');
        stdout.write_all(out.as_bytes()).await?;
        stdout.flush().await?;
    }
    Ok(())
}

fn pulse_tool_definitions() -> Value {
    json!([
        {
            "name": "pulse_recent_stories",
            "description": "Кластеризованные сюжеты Пульса с весом источников, темами, сущностями и Blindspot-флагами.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "hours": { "type": "integer", "default": 48 },
                    "topic": { "type": "string", "description": "Фильтр по теме Пульса" },
                    "min_sources": { "type": "integer", "default": 1 },
                    "limit": { "type": "integer", "default": 20 }
                }
            }
        },
        {
            "name": "pulse_signals",
            "description": "Активные сигналы Пульса (watchlist, convergence, velocity, spike, novelty).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": { "type": "integer", "default": 20 },
                    "include_closed": { "type": "boolean", "default": false }
                }
            }
        },
        {
            "name": "pulse_search",
            "description": "Поиск по ленте Пульса за последние 30 дней по ключевым словам.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string" },
                    "limit": { "type": "integer", "default": 15 }
                },
                "required": ["query"]
            }
        },
        {
            "name": "pulse_entity",
            "description": "Хронология упоминаний и связанные сущности по slug или имени сущности.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "entity": { "type": "string", "description": "Имя или slug сущности" },
                    "limit": { "type": "integer", "default": 20 }
                },
                "required": ["entity"]
            }
        }
    ])
}

fn dispatch_pulse_tool(name: &str, args: &Value) -> Result<Value> {
    let cfg = crate::config()?;
    match name {
        "pulse_recent_stories" => {
            let p = cfg
                .pulse
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("Раздел [pulse] не настроен"))?;
            let hours = args["hours"].as_i64().unwrap_or(48).clamp(1, 336);
            let topic = args["topic"].as_str().unwrap_or_default().trim();
            let min_sources = args["min_sources"].as_u64().unwrap_or(1) as usize;
            let limit = args["limit"].as_u64().unwrap_or(20).clamp(1, 100) as usize;
            let now = crate::pulse::now();
            let mut list = crate::stories::recent(p, now - hours * 3600, now)?;
            list.retain(|s| {
                s.sources >= min_sources
                    && (topic.is_empty() || s.topics.iter().any(|t| t.eq_ignore_ascii_case(topic)))
            });
            list.sort_by(|a, b| b.score.total_cmp(&a.score));
            list.truncate(limit);
            Ok(json!({ "count": list.len(), "stories": list }))
        }
        "pulse_signals" => {
            let limit = args["limit"].as_u64().unwrap_or(20).clamp(1, 100) as usize;
            let include_closed = args["include_closed"].as_bool().unwrap_or(false);
            let list = crate::signals::recent_filtered(limit, include_closed)?;
            Ok(json!({ "count": list.len(), "signals": list }))
        }
        "pulse_search" => {
            let q = args["query"].as_str().unwrap_or_default().trim();
            let limit = args["limit"].as_u64().unwrap_or(15).clamp(1, 50) as usize;
            let terms: Vec<String> = q.split_whitespace().map(|w| w.to_lowercase()).collect();
            let now = crate::pulse::now();
            let hits: Vec<_> = crate::pulse::items(now - 30 * 86400, now + 60)?
                .into_iter()
                .filter(|i| {
                    let hay = format!("{} {} {}", i.title, i.text, i.source).to_lowercase();
                    terms.iter().all(|t| hay.contains(t))
                })
                .take(limit)
                .collect();
            Ok(json!({ "count": hits.len(), "items": hits }))
        }
        "pulse_entity" => {
            let raw = args["entity"].as_str().unwrap_or_default();
            let slug = crate::entities::slugify(raw);
            let limit = args["limit"].as_u64().unwrap_or(20).clamp(1, 50) as usize;
            let (ename, items, co) = crate::entities::timeline(&slug, limit)?;
            Ok(
                json!({ "slug": slug, "name": ename, "count": items.len(), "co_occurring": co, "items": items }),
            )
        }
        _ => anyhow::bail!("Неизвестный инструмент Pulse MCP: {name}"),
    }
}
