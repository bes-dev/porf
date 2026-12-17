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

fn tool_definitions() -> Value {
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

async fn dispatch_tool(work_dir: &Path, name: &str, args: &Value) -> Result<Value> {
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
