//! **PorfCMS Publisher Agent** — ACP v1 (Agent Client Protocol) stdio сервер (`porf acp`).
//!
//! Позволяет IDE, чатам и внешним оркестраторам (например Millwright Foreman) общаться с PorfCMS
//! как с полноценным агентом-издателем. Все обращения к данным строго проходят через `Publishing MCP`.

use super::publish::handle_publish_rpc;
use anyhow::Result;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

pub async fn serve_acp_stdio() -> Result<()> {
    let stdin = BufReader::new(tokio::io::stdin());
    let mut lines = stdin.lines();
    let mut stdout = tokio::io::stdout();
    let mut next_sess = 1u64;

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
        let method = msg
            .get("method")
            .and_then(Value::as_str)
            .unwrap_or_default();

        match method {
            "initialize" => {
                write_json(
                    &mut stdout,
                    &json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "protocolVersion": 1,
                            "agentInfo": {
                                "name": "porf-publisher",
                                "version": env!("CARGO_PKG_VERSION")
                            },
                            "agentCapabilities": {
                                "loadSession": false,
                                "promptCapabilities": { "embeddedContext": false }
                            }
                        }
                    }),
                )
                .await?;
            }
            "session/new" => {
                let sid = format!("porf-pub-{next_sess}");
                next_sess += 1;
                write_json(
                    &mut stdout,
                    &json!({ "jsonrpc": "2.0", "id": id, "result": { "sessionId": sid } }),
                )
                .await?;
            }
            "session/cancel" => {
                write_json(
                    &mut stdout,
                    &json!({ "jsonrpc": "2.0", "id": id, "result": {} }),
                )
                .await?;
            }
            "session/prompt" => {
                let sid = msg["params"]["sessionId"]
                    .as_str()
                    .unwrap_or("porf-pub-0")
                    .to_owned();
                let prompt = extract_prompt(&msg["params"]);
                let reply = handle_prompt(&prompt).await;
                write_json(
                    &mut stdout,
                    &json!({
                        "jsonrpc": "2.0",
                        "method": "session/update",
                        "params": {
                            "sessionId": sid,
                            "update": {
                                "sessionUpdate": "agent_message_chunk",
                                "content": { "type": "text", "text": reply }
                            }
                        }
                    }),
                )
                .await?;
                write_json(
                    &mut stdout,
                    &json!({ "jsonrpc": "2.0", "id": id, "result": { "stopReason": "end_turn" } }),
                )
                .await?;
            }
            other => {
                write_json(
                    &mut stdout,
                    &json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": { "code": -32601, "message": format!("unsupported ACP method: {other}") }
                    }),
                )
                .await?;
            }
        }
    }
    Ok(())
}

fn extract_prompt(params: &Value) -> String {
    if let Some(arr) = params.get("prompt").and_then(Value::as_array) {
        let joined: Vec<&str> = arr
            .iter()
            .filter_map(|x| x.get("text").and_then(Value::as_str))
            .collect();
        if !joined.is_empty() {
            return joined.join("\n");
        }
    }
    params
        .get("prompt")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned()
}

async fn call_mcp(name: &str, arguments: Value) -> String {
    let req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": { "name": name, "arguments": arguments }
    });
    match handle_publish_rpc(&req).await {
        Some(resp) => resp["result"]["content"][0]["text"]
            .as_str()
            .map(str::to_owned)
            .unwrap_or_else(|| resp.to_string()),
        None => "empty reply".into(),
    }
}

async fn handle_prompt(prompt: &str) -> String {
    let trimmed = prompt.trim();
    let parts: Vec<&str> = trimmed.split_whitespace().collect();
    let cmd = parts.first().copied().unwrap_or("context").to_lowercase();
    match cmd.as_str() {
        "help" => [
            "PorfCMS Publisher ACP v1 commands (all mediated via Publishing MCP):",
            "  context          — Full editorial context (voice, rules, lessons, recent titles)",
            "  issues           — List recent issues and articles",
            "  article <id>     — Read full article JSON",
            "  search <query>   — BM25 FTS5 archive search",
            "  tags             — List tags, series, and authors",
            "  signals          — List open Seismograph signals & wire items",
            "  analytics [days] — 7-day privacy-first readership & subscribers",
            "  media            — List Media Library assets",
        ]
        .join("\n"),
        "context" => call_mcp("porf_editorial_context", json!({})).await,
        "issues" => call_mcp("porf_list_issues", json!({ "limit": 10 })).await,
        "article" if parts.len() >= 2 => {
            call_mcp("porf_get_article", json!({ "id": parts[1] })).await
        }
        "search" if parts.len() >= 2 => {
            call_mcp(
                "porf_search",
                json!({ "query": parts[1..].join(" "), "limit": 15 }),
            )
            .await
        }
        "tags" => call_mcp("porf_list_tags", json!({})).await,
        "signals" => call_mcp("porf_pulse_snapshot", json!({ "limit": 15 })).await,
        "analytics" => {
            let days = parts
                .get(1)
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(7);
            call_mcp("porf_get_analytics", json!({ "days": days })).await
        }
        "media" => call_mcp("porf_list_media", json!({ "limit": 30 })).await,
        _ => call_mcp("porf_editorial_context", json!({})).await,
    }
}

async fn write_json(stdout: &mut tokio::io::Stdout, val: &Value) -> Result<()> {
    let mut s = val.to_string();
    s.push('\n');
    stdout.write_all(s.as_bytes()).await?;
    stdout.flush().await?;
    Ok(())
}
