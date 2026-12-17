//! Read-only Pulse MCP (`porf mcp-pulse`) — доступ внешних агентов к ленте, сюжетам, сущностям и сигналам.

use anyhow::Result;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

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
