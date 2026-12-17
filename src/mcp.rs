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

/// Publishing MCP (Headless AI-CMS): позволяет внешнему оркестратору Millwright (или
/// Foreman ACP-агенту) читать выпуски/Пульс и публиковать проверенные статьи в PORF.
pub fn publish_tool_definitions() -> Value {
    json!([
        {
            "name": "porf_list_issues",
            "description": "Список выпусков издания и их статей (номер, дата, заголовок, рубрики).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": { "type": "integer", "default": 10 }
                }
            }
        },
        {
            "name": "porf_get_article",
            "description": "Получить полный JSON статьи, источников, цитат и журнала исправлений по id.",
            "inputSchema": {
                "type": "object",
                "required": ["id"],
                "properties": { "id": { "type": "string" } }
            }
        },
        {
            "name": "porf_publish_article",
            "description": "Опубликовать новую (или обновить существующую) статью в последний выпуск через строгий desk::audit и FTS5-индекс.",
            "inputSchema": {
                "type": "object",
                "required": ["article"],
                "properties": {
                    "date": { "type": "string", "description": "Дата выпуска YYYY-MM-DD (по умолчанию сегодня)" },
                    "article": { "type": "object", "description": "Полный JSON-объект Article (id, section, thread, story, evidence, sources)" }
                }
            }
        },
        {
            "name": "porf_add_correction",
            "description": "Обновить заголовок/лид статьи и записать прозрачную пометку в журнал исправлений (corrections).",
            "inputSchema": {
                "type": "object",
                "required": ["id", "note"],
                "properties": {
                    "id": { "type": "string" },
                    "title": { "type": "string" },
                    "lead": { "type": "string" },
                    "note": { "type": "string", "description": "Причина исправления для читателя" }
                }
            }
        },
        {
            "name": "porf_pulse_snapshot",
            "description": "Свежие сюжеты и открытые сигналы Пульса для планирования новых материалов.",
            "inputSchema": {
                "type": "object",
                "properties": { "limit": { "type": "integer", "default": 15 } }
            }
        },
        {
            "name": "porf_factory_status",
            "description": "Список последних прогонов фабрик PORF (статусы, этапы, токены, расход USD).",
            "inputSchema": {
                "type": "object",
                "properties": { "limit": { "type": "integer", "default": 15 } }
            }
        },
        {
            "name": "porf_set_article_status",
            "description": "Изменить статус статьи (published/draft/review/scheduled/archived), задать publish_at и получить приватную превью-ссылку.",
            "inputSchema": {
                "type": "object",
                "required": ["id", "status"],
                "properties": {
                    "id": { "type": "string" },
                    "status": { "type": "string", "enum": ["published", "draft", "review", "scheduled", "archived"] },
                    "publish_at": { "type": "string", "description": "YYYY-MM-DDTHH:MM для scheduled" },
                    "slug": { "type": "string", "description": "Опциональный новый ЧПУ-слаг (старый автоматически получит 301-редирект)" }
                }
            }
        },
        {
            "name": "porf_list_revisions",
            "description": "История сохранённых ревизий статьи.",
            "inputSchema": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": { "type": "string" },
                    "limit": { "type": "integer", "default": 15 }
                }
            }
        },
        {
            "name": "porf_upsert_page",
            "description": "Создать или обновить статическую страницу /p/{slug} (Markdown).",
            "inputSchema": {
                "type": "object",
                "required": ["slug", "title", "body_md"],
                "properties": {
                    "slug": { "type": "string" },
                    "title": { "type": "string" },
                    "description": { "type": "string" },
                    "body_md": { "type": "string" },
                    "show_in_nav": { "type": "boolean", "default": true }
                }
            }
        },
        {
            "name": "porf_add_redirect",
            "description": "Добавить 301/302-редирект (с автоматической защитой от циклов).",
            "inputSchema": {
                "type": "object",
                "required": ["from_path", "to_path"],
                "properties": {
                    "from_path": { "type": "string" },
                    "to_path": { "type": "string" },
                    "code": { "type": "integer", "default": 301 },
                    "note": { "type": "string" }
                }
            }
        },
        {
            "name": "porf_list_media",
            "description": "Список изображений в медиатеке PORF (/media/{id}, размеры, alt, caption, credit).",
            "inputSchema": {
                "type": "object",
                "properties": { "limit": { "type": "integer", "default": 30 } }
            }
        },
        {
            "name": "porf_set_article_taxonomy",
            "description": "Назначить статье теги, серию, автора и флаг закрепления (pinned).",
            "inputSchema": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": { "type": "string" },
                    "tags_csv": { "type": "string", "description": "Теги через запятую" },
                    "series_slug": { "type": "string" },
                    "author_slug": { "type": "string" },
                    "pinned": { "type": "boolean", "default": false }
                }
            }
        },
        {
            "name": "porf_set_frontpage",
            "description": "Настроить курируемую главную (Hero-материал, плашку СРОЧНО и приоритетную серию).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "hero_article_id": { "type": "string" },
                    "breaking_text": { "type": "string" },
                    "breaking_url": { "type": "string" },
                    "breaking_active": { "type": "boolean", "default": false },
                    "featured_series": { "type": "string" }
                }
            }
        },
        {
            "name": "porf_list_tags",
            "description": "Список всех тегов, серий и авторов издания с числом опубликованных статей.",
            "inputSchema": { "type": "object", "properties": {} }
        }
    ])
}

fn dispatch_publish_tool(name: &str, args: &Value) -> Result<Value> {
    match name {
        "porf_list_issues" => {
            let limit = args["limit"].as_u64().unwrap_or(10).clamp(1, 50) as usize;
            let list: Vec<Value> = crate::archive()?
                .into_iter()
                .take(limit)
                .map(|(num, i)| {
                    json!({
                        "num": num,
                        "date": i.date,
                        "title": i.title,
                        "articles": i.articles.iter().map(|a| json!({
                            "id": a.id,
                            "section": a.section,
                            "title": a.story.title,
                            "updated_at": a.updated_at,
                            "corrections": a.corrections.len()
                        })).collect::<Vec<_>>()
                    })
                })
                .collect();
            Ok(json!({ "count": list.len(), "issues": list }))
        }
        "porf_get_article" => {
            let id = args["id"]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow::anyhow!("Укажите id статьи"))?;
            let (num, _, article) = crate::store::find_article(id)?
                .ok_or_else(|| anyhow::anyhow!("Статья '{id}' не найдена"))?;
            Ok(json!({ "issue_num": num, "article": article }))
        }
        "porf_publish_article" => {
            let date = args["date"]
                .as_str()
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| chrono::Local::now().date_naive().to_string());
            let article: crate::Article = serde_json::from_value(args["article"].clone())
                .map_err(|e| anyhow::anyhow!("Некорректный JSON статьи: {e}"))?;
            let id = crate::newsroom::publish_article(&date, article)?;
            Ok(json!({ "published": true, "article_id": id, "date": date }))
        }
        "porf_add_correction" => {
            let id = args["id"]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow::anyhow!("Укажите id статьи"))?;
            let note = args["note"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow::anyhow!("Укажите note (причину исправления)"))?;
            let (num, mut issue, _) = crate::store::find_article(id)?
                .ok_or_else(|| anyhow::anyhow!("Статья '{id}' не найдена"))?;
            let old = serde_json::to_string(&issue)?;
            let now = chrono::Local::now().format("%Y-%m-%d %H:%M").to_string();
            let art = issue
                .articles
                .iter_mut()
                .find(|a| a.id == id)
                .ok_or_else(|| anyhow::anyhow!("Статья '{id}' не найдена в выпуске #{num}"))?;
            if let Some(t) = args["title"].as_str().filter(|s| !s.trim().is_empty()) {
                art.story.title = t.trim().to_owned();
            }
            if let Some(l) = args["lead"].as_str().filter(|s| !s.trim().is_empty()) {
                art.story.lead = l.trim().to_owned();
            }
            art.updated_at = now.clone();
            art.corrections.push(crate::store::Correction {
                at: now,
                note: note.to_owned(),
            });
            crate::replace_issue(num, &old, &issue)?;
            Ok(json!({ "updated": true, "article_id": id, "issue_num": num }))
        }
        "porf_pulse_snapshot" => {
            let limit = args["limit"].as_u64().unwrap_or(15).clamp(1, 50) as usize;
            let signals = crate::signals::recent_filtered(limit, false).unwrap_or_default();
            let now = crate::pulse::now();
            let items: Vec<_> = crate::pulse::items(now - 48 * 3600, now + 60)
                .unwrap_or_default()
                .into_iter()
                .take(limit)
                .collect();
            Ok(json!({ "signals": signals, "items": items }))
        }
        "porf_factory_status" => {
            let limit = args["limit"].as_u64().unwrap_or(15).clamp(1, 50) as usize;
            let d = crate::db()?;
            let runs = crate::factory::runtime::list_runs(&d, limit)?;
            Ok(json!({ "count": runs.len(), "runs": runs }))
        }
        "porf_set_article_status" => {
            let id = args["id"]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow::anyhow!("Укажите id статьи"))?;
            let status =
                crate::cms::normalize_status(args["status"].as_str().unwrap_or("published"));
            let (num, mut issue, prev) = crate::store::find_article(id)?
                .ok_or_else(|| anyhow::anyhow!("Статья '{id}' не найдена"))?;
            let old_raw = serde_json::to_string(&issue)?;
            let old_slug = prev.effective_slug();
            let d = crate::db()?;
            let _ = crate::cms::save_revision(&d, num, &prev, &format!("MCP: статус -> {status}"));
            drop(d);
            let mut final_slug = old_slug.clone();
            if let Some(a) = issue.articles.iter_mut().find(|a| a.id == id) {
                a.status = status.to_owned();
                if let Some(pa) = args["publish_at"].as_str() {
                    a.publish_at = pa.trim().to_owned();
                }
                if let Some(new_s) = args["slug"].as_str().filter(|s| !s.trim().is_empty()) {
                    final_slug = crate::cms::slugify(new_s);
                    a.slug = final_slug.clone();
                }
                a.updated_at = chrono::Local::now().format("%Y-%m-%d %H:%M").to_string();
            }
            crate::replace_issue(num, &old_raw, &issue)?;
            if !old_slug.is_empty() && old_slug != final_slug {
                let _ = crate::cms::add_redirect(
                    &format!("/a/{old_slug}"),
                    &format!("/a/{final_slug}"),
                    301,
                    "MCP авторедирект при смене слага",
                );
            }
            let preview_path = format!("/preview/{id}/{}", crate::cms::preview_token(id));
            Ok(json!({
                "article_id": id,
                "status": status,
                "canonical_path": format!("/a/{final_slug}"),
                "preview_path": preview_path
            }))
        }
        "porf_list_revisions" => {
            let id = args["id"]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow::anyhow!("Укажите id статьи"))?;
            let limit = args["limit"].as_u64().unwrap_or(15).clamp(1, 50) as usize;
            let revs = crate::cms::list_revisions(id, limit)?;
            Ok(json!({ "count": revs.len(), "revisions": revs }))
        }
        "porf_upsert_page" => {
            let slug = args["slug"].as_str().unwrap_or_default();
            let title = args["title"].as_str().unwrap_or_default();
            let desc = args["description"].as_str().unwrap_or_default();
            let body_md = args["body_md"].as_str().unwrap_or_default();
            let show = args["show_in_nav"].as_bool().unwrap_or(true);
            let page = crate::cms::upsert_page(slug, title, desc, body_md, show)?;
            Ok(serde_json::to_value(page)?)
        }
        "porf_add_redirect" => {
            let from = args["from_path"].as_str().unwrap_or_default();
            let to = args["to_path"].as_str().unwrap_or_default();
            let code = args["code"].as_u64().unwrap_or(301) as u16;
            let note = args["note"].as_str().unwrap_or_default();
            let rule = crate::cms::add_redirect(from, to, code, note)?;
            Ok(serde_json::to_value(rule)?)
        }
        "porf_list_media" => {
            let limit = args["limit"].as_u64().unwrap_or(30).clamp(1, 100) as usize;
            let items = crate::cms::list_media(limit)?;
            Ok(json!({ "count": items.len(), "media": items }))
        }
        "porf_set_article_taxonomy" => {
            let id = args["id"]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow::anyhow!("Укажите id статьи"))?;
            let tags_csv = args["tags_csv"].as_str().unwrap_or_default();
            let series = args["series_slug"].as_str().unwrap_or_default();
            let author = args["author_slug"].as_str().unwrap_or_default();
            let pinned = args["pinned"].as_bool().unwrap_or(false);
            crate::cms::set_article_taxonomy(id, series, author, pinned, tags_csv)?;
            let updated = crate::cms::get_article_taxonomy(id)?;
            Ok(serde_json::to_value(updated)?)
        }
        "porf_set_frontpage" => {
            let cfg = crate::cms::FrontpageConfig {
                hero_article_id: args["hero_article_id"]
                    .as_str()
                    .unwrap_or_default()
                    .to_owned(),
                breaking_text: args["breaking_text"]
                    .as_str()
                    .unwrap_or_default()
                    .to_owned(),
                breaking_url: args["breaking_url"].as_str().unwrap_or_default().to_owned(),
                breaking_active: args["breaking_active"].as_bool().unwrap_or(false),
                featured_series: args["featured_series"]
                    .as_str()
                    .unwrap_or_default()
                    .to_owned(),
                updated_at: chrono::Local::now().timestamp(),
            };
            crate::cms::save_frontpage_config(&cfg)?;
            Ok(serde_json::to_value(cfg)?)
        }
        "porf_list_tags" => Ok(json!({
            "tags": crate::cms::list_tags_with_counts()?,
            "series": crate::cms::list_series()?,
            "authors": crate::cms::list_authors()?
        })),
        _ => anyhow::bail!("Неизвестный инструмент Publishing MCP: {name}"),
    }
}

/// Единый JSON-RPC 2.0 обработчик Publishing MCP (используется и `porf mcp-publish`, и `POST /mcp/publish`).
pub async fn handle_publish_rpc(msg: &Value) -> Option<Value> {
    let id = msg.get("id")?.clone();
    let method = msg
        .get("method")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let reply = match method {
        "initialize" => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": { "tools": {} },
                "serverInfo": { "name": "porf-publish-mcp", "version": env!("CARGO_PKG_VERSION") }
            }
        }),
        "tools/list" => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": { "tools": publish_tool_definitions() }
        }),
        "tools/call" => {
            let name = msg["params"]["name"]
                .as_str()
                .unwrap_or_default()
                .to_owned();
            let args = msg["params"]["arguments"].clone();
            let res = tokio::task::spawn_blocking(move || dispatch_publish_tool(&name, &args))
                .await
                .unwrap_or_else(|e| Err(anyhow::anyhow!("task failed: {e}")));
            match res {
                Ok(val) => json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": { "content": [{ "type": "text", "text": val.to_string() }] }
                }),
                Err(e) => json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "isError": true,
                        "content": [{ "type": "text", "text": format!("Ошибка: {e:#}") }]
                    }
                }),
            }
        }
        _ => json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": -32601, "message": format!("Method not supported: {method}") }
        }),
    };
    Some(reply)
}

/// Запускает Publishing MCP JSON-RPC 2.0 сервер over stdin/stdout (`porf mcp-publish`).
pub async fn serve_publish_stdio() -> Result<()> {
    let stdin = tokio::io::stdin();
    let mut stdout = tokio::io::stdout();
    let mut lines = BufReader::new(stdin).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(msg) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        if let Some(reply) = handle_publish_rpc(&msg).await {
            let mut out = reply.to_string();
            out.push('\n');
            stdout.write_all(out.as_bytes()).await?;
            stdout.flush().await?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn publish_mcp_lists_tools_and_rejects_unknown() {
        let init = handle_publish_rpc(&json!({"jsonrpc":"2.0","id":1,"method":"initialize"}))
            .await
            .unwrap();
        assert_eq!(init["result"]["serverInfo"]["name"], "porf-publish-mcp");
        let list = handle_publish_rpc(&json!({"jsonrpc":"2.0","id":2,"method":"tools/list"}))
            .await
            .unwrap();
        let tools = list["result"]["tools"].as_array().unwrap();
        assert!(tools.iter().any(|t| t["name"] == "porf_publish_article"));
        assert!(tools.iter().any(|t| t["name"] == "porf_add_correction"));
        let bad = handle_publish_rpc(&json!({
            "jsonrpc":"2.0","id":3,"method":"tools/call",
            "params":{"name":"nonexistent","arguments":{}}
        }))
        .await
        .unwrap();
        assert_eq!(bad["result"]["isError"], true);
    }
}
