//! Headless AI-CMS Publishing MCP (`porf mcp-publish` + `POST /mcp/publish`, 14 инструментов).

use anyhow::Result;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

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
        },
        {
            "name": "porf_editorial_context",
            "description": "Полный онбординг-снимок издания для ИИ-агента: голос, правила рубрик, уроки редактора, главная, теги/серии/авторы и последние 25 заголовков.",
            "inputSchema": { "type": "object", "properties": {} }
        },
        {
            "name": "porf_search",
            "description": "Полнотекстовый FTS5 BM25 поиск по архиву статей для проверки дублей и внутренней перелинковки.",
            "inputSchema": {
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": { "type": "string" },
                    "limit": { "type": "integer", "default": 15 }
                }
            }
        },
        {
            "name": "porf_create_draft",
            "description": "Идемпотентное создание новой статьи/черновика (поддерживает idempotency_key, status draft|review|scheduled|published, теги, серию и автора).",
            "inputSchema": {
                "type": "object",
                "required": ["title", "blocks"],
                "properties": {
                    "idempotency_key": { "type": "string" },
                    "title": { "type": "string" },
                    "lead": { "type": "string" },
                    "section": { "type": "string" },
                    "status": { "type": "string", "default": "draft" },
                    "slug": { "type": "string" },
                    "publish_at": { "type": "string" },
                    "hero_media": { "type": "string" },
                    "tags_csv": { "type": "string" },
                    "series_slug": { "type": "string" },
                    "author_slug": { "type": "string" },
                    "blocks": { "type": "array" },
                    "sources": { "type": "array" },
                    "evidence": { "type": "array" }
                }
            }
        },
        {
            "name": "porf_update_article",
            "description": "Обновление полей или блоков статьи с проверкой expected_version (optimistic locking) и сохранением ревизии.",
            "inputSchema": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": { "type": "string" },
                    "expected_version": { "type": "integer" },
                    "title": { "type": "string" },
                    "lead": { "type": "string" },
                    "section": { "type": "string" },
                    "slug": { "type": "string" },
                    "status": { "type": "string" },
                    "hero_media": { "type": "string" },
                    "blocks": { "type": "array" },
                    "note": { "type": "string" }
                }
            }
        },
        {
            "name": "porf_patch_block",
            "description": "Точечная правка одного блока статьи (op: replace|insert|append|delete) с проверкой expected_version.",
            "inputSchema": {
                "type": "object",
                "required": ["id", "op"],
                "properties": {
                    "id": { "type": "string" },
                    "op": { "type": "string", "enum": ["replace", "insert", "append", "delete"] },
                    "index": { "type": "integer", "default": 0 },
                    "block": { "type": "object" },
                    "expected_version": { "type": "integer" },
                    "note": { "type": "string" }
                }
            }
        },
        {
            "name": "porf_lint_draft",
            "description": "Quality Gate CMS: прогон анти-слоп линтера и структурных проверок черновика до публикации.",
            "inputSchema": {
                "type": "object",
                "required": ["article"],
                "properties": { "article": { "type": "object" } }
            }
        },
        {
            "name": "porf_upload_media",
            "description": "Загрузка изображения (PNG/JPEG/WebP/GIF/SVG в base64) в Медиатеку с возвратом /media/{id} и размеров.",
            "inputSchema": {
                "type": "object",
                "required": ["filename", "data_base64"],
                "properties": {
                    "filename": { "type": "string" },
                    "data_base64": { "type": "string" },
                    "alt": { "type": "string" },
                    "caption": { "type": "string" },
                    "credit": { "type": "string" }
                }
            }
        },
        {
            "name": "porf_revert_revision",
            "description": "Откатить статью к указанной ревизии (rev_id из porf_list_revisions).",
            "inputSchema": {
                "type": "object",
                "required": ["id", "rev_id"],
                "properties": {
                    "id": { "type": "string" },
                    "rev_id": { "type": "integer" }
                }
            }
        },
        {
            "name": "porf_get_analytics",
            "description": "Приватная аналитика читаемости за N дней (топ-материалы, просмотры, активные подписчики, открытые сигналы Seismograph).",
            "inputSchema": {
                "type": "object",
                "properties": { "days": { "type": "integer", "default": 7 } }
            }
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
            let now = chrono::Local::now().format("%Y-%m-%d %H:%M").to_string();
            let title_arg = args["title"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let lead_arg = args["lead"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let (num, _) = crate::store::update_article(id, |_, art| {
                if let Some(t) = title_arg {
                    art.story.title = t.to_owned();
                }
                if let Some(l) = lead_arg {
                    art.story.lead = l.to_owned();
                }
                art.updated_at = now.clone();
                art.corrections.push(crate::store::Correction {
                    at: now.clone(),
                    note: note.to_owned(),
                });
                Ok(())
            })?;
            Ok(json!({ "updated": true, "article_id": id, "issue_num": num }))
        }
        "porf_pulse_snapshot" => {
            let limit = args["limit"].as_u64().unwrap_or(15).clamp(1, 50) as usize;
            let signals = crate::pulse::recent_signals(limit, false).unwrap_or_default();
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
        "porf_editorial_context" => crate::cms::editorial_context_json(),
        "porf_search" => {
            let q = args["query"]
                .as_str()
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| anyhow::anyhow!("Укажите query"))?;
            let limit = args["limit"].as_u64().unwrap_or(15).clamp(1, 50) as usize;
            crate::cms::search_articles_json(q, limit)
        }
        "porf_create_draft" => {
            let input: crate::cms::CreateArticleInput = serde_json::from_value(args.clone())
                .map_err(|e| anyhow::anyhow!("Некорректные параметры porf_create_draft: {e}"))?;
            let res = crate::cms::create_article_idempotent(input)?;
            Ok(serde_json::to_value(res)?)
        }
        "porf_update_article" => {
            let id = args["id"]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow::anyhow!("Укажите id статьи"))?;
            let patch: crate::cms::UpdateArticlePatch = serde_json::from_value(args.clone())
                .map_err(|e| anyhow::anyhow!("Некорректные параметры porf_update_article: {e}"))?;
            let res = crate::cms::update_article_versioned(id, patch)?;
            Ok(serde_json::to_value(res)?)
        }
        "porf_patch_block" => {
            let id = args["id"]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow::anyhow!("Укажите id статьи"))?;
            let op = args["op"].as_str().unwrap_or("replace");
            let index = args["index"].as_u64().unwrap_or(0) as usize;
            let block = if args["block"].is_object() {
                Some(serde_json::from_value(args["block"].clone())?)
            } else {
                None
            };
            let exp_ver = args["expected_version"].as_i64();
            let note = args["note"].as_str().unwrap_or_default();
            let res = crate::cms::patch_article_block(id, op, index, block, exp_ver, note)?;
            Ok(serde_json::to_value(res)?)
        }
        "porf_lint_draft" => {
            let art: crate::Article = serde_json::from_value(args["article"].clone())
                .map_err(|e| anyhow::anyhow!("Некорректный JSON статьи: {e}"))?;
            crate::cms::lint_draft_json(&art)
        }
        "porf_upload_media" => {
            let filename = args["filename"].as_str().unwrap_or("upload.png");
            let b64 = args["data_base64"]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow::anyhow!("Укажите data_base64"))?;
            let bytes = crate::cms::decode_base64(b64)?;
            let item = crate::cms::store_media(
                filename,
                &bytes,
                args["alt"].as_str().unwrap_or_default(),
                args["caption"].as_str().unwrap_or_default(),
                args["credit"].as_str().unwrap_or_default(),
            )?;
            Ok(json!({
                "id": item.id,
                "url": format!("/media/{}", item.id),
                "mime": item.mime,
                "width": item.width,
                "height": item.height,
                "bytes": item.bytes
            }))
        }
        "porf_revert_revision" => {
            let id = args["id"]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow::anyhow!("Укажите id статьи"))?;
            let rev_id = args["rev_id"]
                .as_i64()
                .ok_or_else(|| anyhow::anyhow!("Укажите rev_id"))?;
            let (_, old_art) = crate::cms::get_revision_article(rev_id)?
                .ok_or_else(|| anyhow::anyhow!("Ревизия #{rev_id} не найдена"))?;
            let res = crate::cms::update_article_versioned(
                id,
                crate::cms::UpdateArticlePatch {
                    title: Some(old_art.story.title),
                    lead: Some(old_art.story.lead),
                    section: Some(old_art.section),
                    blocks: Some(old_art.story.blocks),
                    note: format!("MCP откат к ревизии #{rev_id}"),
                    ..Default::default()
                },
            )?;
            Ok(serde_json::to_value(res)?)
        }
        "porf_get_analytics" => {
            let days = args["days"].as_u64().unwrap_or(7);
            crate::cms::analytics_summary_json(days)
        }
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
