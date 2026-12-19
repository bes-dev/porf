//! Headless Agent-Native Publishing MCP (`porf mcp-publish` + `POST /mcp/publish`, 38 инструментов)
//! и публичный Read-Only Reader MCP (`POST /mcp/read`, 5 инструментов).

use anyhow::Result;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

fn living_tool_definitions() -> Vec<Value> {
    vec![
        json!({
            "name": "porf_append_story_update",
            "description": "Дописать хронологический апдейт внутрь существующего Живого Сюжета (Living Story) на месте без создания дубля, с ревизией и webhook story.updated.",
            "inputSchema": {
                "type": "object",
                "required": ["article_id", "headline", "body"],
                "properties": {
                    "article_id": { "type": "string" },
                    "headline": { "type": "string" },
                    "body": { "type": "string" },
                    "source_url": { "type": "string" },
                    "significance": { "type": "number" },
                    "tldr": { "type": "array", "items": { "type": "string" } },
                    "expected_version": { "type": "integer" }
                }
            }
        }),
        json!({
            "name": "porf_upsert_entity",
            "description": "Создать или обновить страницу сущности домена (/entity/{slug}): компания, модель, протокол, репо, персона, регулятор.",
            "inputSchema": {
                "type": "object",
                "required": ["name"],
                "properties": {
                    "slug": { "type": "string" },
                    "name": { "type": "string" },
                    "kind": { "type": "string", "enum": ["company", "model", "protocol", "repo", "person", "regulation", "concept"] },
                    "summary": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "porf_link_entities",
            "description": "Привязать список сущностей домена к живому сюжету или сигналу (несуществующие сущности создаются автоматически).",
            "inputSchema": {
                "type": "object",
                "required": ["article_id", "entities"],
                "properties": {
                    "article_id": { "type": "string" },
                    "entities": { "type": "array", "items": { "type": "string" } }
                }
            }
        }),
        json!({
            "name": "porf_build_digest",
            "description": "Собрать утренний (daily) или недельный (weekly) авто-дайджест из уже опубликованных Живых Сюжетов и Сигналов без лишней генерации LLM.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "kind": { "type": "string", "enum": ["daily", "weekly"] },
                    "hours": { "type": "integer" },
                    "min_significance": { "type": "number" },
                    "title": { "type": "string" },
                    "intro": { "type": "string" }
                }
            }
        }),
    ]
}

pub fn publish_tool_definitions() -> Value {
    let mut base = json!([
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
                    "blocks": { "type": "array", "items": { "type": "object" } },
                    "sources": { "type": "array", "items": { "type": "object" } },
                    "evidence": { "type": "array", "items": { "type": "object" } },
                    "format": { "type": "string", "enum": ["signal", "story", "deep"] },
                    "significance": { "type": "number", "description": "Индекс значимости строго по шкале 0.0..10.0 (например 7.8)" },
                    "tldr": { "type": "array", "items": { "type": "string" } },
                    "perspectives": { "type": "array", "items": { "type": "object" } },
                    "updates": { "type": "array", "items": { "type": "object" } },
                    "blindspot": { "type": "string" },
                    "entities": { "type": "array", "items": { "type": "string" } },
                    "claim_ids": { "type": "array", "items": { "type": "string" }, "description": "ID утверждений из Claim Graph для мгновенной привязки к сюжету" }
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
                    "blocks": { "type": "array", "items": { "type": "object" } },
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
        },
        {
            "name": "porf_upsert_series",
            "description": "Создать или обновить сюжетную серию / спецпроект (/series/{slug}).",
            "inputSchema": {
                "type": "object",
                "required": ["title"],
                "properties": {
                    "slug": { "type": "string" },
                    "title": { "type": "string" },
                    "description": { "type": "string" },
                    "cover_media_id": { "type": "string" }
                }
            }
        },
        {
            "name": "porf_upsert_author",
            "description": "Создать или обновить профиль автора / ИИ-корреспондента (/author/{slug}).",
            "inputSchema": {
                "type": "object",
                "required": ["name"],
                "properties": {
                    "slug": { "type": "string" },
                    "name": { "type": "string" },
                    "role": { "type": "string" },
                    "bio": { "type": "string" },
                    "avatar_url": { "type": "string" },
                    "is_ai": { "type": "boolean", "default": true }
                }
            }
        },
        {
            "name": "porf_list_notes",
            "description": "Получить заметки на полях (правки/вопросы редактора), оставленные на статье или по всему изданию.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "article_id": { "type": "string" },
                    "limit": { "type": "integer", "default": 30 }
                }
            }
        },
        {
            "name": "porf_reply_note",
            "description": "Записать ответ агента на заметку на полях (note_id из porf_list_notes).",
            "inputSchema": {
                "type": "object",
                "required": ["note_id", "answer"],
                "properties": {
                    "note_id": { "type": "integer" },
                    "answer": { "type": "string" }
                }
            }
        },
        {
            "name": "porf_crosspost",
            "description": "Идемпотентно анонсировать опубликованную статью в Telegram или Webhook (с UTM и /og/{id}.png).",
            "inputSchema": {
                "type": "object",
                "required": ["article_id", "channel"],
                "properties": {
                    "article_id": { "type": "string" },
                    "channel": { "type": "string", "enum": ["telegram", "webhook"] }
                }
            }
        }
    ]);
    if let Some(arr) = base.as_array_mut() {
        arr.extend(living_tool_definitions());
        arr.extend(knowledge_tool_definitions());
        arr.extend(pitch_tool_definitions());
    }
    base
}

fn pitch_tool_definitions() -> Vec<Value> {
    vec![
        json!({
            "name": "porf_get_editorial_context",
            "description": "Получить полный контекст для Редакционной планёрки (Assignment Desk): хартию, дневной бюджет, якорную шкалу значимости, статьи за 14 дней, активные сюжетные ветки (storylines), решения планёрок за 72ч, правила вкуса (kg_taste_diffs) и свежий пул кандидатов из Seismograph.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "window_hours": { "type": "integer", "minimum": 1, "maximum": 168, "default": 48 },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 80, "default": 45 }
                }
            }
        }),
        json!({
            "name": "porf_record_pitch",
            "description": "Зафиксировать решение Редакционной планёрки по кандидату (deep_semaform | fast_signal | update_story | watch | reject) в Pitch Board / Kill Log. Если решение прошло авто-политику и auto_dispatch=true, сразу ставит заказ репортёру в Millwright.",
            "inputSchema": {
                "type": "object",
                "required": ["title", "archetype", "decision", "significance", "reason"],
                "properties": {
                    "session_id": { "type": "string" },
                    "candidate_id": { "type": "string" },
                    "title": { "type": "string" },
                    "lead_url": { "type": "string" },
                    "archetype": {
                        "type": "string",
                        "enum": [
                            "model_or_product_release",
                            "research_breakthrough",
                            "security_incident",
                            "ecosystem_shift",
                            "phenomenon_or_trend",
                            "primary_essay",
                            "minor_patch",
                            "pr_case_study",
                            "unverified_rumor",
                            "secondary_rehash",
                            "duplicate",
                            "out_of_scope"
                        ]
                    },
                    "decision": {
                        "type": "string",
                        "enum": ["deep_semaform", "fast_signal", "update_story", "watch", "reject"]
                    },
                    "significance": { "type": "number", "description": "Откалиброванная по якорной шкале значимость 0.0..10.0" },
                    "impact_score": { "type": "number" },
                    "evidence_score": { "type": "number" },
                    "novelty_score": { "type": "number" },
                    "angle": { "type": "string", "description": "Точный редакционный угол подачи для репортёра" },
                    "reason": { "type": "string", "description": "Краткое обоснование решения (для Pitch Board / Kill Log)" },
                    "target_story_id": { "type": "string", "description": "ID существующего Живого Сюжета при decision=update_story" },
                    "storyline_slug": { "type": "string" },
                    "primary_urls": { "type": "array", "items": { "type": "string" } },
                    "entities": { "type": "array", "items": { "type": "string" } },
                    "auto_dispatch": { "type": "boolean", "default": true }
                }
            }
        }),
        json!({
            "name": "porf_list_pitches",
            "description": "Показать журнал питчей и Kill Log редакции.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "decision": { "type": "string" },
                    "status": { "type": "string" },
                    "limit": { "type": "integer", "default": 40 }
                }
            }
        }),
        json!({
            "name": "porf_update_pitch_status",
            "description": "Обновить статус питча (published после выхода статьи, killed при kill-switch репортёра, watching или rejected_by_human).",
            "inputSchema": {
                "type": "object",
                "required": ["pitch_id", "status"],
                "properties": {
                    "pitch_id": { "type": "string" },
                    "status": { "type": "string", "enum": ["proposed", "approved", "dispatched", "published", "watching", "rejected_by_human", "killed"] },
                    "reason": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "porf_import_media_from_url",
            "description": "Скачать реальное изображение или официальную обложку (og:image / twitter:image) со страницы первоисточника в локальную медиатеку var/media/ и вернуть media_id для hero_media.",
            "inputSchema": {
                "type": "object",
                "required": ["url"],
                "properties": {
                    "url": { "type": "string", "description": "Прямой HTTPS URL изображения или URL статьи первоисточника (будет извлечён og:image)" },
                    "alt": { "type": "string" },
                    "caption": { "type": "string" },
                    "credit": { "type": "string" },
                    "article_id": { "type": "string", "description": "Если указан, сразу привязывает скачанное изображение как hero_media этой статьи" }
                }
            }
        }),
        json!({
            "name": "porf_radar_list_stations",
            "description": "Получить список всех активных станций радара Seismograph (здоровье, ошибки, число наблюдений) и динамически добавленных станций (managed_stations).",
            "inputSchema": { "type": "object", "properties": {} }
        }),
        json!({
            "name": "porf_radar_probe_station",
            "description": "Живая проверка источника-кандидата через Seismograph без сохранения: проверяет доступность и число записей для rss, reddit (r/Subreddit), bluesky (@handle), telegram (@channel), github_releases (owner/repo), arxiv, openalex, json_api или page_diff.",
            "inputSchema": {
                "type": "object",
                "required": ["kind", "target"],
                "properties": {
                    "kind": { "type": "string", "enum": ["rss", "reddit", "bluesky", "telegram", "github_releases", "arxiv", "openalex", "hackernews", "json_api", "page_diff"] },
                    "target": { "type": "string", "description": "URL фида, r/Subreddit, @handle.bsky.social, @telegram_channel или owner/repo" },
                    "name": { "type": "string" },
                    "domain": { "type": "string", "default": "tech" },
                    "tier": { "type": "integer", "minimum": 1, "maximum": 4, "default": 2 },
                    "selector": { "type": "string" },
                    "title_field": { "type": "string" },
                    "url_field": { "type": "string" },
                    "summary_field": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "porf_radar_manage_station",
            "description": "Добавить проверенную станцию в радар Seismograph (action='add', с обязательной живой проверкой) или удалить сломанную/шумную динамическую станцию (action='remove').",
            "inputSchema": {
                "type": "object",
                "required": ["action"],
                "properties": {
                    "action": { "type": "string", "enum": ["add", "remove"] },
                    "id": { "type": "string", "description": "ID станции (обязателен для remove, опционален для add)" },
                    "name": { "type": "string" },
                    "kind": { "type": "string", "enum": ["rss", "reddit", "bluesky", "telegram", "github_releases", "arxiv", "openalex", "hackernews", "json_api", "page_diff"] },
                    "target": { "type": "string" },
                    "domain": { "type": "string", "default": "tech" },
                    "tier": { "type": "integer", "minimum": 1, "maximum": 4, "default": 2 },
                    "region": { "type": "string", "default": "GLOBAL" },
                    "language": { "type": "string", "default": "en" },
                    "selector": { "type": "string" },
                    "title_field": { "type": "string" },
                    "url_field": { "type": "string" },
                    "summary_field": { "type": "string" },
                    "note": { "type": "string", "description": "Зачем этот источник нужен изданию" }
                }
            }
        }),
    ]
}

fn knowledge_tool_definitions() -> Vec<Value> {
    vec![
        json!({
            "name": "porf_upsert_source",
            "description": "Зарегистрировать первоисточник в Source Vault (canonical HTTPS URL, tier 1..4, тип release|paper|postmortem|filing|official_blog|media, выдержка-снапшот).",
            "inputSchema": {
                "type": "object",
                "required": ["url"],
                "properties": {
                    "url": { "type": "string" },
                    "title": { "type": "string" },
                    "source_type": { "type": "string", "enum": ["release", "paper", "postmortem", "filing", "official_blog", "media"] },
                    "tier": { "type": "integer", "minimum": 1, "maximum": 4, "default": 2 },
                    "published_at": { "type": "string" },
                    "snapshot_excerpt": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "porf_upsert_quote",
            "description": "Сохранить дословную цитату (Quote) с привязкой к source_id из Source Vault.",
            "inputSchema": {
                "type": "object",
                "required": ["source_id", "verbatim_text"],
                "properties": {
                    "source_id": { "type": "string" },
                    "verbatim_text": { "type": "string" },
                    "context_locator": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "porf_upsert_claim",
            "description": "Создать или обновить атомарное утверждение (Claim) в Claim Graph. Epistemic Gatekeeper требует минимум 1 валидный quote_id (No Quote — No Claim).",
            "inputSchema": {
                "type": "object",
                "required": ["statement", "quote_ids"],
                "properties": {
                    "id": { "type": "string" },
                    "statement": { "type": "string" },
                    "quote_ids": { "type": "array", "items": { "type": "string" } },
                    "entity_slugs": { "type": "array", "items": { "type": "string" } }
                }
            }
        }),
        json!({
            "name": "porf_verify_claim",
            "description": "Изменить эпистемический статус Claim (verified|single_source|disputed|retracted). При disputed/retracted автоматически добавляет прозрачное исправление во все связанные сюжеты и шлёт webhook claim.disputed.",
            "inputSchema": {
                "type": "object",
                "required": ["claim_id", "status"],
                "properties": {
                    "claim_id": { "type": "string" },
                    "status": { "type": "string", "enum": ["verified", "single_source", "disputed", "retracted"] },
                    "correction_note": { "type": "string" },
                    "disputed_by_claim_id": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "porf_link_story_claims",
            "description": "Привязать верифицированные claim_ids к живому сюжету (story_id).",
            "inputSchema": {
                "type": "object",
                "required": ["story_id", "claim_ids"],
                "properties": {
                    "story_id": { "type": "string" },
                    "claim_ids": { "type": "array", "items": { "type": "string" } },
                    "role": { "type": "string", "enum": ["fact", "tldr", "update", "dispute"], "default": "fact" }
                }
            }
        }),
        json!({
            "name": "porf_query_claims",
            "description": "Поиск по Claim Graph (по сущности, статусу verified|single_source|disputed|retracted или тексту) для фактчекинга и аудита опровержений.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "status": { "type": "string" },
                    "entity": { "type": "string" },
                    "q": { "type": "string" },
                    "limit": { "type": "integer", "default": 30 }
                }
            }
        }),
        json!({
            "name": "porf_get_charter",
            "description": "Получить машиночитаемую Доменную Хартию ([domain]), политику автономии публикаций и последние Taste Diffs правок главреда.",
            "inputSchema": { "type": "object", "properties": {} }
        }),
        json!({
            "name": "porf_save_taste_rule",
            "description": "Сохранить дистиллированное правило стиля редакции (замыкает петлю Taste Diff Loop после анализа правок главреда).",
            "inputSchema": {
                "type": "object",
                "required": ["rule"],
                "properties": {
                    "story_id": { "type": "string" },
                    "rule": { "type": "string" }
                }
            }
        }),
    ]
}

fn check_mcp_rbac(role: &str, name: &str, args: &Value) -> Result<()> {
    if name == "porf_verify_claim" && !crate::cms::role_can_verify_claims(role) {
        anyhow::bail!(
            "Роль '{role}' не имеет права менять эпистемический статус Claim (требуется factchecker/editor/admin)"
        );
    }
    if crate::cms::role_can_publish(role) {
        return Ok(());
    }
    if matches!(role, "draft_agent" | "reporter" | "factchecker") {
        match name {
            "porf_publish_article"
            | "porf_set_frontpage"
            | "porf_add_redirect"
            | "porf_crosspost"
            | "porf_build_digest"
            | "porf_upsert_page"
            | "porf_record_pitch"
            | "porf_radar_manage_station" => {
                anyhow::bail!(
                    "Роль '{role}' не имеет прав на инструмент '{name}' (требуется editor/admin)"
                );
            }
            "porf_create_draft" | "porf_update_article" | "porf_set_article_status" => {
                if let Some(st) = args["status"].as_str() {
                    let norm = crate::cms::normalize_status(st);
                    if !matches!(norm, "draft" | "review") {
                        anyhow::bail!(
                            "Роль '{role}' может устанавливать только статус 'draft' или 'review' (получено '{norm}')"
                        );
                    }
                }
            }
            _ => {}
        }
        return Ok(());
    }
    anyhow::bail!("Роль '{role}' не имеет доступа к Publishing MCP");
}

fn dispatch_publish_tool(name: &str, args: &Value, role: &str) -> Result<Value> {
    check_mcp_rbac(role, name, args)?;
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
            let requested_status = if article.status.is_empty() {
                "published".to_owned()
            } else {
                article.status.clone()
            };
            let claim_ids: Vec<String> = args["claim_ids"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_default();
            let hold_reason = if crate::cms::normalize_status(&requested_status) == "published" {
                crate::cms::evaluate_publish_autonomy_with_claims(
                    &article,
                    role,
                    false,
                    claim_ids.len(),
                )
            } else {
                None
            };
            let effective_status = if hold_reason.is_some() {
                "review".to_owned()
            } else {
                requested_status
            };
            let res = crate::cms::create_article_idempotent(crate::cms::CreateArticleInput {
                idempotency_key: args["idempotency_key"]
                    .as_str()
                    .unwrap_or_default()
                    .to_owned(),
                date,
                section: article.section,
                title: article.story.title,
                lead: article.story.lead,
                blocks: article.story.blocks,
                status: effective_status,
                slug: article.slug,
                publish_at: article.publish_at,
                hero_media: article.hero_media,
                seo_title: article.seo_title,
                seo_description: article.seo_description,
                thread: article.thread,
                evidence: article.evidence,
                sources: article.sources,
                format: article.format,
                significance: article.significance,
                tldr: article.tldr,
                perspectives: article.perspectives,
                updates: article.updates,
                blindspot: article.blindspot,
                ..Default::default()
            })?;
            if let Some(cids) = args["claim_ids"].as_array() {
                let ids: Vec<String> = cids
                    .iter()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect();
                if !ids.is_empty() {
                    let _ = crate::cms::link_story_claims(&res.article_id, &ids, "fact");
                }
            }
            if res.status == "published" {
                crate::ops::refresh_today_briefing_if_needed();
            }
            let mut out = serde_json::to_value(res)?;
            if let Some(reason) = hold_reason {
                out["held_for_review"] = json!(true);
                out["gatekeeper_reason"] = json!(reason);
            }
            Ok(out)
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
        "porf_set_article_status" => {
            let id = args["id"]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow::anyhow!("Укажите id статьи"))?;
            let requested_status =
                crate::cms::normalize_status(args["status"].as_str().unwrap_or("published"));
            let (num, issue, mut a) = crate::store::find_article(id)?
                .ok_or_else(|| anyhow::anyhow!("Статья '{id}' не найдена"))?;
            let mut hold_reason = None;
            let effective_status = if requested_status == "published" {
                if let Some(reason) = crate::cms::evaluate_publish_autonomy(&a, role, false) {
                    hold_reason = Some(reason);
                    "review"
                } else {
                    "published"
                }
            } else {
                requested_status
            };
            let old_slug = a.effective_slug();
            let d = crate::db()?;
            let _ = crate::cms::save_revision(
                &d,
                num,
                &a,
                &format!("MCP: статус -> {effective_status}"),
            );
            drop(d);
            let mut final_slug = old_slug.clone();
            a.status = effective_status.to_owned();
            if let Some(pa) = args["publish_at"].as_str() {
                a.publish_at = pa.trim().to_owned();
            }
            if let Some(new_s) = args["slug"].as_str().filter(|s| !s.trim().is_empty()) {
                final_slug = crate::cms::slugify(new_s);
                a.slug = final_slug.clone();
            }
            a.updated_at = chrono::Local::now().format("%Y-%m-%d %H:%M").to_string();
            crate::store::save_single_article(&issue.date, &a)?;
            if !old_slug.is_empty() && old_slug != final_slug {
                let _ = crate::cms::add_redirect(
                    &format!("/a/{old_slug}"),
                    &format!("/a/{final_slug}"),
                    301,
                    "MCP авторедирект при смене слага",
                );
            }
            if effective_status == "published" {
                crate::ops::refresh_today_briefing_if_needed();
            }
            let preview_path = format!("/preview/{id}/{}", crate::cms::preview_token(id));
            let mut out = json!({
                "article_id": id,
                "status": effective_status,
                "canonical_path": format!("/a/{final_slug}"),
                "preview_path": preview_path
            });
            if let Some(reason) = hold_reason {
                out["held_for_review"] = json!(true);
                out["gatekeeper_reason"] = json!(reason);
            }
            Ok(out)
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
            let mut input: crate::cms::CreateArticleInput = serde_json::from_value(args.clone())
                .map_err(|e| anyhow::anyhow!("Некорректные параметры porf_create_draft: {e}"))?;
            let claim_ids: Vec<String> = args["claim_ids"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_default();
            let mut hold_reason = None;
            if crate::cms::normalize_status(&input.status) == "published" {
                let probe = crate::Article {
                    format: input.format.clone(),
                    story: crate::Story {
                        title: input.title.clone(),
                        lead: input.lead.clone(),
                        blocks: input.blocks.clone(),
                    },
                    evidence: input.evidence.clone(),
                    updates: input.updates.clone(),
                    ..Default::default()
                };
                if let Some(reason) = crate::cms::evaluate_publish_autonomy_with_claims(
                    &probe,
                    role,
                    false,
                    claim_ids.len(),
                ) {
                    input.status = "review".into();
                    hold_reason = Some(reason);
                }
            }
            let res = crate::cms::create_article_idempotent(input)?;
            if !claim_ids.is_empty() {
                let _ = crate::cms::link_story_claims(&res.article_id, &claim_ids, "fact");
            }
            if res.status == "published" {
                crate::ops::refresh_today_briefing_if_needed();
            }
            let mut out = serde_json::to_value(res)?;
            if let Some(reason) = hold_reason {
                out["held_for_review"] = json!(true);
                out["gatekeeper_reason"] = json!(reason);
            }
            Ok(out)
        }
        "porf_update_article" => {
            let id = args["id"]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow::anyhow!("Укажите id статьи"))?;
            let mut patch: crate::cms::UpdateArticlePatch = serde_json::from_value(args.clone())
                .map_err(|e| anyhow::anyhow!("Некорректные параметры porf_update_article: {e}"))?;
            let mut hold_reason = None;
            if patch
                .status
                .as_deref()
                .is_some_and(|s| crate::cms::normalize_status(s) == "published")
                && let Some((_, _, cur)) = crate::store::find_article(id)?
            {
                let mut probe = cur;
                if let Some(ref b) = patch.blocks {
                    probe.story.blocks = b.clone();
                }
                if let Some(reason) = crate::cms::evaluate_publish_autonomy(&probe, role, false) {
                    patch.status = Some("review".into());
                    hold_reason = Some(reason);
                }
            }
            let res = crate::cms::update_article_versioned(id, patch)?;
            let mut out = serde_json::to_value(res)?;
            if let Some(reason) = hold_reason {
                out["held_for_review"] = json!(true);
                out["gatekeeper_reason"] = json!(reason);
            }
            Ok(out)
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
        "porf_upsert_series" => {
            let ser = crate::cms::upsert_series(
                args["slug"].as_str().unwrap_or_default(),
                args["title"].as_str().unwrap_or_default(),
                args["description"].as_str().unwrap_or_default(),
                args["cover_media_id"].as_str().unwrap_or_default(),
            )?;
            Ok(serde_json::to_value(ser)?)
        }
        "porf_upsert_author" => {
            let au = crate::cms::upsert_author(
                args["slug"].as_str().unwrap_or_default(),
                args["name"].as_str().unwrap_or_default(),
                args["role"].as_str().unwrap_or_default(),
                args["bio"].as_str().unwrap_or_default(),
                args["avatar_url"].as_str().unwrap_or_default(),
                args["is_ai"].as_bool().unwrap_or(true),
            )?;
            Ok(serde_json::to_value(au)?)
        }
        "porf_list_notes" => {
            let limit = args["limit"].as_u64().unwrap_or(30).clamp(1, 100) as usize;
            let list = crate::cms::list_article_notes(args["article_id"].as_str(), limit)?;
            Ok(json!({ "count": list.len(), "notes": list }))
        }
        "porf_reply_note" => {
            let note_id = args["note_id"]
                .as_i64()
                .ok_or_else(|| anyhow::anyhow!("Укажите note_id"))?;
            let answer = args["answer"].as_str().unwrap_or_default();
            let updated = crate::cms::reply_article_note(note_id, answer)?;
            Ok(json!({ "updated": updated, "note_id": note_id }))
        }
        "porf_append_story_update" => {
            let aid = args["article_id"]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow::anyhow!("Укажите article_id"))?;
            let tldr: Option<Vec<String>> = args["tldr"].as_array().map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect()
            });
            let res = crate::cms::append_story_update(
                aid,
                args["headline"].as_str().unwrap_or_default(),
                args["body"].as_str().unwrap_or_default(),
                args["source_url"].as_str().unwrap_or_default(),
                args["significance"].as_f64(),
                tldr,
                args["expected_version"].as_i64(),
            )?;
            Ok(serde_json::to_value(res)?)
        }
        "porf_upsert_entity" => {
            let ent = crate::cms::upsert_entity(
                args["slug"].as_str().unwrap_or_default(),
                args["name"].as_str().unwrap_or_default(),
                args["kind"].as_str().unwrap_or("concept"),
                args["summary"].as_str().unwrap_or_default(),
            )?;
            Ok(serde_json::to_value(ent)?)
        }
        "porf_link_entities" => {
            let aid = args["article_id"]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow::anyhow!("Укажите article_id"))?;
            let names: Vec<String> = args["entities"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_default();
            let linked = crate::cms::link_article_entities(aid, &names)?;
            Ok(json!({ "article_id": aid, "linked": linked }))
        }
        "porf_build_digest" => {
            let base = crate::config()
                .ok()
                .map(|c| {
                    let u = c.server.public_url.trim().trim_end_matches('/');
                    if u.is_empty() {
                        format!("http://{}", c.server.bind)
                    } else {
                        u.to_owned()
                    }
                })
                .unwrap_or_else(|| format!("http://{}", crate::config::default_bind()));
            let dig = crate::cms::build_digest(
                args["kind"].as_str().unwrap_or("daily"),
                args["hours"].as_i64().unwrap_or(24),
                args["min_significance"].as_f64().unwrap_or(0.0),
                args["title"].as_str().unwrap_or_default(),
                args["intro"].as_str().unwrap_or_default(),
                &base,
            )?;
            Ok(json!({
                "slug": dig.slug,
                "path": format!("/digest/{}", dig.slug),
                "title": dig.title,
                "articles": dig.article_ids.len(),
                "markdown": dig.markdown,
            }))
        }
        "porf_upsert_source" => {
            let rec = crate::cms::upsert_source(
                args["url"].as_str().unwrap_or_default(),
                args["title"].as_str().unwrap_or_default(),
                args["source_type"].as_str().unwrap_or("media"),
                args["tier"].as_u64().unwrap_or(2) as u8,
                args["published_at"].as_str().unwrap_or_default(),
                args["snapshot_excerpt"].as_str().unwrap_or_default(),
            )?;
            Ok(serde_json::to_value(rec)?)
        }
        "porf_upsert_quote" => {
            let rec = crate::cms::upsert_quote(
                args["source_id"].as_str().unwrap_or_default(),
                args["verbatim_text"].as_str().unwrap_or_default(),
                args["context_locator"].as_str().unwrap_or_default(),
            )?;
            Ok(serde_json::to_value(rec)?)
        }
        "porf_upsert_claim" => {
            let qids: Vec<String> = args["quote_ids"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_default();
            let ents: Vec<String> = args["entity_slugs"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_default();
            let rec = crate::cms::upsert_claim(
                args["id"].as_str().unwrap_or_default(),
                args["statement"].as_str().unwrap_or_default(),
                &qids,
                role,
                &ents,
            )?;
            Ok(serde_json::to_value(rec)?)
        }
        "porf_verify_claim" => {
            let rec = crate::cms::verify_claim(
                args["claim_id"].as_str().unwrap_or_default(),
                args["status"].as_str().unwrap_or("verified"),
                role,
                args["correction_note"].as_str().unwrap_or_default(),
                args["disputed_by_claim_id"].as_str().unwrap_or_default(),
            )?;
            Ok(serde_json::to_value(rec)?)
        }
        "porf_link_story_claims" => {
            let sid = args["story_id"]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow::anyhow!("Укажите story_id"))?;
            let cids: Vec<String> = args["claim_ids"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_default();
            let linked =
                crate::cms::link_story_claims(sid, &cids, args["role"].as_str().unwrap_or("fact"))?;
            Ok(
                json!({ "story_id": sid, "linked": linked, "passport": crate::cms::story_epistemic_passport(sid) }),
            )
        }
        "porf_query_claims" => {
            let list = crate::cms::list_claims(
                args["status"].as_str().unwrap_or_default(),
                args["entity"].as_str().unwrap_or_default(),
                args["q"].as_str().unwrap_or_default(),
                args["limit"].as_u64().unwrap_or(30) as usize,
            )?;
            Ok(json!({ "count": list.len(), "claims": list }))
        }
        "porf_get_charter" => {
            let c = crate::config()?;
            Ok(json!({
                "publication": { "name": c.publication.name, "lang": c.publication.lang },
                "domain": c.domain,
                "autonomy": crate::cms::get_autonomy_policy(),
                "sections": c.sections,
                "taste_diffs": crate::cms::list_taste_diffs(10).unwrap_or_default(),
            }))
        }
        "porf_save_taste_rule" => {
            let rule = args["rule"]
                .as_str()
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| anyhow::anyhow!("Укажите rule"))?;
            let story_id = args["story_id"].as_str().unwrap_or_default();
            let id = crate::cms::save_taste_rule(story_id, rule)?;
            Ok(json!({ "id": id, "story_id": story_id, "rule": rule }))
        }
        "porf_list_pitches" => {
            let dec = args["decision"].as_str().unwrap_or_default();
            let st = args["status"].as_str().unwrap_or_default();
            let lim = args["limit"].as_u64().unwrap_or(40) as usize;
            let list = crate::cms::list_pitches(dec, st, lim)?;
            Ok(json!({ "count": list.len(), "pitches": list }))
        }
        "porf_update_pitch_status" => {
            let pid = args["pitch_id"]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow::anyhow!("Укажите pitch_id"))?;
            let st = args["status"].as_str().unwrap_or_default();
            let reason = args["reason"].as_str().unwrap_or_default();
            let rec = crate::cms::update_pitch_status(pid, st, "", reason)?;
            Ok(serde_json::to_value(rec)?)
        }
        _ => anyhow::bail!("Неизвестный инструмент Publishing MCP: {name}"),
    }
}

/// Единый JSON-RPC 2.0 обработчик Publishing MCP с учётом RBAC роли вызывающего агента.
pub async fn handle_publish_rpc(msg: &Value) -> Option<Value> {
    handle_publish_rpc_as(msg, "admin").await
}

pub async fn handle_publish_rpc_as(msg: &Value, caller_role: &str) -> Option<Value> {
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
            let role = caller_role.to_owned();
            if let Err(e) = check_mcp_rbac(&role, &name, &args) {
                return Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": { "code": -32003, "message": format!("{e:#}") }
                }));
            }
            let res = match name.as_str() {
                "porf_crosspost" => {
                    let aid = args["article_id"].as_str().unwrap_or_default();
                    let ch = args["channel"].as_str().unwrap_or_default();
                    crate::cms::crosspost_article(aid, ch)
                        .await
                        .and_then(|v| Ok(serde_json::to_value(v)?))
                }
                "porf_get_editorial_context" => {
                    let wh = args["window_hours"].as_i64().unwrap_or(48).clamp(1, 168);
                    let lim = args["limit"].as_u64().unwrap_or(45).clamp(1, 80) as usize;
                    let cands = crate::cms::fetch_seismograph_candidates(wh, lim).await;
                    tokio::task::spawn_blocking(move || {
                        crate::cms::build_editorial_context(wh, cands)
                    })
                    .await
                    .unwrap_or_else(|e| Err(anyhow::anyhow!("task failed: {e}")))
                }
                "porf_record_pitch" => {
                    let auto_dispatch = args["auto_dispatch"].as_bool().unwrap_or(true);
                    let parsed: Result<crate::cms::PitchInput> =
                        serde_json::from_value(args.clone())
                            .map_err(|e| anyhow::anyhow!("Некорректные параметры питча: {e}"));
                    match parsed {
                        Err(e) => Err(e),
                        Ok(input) => {
                            let rec =
                                tokio::task::spawn_blocking(move || crate::cms::record_pitch(input))
                                    .await
                                    .unwrap_or_else(|e| Err(anyhow::anyhow!("task failed: {e}")));
                            match rec {
                                Err(e) => Err(e),
                                Ok(pitch) => {
                                    let mut dispatched_order = None;
                                    let mut dispatch_err = None;
                                    let mut final_pitch = pitch;
                                    if auto_dispatch && final_pitch.status == "approved" {
                                        match crate::cms::dispatch_pitch_to_millwright(&final_pitch)
                                            .await
                                        {
                                            Ok(oid) => {
                                                dispatched_order = Some(oid);
                                                if let Ok(Some(updated)) =
                                                    crate::cms::get_pitch(&final_pitch.id)
                                                {
                                                    final_pitch = updated;
                                                }
                                            }
                                            Err(e) => {
                                                dispatch_err = Some(e.to_string());
                                            }
                                        }
                                    }
                                    let mut out = serde_json::to_value(&final_pitch)
                                        .unwrap_or_else(|_| json!({ "id": final_pitch.id }));
                                    if let Some(oid) = dispatched_order {
                                        out["dispatched_order_id"] = json!(oid);
                                    }
                                    if let Some(err) = dispatch_err {
                                        out["dispatch_error"] = json!(err);
                                    }
                                    Ok(out)
                                }
                            }
                        }
                    }
                }
                "porf_radar_list_stations" => crate::cms::radar_list_stations().await,
                "porf_radar_probe_station" => crate::cms::radar_probe_station(&args).await,
                "porf_radar_manage_station" => {
                    let action = args["action"].as_str().unwrap_or("add");
                    match action {
                        "remove" | "delete" => {
                            let sid = args["id"].as_str().unwrap_or_default();
                            crate::cms::radar_delete_station(sid).await
                        }
                        _ => crate::cms::radar_add_station(&args).await,
                    }
                }
                "porf_import_media_from_url" => {
                    let url = args["url"].as_str().unwrap_or_default().to_owned();
                    let alt = args["alt"].as_str().unwrap_or_default().to_owned();
                    let cap = args["caption"].as_str().unwrap_or_default().to_owned();
                    let cred = args["credit"].as_str().unwrap_or_default().to_owned();
                    let aid = args["article_id"].as_str().unwrap_or_default().to_owned();
                    match crate::cms::import_media_from_url(&url, &alt, &cap, &cred).await {
                        Ok(item) => {
                            if !aid.is_empty() {
                                let mid = item.id.clone();
                                let _ = tokio::task::spawn_blocking(move || {
                                    crate::cms::update_article_versioned(
                                        &aid,
                                        crate::cms::UpdateArticlePatch {
                                            hero_media: Some(mid),
                                            note: "Обложка импортирована из первоисточника".into(),
                                            ..Default::default()
                                        },
                                    )
                                })
                                .await;
                            }
                            Ok(serde_json::to_value(item).unwrap_or_else(|_| json!({ "ok": true })))
                        }
                        Err(e) => Err(e),
                    }
                }
                _ => {
                    let is_create_or_publish =
                        matches!(name.as_str(), "porf_create_draft" | "porf_publish_article");
                    let args_for_media = if is_create_or_publish {
                        Some(args.clone())
                    } else {
                        None
                    };
                    let tool_res = tokio::task::spawn_blocking(move || {
                        dispatch_publish_tool(&name, &args, &role)
                    })
                    .await
                    .unwrap_or_else(|e| Err(anyhow::anyhow!("task failed: {e}")));
                    match tool_res {
                        Ok(mut val) => {
                            if let Some(a_args) = args_for_media {
                                let has_hero = a_args["hero_media"]
                                    .as_str()
                                    .or_else(|| a_args["article"]["hero_media"].as_str())
                                    .is_some_and(|s| !s.trim().is_empty());
                                let aid = val["article_id"]
                                    .as_str()
                                    .or_else(|| val["id"].as_str())
                                    .unwrap_or_default()
                                    .to_owned();
                                if !has_hero && !aid.is_empty() {
                                    let mut urls: Vec<String> = Vec::new();
                                    for src_arr in [
                                        a_args["sources"].as_array(),
                                        a_args["article"]["sources"].as_array(),
                                    ]
                                    .into_iter()
                                    .flatten()
                                    {
                                        for s in src_arr {
                                            if let Some(u) = s["url"].as_str() {
                                                urls.push(u.to_owned());
                                            }
                                        }
                                    }
                                    let title = a_args["title"]
                                        .as_str()
                                        .or_else(|| a_args["article"]["story"]["title"].as_str())
                                        .unwrap_or_default()
                                        .to_owned();
                                    if !urls.is_empty()
                                        && let Some(mid) =
                                            crate::cms::try_auto_hero_media(&urls, &title).await
                                    {
                                        let aid_c = aid.clone();
                                        let mid_c = mid.clone();
                                        let _ = tokio::task::spawn_blocking(move || {
                                            crate::cms::update_article_versioned(
                                                &aid_c,
                                                crate::cms::UpdateArticlePatch {
                                                    hero_media: Some(mid_c),
                                                    note: "Автоподбор официальной обложки (og:image)"
                                                        .into(),
                                                    ..Default::default()
                                                },
                                            )
                                        })
                                        .await;
                                        val["hero_media"] = json!(mid);
                                    }
                                }
                            }
                            Ok(val)
                        }
                        Err(e) => Err(e),
                    }
                }
            };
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

/// Публичный Read-Only **Reader MCP** (`POST /mcp/read`) для внешних ИИ-агентов и поисковиков
/// (Perplexity, Claude, ChatGPT): отдаёт только опубликованные сюжеты, верифицированные Claims,
/// досье сущностей и дайджесты со ссылками на первоисточники.
pub async fn handle_read_rpc(msg: &Value) -> Option<Value> {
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
                "serverInfo": { "name": "porf-reader-mcp", "version": env!("CARGO_PKG_VERSION") }
            }
        }),
        "tools/list" => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "tools": [
                    {
                        "name": "porf_read_stories",
                        "description": "Получить список опубликованных Живых сюжетов и Сигналов с эпистемическими паспортами.",
                        "inputSchema": { "type": "object", "properties": { "limit": { "type": "integer", "default": 20 }, "format": { "type": "string" } } }
                    },
                    {
                        "name": "porf_read_story",
                        "description": "Прочитать полный опубликованный сюжет по slug вместе с Claims, цитатами и паспортом достоверности.",
                        "inputSchema": { "type": "object", "required": ["slug"], "properties": { "slug": { "type": "string" } } }
                    },
                    {
                        "name": "porf_read_claims",
                        "description": "Поиск по публичному реестру верифицированных фактов (Claim Graph) со ссылками на первоисточники.",
                        "inputSchema": { "type": "object", "properties": { "q": { "type": "string" }, "entity": { "type": "string" }, "status": { "type": "string" }, "limit": { "type": "integer", "default": 30 } } }
                    },
                    {
                        "name": "porf_read_entity",
                        "description": "Получить досье сущности: описание, связанные сюжеты и хронологию верифицированных фактов.",
                        "inputSchema": { "type": "object", "required": ["slug"], "properties": { "slug": { "type": "string" } } }
                    },
                    {
                        "name": "porf_read_briefings",
                        "description": "Получить последние утренние и недельные дайджесты в чистом Markdown.",
                        "inputSchema": { "type": "object", "properties": { "limit": { "type": "integer", "default": 5 } } }
                    }
                ]
            }
        }),
        "tools/call" => {
            let name = msg["params"]["name"]
                .as_str()
                .unwrap_or_default()
                .to_owned();
            let args = msg["params"]["arguments"].clone();
            let res = tokio::task::spawn_blocking(move || dispatch_read_tool(&name, &args))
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
                    "result": { "isError": true, "content": [{ "type": "text", "text": format!("Ошибка: {e:#}") }] }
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

fn dispatch_read_tool(name: &str, args: &Value) -> Result<Value> {
    match name {
        "porf_read_stories" => {
            let limit = args["limit"].as_u64().unwrap_or(20).clamp(1, 50) as usize;
            let fmt = args["format"].as_str().unwrap_or_default().trim();
            let items: Vec<Value> = crate::cms::list_public_stream(limit * 2)?
                .into_iter()
                .filter(|e| fmt.is_empty() || e.article.effective_format() == fmt)
                .take(limit)
                .map(|e| {
                    let a = e.article;
                    json!({
                        "slug": a.effective_slug(),
                        "path": a.canonical_path(),
                        "format": a.effective_format(),
                        "significance": a.significance,
                        "section": a.section,
                        "title": a.story.title,
                        "lead": a.story.lead,
                        "tldr": a.tldr,
                        "updates": a.updates.len(),
                        "passport": crate::cms::story_epistemic_passport(&a.id),
                    })
                })
                .collect();
            Ok(json!({ "count": items.len(), "stories": items }))
        }
        "porf_read_story" => {
            let slug = args["slug"]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow::anyhow!("Укажите slug сюжета"))?;
            let (_, issue, art) = crate::store::find_article_by_slug(slug)?
                .filter(|(_, _, a)| a.is_public())
                .ok_or_else(|| anyhow::anyhow!("Опубликованный сюжет '{slug}' не найден"))?;
            let claims = crate::cms::get_story_claims(&art.id);
            let passport = crate::cms::story_epistemic_passport(&art.id);
            Ok(json!({
                "date": issue.date,
                "story": art,
                "claims": claims,
                "passport": passport,
            }))
        }
        "porf_read_claims" => {
            let list = crate::cms::list_claims(
                args["status"].as_str().unwrap_or_default(),
                args["entity"].as_str().unwrap_or_default(),
                args["q"].as_str().unwrap_or_default(),
                args["limit"].as_u64().unwrap_or(30) as usize,
            )?;
            Ok(json!({ "count": list.len(), "claims": list }))
        }
        "porf_read_entity" => {
            let slug = args["slug"]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow::anyhow!("Укажите slug сущности"))?;
            let ent = crate::cms::get_entity(slug)?
                .ok_or_else(|| anyhow::anyhow!("Сущность '{slug}' не найдена"))?;
            let stories = crate::cms::articles_by_entity(&ent.slug, 30)?;
            let claims = crate::cms::list_claims("", &ent.slug, "", 30)?;
            Ok(json!({ "entity": ent, "stories": stories, "claims": claims }))
        }
        "porf_read_briefings" => {
            let limit = args["limit"].as_u64().unwrap_or(5).clamp(1, 20) as usize;
            let list = crate::cms::list_digests(limit)?;
            Ok(json!({ "count": list.len(), "briefings": list }))
        }
        _ => anyhow::bail!("Неизвестный инструмент Reader MCP: {name}"),
    }
}

/// Запускает Publishing MCP JSON-RPC 2.0 сервер over stdin/stdout (`porf mcp-publish [HOME] [--role ROLE]`).
pub async fn serve_publish_stdio_as(role: &str) -> Result<()> {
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
        if let Some(reply) = handle_publish_rpc_as(&msg, role).await {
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
