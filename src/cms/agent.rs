//! **Agent-Native PorfCMS Core**:
//! - Идемпотентное создание статей (`idempotency_key`) и оптимистичные блокировки (`version`).
//! - Точечные правки отдельных блоков (`patch_article_block`: replace/insert/append/delete).
//! - Исходящие HMAC-подписанные Webhooks (`article.created`, `article.updated`, `article.published`, `article.status_changed`).
//! - Контекст редакции для агента (`editorial_context_json`), Quality Gate (`lint_draft_json`) и аналитика.
//! - AI-читаемый Markdown (`/a/{slug}.md`, `/llms.txt`, `/llms-full.txt`).

use super::*;
use crate::prelude::*;
use std::fmt::Write as _;

pub fn ensure_agent_schema(d: &Connection) -> Result<()> {
    d.execute_batch(
        "CREATE TABLE IF NOT EXISTS webhooks(
            id TEXT PRIMARY KEY,
            label TEXT NOT NULL,
            url TEXT NOT NULL,
            events TEXT NOT NULL DEFAULT '*',
            secret TEXT NOT NULL DEFAULT '',
            active INTEGER NOT NULL DEFAULT 1,
            created_at INTEGER NOT NULL
        );",
    )?;
    for sql in [
        "ALTER TABLE articles ADD COLUMN version INTEGER NOT NULL DEFAULT 1",
        "ALTER TABLE articles ADD COLUMN idempotency_key TEXT NOT NULL DEFAULT ''",
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_articles_idem ON articles(idempotency_key) WHERE idempotency_key <> ''",
    ] {
        let _ = d.execute(sql, []);
    }
    Ok(())
}

// =============================== VERSIONING & IDEMPOTENT CRUD ===============================

pub fn article_version(article_id: &str) -> Result<i64> {
    let v: Option<i64> = db()?
        .query_row(
            "SELECT COALESCE(version, 1) FROM articles WHERE id=?",
            [article_id],
            |r| r.get(0),
        )
        .optional()?;
    Ok(v.unwrap_or(1))
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(default)]
pub struct CreateArticleInput {
    pub idempotency_key: String,
    pub date: String,
    pub section: String,
    pub title: String,
    pub lead: String,
    pub blocks: Vec<Block>,
    pub status: String,
    /// `"signal"` | `"story"` | `"deep"` (default `"deep"`, or `"story"` if `updates` non-empty).
    pub format: String,
    /// Индекс значимости 0.0..10.0.
    pub significance: f64,
    /// Выжимка для режима «⚡ 30 секунд».
    pub tldr: Vec<String>,
    /// Противоположные ракурсы (Opposite Sides).
    pub perspectives: Vec<Perspective>,
    /// Хронология обновлений Живого Сюжета.
    pub updates: Vec<StoryUpdate>,
    /// Индикатор слепой зоны (Blindspot).
    pub blindspot: String,
    /// Сущности домена для автоматической привязки к `/entity/{slug}`.
    pub entities: Vec<String>,
    pub slug: String,
    pub publish_at: String,
    pub hero_media: String,
    pub seo_title: String,
    pub seo_description: String,
    pub tags_csv: String,
    pub series_slug: String,
    pub author_slug: String,
    pub pinned: bool,
    pub thread: String,
    pub evidence: Vec<Evidence>,
    pub sources: Vec<Source>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ArticleMutationResult {
    pub created: bool,
    pub article_id: String,
    pub issue_num: i64,
    pub version: i64,
    pub status: String,
    pub slug: String,
    pub canonical_path: String,
    pub preview_path: String,
}

/// Создаёт новую статью (по умолчанию в статусе `draft`, либо в указанном статусе)
/// с гарантией идемпотентности по `idempotency_key`.
pub fn create_article_idempotent(input: CreateArticleInput) -> Result<ArticleMutationResult> {
    let idem = input.idempotency_key.trim().to_owned();
    if !idem.is_empty() {
        let existing: Option<(String, i64, i64, String, String)> = db()?
            .query_row(
                "SELECT id, issue_num, COALESCE(version,1), status, slug FROM articles WHERE idempotency_key=? LIMIT 1",
                [&idem],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
            )
            .optional()?;
        if let Some((id, num, ver, status, slug)) = existing {
            return Ok(ArticleMutationResult {
                created: false,
                canonical_path: format!("/a/{slug}"),
                preview_path: format!("/preview/{id}/{}", preview_token(&id)),
                article_id: id,
                issue_num: num,
                version: ver,
                status,
                slug,
            });
        }
    }

    let title = input.title.trim();
    ensure!(!title.is_empty(), "Заголовок статьи не может быть пустым");
    ensure!(
        !input.blocks.is_empty(),
        "Статья должна содержать хотя бы один блок"
    );
    let date = if input.date.trim().is_empty() {
        Local::now().date_naive().to_string()
    } else {
        input.date.trim().to_owned()
    };
    let status = if input.status.trim().is_empty() {
        "draft"
    } else {
        normalize_status(&input.status)
    };
    let section = if input.section.trim().is_empty() {
        config()
            .ok()
            .and_then(|c| c.sections.into_iter().next())
            .unwrap_or_else(|| "Редакция".into())
    } else {
        input.section.trim().to_owned()
    };
    let seed = if !idem.is_empty() {
        format!("idem:{idem}")
    } else {
        format!(
            "art:{date}:{title}:{}",
            Local::now().timestamp_nanos_opt().unwrap_or(0)
        )
    };
    let id = digest(&seed);
    let slug = if input.slug.trim().is_empty() {
        unique_article_slug(&*db()?, &id, title)
    } else {
        unique_article_slug(&*db()?, &id, &input.slug)
    };
    let thread = if input.thread.trim().is_empty() {
        title.to_owned()
    } else {
        input.thread.trim().to_owned()
    };
    let lead = if input.lead.trim().is_empty() {
        cut(&input.blocks[0].text, 220)
    } else {
        input.lead.trim().to_owned()
    };
    let sources = if input.sources.is_empty() {
        vec![Source {
            id: format!("src-{}", &id[..8]),
            title: title.to_owned(),
            url: "https://example.invalid/agent-draft".into(),
            date: date.clone(),
            text: lead.clone(),
        }]
    } else {
        input.sources
    };
    let fmt = normalize_format(&input.format, !input.updates.is_empty());
    let article = Article {
        id: id.clone(),
        slug: slug.clone(),
        status: status.to_owned(),
        format: fmt.to_owned(),
        significance: input.significance.clamp(0.0, 10.0),
        tldr: input.tldr,
        perspectives: input.perspectives,
        updates: input.updates,
        blindspot: input.blindspot.trim().to_owned(),
        publish_at: input.publish_at.trim().to_owned(),
        hero_media: input.hero_media.trim().to_owned(),
        seo_title: input.seo_title.trim().to_owned(),
        seo_description: input.seo_description.trim().to_owned(),
        section,
        thread,
        story: Story {
            title: title.to_owned(),
            lead,
            blocks: input.blocks,
        },
        evidence: input.evidence,
        sources,
        updated_at: Local::now().format("%Y-%m-%d %H:%M").to_string(),
        corrections: Vec::new(),
    };

    // Append into latest issue (or create a fresh issue bucket for `date`) cleanly without strict audit block for drafts.
    let issue_num = {
        let issues = archive()?;
        if let Some((num, mut issue)) = issues.into_iter().next() {
            let old = serde_json::to_string(&issue)?;
            issue.articles.push(article.clone());
            save_issue_relaxed(num, Some(&old), &issue)?;
            num
        } else {
            let issue = Issue {
                date: date.clone(),
                title: format!("{NAME} · {date}"),
                letter: String::new(),
                articles: vec![article.clone()],
                ideas: Vec::new(),
            };
            save_issue_relaxed(0, None, &issue)?
        }
    };

    if !idem.is_empty() {
        let _ = db()?.execute(
            "UPDATE articles SET idempotency_key=?1, version=1 WHERE id=?2",
            params![idem, id],
        );
    }
    if !input.tags_csv.trim().is_empty()
        || !input.series_slug.trim().is_empty()
        || !input.author_slug.trim().is_empty()
        || input.pinned
    {
        let _ = set_article_taxonomy(
            &id,
            &input.series_slug,
            &input.author_slug,
            input.pinned,
            &input.tags_csv,
        );
    }
    if !input.entities.is_empty() {
        let _ = link_article_entities(&id, &input.entities);
    }
    let _ = sync_article_evidence_to_kg(&article);
    record_audit("agent", "api_agent", "article.created", &id, status);
    let res = ArticleMutationResult {
        created: true,
        article_id: id.clone(),
        issue_num,
        version: 1,
        status: status.to_owned(),
        slug: slug.clone(),
        canonical_path: format!("/a/{slug}"),
        preview_path: format!("/preview/{id}/{}", preview_token(&id)),
    };
    if status == "published"
        && let Ok(Some((_, iss, art))) = find_article(&id)
    {
        let _ = memory::record_article(&iss.date, &art);
    }
    fire_webhook_event(
        if status == "published" {
            "article.published"
        } else {
            "article.created"
        },
        json!(res),
    );
    Ok(res)
}

pub(super) fn save_issue_for_cms(num: i64, old: Option<&str>, issue: &Issue) -> Result<i64> {
    save_issue_relaxed(num, old, issue)
}

/// Внутренняя запись выпуска, разрешающая агентам сохранять `draft`/`review` статьи до финального аудита цитат.
fn save_issue_relaxed(num: i64, old: Option<&str>, issue: &Issue) -> Result<i64> {
    let mut d = db()?;
    let tx = d.transaction()?;
    let target_num = if let Some(old_raw) = old {
        ensure!(
            tx.execute(
                "UPDATE issues SET doc=? WHERE num=? AND doc=?",
                params![serde_json::to_string(issue)?, num, old_raw]
            )? == 1,
            "Выпуск изменился во время обновления"
        );
        num
    } else {
        tx.execute(
            "INSERT INTO issues(day,doc) VALUES(?,?)",
            params![issue.date, serde_json::to_string(issue)?],
        )?;
        tx.last_insert_rowid()
    };
    let now_ts = Local::now().timestamp();
    for (pos, a) in issue.articles.iter().enumerate() {
        let slug = if a.slug.trim().is_empty() {
            unique_article_slug(&tx, &a.id, &a.story.title)
        } else {
            a.slug.clone()
        };
        let status = normalize_status(&a.status);
        let fmt = a.effective_format();
        let mut stored = a.clone();
        stored.slug = slug.clone();
        stored.status = status.to_owned();
        stored.format = fmt.to_owned();
        tx.execute(
            "INSERT INTO articles(id,issue_num,issue_day,pos,section,thread,title,lead,updated_at,doc,slug,status,publish_at,hero_media,seo_title,seo_description,format,significance,updated_ts)
             VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19)
             ON CONFLICT(id) DO UPDATE SET
               issue_num=excluded.issue_num, issue_day=excluded.issue_day, pos=excluded.pos,
               section=excluded.section, thread=excluded.thread, title=excluded.title,
               lead=excluded.lead, updated_at=excluded.updated_at, doc=excluded.doc,
               slug=excluded.slug, status=excluded.status, publish_at=excluded.publish_at,
               hero_media=excluded.hero_media, seo_title=excluded.seo_title,
               seo_description=excluded.seo_description, format=excluded.format,
               significance=excluded.significance, updated_ts=excluded.updated_ts",
            params![
                a.id,
                target_num,
                issue.date,
                pos as i64,
                a.section,
                a.thread,
                a.story.title,
                a.story.lead,
                a.updated_at,
                serde_json::to_string(&stored)?,
                slug,
                status,
                a.publish_at,
                a.hero_media,
                a.seo_title,
                a.seo_description,
                fmt,
                a.significance,
                now_ts,
            ],
        )?;
        tx.execute("DELETE FROM search WHERE id=?", [&a.id])?;
        if is_public_status(status) {
            let body = format!(
                "{} {} {} {}",
                a.story.title,
                a.story.lead,
                a.thread,
                a.story
                    .blocks
                    .iter()
                    .map(|b| format!("{} {}", b.heading, b.text))
                    .collect::<Vec<_>>()
                    .join(" ")
            );
            tx.execute("INSERT INTO search VALUES(?,?)", params![a.id, body])?;
        }
    }
    tx.commit()?;
    Ok(target_num)
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(default)]
pub struct UpdateArticlePatch {
    pub expected_version: Option<i64>,
    pub title: Option<String>,
    pub lead: Option<String>,
    pub section: Option<String>,
    pub slug: Option<String>,
    pub status: Option<String>,
    pub format: Option<String>,
    pub significance: Option<f64>,
    pub tldr: Option<Vec<String>>,
    pub perspectives: Option<Vec<Perspective>>,
    pub blindspot: Option<String>,
    pub entities: Option<Vec<String>>,
    pub publish_at: Option<String>,
    pub hero_media: Option<String>,
    pub seo_title: Option<String>,
    pub seo_description: Option<String>,
    pub blocks: Option<Vec<Block>>,
    pub note: String,
}

/// Обновляет статью с проверкой `expected_version` (optimistic locking), записью ревизии и webhook-событием.
pub fn update_article_versioned(
    article_id: &str,
    patch: UpdateArticlePatch,
) -> Result<ArticleMutationResult> {
    let cur_ver = article_version(article_id)?;
    if let Some(exp) = patch.expected_version {
        ensure!(
            exp == cur_ver,
            "Конфликт версий статьи '{article_id}': ожидалась v{exp}, актуальна v{cur_ver}"
        );
    }
    let (num, mut issue, prev) =
        find_article(article_id)?.with_context(|| format!("Статья '{article_id}' не найдена"))?;
    let old_raw = serde_json::to_string(&issue)?;
    let old_slug = prev.effective_slug();
    let old_status = normalize_status(&prev.status).to_owned();
    let _ = save_revision(&*db()?, num, &prev, patch.note.trim());

    let mut new_slug = old_slug.clone();
    let mut new_status = old_status.clone();
    if let Some(a) = issue.articles.iter_mut().find(|a| a.id == article_id) {
        if let Some(t) = patch.title.filter(|s| !s.trim().is_empty()) {
            a.story.title = t.trim().to_owned();
        }
        if let Some(l) = patch.lead.filter(|s| !s.trim().is_empty()) {
            a.story.lead = l.trim().to_owned();
        }
        if let Some(sec) = patch.section.filter(|s| !s.trim().is_empty()) {
            a.section = sec.trim().to_owned();
        }
        if let Some(sl) = patch.slug.filter(|s| !s.trim().is_empty()) {
            new_slug = unique_article_slug(&*db()?, article_id, &sl);
            a.slug = new_slug.clone();
        }
        if let Some(st) = patch.status {
            new_status = normalize_status(&st).to_owned();
            a.status = new_status.clone();
        }
        if let Some(fmt) = patch.format {
            a.format = normalize_format(&fmt, !a.updates.is_empty()).to_owned();
        }
        if let Some(sig) = patch.significance {
            a.significance = sig.clamp(0.0, 10.0);
        }
        if let Some(tldr) = patch.tldr {
            a.tldr = tldr;
        }
        if let Some(persp) = patch.perspectives {
            a.perspectives = persp;
        }
        if let Some(bs) = patch.blindspot {
            a.blindspot = bs.trim().to_owned();
        }
        if let Some(pa) = patch.publish_at {
            a.publish_at = pa.trim().to_owned();
        }
        if let Some(hm) = patch.hero_media {
            a.hero_media = hm.trim().to_owned();
        }
        if let Some(st) = patch.seo_title {
            a.seo_title = st.trim().to_owned();
        }
        if let Some(sd) = patch.seo_description {
            a.seo_description = sd.trim().to_owned();
        }
        if let Some(b) = patch.blocks {
            ensure!(!b.is_empty(), "Список блоков не может быть пустым");
            a.story.blocks = b;
        }
        a.updated_at = Local::now().format("%Y-%m-%d %H:%M").to_string();
    }
    save_issue_relaxed(num, Some(&old_raw), &issue)?;
    let next_ver = cur_ver + 1;
    let _ = db()?.execute(
        "UPDATE articles SET version=?1 WHERE id=?2",
        params![next_ver, article_id],
    );
    if let Some(ents) = patch.entities {
        let _ = link_article_entities(article_id, &ents);
    }
    if !old_slug.is_empty() && old_slug != new_slug {
        let _ = add_redirect(
            &format!("/a/{old_slug}"),
            &format!("/a/{new_slug}"),
            301,
            "Авторедирект при обновлении статьи агентом",
        );
    }
    let res = ArticleMutationResult {
        created: false,
        article_id: article_id.to_owned(),
        issue_num: num,
        version: next_ver,
        status: new_status.clone(),
        slug: new_slug.clone(),
        canonical_path: format!("/a/{new_slug}"),
        preview_path: format!("/preview/{article_id}/{}", preview_token(article_id)),
    };
    let ev = if old_status != new_status && new_status == "published" {
        "article.published"
    } else if old_status != new_status {
        "article.status_changed"
    } else {
        "article.updated"
    };
    record_audit(
        "agent",
        "api_agent",
        ev,
        article_id,
        &format!("v{next_ver}"),
    );
    if new_status == "published"
        && let Some(art) = issue.articles.iter().find(|a| a.id == article_id)
    {
        let _ = memory::record_article(&issue.date, art);
    }
    fire_webhook_event(ev, json!(res));
    Ok(res)
}

/// Точечное изменение одного блока статьи (`replace` | `insert` | `append` | `delete`).
pub fn patch_article_block(
    article_id: &str,
    op: &str,
    index: usize,
    block: Option<Block>,
    expected_version: Option<i64>,
    note: &str,
) -> Result<ArticleMutationResult> {
    let (_, _, prev) =
        find_article(article_id)?.with_context(|| format!("Статья '{article_id}' не найдена"))?;
    let mut blocks = prev.story.blocks;
    match op {
        "replace" => {
            ensure!(index < blocks.len(), "Индекс блока {index} вне диапазона");
            blocks[index] = block.context("Для op='replace' требуется объект block")?;
        }
        "insert" => {
            let pos = index.min(blocks.len());
            blocks.insert(
                pos,
                block.context("Для op='insert' требуется объект block")?,
            );
        }
        "append" => {
            blocks.push(block.context("Для op='append' требуется объект block")?);
        }
        "delete" => {
            ensure!(index < blocks.len(), "Индекс блока {index} вне диапазона");
            ensure!(blocks.len() > 1, "Нельзя удалить последний блок статьи");
            blocks.remove(index);
        }
        other => {
            bail!("Неизвестная операция '{other}' (допустимы: replace, insert, append, delete)")
        }
    }
    update_article_versioned(
        article_id,
        UpdateArticlePatch {
            expected_version,
            blocks: Some(blocks),
            note: if note.is_empty() {
                format!("patch_block:{op}[{index}]")
            } else {
                note.to_owned()
            },
            ..Default::default()
        },
    )
}

// =============================== OUTGOING WEBHOOKS ===============================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WebhookRule {
    pub id: String,
    pub label: String,
    pub url: String,
    pub events: String,
    pub secret: String,
    pub active: bool,
    pub created_at: i64,
}

pub fn list_webhooks() -> Result<Vec<WebhookRule>> {
    let d = db()?;
    let mut st = d.prepare(
        "SELECT id,label,url,events,secret,active,created_at FROM webhooks ORDER BY created_at DESC",
    )?;
    let rows = st
        .query_map([], |r| {
            Ok(WebhookRule {
                id: r.get(0)?,
                label: r.get(1)?,
                url: r.get(2)?,
                events: r.get(3)?,
                secret: r.get(4)?,
                active: r.get::<_, i64>(5)? != 0,
                created_at: r.get(6)?,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

pub fn upsert_webhook(label: &str, url: &str, events: &str, secret: &str) -> Result<WebhookRule> {
    let u = url.trim();
    ensure!(
        u.starts_with("http://") || u.starts_with("https://"),
        "URL webhook должен начинаться с http:// или https://"
    );
    let lbl = if label.trim().is_empty() {
        u
    } else {
        label.trim()
    };
    let evs = if events.trim().is_empty() {
        "*"
    } else {
        events.trim()
    };
    let id = format!("wh-{}", &digest(&format!("{u}:{lbl}"))[..10]);
    let now = Local::now().timestamp();
    db()?.execute(
        "INSERT INTO webhooks(id,label,url,events,secret,active,created_at) VALUES(?1,?2,?3,?4,?5,1,?6)
         ON CONFLICT(id) DO UPDATE SET label=excluded.label, url=excluded.url, events=excluded.events, secret=excluded.secret, active=1",
        params![id, cut(lbl, 80), u, cut(evs, 200), cut(secret.trim(), 120), now],
    )?;
    Ok(WebhookRule {
        id,
        label: cut(lbl, 80),
        url: u.to_owned(),
        events: cut(evs, 200),
        secret: cut(secret.trim(), 120),
        active: true,
        created_at: now,
    })
}

pub fn delete_webhook(id: &str) -> Result<()> {
    db()?.execute("DELETE FROM webhooks WHERE id=?", [id])?;
    Ok(())
}

/// Асинхронно отправляет HMAC-SHA256 подписанное событие всем подходящим активным webhook'ам.
pub fn fire_webhook_event(event_type: &str, payload: serde_json::Value) {
    let Ok(rules) = list_webhooks() else {
        return;
    };
    let matching: Vec<WebhookRule> = rules
        .into_iter()
        .filter(|w| {
            w.active
                && (w.events.trim() == "*"
                    || w.events
                        .split([',', ';', ' '])
                        .any(|e| e.trim().eq_ignore_ascii_case(event_type)))
        })
        .collect();
    if matching.is_empty() {
        return;
    }
    let body = json!({
        "event": event_type,
        "timestamp": Local::now().timestamp(),
        "publication": profile::get().name,
        "data": payload
    })
    .to_string();
    let ev = event_type.to_owned();
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        handle.spawn(async move {
            let Ok(client) = net::client() else {
                return;
            };
            for wh in matching {
                let mut req = client
                    .post(&wh.url)
                    .header("content-type", "application/json")
                    .header("x-porf-event", &ev);
                if !wh.secret.is_empty() {
                    let sig =
                        ops::hex_lower(&ops::hmac_sha256(wh.secret.as_bytes(), body.as_bytes()));
                    req = req.header("x-porf-signature", format!("sha256={sig}"));
                }
                if let Err(e) = req.body(body.clone()).send().await {
                    warn!("webhook", "Сбой доставки {} ({}): {e:#}", wh.label, ev);
                }
            }
        });
    }
}

// =============================== AGENT CONTEXT, LINTER GATE & ANALYTICS ===============================

/// Единый снимок контекста издания для мгновенного онбординга любого внешнего ИИ-агента.
pub fn editorial_context_json() -> Result<serde_json::Value> {
    let c = config()?;
    let p = profile::get();
    let recent_titles: Vec<serde_json::Value> = archive()?
        .into_iter()
        .flat_map(|(n, i)| {
            i.articles.into_iter().map(move |a| {
                json!({
                    "id": a.id,
                    "issue_num": n,
                    "slug": a.effective_slug(),
                    "section": a.section,
                    "status": normalize_status(&a.status),
                    "title": a.story.title,
                    "date": i.date,
                })
            })
        })
        .take(25)
        .collect();
    let lessons = memory::dynamic_few_shot();
    let storylines = memory::search("", 15).unwrap_or_default();
    Ok(json!({
        "publication": {
            "name": p.name,
            "tagline": p.tagline,
            "persona": p.persona,
            "reader": p.reader,
            "language": p.language,
            "lang": p.lang,
            "policy": p.policy,
        },
        "domain": c.domain,
        "autonomy": get_autonomy_policy(),
        "formats": VALID_FORMATS,
        "semaform_block_kinds": ["news", "view", "opposite", "doubt", "update", "prose", "info", "warning", "tldr", "code", "table", "chart", "image"],
        "voice": c.voice,
        "style_guide": voice::style_guide_text(),
        "interests": c.interests,
        "sections": c.sections,
        "section_rules": c.section_rules,
        "editorial_lessons": lessons,
        "taste_diffs": list_taste_diffs(10).unwrap_or_default(),
        "storylines": storylines,
        "frontpage": get_frontpage_config()?,
        "entities": list_entities(50)?,
        "recent_claims": list_claims("", "", "", 20).unwrap_or_default(),
        "tags": list_tags_with_counts()?,
        "series": list_series()?,
        "authors": list_authors()?,
        "recent_articles": recent_titles,
        "recent_digests": list_digests(5)?,
    }))
}

/// Quality Gate как сервис CMS: прогон анти-слоп линтера и структурных проверок черновика до публикации.
pub fn lint_draft_json(article: &Article) -> Result<serde_json::Value> {
    let cfg = config().map(|c| c.lint).unwrap_or_default();
    let rep = crate::linter::check(&article.story, &article.evidence, &cfg);
    Ok(json!({
        "ok": rep.blocking.is_empty(),
        "blocking_count": rep.blocking.len(),
        "warnings_count": rep.warnings.len(),
        "blocking": rep.blocking,
        "warnings": rep.warnings,
    }))
}

/// FTS5 BM25 поиск по архиву статей для дедупликации и внутренней перелинковки агентами.
pub fn search_articles_json(query: &str, limit: usize) -> Result<serde_json::Value> {
    let terms = query
        .split_whitespace()
        .take(10)
        .map(|w| format!("\"{}\"*", w.replace('"', "\"\"")))
        .collect::<Vec<_>>()
        .join(" ");
    if terms.is_empty() {
        return Ok(json!({ "count": 0, "hits": [] }));
    }
    let d = db()?;
    let mut st = d.prepare(
        "SELECT s.id, snippet(search, 1, '**', '**', '…', 20), a.slug, a.section, a.title, a.issue_day, a.status
         FROM search s LEFT JOIN articles a ON a.id = s.id
         WHERE search MATCH ?1 ORDER BY bm25(search) LIMIT ?2",
    )?;
    let hits: Vec<serde_json::Value> = st
        .query_map(params![terms, limit as i64], |r| {
            let id: String = r.get(0)?;
            let slug: Option<String> = r.get(2)?;
            let canonical = slug
                .as_deref()
                .filter(|s| !s.is_empty())
                .map(|s| format!("/a/{s}"))
                .unwrap_or_else(|| format!("/read/{id}"));
            Ok(json!({
                "id": id,
                "canonical_path": canonical,
                "section": r.get::<_, Option<String>>(3)?.unwrap_or_default(),
                "title": r.get::<_, Option<String>>(4)?.unwrap_or_default(),
                "date": r.get::<_, Option<String>>(5)?.unwrap_or_default(),
                "status": r.get::<_, Option<String>>(6)?.unwrap_or_default(),
                "snippet": r.get::<_, String>(1)?,
            }))
        })?
        .filter_map(|r| r.ok())
        .collect();
    Ok(json!({ "count": hits.len(), "hits": hits }))
}

/// Приватная аналитика читаемости для агентов (топ-материалы за N дней + подписчики + сигналы).
pub fn analytics_summary_json(days: u64) -> Result<serde_json::Value> {
    let d = db()?;
    let since = (Local::now().date_naive() - chrono::Days::new(days.clamp(1, 90))).to_string();
    let total_views: i64 = d
        .query_row(
            "SELECT COALESCE(sum(views),0) FROM page_stats WHERE day>=?",
            [&since],
            |r| r.get(0),
        )
        .unwrap_or(0);
    let mut st = d.prepare(
        "SELECT path, MAX(title), SUM(views) AS v FROM page_stats WHERE day>=? GROUP BY path ORDER BY v DESC LIMIT 20",
    )?;
    let top_pages: Vec<serde_json::Value> = st
        .query_map([&since], |r| {
            Ok(json!({
                "path": r.get::<_, String>(0)?,
                "title": r.get::<_, String>(1)?,
                "views": r.get::<_, i64>(2)?,
            }))
        })?
        .filter_map(|r| r.ok())
        .collect();
    let subscribers = delivery::subscriber_count();
    let open_signals = pulse::recent_signals(100, false)
        .map(|v| v.len())
        .unwrap_or(0);
    Ok(json!({
        "days": days,
        "total_views": total_views,
        "subscribers_active": subscribers,
        "open_signals": open_signals,
        "top_pages": top_pages,
    }))
}

// =============================== AI-READABLE MARKDOWN (/a/{slug}.md & /llms.txt) ===============================

/// Рендерит опубликованную статью в чистый Markdown с YAML frontmatter и первоисточниками.
pub fn render_article_markdown(base_url: &str, date: &str, a: &Article) -> String {
    let tax = get_article_taxonomy(&a.id).unwrap_or_default();
    let ver = article_version(&a.id).unwrap_or(1);
    let author = if !tax.author_slug.is_empty()
        && let Ok(Some(au)) = get_author(&tax.author_slug)
    {
        au.name
    } else {
        profile::get().persona
    };
    let tags: Vec<&str> = tax.tags.iter().map(|t| t.name.as_str()).collect();
    let ents: Vec<String> = get_article_entities(&a.id)
        .unwrap_or_default()
        .into_iter()
        .map(|e| e.name)
        .collect();
    let mut md = format!(
        "---\ntitle: \"{}\"\nslug: \"{}\"\nformat: \"{}\"\nsignificance: {:.1}\nsection: \"{}\"\ndate: \"{}\"\nauthor: \"{}\"\nversion: {}\ncanonical_url: \"{base_url}{}\"\ntags: [{}]\nentities: [{}]\n---\n\n# {}\n\n> {}\n\n",
        a.story.title.replace('"', "'"),
        a.effective_slug(),
        a.effective_format(),
        a.significance,
        a.section.replace('"', "'"),
        date,
        author.replace('"', "'"),
        ver,
        a.canonical_path(),
        tags.iter()
            .map(|t| format!("\"{}\"", t.replace('"', "'")))
            .collect::<Vec<_>>()
            .join(", "),
        ents.iter()
            .map(|e| format!("\"{}\"", e.replace('"', "'")))
            .collect::<Vec<_>>()
            .join(", "),
        a.story.title,
        a.story.lead,
    );
    if !a.tldr.is_empty() {
        md.push_str("## TL;DR (30 seconds)\n\n");
        for bullet in &a.tldr {
            let _ = writeln!(md, "- {bullet}");
        }
        md.push('\n');
    }
    if !a.updates.is_empty() {
        md.push_str("## Living Story Updates\n\n");
        for u in &a.updates {
            let _ = writeln!(
                md,
                "- **{}** — **{}**: {} {}",
                u.at, u.headline, u.body, u.source_url
            );
        }
        md.push('\n');
    }
    for b in &a.story.blocks {
        if !b.heading.trim().is_empty() {
            let _ = write!(md, "## {}\n\n", b.heading.trim());
        }
        match b.kind.as_str() {
            "news" | "view" | "opposite" | "doubt" | "update" => {
                let lbl = match b.kind.as_str() {
                    "news" => "THE NEWS",
                    "view" => "OUR VIEW",
                    "opposite" => "OPPOSITE SIDES",
                    "doubt" => "ROOM FOR DISAGREEMENT",
                    _ => "UPDATE",
                };
                let _ = write!(md, "### {lbl}\n\n{}\n\n", b.text);
            }
            "code" => {
                let _ = write!(md, "```{}\n{}\n```\n\n", b.lang, b.text);
            }
            "image" => {
                let _ = write!(md, "![{}]({base_url}{})\n\n", b.heading, b.text);
            }
            "warning" | "info" | "tldr" => {
                let _ = write!(md, "> **{}:** {}\n\n", b.kind.to_uppercase(), b.text);
            }
            _ => {
                let _ = write!(md, "{}\n\n", b.text);
            }
        }
    }
    if !a.perspectives.is_empty() {
        md.push_str("## Opposite Sides\n\n");
        for p in &a.perspectives {
            let _ = writeln!(md, "- **{}**: {} ({})", p.side, p.view, p.url);
        }
        md.push('\n');
    }
    if !a.sources.is_empty() {
        md.push_str("## Sources\n\n");
        for (idx, src) in a.sources.iter().enumerate() {
            let _ = writeln!(md, "{}. [{}]({})", idx + 1, src.title, src.url);
        }
    }
    md
}

/// Генерирует стандартный `/llms.txt` (или расширенный `/llms-full.txt`) для AI-агентов и краулеров.
pub fn render_llms_txt(base_url: &str, full: bool) -> Result<String> {
    let p = profile::get();
    let niche = config().map(|c| c.domain.niche).unwrap_or_default();
    let mut out = format!(
        "# {}\n\n> {}{}\n\n## AI-Native Discovery & Machine Interfaces\n\n- Canonical site: {base_url}/\n- Living Stories (Markdown): {base_url}/a/{{slug}}.md (alias: /s/{{slug}}.md)\n- Verified Claim Graph (Fact Ledger): {base_url}/claims · REST: {base_url}/api/v1/claims\n- Primary Source Vault: {base_url}/sources\n- Domain Entities Dossiers: {base_url}/entities\n- Zero-LLM Briefings & Digests: {base_url}/digests\n- Machine-Readable Domain Charter: {base_url}/api/v1/charter\n- Public Read-Only Reader MCP (JSON-RPC 2.0): {base_url}/mcp/read\n- Publishing MCP (RBAC): {base_url}/mcp/publish\n- OpenAPI 3.1 Spec: {base_url}/api/v1/openapi.json\n- RSS Feed: {base_url}/feed.xml\n- JSON Feed 1.1: {base_url}/feed.json\n- Sitemap: {base_url}/sitemap.xml · Google News Sitemap: {base_url}/news-sitemap.xml\n\n",
        p.name,
        p.tagline.join(" "),
        if niche.trim().is_empty() {
            String::new()
        } else {
            format!(" — {}", niche.trim())
        },
    );
    if let Ok(pages) = list_pages()
        && !pages.is_empty()
    {
        out.push_str("## Editorial Pages\n\n");
        for pg in pages {
            let _ = writeln!(
                out,
                "- [{}]({base_url}/p/{}): {}",
                pg.title, pg.slug, pg.description
            );
        }
        out.push('\n');
    }
    if let Ok(series) = list_series()
        && !series.is_empty()
    {
        out.push_str("## Series & Special Projects\n\n");
        for ser in series {
            let _ = writeln!(
                out,
                "- [{}]({base_url}/series/{}): {}",
                ser.title, ser.slug, ser.description
            );
        }
        out.push('\n');
    }
    out.push_str("## Latest Published Articles (Markdown available at `/a/{slug}.md`)\n\n");
    let mut count = 0usize;
    for (_, iss) in archive()? {
        for a in iss.articles.iter().filter(|a| a.is_public()) {
            let slug = a.effective_slug();
            let _ = writeln!(
                out,
                "- [{}]({base_url}/a/{slug}.md) ({}, {}): {}",
                a.story.title, iss.date, a.section, a.story.lead
            );
            if full && count < 10 {
                out.push_str("\n---\n\n");
                out.push_str(&render_article_markdown(base_url, &iss.date, a));
                out.push_str("\n---\n\n");
            }
            count += 1;
            if count >= 40 {
                break;
            }
        }
        if count >= 40 {
            break;
        }
    }
    Ok(out)
}

/// Быстрое обновление плашки «СРОЧНО» (Breaking Banner) — доступно ролям `seismograph`, `editor`, `admin`.
pub fn set_breaking_banner(text: &str, url: &str, active: bool) -> Result<FrontpageConfig> {
    let mut fp = get_frontpage_config()?;
    fp.breaking_text = cut(text.trim(), 240);
    fp.breaking_url = url.trim().to_owned();
    fp.breaking_active = active && !fp.breaking_text.is_empty();
    fp.updated_at = Local::now().timestamp();
    save_frontpage_config(&fp)?;
    record_audit(
        "breaking",
        "seismograph",
        "breaking.updated",
        "frontpage",
        if fp.breaking_active {
            &fp.breaking_text
        } else {
            "cleared"
        },
    );
    Ok(fp)
}

/// Возвращает заметки на полях (`notes`), оставленные редактором/читателем к статье (или все последние).
pub fn list_article_notes(
    article_id: Option<&str>,
    limit: usize,
) -> Result<Vec<serde_json::Value>> {
    let d = db()?;
    let mut out = Vec::new();
    if let Some(id) = article_id.filter(|s| !s.trim().is_empty()) {
        let mut st = d.prepare(
            "SELECT n,id,quote,note,answer FROM notes WHERE id=?1 ORDER BY n DESC LIMIT ?2",
        )?;
        for row in st
            .query_map(params![id, limit as i64], |r| {
                Ok(json!({
                    "note_id": r.get::<_, i64>(0)?,
                    "article_id": r.get::<_, String>(1)?,
                    "quote": r.get::<_, String>(2)?,
                    "note": r.get::<_, String>(3)?,
                    "answer": r.get::<_, String>(4)?,
                }))
            })?
            .flatten()
        {
            out.push(row);
        }
    } else {
        let mut st =
            d.prepare("SELECT n,id,quote,note,answer FROM notes ORDER BY n DESC LIMIT ?1")?;
        for row in st
            .query_map([limit as i64], |r| {
                Ok(json!({
                    "note_id": r.get::<_, i64>(0)?,
                    "article_id": r.get::<_, String>(1)?,
                    "quote": r.get::<_, String>(2)?,
                    "note": r.get::<_, String>(3)?,
                    "answer": r.get::<_, String>(4)?,
                }))
            })?
            .flatten()
        {
            out.push(row);
        }
    }
    Ok(out)
}

/// Записывает ответ агента/редактора на заметку на полях (`notes.answer`).
pub fn reply_article_note(note_id: i64, answer: &str) -> Result<bool> {
    let text = cut(answer.trim(), 2000);
    ensure!(!text.is_empty(), "Ответ на заметку не может быть пустым");
    let n = db()?.execute(
        "UPDATE notes SET answer=?1 WHERE n=?2",
        params![text, note_id],
    )?;
    if n > 0 {
        record_audit(
            "agent",
            "api_agent",
            "note.replied",
            &note_id.to_string(),
            &cut(&text, 120),
        );
    }
    Ok(n > 0)
}
