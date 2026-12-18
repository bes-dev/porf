//! Живые сюжеты (`Living Story`), сущности домена (`Entity Pages`), авто-дайджесты (`Digests`)
//! и публичный поток специализированного микро-СМИ (Particle × RuntimeWire × Semafor).

use super::{
    ArticleMutationResult, ArticleSummary, article_version, fire_webhook_event, preview_token,
    record_audit, save_revision, slugify,
};
use crate::prelude::*;
use rusqlite::OptionalExtension;
use std::fmt::Write as _;

pub const VALID_FORMATS: &[&str] = &["signal", "story", "deep"];

pub fn normalize_format(raw: &str, has_updates: bool) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "signal" | "brief" | "flash" => "signal",
        "story" | "living" | "live" => "story",
        "deep" | "feature" | "investigation" => "deep",
        _ if has_updates => "story",
        _ => "deep",
    }
}

pub fn format_label_ru(fmt: &str) -> &'static str {
    match fmt {
        "signal" => "Сигнал",
        "story" => "Живой сюжет",
        _ => "Разбор",
    }
}

pub fn ensure_living_schema(d: &Connection) -> Result<()> {
    for sql in [
        "ALTER TABLE articles ADD COLUMN format TEXT NOT NULL DEFAULT 'deep'",
        "ALTER TABLE articles ADD COLUMN significance REAL NOT NULL DEFAULT 0.0",
        "ALTER TABLE articles ADD COLUMN updated_ts INTEGER NOT NULL DEFAULT 0",
        "CREATE INDEX IF NOT EXISTS articles_format ON articles(format)",
        "CREATE INDEX IF NOT EXISTS articles_updated_ts ON articles(updated_ts DESC, significance DESC)",
    ] {
        let _ = d.execute(sql, []);
    }
    d.execute_batch(
        "CREATE TABLE IF NOT EXISTS entities(
            slug TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            kind TEXT NOT NULL DEFAULT 'concept',
            summary TEXT NOT NULL DEFAULT '',
            updated_at INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS article_entities(
            article_id TEXT NOT NULL,
            entity_slug TEXT NOT NULL,
            PRIMARY KEY(article_id, entity_slug)
        );
        CREATE INDEX IF NOT EXISTS idx_art_ent_slug ON article_entities(entity_slug);
        CREATE TABLE IF NOT EXISTS digests(
            slug TEXT PRIMARY KEY,
            kind TEXT NOT NULL DEFAULT 'daily',
            title TEXT NOT NULL,
            intro TEXT NOT NULL DEFAULT '',
            period_hours INTEGER NOT NULL DEFAULT 24,
            article_ids TEXT NOT NULL DEFAULT '[]',
            html TEXT NOT NULL DEFAULT '',
            markdown TEXT NOT NULL DEFAULT '',
            created_at INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_digests_created ON digests(created_at DESC);",
    )?;
    Ok(())
}

// =============================== ENTITY GRAPH ===============================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EntityRecord {
    pub slug: String,
    pub name: String,
    /// `"company"` | `"model"` | `"protocol"` | `"repo"` | `"person"` | `"regulation"` | `"concept"`
    pub kind: String,
    pub summary: String,
    pub updated_at: i64,
    #[serde(default)]
    pub count: usize,
}

pub fn upsert_entity(
    slug_raw: &str,
    name: &str,
    kind: &str,
    summary: &str,
) -> Result<EntityRecord> {
    let nm = name.trim();
    ensure!(!nm.is_empty(), "Укажите название сущности");
    let slug = if slug_raw.trim().is_empty() {
        slugify(nm)
    } else {
        slugify(slug_raw)
    };
    let k = match kind.trim().to_ascii_lowercase().as_str() {
        "company" | "org" | "vendor" => "company",
        "model" | "llm" => "model",
        "protocol" | "standard" => "protocol",
        "repo" | "tool" | "project" => "repo",
        "person" => "person",
        "regulation" | "law" | "policy" => "regulation",
        _ => "concept",
    };
    let now = Local::now().timestamp();
    let sum = cut(summary.trim(), 500);
    db()?.execute(
        "INSERT INTO entities(slug,name,kind,summary,updated_at) VALUES(?1,?2,?3,?4,?5)
         ON CONFLICT(slug) DO UPDATE SET
           name=excluded.name,
           kind=CASE WHEN excluded.kind<>'concept' THEN excluded.kind ELSE entities.kind END,
           summary=CASE WHEN excluded.summary<>'' THEN excluded.summary ELSE entities.summary END,
           updated_at=excluded.updated_at",
        params![slug, cut(nm, 90), k, sum, now],
    )?;
    Ok(EntityRecord {
        slug,
        name: cut(nm, 90),
        kind: k.to_owned(),
        summary: sum,
        updated_at: now,
        count: 0,
    })
}

pub fn link_article_entities(
    article_id: &str,
    names_or_slugs: &[String],
) -> Result<Vec<EntityRecord>> {
    let d = db()?;
    d.execute(
        "DELETE FROM article_entities WHERE article_id=?",
        [article_id],
    )?;
    let mut linked = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for raw in names_or_slugs {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let slug = slugify(trimmed);
        if !seen.insert(slug.clone()) {
            continue;
        }
        let existing = get_entity(&slug)?;
        let rec = match existing {
            Some(e) => e,
            None => upsert_entity(&slug, trimmed, "concept", "")?,
        };
        d.execute(
            "INSERT OR IGNORE INTO article_entities(article_id,entity_slug) VALUES(?1,?2)",
            params![article_id, rec.slug],
        )?;
        linked.push(rec);
    }
    Ok(linked)
}

pub fn get_article_entities(article_id: &str) -> Result<Vec<EntityRecord>> {
    let d = db()?;
    let mut st = d.prepare(
        "SELECT e.slug, e.name, e.kind, e.summary, e.updated_at
         FROM article_entities ae JOIN entities e ON e.slug = ae.entity_slug
         WHERE ae.article_id=? ORDER BY e.name ASC",
    )?;
    let rows = st
        .query_map([article_id], |r| {
            Ok(EntityRecord {
                slug: r.get(0)?,
                name: r.get(1)?,
                kind: r.get(2)?,
                summary: r.get(3)?,
                updated_at: r.get(4)?,
                count: 0,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

pub fn ensure_tracked_entities_seeded() {
    let Ok(c) = config() else {
        return;
    };
    if c.domain.tracked_entities.is_empty() {
        return;
    }
    let Ok(d) = db() else {
        return;
    };
    let existing: i64 = d
        .query_row("SELECT COUNT(*) FROM entities", [], |r| r.get(0))
        .unwrap_or(0);
    if existing > 0 {
        return;
    }
    drop(d);
    for raw in &c.domain.tracked_entities {
        let name = raw.trim();
        if name.is_empty() {
            continue;
        }
        let low = name.to_ascii_lowercase();
        let (kind, summary) = match low.as_str() {
            "openai" => (
                "company",
                "Исследовательская лаборатория и разработчик моделей семейства GPT/Codex и агентных API.",
            ),
            "anthropic" => (
                "company",
                "Исследовательская компания, создатель моделей Claude, протокола MCP и инструментов Claude Code.",
            ),
            "google deepmind" | "deepmind" => (
                "company",
                "Исследовательское подразделение Google: модели Gemini, рассуждения, безопасность и мультиагентные системы.",
            ),
            "vllm" => (
                "repo",
                "Высокопроизводительный движок инференса открытых LLM с PagedAttention и непрерывным батчингом.",
            ),
            "llama.cpp" => (
                "repo",
                "Локальный рантайм инференса квантованных LLM на CPU/GPU на C/C++.",
            ),
            "mcp" => (
                "protocol",
                "Model Context Protocol — открытый стандарт подключения инструментов и источников данных к ИИ-агентам.",
            ),
            "acp" => (
                "protocol",
                "Agent Client Protocol — открытый протокол взаимодействия редакторов и оркестраторов с агентными рантаймами.",
            ),
            "qwen" => (
                "model",
                "Семейство открытых языковых и кодовых моделей Alibaba Qwen.",
            ),
            "deepseek" => (
                "model",
                "Семейство открытых моделей рассуждения и MoE-архитектур DeepSeek.",
            ),
            _ => ("concept", "Ключевая сущность в фокусе мониторинга редакции."),
        };
        let _ = upsert_entity(&slugify(name), name, kind, summary);
    }
}

pub fn list_entities(limit: usize) -> Result<Vec<EntityRecord>> {
    ensure_tracked_entities_seeded();
    let d = db()?;
    let mut st = d.prepare(
        "SELECT e.slug, e.name, e.kind, e.summary, e.updated_at, COUNT(a.id) AS cnt
         FROM entities e
         LEFT JOIN article_entities ae ON ae.entity_slug = e.slug
         LEFT JOIN articles a ON a.id = ae.article_id AND a.status = 'published'
         GROUP BY e.slug
         ORDER BY cnt DESC, e.updated_at DESC
         LIMIT ?",
    )?;
    let rows = st
        .query_map([limit as i64], |r| {
            Ok(EntityRecord {
                slug: r.get(0)?,
                name: r.get(1)?,
                kind: r.get(2)?,
                summary: r.get(3)?,
                updated_at: r.get(4)?,
                count: r.get::<_, i64>(5)? as usize,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

pub fn get_entity(slug: &str) -> Result<Option<EntityRecord>> {
    let d = db()?;
    Ok(d.query_row(
        "SELECT e.slug, e.name, e.kind, e.summary, e.updated_at,
                (SELECT COUNT(*) FROM article_entities ae JOIN articles a ON a.id=ae.article_id WHERE ae.entity_slug=e.slug AND a.status='published')
         FROM entities e WHERE e.slug=?",
        [slug],
        |r| {
            Ok(EntityRecord {
                slug: r.get(0)?,
                name: r.get(1)?,
                kind: r.get(2)?,
                summary: r.get(3)?,
                updated_at: r.get(4)?,
                count: r.get::<_, i64>(5)? as usize,
            })
        },
    )
    .optional()?)
}

pub fn articles_by_entity(entity_slug: &str, limit: usize) -> Result<Vec<ArticleSummary>> {
    let d = db()?;
    let mut st = d.prepare(
        "SELECT a.id, a.slug, a.section, a.title, a.lead, a.issue_num, a.issue_day, a.series_slug, a.author_slug, a.pinned
         FROM article_entities ae JOIN articles a ON a.id = ae.article_id
         WHERE ae.entity_slug=? AND a.status='published'
         ORDER BY a.updated_ts DESC, a.issue_num DESC, a.pos ASC LIMIT ?",
    )?;
    let rows = st
        .query_map(params![entity_slug, limit as i64], |r| {
            Ok(ArticleSummary {
                id: r.get(0)?,
                slug: r.get(1)?,
                section: r.get(2)?,
                title: r.get(3)?,
                lead: r.get(4)?,
                issue_num: r.get(5)?,
                date: r.get(6)?,
                series_slug: r.get(7)?,
                author_slug: r.get(8)?,
                pinned: r.get::<_, i64>(9)? != 0,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

// =============================== LIVING STREAM QUERIES ===============================

#[derive(Clone)]
pub struct StreamEntry {
    pub updated_ts: i64,
    pub pinned: bool,
    pub article: Article,
}

/// Возвращает публичные материалы всех форматов (`story`, `deep`, `signal`) в хронологическом/значимостном порядке —
/// независимая от «еженедельных номеров» витрина живого микро-СМИ.
pub fn list_public_stream(limit: usize) -> Result<Vec<StreamEntry>> {
    let d = db()?;
    let mut st = d.prepare(
        "SELECT updated_ts, pinned, doc
         FROM articles
         WHERE status='published'
         ORDER BY updated_ts DESC, issue_num DESC, significance DESC, pos ASC
         LIMIT ?",
    )?;
    let mut out = Vec::new();
    for row in st.query_map([limit as i64], |r| {
        Ok((
            r.get::<_, i64>(0)?,
            r.get::<_, i64>(1)? != 0,
            r.get::<_, String>(2)?,
        ))
    })? {
        let (updated_ts, pinned, raw) = row?;
        if let Ok(article) = serde_json::from_str::<Article>(&raw) {
            out.push(StreamEntry {
                updated_ts,
                pinned,
                article,
            });
        }
    }
    Ok(out)
}

/// Дописывает хронологический апдейт внутрь существующего Живого Сюжета (`Living Story`) на месте —
/// без создания дубля, с ревизией, повышением `version` и исходящим HMAC-вебхуком `story.updated`.
pub fn append_story_update(
    article_id: &str,
    headline: &str,
    body: &str,
    source_url: &str,
    new_significance: Option<f64>,
    new_tldr: Option<Vec<String>>,
    expected_version: Option<i64>,
) -> Result<ArticleMutationResult> {
    let hl = headline.trim();
    let bd = body.trim();
    ensure!(
        !hl.is_empty() && !bd.is_empty(),
        "Укажите headline и body обновления"
    );
    let (num, issue, mut a) =
        find_article(article_id)?.with_context(|| format!("Сюжет '{article_id}' не найден"))?;
    let cur_ver = article_version(article_id)?;
    if let Some(exp) = expected_version {
        ensure!(
            exp == cur_ver,
            "Конфликт версий: ожидалась v{exp}, актуальная v{cur_ver}"
        );
    }
    let d = db()?;
    let _ = save_revision(&d, num, &a, &format!("Апдейт сюжета: {}", cut(hl, 80)));
    drop(d);

    let now_str = Local::now().format("%Y-%m-%d %H:%M").to_string();
    let now_ts = Local::now().timestamp();
    let upd = StoryUpdate {
        at: now_str.clone(),
        headline: cut(hl, 220),
        body: cut(bd, 2000),
        source_url: source_url.trim().to_owned(),
    };
    a.updates.insert(0, upd);
    if a.updates.len() > 40 {
        a.updates.truncate(40);
    }
    if a.format.is_empty() || a.format == "signal" {
        a.format = "story".into();
    }
    if let Some(sig) = new_significance {
        a.significance = crate::cms::normalize_significance(sig);
    }
    if let Some(bullets) = new_tldr
        && !bullets.is_empty()
    {
        a.tldr = bullets;
    }
    if !source_url.trim().is_empty() && !a.sources.iter().any(|s| s.url == source_url.trim()) {
        a.sources.push(Source {
            id: digest(source_url.trim()),
            title: cut(hl, 120),
            url: source_url.trim().to_owned(),
            date: Local::now().date_naive().to_string(),
            text: cut(bd, 400),
        });
    }
    a.updated_at = now_str;
    let final_slug = a.effective_slug();
    let final_status = crate::cms::normalize_status(&a.status).to_owned();
    crate::store::save_single_article(&issue.date, &a)?;
    let next_ver = cur_ver + 1;
    let _ = db()?.execute(
        "UPDATE articles SET version=?1, updated_ts=?2 WHERE id=?3",
        params![next_ver, now_ts, article_id],
    );
    let res = ArticleMutationResult {
        created: false,
        article_id: article_id.to_owned(),
        issue_num: num,
        version: next_ver,
        status: final_status,
        slug: final_slug.clone(),
        canonical_path: format!("/a/{final_slug}"),
        preview_path: format!("/preview/{article_id}/{}", preview_token(article_id)),
    };
    record_audit("agent", "api_agent", "story.updated", article_id, hl);
    fire_webhook_event(
        "story.updated",
        json!({
            "article_id": article_id,
            "slug": final_slug,
            "version": next_ver,
            "headline": hl,
            "source_url": source_url.trim(),
        }),
    );
    Ok(res)
}

// =============================== AUTO-DIGESTS (ZERO-LLM PACKAGING) ===============================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DigestRecord {
    pub slug: String,
    pub kind: String,
    pub title: String,
    pub intro: String,
    pub period_hours: i64,
    pub article_ids: Vec<String>,
    pub html: String,
    pub markdown: String,
    pub created_at: i64,
}

/// Собирает компактный брифинг (утренний TLDR или итоги недели) из УЖЕ опубликованных в PorfCMS
/// Живых Сюжетов и Сигналов — без единого лишнего LLM-запроса.
pub fn build_digest(
    kind: &str,
    hours: i64,
    min_significance: f64,
    title_opt: &str,
    intro_opt: &str,
    base_url: &str,
) -> Result<DigestRecord> {
    let k = match kind.trim().to_ascii_lowercase().as_str() {
        "weekly" => "weekly",
        _ => "daily",
    };
    let h = hours.clamp(1, 24 * 31);
    let now = Local::now().timestamp();
    let cutoff = now - h * 3600;
    let stream = list_public_stream(80)?;
    let mut picked: Vec<&StreamEntry> = stream
        .iter()
        .filter(|e| {
            (e.updated_ts == 0 || e.updated_ts >= cutoff)
                && (min_significance <= 0.0 || e.article.significance >= min_significance)
        })
        .collect();
    if picked.is_empty() {
        picked = stream.iter().take(6).collect();
    }
    ensure!(
        !picked.is_empty(),
        "Нет опубликованных сюжетов для сборки дайджеста — сначала опубликуйте хотя бы один сигнал или сюжет."
    );
    picked.sort_by(|a, b| {
        b.article
            .significance
            .partial_cmp(&a.article.significance)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.updated_ts.cmp(&a.updated_ts))
    });
    picked.truncate(12);

    let today = Local::now().date_naive().to_string();
    let title = if title_opt.trim().is_empty() {
        if k == "weekly" {
            format!("Срез недели · {today}")
        } else {
            format!("Утренний брифинг · {today}")
        }
    } else {
        title_opt.trim().to_owned()
    };
    let intro = if intro_opt.trim().is_empty() {
        format!(
            "Главные сигналы и живые сюжеты {} без информационного шума ({} материалов).",
            profile::get().name,
            picked.len()
        )
    } else {
        intro_opt.trim().to_owned()
    };
    let slug = format!("{k}-{today}");
    let base = base_url.trim_end_matches('/');

    let mut md = format!("# {title}\n\n{intro}\n\n");
    let mut html = format!(
        "<p class=\"lead\">{}</p><div class=\"digest-list\">",
        esc(&intro)
    );
    let mut ids = Vec::new();
    for entry in &picked {
        let a = &entry.article;
        ids.push(a.id.clone());
        let fmt = format_label_ru(a.effective_format());
        let sig = if a.significance > 0.0 {
            format!(" · M {:.1}", a.significance)
        } else {
            String::new()
        };
        let url = format!("{base}{}", a.canonical_path());
        let _ = writeln!(md, "### [{fmt}{sig}] [{}]({url})\n", a.story.title);
        if !a.tldr.is_empty() {
            for b in a.tldr.iter().take(3) {
                let _ = writeln!(md, "- {b}");
            }
            md.push('\n');
        } else {
            let _ = writeln!(md, "{}\n", a.story.lead);
        }

        let bullets_html = if !a.tldr.is_empty() {
            let li: String = a
                .tldr
                .iter()
                .take(3)
                .map(|b| format!("<li>{}</li>", esc(b)))
                .collect();
            format!("<ul class=\"digest-tldr\">{li}</ul>")
        } else {
            format!("<p>{}</p>", esc(&a.story.lead))
        };
        let _ = write!(
            html,
            r#"<article class="digest-item"><div class="di-meta"><span class="fmt-pill fmt-{}">{fmt}</span><span>{}</span><span>{sig}</span></div><h3><a href="{}">{}</a></h3>{bullets_html}</article>"#,
            esc(a.effective_format()),
            esc(&a.section),
            esc(&a.canonical_path()),
            esc(&a.story.title),
        );
    }
    html.push_str("</div>");

    let ids_json = serde_json::to_string(&ids)?;
    db()?.execute(
        "INSERT INTO digests(slug,kind,title,intro,period_hours,article_ids,html,markdown,created_at)
         VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9)
         ON CONFLICT(slug) DO UPDATE SET
           title=excluded.title, intro=excluded.intro, period_hours=excluded.period_hours,
           article_ids=excluded.article_ids, html=excluded.html, markdown=excluded.markdown,
           created_at=excluded.created_at",
        params![slug, k, title, intro, h, ids_json, html, md, now],
    )?;

    let rec = DigestRecord {
        slug,
        kind: k.to_owned(),
        title,
        intro,
        period_hours: h,
        article_ids: ids,
        html,
        markdown: md,
        created_at: now,
    };
    fire_webhook_event(
        "digest.built",
        json!({ "slug": rec.slug, "kind": rec.kind, "count": rec.article_ids.len() }),
    );
    Ok(rec)
}

pub fn list_digests(limit: usize) -> Result<Vec<DigestRecord>> {
    let d = db()?;
    let mut st = d.prepare(
        "SELECT slug,kind,title,intro,period_hours,article_ids,html,markdown,created_at
         FROM digests ORDER BY created_at DESC LIMIT ?",
    )?;
    let rows = st
        .query_map([limit as i64], |r| {
            let ids_s: String = r.get(5)?;
            Ok(DigestRecord {
                slug: r.get(0)?,
                kind: r.get(1)?,
                title: r.get(2)?,
                intro: r.get(3)?,
                period_hours: r.get(4)?,
                article_ids: serde_json::from_str(&ids_s).unwrap_or_default(),
                html: r.get(6)?,
                markdown: r.get(7)?,
                created_at: r.get(8)?,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

pub fn get_digest(slug: &str) -> Result<Option<DigestRecord>> {
    let d = db()?;
    Ok(d.query_row(
        "SELECT slug,kind,title,intro,period_hours,article_ids,html,markdown,created_at
         FROM digests WHERE slug=?",
        [slug],
        |r| {
            let ids_s: String = r.get(5)?;
            Ok(DigestRecord {
                slug: r.get(0)?,
                kind: r.get(1)?,
                title: r.get(2)?,
                intro: r.get(3)?,
                period_hours: r.get(4)?,
                article_ids: serde_json::from_str(&ids_s).unwrap_or_default(),
                html: r.get(6)?,
                markdown: r.get(7)?,
                created_at: r.get(8)?,
            })
        },
    )
    .optional()?)
}
