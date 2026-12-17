//! Расширение взрослой AI-CMS (P1 + P2):
//! - Таксономия: теги (`tags`, `article_tags`), сюжетные серии (`series`) и профили авторов (`authors`).
//! - Похожие материалы (`related_articles`) и курируемая главная (`frontpage_config`, `pinned`, Breaking Banner).
//! - Ролевой доступ (`api_tokens` с SHA-256 хешами) и журнал аудита действий (`audit_log`).
//! - Визуальный построчный diff ревизий, адаптивный рендер медиа, сегменты рассылок и идемпотентный кросспостинг.

use crate::cms::{is_public_status, slugify};
use crate::prelude::*;
use std::collections::HashSet;
use std::fmt::Write as _;

pub const VALID_ROLES: &[&str] = &["admin", "editor", "reviewer", "api_agent", "seismograph"];

/// Создаёт таблицы P1/P2 CMS и мигрирует дополнительные колонки `articles` и `subscribers`.
pub fn ensure_ext_schema(d: &Connection) -> Result<()> {
    d.execute_batch(
        "CREATE TABLE IF NOT EXISTS tags(
            slug TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT ''
        );
        CREATE TABLE IF NOT EXISTS article_tags(
            article_id TEXT NOT NULL,
            tag_slug TEXT NOT NULL,
            PRIMARY KEY(article_id, tag_slug)
        );
        CREATE INDEX IF NOT EXISTS idx_article_tags_slug ON article_tags(tag_slug);
        CREATE TABLE IF NOT EXISTS series(
            slug TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            cover_media_id TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL DEFAULT ''
        );
        CREATE TABLE IF NOT EXISTS authors(
            slug TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT '',
            bio TEXT NOT NULL DEFAULT '',
            avatar_url TEXT NOT NULL DEFAULT '',
            is_ai INTEGER NOT NULL DEFAULT 1
        );
        CREATE TABLE IF NOT EXISTS frontpage_config(
            id INTEGER PRIMARY KEY CHECK (id = 1),
            hero_article_id TEXT NOT NULL DEFAULT '',
            breaking_text TEXT NOT NULL DEFAULT '',
            breaking_url TEXT NOT NULL DEFAULT '',
            breaking_active INTEGER NOT NULL DEFAULT 0,
            featured_series TEXT NOT NULL DEFAULT '',
            updated_at INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS api_tokens(
            id TEXT PRIMARY KEY,
            label TEXT NOT NULL,
            role TEXT NOT NULL,
            token_hash TEXT NOT NULL UNIQUE,
            created_at INTEGER NOT NULL,
            last_used_at INTEGER NOT NULL DEFAULT 0,
            active INTEGER NOT NULL DEFAULT 1
        );
        CREATE TABLE IF NOT EXISTS audit_log(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            at INTEGER NOT NULL,
            actor TEXT NOT NULL,
            role TEXT NOT NULL,
            action TEXT NOT NULL,
            target TEXT NOT NULL DEFAULT '',
            detail TEXT NOT NULL DEFAULT ''
        );
        CREATE INDEX IF NOT EXISTS idx_audit_at ON audit_log(at DESC);
        CREATE TABLE IF NOT EXISTS crosspost_log(
            article_id TEXT NOT NULL,
            channel TEXT NOT NULL,
            sent_at INTEGER NOT NULL,
            status TEXT NOT NULL,
            url TEXT NOT NULL DEFAULT '',
            PRIMARY KEY(article_id, channel)
        );",
    )?;
    for sql in [
        "ALTER TABLE articles ADD COLUMN series_slug TEXT NOT NULL DEFAULT ''",
        "ALTER TABLE articles ADD COLUMN author_slug TEXT NOT NULL DEFAULT ''",
        "ALTER TABLE articles ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0",
        "CREATE INDEX IF NOT EXISTS articles_series ON articles(series_slug)",
        "CREATE INDEX IF NOT EXISTS articles_author ON articles(author_slug)",
        "ALTER TABLE subscribers ADD COLUMN topics TEXT NOT NULL DEFAULT ''",
        "ALTER TABLE subscribers ADD COLUMN cadence TEXT NOT NULL DEFAULT 'issue'",
    ] {
        let _ = d.execute(sql, []);
    }
    seed_default_author(d)?;
    Ok(())
}

fn seed_default_author(d: &Connection) -> Result<()> {
    let count: i64 = d
        .query_row("SELECT count(*) FROM authors", [], |r| r.get(0))
        .unwrap_or(0);
    if count > 0 {
        return Ok(());
    }
    let p = profile::get();
    let name = if p.persona.trim().is_empty() {
        p.name.clone()
    } else {
        p.persona.clone()
    };
    let slug = slugify(&name);
    d.execute(
        "INSERT OR IGNORE INTO authors(slug,name,role,bio,avatar_url,is_ai) VALUES(?1,?2,?3,?4,'',1)",
        params![
            slug,
            name,
            "Главный редактор · Редакция",
            format!("Ведущий редактор издания {NAME}. Отвечает за проверку первоисточников, редакционную линию и финальный ОТК."),
        ],
    )?;
    Ok(())
}

// =============================== DATA MODELS ===============================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TagInfo {
    pub slug: String,
    pub name: String,
    pub description: String,
    pub count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeriesInfo {
    pub slug: String,
    pub title: String,
    pub description: String,
    pub cover_media_id: String,
    pub created_at: String,
    pub count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuthorInfo {
    pub slug: String,
    pub name: String,
    pub role: String,
    pub bio: String,
    pub avatar_url: String,
    pub is_ai: bool,
    pub count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ArticleTaxonomy {
    pub series_slug: String,
    pub author_slug: String,
    pub pinned: bool,
    pub tags: Vec<TagInfo>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArticleSummary {
    pub id: String,
    pub slug: String,
    pub issue_num: i64,
    pub date: String,
    pub section: String,
    pub title: String,
    pub lead: String,
    pub author_slug: String,
    pub series_slug: String,
    pub pinned: bool,
}

impl ArticleSummary {
    pub fn href(&self) -> String {
        if self.slug.is_empty() {
            format!("/read/{}", self.id)
        } else {
            format!("/a/{}", self.slug)
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct FrontpageConfig {
    pub hero_article_id: String,
    pub breaking_text: String,
    pub breaking_url: String,
    pub breaking_active: bool,
    pub featured_series: String,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiTokenInfo {
    pub id: String,
    pub label: String,
    pub role: String,
    pub created_at: i64,
    pub last_used_at: i64,
    pub active: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditEntry {
    pub id: i64,
    pub at: i64,
    pub actor: String,
    pub role: String,
    pub action: String,
    pub target: String,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrosspostEntry {
    pub article_id: String,
    pub channel: String,
    pub sent_at: i64,
    pub status: String,
    pub url: String,
}

// =============================== TAXONOMY (TAGS / SERIES / AUTHORS) ===============================

pub fn set_article_tags(article_id: &str, raw_csv: &str) -> Result<Vec<String>> {
    let mut d = db()?;
    let tx = d.transaction()?;
    tx.execute("DELETE FROM article_tags WHERE article_id=?", [article_id])?;
    let mut slugs = Vec::new();
    let mut seen = HashSet::new();
    for part in raw_csv.split([',', ';', '\n']) {
        let clean_name = part.trim().trim_start_matches('#').trim();
        if clean_name.is_empty() {
            continue;
        }
        let slug = slugify(clean_name);
        if !seen.insert(slug.clone()) {
            continue;
        }
        tx.execute(
            "INSERT INTO tags(slug,name,description) VALUES(?1,?2,'')
             ON CONFLICT(slug) DO NOTHING",
            params![slug, cut(clean_name, 60)],
        )?;
        tx.execute(
            "INSERT OR IGNORE INTO article_tags(article_id,tag_slug) VALUES(?1,?2)",
            params![article_id, slug],
        )?;
        slugs.push(slug);
    }
    tx.commit()?;
    Ok(slugs)
}

pub fn article_tags(article_id: &str) -> Result<Vec<TagInfo>> {
    let d = db()?;
    let mut st = d.prepare(
        "SELECT t.slug, t.name, t.description
         FROM article_tags at JOIN tags t ON t.slug = at.tag_slug
         WHERE at.article_id=?1 ORDER BY t.name ASC",
    )?;
    let rows = st
        .query_map([article_id], |r| {
            Ok(TagInfo {
                slug: r.get(0)?,
                name: r.get(1)?,
                description: r.get(2)?,
                count: 0,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

pub fn list_tags_with_counts() -> Result<Vec<TagInfo>> {
    let d = db()?;
    let mut st = d.prepare(
        "SELECT t.slug, t.name, t.description,
                (SELECT count(*) FROM article_tags at JOIN articles a ON a.id = at.article_id
                 WHERE at.tag_slug = t.slug AND a.status='published') AS cnt
         FROM tags t ORDER BY cnt DESC, t.name ASC",
    )?;
    let rows = st
        .query_map([], |r| {
            Ok(TagInfo {
                slug: r.get(0)?,
                name: r.get(1)?,
                description: r.get(2)?,
                count: r.get::<_, i64>(3)?.max(0) as usize,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

pub fn upsert_tag(raw_name: &str, description: &str) -> Result<TagInfo> {
    let name = raw_name.trim().trim_start_matches('#').trim();
    ensure!(!name.is_empty(), "Название тега не может быть пустым");
    let slug = slugify(name);
    db()?.execute(
        "INSERT INTO tags(slug,name,description) VALUES(?1,?2,?3)
         ON CONFLICT(slug) DO UPDATE SET name=excluded.name, description=excluded.description",
        params![slug, cut(name, 60), cut(description.trim(), 240)],
    )?;
    Ok(TagInfo {
        slug,
        name: cut(name, 60),
        description: cut(description.trim(), 240),
        count: 0,
    })
}

pub fn delete_tag(slug: &str) -> Result<()> {
    let d = db()?;
    d.execute("DELETE FROM article_tags WHERE tag_slug=?", [slug])?;
    d.execute("DELETE FROM tags WHERE slug=?", [slug])?;
    Ok(())
}

pub fn upsert_series(
    raw_slug: &str,
    title: &str,
    description: &str,
    cover_media_id: &str,
) -> Result<SeriesInfo> {
    ensure!(
        !title.trim().is_empty(),
        "Название серии не может быть пустым"
    );
    let slug = if raw_slug.trim().is_empty() {
        slugify(title)
    } else {
        slugify(raw_slug)
    };
    let today = Local::now().format("%Y-%m-%d").to_string();
    db()?.execute(
        "INSERT INTO series(slug,title,description,cover_media_id,created_at) VALUES(?1,?2,?3,?4,?5)
         ON CONFLICT(slug) DO UPDATE SET title=excluded.title, description=excluded.description, cover_media_id=excluded.cover_media_id",
        params![
            slug,
            cut(title.trim(), 120),
            cut(description.trim(), 400),
            cover_media_id.trim(),
            today
        ],
    )?;
    get_series(&slug)?.context("Серия не найдена после сохранения")
}

pub fn get_series(slug: &str) -> Result<Option<SeriesInfo>> {
    db()?
        .query_row(
            "SELECT s.slug,s.title,s.description,s.cover_media_id,s.created_at,
                    (SELECT count(*) FROM articles a WHERE a.series_slug=s.slug AND a.status='published')
             FROM series s WHERE s.slug=?",
            [slug],
            |r| {
                Ok(SeriesInfo {
                    slug: r.get(0)?,
                    title: r.get(1)?,
                    description: r.get(2)?,
                    cover_media_id: r.get(3)?,
                    created_at: r.get(4)?,
                    count: r.get::<_, i64>(5)?.max(0) as usize,
                })
            },
        )
        .optional()
        .map_err(Into::into)
}

pub fn list_series() -> Result<Vec<SeriesInfo>> {
    let d = db()?;
    let mut st = d.prepare(
        "SELECT s.slug,s.title,s.description,s.cover_media_id,s.created_at,
                (SELECT count(*) FROM articles a WHERE a.series_slug=s.slug AND a.status='published') AS cnt
         FROM series s ORDER BY cnt DESC, s.title ASC",
    )?;
    let rows = st
        .query_map([], |r| {
            Ok(SeriesInfo {
                slug: r.get(0)?,
                title: r.get(1)?,
                description: r.get(2)?,
                cover_media_id: r.get(3)?,
                created_at: r.get(4)?,
                count: r.get::<_, i64>(5)?.max(0) as usize,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

pub fn delete_series(slug: &str) -> Result<()> {
    let d = db()?;
    d.execute(
        "UPDATE articles SET series_slug='' WHERE series_slug=?",
        [slug],
    )?;
    d.execute("DELETE FROM series WHERE slug=?", [slug])?;
    Ok(())
}

pub fn upsert_author(
    raw_slug: &str,
    name: &str,
    role: &str,
    bio: &str,
    avatar_url: &str,
    is_ai: bool,
) -> Result<AuthorInfo> {
    ensure!(!name.trim().is_empty(), "Имя автора не может быть пустым");
    let slug = if raw_slug.trim().is_empty() {
        slugify(name)
    } else {
        slugify(raw_slug)
    };
    db()?.execute(
        "INSERT INTO authors(slug,name,role,bio,avatar_url,is_ai) VALUES(?1,?2,?3,?4,?5,?6)
         ON CONFLICT(slug) DO UPDATE SET name=excluded.name, role=excluded.role, bio=excluded.bio, avatar_url=excluded.avatar_url, is_ai=excluded.is_ai",
        params![
            slug,
            cut(name.trim(), 100),
            cut(role.trim(), 120),
            cut(bio.trim(), 600),
            avatar_url.trim(),
            i64::from(is_ai)
        ],
    )?;
    get_author(&slug)?.context("Автор не найден после сохранения")
}

pub fn get_author(slug: &str) -> Result<Option<AuthorInfo>> {
    db()?
        .query_row(
            "SELECT a.slug,a.name,a.role,a.bio,a.avatar_url,a.is_ai,
                    (SELECT count(*) FROM articles ar WHERE ar.author_slug=a.slug AND ar.status='published')
             FROM authors a WHERE a.slug=?",
            [slug],
            |r| {
                Ok(AuthorInfo {
                    slug: r.get(0)?,
                    name: r.get(1)?,
                    role: r.get(2)?,
                    bio: r.get(3)?,
                    avatar_url: r.get(4)?,
                    is_ai: r.get::<_, i64>(5)? != 0,
                    count: r.get::<_, i64>(6)?.max(0) as usize,
                })
            },
        )
        .optional()
        .map_err(Into::into)
}

pub fn list_authors() -> Result<Vec<AuthorInfo>> {
    let d = db()?;
    let mut st = d.prepare(
        "SELECT a.slug,a.name,a.role,a.bio,a.avatar_url,a.is_ai,
                (SELECT count(*) FROM articles ar WHERE ar.author_slug=a.slug AND ar.status='published') AS cnt
         FROM authors a ORDER BY cnt DESC, a.name ASC",
    )?;
    let rows = st
        .query_map([], |r| {
            Ok(AuthorInfo {
                slug: r.get(0)?,
                name: r.get(1)?,
                role: r.get(2)?,
                bio: r.get(3)?,
                avatar_url: r.get(4)?,
                is_ai: r.get::<_, i64>(5)? != 0,
                count: r.get::<_, i64>(6)?.max(0) as usize,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

pub fn delete_author(slug: &str) -> Result<()> {
    let d = db()?;
    d.execute(
        "UPDATE articles SET author_slug='' WHERE author_slug=?",
        [slug],
    )?;
    d.execute("DELETE FROM authors WHERE slug=?", [slug])?;
    Ok(())
}

pub fn get_article_taxonomy(article_id: &str) -> Result<ArticleTaxonomy> {
    let row: Option<(String, String, i64)> = db()?
        .query_row(
            "SELECT series_slug, author_slug, pinned FROM articles WHERE id=?",
            [article_id],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )
        .optional()?;
    let (series_slug, author_slug, pinned) = row.unwrap_or_default();
    Ok(ArticleTaxonomy {
        series_slug,
        author_slug,
        pinned: pinned != 0,
        tags: article_tags(article_id)?,
    })
}

pub fn set_article_taxonomy(
    article_id: &str,
    series_slug: &str,
    author_slug: &str,
    pinned: bool,
    tags_csv: &str,
) -> Result<()> {
    db()?.execute(
        "UPDATE articles SET series_slug=?1, author_slug=?2, pinned=?3 WHERE id=?4",
        params![
            series_slug.trim(),
            author_slug.trim(),
            i64::from(pinned),
            article_id
        ],
    )?;
    set_article_tags(article_id, tags_csv)?;
    Ok(())
}

fn row_to_summary(r: &rusqlite::Row<'_>) -> rusqlite::Result<ArticleSummary> {
    let doc: String = r.get(6)?;
    let (title, lead) = serde_json::from_str::<Article>(&doc)
        .map(|a| (a.story.title, a.story.lead))
        .unwrap_or_default();
    Ok(ArticleSummary {
        id: r.get(0)?,
        slug: r.get(1)?,
        issue_num: r.get(2)?,
        date: r.get(3)?,
        section: r.get(4)?,
        title,
        lead,
        author_slug: r.get(5)?,
        series_slug: r.get(7)?,
        pinned: r.get::<_, i64>(8)? != 0,
    })
}

pub fn articles_by_tag(tag_slug: &str, limit: usize) -> Result<Vec<ArticleSummary>> {
    let d = db()?;
    let mut st = d.prepare(
        "SELECT a.id,a.slug,a.issue_num,a.date,a.section,a.author_slug,a.doc,a.series_slug,a.pinned
         FROM article_tags at JOIN articles a ON a.id = at.article_id
         WHERE at.tag_slug=?1 AND a.status='published'
         ORDER BY a.issue_num DESC, a.pos ASC LIMIT ?2",
    )?;
    let rows = st
        .query_map(params![tag_slug, limit as i64], row_to_summary)?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

pub fn articles_by_series(series_slug: &str, limit: usize) -> Result<Vec<ArticleSummary>> {
    let d = db()?;
    let mut st = d.prepare(
        "SELECT id,slug,issue_num,date,section,author_slug,doc,series_slug,pinned
         FROM articles WHERE series_slug=?1 AND status='published'
         ORDER BY issue_num DESC, pos ASC LIMIT ?2",
    )?;
    let rows = st
        .query_map(params![series_slug, limit as i64], row_to_summary)?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

pub fn articles_by_author(author_slug: &str, limit: usize) -> Result<Vec<ArticleSummary>> {
    let d = db()?;
    let mut st = d.prepare(
        "SELECT id,slug,issue_num,date,section,author_slug,doc,series_slug,pinned
         FROM articles WHERE author_slug=?1 AND status='published'
         ORDER BY issue_num DESC, pos ASC LIMIT ?2",
    )?;
    let rows = st
        .query_map(params![author_slug, limit as i64], row_to_summary)?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

pub fn article_summary_by_id(id: &str) -> Result<Option<ArticleSummary>> {
    let raw: Option<(ArticleSummary, String)> = db()?
        .query_row(
            "SELECT id,slug,issue_num,date,section,author_slug,doc,series_slug,pinned,status
             FROM articles WHERE id=?",
            [id],
            |r| Ok((row_to_summary(r)?, r.get::<_, String>(9)?)),
        )
        .optional()?;
    Ok(raw.and_then(|(s, st)| is_public_status(&st).then_some(s)))
}

pub fn pinned_articles(limit: usize) -> Result<Vec<ArticleSummary>> {
    let d = db()?;
    let mut st = d.prepare(
        "SELECT id,slug,issue_num,date,section,author_slug,doc,series_slug,pinned
         FROM articles WHERE pinned=1 AND status='published'
         ORDER BY issue_num DESC, pos ASC LIMIT ?",
    )?;
    let rows = st
        .query_map([limit as i64], row_to_summary)?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

/// Подбирает до `limit` похожих опубликованных материалов: сначала по общим тегам,
/// затем из той же серии и рубрики.
pub fn related_articles(
    article_id: &str,
    section: &str,
    limit: usize,
) -> Result<Vec<ArticleSummary>> {
    let d = db()?;
    let mut out = Vec::new();
    let mut seen: HashSet<String> = HashSet::from([article_id.to_owned()]);

    // 1. Shared tags
    let mut st_tags = d.prepare(
        "SELECT a.id,a.slug,a.issue_num,a.date,a.section,a.author_slug,a.doc,a.series_slug,a.pinned,
                count(*) AS overlap
         FROM article_tags at1
         JOIN article_tags at2 ON at1.tag_slug = at2.tag_slug AND at2.article_id <> at1.article_id
         JOIN articles a ON a.id = at2.article_id
         WHERE at1.article_id = ?1 AND a.status='published'
         GROUP BY a.id
         ORDER BY overlap DESC, a.issue_num DESC LIMIT ?2",
    )?;
    for row in st_tags
        .query_map(params![article_id, limit as i64], row_to_summary)?
        .flatten()
    {
        if seen.insert(row.id.clone()) {
            out.push(row);
        }
    }
    if out.len() >= limit {
        out.truncate(limit);
        return Ok(out);
    }

    // 2. Same series or section fallback
    let series_slug: String = d
        .query_row(
            "SELECT series_slug FROM articles WHERE id=?",
            [article_id],
            |r| r.get(0),
        )
        .unwrap_or_default();
    let mut st_fall = d.prepare(
        "SELECT id,slug,issue_num,date,section,author_slug,doc,series_slug,pinned
         FROM articles
         WHERE id<>?1 AND status='published' AND (section=?2 OR (?3<>'' AND series_slug=?3))
         ORDER BY CASE WHEN ?3<>'' AND series_slug=?3 THEN 0 ELSE 1 END, issue_num DESC, pos ASC
         LIMIT ?4",
    )?;
    for row in st_fall
        .query_map(
            params![article_id, section, series_slug, (limit * 2) as i64],
            row_to_summary,
        )?
        .flatten()
    {
        if seen.insert(row.id.clone()) {
            out.push(row);
            if out.len() >= limit {
                break;
            }
        }
    }
    Ok(out)
}

// =============================== CURATED FRONTPAGE ===============================

pub fn get_frontpage_config() -> Result<FrontpageConfig> {
    let row = db()?
        .query_row(
            "SELECT hero_article_id,breaking_text,breaking_url,breaking_active,featured_series,updated_at
             FROM frontpage_config WHERE id=1",
            [],
            |r| {
                Ok(FrontpageConfig {
                    hero_article_id: r.get(0)?,
                    breaking_text: r.get(1)?,
                    breaking_url: r.get(2)?,
                    breaking_active: r.get::<_, i64>(3)? != 0,
                    featured_series: r.get(4)?,
                    updated_at: r.get(5)?,
                })
            },
        )
        .optional()?;
    Ok(row.unwrap_or_default())
}

pub fn save_frontpage_config(cfg: &FrontpageConfig) -> Result<()> {
    let now = Local::now().timestamp();
    db()?.execute(
        "INSERT INTO frontpage_config(id,hero_article_id,breaking_text,breaking_url,breaking_active,featured_series,updated_at)
         VALUES(1,?1,?2,?3,?4,?5,?6)
         ON CONFLICT(id) DO UPDATE SET
           hero_article_id=excluded.hero_article_id,
           breaking_text=excluded.breaking_text,
           breaking_url=excluded.breaking_url,
           breaking_active=excluded.breaking_active,
           featured_series=excluded.featured_series,
           updated_at=excluded.updated_at",
        params![
            cfg.hero_article_id.trim(),
            cut(cfg.breaking_text.trim(), 240),
            cfg.breaking_url.trim(),
            i64::from(cfg.breaking_active),
            cfg.featured_series.trim(),
            now
        ],
    )?;
    Ok(())
}

// =============================== RBAC TOKENS & AUDIT LOG ===============================

pub fn create_api_token(label: &str, role: &str) -> Result<(ApiTokenInfo, String)> {
    ensure!(!label.trim().is_empty(), "Укажите название токена");
    let norm_role = role.trim().to_ascii_lowercase();
    ensure!(
        VALID_ROLES.contains(&norm_role.as_str()),
        "Недопустимая роль '{role}' (разрешены: {})",
        VALID_ROLES.join(", ")
    );
    let mut rnd = [0u8; 24];
    if let Ok(mut f) = fs::File::open("/dev/urandom") {
        let _ = std::io::Read::read_exact(&mut f, &mut rnd);
    } else {
        let fallback = digest(&format!(
            "{label}:{norm_role}:{}",
            Local::now().timestamp_nanos_opt().unwrap_or(0)
        ));
        for (i, b) in fallback.as_bytes().iter().take(24).enumerate() {
            rnd[i] = *b;
        }
    }
    let secret = format!("porf_{}", ops::hex_lower(&rnd));
    let hash = digest(&secret);
    let id = format!("tok-{}", &hash[..12]);
    let now = Local::now().timestamp();
    db()?.execute(
        "INSERT INTO api_tokens(id,label,role,token_hash,created_at,last_used_at,active)
         VALUES(?1,?2,?3,?4,?5,0,1)",
        params![id, cut(label.trim(), 80), norm_role, hash, now],
    )?;
    Ok((
        ApiTokenInfo {
            id,
            label: cut(label.trim(), 80),
            role: norm_role,
            created_at: now,
            last_used_at: 0,
            active: true,
        },
        secret,
    ))
}

/// Проверяет scoped-токен и возвращает `(label, role)` при успехе.
pub fn verify_scoped_token(raw: &str) -> Option<(String, String)> {
    let trimmed = raw.trim();
    if !trimmed.starts_with("porf_") {
        return None;
    }
    let hash = digest(trimmed);
    let d = db().ok()?;
    let found: Option<(String, String, String)> = d
        .query_row(
            "SELECT id,label,role FROM api_tokens WHERE token_hash=? AND active=1",
            [hash],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )
        .optional()
        .ok()?;
    if let Some((id, label, role)) = found {
        let _ = d.execute(
            "UPDATE api_tokens SET last_used_at=?1 WHERE id=?2",
            params![Local::now().timestamp(), id],
        );
        return Some((label, role));
    }
    None
}

pub fn list_api_tokens() -> Result<Vec<ApiTokenInfo>> {
    let d = db()?;
    let mut st = d.prepare(
        "SELECT id,label,role,created_at,last_used_at,active FROM api_tokens ORDER BY created_at DESC",
    )?;
    let rows = st
        .query_map([], |r| {
            Ok(ApiTokenInfo {
                id: r.get(0)?,
                label: r.get(1)?,
                role: r.get(2)?,
                created_at: r.get(3)?,
                last_used_at: r.get(4)?,
                active: r.get::<_, i64>(5)? != 0,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

pub fn revoke_api_token(id: &str) -> Result<()> {
    db()?.execute("UPDATE api_tokens SET active=0 WHERE id=?", [id])?;
    Ok(())
}

pub fn record_audit(actor: &str, role: &str, action: &str, target: &str, detail: &str) {
    if let Ok(d) = db() {
        let _ = d.execute(
            "INSERT INTO audit_log(at,actor,role,action,target,detail) VALUES(?1,?2,?3,?4,?5,?6)",
            params![
                Local::now().timestamp(),
                cut(actor, 80),
                cut(role, 32),
                cut(action, 64),
                cut(target, 120),
                cut(detail, 280),
            ],
        );
    }
}

pub fn recent_audit(limit: usize) -> Result<Vec<AuditEntry>> {
    let d = db()?;
    let mut st = d.prepare(
        "SELECT id,at,actor,role,action,target,detail FROM audit_log ORDER BY id DESC LIMIT ?",
    )?;
    let rows = st
        .query_map([limit as i64], |r| {
            Ok(AuditEntry {
                id: r.get(0)?,
                at: r.get(1)?,
                actor: r.get(2)?,
                role: r.get(3)?,
                action: r.get(4)?,
                target: r.get(5)?,
                detail: r.get(6)?,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

// =============================== DIFF & MEDIA RENDER ===============================

/// Построчный визуальный diff двух текстов (безопасный HTML для редактора ревизий).
pub fn diff_lines_html(old_text: &str, new_text: &str) -> String {
    let a: Vec<&str> = old_text.lines().collect();
    let b: Vec<&str> = new_text.lines().collect();
    let mut out = String::from(r#"<pre class="rev-diff">"#);
    let max_len = a.len().max(b.len());
    let mut changes = 0usize;
    for i in 0..max_len {
        match (a.get(i), b.get(i)) {
            (Some(la), Some(lb)) if la == lb => {
                let _ = writeln!(out, r#"<span class="diff-ctx">  {}</span>"#, esc(la));
            }
            (Some(la), Some(lb)) => {
                changes += 1;
                let _ = writeln!(out, r#"<span class="diff-del">- {}</span>"#, esc(la));
                let _ = writeln!(out, r#"<span class="diff-add">+ {}</span>"#, esc(lb));
            }
            (Some(la), None) => {
                changes += 1;
                let _ = writeln!(out, r#"<span class="diff-del">- {}</span>"#, esc(la));
            }
            (None, Some(lb)) => {
                changes += 1;
                let _ = writeln!(out, r#"<span class="diff-add">+ {}</span>"#, esc(lb));
            }
            (None, None) => {}
        }
    }
    if changes == 0 {
        out.push_str(r#"<span class="diff-ctx">Текст идентичен текущей версии.</span>"#);
    }
    out.push_str("</pre>");
    out
}

/// Генерирует CLS-безопасный `<figure>` с `width`/`height`, `loading="lazy"` и `decoding="async"`.
pub fn render_media_figure(item: &crate::cms::MediaItem) -> String {
    let dims = if item.width > 0 && item.height > 0 {
        format!(r#" width="{}" height="{}""#, item.width, item.height)
    } else {
        String::new()
    };
    let cap = match (item.caption.is_empty(), item.credit.is_empty()) {
        (true, true) => String::new(),
        (false, true) => format!("<figcaption>{}</figcaption>", esc(&item.caption)),
        (true, false) => format!("<figcaption>Источник: {}</figcaption>", esc(&item.credit)),
        (false, false) => format!(
            "<figcaption>{} · <span>{}</span></figcaption>",
            esc(&item.caption),
            esc(&item.credit)
        ),
    };
    format!(
        r#"<figure class="media-fig"><img src="/media/{}" alt="{}"{dims} loading="lazy" decoding="async">{cap}</figure>"#,
        esc(&item.id),
        esc(&item.alt),
    )
}

// =============================== P2: CROSS-POSTING ===============================

pub fn list_crossposts(article_id: &str) -> Result<Vec<CrosspostEntry>> {
    let d = db()?;
    let mut st = d.prepare(
        "SELECT article_id,channel,sent_at,status,url FROM crosspost_log WHERE article_id=? ORDER BY sent_at DESC",
    )?;
    let rows = st
        .query_map([article_id], |r| {
            Ok(CrosspostEntry {
                article_id: r.get(0)?,
                channel: r.get(1)?,
                sent_at: r.get(2)?,
                status: r.get(3)?,
                url: r.get(4)?,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

/// Идемпотентно отправляет анонс статьи в Telegram или Webhook с UTM-метками и ссылкой на OG-карточку.
pub async fn crosspost_article(article_id: &str, channel: &str) -> Result<CrosspostEntry> {
    let ch = channel.trim().to_ascii_lowercase();
    ensure!(
        matches!(ch.as_str(), "telegram" | "webhook"),
        "Поддерживаются каналы telegram или webhook"
    );
    let already: Option<CrosspostEntry> = db()?
        .query_row(
            "SELECT article_id,channel,sent_at,status,url FROM crosspost_log WHERE article_id=?1 AND channel=?2",
            params![article_id, ch],
            |r| {
                Ok(CrosspostEntry {
                    article_id: r.get(0)?,
                    channel: r.get(1)?,
                    sent_at: r.get(2)?,
                    status: r.get(3)?,
                    url: r.get(4)?,
                })
            },
        )
        .optional()?;
    if let Some(ex) = already {
        return Ok(ex);
    }

    let summary = article_summary_by_id(article_id)?
        .with_context(|| format!("Опубликованная статья '{article_id}' не найдена"))?;
    let cfg = config()?;
    let base = cfg.server.public_url.trim().trim_end_matches('/');
    let base = if base.is_empty() {
        format!("http://{}", cfg.server.bind)
    } else {
        base.to_owned()
    };
    let utm_url = format!(
        "{base}{}?utm_source={ch}&utm_medium=social&utm_campaign=porf",
        summary.href()
    );
    let og_url = format!("{base}/og/{}.png", summary.id);
    let announcement = format!(
        "{} · {}\n\n{}\n\n{}\n{}",
        NAME, summary.section, summary.title, summary.lead, utm_url
    );

    let client = desk::client()?;
    let pub_name = profile::get().name;
    let status = match ch.as_str() {
        "telegram" => {
            let tg = cfg
                .telegram
                .as_ref()
                .context("Не настроен [telegram] в magazine.toml")?;
            let tok = tg
                .token()
                .filter(|t| !t.trim().is_empty())
                .context("Не задан bot_token / bot_token_env в [telegram]")?;
            ensure!(
                !tg.chat_id.trim().is_empty(),
                "Не задан chat_id в [telegram]"
            );
            let resp = client
                .post(format!("https://api.telegram.org/bot{tok}/sendMessage"))
                .json(&json!({
                    "chat_id": tg.chat_id,
                    "text": announcement,
                    "disable_web_page_preview": false
                }))
                .send()
                .await?;
            ensure!(
                resp.status().is_success(),
                "Telegram вернул HTTP {}",
                resp.status()
            );
            "sent".to_owned()
        }
        "webhook" => {
            let url = cfg.alerts.webhook_url.trim();
            ensure!(
                !url.is_empty(),
                "Не настроен alerts.webhook_url в magazine.toml"
            );
            let resp = client
                .post(url)
                .json(&json!({
                    "event": "article_published",
                    "publication": pub_name,
                    "article_id": summary.id,
                    "section": summary.section,
                    "title": summary.title,
                    "lead": summary.lead,
                    "url": utm_url,
                    "og_image": og_url,
                    "text": announcement
                }))
                .send()
                .await?;
            ensure!(
                resp.status().is_success(),
                "Webhook вернул HTTP {}",
                resp.status()
            );
            "sent".to_owned()
        }
        _ => unreachable!(),
    };

    let now = Local::now().timestamp();
    db()?.execute(
        "INSERT OR IGNORE INTO crosspost_log(article_id,channel,sent_at,status,url) VALUES(?1,?2,?3,?4,?5)",
        params![article_id, ch, now, status, utm_url],
    )?;
    record_audit("editor", "editor", "crosspost", article_id, &ch);
    Ok(CrosspostEntry {
        article_id: article_id.to_owned(),
        channel: ch,
        sent_at: now,
        status,
        url: utm_url,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diff_lines_renders_additions_and_removals() {
        let html = diff_lines_html("Строка 1\nСтарый текст\n", "Строка 1\nНовый текст\n");
        assert!(html.contains("diff-ctx"));
        assert!(html.contains("- Старый текст"));
        assert!(html.contains("+ Новый текст"));
    }

    #[test]
    fn media_figure_includes_cls_dimensions_and_lazy() {
        let m = crate::cms::MediaItem {
            id: "abc123".into(),
            filename: "hero.png".into(),
            mime: "image/png".into(),
            bytes: 1200,
            width: 1200,
            height: 630,
            alt: "График".into(),
            caption: "Динамика".into(),
            credit: "PORF".into(),
            created_at: 0,
        };
        let fig = render_media_figure(&m);
        assert!(fig.contains(r#"width="1200" height="630""#));
        assert!(fig.contains(r#"loading="lazy""#));
        assert!(fig.contains("Динамика"));
    }
}
