//! Таксономия AI-CMS: теги, сюжетные серии, авторы, «Читайте также» и курируемая главная (`frontpage_config`).

use super::{is_public_status, slugify};
use crate::prelude::*;
use std::collections::HashSet;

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
