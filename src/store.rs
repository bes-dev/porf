//! Доменные структуры издания (`Issue`, `Article`, `Story`, `Block`, `Evidence`, `Source`),
//! SQLite-хранилище, FTS5-индексация, буферизованная аналитика просмотров и реестр графов PORF.

use crate::memory;
use crate::profile::NAME;
use anyhow::{Context, Result};
use chrono::Local;
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    ops::{Deref, DerefMut},
    path::PathBuf,
    sync::{Mutex, OnceLock},
    time::Duration,
};

#[derive(Debug, Serialize, Deserialize, Clone, Default)]
#[serde(default)]
pub(crate) struct Source {
    pub id: String,
    pub title: String,
    pub url: String,
    pub date: String,
    pub text: String,
}

#[derive(Debug, Serialize, Deserialize, Clone, Default)]
#[serde(default)]
pub(crate) struct Block {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub kind: String,
    #[serde(default)]
    pub heading: String,
    #[serde(default)]
    pub text: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub lang: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rows: Vec<Vec<String>>,
    #[serde(default)]
    pub refs: Vec<usize>,
}

impl Block {
    #[cfg(test)]
    pub fn prose(heading: &str, text: &str, refs: Vec<usize>) -> Self {
        Self {
            kind: String::new(),
            heading: heading.into(),
            text: text.into(),
            lang: String::new(),
            rows: Vec::new(),
            refs,
        }
    }
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub(crate) struct Evidence {
    pub claim: String,
    pub source: String,
    pub quote: String,
}

#[derive(Serialize, Deserialize, Clone, Default)]
pub(crate) struct Story {
    pub title: String,
    pub lead: String,
    pub blocks: Vec<Block>,
}

#[derive(Serialize, Deserialize, Clone, Default)]
pub(crate) struct Correction {
    pub at: String,
    pub note: String,
}

#[derive(Debug, Serialize, Deserialize, Clone, Default)]
#[serde(default)]
pub(crate) struct Perspective {
    pub side: String,
    pub view: String,
    pub source: String,
    pub url: String,
}

#[derive(Debug, Serialize, Deserialize, Clone, Default)]
#[serde(default)]
pub(crate) struct StoryUpdate {
    pub at: String,
    pub headline: String,
    pub body: String,
    pub source_url: String,
}

#[derive(Serialize, Deserialize, Clone, Default)]
pub(crate) struct Article {
    pub id: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub slug: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub status: String,
    /// Формат материала: `"signal"` (быстрый сигнал), `"story"` (живой сюжет), `"deep"` (глубокий разбор).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub format: String,
    /// Индекс структурной значимости `0.0..10.0` (NewsMinimalist / Seismograph Magnitude).
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub significance: f64,
    /// Краткая выжимка (3–5 буллитов) для режима Liquid Content «⚡ 30 секунд».
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tldr: Vec<String>,
    /// Противоположные ракурсы и позиции сторон (Particle Opposite Sides / Semafor).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub perspectives: Vec<Perspective>,
    /// Хронологический таймлайн обновлений Живого Сюжета (новые сверху).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub updates: Vec<StoryUpdate>,
    /// Индикатор «слепой зоны» освещения (Blindspot).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub blindspot: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub publish_at: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub hero_media: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub seo_title: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub seo_description: String,
    pub section: String,
    pub thread: String,
    pub story: Story,
    pub evidence: Vec<Evidence>,
    pub sources: Vec<Source>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub updated_at: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub corrections: Vec<Correction>,
}

fn is_zero_f64(v: &f64) -> bool {
    *v == 0.0
}

impl Article {
    pub fn effective_format(&self) -> &'static str {
        crate::cms::normalize_format(&self.format, !self.updates.is_empty())
    }

    pub fn effective_slug(&self) -> String {
        if !self.slug.trim().is_empty() {
            self.slug.clone()
        } else {
            crate::cms::slugify(&self.story.title)
        }
    }

    pub fn canonical_path(&self) -> String {
        format!("/a/{}", self.effective_slug())
    }

    pub fn is_public(&self) -> bool {
        crate::cms::is_public_status(&self.status)
    }
}

#[derive(Serialize, Deserialize, Clone)]
pub(crate) struct Issue {
    pub date: String,
    pub title: String,
    pub letter: String,
    pub articles: Vec<Article>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ideas: Vec<Vec<(String, String)>>,
}

pub(crate) fn digest(s: &str) -> String {
    format!("{:x}", Sha256::digest(s))[..20].into()
}

pub(crate) fn cut(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

pub fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

/// Пул прогретых SQLite WAL-соединений (без внешних крейтов, с привязкой к рабочему каталогу
/// для полной изоляции тестов). При `Drop` чистое соединение возвращается в пул.
pub(crate) struct PooledConn {
    key: PathBuf,
    conn: Option<Connection>,
}

impl Deref for PooledConn {
    type Target = Connection;
    fn deref(&self) -> &Connection {
        self.conn.as_ref().expect("pooled connection taken")
    }
}

impl DerefMut for PooledConn {
    fn deref_mut(&mut self) -> &mut Connection {
        self.conn.as_mut().expect("pooled connection taken")
    }
}

fn conn_pool() -> &'static Mutex<HashMap<PathBuf, Vec<Connection>>> {
    static POOL: OnceLock<Mutex<HashMap<PathBuf, Vec<Connection>>>> = OnceLock::new();
    POOL.get_or_init(Default::default)
}

impl Drop for PooledConn {
    fn drop(&mut self) {
        if let Some(c) = self.conn.take()
            && c.is_autocommit()
        {
            let mut map = conn_pool().lock().unwrap_or_else(|e| e.into_inner());
            let bucket = map.entry(self.key.clone()).or_default();
            if bucket.len() < 8 {
                bucket.push(c);
            }
        }
    }
}

pub(crate) fn db() -> Result<PooledConn> {
    static INIT: OnceLock<Mutex<HashSet<PathBuf>>> = OnceLock::new();
    let key = std::env::current_dir().unwrap_or_default();
    let db = {
        let mut map = conn_pool().lock().unwrap_or_else(|e| e.into_inner());
        map.get_mut(&key).and_then(Vec::pop)
    };
    let db = match db {
        Some(c) => c,
        None => {
            let c = Connection::open("var/porf.sqlite")?;
            c.busy_timeout(Duration::from_secs(5))?;
            let _ = c.execute_batch("PRAGMA synchronous=NORMAL; PRAGMA foreign_keys=ON;");
            c
        }
    };
    let mut done = INIT
        .get_or_init(|| Mutex::new(HashSet::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if !done.contains(&key) {
        db.execute_batch("PRAGMA journal_mode=WAL;
 CREATE TABLE IF NOT EXISTS runs(job TEXT, slot TEXT, state TEXT, tries INTEGER, changed INTEGER, note TEXT, PRIMARY KEY(job,slot));
 CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY,stamp INTEGER,kind TEXT,note TEXT);
 CREATE TABLE IF NOT EXISTS articles(id TEXT PRIMARY KEY,issue_num INTEGER NOT NULL DEFAULT 1,issue_day TEXT NOT NULL,pos INTEGER NOT NULL DEFAULT 0,section TEXT NOT NULL,thread TEXT NOT NULL,title TEXT NOT NULL,lead TEXT NOT NULL,updated_at TEXT NOT NULL DEFAULT '',doc TEXT NOT NULL);
 CREATE INDEX IF NOT EXISTS articles_issue ON articles(issue_num DESC,pos ASC);
 CREATE INDEX IF NOT EXISTS articles_section ON articles(section);
 CREATE INDEX IF NOT EXISTS articles_thread ON articles(thread);
 CREATE TABLE IF NOT EXISTS marks(id TEXT PRIMARY KEY,star INTEGER DEFAULT 0,done INTEGER DEFAULT 0,progress INTEGER DEFAULT 0,follow INTEGER DEFAULT 0);
 CREATE TABLE IF NOT EXISTS notes(n INTEGER PRIMARY KEY,id TEXT,quote TEXT,note TEXT,answer TEXT);
 CREATE TABLE IF NOT EXISTS wire(id TEXT PRIMARY KEY,at INTEGER NOT NULL,doc TEXT NOT NULL);
 CREATE INDEX IF NOT EXISTS wire_time ON wire(at);
 CREATE TABLE IF NOT EXISTS likes(id TEXT PRIMARY KEY,stamp INTEGER NOT NULL,doc TEXT NOT NULL,article TEXT);
 CREATE TABLE IF NOT EXISTS signals(key TEXT PRIMARY KEY,at INTEGER NOT NULL,kind TEXT NOT NULL,title TEXT NOT NULL,detail TEXT NOT NULL,url TEXT NOT NULL,severity TEXT NOT NULL DEFAULT 'info',status TEXT NOT NULL DEFAULT 'open');
 CREATE TABLE IF NOT EXISTS page_stats(day TEXT NOT NULL,path TEXT NOT NULL,title TEXT NOT NULL DEFAULT '',views INTEGER NOT NULL DEFAULT 0,PRIMARY KEY(day,path));
 CREATE TABLE IF NOT EXISTS subscribers(email TEXT PRIMARY KEY,status TEXT NOT NULL DEFAULT 'active',token TEXT NOT NULL,confirm_token TEXT NOT NULL DEFAULT '',created_at INTEGER NOT NULL);
 CREATE TABLE IF NOT EXISTS email_deliveries(issue_num INTEGER NOT NULL,email TEXT NOT NULL,sent_at INTEGER NOT NULL,PRIMARY KEY(issue_num,email));
 CREATE TABLE IF NOT EXISTS digest_deliveries(digest_slug TEXT NOT NULL,email TEXT NOT NULL,sent_at INTEGER NOT NULL,PRIMARY KEY(digest_slug,email));
 CREATE VIRTUAL TABLE IF NOT EXISTS search USING fts5(id UNINDEXED,body);")?;
        let _ = db.execute(
            "ALTER TABLE subscribers ADD COLUMN confirm_token TEXT NOT NULL DEFAULT ''",
            [],
        );
        let _ = db.execute(
            "ALTER TABLE signals ADD COLUMN severity TEXT NOT NULL DEFAULT 'info'",
            [],
        );
        let _ = db.execute(
            "ALTER TABLE signals ADD COLUMN status TEXT NOT NULL DEFAULT 'open'",
            [],
        );
        memory::ensure_schema(&db)?;
        crate::cms::ensure_schema(&db)?;
        backfill_articles(&db)?;
        done.insert(key.clone());
    }
    Ok(PooledConn {
        key,
        conn: Some(db),
    })
}

type PageviewMap = HashMap<(String, String), (String, i64)>;

fn pageview_buf() -> &'static Mutex<PageviewMap> {
    static BUF: OnceLock<Mutex<PageviewMap>> = OnceLock::new();
    BUF.get_or_init(Default::default)
}

pub(crate) fn record_pageview(path: &str, title: &str) {
    let day = Local::now().date_naive().to_string();
    let title_short = cut(title, 120);
    let should_flush = {
        let mut map = pageview_buf().lock().unwrap_or_else(|e| e.into_inner());
        let entry = map
            .entry((day, path.to_owned()))
            .or_insert_with(|| (title_short.clone(), 0));
        if !title_short.is_empty() {
            entry.0 = title_short;
        }
        entry.1 += 1;
        map.len() >= 50
    };
    if should_flush {
        flush_pageviews();
    }
}

pub fn flush_pageviews() {
    let batch: Vec<_> = {
        let mut map = pageview_buf().lock().unwrap_or_else(|e| e.into_inner());
        if map.is_empty() {
            return;
        }
        map.drain().collect()
    };
    if let Ok(mut d) = db()
        && let Ok(tx) = d.transaction()
    {
        for ((day, path), (title, count)) in batch {
            let _ = tx.execute(
                "INSERT INTO page_stats(day,path,title,views) VALUES(?1,?2,?3,?4)
                 ON CONFLICT(day,path) DO UPDATE SET views=views+?4, title=CASE WHEN excluded.title<>'' THEN excluded.title ELSE page_stats.title END",
                params![day, path, title, count],
            );
        }
        let _ = tx.commit();
    }
}

/// Записывает одну статью напрямую в таблицу `articles` (единый источник правды) и обновляет FTS5.
pub(crate) fn upsert_single_article(tx: &Connection, day: &str, a: &Article) -> Result<()> {
    let slug = if a.slug.trim().is_empty() {
        crate::cms::unique_article_slug(tx, &a.id, &a.story.title)
    } else {
        a.slug.clone()
    };
    let status = crate::cms::normalize_status(&a.status);
    let fmt = a.effective_format();
    let updated_ts = Local::now().timestamp();
    let mut stored = a.clone();
    stored.slug = slug.clone();
    stored.status = status.to_owned();
    stored.format = fmt.to_owned();
    let issue_day = if day.trim().is_empty() {
        Local::now().date_naive().to_string()
    } else {
        day.trim().to_owned()
    };
    tx.execute(
        "INSERT INTO articles(id,issue_num,issue_day,pos,section,thread,title,lead,updated_at,doc,slug,status,publish_at,hero_media,seo_title,seo_description,format,significance,updated_ts)
         VALUES(?1,1,?2,0,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17)
         ON CONFLICT(id) DO UPDATE SET
           issue_day=CASE WHEN articles.issue_day<>'' THEN articles.issue_day ELSE excluded.issue_day END,
           section=excluded.section,
           thread=excluded.thread,
           title=excluded.title,
           lead=excluded.lead,
           updated_at=excluded.updated_at,
           doc=excluded.doc,
           slug=excluded.slug,
           status=excluded.status,
           publish_at=excluded.publish_at,
           hero_media=excluded.hero_media,
           seo_title=excluded.seo_title,
           seo_description=excluded.seo_description,
           format=excluded.format,
           significance=excluded.significance,
           updated_ts=excluded.updated_ts",
        params![
            a.id,
            issue_day,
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
            updated_ts,
        ],
    )?;
    index_single_article(tx, &stored)?;
    Ok(())
}

pub(crate) fn save_single_article(day: &str, a: &Article) -> Result<i64> {
    let mut d = db()?;
    let tx = d.transaction()?;
    upsert_single_article(&tx, day, a)?;
    tx.commit()?;
    Ok(1)
}

pub(crate) fn delete_article(id: &str) -> Result<()> {
    let mut d = db()?;
    let tx = d.transaction()?;
    tx.execute("DELETE FROM search WHERE id=?", [id])?;
    tx.execute("DELETE FROM articles WHERE id=?", [id])?;
    tx.commit()?;
    Ok(())
}

fn backfill_articles(d: &Connection) -> Result<()> {
    let has_issues_tbl: bool = d
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='issues'",
            [],
            |_| Ok(true),
        )
        .optional()?
        .unwrap_or(false);
    if !has_issues_tbl {
        return Ok(());
    }
    let has_art: i64 = d
        .query_row("SELECT count(*) FROM articles", [], |r| r.get(0))
        .unwrap_or(0);
    if has_art > 0 {
        return Ok(());
    }
    let mut stmt = d.prepare("SELECT num, doc FROM issues ORDER BY num ASC")?;
    let rows: Vec<(i64, String)> = stmt
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    drop(stmt);
    for (_, raw) in rows {
        if let Ok(issue) = serde_json::from_str::<Issue>(&raw) {
            for a in &issue.articles {
                upsert_single_article(d, &issue.date, a)?;
            }
        }
    }
    Ok(())
}

pub(crate) fn find_article_by_slug(slug: &str) -> Result<Option<(i64, Issue, Article)>> {
    let d = db()?;
    let hit: Option<(i64, String, String)> = d
        .query_row(
            "SELECT issue_num, issue_day, doc FROM articles WHERE slug=? LIMIT 1",
            [slug],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )
        .optional()?;
    if let Some((num, day, art_raw)) = hit {
        let art: Article = serde_json::from_str(&art_raw)?;
        let issue = Issue {
            date: day,
            title: art.story.title.clone(),
            letter: String::new(),
            articles: vec![art.clone()],
            ideas: Vec::new(),
        };
        return Ok(Some((num, issue, art)));
    }
    Ok(None)
}

pub(crate) fn find_article(id: &str) -> Result<Option<(i64, Issue, Article)>> {
    let d = db()?;
    let hit: Option<(i64, String, String)> = d
        .query_row(
            "SELECT issue_num, issue_day, doc FROM articles WHERE id=?",
            [id],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )
        .optional()?;
    if let Some((num, day, art_raw)) = hit {
        let art: Article = serde_json::from_str(&art_raw)?;
        let issue = Issue {
            date: day,
            title: art.story.title.clone(),
            letter: String::new(),
            articles: vec![art.clone()],
            ideas: Vec::new(),
        };
        return Ok(Some((num, issue, art)));
    }
    Ok(None)
}

/// Возвращает опубликованные и черновые статьи, сгруппированные по дню (`issue_day`), напрямую из `articles`.
pub(crate) fn archive() -> Result<Vec<(i64, Issue)>> {
    let d = db()?;
    let mut q = d.prepare(
        "SELECT issue_day, doc FROM articles ORDER BY issue_day DESC, updated_ts DESC, pos ASC",
    )?;
    let mut buckets: Vec<(String, Vec<Article>)> = Vec::new();
    for row in q.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))? {
        let (day, raw) = row?;
        let Ok(art) = serde_json::from_str::<Article>(&raw) else {
            continue;
        };
        if let Some(last) = buckets.last_mut()
            && last.0 == day
        {
            last.1.push(art);
        } else {
            buckets.push((day, vec![art]));
        }
    }
    let total = buckets.len() as i64;
    Ok(buckets
        .into_iter()
        .enumerate()
        .map(|(idx, (day, articles))| {
            let num = (total - idx as i64).max(1);
            let title = format!("{NAME} · {day}");
            (
                num,
                Issue {
                    date: day,
                    title,
                    letter: String::new(),
                    articles,
                    ideas: Vec::new(),
                },
            )
        })
        .collect())
}

pub(crate) fn replace_issue(_num: i64, _old: &str, i: &Issue) -> Result<()> {
    let mut d = db()?;
    let tx = d.transaction()?;
    for a in &i.articles {
        upsert_single_article(&tx, &i.date, a)?;
    }
    tx.commit()?;
    Ok(())
}

/// O(1) обновление отдельной статьи напрямую в таблице `articles`.
pub(crate) fn update_article<F, T>(article_id: &str, mut f: F) -> Result<(i64, T)>
where
    F: FnMut(i64, &mut Article) -> Result<T>,
{
    let (num, issue, mut art) = find_article(article_id)?
        .with_context(|| format!("Статья '{article_id}' не найдена"))?;
    let out = f(num, &mut art)?;
    save_single_article(&issue.date, &art)?;
    Ok((num, out))
}

fn index_single_article(tx: &Connection, a: &Article) -> Result<()> {
    tx.execute("DELETE FROM search WHERE id=?", [&a.id])?;
    if !a.is_public() {
        return Ok(());
    }
    let s = &a.story;
    let body = format!(
        "{} {} {} {}",
        s.title,
        s.lead,
        a.thread,
        s.blocks
            .iter()
            .map(|b| format!("{} {}", b.heading, b.text))
            .collect::<Vec<_>>()
            .join(" ")
    );
    tx.execute("INSERT INTO search VALUES(?,?)", params![a.id, body])?;
    Ok(())
}
