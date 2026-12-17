use anyhow::{Context, Result, bail, ensure};
use chrono::{Datelike, Local, Timelike};
use profile::{
    IN_LANGUAGE, LANG, NAME, PERSONA, PERSONA_OF, POLICY, READER, STYLE, TAGLINE, TAGLINE_LINES,
    TO_LANGUAGE,
};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs,
    path::PathBuf,
    sync::{Mutex, OnceLock},
    time::{Duration, SystemTime},
};
#[macro_use]
mod journal;
mod atomic;
mod channels;
mod delivery;
mod desk;
mod entities;
mod essays;
mod eval;
mod factory;
mod i18n;
mod linter;
mod mcp;
mod memory;
mod newsroom;
mod og;
mod ops;
mod presets;
mod profile;
mod pulse;
mod reader;
mod scout;
mod signals;
mod stories;
mod tools;
mod topics;
mod voice;
fn default_calls() -> usize {
    48
}
fn default_retention() -> usize {
    7
}
fn default_bind() -> String {
    "127.0.0.1:47853".into()
}

#[derive(Clone, Deserialize)]
pub struct ServerConfig {
    #[serde(default = "default_bind")]
    pub bind: String,
    #[serde(default)]
    pub token: String,
    /// Разрешить публичное чтение (GET) без токена, оставив Кабинет, Журнал и POST под защитой токена.
    #[serde(default)]
    pub public: bool,
    /// Канонический внешний URL издания (например "https://news.example.com") для RSS, JSON Feed, Sitemap и OpenGraph.
    #[serde(default)]
    pub public_url: String,
}
impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind: default_bind(),
            token: String::new(),
            public: false,
            public_url: String::new(),
        }
    }
}

#[derive(Clone, Default, Deserialize)]
pub struct AlertsConfig {
    #[serde(default)]
    pub webhook_url: String,
    #[serde(default)]
    pub ntfy_url: String,
}

#[derive(Clone, Deserialize)]
struct Config {
    #[serde(default)]
    publication: profile::Publication,
    #[serde(default)]
    section_rules: std::collections::BTreeMap<String, profile::SectionRule>,
    #[serde(default)]
    roles: factory::router::RolesConfig,
    #[serde(default)]
    server: ServerConfig,
    #[serde(default)]
    telegram: Option<delivery::TelegramConfig>,
    #[serde(default)]
    email: Option<delivery::EmailConfig>,
    #[serde(default)]
    backup_s3: Option<ops::S3BackupConfig>,
    #[serde(default)]
    alerts: AlertsConfig,
    #[serde(default)]
    lint: linter::LintConfig,
    #[serde(default)]
    author_rules: std::collections::BTreeMap<String, essays::AuthorRule>,
    #[serde(default)]
    editorial_initiative: bool,
    /// Требовать ручное утверждение статьи в /runs/{id} перед публикацией (HITL).
    #[serde(default)]
    require_approval: bool,
    #[serde(default)]
    discovery_feeds: Vec<String>,
    #[serde(default)]
    pulse: Option<pulse::Settings>,
    #[serde(default)]
    section_keywords: std::collections::BTreeMap<String, Vec<String>>,
    #[serde(default)]
    topics: Vec<topics::Topic>,
    #[serde(default = "default_calls")]
    daily_calls: usize,
    #[serde(default = "default_retention")]
    backup_days: usize,
    #[serde(default)]
    authors: std::collections::BTreeMap<String, String>,
    #[serde(default)]
    daily_translations: usize,
    #[serde(default)]
    sections: Vec<String>,
    interests: String,
    voice: String,
    model: String,
    articles: usize,
    feature_words: usize,
    #[serde(default)]
    searches: Vec<String>,
    feeds: Vec<String>,
    pages: Vec<String>,
    weekday: u32,
    hour: u32,
}
/// Разбирает и подробно проверяет текст magazine.toml.
fn parse(raw: &str) -> Result<Config> {
    let c: Config = toml::from_str(raw)?;
    ensure!(
        (1..=7).contains(&c.weekday),
        "weekday должен быть от 1 (пн) до 7 (вс)"
    );
    ensure!(c.hour < 24, "hour должен быть от 0 до 23");
    ensure!(c.backup_days <= 90, "backup_days должен быть от 0 до 90");
    ensure!(
        (1..=8).contains(&c.articles),
        "articles должен быть от 1 до 8"
    );
    ensure!(!c.model.trim().is_empty(), "model не может быть пустым");
    ensure!(
        c.sections.is_empty()
            || (c.sections.len() == c.articles
                && c.sections
                    .iter()
                    .collect::<std::collections::HashSet<_>>()
                    .len()
                    == c.articles),
        "sections ({}) должен содержать ровно articles ({}) уникальных рубрик",
        c.sections.len(),
        c.articles
    );
    if let Some(p) = &c.pulse {
        ensure!(
            (5..=1440).contains(&p.interval_minutes),
            "pulse.interval_minutes должен быть от 5 до 1440"
        );
        ensure!(
            (1..=24).contains(&p.brief_hours),
            "pulse.brief_hours должен быть от 1 до 24"
        );
    }
    if !c.topics.is_empty() {
        ensure!(!c.sections.is_empty(), "topics требуют заданного sections");
        ensure!(
            c.topics
                .iter()
                .all(|t| !t.name.is_empty() && !c.sections.contains(&t.name))
                && c.topics
                    .iter()
                    .map(|t| &t.name)
                    .collect::<std::collections::HashSet<_>>()
                    .len()
                    == c.topics.len(),
            "Имена topics должны быть непустыми, уникальными и не пересекаться с sections"
        );
    }
    ensure!(
        c.server.bind.parse::<std::net::SocketAddr>().is_ok(),
        "server.bind должен быть в формате IP:PORT (сейчас '{}')",
        c.server.bind
    );
    for (name, spec) in [
        ("default", &c.roles.default),
        ("scout", &c.roles.scout),
        ("reporter", &c.roles.reporter),
        ("writer", &c.roles.writer),
        ("factchecker", &c.roles.factchecker),
        ("editor", &c.roles.editor),
        ("fast", &c.roles.fast),
    ] {
        if let Some(s) = spec {
            let drv = s.effective_driver();
            ensure!(
                matches!(drv, "acp" | "openai"),
                "roles.{name}: неизвестный драйвер '{drv}' (поддерживаются acp и openai)"
            );
            if drv == "openai" {
                ensure!(
                    !s.base_url.trim().is_empty(),
                    "roles.{name}: для драйвера openai требуется base_url"
                );
            }
        }
    }
    Ok(c)
}
fn config_cache() -> &'static Mutex<Option<(PathBuf, SystemTime, Config)>> {
    static CACHE: OnceLock<Mutex<Option<(PathBuf, SystemTime, Config)>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(None))
}
fn invalidate_config_cache() {
    if let Ok(mut guard) = config_cache().lock() {
        *guard = None;
    }
}
fn config() -> Result<Config> {
    let cwd = std::env::current_dir().unwrap_or_default();
    let mtime = fs::metadata("magazine.toml")?.modified()?;
    if let Ok(guard) = config_cache().lock()
        && let Some((ref dir, cached_mtime, ref cfg)) = *guard
        && *dir == cwd
        && cached_mtime == mtime
    {
        return Ok(cfg.clone());
    }
    let c = parse(&fs::read_to_string("magazine.toml")?)?;
    profile::set(&c.publication);
    if let Ok(mut guard) = config_cache().lock() {
        *guard = Some((cwd, mtime, c.clone()));
    }
    Ok(c)
}
#[derive(Debug, Serialize, Deserialize, Clone)]
struct Source {
    id: String,
    title: String,
    url: String,
    date: String,
    text: String,
}
#[derive(Serialize, Deserialize, Clone)]
struct Block {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    kind: String,
    #[serde(default)]
    heading: String,
    #[serde(default)]
    text: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    lang: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    rows: Vec<Vec<String>>,
    refs: Vec<usize>,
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
#[derive(Serialize, Deserialize, Clone)]
struct Evidence {
    claim: String,
    source: String,
    quote: String,
}
#[derive(Serialize, Deserialize, Clone)]
struct Story {
    title: String,
    lead: String,
    blocks: Vec<Block>,
}
#[derive(Serialize, Deserialize, Clone)]
struct Correction {
    at: String,
    note: String,
}
#[derive(Serialize, Deserialize, Clone)]
struct Article {
    id: String,
    section: String,
    thread: String,
    story: Story,
    evidence: Vec<Evidence>,
    sources: Vec<Source>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    updated_at: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    corrections: Vec<Correction>,
}
#[derive(Serialize, Deserialize, Clone)]
struct Issue {
    date: String,
    title: String,
    letter: String,
    articles: Vec<Article>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    ideas: Vec<Vec<(String, String)>>,
}
fn digest(s: &str) -> String {
    format!("{:x}", Sha256::digest(s))[..20].into()
}
fn cut(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}
pub fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}
fn db() -> Result<Connection> {
    static INIT: OnceLock<Mutex<HashSet<PathBuf>>> = OnceLock::new();
    let key = std::env::current_dir().unwrap_or_default();
    let db = Connection::open("var/porf.sqlite")?;
    db.busy_timeout(Duration::from_secs(5))?;
    let mut done = INIT
        .get_or_init(|| Mutex::new(HashSet::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if !done.contains(&key) {
        db.execute_batch("PRAGMA journal_mode=WAL;
 CREATE TABLE IF NOT EXISTS letters(issue INTEGER PRIMARY KEY,doc TEXT NOT NULL);
 CREATE TABLE IF NOT EXISTS runs(job TEXT, slot TEXT, state TEXT, tries INTEGER, changed INTEGER, note TEXT, PRIMARY KEY(job,slot));
 CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY,stamp INTEGER,kind TEXT,note TEXT);
 CREATE TABLE IF NOT EXISTS calls(day TEXT PRIMARY KEY,used INTEGER);
 CREATE TABLE IF NOT EXISTS sources(id TEXT PRIMARY KEY,doc TEXT NOT NULL);
 CREATE TABLE IF NOT EXISTS issues(num INTEGER PRIMARY KEY,day TEXT UNIQUE,doc TEXT NOT NULL);
 CREATE TABLE IF NOT EXISTS marks(id TEXT PRIMARY KEY,star INTEGER DEFAULT 0,done INTEGER DEFAULT 0,progress INTEGER DEFAULT 0,follow INTEGER DEFAULT 0);
 CREATE TABLE IF NOT EXISTS notes(n INTEGER PRIMARY KEY,id TEXT,quote TEXT,note TEXT,answer TEXT);
 CREATE TABLE IF NOT EXISTS wire(id TEXT PRIMARY KEY,at INTEGER NOT NULL,doc TEXT NOT NULL);
 CREATE INDEX IF NOT EXISTS wire_time ON wire(at);
 CREATE TABLE IF NOT EXISTS likes(id TEXT PRIMARY KEY,stamp INTEGER NOT NULL,doc TEXT NOT NULL,article TEXT);
 CREATE TABLE IF NOT EXISTS scans(id INTEGER PRIMARY KEY,stamp INTEGER NOT NULL,ok INTEGER,total INTEGER,added INTEGER,failed TEXT);
 CREATE TABLE IF NOT EXISTS briefs(id INTEGER PRIMARY KEY,stamp INTEGER NOT NULL,signature TEXT UNIQUE,doc TEXT NOT NULL);
 CREATE TABLE IF NOT EXISTS weekly(issue INTEGER PRIMARY KEY,doc TEXT NOT NULL);
 CREATE TABLE IF NOT EXISTS event_links(item TEXT PRIMARY KEY,event TEXT NOT NULL);
 CREATE TABLE IF NOT EXISTS signals(key TEXT PRIMARY KEY,at INTEGER NOT NULL,kind TEXT NOT NULL,title TEXT NOT NULL,detail TEXT NOT NULL,url TEXT NOT NULL,severity TEXT NOT NULL DEFAULT 'info',status TEXT NOT NULL DEFAULT 'open');
 CREATE TABLE IF NOT EXISTS feed_cache(url TEXT PRIMARY KEY,etag TEXT NOT NULL DEFAULT '',last_modified TEXT NOT NULL DEFAULT '',fetched_at INTEGER NOT NULL DEFAULT 0);
 CREATE TABLE IF NOT EXISTS watcher_state(id TEXT PRIMARY KEY,hash TEXT NOT NULL,snippet TEXT NOT NULL DEFAULT '',checked_at INTEGER NOT NULL DEFAULT 0);
 CREATE TABLE IF NOT EXISTS item_embeddings(id TEXT PRIMARY KEY,model TEXT NOT NULL,vec BLOB NOT NULL);
 CREATE TABLE IF NOT EXISTS story_entities(item_id TEXT NOT NULL,slug TEXT NOT NULL,name TEXT NOT NULL,PRIMARY KEY(item_id,slug));
 CREATE INDEX IF NOT EXISTS idx_story_entities_slug ON story_entities(slug);
 CREATE TABLE IF NOT EXISTS channels(url TEXT PRIMARY KEY,kind TEXT NOT NULL,title TEXT NOT NULL,state TEXT NOT NULL,origin TEXT NOT NULL,note TEXT NOT NULL,added INTEGER NOT NULL);
 CREATE TABLE IF NOT EXISTS essays(id TEXT PRIMARY KEY,doc TEXT NOT NULL,translated TEXT NOT NULL DEFAULT '');
 CREATE TABLE IF NOT EXISTS page_stats(day TEXT NOT NULL,path TEXT NOT NULL,title TEXT NOT NULL DEFAULT '',views INTEGER NOT NULL DEFAULT 0,PRIMARY KEY(day,path));
 CREATE TABLE IF NOT EXISTS subscribers(email TEXT PRIMARY KEY,status TEXT NOT NULL DEFAULT 'active',token TEXT NOT NULL,created_at INTEGER NOT NULL);
 CREATE VIRTUAL TABLE IF NOT EXISTS search USING fts5(id UNINDEXED,body);")?;
        let _ = db.execute(
            "ALTER TABLE signals ADD COLUMN severity TEXT NOT NULL DEFAULT 'info'",
            [],
        );
        let _ = db.execute(
            "ALTER TABLE signals ADD COLUMN status TEXT NOT NULL DEFAULT 'open'",
            [],
        );
        factory::runtime::ensure_schema(&db)?;
        memory::ensure_schema(&db)?;
        done.insert(key);
    }
    Ok(db)
}
type PageviewMap = std::collections::HashMap<(String, String), (String, i64)>;

fn pageview_buf() -> &'static Mutex<PageviewMap> {
    static BUF: OnceLock<Mutex<PageviewMap>> = OnceLock::new();
    BUF.get_or_init(Default::default)
}

fn record_pageview(path: &str, title: &str) {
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
fn graph_for_id(graph_id: &str) -> Option<factory::ir::FactoryGraph> {
    match graph_id {
        "porf-newsroom" => Some(newsroom::investigation_graph()),
        "porf-edition" => Some(desk::edition::graph()),
        "porf-scout" => Some(scout::graph()),
        _ => None,
    }
}
fn get_issue(num: i64) -> Result<Option<Issue>> {
    let d = db()?;
    let raw: Option<String> = d
        .query_row("SELECT doc FROM issues WHERE num=?", [num], |r| r.get(0))
        .optional()?;
    raw.map(|s| Ok(serde_json::from_str(&s)?)).transpose()
}
fn find_article(id: &str) -> Result<Option<(i64, Issue, Article)>> {
    let d = db()?;
    let mut q =
        d.prepare("SELECT num,doc FROM issues WHERE instr(doc, ?) > 0 ORDER BY num DESC")?;
    for row in q.query_map([id], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)))? {
        let (num, raw) = row?;
        let issue: Issue = serde_json::from_str(&raw)?;
        if let Some(a) = issue.articles.iter().find(|a| a.id == id).cloned() {
            return Ok(Some((num, issue, a)));
        }
    }
    Ok(None)
}
fn archive() -> Result<Vec<(i64, Issue)>> {
    let d = db()?;
    let mut q = d.prepare("SELECT num,doc FROM issues ORDER BY num DESC")?;
    q.query_map([], |r| Ok((r.get(0)?, r.get::<_, String>(1)?)))?
        .map(|row| {
            let (n, s) = row?;
            Ok((n, serde_json::from_str(&s)?))
        })
        .collect()
}
fn publish(i: &Issue, requests: &[String]) -> Result<()> {
    desk::audit(i)?;
    let mut d = db()?;
    let tx = d.transaction()?;
    tx.execute(
        "INSERT INTO issues(day,doc) VALUES(?,?)",
        params![i.date, serde_json::to_string(i)?],
    )?;
    if !requests.is_empty() {
        let a = i
            .articles
            .iter()
            .find(|a| a.section == profile::get().likes_section)
            .context("Нет статьи по заявке")?;
        for id in requests {
            ensure!(
                tx.execute(
                    "UPDATE likes SET article=? WHERE id=? AND article IS NULL",
                    params![a.id, id]
                )? == 1,
                "Заявки изменились, повторите сборку"
            );
        }
    }
    index_articles(&tx, i)?;
    tx.commit()?;
    for a in &i.articles {
        let _ = memory::record_article(&i.date, a);
    }
    Ok(())
}
fn replace_issue(num: i64, old: &str, i: &Issue) -> Result<()> {
    desk::audit(i)?;
    let mut d = db()?;
    let tx = d.transaction()?;
    ensure!(
        tx.execute(
            "UPDATE issues SET doc=? WHERE num=? AND doc=?",
            params![serde_json::to_string(i)?, num, old]
        )? == 1,
        "Выпуск изменился во время обновления"
    );
    for a in &i.articles {
        tx.execute("DELETE FROM search WHERE id=?", [&a.id])?;
    }
    index_articles(&tx, i)?;
    tx.commit()?;
    ops::export(i)
}
fn index_articles(tx: &Connection, i: &Issue) -> Result<()> {
    for a in &i.articles {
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
    }
    Ok(())
}
#[tokio::main]
async fn main() -> Result<()> {
    let mut raw_args: Vec<String> = std::env::args().skip(1).collect();
    // Глобальный флаг рабочего каталога издания: `porf --dir /path/to/outlet run` или `-C /path`.
    let mut args = Vec::new();
    let mut it = raw_args.drain(..);
    while let Some(arg) = it.next() {
        if args.is_empty() && (arg == "--dir" || arg == "-C") {
            let dir = it.next().context("Укажите путь после --dir / -C")?;
            std::env::set_current_dir(&dir)
                .with_context(|| format!("Не удалось перейти в каталог {dir}"))?;
            continue;
        }
        if args.is_empty()
            && let Some(dir) = arg.strip_prefix("--dir=")
        {
            std::env::set_current_dir(dir)
                .with_context(|| format!("Не удалось перейти в каталог {dir}"))?;
            continue;
        }
        args.push(arg);
    }
    if args.first().map(String::as_str) == Some("init") {
        let force = args.iter().skip(1).any(|a| a == "--force");
        let preset = args
            .iter()
            .skip(1)
            .find(|a| !a.starts_with('-'))
            .map(String::as_str)
            .unwrap_or("general");
        return presets::init(preset, force);
    }
    fs::create_dir_all("var/jobs")?;
    db()?;
    std::panic::set_hook(Box::new(|p| error!("panic", "{p}")));
    match args.first().map(String::as_str).unwrap_or("serve") {
        "check" => println!(
            "{}",
            desk::model(&config()?, "Return only {\"ok\":true}").await?
        ),
        "search" | "research" => {
            let topic = args[1..].join(" ");
            ensure!(!topic.trim().is_empty(), "Укажите тему");
            if args[0] == "search" {
                desk::search(&topic).await?;
            } else {
                config()?;
                let res = newsroom::run_investigation(&topic, "", &profile::get().special_section)
                    .await?;
                println!(
                    "{} · {} (запросов: {}, токенов: {})",
                    res.run_id,
                    if res.success {
                        "опубликовано"
                    } else if res.paused {
                        "ждёт утверждения"
                    } else {
                        "отклонено ОТК"
                    },
                    res.requests,
                    res.tokens
                );
            }
        }
        "mcp" => {
            let dir = args.get(1).context("Укажите каталог Source Vault")?;
            // Агент запускает сервер из своей рабочей папки: возвращаемся в каталог издания,
            // иначе досье и база окажутся не там, где их ждёт редакция.
            if let Some(home) = args.get(2) {
                std::env::set_current_dir(home)?;
            }
            mcp::serve_stdio(std::path::Path::new(dir)).await?;
        }
        "mcp-pulse" => {
            if let Some(home) = args.get(1) {
                std::env::set_current_dir(home)?;
            }
            mcp::serve_pulse_stdio().await?;
        }
        "essays" => essays::refresh(&config()?).await?,
        "translate" => essays::translate(args.get(1).context("Укажите ID текста")?).await?,
        "backup" => {
            let c = config()?;
            ops::backup(&c)?;
            ops::upload_latest_backup_s3(&c).await?;
        }
        "scout" => desk::scout(&config()?).await?,
        "tick" => ops::once().await?,
        "pause" => ops::toggle_pause(true)?,
        "resume" => ops::toggle_pause(false)?,
        "retry" => {
            let run = args.get(1).context("Укажите идентификатор прогона")?;
            let done = newsroom::resume(run).await?;
            println!("{} · {}", done.run_id, done.final_state);
        }
        "replay" => {
            let run = args.get(1).context("Укажите идентификатор прогона")?;
            let state = args.get(2).context("Укажите имя этапа для перезапуска")?;
            let d = db()?;
            let detail = factory::runtime::get_run(&d, run)?
                .with_context(|| format!("Прогон '{run}' не найден"))?;
            let g = graph_for_id(&detail.summary.graph_id)
                .with_context(|| format!("Неизвестный граф '{}'", detail.summary.graph_id))?;
            factory::runtime::rewind_run(&d, &g, run, state)?;
            drop(d);
            match detail.summary.graph_id.as_str() {
                "porf-newsroom" => {
                    let done = newsroom::resume(run).await?;
                    println!("{} · {}", done.run_id, done.final_state);
                }
                "porf-edition" => desk::issue().await?,
                "porf-scout" => scout::resume(run).await?,
                other => bail!("Неизвестный граф {other}"),
            }
        }
        "brief" => pulse::brief(&config()?).await?,
        "weekly" => ops::weekly(&config()?).await?,
        "pulse" => pulse::sweep(&config()?).await?,
        "column" => voice::column().await?,
        "proof" => voice::reproof().await?,
        "issue" => desk::issue().await?,
        "serve" => reader::serve(false).await?,
        "run" => reader::serve(true).await?,
        "eval" => {
            let json_mode = args.iter().skip(1).any(|a| a == "--json");
            eval::cli(json_mode)?;
        }
        "audit" => {
            for (n, i) in archive()? {
                desk::audit(&i)?;
                println!(
                    "№{n} · {} · материалов {} · цитат {}",
                    i.date,
                    i.articles.len(),
                    i.articles.iter().map(|a| a.evidence.len()).sum::<usize>()
                );
            }
        }
        "export" => {
            let (_, i) = archive()?.into_iter().next().context("Нет выпусков")?;
            atomic::write_json(std::path::Path::new(&format!("var/{}.json", i.date)), &i)?;
            reader::export(&i)?
        }
        _ => bail!(
            "porf [init [PRESET]|check|eval [--json]|audit|pause|resume|tick|retry RUN|replay RUN STATE|backup|column|pulse|brief|weekly|essays|translate ID|proof|serve|run|scout|issue|export|mcp DIR|mcp-pulse|search QUERY|research TOPIC]"
        ),
    }
    Ok(())
}
