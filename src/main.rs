use anyhow::{Context, Result, bail, ensure};
use chrono::{Datelike, Local, Timelike};
use profile::{
    IN_LANGUAGE, LANG, NAME, PERSONA, PERSONA_OF, POLICY, READER, STYLE, TAGLINE, TAGLINE_LINES,
    TO_LANGUAGE,
};
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{fs, time::Duration};
#[macro_use]
mod journal;
mod atomic;
mod auth;
mod channels;
mod delivery;
mod desk;
mod essays;
mod factory;
mod i18n;
mod linter;
mod mcp;
mod memory;
mod newsroom;
mod ops;
mod profile;
mod pulse;
mod reader;
mod scout;
mod signals;
mod stories;
mod tools;
mod topics;
mod transport;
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
}
impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind: default_bind(),
            token: String::new(),
        }
    }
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
    audio: Option<delivery::AudioConfig>,
    #[serde(default)]
    editorial_initiative: bool,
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
    #[serde(default)]
    deep: bool,
    /// Сколько первых сюжетов номера пишет агентная редакция с фактчеком.
    #[serde(default)]
    investigate: usize,
    feeds: Vec<String>,
    pages: Vec<String>,
    weekday: u32,
    hour: u32,
}
/// Разбирает и проверяет текст magazine.toml.
fn parse(raw: &str) -> Result<Config> {
    let c: Config = toml::from_str(raw)?;
    ensure!(
        (1..=7).contains(&c.weekday)
            && (c.sections.is_empty()
                || (c.sections.len() == c.articles
                    && c.sections
                        .iter()
                        .collect::<std::collections::HashSet<_>>()
                        .len()
                        == c.articles))
            && c.pulse
                .as_ref()
                .is_none_or(|p| (5..=1440).contains(&p.interval_minutes)
                    && (1..=24).contains(&p.brief_hours))
            && c.hour < 24
            && c.backup_days <= 90
            && (c.topics.is_empty()
                || (!c.sections.is_empty()
                    && c.topics
                        .iter()
                        .all(|t| !t.name.is_empty() && !c.sections.contains(&t.name))
                    && c.topics
                        .iter()
                        .map(|t| &t.name)
                        .collect::<std::collections::HashSet<_>>()
                        .len()
                        == c.topics.len()))
            && (1..=8).contains(&c.articles)
            && !c.model.trim().is_empty(),
        "Проверьте настройки журнала: sections и articles, расписание, pulse, topics, model"
    );
    Ok(c)
}
fn config() -> Result<Config> {
    let mut c = parse(&fs::read_to_string("magazine.toml")?)?;
    profile::set(&c.publication);
    if let Ok(raw) = fs::read_to_string("var/preferences.json") {
        let prefs: Preferences = serde_json::from_str(&raw)?;
        c.interests = prefs.interests;
        c.voice = prefs.voice;
        c.searches = prefs
            .searches
            .lines()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect();
    }
    if let Ok(raw) = fs::read_to_string("var/roles.json") {
        c.roles = serde_json::from_str(&raw)?;
    }
    if let Ok(raw) = fs::read_to_string("var/sources.json") {
        let ov: SourcesOverride = serde_json::from_str(&raw)?;
        c.feeds = ov.feeds;
        c.authors = ov.authors;
        if let Some(p) = &mut c.pulse {
            p.feeds = ov.pulse_feeds;
            p.repos = ov.repos;
            p.topics = ov.topics;
            p.hn = ov.hn;
            p.lobsters = ov.lobsters;
            p.papers = ov.papers;
        }
    }
    Ok(c)
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct SourcesOverride {
    #[serde(default)]
    pub feeds: Vec<String>,
    #[serde(default)]
    pub pulse_feeds: Vec<String>,
    #[serde(default)]
    pub repos: Vec<String>,
    #[serde(default)]
    pub authors: std::collections::BTreeMap<String, String>,
    #[serde(default)]
    pub topics: std::collections::BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub hn: bool,
    #[serde(default)]
    pub lobsters: bool,
    #[serde(default)]
    pub papers: bool,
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
struct Article {
    id: String,
    section: String,
    thread: String,
    story: Story,
    evidence: Vec<Evidence>,
    sources: Vec<Source>,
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
fn db() -> Result<Connection> {
    let db = Connection::open("var/porf.sqlite")?;
    db.busy_timeout(Duration::from_secs(5))?;
    db.execute_batch("PRAGMA journal_mode=WAL;
 CREATE TABLE IF NOT EXISTS letters(issue INTEGER PRIMARY KEY,doc TEXT NOT NULL);
 CREATE TABLE IF NOT EXISTS runs(job TEXT, slot TEXT, state TEXT, tries INTEGER, changed INTEGER, note TEXT, PRIMARY KEY(job,slot));
 CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY,stamp INTEGER,kind TEXT,note TEXT);
 CREATE TABLE IF NOT EXISTS calls(day TEXT PRIMARY KEY,used INTEGER);
 CREATE TABLE IF NOT EXISTS sources(id TEXT PRIMARY KEY,doc TEXT NOT NULL);
 CREATE TABLE IF NOT EXISTS issues(num INTEGER PRIMARY KEY,day TEXT UNIQUE,doc TEXT NOT NULL);
 CREATE TABLE IF NOT EXISTS marks(id TEXT PRIMARY KEY,star INTEGER DEFAULT 0,done INTEGER DEFAULT 0,progress INTEGER DEFAULT 0,follow INTEGER DEFAULT 0);
 CREATE TABLE IF NOT EXISTS notes(n INTEGER PRIMARY KEY,id TEXT,quote TEXT,note TEXT,answer TEXT);
 CREATE VIRTUAL TABLE IF NOT EXISTS search USING fts5(id UNINDEXED,body);")?;
    factory::runtime::ensure_schema(&db)?;
    memory::ensure_schema(&db)?;
    Ok(db)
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
    fs::create_dir_all("var/jobs")?;
    db()?;
    std::panic::set_hook(Box::new(|p| error!("panic", "{p}")));
    let args: Vec<_> = std::env::args().collect();
    match args.get(1).map(String::as_str).unwrap_or("serve") {
        "login" => println!(
            "{}",
            auth::codex_login::login(&mut |url| {
                println!("Войдите через OAuth Codex по адресу {url}");
                auth::codex_login::open_browser(url)
            })
            .await?
        ),
        "logout" => println!("Сессия удалена: {}", auth::forget()),
        "check" => println!(
            "{}",
            desk::model(&config()?, "Return only {\"ok\":true}").await?
        ),
        "search" | "research" => {
            let topic = args[2..].join(" ");
            ensure!(!topic.trim().is_empty(), "Укажите тему");
            if args[1] == "search" {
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
                    } else {
                        "отклонено ОТК"
                    },
                    res.requests,
                    res.tokens
                );
            }
        }
        "mcp" => {
            let dir = args.get(2).context("Укажите каталог Source Vault")?;
            // Агент запускает сервер из своей рабочей папки: возвращаемся в каталог издания,
            // иначе досье и база окажутся не там, где их ждёт редакция.
            if let Some(home) = args.get(3) {
                std::env::set_current_dir(home)?;
            }
            mcp::serve_stdio(std::path::Path::new(dir)).await?;
        }
        "reset" => {
            for entry in fs::read_dir("var")?.flatten() {
                if entry.file_name() == "bin" {
                    continue;
                }
                let p = entry.path();
                if p.is_dir() {
                    let _ = fs::remove_dir_all(&p);
                } else {
                    let _ = fs::remove_file(&p);
                }
            }
            fs::create_dir_all("var/jobs")?;
            db()?;
            println!("Издание очищено. Можно начинать с чистого листа.");
        }
        "epub" => {
            println!("{}", delivery::export_latest_epub()?);
        }
        "factory" => {
            let g = newsroom::investigation_graph();
            let rep = factory::check::analyze(&g)?;
            println!(
                "Граф '{}' проверен: {} достижимых состояний, финалов: {:?}",
                g.id,
                rep.reachable.len(),
                rep.finals
            );
            for r in factory::runtime::list_runs(&db()?, 10)? {
                println!(
                    "{} · [{}] {} ({}) · req={} tok={} · {}",
                    r.run_id, r.status, r.title, r.state, r.requests, r.tokens, r.note
                );
            }
        }
        "essays" => essays::refresh(&config()?).await?,
        "translate" => essays::translate(args.get(2).context("Укажите ID текста")?).await?,
        "backup" => ops::backup(&config()?)?,
        "scout" => desk::scout(&config()?).await?,
        "status" => println!("{}", serde_json::to_string_pretty(&ops::status()?)?),
        "tick" => ops::once().await?,
        "pause" => ops::toggle_pause(true)?,
        "resume" => ops::toggle_pause(false)?,
        "retry" => {
            let run = args.get(2).context("Укажите идентификатор прогона")?;
            let done = newsroom::resume(run).await?;
            println!("{} · {}", done.run_id, done.final_state);
        }
        "investigate" => desk::investigation(&args[2..]).await?,
        "brief" => pulse::brief(&config()?).await?,
        "weekly" => ops::weekly(&config()?).await?,
        "pulse" => pulse::sweep(&config()?).await?,
        "ideas" => desk::ideas::supplement().await?,
        "column" => voice::column().await?,
        "proof" => voice::reproof().await?,
        "issue" => desk::issue().await?,
        "serve" => reader::serve(false).await?,
        "run" => reader::serve(true).await?,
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
            "porf [login|logout|check|audit|status|pause|resume|tick|backup|ideas|column|pulse|brief|weekly|investigate TOPIC ID ID|essays|translate ID|proof|serve|run|scout|issue|export|epub|reset|factory|mcp DIR|search QUERY|research TOPIC]"
        ),
    }
    Ok(())
}

#[derive(Serialize, Deserialize)]
struct Preferences {
    interests: String,
    voice: String,
    searches: String,
}
