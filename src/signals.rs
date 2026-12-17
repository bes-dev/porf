//! Сигналы Пульса: сюжет подхватили несколько источников или тема резко выросла.
//! Новый сигнал пишется в базу и журнал и уходит в Telegram.
use super::*;
use stories::Story;

#[derive(Clone, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Сколько независимых источников делают сюжет сигналом.
    pub sources: usize,
    /// Во сколько раз тема должна превысить свой средний день за неделю.
    pub spike_ratio: f64,
    /// Меньше стольких записей за сутки всплеском не считается.
    pub spike_min: usize,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            sources: 3,
            spike_ratio: 2.0,
            spike_min: 5,
        }
    }
}
#[derive(Serialize)]
pub struct Signal {
    pub key: String,
    pub at: i64,
    /// convergence | spike
    pub kind: String,
    pub title: String,
    pub detail: String,
    pub url: String,
}
fn store() -> Result<Connection> {
    let d = db()?;
    d.execute_batch("CREATE TABLE IF NOT EXISTS signals(key TEXT PRIMARY KEY,at INTEGER NOT NULL,kind TEXT NOT NULL,title TEXT NOT NULL,detail TEXT NOT NULL,url TEXT NOT NULL)")?;
    Ok(d)
}
/// `since` — когда начались наблюдения: всплеск сравнивается с неделей, поэтому
/// раньше чем через восемь суток база для сравнения неполна и всплески не считаются.
pub fn detect(stories: &[Story], p: &pulse::Settings, now: i64, since: i64) -> Vec<Signal> {
    let day = 86400;
    let mut found: Vec<Signal> = stories
        .iter()
        .filter(|s| s.sources >= p.signals.sources && now - s.last < day)
        .map(|s| Signal {
            key: format!("story:{}", s.key),
            at: s.last,
            kind: "convergence".into(),
            title: s.lead().title.clone(),
            detail: format!("Сюжет подхватили {} источников", s.sources),
            url: s.lead().url.clone(),
        })
        .collect();
    // Только источники, которые уже были в ленте до последних суток: свежеподключённый
    // источник — не рост темы.
    let veterans: std::collections::HashSet<&str> = stories
        .iter()
        .filter(|s| now - s.last >= day)
        .map(|s| s.lead().source.as_str())
        .collect();
    let topics = p.topics.keys().filter(|_| now - since >= 8 * day);
    for topic in topics {
        let count = |from: i64, to: i64| {
            stories
                .iter()
                .filter(|s| {
                    s.topics.contains(topic)
                        && veterans.contains(s.lead().source.as_str())
                        && now - s.last >= from
                        && now - s.last < to
                })
                .count()
        };
        let today = count(0, day);
        let usual = count(day, 8 * day) as f64 / 7.0;
        if today >= p.signals.spike_min && today as f64 >= p.signals.spike_ratio * usual.max(1.0) {
            found.push(Signal {
                key: format!(
                    "spike:{topic}:{}",
                    pulse::datetime(now).get(..10).unwrap_or_default()
                ),
                at: now,
                kind: "spike".into(),
                title: format!("Всплеск темы «{topic}»"),
                detail: format!("{today} сюжетов за сутки при обычных {usual:.1} в день"),
                url: String::new(),
            })
        }
    }
    found
}
/// Сверяет свежую ленту с порогами и оповещает о сигналах, которых ещё не было.
pub async fn watch(c: &Config) -> Result<()> {
    let Some(p) = &c.pulse else { return Ok(()) };
    let now = pulse::now();
    let found = detect(
        &stories::cluster(pulse::items(now - 9 * 86400, now + 1)?, p, now),
        p,
        now,
        db()?.query_row("SELECT coalesce(min(stamp),?) FROM scans", [now], |r| {
            r.get(0)
        })?,
    );
    let d = store()?;
    let mut fresh = vec![];
    for s in found {
        if d.execute(
            "INSERT OR IGNORE INTO signals VALUES(?,?,?,?,?,?)",
            params![s.key, s.at, s.kind, s.title, s.detail, s.url],
        )? == 1
        {
            fresh.push(s)
        }
    }
    drop(d);
    for s in &fresh {
        info!("signal", "{} — {}", s.title, s.detail);
    }
    if !fresh.is_empty() {
        let text: String = fresh
            .iter()
            .map(|s| format!("{}\n{}\n{}\n\n", s.title, s.detail, s.url))
            .collect();
        delivery::telegram_send(c, &format!("{NAME} · сигналы Пульса\n\n{text}")).await?;
    }
    Ok(())
}
pub fn recent(limit: usize) -> Result<Vec<Signal>> {
    let d = store()?;
    let mut q =
        d.prepare("SELECT key,at,kind,title,detail,url FROM signals ORDER BY at DESC LIMIT ?")?;
    Ok(q.query_map([limit], |r| {
        Ok(Signal {
            key: r.get(0)?,
            at: r.get(1)?,
            kind: r.get(2)?,
            title: r.get(3)?,
            detail: r.get(4)?,
            url: r.get(5)?,
        })
    })?
    .collect::<rusqlite::Result<_>>()?)
}
