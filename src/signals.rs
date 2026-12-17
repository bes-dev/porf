//! Сигналы Пульса: сюжет подхватили несколько источников или тема резко выросла.
//! Новый сигнал пишется в базу и журнал и уходит в Telegram.
use super::*;
use std::collections::{HashMap, HashSet};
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
pub fn detect(stories: &[Story], p: &pulse::Settings, now: i64) -> Vec<Signal> {
    let day = 86400;
    let mut found: Vec<Signal> = stories
        .iter()
        .filter(|s| s.sources >= p.signals.sources && now - s.last < day)
        .map(|s| Signal {
            key: format!("story:{}", s.key),
            at: s.last,
            kind: "convergence".into(),
            title: s.lead().title.clone(),
            detail: format!(
                "Сюжет подхватили {}",
                i18n::plural(s.sources, ["источник", "источника", "источников"])
            ),
            url: s.lead().url.clone(),
        })
        .collect();
    // Всплеск считается только по источникам с историей: записи хотя бы в 4 из 7 дней
    // до последних суток. Свежеподключённый поток, который отдаёт лишь последние сутки,
    // иначе выглядел бы ростом темы.
    let mut days = HashMap::<&str, HashSet<i64>>::new();
    for i in stories.iter().flat_map(|s| &s.items) {
        let age = (now - i.at) / day;
        if (1..8).contains(&age) {
            days.entry(&i.source).or_default().insert(age);
        }
    }
    let steady = |source: &str| days.get(source).is_some_and(|d| d.len() >= 4);
    for topic in p.topics.keys() {
        let (mut today, mut before) = (0, 0);
        for s in stories.iter().filter(|s| s.topics.contains(topic)) {
            let Some(first) = s
                .items
                .iter()
                .filter(|i| steady(&i.source))
                .map(|i| i.at)
                .min()
            else {
                continue;
            };
            match (now - first) / day {
                0 => today += 1,
                1..8 => before += 1,
                _ => (),
            }
        }
        let usual = before as f64 / 7.0;
        if today >= p.signals.spike_min && today as f64 >= p.signals.spike_ratio * usual.max(1.0) {
            found.push(Signal {
                key: format!(
                    "spike:{topic}:{}",
                    pulse::datetime(now).get(..10).unwrap_or_default()
                ),
                at: now,
                kind: "spike".into(),
                title: format!("Всплеск темы «{topic}»"),
                detail: format!(
                    "{} за сутки при обычных {usual:.1} в день",
                    i18n::plural(today, ["новый сюжет", "новых сюжета", "новых сюжетов"])
                ),
                url: String::new(),
            })
        }
    }
    found
}
pub async fn watch(c: &Config) -> Result<()> {
    let Some(p) = &c.pulse else { return Ok(()) };
    let now = pulse::now();
    let found = detect(&stories::recent(p, now - 9 * 86400, now)?, p, now);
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

#[cfg(test)]
mod tests {
    use super::*;
    use pulse::Item;
    fn story(source: &str, at: i64) -> Story {
        let item = Item {
            id: format!("{source}{at}"),
            url: String::new(),
            source: source.into(),
            title: String::new(),
            text: String::new(),
            at,
            kind: "news".into(),
        };
        Story {
            key: item.id.clone(),
            sources: 1,
            last: at,
            topics: vec!["Т".into()],
            score: 0.0,
            items: vec![item],
        }
    }
    #[test]
    fn spike_needs_sources_with_history() {
        let (day, now) = (86400, 100 * 86400);
        let p: pulse::Settings = toml::from_str(
            "interval_minutes=15\nbrief_hours=6\nrepos=[]\nfeeds=[]\npapers=false\n[topics]\n\"Т\"=[]",
        )
        .unwrap();
        let week = || (1..8).map(|d| story("old", now - d * day - 60));
        let fresh = (0..9).map(|m| story("new", now - m * 60));
        let burst = (0..6).map(|m| story("old", now - m * 60 - 7));
        assert!(
            detect(&week().chain(fresh).collect::<Vec<_>>(), &p, now).is_empty(),
            "поток без истории — не всплеск"
        );
        let found = detect(&week().chain(burst).collect::<Vec<_>>(), &p, now);
        assert_eq!(found.len(), 1);
        assert!(found[0].detail.starts_with("6 новых сюжетов"));
    }
}
