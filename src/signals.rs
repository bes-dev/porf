//! Сигналы Пульса v2: watchlist (critical), convergence, velocity (3ч ускорение),
//! суточные всплески тем (spike) и автообнаружение новых тем (novelty).
//! Новые сигналы пишутся в SQLite/журнал и уходят в Telegram, webhook и ntfy.
use crate::prelude::*;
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
    /// Минимум сюжетов по теме за 3 часа для сигнала ускорения (velocity).
    pub velocity_min: usize,
    /// Минимум независимых источников за 24ч для обнаружения нового термина (novelty).
    pub novelty_sources: usize,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            sources: 3,
            spike_ratio: 2.0,
            spike_min: 5,
            velocity_min: 4,
            novelty_sources: 4,
        }
    }
}
#[derive(Serialize)]
pub struct Signal {
    pub key: String,
    pub at: i64,
    /// watchlist | convergence | velocity | spike | novelty
    pub kind: String,
    pub title: String,
    pub detail: String,
    pub url: String,
    /// critical | high | info
    pub severity: String,
    /// open | ack | muted
    pub status: String,
}
pub fn detect(stories: &[Story], p: &pulse::Settings, now: i64) -> Vec<Signal> {
    let day = 86400;
    let mut found: Vec<Signal> = Vec::new();

    // 1. Watchlist alerts (instant critical priority on configured keywords/entities)
    if !p.watchlists.is_empty() {
        for s in stories.iter().filter(|s| now - s.last < day) {
            let hay = format!("{} {}", s.lead().title, cut(&s.lead().text, 400)).to_lowercase();
            for (list_name, terms) in &p.watchlists {
                if let Some(hit) = terms
                    .iter()
                    .find(|t| !t.trim().is_empty() && hay.contains(&t.to_lowercase()))
                {
                    found.push(Signal {
                        key: format!("watch:{list_name}:{}", s.key),
                        at: s.last,
                        kind: "watchlist".into(),
                        title: format!("[{list_name}] {}", s.lead().title),
                        detail: format!(
                            "Совпадение по списку «{list_name}» («{hit}») · {}",
                            s.lead().source
                        ),
                        url: s.lead().url.clone(),
                        severity: "critical".into(),
                        status: "open".into(),
                    });
                }
            }
        }
    }

    // 2. Multi-source convergence (tier-weighted)
    for s in stories
        .iter()
        .filter(|s| s.sources >= p.signals.sources && now - s.last < day)
    {
        let sev = if s.sources >= 5 || s.tier_weight >= 5.0 {
            "high"
        } else {
            "info"
        };
        let bs = s
            .blindspot
            .as_deref()
            .map(|b| format!(" · Blindspot: {b}"))
            .unwrap_or_default();
        found.push(Signal {
            key: format!("story:{}", s.key),
            at: s.last,
            kind: "convergence".into(),
            title: s.lead().title.clone(),
            detail: format!(
                "Сюжет подхватили {} (вес {:.1}){bs}",
                i18n::plural(s.sources, ["источник", "источника", "источников"]),
                s.tier_weight
            ),
            url: s.lead().url.clone(),
            severity: sev.into(),
            status: "open".into(),
        });
    }

    // Steady-source filter: only sources with activity on >= 4 of the previous 7 days count toward spikes.
    let mut days = HashMap::<&str, HashSet<i64>>::new();
    for i in stories.iter().flat_map(|s| &s.items) {
        let age = (now - i.at) / day;
        if (1..8).contains(&age) {
            days.entry(&i.source).or_default().insert(age);
        }
    }
    let steady = |source: &str| days.get(source).is_some_and(|d| d.len() >= 4);

    // 3. Topic 24h spikes + 3h velocity acceleration
    for topic in p.topics.keys() {
        let (mut today, mut last_3h, mut before) = (0usize, 0usize, 0usize);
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
            let delta = (now - first).max(0);
            if delta < 3 * 3600 {
                last_3h += 1;
            }
            match delta / day {
                0 => today += 1,
                1..8 => before += 1,
                _ => (),
            }
        }
        let usual_day = before as f64 / 7.0;
        let usual_3h = usual_day / 8.0;
        if p.signals.velocity_min > 0
            && last_3h >= p.signals.velocity_min
            && last_3h as f64 >= 3.0 * usual_3h.max(0.5)
        {
            found.push(Signal {
                key: format!("velocity:{topic}:{}", now / (3 * 3600)),
                at: now,
                kind: "velocity".into(),
                title: format!("Ускорение по теме «{topic}»"),
                detail: format!(
                    "{} за 3 часа при норме {usual_3h:.1} за 3 ч",
                    i18n::plural(last_3h, ["сюжет", "сюжета", "сюжетов"])
                ),
                url: String::new(),
                severity: "high".into(),
                status: "open".into(),
            });
        }
        if today >= p.signals.spike_min
            && today as f64 >= p.signals.spike_ratio * usual_day.max(1.0)
        {
            found.push(Signal {
                key: format!(
                    "spike:{topic}:{}",
                    pulse::datetime(now).get(..10).unwrap_or_default()
                ),
                at: now,
                kind: "spike".into(),
                title: format!("Всплеск темы «{topic}»"),
                detail: format!(
                    "{} за сутки при обычных {usual_day:.1} в день",
                    i18n::plural(today, ["новый сюжет", "новых сюжета", "новых сюжетов"])
                ),
                url: String::new(),
                severity: "high".into(),
                status: "open".into(),
            })
        }
    }

    // 4. Novelty detector: rising unconfigured term across >= novelty_sources distinct sources in 24h
    if p.signals.novelty_sources >= 3 {
        let configured_roots: HashSet<String> = p
            .topics
            .values()
            .flatten()
            .flat_map(|k| stories::tokens(k))
            .collect();
        let mut recent_sources: HashMap<String, HashSet<&str>> = HashMap::new();
        let mut recent_sample: HashMap<String, (&str, &str)> = HashMap::new();
        let mut past_counts: HashMap<String, usize> = HashMap::new();
        for s in stories {
            let age = now - s.last;
            let toks = stories::tokens(&s.lead().title);
            if age >= 0 && age < day {
                for tok in toks {
                    if tok.chars().count() < 4 || configured_roots.contains(&tok) {
                        continue;
                    }
                    let set = recent_sources.entry(tok.clone()).or_default();
                    for item in &s.items {
                        set.insert(item.source.as_str());
                    }
                    recent_sample
                        .entry(tok)
                        .or_insert((s.lead().title.as_str(), s.lead().url.as_str()));
                }
            } else if age >= day && age < 8 * day {
                for tok in toks {
                    *past_counts.entry(tok).or_default() += 1;
                }
            }
        }
        let mut novel: Vec<(usize, String)> = recent_sources
            .into_iter()
            .filter(|(tok, srcs)| {
                srcs.len() >= p.signals.novelty_sources
                    && past_counts.get(tok).copied().unwrap_or(0) <= 1
            })
            .map(|(tok, srcs)| (srcs.len(), tok))
            .collect();
        novel.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for (src_cnt, tok) in novel.into_iter().take(2) {
            let (sample_title, sample_url) = recent_sample.get(&tok).copied().unwrap_or(("", ""));
            found.push(Signal {
                key: format!(
                    "novelty:{tok}:{}",
                    pulse::datetime(now).get(..10).unwrap_or_default()
                ),
                at: now,
                kind: "novelty".into(),
                title: format!("Новая волна: «{tok}…»"),
                detail: format!(
                    "Вне настроенных тем · {} за 24ч · например: {}",
                    i18n::plural(src_cnt, ["источник", "источника", "источников"]),
                    cut(sample_title, 90)
                ),
                url: sample_url.to_owned(),
                severity: "info".into(),
                status: "open".into(),
            });
        }
    }

    found
}
pub async fn watch(c: &Config) -> Result<()> {
    let Some(p) = &c.pulse else { return Ok(()) };
    let now = pulse::now();
    let found = detect(&stories::recent(p, now - 9 * 86400, now)?, p, now);
    let d = db()?;
    let mut fresh = vec![];
    for s in found {
        if d.execute(
            "INSERT OR IGNORE INTO signals(key,at,kind,title,detail,url,severity,status) VALUES(?,?,?,?,?,?,?,?)",
            params![s.key, s.at, s.kind, s.title, s.detail, s.url, s.severity, s.status],
        )? == 1
        {
            fresh.push(s)
        }
    }
    drop(d);
    for s in &fresh {
        info!("signal", "[{}] {} — {}", s.severity, s.title, s.detail);
    }
    if !fresh.is_empty() {
        let top_prio = if fresh.iter().any(|s| s.severity == "critical") {
            "critical"
        } else if fresh.iter().any(|s| s.severity == "high") {
            "high"
        } else {
            "info"
        };
        let text: String = fresh
            .iter()
            .map(|s| {
                format!(
                    "[{}] {}\n{}\n{}\n\n",
                    s.severity.to_uppercase(),
                    s.title,
                    s.detail,
                    s.url
                )
            })
            .collect();
        let lead_url = fresh.first().map(|s| s.url.as_str()).unwrap_or("");
        ops::notify_channels(c, "сигналы Пульса", text.trim(), lead_url, top_prio).await;
    }
    Ok(())
}
pub fn set_status(key: &str, status: &str) -> Result<()> {
    ensure!(
        matches!(status, "open" | "ack" | "muted"),
        "Недопустимый статус сигнала"
    );
    db()?.execute(
        "UPDATE signals SET status=? WHERE key=?",
        params![status, key],
    )?;
    Ok(())
}
pub fn recent(limit: usize) -> Result<Vec<Signal>> {
    recent_filtered(limit, false)
}
pub fn recent_filtered(limit: usize, include_closed: bool) -> Result<Vec<Signal>> {
    let d = db()?;
    let sql = if include_closed {
        "SELECT key,at,kind,title,detail,url,severity,status FROM signals ORDER BY at DESC LIMIT ?"
    } else {
        "SELECT key,at,kind,title,detail,url,severity,status FROM signals WHERE status='open' ORDER BY at DESC LIMIT ?"
    };
    let mut q = d.prepare(sql)?;
    Ok(q.query_map([limit], |r| {
        Ok(Signal {
            key: r.get(0)?,
            at: r.get(1)?,
            kind: r.get(2)?,
            title: r.get(3)?,
            detail: r.get(4)?,
            url: r.get(5)?,
            severity: r.get(6)?,
            status: r.get(7)?,
        })
    })?
    .collect::<rusqlite::Result<_>>()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pulse::Item;
    fn story(source: &str, at: i64) -> Story {
        story_titled(source, "Topic update", at)
    }
    fn story_titled(source: &str, title: &str, at: i64) -> Story {
        let item = Item {
            id: format!("{source}{at}"),
            url: String::new(),
            source: source.into(),
            title: title.into(),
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
            tier_weight: 1.0,
            blindspot: None,
            entities: vec![],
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
        assert!(
            found
                .iter()
                .any(|s| s.kind == "spike" && s.detail.starts_with("6 новых сюжетов"))
        );
        assert!(found.iter().any(|s| s.kind == "velocity"));
    }

    #[test]
    fn watchlist_and_novelty_signals_trigger() {
        let now = 100 * 86400;
        let p: pulse::Settings = toml::from_str(
            r#"
interval_minutes = 15
brief_hours = 6
repos = []
feeds = []
papers = false
[topics]
"Т" = ["known"]
[watchlists]
"ZeroDay" = ["cve-2026-99999"]
"#,
        )
        .unwrap();
        let list = vec![
            story_titled(
                "s1",
                "Urgent CVE-2026-99999 graphene breakthrough",
                now - 100,
            ),
            story_titled("s2", "Graphene battery tests published", now - 200),
            story_titled("s3", "Graphene startup raises round", now - 300),
            story_titled("s4", "Graphene fab opens in Europe", now - 400),
        ];
        let found = detect(&list, &p, now);
        assert!(
            found
                .iter()
                .any(|s| s.kind == "watchlist" && s.severity == "critical")
        );
        assert!(
            found
                .iter()
                .any(|s| s.kind == "novelty" && s.title.contains("graphe"))
        );
    }
}
