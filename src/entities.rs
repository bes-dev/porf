//! Граф сущностей Пульса: извлечение компаний, людей, протоколов, тикеров и CVE
//! из заголовков и текстов, хранение в SQLite и хронология упоминаний `/entity/{slug}`.

use crate::{db, pulse};
use anyhow::Result;
use rusqlite::params;
use serde::Serialize;
use std::collections::{BTreeMap, HashMap, HashSet};

#[derive(Debug, Clone, Serialize)]
pub struct EntityMention {
    pub slug: String,
    pub name: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct EntityStat {
    pub slug: String,
    pub name: String,
    pub count: usize,
}

const STOP_CAPS: &[&str] = &[
    "The",
    "This",
    "That",
    "These",
    "Those",
    "What",
    "When",
    "Where",
    "Why",
    "How",
    "With",
    "From",
    "Into",
    "Over",
    "After",
    "Before",
    "About",
    "Under",
    "New",
    "Show",
    "Ask",
    "Tell",
    "Launch",
    "Update",
    "Release",
    "Report",
    "Study",
    "Paper",
    "Daily",
    "Weekly",
    "Breaking",
    "Watch",
    "Read",
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
    "Как",
    "Что",
    "Почему",
    "Когда",
    "Где",
    "Новый",
    "Новая",
    "Новые",
    "Вышел",
    "Вышла",
    "Обзор",
    "Анализ",
    "Отчёт",
    "Отчет",
];

pub fn slugify(name: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in name.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    out.trim_end_matches('-').to_owned()
}

/// Извлекает сущности из заголовка и начала текста:
/// 1) настроенные `[pulse.entities]` (каноническое имя + алиасы);
/// 2) идентификаторы CVE-YYYY-NNNNN;
/// 3) тикеры вида `$NVDA` / `$BTC`;
/// 4) устойчивые заглавные биграммы/триграммы собственных имён.
pub fn extract(
    title: &str,
    text: &str,
    configured: &BTreeMap<String, Vec<String>>,
) -> Vec<EntityMention> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    let mut push = |name: String| {
        let slug = slugify(&name);
        if slug.chars().count() >= 2 && seen.insert(slug.clone()) {
            out.push(EntityMention { slug, name });
        }
    };

    let full = format!("{title} {}", crate::cut(text, 600));
    let lower = full.to_lowercase();

    // 1. Configured canonical entities & aliases
    for (canonical, aliases) in configured {
        let matched = lower.contains(&canonical.to_lowercase())
            || aliases
                .iter()
                .any(|a| !a.trim().is_empty() && lower.contains(&a.to_lowercase()));
        if matched {
            push(canonical.clone());
        }
    }

    // 2. CVE identifiers & tickers ($TICKER)
    for raw in full.split(|c: char| {
        c.is_whitespace() || matches!(c, '(' | ')' | '[' | ']' | ',' | ';' | ':' | '"' | '\'')
    }) {
        let tok = raw.trim_matches(|c: char| matches!(c, '.' | '!' | '?'));
        let upper = tok.to_ascii_uppercase();
        if upper.starts_with("CVE-") {
            let parts: Vec<&str> = upper.split('-').collect();
            if parts.len() == 3
                && parts[1].len() == 4
                && parts[1].chars().all(|c| c.is_ascii_digit())
                && parts[2].len() >= 4
                && parts[2].chars().all(|c| c.is_ascii_digit())
            {
                push(upper);
                continue;
            }
        }
        if let Some(ticker) = tok.strip_prefix('$')
            && (2..=5).contains(&ticker.len())
            && ticker.chars().all(|c| c.is_ascii_uppercase())
        {
            push(format!("${ticker}"));
        }
    }

    // 3. Capitalized multi-word proper names in title (e.g., "Federal Reserve", "OpenAI Codex")
    fn clean_word(s: &str) -> &str {
        s.trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '.')
    }
    let words: Vec<&str> = title.split_whitespace().collect();
    let mut i = 0;
    while i < words.len() {
        let is_cap = |w: &str| -> bool {
            let mut chs = w.chars();
            let Some(first) = chs.next() else {
                return false;
            };
            first.is_uppercase()
                && w.chars().count() >= 2
                && !STOP_CAPS.contains(&w)
                && !w.chars().all(|c| c.is_ascii_digit())
        };
        let w0 = clean_word(words[i]);
        if is_cap(w0) {
            let mut phrase = vec![w0];
            let mut j = i + 1;
            while j < words.len() && phrase.len() < 3 {
                let wj = clean_word(words[j]);
                if is_cap(wj) && !words[j - 1].ends_with(['.', ':', ';', '!', '?', '—', ',']) {
                    phrase.push(wj);
                    j += 1;
                } else {
                    break;
                }
            }
            if phrase.len() >= 2 {
                push(phrase.join(" "));
                i = j;
                continue;
            }
        }
        i += 1;
    }

    out.truncate(12);
    out
}

/// Индексирует сущности одного элемента Пульса в SQLite.
pub fn index_item(item: &pulse::Item, configured: &BTreeMap<String, Vec<String>>) -> Result<()> {
    let list = extract(&item.title, &item.text, configured);
    if list.is_empty() {
        return Ok(());
    }
    let d = db()?;
    for e in list {
        d.execute(
            "INSERT OR IGNORE INTO story_entities(item_id,slug,name) VALUES(?,?,?)",
            params![item.id, e.slug, e.name],
        )?;
    }
    Ok(())
}

/// Возвращает самые упоминаемые сущности за последние `days` суток.
pub fn top(days: i64, limit: usize) -> Result<Vec<EntityStat>> {
    let cutoff = pulse::now() - days * 86400;
    let d = db()?;
    let mut q = d.prepare(
        "SELECT e.slug, MIN(e.name), COUNT(DISTINCT e.item_id) AS cnt
         FROM story_entities e
         JOIN wire w ON w.id = e.item_id
         WHERE w.at >= ?1
         GROUP BY e.slug
         HAVING cnt >= 2
         ORDER BY cnt DESC, e.slug ASC
         LIMIT ?2",
    )?;
    let rows = q
        .query_map(params![cutoff, limit as i64], |r| {
            Ok(EntityStat {
                slug: r.get(0)?,
                name: r.get(1)?,
                count: r.get::<_, i64>(2)?.max(0) as usize,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

/// Возвращает (отображаемое имя, записи Пульса, сопутствующие сущности) для `/entity/{slug}`.
pub fn timeline(slug: &str, limit: usize) -> Result<(String, Vec<pulse::Item>, Vec<EntityStat>)> {
    let d = db()?;
    let mut name = slug.to_owned();
    let mut items = Vec::new();
    {
        let mut q = d.prepare(
            "SELECT e.name, w.doc
             FROM story_entities e
             JOIN wire w ON w.id = e.item_id
             WHERE e.slug = ?1
             ORDER BY w.at DESC
             LIMIT ?2",
        )?;
        let rows = q.query_map(params![slug, limit as i64], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        })?;
        for row in rows {
            let (ename, raw) = row?;
            if name == slug {
                name = ename;
            }
            if let Ok(item) = serde_json::from_str::<pulse::Item>(&raw) {
                items.push(item);
            }
        }
    }
    // Co-occurring entities across the same items
    let mut co_counts: HashMap<String, (String, usize)> = HashMap::new();
    if !items.is_empty() {
        let mut q = d.prepare(
            "SELECT e2.slug, MIN(e2.name), COUNT(DISTINCT e2.item_id) AS cnt
             FROM story_entities e1
             JOIN story_entities e2 ON e1.item_id = e2.item_id AND e2.slug != e1.slug
             WHERE e1.slug = ?1
             GROUP BY e2.slug
             ORDER BY cnt DESC
             LIMIT 10",
        )?;
        for row in q.query_map([slug], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, i64>(2)?.max(0) as usize,
            ))
        })? {
            let (s, n, c) = row?;
            co_counts.insert(s, (n, c));
        }
    }
    let mut co: Vec<EntityStat> = co_counts
        .into_iter()
        .map(|(slug, (name, count))| EntityStat { slug, name, count })
        .collect();
    co.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.name.cmp(&b.name)));
    Ok((name, items, co))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_configured_cves_tickers_and_proper_names() {
        let mut cfg = BTreeMap::new();
        cfg.insert("Anthropic".into(), vec!["claude".into()]);
        let found = extract(
            "Federal Reserve warns on $NVDA exposure after CVE-2026-12345 in Claude stack",
            "Details about Federal Reserve memo.",
            &cfg,
        );
        let slugs: Vec<_> = found.iter().map(|e| e.slug.as_str()).collect();
        assert!(slugs.contains(&"anthropic"));
        assert!(slugs.contains(&"cve-2026-12345"));
        assert!(slugs.contains(&"nvda"));
        assert!(slugs.contains(&"federal-reserve"));
    }
}
