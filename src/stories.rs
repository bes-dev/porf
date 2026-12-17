//! Сюжеты Пульса: гибридная кластеризация (URL + LLM-связи + инвертированный индекс токенов
//! + опциональные эмбеддинги), ранги источников, Blindspot-анализ и сущности.
use crate::prelude::*;
use pulse::Item;
use std::collections::{HashMap, HashSet};

#[derive(Serialize)]
pub struct Story {
    /// Идентификатор самой ранней записи: не меняется, когда сюжет подхватывают другие.
    pub key: String,
    /// Записи от ранней к поздней; первая — кто сообщил первым.
    pub items: Vec<Item>,
    pub sources: usize,
    pub last: i64,
    pub topics: Vec<String>,
    pub score: f64,
    /// Суммарный вес уникальных источников с учётом `[pulse.source_meta]` (tier 1..3).
    pub tier_weight: f64,
    /// Blindspot: сюжет широко покрыт только одной группой источников (например, "Только primary").
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blindspot: Option<String>,
    /// Ключевые сущности сюжета.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub entities: Vec<entities::EntityMention>,
}
impl Story {
    pub fn lead(&self) -> &Item {
        &self.items[0]
    }
}
const STOP: &str = " the and for from with how new are this that using into can you your our has have was will what why when not but its via about more than all one two get got now out use used over just их для что это как или при над под без его она они был была были уже ещё еще так там тут где кто чем том тем эти этот эта также после перед между через новый новая новое ";
pub(crate) fn tokens(title: &str) -> HashSet<String> {
    title
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.chars().count() > 2 && !STOP.contains(&format!(" {w} ")))
        .map(|w| cut(w, 6))
        .collect()
}
/// Заголовки об одном событии: общих корней не меньше трёх и не меньше 60% короткого заголовка.
fn same(a: &HashSet<String>, b: &HashSet<String>) -> bool {
    if a.is_empty() || b.is_empty() {
        return false;
    }
    let shared = a.intersection(b).count();
    shared >= 3 && shared * 10 >= 6 * a.len().min(b.len())
}
fn cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let (mut dot, mut na, mut nb) = (0.0f32, 0.0f32, 0.0f32);
    for (x, y) in a.iter().zip(b) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom <= 1e-6 { 0.0 } else { dot / denom }
}
fn decode_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}
fn load_embeddings(ids: &[String]) -> HashMap<String, Vec<f32>> {
    if ids.is_empty() {
        return HashMap::new();
    }
    let Ok(d) = db() else {
        return HashMap::new();
    };
    let Ok(mut q) = d.prepare("SELECT id, vec FROM item_embeddings") else {
        return HashMap::new();
    };
    let wanted: HashSet<&str> = ids.iter().map(String::as_str).collect();
    let mut map = HashMap::new();
    if let Ok(rows) = q.query_map([], |r| {
        Ok((r.get::<_, String>(0)?, r.get::<_, Vec<u8>>(1)?))
    }) {
        for row in rows.flatten() {
            if wanted.contains(row.0.as_str()) {
                let v = decode_vec(&row.1);
                if !v.is_empty() {
                    map.insert(row.0, v);
                }
            }
        }
    }
    map
}
fn source_meta_for<'a>(
    source: &str,
    meta: &'a std::collections::BTreeMap<String, pulse::SourceMeta>,
) -> Option<&'a pulse::SourceMeta> {
    if let Some(m) = meta.get(source) {
        return Some(m);
    }
    let lower = source.to_lowercase();
    meta.iter()
        .find(|(k, _)| {
            let kl = k.to_lowercase();
            lower == kl || lower.ends_with(&format!(".{kl}")) || lower.contains(&kl)
        })
        .map(|(_, v)| v)
}
const WINDOW: i64 = 72 * 3600;
/// Запоминает группы записей, которые редактор сводки счёл одним событием.
pub fn remember(groups: &[Vec<String>]) -> Result<()> {
    let d = db()?;
    for g in groups.iter().filter(|g| g.len() > 1) {
        let event: String = g
            .iter()
            .find_map(|id| {
                d.query_row("SELECT event FROM event_links WHERE item=?", [id], |r| {
                    r.get(0)
                })
                .ok()
            })
            .unwrap_or_else(|| g[0].clone());
        for id in g {
            d.execute(
                "INSERT OR REPLACE INTO event_links VALUES(?,?)",
                [id, &event],
            )?;
        }
    }
    Ok(())
}
/// Сюжеты по записям Пульса с `from` до `now`.
pub fn recent(p: &pulse::Settings, from: i64, now: i64) -> Result<Vec<Story>> {
    let links = db()?
        .prepare("SELECT item,event FROM event_links")?
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<rusqlite::Result<_>>()?;
    let raw = pulse::items(from, now + 1)?;
    let embeddings = if p.embeddings.is_some() {
        let ids: Vec<String> = raw.iter().map(|i| i.id.clone()).collect();
        load_embeddings(&ids)
    } else {
        HashMap::new()
    };
    Ok(cluster_with_embeddings(raw, p, now, &links, &embeddings))
}
/// Кластеризация без эмбеддингов (удобно для детерминированных вызовов и тестов).
#[cfg(test)]
pub fn cluster(
    items: Vec<Item>,
    p: &pulse::Settings,
    now: i64,
    links: &HashMap<String, String>,
) -> Vec<Story> {
    cluster_with_embeddings(items, p, now, links, &HashMap::new())
}

struct ClusterBuf {
    token_sets: Vec<HashSet<String>>,
    items: Vec<Item>,
    rep_vec: Option<Vec<f32>>,
}

/// Гибридная кластеризация: URL/LLM-связи -> инвертированный индекс токенов -> косинус эмбеддингов.
pub fn cluster_with_embeddings(
    mut items: Vec<Item>,
    p: &pulse::Settings,
    now: i64,
    links: &HashMap<String, String>,
    embeddings: &HashMap<String, Vec<f32>>,
) -> Vec<Story> {
    items.sort_by_key(|i| i.at);
    let threshold = p
        .embeddings
        .as_ref()
        .map_or(0.82f32, |e| e.threshold.clamp(0.5, 0.99));

    let mut groups: Vec<ClusterBuf> = Vec::new();
    let mut url_index: HashMap<String, usize> = HashMap::new();
    let mut event_index: HashMap<String, usize> = HashMap::new();
    let mut release_index: HashMap<String, usize> = HashMap::new();
    let mut token_index: HashMap<String, Vec<usize>> = HashMap::new();

    for i in items {
        let words = tokens(&i.title);
        let item_vec = embeddings.get(&i.id);
        let mut target: Option<usize> = None;

        // 1. Exact URL or LLM event_links match
        if !i.url.is_empty()
            && let Some(&gidx) = url_index.get(&i.url)
        {
            target = Some(gidx);
        }
        if target.is_none()
            && let Some(ev) = links.get(&i.id)
            && let Some(&gidx) = event_index.get(ev)
        {
            target = Some(gidx);
        }

        // 2. Releases group by repo within WINDOW
        if target.is_none() && i.kind == "release" {
            if let Some(&gidx) = release_index.get(&i.source) {
                let last_at = groups[gidx].items.last().map_or(0, |x| x.at);
                if i.at - last_at < WINDOW {
                    target = Some(gidx);
                }
            }
        } else if target.is_none() {
            // 3. Inverted-index candidate lookup for lexical similarity
            let mut candidates: HashMap<usize, usize> = HashMap::new();
            for w in &words {
                if let Some(list) = token_index.get(w) {
                    for &gidx in list.iter().rev().take(24) {
                        *candidates.entry(gidx).or_default() += 1;
                    }
                }
            }
            let mut best_cand: Option<(usize, usize)> = None;
            for (gidx, hits) in candidates {
                if hits < 3 {
                    continue;
                }
                let g = &groups[gidx];
                if g.items[0].kind == "release" {
                    continue;
                }
                let last_at = g.items.last().map_or(0, |x| x.at);
                if i.at - last_at >= WINDOW {
                    continue;
                }
                if g.token_sets.iter().any(|ts| same(ts, &words))
                    && best_cand.is_none_or(|(_, bh)| hits > bh)
                {
                    best_cand = Some((gidx, hits));
                }
            }
            if let Some((gidx, _)) = best_cand {
                target = Some(gidx);
            }

            // 4. Semantic cosine similarity over embeddings (handles paraphrases & RU+EN)
            if target.is_none()
                && let Some(v) = item_vec
            {
                let mut best_sim = threshold;
                for (gidx, g) in groups.iter().enumerate().rev().take(180) {
                    if g.items[0].kind == "release" {
                        continue;
                    }
                    let last_at = g.items.last().map_or(0, |x| x.at);
                    if i.at - last_at >= WINDOW {
                        continue;
                    }
                    if let Some(gv) = &g.rep_vec {
                        let sim = cosine(v, gv);
                        if sim >= best_sim {
                            best_sim = sim;
                            target = Some(gidx);
                        }
                    }
                }
            }
        }

        let gidx = match target {
            Some(idx) => {
                let g = &mut groups[idx];
                if g.token_sets.len() < 6 {
                    g.token_sets.push(words.clone());
                }
                if g.rep_vec.is_none() {
                    g.rep_vec = item_vec.cloned();
                }
                g.items.push(i.clone());
                idx
            }
            None => {
                let idx = groups.len();
                groups.push(ClusterBuf {
                    token_sets: vec![words.clone()],
                    items: vec![i.clone()],
                    rep_vec: item_vec.cloned(),
                });
                idx
            }
        };

        if !i.url.is_empty() {
            url_index.insert(i.url.clone(), gidx);
        }
        if let Some(ev) = links.get(&i.id) {
            event_index.insert(ev.clone(), gidx);
        }
        if i.kind == "release" {
            release_index.insert(i.source.clone(), gidx);
        } else {
            for w in words {
                let entry = token_index.entry(w).or_default();
                if entry.last().copied() != Some(gidx) {
                    entry.push(gidx);
                }
            }
        }
    }

    let configured_groups: HashSet<&str> = p
        .source_meta
        .values()
        .map(|m| m.group.trim())
        .filter(|g| !g.is_empty())
        .collect();

    let mut stories: Vec<Story> = groups
        .into_iter()
        .map(|g| {
            let items = g.items;
            let unique_sources: HashSet<&str> = items.iter().map(|i| i.source.as_str()).collect();
            let sources = unique_sources.len();
            let mut tier_weight = 0.0f64;
            let mut story_groups: HashSet<&str> = HashSet::new();
            for src in &unique_sources {
                let (tier, grp) = source_meta_for(src, &p.source_meta)
                    .map_or((2u8, ""), |m| (m.tier, m.group.trim()));
                tier_weight += match tier {
                    1 => 2.0,
                    3 => 0.6,
                    _ => 1.0,
                };
                if !grp.is_empty() {
                    story_groups.insert(grp);
                }
            }
            let blindspot =
                if sources >= 2 && configured_groups.len() >= 2 && story_groups.len() == 1 {
                    story_groups.iter().next().map(|g| format!("Только {g}"))
                } else {
                    None
                };

            let last = items[items.len() - 1].at;
            let mut topics: Vec<String> = items
                .iter()
                .flat_map(|i| pulse::tags(i, p))
                .map(str::to_owned)
                .collect();
            topics.sort();
            topics.dedup();

            let mut ent_seen = HashSet::new();
            let mut ent_list = Vec::new();
            for item in &items {
                for e in entities::extract(&item.title, &item.text, &p.entities) {
                    if ent_seen.insert(e.slug.clone()) {
                        ent_list.push(e);
                    }
                }
            }
            ent_list.truncate(6);

            let age_days = (now - last).max(0) as f64 / 86400.0;
            let on_topic = if topics.is_empty() { 1.0 } else { 1.5 };
            Story {
                key: items[0].id.clone(),
                score: tier_weight.powf(1.35) * on_topic * 0.5f64.powf(age_days),
                sources,
                last,
                topics,
                tier_weight,
                blindspot,
                entities: ent_list,
                items,
            }
        })
        .collect();
    stories.sort_by_key(|s| std::cmp::Reverse(s.last));
    stories
}

#[cfg(test)]
mod tests {
    use super::*;
    fn item(id: &str, source: &str, kind: &str, title: &str, at: i64) -> Item {
        Item {
            id: id.into(),
            url: format!("https://{id}.test"),
            source: source.into(),
            title: title.into(),
            text: String::new(),
            at,
            kind: kind.into(),
        }
    }
    fn settings() -> pulse::Settings {
        toml::from_str(
            r#"
interval_minutes = 15
brief_hours = 6
repos = []
feeds = []
papers = false

[topics]
"Модели" = ["astra"]

[source_meta."fed.gov"]
tier = 1
group = "primary"

[source_meta."ecb.eu"]
tier = 1
group = "primary"

[source_meta."reuters.com"]
tier = 2
group = "media"
"#,
        )
        .unwrap()
    }
    #[test]
    fn one_event_from_three_sources_is_one_story() {
        let h = 3600;
        let raw = [
            (
                "a",
                "one",
                "news",
                "OpenAI releases GPT Astra model for developers",
                10,
            ),
            (
                "b",
                "two",
                "news",
                "GPT Astra model released by OpenAI today",
                12,
            ),
            (
                "c",
                "three",
                "news",
                "Developers get OpenAI GPT Astra model",
                20,
            ),
            (
                "d",
                "one",
                "news",
                "Linux kernel privilege escalation disclosed",
                21,
            ),
            (
                "x",
                "two",
                "news",
                "Kernel maintainers patch Dirty Wrap",
                22,
            ),
            ("e", "repo", "release", "repo · v1.2", 5),
            ("f", "repo", "release", "repo · v1.3", 30),
            (
                "g",
                "one",
                "news",
                "OpenAI releases GPT Astra model for developers",
                400,
            ),
        ];
        let links = [("d", "d"), ("x", "d")].map(|(a, b)| (a.to_owned(), b.to_owned()));
        let mut items: Vec<Item> = raw
            .iter()
            .map(|(id, s, k, t, at)| item(id, s, k, t, at * h))
            .collect();
        let mut hn = item(
            "hn",
            "Hacker News",
            "news",
            "Show HN: something else",
            23 * h,
        );
        hn.url = items[3].url.clone();
        items.push(hn);
        let found = cluster(items, &settings(), 401 * h, &links.into());
        let story = |key| found.iter().find(|s| s.key == key).unwrap();
        assert_eq!((story("a").sources, story("a").items.len()), (3, 3));
        assert_eq!(story("a").topics, ["Модели"]);
        assert_eq!(
            story("d").sources,
            3,
            "связанные редактором и ведущие на тот же адрес записи — один сюжет"
        );
        assert_eq!(story("e").items.len(), 2);
        assert_eq!(found.len(), 4, "поздний повтор за окном — отдельный сюжет");
        assert_eq!(found[0].key, "g");
    }

    #[test]
    fn embeddings_merge_cross_lingual_and_detect_blindspot() {
        let h = 3600;
        let p = settings();
        let items = vec![
            item(
                "ru1",
                "fed.gov",
                "news",
                "ФРС сохранила ставку без изменений",
                10 * h,
            ),
            item(
                "en1",
                "ecb.eu",
                "news",
                "Central bank holds benchmark interest rate steady",
                11 * h,
            ),
        ];
        let mut emb = HashMap::new();
        emb.insert("ru1".into(), vec![0.9, 0.4, 0.1]);
        emb.insert("en1".into(), vec![0.91, 0.39, 0.12]);
        let found = cluster_with_embeddings(items, &p, 12 * h, &HashMap::new(), &emb);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].sources, 2);
        assert_eq!(found[0].tier_weight, 4.0);
        assert_eq!(found[0].blindspot.as_deref(), Some("Только primary"));
    }
}
