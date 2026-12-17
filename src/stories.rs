//! Сюжеты Пульса: записи разных источников об одном событии собираются в сюжет
//! с числом независимых источников и весом.
use super::*;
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
}
impl Story {
    pub fn lead(&self) -> &Item {
        &self.items[0]
    }
}
const STOP: &str = " the and for from with how new are this that using into can you your our has have was will what why when not but its via about more than all one two get got now out use used over just их для что это как или при над под без его она они был была были уже ещё еще так там тут где кто чем том тем эти этот эта также после перед между через новый новая новое ";
fn tokens(title: &str) -> HashSet<String> {
    title
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.chars().count() > 2 && !STOP.contains(&format!(" {w} ")))
        .map(|w| cut(w, 6))
        .collect()
}
/// Заголовки об одном событии: общих корней не меньше трёх и не меньше 60% короткого заголовка.
fn same(a: &HashSet<String>, b: &HashSet<String>) -> bool {
    let shared = a.intersection(b).count();
    shared >= 3 && shared * 10 >= 6 * a.len().min(b.len())
}
const WINDOW: i64 = 72 * 3600;
fn store() -> Result<Connection> {
    let d = db()?;
    d.execute_batch(
        "CREATE TABLE IF NOT EXISTS event_links(item TEXT PRIMARY KEY, event TEXT NOT NULL)",
    )?;
    Ok(d)
}
/// Запоминает группы записей, которые редактор сводки счёл одним событием.
pub fn remember(groups: &[Vec<String>]) -> Result<()> {
    let d = store()?;
    for g in groups.iter().filter(|g| g.len() > 1) {
        // Группа получает уже известную метку любой своей записи, чтобы события
        // разных сводок срастались.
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
    let links = store()?
        .prepare("SELECT item,event FROM event_links")?
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<rusqlite::Result<_>>()?;
    Ok(cluster(pulse::items(from, now + 1)?, p, now, &links))
}
/// Запись входит в сюжет, если ведёт на тот же адрес или редактор связал её с одной из его
/// записей, а иначе — по общим корням заголовка в пределах трёх суток.
pub fn cluster(
    mut items: Vec<Item>,
    p: &pulse::Settings,
    now: i64,
    links: &HashMap<String, String>,
) -> Vec<Story> {
    items.sort_by_key(|i| i.at);
    let mut groups: Vec<(HashSet<String>, Vec<Item>)> = vec![];
    for i in items {
        let words = tokens(&i.title);
        let home = groups.iter_mut().rev().find(|(seen, group)| {
            let head = &group[0];
            let near = i.at - group[group.len() - 1].at < WINDOW;
            let linked = group.iter().any(|g| g.url == i.url)
                || links
                    .get(&i.id)
                    .is_some_and(|event| group.iter().any(|g| links.get(&g.id) == Some(event)));
            if linked {
                true
            } else if i.kind == "release" || head.kind == "release" {
                near && i.kind == head.kind && i.source == head.source
            } else {
                near && same(seen, &words)
            }
        });
        match home {
            Some((_, group)) => group.push(i),
            None => groups.push((words, vec![i])),
        }
    }
    let mut stories: Vec<Story> = groups
        .into_iter()
        .map(|(_, items)| {
            let sources = items
                .iter()
                .map(|i| i.source.as_str())
                .collect::<HashSet<_>>()
                .len();
            let last = items[items.len() - 1].at;
            let mut topics: Vec<String> = items
                .iter()
                .flat_map(|i| pulse::tags(i, p))
                .map(str::to_owned)
                .collect();
            topics.sort();
            topics.dedup();
            let age_days = (now - last).max(0) as f64 / 86400.0;
            let on_topic = if topics.is_empty() { 1.0 } else { 1.5 };
            Story {
                key: items[0].id.clone(),
                score: (sources as f64).powf(1.5) * on_topic * 0.5f64.powf(age_days),
                sources,
                last,
                topics,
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
        toml::from_str("interval_minutes=15\nbrief_hours=6\nrepos=[]\nfeeds=[]\npapers=false\n[topics]\n\"Модели\"=[\"astra\"]").unwrap()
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
}
