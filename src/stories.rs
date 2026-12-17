//! Сюжеты Пульса: записи разных источников об одном событии собираются в сюжет
//! с числом независимых источников и весом.
use super::*;
use pulse::Item;
use std::collections::HashSet;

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
pub fn cluster(mut items: Vec<Item>, p: &pulse::Settings, now: i64) -> Vec<Story> {
    items.sort_by_key(|i| i.at);
    let mut groups: Vec<(HashSet<String>, Vec<Item>)> = vec![];
    for i in items {
        let words = tokens(&i.title);
        let home = groups.iter_mut().rev().find(|(seen, group)| {
            let head = &group[0];
            let near = i.at - group[group.len() - 1].at < WINDOW;
            if i.kind == "release" || head.kind == "release" {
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
        let found = cluster(
            vec![
                item(
                    "a",
                    "one",
                    "news",
                    "OpenAI releases GPT Astra model for developers",
                    10 * h,
                ),
                item(
                    "b",
                    "two",
                    "news",
                    "GPT Astra model released by OpenAI today",
                    12 * h,
                ),
                item(
                    "c",
                    "three",
                    "news",
                    "Developers get OpenAI GPT Astra model",
                    20 * h,
                ),
                item(
                    "d",
                    "one",
                    "news",
                    "Linux kernel privilege escalation disclosed",
                    21 * h,
                ),
                item("e", "repo", "release", "repo · v1.2", 5 * h),
                item("f", "repo", "release", "repo · v1.3", 30 * h),
                item(
                    "g",
                    "one",
                    "news",
                    "OpenAI releases GPT Astra model for developers",
                    400 * h,
                ),
            ],
            &settings(),
            401 * h,
        );
        let astra = found.iter().find(|s| s.key == "a").unwrap();
        assert_eq!((astra.sources, astra.items.len()), (3, 3));
        assert_eq!(astra.topics, ["Модели"]);
        assert_eq!(found.iter().find(|s| s.key == "e").unwrap().items.len(), 2);
        assert_eq!(found.len(), 4, "поздний повтор за окном — отдельный сюжет");
        assert_eq!(found[0].key, "g");
    }
}
