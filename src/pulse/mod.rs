//! Пульс PORF: мониторинг инфополя в реальном времени, watcher'ы, сводки и заявки редакции.

mod brief;
mod collect;
mod wire;
use crate::prelude::*;
use chrono::{DateTime, NaiveDate};
use desk::{canonical, clean, client, load, load_conditional};
use reqwest::{Client, Url};
use rusqlite::OptionalExtension;
use scraper::{Html, Selector};
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

fn default_tier() -> u8 {
    2
}
fn default_embed_threshold() -> f32 {
    0.82
}

#[derive(Clone, Deserialize)]
#[serde(default)]
pub struct SourceMeta {
    /// Ранг источника: 1 (первоисточник / регулятор / флагман), 2 (обычный), 3 (агрегатор / шумный).
    #[serde(default = "default_tier")]
    pub tier: u8,
    /// Группа перспективы для Blindspot-анализа (например: "primary", "media", "community", "academic").
    pub group: String,
}
impl Default for SourceMeta {
    fn default() -> Self {
        Self {
            tier: 2,
            group: String::new(),
        }
    }
}

#[derive(Clone, Default, Deserialize)]
#[serde(default)]
pub struct Watcher {
    pub name: String,
    /// page_diff | json_api | command
    pub kind: String,
    pub url: String,
    /// CSS-селектор для page_diff (по умолчанию main, article, body).
    pub selector: String,
    /// Пути через точку для json_api.
    pub items_path: String,
    pub title_path: String,
    pub url_path: String,
    pub text_path: String,
    pub date_path: String,
    /// Команда для kind = "command" (возвращает JSONL {title, url, text, source?, kind?, at?}).
    pub command: String,
    pub args: Vec<String>,
    /// Тип события в Пульсе (по умолчанию "news").
    pub item_kind: String,
}

#[derive(Clone, Default, Deserialize)]
#[serde(default)]
pub struct EmbeddingsConfig {
    pub base_url: String,
    pub api_key: String,
    pub api_key_env: String,
    pub model: String,
    #[serde(default = "default_embed_threshold")]
    pub threshold: f32,
}
impl EmbeddingsConfig {
    pub fn api_key_resolved(&self) -> String {
        if !self.api_key_env.is_empty()
            && let Ok(v) = std::env::var(&self.api_key_env)
            && !v.trim().is_empty()
        {
            return v.trim().to_owned();
        }
        self.api_key.trim().to_owned()
    }
}

#[derive(Clone, Deserialize)]
pub struct Settings {
    pub interval_minutes: u32,
    pub brief_hours: u32,
    pub repos: Vec<String>,
    pub feeds: Vec<String>,
    pub topics: BTreeMap<String, Vec<String>>,
    pub papers: bool,
    #[serde(default)]
    pub hn: bool,
    #[serde(default)]
    pub lobsters: bool,
    /// Запрос к Hacker News: пусто — все заметные истории.
    #[serde(default)]
    pub hn_query: String,
    /// Теги Lobsters через запятую.
    #[serde(default = "lobsters_tags")]
    pub lobsters_tags: String,
    #[serde(default)]
    pub scout: scout::Settings,
    #[serde(default)]
    pub signals: signals::Settings,
    /// Переопределение заголовков разделов еженедельного дайджеста (`news`, `science`, `repos`, `finds`).
    #[serde(default)]
    pub weekly_titles: BTreeMap<String, String>,
    /// Подключаемые наблюдатели: diff страниц, JSON API и локальные команды-мосты.
    #[serde(default)]
    pub watchers: Vec<Watcher>,
    /// Метаданные источников (tier 1..3 и group для Blindspot-анализа).
    #[serde(default)]
    pub source_meta: BTreeMap<String, SourceMeta>,
    /// Канонические сущности и их алиасы для графа `/entity/{slug}`.
    #[serde(default)]
    pub entities: BTreeMap<String, Vec<String>>,
    /// Списки мгновенного реагирования: имя -> ключевые слова/паттерны.
    #[serde(default)]
    pub watchlists: BTreeMap<String, Vec<String>>,
    /// Опциональные эмбеддинги (OpenAI-совместимый `/embeddings`) для семантической и кросс-языковой кластеризации.
    #[serde(default)]
    pub embeddings: Option<EmbeddingsConfig>,
    /// URL внешнего монитора Seismograph (Situation Deck, например `http://127.0.0.1:7520`).
    #[serde(default)]
    pub seismograph_url: String,
}
#[derive(Clone, Serialize, Deserialize)]
pub struct Item {
    pub id: String,
    pub url: String,
    pub source: String,
    pub title: String,
    pub text: String,
    pub at: i64,
    pub kind: String,
}
pub(crate) fn store() -> Result<crate::store::PooledConn> {
    db()
}
pub fn now() -> i64 {
    Local::now().timestamp()
}
/// Обход источников и проверка сигналов по свежей ленте.
pub fn period(date: &str) -> Result<(i64, i64)> {
    let d = NaiveDate::parse_from_str(date, "%F")?;
    let midnight = |d: NaiveDate| {
        d.and_hms_opt(0, 0, 0)
            .unwrap()
            .and_local_timezone(Local)
            .earliest()
            .map(|t| t.timestamp())
            .context("Неверная дата")
    };
    Ok((
        midnight(d - chrono::Days::new(6))?,
        midnight(d + chrono::Days::new(1))?,
    ))
}

pub use brief::{Snapshot, Week, assign, brief, datetime, edition, latest, weekly};
use collect::lobsters_tags;
pub use collect::{Line, collect, lineup, monitor, read, release_feed, scan, sweep};
pub use wire::{
    count_since, delete_note, get_item, ingest_and_like, items, like, likes, post_note, tags,
    unique,
};

#[cfg(test)]
mod tests {
    use super::brief::{Pitch, valid_pitch};
    use super::collect::{page_diff_extract, parse_json_api};
    use super::*;
    fn sample(id: &str, title: &str) -> Item {
        Item {
            id: id.into(),
            url: format!("https://{id}.test"),
            at: 1,
            source: "one".into(),
            kind: "news".into(),
            title: title.into(),
            text: String::new(),
        }
    }
    #[test]
    fn duplicate_titles_and_urls() {
        let a = sample("x", "Memory techniques for coding agents");
        let b = sample("y", "Coding agents: memory techniques");
        let c = sample("z", "GPU inference");
        assert_eq!(unique(vec![a.clone(), a, b, c]).len(), 2)
    }
    #[test]
    fn json_api_and_page_diff_extract_cleanly() -> Result<()> {
        let w = Watcher {
            name: "Releases API".into(),
            kind: "json_api".into(),
            url: "https://api.example.org/v1/feed".into(),
            items_path: "data.entries".into(),
            title_path: "headline".into(),
            url_path: "link".into(),
            text_path: "body".into(),
            ..Default::default()
        };
        let raw = br#"{"data":{"entries":[{"headline":"New Treaty Signed","link":"https://example.org/t1","body":"<p>Details here</p>"}]}}"#;
        let items = parse_json_api(raw, &w)?;
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].title, "New Treaty Signed");
        assert_eq!(items[0].text, "Details here");

        let html =
            b"<html><body><nav>Menu</nav><main><p>Rate held at 4.5%</p></main></body></html>";
        let diff_txt = page_diff_extract(html, "main");
        assert_eq!(diff_txt, "Rate held at 4.5%");
        Ok(())
    }
    #[test]
    fn refuse_unrelated_ids_and_single_source() {
        let a = sample("a", "One");
        let mut b = sample("b", "Two");
        let mut pitch = Pitch {
            topic: "x".into(),
            angle: "y".into(),
            liked: vec!["a".into()],
            support: vec!["b".into()],
        };
        let liked = [a];
        assert!(valid_pitch(&pitch, &liked, &[b.clone()]).is_err());
        b.source = "two".into();
        assert!(valid_pitch(&pitch, &liked, &[b.clone()]).is_ok());
        pitch.liked = vec!["other".into()];
        assert!(valid_pitch(&pitch, &liked, &[b]).is_err())
    }
}
