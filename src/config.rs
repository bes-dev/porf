//! Загрузка, валидация и кэширование конфигурации издания (`magazine.toml`).

use crate::{delivery, linter, ops, profile, pulse, topics};
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::{
    fs,
    path::PathBuf,
    sync::{Mutex, OnceLock},
    time::SystemTime,
};

fn default_retention() -> usize {
    7
}
fn default_articles() -> usize {
    4
}
fn default_weekday() -> u32 {
    7
}
fn default_hour() -> u32 {
    8
}
pub(crate) fn default_bind() -> String {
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
    /// Запретить изменение OS-команд (roles.*.command / watchers kind="command") через веб-форму /desk/config.
    /// По умолчанию включено автоматически при `public = true`.
    #[serde(default)]
    pub lock_exec_config: Option<bool>,
}

impl ServerConfig {
    pub fn is_exec_config_locked(&self) -> bool {
        self.lock_exec_config.unwrap_or(self.public)
    }
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind: default_bind(),
            token: String::new(),
            public: false,
            public_url: String::new(),
            lock_exec_config: None,
        }
    }
}

#[derive(Clone, Default, Deserialize, serde::Serialize)]
#[serde(default)]
pub struct AlertsConfig {
    #[serde(default)]
    pub webhook_url: String,
    #[serde(default)]
    pub ntfy_url: String,
}

fn default_signal_threshold() -> f64 {
    6.5
}
fn default_deep_threshold() -> f64 {
    8.0
}
fn default_breaking_threshold() -> f64 {
    8.5
}

/// Доменная хартия специализированного микро-СМИ (`[domain]` в `magazine.toml`).
/// Определяет узкую нишу, границы отсечения шума и пороги маршрутизации для Seismograph и Millwright.
#[derive(Clone, Deserialize, serde::Serialize)]
#[serde(default)]
pub struct DomainCharter {
    pub niche: String,
    pub audience: String,
    pub out_of_scope: Vec<String>,
    pub tracked_entities: Vec<String>,
    pub primary_sources: Vec<String>,
    #[serde(default = "default_signal_threshold")]
    pub signal_threshold: f64,
    #[serde(default = "default_deep_threshold")]
    pub deep_threshold: f64,
    #[serde(default = "default_breaking_threshold")]
    pub breaking_threshold: f64,
}

impl Default for DomainCharter {
    fn default() -> Self {
        Self {
            niche: String::new(),
            audience: String::new(),
            out_of_scope: Vec::new(),
            tracked_entities: Vec::new(),
            primary_sources: Vec::new(),
            signal_threshold: default_signal_threshold(),
            deep_threshold: default_deep_threshold(),
            breaking_threshold: default_breaking_threshold(),
        }
    }
}

#[derive(Clone, Deserialize)]
pub(crate) struct Config {
    #[serde(default)]
    pub publication: profile::Publication,
    #[serde(default)]
    pub domain: DomainCharter,
    #[serde(default)]
    pub section_rules: std::collections::BTreeMap<String, profile::SectionRule>,
    #[serde(default)]
    pub server: ServerConfig,
    #[serde(default)]
    pub telegram: Option<delivery::TelegramConfig>,
    #[serde(default)]
    pub email: Option<delivery::EmailConfig>,
    #[serde(default)]
    pub backup_s3: Option<ops::S3BackupConfig>,
    #[serde(default)]
    pub alerts: AlertsConfig,
    #[serde(default)]
    pub lint: linter::LintConfig,
    #[serde(default)]
    pub pulse: Option<pulse::Settings>,
    #[serde(default)]
    pub section_keywords: std::collections::BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub topics: Vec<topics::Topic>,
    #[serde(default = "default_retention")]
    pub backup_days: usize,
    #[serde(default)]
    pub authors: std::collections::BTreeMap<String, String>,
    #[serde(default)]
    pub sections: Vec<String>,
    #[serde(default)]
    pub interests: String,
    #[serde(default)]
    pub voice: String,
    #[serde(default = "default_articles")]
    pub articles: usize,
    #[serde(default)]
    pub feeds: Vec<String>,
    #[serde(default = "default_weekday")]
    pub weekday: u32,
    #[serde(default = "default_hour")]
    pub hour: u32,
}

/// Разбирает и подробно проверяет текст `magazine.toml`.
pub(crate) fn parse(raw: &str) -> Result<Config> {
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
            (1..=1440).contains(&p.interval_minutes),
            "pulse.interval_minutes должен быть от 1 до 1440"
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
    Ok(c)
}

fn config_cache() -> &'static Mutex<Option<(PathBuf, SystemTime, Config)>> {
    static CACHE: OnceLock<Mutex<Option<(PathBuf, SystemTime, Config)>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(None))
}

pub(crate) fn invalidate_config_cache() {
    if let Ok(mut guard) = config_cache().lock() {
        *guard = None;
    }
}

pub(crate) fn config() -> Result<Config> {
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
