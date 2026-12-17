//! Двусторонний Telegram Bot (публикация сводок/выпусков и приём ссылок/тем от редакции).

use crate::{Config, cut, digest, net, pulse};
use anyhow::{Result, ensure};
use chrono::Local;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TelegramConfig {
    /// Env var name holding the Bot API token (e.g. `"PORF_TELEGRAM_TOKEN"`) or raw token.
    #[serde(default)]
    pub bot_token: String,
    #[serde(default)]
    pub bot_token_env: String,
    #[serde(default)]
    pub chat_id: String,
}

impl TelegramConfig {
    pub fn token(&self) -> Option<String> {
        if !self.bot_token_env.is_empty()
            && let Ok(v) = std::env::var(&self.bot_token_env)
            && !v.trim().is_empty()
        {
            return Some(v.trim().to_owned());
        }
        if !self.bot_token.trim().is_empty() {
            return Some(self.bot_token.trim().to_owned());
        }
        None
    }
}

pub async fn telegram_send(c: &Config, text: &str) -> Result<()> {
    let Some(tg) = &c.telegram else {
        return Ok(());
    };
    let Some(token) = tg.token() else {
        return Ok(());
    };
    if tg.chat_id.trim().is_empty() {
        return Ok(());
    }
    let url = format!("https://api.telegram.org/bot{token}/sendMessage");
    let cl = net::client()?;
    let resp = cl
        .post(&url)
        .json(&json!({
            "chat_id": tg.chat_id,
            "text": cut(&text.lines().map(crate::i18n::say).collect::<Vec<_>>().join("\n"), 3900),
            "disable_web_page_preview": false
        }))
        .send()
        .await?;
    ensure!(
        resp.status().is_success(),
        "Telegram error: {}",
        resp.status()
    );
    Ok(())
}

/// Polls incoming Telegram messages from the configured `chat_id`.
/// Any forwarded HTTPS URL is automatically added to Pulse + Liked queue for the next issue;
/// `/research <topic>` triggers an autonomous DarkFactory investigation in the background!
pub async fn telegram_poll(c: &Config) -> Result<usize> {
    let Some(tg) = &c.telegram else {
        return Ok(0);
    };
    let Some(token) = tg.token() else {
        return Ok(0);
    };
    if tg.chat_id.trim().is_empty() {
        return Ok(0);
    }
    let offset_file = Path::new("var/telegram.offset");
    let offset: i64 = fs::read_to_string(offset_file)
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0);
    let url = format!(
        "https://api.telegram.org/bot{token}/getUpdates?timeout=0&offset={}",
        offset + 1
    );
    let cl = net::client()?;
    let v: Value = cl.get(&url).send().await?.json().await?;
    let mut handled = 0usize;
    let mut max_id = offset;
    if let Some(arr) = v["result"].as_array() {
        for upd in arr {
            let uid = upd["update_id"].as_i64().unwrap_or(0);
            if uid > max_id {
                max_id = uid;
            }
            let msg = &upd["message"];
            let cid = msg["chat"]["id"].to_string();
            if cid != tg.chat_id {
                continue;
            }
            let text = msg["text"]
                .as_str()
                .or_else(|| msg["caption"].as_str())
                .unwrap_or_default()
                .trim();
            if text.is_empty() {
                continue;
            }
            if let Some(topic) = text.strip_prefix("/research ") {
                let topic = topic.trim().to_owned();
                if !topic.is_empty() {
                    let _ = telegram_send(
                        c,
                        &format!("Заявка на материал отправлена агентам через webhook: {topic}"),
                    )
                    .await;
                    crate::cms::fire_webhook_event(
                        "investigation.requested",
                        serde_json::json!({
                            "topic": topic,
                            "urls": "",
                            "section": crate::profile::get().special_section,
                            "source": "telegram",
                        }),
                    );
                    handled += 1;
                }
                continue;
            }
            // Extract any HTTPS URLs and queue them as Pulse likes!
            for word in text.split_whitespace() {
                if word.starts_with("https://")
                    && let Ok(clean_url) = crate::net::canonical(word)
                {
                    let id = digest(&clean_url);
                    let item = pulse::Item {
                        id: id.clone(),
                        kind: "news".into(),
                        source: "Telegram".into(),
                        title: cut(text, 140),
                        url: clean_url,
                        at: Local::now().timestamp(),
                        text: text.to_owned(),
                    };
                    if pulse::ingest_and_like(&item).is_ok() {
                        handled += 1;
                        let _ = telegram_send(c, "Принято в очередь заявок Пульса ♥").await;
                    }
                }
            }
        }
    }
    if max_id > offset {
        let _ = fs::write(offset_file, max_id.to_string());
    }
    Ok(handled)
}
