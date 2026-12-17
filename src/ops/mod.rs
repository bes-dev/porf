//! Операционный слой PORF: квоты, алерты, резервные копии SQLite, S3/R2 SigV4 и планировщик.

mod backup;
mod s3;
mod scheduler;

pub use backup::*;
pub use s3::*;
pub use scheduler::*;

use crate::prelude::*;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

pub async fn notify_channels(c: &Config, title: &str, detail: &str, url: &str, priority: &str) {
    let text = if url.is_empty() {
        format!("{NAME} · {title}\n{detail}")
    } else {
        format!("{NAME} · {title}\n{detail}\n{url}")
    };
    let _ = delivery::telegram_send(c, &text).await;
    let webhook = c.alerts.webhook_url.trim();
    if !webhook.is_empty()
        && let Ok(cl) = net::client()
    {
        let _ = cl
            .post(webhook)
            .json(&json!({
                "service": NAME.to_string(),
                "title": title,
                "detail": detail,
                "url": url,
                "priority": priority,
                "text": text,
                "stamp": Local::now().timestamp()
            }))
            .send()
            .await;
    }
    let ntfy = c.alerts.ntfy_url.trim();
    if !ntfy.is_empty()
        && let Ok(cl) = net::client()
    {
        let ntfy_prio = match priority {
            "critical" => "urgent",
            "high" => "high",
            _ => "default",
        };
        let mut req = cl
            .post(ntfy)
            .header("Title", format!("{NAME}: {title}"))
            .header("Priority", ntfy_prio)
            .body(detail.to_owned());
        if !url.is_empty() {
            req = req.header("Click", url);
        }
        let _ = req.send().await;
    }
}

pub async fn alert(c: &Config, key: &str, title: &str, detail: &str) {
    static SENT: OnceLock<Mutex<std::collections::HashMap<String, i64>>> = OnceLock::new();
    let now = Local::now().timestamp();
    {
        let mut map = SENT
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if map.get(key).is_some_and(|&t| now - t < 3600) {
            return;
        }
        map.insert(key.to_owned(), now);
    }
    warn!("alert", "{title}: {detail}");
    notify_channels(c, &format!("⚠ {title}"), detail, "", "high").await;
}

pub fn event(kind: &str, note: &str) -> Result<()> {
    info!(kind, "{note}");
    let d = db()?;
    d.execute(
        "INSERT INTO events(stamp,kind,note) VALUES(unixepoch(),?,?)",
        params![kind, cut(note, 300)],
    )?;
    d.execute(
        "DELETE FROM events WHERE seq<=(SELECT max(seq)-500 FROM events)",
        [],
    )?;
    Ok(())
}
pub fn paused() -> bool {
    Path::new("var/paused").exists()
}
pub fn toggle_pause(pause: bool) -> Result<()> {
    if pause {
        fs::write("var/paused", [])?;
    } else if paused() {
        fs::remove_file("var/paused")?;
    }
    event(
        "control",
        if pause {
            "Расписание приостановлено"
        } else {
            "Расписание включено"
        },
    )
}
