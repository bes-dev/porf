//! Тонкий мост к внешнему монитору **Seismograph** и редакционная лента заявок (`wire` / `signals` / `likes`).
//!
//! Вся тяжёлая разведка источников, кросс-доменная кластеризация, Z-score/EWMA аномалии,
//! NER и Blindspot-анализ живут в отдельном сервисе **Seismograph** (`seismo`).
//! PORF принимает готовые сигналы по push-webhook (`POST /api/seismograph/signal`)
//! или опционально подтягивает их по pull (`pulse.seismograph_url`), а редактор отмечает
//! заявки (`likes`), публикует заметки (`wire`) и отправляет темы в конвейер **Millwright**.

use crate::prelude::*;
use chrono::DateTime;
use net::{canonical, clean};
use rusqlite::OptionalExtension;
use std::collections::{BTreeMap, HashSet};

fn default_interval() -> u32 {
    15
}

/// Конфигурация секции `[pulse]` в `magazine.toml`.
/// Неизвестные поля старых конфигов безопасно игнорируются ради обратной совместимости.
#[derive(Clone, Default, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Базовый URL внешнего монитора Seismograph (например `http://127.0.0.1:7520`).
    pub seismograph_url: String,
    /// Интервал синхронизации с Seismograph (в минутах).
    #[serde(default = "default_interval")]
    pub interval_minutes: u32,
    /// Тематические теги для фильтрации ленты в интерфейсе.
    pub topics: BTreeMap<String, Vec<String>>,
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

#[derive(Clone, Serialize, Deserialize)]
pub struct Signal {
    pub key: String,
    pub at: i64,
    pub kind: String,
    pub title: String,
    pub detail: String,
    pub url: String,
    pub severity: String,
    pub status: String,
}

pub(crate) fn store() -> Result<crate::store::PooledConn> {
    db()
}

pub fn now() -> i64 {
    Local::now().timestamp()
}

pub fn datetime(at: i64) -> String {
    DateTime::from_timestamp(at, 0)
        .map(|d| d.with_timezone(&Local).format("%d.%m %H:%M").to_string())
        .unwrap_or_default()
}

pub fn tags<'a>(i: &Item, p: &'a Settings) -> Vec<&'a str> {
    let text = format!("{} {}", i.title, cut(&i.text, 240)).to_lowercase();
    p.topics
        .iter()
        .filter(|(_, keys)| keys.iter().any(|k| text.contains(&k.to_lowercase())))
        .map(|(k, _)| k.as_str())
        .collect()
}

pub fn unique(input: Vec<Item>) -> Vec<Item> {
    let mut ids = HashSet::new();
    input
        .into_iter()
        .filter(|i| ids.insert(i.id.clone()))
        .collect()
}

// =============================== WIRE & NOTES ===============================

pub fn items(start: i64, end: i64) -> Result<Vec<Item>> {
    let d = store()?;
    let mut q = d.prepare("SELECT doc FROM wire WHERE at>=? AND at<? ORDER BY at DESC,id")?;
    q.query_map(params![start, end], |r| r.get::<_, String>(0))?
        .map(|r| Ok(serde_json::from_str(&r?)?))
        .collect()
}

pub fn get_item(id: &str) -> Result<Option<Item>> {
    let raw: Option<String> = store()?
        .query_row("SELECT doc FROM wire WHERE id=?", [id], |r| r.get(0))
        .optional()?;
    raw.map(|s| Ok(serde_json::from_str(&s)?)).transpose()
}

pub fn ingest_and_like(item: &Item) -> Result<()> {
    let d = store()?;
    let doc = serde_json::to_string(item)?;
    d.execute(
        "INSERT OR IGNORE INTO wire VALUES(?,?,?)",
        params![item.id, item.at, doc],
    )?;
    d.execute(
        "INSERT OR IGNORE INTO likes(id,stamp,doc,article) VALUES(?,?,?,NULL)",
        params![item.id, now(), doc],
    )?;
    Ok(())
}

pub fn post_note(text: &str, url: &str) -> Result<Item> {
    let body = clean(text);
    ensure!(!body.is_empty(), "Напишите текст или ссылку");
    let clean_url = if url.trim().is_empty() {
        String::new()
    } else {
        canonical(url.trim())?
    };
    let at = now();
    let title = cut(&body, 140);
    let id = digest(&format!("note:{at}:{body}:{clean_url}"));
    let item = Item {
        id: id.clone(),
        url: clean_url,
        source: "Ты · Редакция".into(),
        title,
        text: cut(&body, 2000),
        at,
        kind: "note".into(),
    };
    store()?.execute(
        "INSERT OR REPLACE INTO wire VALUES(?,?,?)",
        params![item.id, item.at, serde_json::to_string(&item)?],
    )?;
    Ok(item)
}

pub fn delete_note(id: &str) -> Result<()> {
    let Some(item) = get_item(id)? else {
        return Ok(());
    };
    ensure!(item.kind == "note", "Удалять можно только личные заметки");
    let d = store()?;
    d.execute("DELETE FROM wire WHERE id=?", [id])?;
    d.execute("DELETE FROM likes WHERE id=?", [id])?;
    Ok(())
}

pub fn count_since(since: i64) -> Result<(usize, i64)> {
    let d = store()?;
    let (cnt, latest): (i64, Option<i64>) = d.query_row(
        "SELECT COUNT(*), MAX(at) FROM wire WHERE at>?",
        [since],
        |r| Ok((r.get(0)?, r.get(1)?)),
    )?;
    Ok((cnt.max(0) as usize, latest.unwrap_or(since)))
}

pub fn likes() -> Result<BTreeMap<String, (Item, Option<String>)>> {
    let d = store()?;
    let mut q = d.prepare("SELECT doc,article FROM likes ORDER BY stamp")?;
    let mut out = BTreeMap::new();
    let mut rows = q.query([])?;
    while let Some(r) = rows.next()? {
        let i: Item = serde_json::from_str(r.get_ref(0)?.as_str()?)?;
        out.insert(i.id.clone(), (i, r.get(1)?));
    }
    Ok(out)
}

pub fn like(id: &str, on: bool) -> Result<()> {
    let d = store()?;
    if on {
        d.execute(
            "INSERT OR IGNORE INTO likes(id,stamp,doc) SELECT id,unixepoch(),doc FROM wire WHERE id=?",
            [id],
        )?;
        ensure!(
            d.query_row("SELECT EXISTS(SELECT 1 FROM likes WHERE id=?)", [id], |r| {
                r.get::<_, bool>(0)
            })?,
            "Событие недоступно"
        );
        if let Ok(Some(item)) = get_item(id) {
            cms::fire_webhook_event(
                "signal.liked",
                json!({ "id": item.id, "title": item.title, "url": item.url, "source": item.source }),
            );
        }
    } else {
        d.execute("DELETE FROM likes WHERE id=? AND article IS NULL", [id])?;
    }
    Ok(())
}

// =============================== SEISMOGRAPH SIGNALS BRIDGE ===============================

pub fn recent_signals(limit: usize, include_closed: bool) -> Result<Vec<Signal>> {
    let d = store()?;
    let sql = if include_closed {
        "SELECT key,at,kind,title,detail,url,severity,status FROM signals ORDER BY at DESC LIMIT ?"
    } else {
        "SELECT key,at,kind,title,detail,url,severity,status FROM signals WHERE status='open' ORDER BY at DESC LIMIT ?"
    };
    let mut q = d.prepare(sql)?;
    q.query_map([limit as i64], |r| {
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
    .collect::<rusqlite::Result<Vec<_>>>()
    .map_err(Into::into)
}

pub fn set_signal_status(key: &str, status: &str) -> Result<bool> {
    ensure!(
        matches!(status, "open" | "ack" | "muted"),
        "Некорректный статус сигнала"
    );
    let n = store()?.execute(
        "UPDATE signals SET status=?1 WHERE key=?2",
        params![status, key],
    )?;
    Ok(n > 0)
}

/// Подтягивает свежие сигналы и события из внешнего Seismograph (`GET {seismograph_url}/api/signals` + `/api/events`).
pub async fn sync_seismograph(c: &Config) -> Result<usize> {
    sync_seismograph_with_sweep(c, false).await
}

/// Синхронизирует Пульс с внешним Seismograph; при `trigger_sweep = true` сначала инициирует живой обход источников.
pub async fn sync_seismograph_with_sweep(c: &Config, trigger_sweep: bool) -> Result<usize> {
    let _ = store()?;
    let Some(p) = &c.pulse else {
        bail!("Секция [pulse] не настроена в magazine.toml");
    };
    let base = p.seismograph_url.trim().trim_end_matches('/');
    if base.is_empty() {
        bail!("Seismograph не подключён: задайте pulse.seismograph_url в magazine.toml");
    }
    let client = net::client()?;
    if trigger_sweep {
        let _ = client
            .post(format!("{base}/api/sweep"))
            .timeout(std::time::Duration::from_secs(20))
            .send()
            .await;
    }
    let resp = client.get(format!("{base}/api/signals")).send().await?;
    ensure!(
        resp.status().is_success(),
        "Seismograph вернул HTTP {}",
        resp.status()
    );
    let list: Vec<serde_json::Value> = resp.json().await?;
    let d = store()?;
    let mut added = 0usize;
    for v in list {
        let raw_id = v["id"].as_str().unwrap_or_default().trim();
        let title = clean(v["title"].as_str().unwrap_or_default());
        if raw_id.is_empty() || title.is_empty() {
            continue;
        }
        let key = format!("seismo:{raw_id}");
        let kind_raw = v["kind"].as_str().unwrap_or("signal");
        let kind = format!("seismo:{kind_raw}");
        let sev = match v["severity"].as_str().unwrap_or("info") {
            "critical" => "critical",
            "high" | "medium" => "high",
            _ => "info",
        };
        let mag = v["magnitude"].as_f64().unwrap_or(0.0);
        let detail = {
            let det = clean(v["detail"].as_str().unwrap_or_default());
            if mag > 0.0 {
                format!("M{mag:.1} · {det}")
            } else {
                det
            }
        };
        let url = v["url"].as_str().unwrap_or_default().trim();
        let at = v["created_at"]
            .as_i64()
            .filter(|t| *t > 0)
            .unwrap_or_else(now);
        let ch = d.execute(
            "INSERT OR IGNORE INTO signals(key,at,kind,title,detail,url,severity,status) VALUES(?,?,?,?,?,?,?,?)",
            params![key, at, kind, title, detail, url, sev, "open"],
        )?;
        if ch > 0 {
            added += 1;
        }
        let item = Item {
            id: format!("seismo-{raw_id}"),
            url: url.to_owned(),
            source: "Seismograph".into(),
            title,
            text: detail,
            at,
            kind: "seismo".into(),
        };
        let _ = d.execute(
            "INSERT OR IGNORE INTO wire VALUES(?,?,?)",
            params![item.id, item.at, serde_json::to_string(&item)?],
        );
    }

    // Также подтягиваем активные Living Events (кластеры наблюдений), чтобы лента Пульса всегда жила в реальном времени.
    if let Ok(ev_resp) = client.get(format!("{base}/api/events")).send().await
        && ev_resp.status().is_success()
        && let Ok(events) = ev_resp.json::<Vec<serde_json::Value>>().await
    {
        for ev in events {
            let raw_id = ev["id"].as_str().unwrap_or_default().trim();
            let title = clean(ev["title"].as_str().unwrap_or_default());
            if raw_id.is_empty() || title.is_empty() {
                continue;
            }
            let mag = ev["magnitude"].as_f64().unwrap_or(0.0);
            let sum = clean(ev["summary"].as_str().unwrap_or_default());
            let detail = if mag > 0.0 {
                format!("M{mag:.1} · {sum}")
            } else {
                sum
            };
            let url = ev["lead_url"].as_str().unwrap_or_default().trim();
            let at = ev["last_seen"]
                .as_i64()
                .filter(|t| *t > 0)
                .unwrap_or_else(now);
            let domains = ev["domains"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_str())
                        .collect::<Vec<_>>()
                        .join(",")
                })
                .unwrap_or_default();
            let kind = if domains.contains("science") {
                "paper"
            } else if url.contains("github.com") && url.contains("/releases") {
                "release"
            } else {
                "news"
            };
            let source = if !url.is_empty() {
                reqwest::Url::parse(url)
                    .ok()
                    .and_then(|u| u.host_str().map(str::to_owned))
                    .unwrap_or_else(|| "Seismograph".into())
                    .trim_start_matches("www.")
                    .to_owned()
            } else {
                "Seismograph".into()
            };
            let item = Item {
                id: format!("ev-{raw_id}"),
                url: url.to_owned(),
                source,
                title,
                text: detail,
                at,
                kind: kind.into(),
            };
            if let Ok(ch) = d.execute(
                "INSERT OR IGNORE INTO wire VALUES(?,?,?)",
                params![item.id, item.at, serde_json::to_string(&item)?],
            ) && ch > 0
            {
                added += 1;
            }
        }
    }

    if added > 0 {
        info!(
            "seismo",
            "Синхронизировано новых записей из Seismograph: {added}"
        );
    }
    Ok(added)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unique_deduplicates_items_by_id() {
        let mk = |id: &str| Item {
            id: id.into(),
            url: format!("https://example.org/{id}"),
            source: "Seismograph".into(),
            title: "Signal".into(),
            text: "Detail".into(),
            at: 100,
            kind: "seismo".into(),
        };
        assert_eq!(unique(vec![mk("a"), mk("b"), mk("a")]).len(), 2);
    }
}
