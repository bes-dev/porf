//! Реестр источников Пульса: что подключено сверх magazine.toml, кем и почему.
use crate::prelude::*;

#[derive(Serialize)]
pub struct Channel {
    pub url: String,
    /// feed | release | hn
    pub kind: String,
    pub title: String,
    /// active | candidate | muted
    pub state: String,
    /// agent | user | config
    pub origin: String,
    pub note: String,
    pub added: i64,
}
pub fn all() -> Result<Vec<Channel>> {
    let d = db()?;
    let mut q = d.prepare(
        "SELECT url,kind,title,state,origin,note,added FROM channels ORDER BY added DESC,url",
    )?;
    Ok(q.query_map([], |r| {
        Ok(Channel {
            url: r.get(0)?,
            kind: r.get(1)?,
            title: r.get(2)?,
            state: r.get(3)?,
            origin: r.get(4)?,
            note: r.get(5)?,
            added: r.get(6)?,
        })
    })?
    .collect::<rusqlite::Result<_>>()?)
}
/// Способ разбора и подпись по виду адреса: `owner/repo` — релизы GitHub, Algolia — Hacker News.
pub fn classify(raw: &str) -> (String, &'static str, String) {
    let raw = raw.trim();
    let repo = raw.split('/').collect::<Vec<_>>();
    if !raw.contains("://") && repo.len() == 2 && repo.iter().all(|s| !s.is_empty()) {
        (
            format!("https://github.com/{raw}/releases.atom"),
            "release",
            raw.to_owned(),
        )
    } else if raw.contains("hn.algolia.com") {
        (raw.to_owned(), "hn", String::new())
    } else {
        (raw.to_owned(), "feed", String::new())
    }
}
/// Заводит источник или меняет состояние уже известного.
pub fn put(raw: &str, title: &str, state: &str, origin: &str, note: &str) -> Result<()> {
    let (url, kind, label) = classify(raw);
    ensure!(
        url.starts_with("https://") && ["active", "candidate", "muted"].contains(&state),
        "Нужен HTTPS-адрес ленты или owner/repo"
    );
    let title = if label.is_empty() { title } else { &label };
    db()?.execute(
        "INSERT INTO channels VALUES(?,?,?,?,?,?,unixepoch()) ON CONFLICT(url) DO UPDATE SET state=excluded.state,note=excluded.note",
        params![url, kind, cut(title, 120), state, origin, cut(note, 400)],
    )?;
    info!("channels", "{url}: {state} ({origin}) — {note}");
    Ok(())
}
pub fn remove(url: &str) -> Result<()> {
    db()?.execute("DELETE FROM channels WHERE url=?", [url])?;
    info!("channels", "{url}: удалён из реестра");
    Ok(())
}
