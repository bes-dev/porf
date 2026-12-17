//! Оперативная лента (`wire`), дедупликация, личные заметки и лайки читателя.

use super::*;

pub fn items(start: i64, end: i64) -> Result<Vec<Item>> {
    let d = store()?;
    let mut q = d.prepare("SELECT doc FROM wire WHERE at>=? AND at<? ORDER BY at DESC,id")?;
    q.query_map(params![start, end], |r| r.get::<_, String>(0))?
        .map(|r| Ok(serde_json::from_str(&r?)?))
        .collect()
}
pub fn tags<'a>(i: &Item, p: &'a Settings) -> Vec<&'a str> {
    let text = format!("{} {}", i.title, cut(&i.text, 240)).to_lowercase();
    p.topics
        .iter()
        .filter(|(_, keys)| keys.iter().any(|k| text.contains(&k.to_lowercase())))
        .map(|(k, _)| k.as_str())
        .collect()
}
pub(super) fn similar(a: &HashSet<String>, b: &HashSet<String>) -> bool {
    let n = a.intersection(b).count();
    n >= 2 && n * 10 >= 6 * (a.len() + b.len() - n)
}
pub fn unique(input: Vec<Item>) -> Vec<Item> {
    let mut seen: Vec<HashSet<String>> = vec![];
    let mut ids = HashSet::new();
    input
        .into_iter()
        .filter(|i| {
            if !ids.insert(i.id.clone()) {
                return false;
            }
            if i.kind == "release" {
                return !["-alpha", "-rc", "nightly", "collab-staging", "-beta"]
                    .iter()
                    .any(|k| i.title.contains(k));
            }
            let key = stories::tokens(&i.title);
            if seen.iter().any(|k| similar(k, &key)) {
                return false;
            }
            seen.push(key);
            true
        })
        .collect()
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
pub fn get_item(id: &str) -> Result<Option<Item>> {
    let raw: Option<String> = store()?
        .query_row("SELECT doc FROM wire WHERE id=?", [id], |r| r.get(0))
        .optional()?;
    raw.map(|s| Ok(serde_json::from_str(&s)?)).transpose()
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
        d.execute("INSERT OR IGNORE INTO likes(id,stamp,doc) SELECT id,unixepoch(),doc FROM wire WHERE id=?",[id])?;
        ensure!(
            d.query_row("SELECT EXISTS(SELECT 1 FROM likes WHERE id=?)", [id], |r| r
                .get::<_, bool>(0))?,
            "Событие недоступно"
        );
    } else {
        d.execute("DELETE FROM likes WHERE id=? AND article IS NULL", [id])?;
    }
    Ok(())
}
