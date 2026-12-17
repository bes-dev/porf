//! Read-only архив эссеистов в PorfCMS (сохраняет отображение существующей коллекции `essays` в SQLite).
//! Пополнение и перевод новых эссе выполняются внешними агентами (Millwright) через Publishing MCP.

use crate::prelude::*;

#[derive(Clone, Serialize, Deserialize)]
pub struct Post {
    pub id: String,
    pub author: String,
    pub title: String,
    pub url: String,
    pub date: String,
    pub body: String,
    #[serde(default)]
    pub russian: String,
    #[serde(default)]
    pub intro: String,
    #[serde(default)]
    pub translation: String,
}

impl Post {
    pub fn display_title(&self) -> &str {
        if self.russian.is_empty() {
            &self.title
        } else {
            &self.russian
        }
    }
}

#[derive(Clone, Serialize)]
pub struct Summary {
    pub id: String,
    pub author: String,
    pub title: String,
    pub russian: String,
    pub intro: String,
    pub date: String,
    pub ready: bool,
}

pub fn list() -> Result<Vec<Post>> {
    let d = db()?;
    let mut q = d.prepare("SELECT doc, translated FROM essays ORDER BY rowid DESC")?;
    let mut out = Vec::new();
    for row in q.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))? {
        let (doc, tr) = row?;
        if let Ok(mut p) = serde_json::from_str::<Post>(&doc) {
            if !tr.is_empty() && p.translation.is_empty() {
                p.translation = tr;
            }
            out.push(p);
        }
    }
    out.sort_by(|a, b| b.date.cmp(&a.date).then_with(|| a.id.cmp(&b.id)));
    Ok(out)
}

pub fn get(id: &str) -> Result<Post> {
    let d = db()?;
    let (doc, tr): (String, String) = d
        .query_row("SELECT doc, translated FROM essays WHERE id=?", [id], |r| {
            Ok((r.get(0)?, r.get(1)?))
        })
        .with_context(|| format!("Эссе '{id}' не найдено"))?;
    let mut p: Post = serde_json::from_str(&doc)?;
    if !tr.is_empty() && p.translation.is_empty() {
        p.translation = tr;
    }
    Ok(p)
}

pub fn catalog(c: &Config, terms: Option<&[String]>) -> Result<Vec<Summary>> {
    let items = list()?;
    Ok(items
        .into_iter()
        .filter(|p| c.authors.is_empty() || c.authors.contains_key(&p.author))
        .filter(|p| match terms {
            None => true,
            Some(words) => {
                let hay =
                    format!("{} {} {} {}", p.author, p.title, p.russian, p.intro).to_lowercase();
                words.iter().all(|w| hay.contains(w))
            }
        })
        .map(|p| Summary {
            ready: !p.translation.is_empty(),
            id: p.id,
            author: p.author,
            title: p.title,
            russian: p.russian,
            intro: p.intro,
            date: p.date,
        })
        .collect())
}
