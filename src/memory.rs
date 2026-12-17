//! Editorial Memory (long-lived storylines across issues) and Taste Feedback Loop
//! (reader-approved style exemplars and anti-patterns fed directly into few-shot prompts).

use crate::{Article, cut, db};
use anyhow::Result;
use chrono::Local;
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Storyline {
    pub id: String,
    pub topic: String,
    pub date: String,
    pub article_id: String,
    pub thesis: String,
    pub open_question: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StyleFeedback {
    pub id: i64,
    pub article_id: String,
    /// `"exemplar"` (promote into live few-shot pool) or `"anti"` (editorial lesson to avoid)
    pub kind: String,
    pub excerpt: String,
    pub note: String,
    pub stamp: i64,
}

pub fn ensure_schema(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS storylines(
            id TEXT PRIMARY KEY,
            topic TEXT NOT NULL,
            date TEXT NOT NULL,
            article_id TEXT NOT NULL,
            thesis TEXT NOT NULL,
            open_question TEXT NOT NULL DEFAULT ''
        );
        CREATE TABLE IF NOT EXISTS style_feedback(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            article_id TEXT NOT NULL,
            kind TEXT NOT NULL,
            excerpt TEXT NOT NULL,
            note TEXT NOT NULL,
            stamp INTEGER NOT NULL
        );",
    )?;
    Ok(())
}

/// Records an article's core storyline in Editorial Memory so future issues & reporters
/// can cross-reference past conclusions and verify old predictions.
pub fn record_article(date: &str, a: &Article) -> Result<()> {
    let conn = db()?;
    ensure_schema(&conn)?;
    let thesis = format!("{} — {}", a.story.title, a.story.lead);
    let open_q = a
        .story
        .blocks
        .last()
        .map(|b| cut(&b.text, 220))
        .unwrap_or_default();
    conn.execute(
        "INSERT OR REPLACE INTO storylines(id,topic,date,article_id,thesis,open_question)
         VALUES(?1,?2,?3,?4,?5,?6)",
        params![a.id, a.thread, date, a.id, cut(&thesis, 400), open_q],
    )?;
    Ok(())
}

pub fn search(query: &str, limit: usize) -> Result<Vec<Storyline>> {
    let conn = db()?;
    ensure_schema(&conn)?;
    let mut stmt = conn.prepare(
        "SELECT id,topic,date,article_id,thesis,open_question
         FROM storylines ORDER BY date DESC LIMIT 200",
    )?;
    let terms: Vec<String> = query
        .split_whitespace()
        .take(8)
        .map(|w| w.to_lowercase())
        .collect();
    let rows = stmt
        .query_map([], |r| {
            Ok(Storyline {
                id: r.get(0)?,
                topic: r.get(1)?,
                date: r.get(2)?,
                article_id: r.get(3)?,
                thesis: r.get(4)?,
                open_question: r.get(5)?,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let filtered = rows
        .into_iter()
        .filter(|s| {
            if terms.is_empty() {
                return true;
            }
            let hay = format!("{} {} {}", s.topic, s.thesis, s.open_question).to_lowercase();
            terms.iter().any(|t| hay.contains(t))
        })
        .take(limit)
        .collect();
    Ok(filtered)
}

pub fn save_feedback(article_id: &str, kind: &str, excerpt: &str, note: &str) -> Result<()> {
    let conn = db()?;
    ensure_schema(&conn)?;
    conn.execute(
        "INSERT INTO style_feedback(article_id,kind,excerpt,note,stamp) VALUES(?,?,?,?,?)",
        params![
            article_id,
            kind,
            cut(excerpt.trim(), 1200),
            cut(note.trim(), 400),
            Local::now().timestamp()
        ],
    )?;
    Ok(())
}

pub fn delete_feedback(id: i64) -> Result<()> {
    let conn = db()?;
    ensure_schema(&conn)?;
    conn.execute("DELETE FROM style_feedback WHERE id=?", [id])?;
    Ok(())
}

pub fn list_feedback(limit: usize) -> Result<Vec<StyleFeedback>> {
    let conn = db()?;
    ensure_schema(&conn)?;
    let mut stmt = conn.prepare(
        "SELECT id,article_id,kind,excerpt,note,stamp
         FROM style_feedback ORDER BY id DESC LIMIT ?",
    )?;
    let rows = stmt
        .query_map([limit as i64], |r| {
            Ok(StyleFeedback {
                id: r.get(0)?,
                article_id: r.get(1)?,
                kind: r.get(2)?,
                excerpt: r.get(3)?,
                note: r.get(4)?,
                stamp: r.get(5)?,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

/// Renders reader-curated exemplars & anti-patterns for live injection into `voice::guide`.
pub fn dynamic_few_shot() -> String {
    let Ok(items) = list_feedback(24) else {
        return String::new();
    };
    let exemplars: Vec<_> = items
        .iter()
        .filter(|i| i.kind == "exemplar")
        .take(3)
        .collect();
    let antis: Vec<_> = items.iter().filter(|i| i.kind == "anti").take(6).collect();
    if exemplars.is_empty() && antis.is_empty() {
        return String::new();
    }
    let mut out = String::from("\n\n## Живая обратная связь главного читателя издания\n");
    if !exemplars.is_empty() {
        out.push_str("\n### Одобренные фрагменты прошлых выпусков (ориентир по тону)\n");
        for (i, ex) in exemplars.iter().enumerate() {
            out.push_str(&format!(
                "\n#### Эталон читателя #{}\n{}\n",
                i + 1,
                ex.excerpt
            ));
        }
    }
    if !antis.is_empty() {
        out.push_str("\n### Редакционные уроки (чего избегать по замечаниям читателя)\n");
        for a in antis {
            if !a.note.is_empty() {
                out.push_str(&format!("- {}\n", a.note));
            }
        }
    }
    out
}
