//! Редакционный голос, стайлгайд (отдаётся внешним агентам через `porf_editorial_context`)
//! и read-only чтение колонок редактора (`letters`).

use crate::prelude::*;
use std::path::Path;

#[derive(Clone, Serialize, Deserialize)]
pub struct ReadingPick {
    pub id: String,
    #[serde(default)]
    pub why: String,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Letter {
    #[serde(default)]
    pub date: String,
    pub title: String,
    #[serde(default)]
    pub paragraphs: Vec<String>,
    #[serde(default)]
    pub question: String,
    #[serde(default)]
    pub reading: Vec<ReadingPick>,
}

pub fn letters() -> Result<Vec<(i64, Letter)>> {
    let d = db()?;
    let mut q = d.prepare("SELECT issue, doc FROM letters ORDER BY issue DESC")?;
    let mut out = Vec::new();
    for row in q.query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)))? {
        let (n, raw) = row?;
        if let Ok(l) = serde_json::from_str::<Letter>(&raw) {
            out.push((n, l));
        }
    }
    Ok(out)
}

pub fn style_files() -> (String, String) {
    let p = profile::get();
    let voice = fs::read_to_string(Path::new(&p.voice_file)).unwrap_or_default();
    let examples = fs::read_to_string(Path::new(&p.examples_file)).unwrap_or_default();
    (voice, examples)
}

/// Возвращает объединённый стайлгайд издания (из файлов `voice_file` и `examples_file` + голос из конфига).
pub fn style_guide_text() -> String {
    let (voice, examples) = style_files();
    let mut parts = Vec::new();
    if let Ok(c) = config()
        && !c.voice.trim().is_empty()
    {
        parts.push(c.voice);
    }
    if !voice.trim().is_empty() {
        parts.push(voice);
    }
    if !examples.trim().is_empty() {
        parts.push(examples);
    }
    parts.join("\n\n---\n\n")
}
