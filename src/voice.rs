//! Редакционный голос и стайлгайд (отдаётся внешним агентам через `porf_editorial_context`).

use crate::prelude::*;
use std::path::Path;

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
