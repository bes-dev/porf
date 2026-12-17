//! Delivery channels for PORF:
//! - Pure-Rust EPUB3 generator (Store ZIP + IEEE CRC32, zero external crates).
//! - Two-way Telegram Bot (broadcasts Pulse briefs & Issues, ingests forwarded URLs/topics).
//! - Podcast RSS 2.0 feed (`/podcast.xml`) + optional audio synthesis hook.

use crate::{Article, Config, Issue, cut, desk, digest, pulse};
use crate::{LANG, NAME, PERSONA, PERSONA_OF};
use anyhow::{Context, Result, ensure};
use chrono::Local;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fmt::Write as _;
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

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AudioConfig {
    /// Optional shell command to synthesize text from stdin to output file `$1`.
    #[serde(default)]
    pub tts_command: String,
    #[serde(default)]
    pub base_url: String,
}

fn esc_xml(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

/// Standard IEEE 802.3 CRC-32 for valid ZIP / EPUB3 archives.
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Minimal pure-Rust uncompressed ZIP writer (Store method 0 — required for EPUB `mimetype`
/// and 100% valid across Kindle, Apple Books, Boox, Calibre, and unzip).
struct ZipBuilder {
    buf: Vec<u8>,
    entries: Vec<(Vec<u8>, u32, u32, u32)>, // (name, crc, size, local_offset)
}

impl ZipBuilder {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            entries: Vec::new(),
        }
    }

    fn add(&mut self, name: &str, data: &[u8]) {
        let page = name
            .ends_with("html")
            .then(|| crate::i18n::page(String::from_utf8_lossy(data).into_owned()));
        let data = page.as_ref().map_or(data, |p| p.as_bytes());
        let name_bytes = name.as_bytes();
        let crc = crc32(data);
        let size = data.len() as u32;
        let offset = self.buf.len() as u32;
        // Local file header
        self.buf.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        self.buf.extend_from_slice(&20u16.to_le_bytes()); // version needed
        self.buf.extend_from_slice(&0u16.to_le_bytes()); // flags
        self.buf.extend_from_slice(&0u16.to_le_bytes()); // method: store
        self.buf.extend_from_slice(&0u16.to_le_bytes()); // mod time
        self.buf.extend_from_slice(&0u16.to_le_bytes()); // mod date
        self.buf.extend_from_slice(&crc.to_le_bytes());
        self.buf.extend_from_slice(&size.to_le_bytes());
        self.buf.extend_from_slice(&size.to_le_bytes());
        self.buf
            .extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        self.buf.extend_from_slice(&0u16.to_le_bytes()); // extra len
        self.buf.extend_from_slice(name_bytes);
        self.buf.extend_from_slice(data);
        self.entries.push((name_bytes.to_vec(), crc, size, offset));
    }

    fn finish(mut self) -> Vec<u8> {
        let cd_start = self.buf.len() as u32;
        for (name, crc, size, offset) in &self.entries {
            self.buf.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
            self.buf.extend_from_slice(&20u16.to_le_bytes()); // version made by
            self.buf.extend_from_slice(&20u16.to_le_bytes()); // version needed
            self.buf.extend_from_slice(&0u16.to_le_bytes()); // flags
            self.buf.extend_from_slice(&0u16.to_le_bytes()); // method: store
            self.buf.extend_from_slice(&0u16.to_le_bytes());
            self.buf.extend_from_slice(&0u16.to_le_bytes());
            self.buf.extend_from_slice(&crc.to_le_bytes());
            self.buf.extend_from_slice(&size.to_le_bytes());
            self.buf.extend_from_slice(&size.to_le_bytes());
            self.buf
                .extend_from_slice(&(name.len() as u16).to_le_bytes());
            self.buf.extend_from_slice(&0u16.to_le_bytes()); // extra
            self.buf.extend_from_slice(&0u16.to_le_bytes()); // comment
            self.buf.extend_from_slice(&0u16.to_le_bytes()); // disk
            self.buf.extend_from_slice(&0u16.to_le_bytes()); // internal attr
            self.buf.extend_from_slice(&0u32.to_le_bytes()); // external attr
            self.buf.extend_from_slice(&offset.to_le_bytes());
            self.buf.extend_from_slice(name);
        }
        let cd_size = self.buf.len() as u32 - cd_start;
        let count = self.entries.len() as u16;
        // End of central directory
        self.buf.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        self.buf.extend_from_slice(&0u16.to_le_bytes());
        self.buf.extend_from_slice(&0u16.to_le_bytes());
        self.buf.extend_from_slice(&count.to_le_bytes());
        self.buf.extend_from_slice(&count.to_le_bytes());
        self.buf.extend_from_slice(&cd_size.to_le_bytes());
        self.buf.extend_from_slice(&cd_start.to_le_bytes());
        self.buf.extend_from_slice(&0u16.to_le_bytes());
        self.buf
    }
}

fn render_article_xhtml(a: &Article) -> String {
    let mut body = String::new();
    let _ = write!(
        body,
        "<p class=\"sec\">{}</p><h1>{}</h1><p class=\"lead\">{}</p>",
        esc_xml(&a.section),
        esc_xml(&a.story.title),
        esc_xml(&a.story.lead)
    );
    for b in &a.story.blocks {
        if !b.heading.is_empty() {
            let _ = write!(body, "<h2>{}</h2>", esc_xml(&b.heading));
        }
        match b.kind.as_str() {
            "info" | "warning" | "tldr" => {
                let label = match b.kind.as_str() {
                    "warning" => "WARNING",
                    "tldr" => "TL;DR",
                    _ => "INFO",
                };
                let _ = write!(
                    body,
                    "<aside class=\"box\"><strong>{label}</strong><p>{}</p></aside>",
                    esc_xml(&b.text)
                );
            }
            "code" => {
                let _ = write!(body, "<pre><code>{}</code></pre>", esc_xml(&b.text));
            }
            "table" if !b.rows.is_empty() => {
                body.push_str("<table>");
                for (ri, row) in b.rows.iter().enumerate() {
                    body.push_str("<tr>");
                    let tag = if ri == 0 { "th" } else { "td" };
                    for cell in row {
                        let _ = write!(body, "<{tag}>{}</{tag}>", esc_xml(cell));
                    }
                    body.push_str("</tr>");
                }
                body.push_str("</table>");
            }
            _ => {
                let _ = write!(body, "<p>{}</p>", esc_xml(&b.text));
            }
        }
    }
    if !a.sources.is_empty() {
        body.push_str("<h2>Источники</h2><ul>");
        for s in &a.sources {
            let _ = write!(
                body,
                "<li><a href=\"{}\">{}</a></li>",
                esc_xml(&s.url),
                esc_xml(&s.title)
            );
        }
        body.push_str("</ul>");
    }
    format!(
        r#"<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="{LANG}">
<head><title>{}</title><link rel="stylesheet" type="text/css" href="style.css"/></head>
<body>{body}</body></html>"#,
        esc_xml(&a.story.title)
    )
}

/// Builds a complete EPUB3 binary for an issue.
pub fn build_epub(num: i64, issue: &Issue) -> Vec<u8> {
    let mut zip = ZipBuilder::new();
    // EPUB3 requires `mimetype` as the very first, uncompressed entry.
    zip.add("mimetype", b"application/epub+zip");
    zip.add(
        "META-INF/container.xml",
        br#"<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>"#,
    );
    zip.add(
        "OEBPS/style.css",
        b"body{font-family:Georgia,serif;line-height:1.55;margin:5%}h1{font-size:1.6em}h2{font-size:1.25em;margin-top:1.4em}.sec{font-family:monospace;font-size:.8em;text-transform:uppercase;color:#5031bf}.lead{font-style:italic;color:#555}.box{border-left:3px solid #5031bf;padding:8px 12px;margin:12px 0;background:#f4f2ff}pre{background:#f3f3f7;padding:10px;overflow-x:auto;font-size:.85em}table{width:100%;border-collapse:collapse;margin:12px 0;font-size:.9em}th,td{border:1px solid #ccc;padding:6px;text-align:left}",
    );

    let cover = format!(
        r#"<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="{LANG}">
<head><title>{NAME} № {num:03}</title><link rel="stylesheet" type="text/css" href="style.css"/></head>
<body><p class="sec">{NAME} · Выпуск № {num:03} · {}</p><h1>{}</h1><p>{}</p></body></html>"#,
        esc_xml(&issue.date),
        esc_xml(&issue.title),
        esc_xml(&issue.letter)
    );
    zip.add("OEBPS/cover.xhtml", cover.as_bytes());

    let mut manifest = String::from(
        "<item id=\"nav\" href=\"nav.xhtml\" media-type=\"application/xhtml+xml\" properties=\"nav\"/>\n\
         <item id=\"css\" href=\"style.css\" media-type=\"text/css\"/>\n\
         <item id=\"cover\" href=\"cover.xhtml\" media-type=\"application/xhtml+xml\"/>\n",
    );
    let mut spine = String::from("<itemref idref=\"cover\"/>\n");
    let mut nav_items = String::from("<li><a href=\"cover.xhtml\">От редактора</a></li>\n");

    for (idx, a) in issue.articles.iter().enumerate() {
        let fname = format!("ch{:02}.xhtml", idx + 1);
        let cid = format!("ch{:02}", idx + 1);
        zip.add(
            &format!("OEBPS/{fname}"),
            render_article_xhtml(a).as_bytes(),
        );
        let _ = writeln!(
            manifest,
            "<item id=\"{cid}\" href=\"{fname}\" media-type=\"application/xhtml+xml\"/>"
        );
        let _ = writeln!(spine, "<itemref idref=\"{cid}\"/>");
        let _ = writeln!(
            nav_items,
            "<li><a href=\"{fname}\">{} · {}</a></li>",
            esc_xml(&a.section),
            esc_xml(&a.story.title)
        );
    }

    let nav = format!(
        r#"<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="{LANG}">
<head><title>Содержание</title></head>
<body><nav epub:type="toc"><h1>{NAME} № {num:03}</h1><ol>{nav_items}</ol></nav></body></html>"#
    );
    zip.add("OEBPS/nav.xhtml", nav.as_bytes());

    let opf = format!(
        r#"<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="uid">urn:porf:issue:{num}:{}</dc:identifier>
    <dc:title>{NAME} № {num:03} · {}</dc:title>
    <dc:creator>{PERSONA} · {NAME}</dc:creator>
    <dc:language>{LANG}</dc:language>
    <meta property="dcterms:modified">{}T08:00:00Z</meta>
  </metadata>
  <manifest>{manifest}</manifest>
  <spine>{spine}</spine>
</package>"#,
        esc_xml(&issue.date),
        esc_xml(&issue.title),
        esc_xml(&issue.date)
    );
    zip.add("OEBPS/content.opf", opf.as_bytes());
    zip.finish()
}

pub fn export_latest_epub() -> Result<String> {
    let (num, issue) = crate::archive()?
        .into_iter()
        .next()
        .context("Нет выпусков для EPUB")?;
    let bytes = build_epub(num, &issue);
    let path = format!("var/{}.epub", issue.date);
    fs::write(&path, bytes)?;
    Ok(path)
}

/// Sends a message to Telegram if `[telegram]` is configured in `magazine.toml`.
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
    let cl = desk::client()?;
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
    let cl = desk::client()?;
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
                    let _ =
                        telegram_send(c, &format!("Запускаю DarkFactory-разбор: {topic}")).await;
                    tokio::spawn(async move {
                        let _ = crate::newsroom::run_investigation(
                            &topic,
                            "",
                            &crate::profile::get().special_section,
                        )
                        .await;
                    });
                    handled += 1;
                }
                continue;
            }
            // Extract any HTTPS URLs and queue them as Pulse likes!
            for word in text.split_whitespace() {
                if word.starts_with("https://")
                    && let Ok(clean_url) = desk::canonical(word)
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

/// Builds a valid Podcast RSS 2.0 feed from audio files in `var/audio/`.
pub fn podcast_rss(c: &Config) -> String {
    let base = c
        .audio
        .as_ref()
        .map(|a| a.base_url.trim_end_matches('/').to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| format!("http://{}", c.server.bind));
    let mut xml = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd"><channel><title>{NAME} · Аудиовыпуски</title><link>{base}/</link><description>Аудиодайджесты и колонки {PERSONA_OF}</description><language>ru</language>"#
    );
    if let Ok(entries) = fs::read_dir("var/audio") {
        let mut files: Vec<_> = entries
            .flatten()
            .filter(|e| {
                e.path()
                    .extension()
                    .and_then(|x| x.to_str())
                    .is_some_and(|ext| matches!(ext, "mp3" | "m4a"))
            })
            .collect();
        files.sort_by_key(|e| std::cmp::Reverse(e.file_name()));
        for f in files.into_iter().take(30) {
            let name = f.file_name().to_string_lossy().into_owned();
            let len = f.metadata().map(|m| m.len()).unwrap_or_default();
            let mime = if name.ends_with(".m4a") {
                "audio/mp4"
            } else {
                "audio/mpeg"
            };
            let url = format!("{base}/audio/{}", esc_xml(&name));
            let _ = write!(
                xml,
                "<item><title>{}</title><guid>{url}</guid><enclosure url=\"{url}\" length=\"{len}\" type=\"{mime}\"/></item>",
                esc_xml(&name)
            );
        }
    }
    xml.push_str("</channel></rss>");
    xml
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Block, Story};

    #[test]
    fn epub_zip_starts_with_valid_uncompressed_mimetype() {
        let issue = Issue {
            date: "2026-12-16".into(),
            title: "Тестовый номер".into(),
            letter: "Письмо".into(),
            articles: vec![Article {
                id: "a1".into(),
                section: "Агенты".into(),
                thread: "t".into(),
                story: Story {
                    title: "Заголовок".into(),
                    lead: "Лид".into(),
                    blocks: vec![
                        Block::prose("Вход", "Текст", vec![1]),
                        Block {
                            kind: "info".into(),
                            heading: String::new(),
                            text: "Справка".into(),
                            lang: String::new(),
                            rows: vec![],
                            refs: vec![1],
                        },
                    ],
                },
                evidence: vec![],
                sources: vec![],
            }],
            ideas: vec![],
        };
        let bytes = build_epub(1, &issue);
        // ZIP local header magic PK\x03\x04
        assert_eq!(&bytes[..4], b"PK\x03\x04");
        assert!(bytes.windows(20).any(|w| w == b"application/epub+zip"));
        assert!(bytes.windows(16).any(|w| w == b"OEBPS/ch01.xhtml"));
    }
}
