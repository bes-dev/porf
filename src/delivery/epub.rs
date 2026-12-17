//! Pure-Rust генератор EPUB3 (Store ZIP + IEEE CRC32, цитаты и векторные SVG-диаграммы).

use crate::profile::{LANG, NAME, PERSONA};
use crate::{Article, Issue, esc};
use std::fmt::Write as _;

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
        esc(&a.section),
        esc(&a.story.title),
        esc(&a.story.lead)
    );
    for b in &a.story.blocks {
        if !b.heading.is_empty() {
            let _ = write!(body, "<h2>{}</h2>", esc(&b.heading));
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
                    esc(&b.text)
                );
            }
            "code" => {
                let _ = write!(body, "<pre><code>{}</code></pre>", esc(&b.text));
            }
            "table" if !b.rows.is_empty() => {
                body.push_str("<table>");
                for (ri, row) in b.rows.iter().enumerate() {
                    body.push_str("<tr>");
                    let tag = if ri == 0 { "th" } else { "td" };
                    for cell in row {
                        let _ = write!(body, "<{tag}>{}</{tag}>", esc(cell));
                    }
                    body.push_str("</tr>");
                }
                body.push_str("</table>");
            }
            "chart" if !b.rows.is_empty() => {
                let svg = crate::reader::render_chart_svg(&b.rows, &b.text);
                if !svg.is_empty() {
                    let _ = write!(body, "<figure>{svg}");
                    if !b.text.trim().is_empty() {
                        let _ = write!(body, "<figcaption>{}</figcaption>", esc(&b.text));
                    }
                    body.push_str("</figure>");
                }
            }
            _ => {
                let _ = write!(body, "<p>{}</p>", esc(&b.text));
            }
        }
    }
    if !a.evidence.is_empty() {
        body.push_str("<h2>Свидетельства и цитаты</h2><ol>");
        for e in &a.evidence {
            let src_link = a
                .sources
                .iter()
                .find(|s| s.id == e.source)
                .map(|s| format!(" — <a href=\"{}\">{}</a>", esc(&s.url), esc(&s.title)))
                .unwrap_or_default();
            let _ = write!(
                body,
                "<li><strong>{}</strong><br/><em>«{}»</em>{src_link}</li>",
                esc(&e.claim),
                esc(&e.quote)
            );
        }
        body.push_str("</ol>");
    }
    if !a.sources.is_empty() {
        body.push_str("<h2>Источники</h2><ul>");
        for s in &a.sources {
            let _ = write!(
                body,
                "<li><a href=\"{}\">{}</a></li>",
                esc(&s.url),
                esc(&s.title)
            );
        }
        body.push_str("</ul>");
    }
    format!(
        r#"<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="{LANG}">
<head><title>{}</title><link rel="stylesheet" type="text/css" href="style.css"/></head>
<body>{body}</body></html>"#,
        esc(&a.story.title)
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

    let name_esc = esc(&NAME.to_string());
    let persona_esc = esc(&PERSONA.to_string());
    let cover = format!(
        r#"<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="{LANG}">
<head><title>{name_esc} № {num:03}</title><link rel="stylesheet" type="text/css" href="style.css"/></head>
<body><p class="sec">{name_esc} · Выпуск № {num:03} · {}</p><h1>{}</h1><p>{}</p></body></html>"#,
        esc(&issue.date),
        esc(&issue.title),
        esc(&issue.letter)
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
            esc(&a.section),
            esc(&a.story.title)
        );
    }

    let nav = format!(
        r#"<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="{LANG}">
<head><title>Содержание</title></head>
<body><nav epub:type="toc"><h1>{name_esc} № {num:03}</h1><ol>{nav_items}</ol></nav></body></html>"#
    );
    zip.add("OEBPS/nav.xhtml", nav.as_bytes());

    let slug = crate::profile::slug();
    let opf = format!(
        r#"<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="uid">urn:{slug}:issue:{num}:{}</dc:identifier>
    <dc:title>{name_esc} № {num:03} · {}</dc:title>
    <dc:creator>{persona_esc} · {name_esc}</dc:creator>
    <dc:language>{LANG}</dc:language>
    <meta property="dcterms:modified">{}T08:00:00Z</meta>
  </metadata>
  <manifest>{manifest}</manifest>
  <spine>{spine}</spine>
</package>"#,
        esc(&issue.date),
        esc(&issue.title),
        esc(&issue.date)
    );
    zip.add("OEBPS/content.opf", opf.as_bytes());
    zip.finish()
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
                slug: "zagolovok".into(),
                status: "published".into(),
                publish_at: String::new(),
                hero_media: String::new(),
                seo_title: String::new(),
                seo_description: String::new(),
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
                updated_at: String::new(),
                corrections: vec![],
                ..Default::default()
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
