//! Delivery channels for PORF:
//! - Pure-Rust EPUB3 generator (Store ZIP + IEEE CRC32, zero external crates).
//! - Two-way Telegram Bot (broadcasts Pulse briefs & Issues, ingests forwarded URLs/topics).

use crate::profile::{LANG, NAME, PERSONA};
use crate::{Article, Config, Issue, cut, desk, digest, esc, pulse};
use anyhow::{Result, ensure};
use chrono::Local;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EmailConfig {
    /// Провайдер: `"resend"` (по умолчанию), `"postmark"` или `"webhook"`.
    #[serde(default)]
    pub provider: String,
    /// Переопределение URL API (обязательно для `"webhook"`).
    #[serde(default)]
    pub api_url: String,
    /// Имя переменной окружения с API-ключом провайдера.
    #[serde(default)]
    pub api_key_env: String,
    /// Адрес отправителя, например `"PORF <digest@example.com>"`.
    #[serde(default)]
    pub from: String,
    #[serde(default)]
    pub reply_to: String,
    /// Требовать подтверждение почты (Double Opt-In). По умолчанию `true`, когда email настроен.
    #[serde(default)]
    pub require_confirm: Option<bool>,
}

impl EmailConfig {
    pub fn api_key(&self) -> Option<String> {
        if self.api_key_env.is_empty() {
            return None;
        }
        std::env::var(&self.api_key_env)
            .ok()
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty())
    }

    pub fn is_ready(&self) -> bool {
        !self.from.trim().is_empty()
            && (self.provider == "webhook" && !self.api_url.trim().is_empty()
                || self.api_key().is_some())
    }

    pub fn needs_confirm(&self) -> bool {
        self.require_confirm.unwrap_or(true)
    }
}

fn random_token(prefix: &str, seed: &str) -> String {
    let mut rnd = [0u8; 16];
    let entropy = if let Ok(mut f) = fs::File::open("/dev/urandom")
        && std::io::Read::read_exact(&mut f, &mut rnd).is_ok()
    {
        crate::ops::hex_lower(&rnd)
    } else {
        format!("{}", Local::now().timestamp_nanos_opt().unwrap_or(0))
    };
    digest(&format!("{prefix}:{seed}:{entropy}"))
}

pub fn subscribe(raw_email: &str, require_confirm: bool) -> Result<(String, String, bool)> {
    let email = raw_email.trim().to_ascii_lowercase();
    ensure!(
        email.len() >= 5
            && email.len() <= 200
            && email.contains('@')
            && !email.contains(char::is_whitespace),
        "Укажите корректный email"
    );
    let (_, domain) = email.split_once('@').unwrap_or(("", ""));
    ensure!(
        domain.contains('.') && !domain.starts_with('.') && !domain.ends_with('.'),
        "Укажите корректный домен почты"
    );
    let unsub_token = random_token("unsub", &email);
    let confirm_token = if require_confirm {
        random_token("confirm", &email)
    } else {
        String::new()
    };
    let status = if require_confirm { "pending" } else { "active" };
    let d = crate::db()?;
    d.execute(
        "INSERT INTO subscribers(email,status,token,confirm_token,created_at) VALUES(?1,?2,?3,?4,?5)
         ON CONFLICT(email) DO UPDATE SET status=?2, token=?3, confirm_token=?4",
        rusqlite::params![
            email,
            status,
            unsub_token,
            confirm_token,
            Local::now().timestamp()
        ],
    )?;
    Ok((email, confirm_token, require_confirm))
}

pub fn confirm_subscription(token: &str) -> Result<bool> {
    let t = token.trim();
    if t.is_empty() {
        return Ok(false);
    }
    let d = crate::db()?;
    let n = d.execute(
        "UPDATE subscribers SET status='active', confirm_token='' WHERE confirm_token=? AND status='pending'",
        [t],
    )?;
    Ok(n > 0)
}

pub fn unsubscribe(token: &str) -> Result<bool> {
    let d = crate::db()?;
    let n = d.execute(
        "UPDATE subscribers SET status='unsubscribed' WHERE token=? AND status IN ('active','pending')",
        [token.trim()],
    )?;
    Ok(n > 0)
}

async fn post_email(
    cl: &reqwest::Client,
    em: &EmailConfig,
    to: &str,
    subject: &str,
    html: &str,
    text: &str,
    unsub_url: Option<&str>,
) -> Result<()> {
    let provider = if em.provider.is_empty() {
        "resend"
    } else {
        em.provider.as_str()
    };
    let req = match provider {
        "postmark" => {
            let url = if em.api_url.is_empty() {
                "https://api.postmarkapp.com/email"
            } else {
                em.api_url.as_str()
            };
            let mut r = cl.post(url).json(&json!({
                "From": em.from,
                "To": to,
                "Subject": subject,
                "HtmlBody": html,
                "TextBody": text,
                "ReplyTo": em.reply_to
            }));
            if let Some(k) = em.api_key() {
                r = r.header("X-Postmark-Server-Token", k);
            }
            r
        }
        "webhook" => {
            let mut r = cl.post(em.api_url.trim()).json(&json!({
                "from": em.from,
                "to": to,
                "subject": subject,
                "html": html,
                "text": text,
                "unsubscribe_url": unsub_url.unwrap_or_default()
            }));
            if let Some(k) = em.api_key() {
                r = r.bearer_auth(k);
            }
            r
        }
        _ => {
            let url = if em.api_url.is_empty() {
                "https://api.resend.com/emails"
            } else {
                em.api_url.as_str()
            };
            let mut body = json!({
                "from": em.from,
                "to": [to],
                "subject": subject,
                "html": html,
                "text": text
            });
            if let Some(u) = unsub_url {
                body["headers"] = json!({
                    "List-Unsubscribe": format!("<{u}>"),
                    "List-Unsubscribe-Post": "List-Unsubscribe=One-Click"
                });
            }
            if !em.reply_to.is_empty() {
                body["reply_to"] = json!(em.reply_to);
            }
            let mut r = cl.post(url).json(&body);
            if let Some(k) = em.api_key() {
                r = r.bearer_auth(k);
            }
            r
        }
    };
    let resp = req.send().await?;
    ensure!(
        resp.status().is_success(),
        "HTTP {} — {}",
        resp.status(),
        cut(&resp.text().await.unwrap_or_default(), 200)
    );
    Ok(())
}

pub async fn send_confirm_email(c: &Config, to: &str, confirm_token: &str) -> Result<()> {
    let Some(ref em) = c.email else {
        return Ok(());
    };
    if !em.is_ready() {
        return Ok(());
    }
    let base = {
        let u = c.server.public_url.trim().trim_end_matches('/');
        if u.is_empty() {
            format!("http://{}", c.server.bind)
        } else {
            u.to_owned()
        }
    };
    let link = format!("{base}/subscribe/confirm/{confirm_token}");
    let name_esc = esc(&NAME.to_string());
    let subject = format!("Подтвердите подписку на {NAME}");
    let html = crate::i18n::page(format!(
        r#"<!doctype html><html lang="{LANG}"><body style="font-family:Georgia,serif;background:#fbfaf7;color:#141418;padding:24px"><div style="max-width:560px;margin:0 auto;background:#fff;border:1px solid #e3e0d6;padding:28px"><h2 style="margin:0 0 12px">{name_esc}</h2><p>Нажмите кнопку ниже, чтобы подтвердить подписку на новые выпуски:</p><p style="margin:20px 0"><a href="{link}" style="display:inline-block;padding:10px 18px;background:#4c2fc9;color:#fff;text-decoration:none;border-radius:6px">Подтвердить подписку</a></p><p style="font-size:12px;color:#777">Если вы не запрашивали подписку, просто проигнорируйте это письмо.</p></div></body></html>"#
    ));
    let text = format!("Подтвердите подписку на {NAME}:\n{link}\n");
    let cl = desk::client()?;
    post_email(&cl, em, to, &subject, &html, &text, None).await
}

pub fn subscriber_count() -> usize {
    crate::db()
        .ok()
        .and_then(|d| {
            d.query_row(
                "SELECT count(*) FROM subscribers WHERE status='active'",
                [],
                |r| r.get::<_, i64>(0),
            )
            .ok()
        })
        .unwrap_or(0)
        .max(0) as usize
}

pub fn active_subscribers() -> Result<Vec<(String, String)>> {
    let d = crate::db()?;
    let mut stmt = d.prepare("SELECT email, token FROM subscribers WHERE status='active'")?;
    let rows = stmt
        .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

/// Отправляет выпуск всем активным подписчикам (Resend / Postmark / Webhook).
pub async fn send_email_issue(c: &Config, num: i64, issue: &Issue) -> Result<usize> {
    let Some(ref em) = c.email else {
        return Ok(0);
    };
    if !em.is_ready() {
        return Ok(0);
    }
    let subs = active_subscribers()?;
    if subs.is_empty() {
        return Ok(0);
    }
    let base = {
        let u = c.server.public_url.trim().trim_end_matches('/');
        if u.is_empty() {
            format!("http://{}", c.server.bind)
        } else {
            u.to_owned()
        }
    };
    let subject = format!("{NAME} №{num:03} · {}", issue.title);
    let mut list_html = String::new();
    let mut list_txt = String::new();
    for a in &issue.articles {
        let url = format!("{base}/read/{}", a.id);
        let _ = write!(
            list_html,
            r#"<li style="margin:12px 0"><div style="font-size:11px;text-transform:uppercase;color:#4c2fc9">{}</div><a href="{url}" style="font-size:18px;font-weight:700;color:#141418;text-decoration:none">{}</a><p style="margin:4px 0 0;color:#555;font-size:14px">{}</p></li>"#,
            esc(&a.section),
            esc(&a.story.title),
            esc(&a.story.lead)
        );
        let _ = writeln!(
            list_txt,
            "- [{}] {}\n  {}\n  {url}\n",
            a.section, a.story.title, a.story.lead
        );
    }
    let cl = desk::client()?;
    let mut sent = 0usize;
    let name_esc = esc(&NAME.to_string());
    for (email, token) in subs {
        // Idempotency ledger: skip subscribers who already received this issue.
        let already: bool = crate::db()
            .ok()
            .and_then(|d| {
                d.query_row(
                    "SELECT 1 FROM email_deliveries WHERE issue_num=? AND email=?",
                    rusqlite::params![num, email],
                    |_| Ok(true),
                )
                .ok()
            })
            .unwrap_or(false);
        if already {
            continue;
        }
        let unsub_url = format!("{base}/unsubscribe/{token}");
        let html = crate::i18n::page(format!(
            r#"<!doctype html><html lang="{LANG}"><body style="font-family:Georgia,serif;background:#fbfaf7;color:#141418;padding:24px"><div style="max-width:620px;margin:0 auto;background:#fff;border:1px solid #e3e0d6;padding:28px"><h1 style="margin:0 0 8px;font-size:26px">{name_esc} · №{num:03}</h1><p style="color:#666;margin:0 0 18px">{}</p><p style="font-size:16px;line-height:1.5">{}</p><ul style="list-style:none;padding:0;margin:20px 0">{list_html}</ul><hr style="border:0;border-top:1px solid #e3e0d6;margin:24px 0"><p style="font-size:12px;color:#777">Читать на сайте: <a href="{base}/issue/{num}">{base}/issue/{num}</a> · <a href="{unsub_url}">Отписаться</a></p></div></body></html>"#,
            esc(&issue.title),
            esc(&issue.letter),
        ));
        let text = format!(
            "{NAME} №{num:03} — {}\n\n{}\n\n{list_txt}\nЧитать выпуск: {base}/issue/{num}\nОтписаться: {unsub_url}\n",
            issue.title, issue.letter
        );
        match post_email(&cl, em, &email, &subject, &html, &text, Some(&unsub_url)).await {
            Ok(()) => {
                sent += 1;
                if let Ok(d) = crate::db() {
                    let _ = d.execute(
                        "INSERT OR IGNORE INTO email_deliveries(issue_num,email,sent_at) VALUES(?1,?2,?3)",
                        rusqlite::params![num, email, Local::now().timestamp()],
                    );
                }
            }
            Err(e) => {
                warn!("email", "Сбой доставки {email}: {e:#}");
            }
        }
        // Respect provider rate limits (e.g. Resend 2 req/sec default).
        tokio::time::sleep(std::time::Duration::from_millis(550)).await;
    }
    Ok(sent)
}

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
