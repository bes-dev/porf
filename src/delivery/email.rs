//! Email-подписки (Double Opt-In, RFC 8058 отписка, сегменты рубрик и идемпотентная доставка).

use crate::profile::{LANG, NAME};
use crate::{Config, Issue, cut, desk, digest, esc};
use anyhow::{Result, ensure};
use chrono::Local;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::fmt::Write as _;
use std::fs;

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

pub fn subscribe_segmented(
    raw_email: &str,
    require_confirm: bool,
    topics: &str,
    cadence: &str,
) -> Result<(String, String, bool)> {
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
    let norm_cadence = match cadence.trim().to_ascii_lowercase().as_str() {
        "daily" => "daily",
        "weekly" => "weekly",
        _ => "issue",
    };
    let clean_topics = cut(topics.trim(), 240);
    let unsub_token = random_token("unsub", &email);
    let confirm_token = if require_confirm {
        random_token("confirm", &email)
    } else {
        String::new()
    };
    let status = if require_confirm { "pending" } else { "active" };
    let d = crate::db()?;
    d.execute(
        "INSERT INTO subscribers(email,status,token,confirm_token,created_at,topics,cadence) VALUES(?1,?2,?3,?4,?5,?6,?7)
         ON CONFLICT(email) DO UPDATE SET status=?2, token=?3, confirm_token=?4, topics=?6, cadence=?7",
        rusqlite::params![
            email,
            status,
            unsub_token,
            confirm_token,
            Local::now().timestamp(),
            clean_topics,
            norm_cadence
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

pub fn active_subscribers() -> Result<Vec<(String, String, String)>> {
    let d = crate::db()?;
    let mut stmt = d.prepare(
        "SELECT email, token, COALESCE(topics,'') FROM subscribers WHERE status='active'",
    )?;
    let rows = stmt
        .query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
            ))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

fn render_issue_lists(base: &str, issue: &Issue, topics_csv: &str) -> (String, String, usize) {
    let filters: Vec<String> = topics_csv
        .split([',', ';'])
        .map(|s| s.trim().to_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    let mut list_html = String::new();
    let mut list_txt = String::new();
    let mut count = 0usize;
    for a in issue.articles.iter().filter(|a| a.is_public()) {
        if !filters.is_empty() {
            let hay = format!("{} {}", a.section, a.story.title).to_lowercase();
            if !filters.iter().any(|f| hay.contains(f)) {
                continue;
            }
        }
        let url = format!("{base}{}", a.canonical_path());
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
        count += 1;
    }
    (list_html, list_txt, count)
}

/// Отправляет выпуск всем активным подписчикам (с учётом сегментов `topics`, Resend / Postmark / Webhook).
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
    let cl = desk::client()?;
    let mut sent = 0usize;
    let name_esc = esc(&NAME.to_string());
    for (email, token, topics_csv) in subs {
        let (list_html, list_txt, matched) = render_issue_lists(&base, issue, &topics_csv);
        if matched == 0 {
            continue;
        }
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
