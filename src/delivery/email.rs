//! Email-подписки (Double Opt-In, RFC 8058 отписка, сегменты рубрик и идемпотентная доставка).

use crate::profile::{LANG, NAME};
use crate::{Config, cut, digest, esc, net};
use anyhow::{Result, ensure};
use chrono::Local;
use serde::{Deserialize, Serialize};
use serde_json::json;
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
    let cl = net::client()?;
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

/// Отправляет v1.0 Дайджест/Брифинг (`DigestRecord`) всем активным подписчикам с прямой ссылкой `/digest/{slug}`.
pub async fn send_email_digest(c: &Config, digest: &crate::cms::DigestRecord) -> Result<usize> {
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
    let digest_url = format!("{base}/digest/{}", digest.slug);
    let subject = format!("{NAME} · {}", digest.title);
    let cl = net::client()?;
    let mut sent = 0usize;
    let name_esc = esc(&NAME.to_string());
    let body_html = if digest.html.trim().is_empty() {
        format!("<p>{}</p>", esc(&digest.intro))
    } else {
        digest.html.clone()
    };
    let body_txt = if digest.markdown.trim().is_empty() {
        digest.intro.clone()
    } else {
        digest.markdown.clone()
    };
    for (email, token, _) in subs {
        let already: bool = crate::db()
            .ok()
            .and_then(|d| {
                d.query_row(
                    "SELECT 1 FROM digest_deliveries WHERE digest_slug=? AND email=?",
                    rusqlite::params![digest.slug, email],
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
            r#"<!doctype html><html lang="{LANG}"><body style="font-family:Georgia,serif;background:#fbfaf7;color:#141418;padding:24px"><div style="max-width:620px;margin:0 auto;background:#fff;border:1px solid #e3e0d6;padding:28px"><h1 style="margin:0 0 8px;font-size:26px">{name_esc}</h1><p style="color:#666;margin:0 0 18px">{}</p><div>{body_html}</div><hr style="border:0;border-top:1px solid #e3e0d6;margin:24px 0"><p style="font-size:12px;color:#777">Читать брифинг целиком: <a href="{digest_url}">{digest_url}</a> · <a href="{unsub_url}">Отписаться</a></p></div></body></html>"#,
            esc(&digest.title),
        ));
        let text = format!(
            "{NAME} — {}\n\n{body_txt}\n\nЧитать брифинг: {digest_url}\nОтписаться: {unsub_url}\n",
            digest.title
        );
        match post_email(&cl, em, &email, &subject, &html, &text, Some(&unsub_url)).await {
            Ok(()) => {
                sent += 1;
                if let Ok(d) = crate::db() {
                    let _ = d.execute(
                        "INSERT OR IGNORE INTO digest_deliveries(digest_slug,email,sent_at) VALUES(?1,?2,?3)",
                        rusqlite::params![digest.slug, email, Local::now().timestamp()],
                    );
                }
            }
            Err(e) => warn!("email", "Сбой доставки {email}: {e:#}"),
        }
        tokio::time::sleep(std::time::Duration::from_millis(550)).await;
    }
    Ok(sent)
}
