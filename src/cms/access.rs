//! Ролевой доступ (RBAC scoped API-токены), журнал аудита и идемпотентный кросспостинг.

use super::taxonomy::article_summary_by_id;
use crate::prelude::*;

pub const VALID_ROLES: &[&str] = &[
    "admin",
    "editor",
    "factchecker",
    "reporter",
    "draft_agent",
    "reviewer",
    "api_agent",
    "seismograph",
];

/// Определяет, имеет ли роль право переводить статьи в `published`, менять главную и запускать кросспостинг.
/// Роли `draft_agent`, `reporter` и `factchecker` намеренно ограничены (Separation of Duties на уровне CMS).
pub fn role_can_publish(role: &str) -> bool {
    matches!(role, "admin" | "editor" | "api_agent")
}

/// Роли с правом ставить эпистемический статус `verified / disputed / retracted` на `Claim`.
pub fn role_can_verify_claims(role: &str) -> bool {
    matches!(role, "admin" | "editor" | "factchecker" | "reviewer")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiTokenInfo {
    pub id: String,
    pub label: String,
    pub role: String,
    pub created_at: i64,
    pub last_used_at: i64,
    pub active: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditEntry {
    pub id: i64,
    pub at: i64,
    pub actor: String,
    pub role: String,
    pub action: String,
    pub target: String,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrosspostEntry {
    pub article_id: String,
    pub channel: String,
    pub sent_at: i64,
    pub status: String,
    pub url: String,
}

// =============================== RBAC TOKENS & AUDIT LOG ===============================

pub fn create_api_token(label: &str, role: &str) -> Result<(ApiTokenInfo, String)> {
    ensure!(!label.trim().is_empty(), "Укажите название токена");
    let norm_role = role.trim().to_ascii_lowercase();
    ensure!(
        VALID_ROLES.contains(&norm_role.as_str()),
        "Недопустимая роль '{role}' (разрешены: {})",
        VALID_ROLES.join(", ")
    );
    let mut rnd = [0u8; 24];
    if let Ok(mut f) = fs::File::open("/dev/urandom") {
        let _ = std::io::Read::read_exact(&mut f, &mut rnd);
    } else {
        let fallback = digest(&format!(
            "{label}:{norm_role}:{}",
            Local::now().timestamp_nanos_opt().unwrap_or(0)
        ));
        for (i, b) in fallback.as_bytes().iter().take(24).enumerate() {
            rnd[i] = *b;
        }
    }
    let secret = format!("porf_{}", ops::hex_lower(&rnd));
    let hash = digest(&secret);
    let id = format!("tok-{}", &hash[..12]);
    let now = Local::now().timestamp();
    db()?.execute(
        "INSERT INTO api_tokens(id,label,role,token_hash,created_at,last_used_at,active)
         VALUES(?1,?2,?3,?4,?5,0,1)",
        params![id, cut(label.trim(), 80), norm_role, hash, now],
    )?;
    Ok((
        ApiTokenInfo {
            id,
            label: cut(label.trim(), 80),
            role: norm_role,
            created_at: now,
            last_used_at: 0,
            active: true,
        },
        secret,
    ))
}

/// Проверяет scoped-токен и возвращает `(label, role)` при успехе.
pub fn verify_scoped_token(raw: &str) -> Option<(String, String)> {
    let trimmed = raw.trim();
    if !trimmed.starts_with("porf_") {
        return None;
    }
    let hash = digest(trimmed);
    let d = db().ok()?;
    let found: Option<(String, String, String)> = d
        .query_row(
            "SELECT id,label,role FROM api_tokens WHERE token_hash=? AND active=1",
            [hash],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )
        .optional()
        .ok()?;
    if let Some((id, label, role)) = found {
        let _ = d.execute(
            "UPDATE api_tokens SET last_used_at=?1 WHERE id=?2",
            params![Local::now().timestamp(), id],
        );
        return Some((label, role));
    }
    None
}

pub fn list_api_tokens() -> Result<Vec<ApiTokenInfo>> {
    let d = db()?;
    let mut st = d.prepare(
        "SELECT id,label,role,created_at,last_used_at,active FROM api_tokens ORDER BY created_at DESC",
    )?;
    let rows = st
        .query_map([], |r| {
            Ok(ApiTokenInfo {
                id: r.get(0)?,
                label: r.get(1)?,
                role: r.get(2)?,
                created_at: r.get(3)?,
                last_used_at: r.get(4)?,
                active: r.get::<_, i64>(5)? != 0,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

pub fn revoke_api_token(id: &str) -> Result<()> {
    db()?.execute("UPDATE api_tokens SET active=0 WHERE id=?", [id])?;
    Ok(())
}

pub fn record_audit(actor: &str, role: &str, action: &str, target: &str, detail: &str) {
    if let Ok(d) = db() {
        let _ = d.execute(
            "INSERT INTO audit_log(at,actor,role,action,target,detail) VALUES(?1,?2,?3,?4,?5,?6)",
            params![
                Local::now().timestamp(),
                cut(actor, 80),
                cut(role, 32),
                cut(action, 64),
                cut(target, 120),
                cut(detail, 280),
            ],
        );
    }
}

pub fn recent_audit(limit: usize) -> Result<Vec<AuditEntry>> {
    let d = db()?;
    let mut st = d.prepare(
        "SELECT id,at,actor,role,action,target,detail FROM audit_log ORDER BY id DESC LIMIT ?",
    )?;
    let rows = st
        .query_map([limit as i64], |r| {
            Ok(AuditEntry {
                id: r.get(0)?,
                at: r.get(1)?,
                actor: r.get(2)?,
                role: r.get(3)?,
                action: r.get(4)?,
                target: r.get(5)?,
                detail: r.get(6)?,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

// =============================== P2: CROSS-POSTING ===============================

pub fn list_crossposts(article_id: &str) -> Result<Vec<CrosspostEntry>> {
    let d = db()?;
    let mut st = d.prepare(
        "SELECT article_id,channel,sent_at,status,url FROM crosspost_log WHERE article_id=? ORDER BY sent_at DESC",
    )?;
    let rows = st
        .query_map([article_id], |r| {
            Ok(CrosspostEntry {
                article_id: r.get(0)?,
                channel: r.get(1)?,
                sent_at: r.get(2)?,
                status: r.get(3)?,
                url: r.get(4)?,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

/// Идемпотентно отправляет анонс статьи в Telegram или Webhook с UTM-метками и ссылкой на OG-карточку.
pub async fn crosspost_article(article_id: &str, channel: &str) -> Result<CrosspostEntry> {
    let ch = channel.trim().to_ascii_lowercase();
    ensure!(
        matches!(ch.as_str(), "telegram" | "webhook"),
        "Поддерживаются каналы telegram или webhook"
    );
    let already: Option<CrosspostEntry> = db()?
        .query_row(
            "SELECT article_id,channel,sent_at,status,url FROM crosspost_log WHERE article_id=?1 AND channel=?2",
            params![article_id, ch],
            |r| {
                Ok(CrosspostEntry {
                    article_id: r.get(0)?,
                    channel: r.get(1)?,
                    sent_at: r.get(2)?,
                    status: r.get(3)?,
                    url: r.get(4)?,
                })
            },
        )
        .optional()?;
    if let Some(ex) = already {
        return Ok(ex);
    }

    let summary = article_summary_by_id(article_id)?
        .with_context(|| format!("Опубликованная статья '{article_id}' не найдена"))?;
    let cfg = config()?;
    let base = cfg.server.public_url.trim().trim_end_matches('/');
    let base = if base.is_empty() {
        format!("http://{}", cfg.server.bind)
    } else {
        base.to_owned()
    };
    let utm_url = format!(
        "{base}{}?utm_source={ch}&utm_medium=social&utm_campaign=porf",
        summary.href()
    );
    let og_url = format!("{base}/og/{}.png", summary.id);
    let announcement = format!(
        "{} · {}\n\n{}\n\n{}\n{}",
        NAME, summary.section, summary.title, summary.lead, utm_url
    );

    let client = net::client()?;
    let pub_name = profile::get().name;
    let status = match ch.as_str() {
        "telegram" => {
            let tg = cfg
                .telegram
                .as_ref()
                .context("Не настроен [telegram] в magazine.toml")?;
            let tok = tg
                .token()
                .filter(|t| !t.trim().is_empty())
                .context("Не задан bot_token / bot_token_env в [telegram]")?;
            ensure!(
                !tg.chat_id.trim().is_empty(),
                "Не задан chat_id в [telegram]"
            );
            let resp = client
                .post(format!("https://api.telegram.org/bot{tok}/sendMessage"))
                .json(&json!({
                    "chat_id": tg.chat_id,
                    "text": announcement,
                    "disable_web_page_preview": false
                }))
                .send()
                .await?;
            ensure!(
                resp.status().is_success(),
                "Telegram вернул HTTP {}",
                resp.status()
            );
            "sent".to_owned()
        }
        "webhook" => {
            let url = cfg.alerts.webhook_url.trim();
            ensure!(
                !url.is_empty(),
                "Не настроен alerts.webhook_url в magazine.toml"
            );
            let resp = client
                .post(url)
                .json(&json!({
                    "event": "article_published",
                    "publication": pub_name,
                    "article_id": summary.id,
                    "section": summary.section,
                    "title": summary.title,
                    "lead": summary.lead,
                    "url": utm_url,
                    "og_image": og_url,
                    "text": announcement
                }))
                .send()
                .await?;
            ensure!(
                resp.status().is_success(),
                "Webhook вернул HTTP {}",
                resp.status()
            );
            "sent".to_owned()
        }
        _ => unreachable!(),
    };

    let now = Local::now().timestamp();
    db()?.execute(
        "INSERT OR IGNORE INTO crosspost_log(article_id,channel,sent_at,status,url) VALUES(?1,?2,?3,?4,?5)",
        params![article_id, ch, now, status, utm_url],
    )?;
    record_audit("editor", "editor", "crosspost", article_id, &ch);
    Ok(CrosspostEntry {
        article_id: article_id.to_owned(),
        channel: ch,
        sent_at: now,
        status,
        url: utm_url,
    })
}
