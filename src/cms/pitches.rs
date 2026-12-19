//! Редакционная планёрка (Assignment Desk), Pitch Board и Kill Log для PorfCMS.
//!
//! Хранит все решения Выпускающего стола (`deep_semaform`, `fast_signal`, `update_story`,
//! `watch`, `reject`), даёт планёрке полный контекст (хартия, бюджет дня, сюжеты за 14 дней,
//! активные `storylines`, правила вкуса `kg_taste_diffs`, якорная шкала, кандидаты Seismograph)
//! и диспатчит утверждённые питчи в Millwright с откалиброванной значимостью и углом подачи.

use super::{
    get_autonomy_policy, list_public_stream, list_taste_diffs, normalize_significance,
    record_audit, save_taste_rule,
};
use crate::prelude::*;
use sha2::{Digest as _, Sha256};
use std::collections::HashSet;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PitchRecord {
    pub id: String,
    pub session_id: String,
    pub candidate_id: String,
    pub title: String,
    pub lead_url: String,
    pub archetype: String,
    pub decision: String,
    pub significance: f64,
    pub impact_score: f64,
    pub evidence_score: f64,
    pub novelty_score: f64,
    pub angle: String,
    pub reason: String,
    pub target_story_id: String,
    pub storyline_slug: String,
    pub primary_urls: Vec<String>,
    pub entities: Vec<String>,
    pub status: String,
    pub millwright_order_id: String,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PitchInput {
    #[serde(default)]
    pub session_id: String,
    #[serde(default)]
    pub candidate_id: String,
    pub title: String,
    #[serde(default)]
    pub lead_url: String,
    #[serde(default)]
    pub archetype: String,
    #[serde(default)]
    pub decision: String,
    #[serde(default)]
    pub significance: f64,
    #[serde(default)]
    pub impact_score: f64,
    #[serde(default)]
    pub evidence_score: f64,
    #[serde(default)]
    pub novelty_score: f64,
    #[serde(default)]
    pub angle: String,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub target_story_id: String,
    #[serde(default)]
    pub storyline_slug: String,
    #[serde(default)]
    pub primary_urls: Vec<String>,
    #[serde(default)]
    pub entities: Vec<String>,
}

pub fn ensure_pitches_schema(d: &Connection) -> Result<()> {
    d.execute_batch(
        "CREATE TABLE IF NOT EXISTS pitches(
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL DEFAULT '',
            candidate_id TEXT NOT NULL DEFAULT '',
            title TEXT NOT NULL,
            lead_url TEXT NOT NULL DEFAULT '',
            archetype TEXT NOT NULL DEFAULT 'other',
            decision TEXT NOT NULL DEFAULT 'reject',
            significance REAL NOT NULL DEFAULT 0.0,
            impact_score REAL NOT NULL DEFAULT 0.0,
            evidence_score REAL NOT NULL DEFAULT 0.0,
            novelty_score REAL NOT NULL DEFAULT 0.0,
            angle TEXT NOT NULL DEFAULT '',
            reason TEXT NOT NULL DEFAULT '',
            target_story_id TEXT NOT NULL DEFAULT '',
            storyline_slug TEXT NOT NULL DEFAULT '',
            primary_urls_json TEXT NOT NULL DEFAULT '[]',
            entities_json TEXT NOT NULL DEFAULT '[]',
            status TEXT NOT NULL DEFAULT 'proposed',
            millwright_order_id TEXT NOT NULL DEFAULT '',
            created_at INTEGER NOT NULL,
            updated_at INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_pitches_created ON pitches(created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_pitches_decision ON pitches(decision, status, created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_pitches_candidate ON pitches(candidate_id);",
    )?;
    Ok(())
}

pub fn normalize_decision(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "deep_semaform" | "deep_dive" | "deep" => "deep_semaform",
        "fast_signal" | "signal" | "fast" => "fast_signal",
        "update_story" | "update" | "living_update" => "update_story",
        "watch" | "monitor" | "needs_primary_source" => "watch",
        _ => "reject",
    }
}

pub fn normalize_archetype(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "model_or_product_release" | "release" | "model_release" | "major_launch" => {
            "model_or_product_release"
        }
        "research_breakthrough" | "research" | "paper" => "research_breakthrough",
        "security_incident" | "security" | "incident" | "crisis" => "security_incident",
        "ecosystem_shift" | "ecosystem" | "market_policy_shift" => "ecosystem_shift",
        "phenomenon_or_trend" | "phenomenon" | "trend_synthesis" | "cultural_shift" => {
            "phenomenon_or_trend"
        }
        "primary_essay" | "essay" | "debate" => "primary_essay",
        "minor_patch" | "patch" | "bugfix" => "minor_patch",
        "pr_case_study" | "pr" | "marketing" => "pr_case_study",
        "unverified_rumor" | "rumor" => "unverified_rumor",
        "secondary_rehash" | "rehash" => "secondary_rehash",
        "duplicate" | "dup" => "duplicate",
        "out_of_scope" | "off_topic" => "out_of_scope",
        _ => "other",
    }
}

pub fn archetype_label_ru(archetype: &str) -> &'static str {
    match archetype {
        "model_or_product_release" => "Крупный релиз / запуск",
        "research_breakthrough" => "Исследование / открытие",
        "security_incident" => "Инцидент / кризис",
        "ecosystem_shift" => "Сдвиг рынка / правил",
        "phenomenon_or_trend" => "Феномен / синтез тренда",
        "primary_essay" => "Сильный первоисточник / эссе",
        "minor_patch" => "Минорный патч / мелочь",
        "pr_case_study" => "PR / маркетинг",
        "unverified_rumor" => "Слух без источника",
        "secondary_rehash" => "Вторичный пересказ",
        "duplicate" => "Дубль",
        "out_of_scope" => "Вне тематики издания",
        _ => "Другое",
    }
}

pub fn decision_label_ru(decision: &str) -> &'static str {
    match decision {
        "deep_semaform" => "Глубокий разбор",
        "fast_signal" => "Сигнал",
        "update_story" => "Апдейт сюжета",
        "watch" => "Наблюдение",
        _ => "Отклонён",
    }
}

fn pitch_from_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<PitchRecord> {
    let urls_raw: String = r.get(15)?;
    let ents_raw: String = r.get(16)?;
    Ok(PitchRecord {
        id: r.get(0)?,
        session_id: r.get(1)?,
        candidate_id: r.get(2)?,
        title: r.get(3)?,
        lead_url: r.get(4)?,
        archetype: r.get(5)?,
        decision: r.get(6)?,
        significance: r.get(7)?,
        impact_score: r.get(8)?,
        evidence_score: r.get(9)?,
        novelty_score: r.get(10)?,
        angle: r.get(11)?,
        reason: r.get(12)?,
        target_story_id: r.get(13)?,
        storyline_slug: r.get(14)?,
        primary_urls: serde_json::from_str(&urls_raw).unwrap_or_default(),
        entities: serde_json::from_str(&ents_raw).unwrap_or_default(),
        status: r.get(17)?,
        millwright_order_id: r.get(18)?,
        created_at: r.get(19)?,
        updated_at: r.get(20)?,
    })
}

pub fn record_pitch(input: PitchInput) -> Result<PitchRecord> {
    let title = input.title.trim();
    ensure!(!title.is_empty(), "Заголовок питча не может быть пустым");
    let decision = normalize_decision(&input.decision);
    let archetype = normalize_archetype(&input.archetype);
    let sig = normalize_significance(input.significance);
    let impact = normalize_significance(input.impact_score);
    let evidence = normalize_significance(input.evidence_score);
    let novelty = normalize_significance(input.novelty_score);

    // Hard anti-churnalism guardrail: PR/minor_patch/duplicate/out_of_scope/secondary_rehash can NEVER become publishable pitches
    let forbidden_archetype = matches!(
        archetype,
        "minor_patch"
            | "pr_case_study"
            | "unverified_rumor"
            | "secondary_rehash"
            | "duplicate"
            | "out_of_scope"
    );
    let (decision, status) = if decision == "reject"
        || (forbidden_archetype && matches!(decision, "deep_semaform" | "fast_signal" | "update_story"))
    {
        ("reject", "killed")
    } else if decision == "watch" {
        ("watch", "watching")
    } else {
        let policy = get_autonomy_policy();
        let auto = match decision {
            "deep_semaform" => policy.auto_publish_deep_dives,
            _ => policy.auto_publish_signals,
        };
        if auto {
            (decision, "approved")
        } else {
            (decision, "proposed")
        }
    };

    let now = Local::now().timestamp();
    let cand = input.candidate_id.trim();
    let id_seed = if !cand.is_empty() {
        format!("ptc:{cand}")
    } else {
        format!("ptc:{}:{now}", title.to_lowercase())
    };
    let hash = format!("{:x}", Sha256::digest(id_seed.as_bytes()));
    let id = format!("ptc-{}", &hash[..12]);

    let mut urls: Vec<String> = input
        .primary_urls
        .into_iter()
        .map(|u| u.trim().to_owned())
        .filter(|u| u.starts_with("http://") || u.starts_with("https://"))
        .collect();
    if urls.is_empty()
        && (input.lead_url.starts_with("http://") || input.lead_url.starts_with("https://"))
    {
        urls.push(input.lead_url.trim().to_owned());
    }
    let ents: Vec<String> = input
        .entities
        .into_iter()
        .map(|e| e.trim().to_owned())
        .filter(|e| !e.is_empty())
        .collect();

    let urls_json = serde_json::to_string(&urls)?;
    let ents_json = serde_json::to_string(&ents)?;

    let d = db()?;
    d.execute(
        "INSERT INTO pitches(
            id, session_id, candidate_id, title, lead_url, archetype, decision,
            significance, impact_score, evidence_score, novelty_score,
            angle, reason, target_story_id, storyline_slug,
            primary_urls_json, entities_json, status, millwright_order_id, created_at, updated_at
         ) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,'',?19,?19)
         ON CONFLICT(id) DO UPDATE SET
            session_id=excluded.session_id,
            title=excluded.title,
            lead_url=excluded.lead_url,
            archetype=excluded.archetype,
            decision=excluded.decision,
            significance=excluded.significance,
            impact_score=excluded.impact_score,
            evidence_score=excluded.evidence_score,
            novelty_score=excluded.novelty_score,
            angle=excluded.angle,
            reason=excluded.reason,
            target_story_id=excluded.target_story_id,
            storyline_slug=excluded.storyline_slug,
            primary_urls_json=excluded.primary_urls_json,
            entities_json=excluded.entities_json,
            status=CASE WHEN pitches.status IN ('dispatched','published','rejected_by_human') THEN pitches.status ELSE excluded.status END,
            updated_at=excluded.updated_at",
        params![
            id,
            input.session_id.trim(),
            cand,
            cut(title, 220),
            cut(input.lead_url.trim(), 500),
            archetype,
            decision,
            sig,
            impact,
            evidence,
            novelty,
            cut(input.angle.trim(), 400),
            cut(input.reason.trim(), 400),
            input.target_story_id.trim(),
            input.storyline_slug.trim(),
            urls_json,
            ents_json,
            status,
            now
        ],
    )?;

    get_pitch(&id)?.with_context(|| format!("Не удалось прочитать питч {id}"))
}

pub fn get_pitch(id: &str) -> Result<Option<PitchRecord>> {
    let d = db()?;
    Ok(d.query_row(
        "SELECT id,session_id,candidate_id,title,lead_url,archetype,decision,
                significance,impact_score,evidence_score,novelty_score,
                angle,reason,target_story_id,storyline_slug,
                primary_urls_json,entities_json,status,millwright_order_id,created_at,updated_at
         FROM pitches WHERE id=?",
        [id],
        pitch_from_row,
    )
    .optional()?)
}

pub fn list_pitches(
    decision_filter: &str,
    status_filter: &str,
    limit: usize,
) -> Result<Vec<PitchRecord>> {
    let d = db()?;
    let lim = limit.clamp(1, 200) as i64;
    let mut st = d.prepare(
        "SELECT id,session_id,candidate_id,title,lead_url,archetype,decision,
                significance,impact_score,evidence_score,novelty_score,
                angle,reason,target_story_id,storyline_slug,
                primary_urls_json,entities_json,status,millwright_order_id,created_at,updated_at
         FROM pitches
         WHERE (?1='' OR decision=?1) AND (?2='' OR status=?2)
         ORDER BY created_at DESC LIMIT ?3",
    )?;
    let rows = st
        .query_map(params![decision_filter, status_filter, lim], pitch_from_row)?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

pub fn update_pitch_status(
    id: &str,
    new_status: &str,
    order_id: &str,
    human_reason: &str,
) -> Result<PitchRecord> {
    let cur = get_pitch(id)?.with_context(|| format!("Питч '{id}' не найден"))?;
    let status = match new_status.trim().to_ascii_lowercase().as_str() {
        "proposed" => "proposed",
        "approved" => "approved",
        "dispatched" => "dispatched",
        "published" => "published",
        "watching" => "watching",
        "rejected_by_human" => "rejected_by_human",
        "killed" => "killed",
        other => bail!("Неизвестный статус питча: {other}"),
    };
    let now = Local::now().timestamp();
    let d = db()?;
    let merged_reason = if human_reason.trim().is_empty() {
        cur.reason.clone()
    } else {
        cut(human_reason.trim(), 400)
    };
    let merged_order = if order_id.trim().is_empty() {
        cur.millwright_order_id.clone()
    } else {
        order_id.trim().to_owned()
    };
    d.execute(
        "UPDATE pitches SET status=?1, millwright_order_id=?2, reason=?3, updated_at=?4 WHERE id=?5",
        params![status, merged_order, merged_reason, now, id],
    )?;
    drop(d);
    if status == "rejected_by_human" && !human_reason.trim().is_empty() {
        let rule = format!(
            "Отклонять похожие питчи («{}», архетип {}): {}",
            cut(&cur.title, 80),
            cur.archetype,
            human_reason.trim()
        );
        let _ = save_taste_rule(id, &rule);
    }
    record_audit("desk", "editor", "pitch_status", id, status);
    get_pitch(id)?.with_context(|| format!("Питч '{id}' не найден"))
}

/// Загружает свежий пул кластеризованных событий-кандидатов из Seismograph (`GET /api/v1/candidates`).
pub async fn fetch_seismograph_candidates(
    window_hours: i64,
    limit: usize,
) -> Vec<serde_json::Value> {
    let seismo_url = config()
        .ok()
        .and_then(|c| c.pulse)
        .map(|p| p.seismograph_url.trim().trim_end_matches('/').to_owned())
        .unwrap_or_default();
    if seismo_url.is_empty() {
        return Vec::new();
    }
    let url = format!(
        "{seismo_url}/api/v1/candidates?window_hours={}&limit={}",
        window_hours.clamp(1, 168),
        limit.clamp(1, 80)
    );
    let client = match reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .build()
    {
        Ok(c) => c,
        Err(_) => return Vec::new(),
    };
    let mut req = client.get(&url);
    if let Ok(tok) = std::env::var("SEISMOGRAPH_API_TOKEN")
        && !tok.trim().is_empty()
    {
        req = req.bearer_auth(tok.trim());
    }
    match req.send().await {
        Ok(r) if r.status().is_success() => r
            .json::<serde_json::Value>()
            .await
            .ok()
            .and_then(|v| v["candidates"].as_array().cloned())
            .unwrap_or_default(),
        _ => Vec::new(),
    }
}

/// Собирает полный контекст для взрослой Редакционной планёрки (Assignment Desk):
/// хартия, дневной бюджет, статьи за 14 дней, активные `storylines`, история питчей за 72ч,
/// правила вкуса (`kg_taste_diffs`), фиксированная якорная рубрика и кандидаты Seismograph.
pub fn build_editorial_context(
    window_hours: i64,
    candidates: Vec<serde_json::Value>,
) -> Result<serde_json::Value> {
    let cfg = config()?;
    let policy = get_autonomy_policy();
    let today = Local::now().date_naive().to_string();
    let now = Local::now().timestamp();
    let start_of_day = now - (now.rem_euclid(86400));

    let stream = list_public_stream(60).unwrap_or_default();
    let cutoff_14d = now - 14 * 86400;
    let recent_stories: Vec<serde_json::Value> = stream
        .iter()
        .filter(|e| e.updated_ts >= cutoff_14d)
        .take(35)
        .map(|e| {
            let day = chrono::DateTime::from_timestamp(e.updated_ts, 0)
                .map(|d| d.format("%Y-%m-%d").to_string())
                .unwrap_or_else(|| today.clone());
            json!({
                "id": e.article.id,
                "slug": e.article.slug,
                "title": e.article.story.title,
                "section": e.article.section,
                "format": e.article.effective_format(),
                "significance": normalize_significance(e.article.significance),
                "day": day,
                "status": e.article.status,
            })
        })
        .collect();

    let published_today_total = stream.iter().filter(|e| e.updated_ts >= start_of_day).count();
    let published_today_deep = stream
        .iter()
        .filter(|e| e.updated_ts >= start_of_day && e.article.effective_format() == "deep_dive")
        .count();
    let published_today_signals = stream
        .iter()
        .filter(|e| e.updated_ts >= start_of_day && e.article.effective_format() != "deep_dive")
        .count();

    let d = db()?;
    let active_storylines: Vec<serde_json::Value> = d
        .prepare("SELECT slug, title, summary, status FROM storylines WHERE status='active' ORDER BY updated_at DESC LIMIT 20")
        .and_then(|mut st| {
            let rows = st.query_map([], |r| {
                Ok(json!({
                    "slug": r.get::<_, String>(0)?,
                    "title": r.get::<_, String>(1)?,
                    "summary": r.get::<_, String>(2)?,
                    "status": r.get::<_, String>(3)?,
                }))
            })?;
            rows.collect::<rusqlite::Result<Vec<_>>>()
        })
        .unwrap_or_default();
    drop(d);

    let cutoff_72h = now - 72 * 3600;
    let recent_pitches = list_pitches("", "", 80).unwrap_or_default();
    let mut decided_ids: HashSet<String> = HashSet::new();
    let recent_pitches_json: Vec<serde_json::Value> = recent_pitches
        .into_iter()
        .filter(|p| p.created_at >= cutoff_72h)
        .map(|p| {
            if !p.candidate_id.is_empty() && p.status != "watching" {
                decided_ids.insert(p.candidate_id.clone());
            }
            json!({
                "id": p.id,
                "candidate_id": p.candidate_id,
                "title": p.title,
                "archetype": p.archetype,
                "decision": p.decision,
                "status": p.status,
                "significance": p.significance,
                "reason": p.reason,
            })
        })
        .collect();

    let taste_rules: Vec<String> = list_taste_diffs(20)
        .unwrap_or_default()
        .into_iter()
        .map(|t| t.extracted_rule)
        .filter(|r| !r.trim().is_empty())
        .collect();

    let filtered_candidates: Vec<serde_json::Value> = candidates
        .into_iter()
        .filter(|c| {
            let cid = c["id"].as_str().unwrap_or("");
            cid.is_empty() || !decided_ids.contains(cid)
        })
        .take(45)
        .map(|c| {
            json!({
                "candidate_id": c["id"],
                "title": c["title"],
                "summary": cut(c["summary"].as_str().unwrap_or(""), 260),
                "lead_url": c["lead_url"],
                "radar_magnitude": c["magnitude"],
                "unique_stations": c["unique_stations"],
                "domains": c["domains"],
                "tiers": c["tiers"],
                "entities": c["entities"],
                "sample_titles": c["sample_titles"],
            })
        })
        .collect();

    Ok(json!({
        "today": today,
        "window_hours": window_hours,
        "domain_charter": {
            "niche": cfg.domain.niche,
            "target_audience": cfg.domain.audience,
            "primary_sources": cfg.domain.primary_sources,
            "out_of_scope": cfg.domain.out_of_scope,
            "tracked_entities": cfg.domain.tracked_entities,
            "sections": cfg.sections,
        },
        "autonomy_policy": {
            "auto_publish_signals": policy.auto_publish_signals,
            "auto_publish_deep_dives": policy.auto_publish_deep_dives,
        },
        "daily_budget": {
            "max_deep_dives_per_day": 1,
            "max_signals_per_day": 4,
            "published_today_total": published_today_total,
            "published_today_deep": published_today_deep,
            "published_today_signals": published_today_signals,
            "silence_policy": "Если среди кандидатов нет событий с откалиброванной значимостью >= 5.5 — утверждай 0 питчей. Право на тишину важнее шума."
        },
        "anchored_rubric": {
            "9.0_to_10.0": "Смена парадигмы в нише издания: исторический прорыв, фундаментальный передел рынка, критический кризис или регуляторный поворот глобального масштаба.",
            "7.0_to_8.5": "Крупный самостоятельный запуск, новый стандарт, значимое культурное/экономическое явление или убедительная связка 2–4 событий, складывающаяся в структурный сдвиг → deep_semaform (большой разбор / эссе) или сильный fast_signal.",
            "5.5_to_6.9": "Сильное проверяемое исследование с данными, заметный релиз или шаг ключевого игрока, важное выступление/эссе первоисточника → fast_signal (колонка) или update_story.",
            "3.0_to_4.5": "Рутинное инкрементальное обновление, мелкий патч с 2–3 правками, локальная новость без последствий шире одного дня → reject (minor_patch) или watch.",
            "0.0_to_2.5": "Корпоративный PR/маркетинг, шум без подтверждённых фактов, вторичный пересказ без первоисточника, вне тематики издания → жёсткий reject."
        },
        "valid_archetypes": [
            "model_or_product_release",
            "research_breakthrough",
            "security_incident",
            "ecosystem_shift",
            "phenomenon_or_trend",
            "primary_essay",
            "minor_patch",
            "pr_case_study",
            "unverified_rumor",
            "secondary_rehash",
            "duplicate",
            "out_of_scope"
        ],
        "recent_stories_14d": recent_stories,
        "active_storylines": active_storylines,
        "recent_pitches_72h": recent_pitches_json,
        "taste_rules": taste_rules,
        "candidates_count": filtered_candidates.len(),
        "candidates": filtered_candidates,
    }))
}

/// Определяет базовый URL Millwright из `MILLWRIGHT_URL` или настроенного webhook-а.
pub fn resolve_millwright_url() -> Option<String> {
    std::env::var("MILLWRIGHT_URL")
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_owned())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            super::list_webhooks().ok().and_then(|list| {
                list.into_iter().find_map(|w| {
                    let u = w.url.trim();
                    u.find("/api/").map(|idx| u[..idx].trim_end_matches('/').to_owned())
                })
            })
        })
}

/// Отправляет утверждённый питч в Millwright (`porf-deep-semaform` или `porf-fast-signal`)
/// с зафиксированной планёркой значимостью, углом подачи и первоисточниками.
pub async fn dispatch_pitch_to_millwright(pitch: &PitchRecord) -> Result<String> {
    let cfg = config()?;
    let mw_url = resolve_millwright_url()
        .context("URL Millwright не настроен (укажите MILLWRIGHT_URL или webhook на /desk/webhooks)")?;
    let outlet = if !cfg.server.public_url.trim().is_empty() {
        cfg.server.public_url.trim().trim_end_matches('/').to_owned()
    } else {
        format!("http://{}", cfg.server.bind)
    };
    let graph_id = match pitch.decision.as_str() {
        "deep_semaform" => "porf-deep-semaform",
        "fast_signal" | "update_story" => "porf-fast-signal",
        other => bail!("Питч с решением '{other}' нельзя отправить репортёру"),
    };
    let priority: i64 = if pitch.decision == "deep_semaform" {
        90
    } else if pitch.significance >= 7.0 {
        80
    } else {
        65
    };
    let payload = json!({
        "graph_id": graph_id,
        "title": format!("[Pitch M{:.1}] {}", pitch.significance, cut(&pitch.title, 110)),
        "idempotency_key": format!("pitch:{}:{}", pitch.id, Local::now().timestamp()),
        "priority": priority,
        "inputs": {
            "outlet": outlet,
            "pitch_id": pitch.id,
            "topic": pitch.title,
            "url": pitch.lead_url,
            "primary_urls": pitch.primary_urls,
            "angle": pitch.angle,
            "archetype": pitch.archetype,
            "calibrated_significance": pitch.significance,
            "target_story_id": pitch.target_story_id,
            "storyline_slug": pitch.storyline_slug,
            "entities": pitch.entities,
        }
    });
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(12))
        .build()?;
    let mut req = client.post(format!("{mw_url}/api/orders")).json(&payload);
    if let Ok(tok) = std::env::var("MILLWRIGHT_API_TOKEN")
        && !tok.trim().is_empty()
    {
        req = req.bearer_auth(tok.trim());
    }
    let resp = req.send().await.context("Нет связи с Millwright")?;
    if !resp.status().is_success() {
        let code = resp.status();
        let body = resp.text().await.unwrap_or_default();
        bail!("Millwright вернул HTTP {code}: {}", cut(&body, 200));
    }
    let body: serde_json::Value = resp.json().await.unwrap_or_default();
    let order_id = body["id"]
        .as_str()
        .or_else(|| body["order"]["id"].as_str())
        .unwrap_or("dispatched")
        .to_owned();
    update_pitch_status(&pitch.id, "dispatched", &order_id, "")?;
    Ok(order_id)
}

async fn find_active_millwright_order(
    client: &reqwest::Client,
    mw_url: &str,
    graph_id: &str,
) -> Option<String> {
    let mut req = client.get(format!("{mw_url}/api/orders"));
    if let Ok(tok) = std::env::var("MILLWRIGHT_API_TOKEN")
        && !tok.trim().is_empty()
    {
        req = req.bearer_auth(tok.trim());
    }
    let resp = req.send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let orders: Vec<serde_json::Value> = resp.json().await.ok()?;
    orders.into_iter().find_map(|o| {
        if o["graph_id"].as_str() == Some(graph_id)
            && matches!(o["status"].as_str(), Some("running" | "queued"))
        {
            o["id"].as_str().map(str::to_owned)
        } else {
            None
        }
    })
}

/// Запускает сессию Редакционной планёрки (`porf-editorial-desk`) в Millwright.
/// Если планёрка уже выполняется или стоит в очереди, возвращает существующий order_id.
pub async fn trigger_editorial_desk(mode: &str, trigger_topic: &str) -> Result<String> {
    let cfg = config()?;
    let mw_url = resolve_millwright_url()
        .context("URL Millwright не настроен (укажите MILLWRIGHT_URL или webhook на /desk/webhooks)")?;
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(12))
        .build()?;
    if let Some(existing_id) =
        find_active_millwright_order(&client, &mw_url, "porf-editorial-desk").await
    {
        return Ok(existing_id);
    }
    let outlet = if !cfg.server.public_url.trim().is_empty() {
        cfg.server.public_url.trim().trim_end_matches('/').to_owned()
    } else {
        format!("http://{}", cfg.server.bind)
    };
    let now = Local::now().timestamp();
    let slot = now / 900; // 15-min idempotency window for manual/scheduled triggers
    let title = if trigger_topic.trim().is_empty() {
        format!("Редакционная планёрка ({mode})")
    } else {
        format!("Планёрка [{mode}]: {}", cut(trigger_topic.trim(), 90))
    };
    let payload = json!({
        "graph_id": "porf-editorial-desk",
        "title": title,
        "idempotency_key": format!("desk:{mode}:{slot}"),
        "priority": if mode == "interrupt" { 95 } else { 75 },
        "inputs": {
            "outlet": outlet,
            "mode": mode,
            "topic": trigger_topic.trim(),
            "window_hours": 48,
        }
    });
    let mut req = client.post(format!("{mw_url}/api/orders")).json(&payload);
    if let Ok(tok) = std::env::var("MILLWRIGHT_API_TOKEN")
        && !tok.trim().is_empty()
    {
        req = req.bearer_auth(tok.trim());
    }
    let resp = req.send().await.context("Нет связи с Millwright")?;
    if !resp.status().is_success() {
        let code = resp.status();
        let body = resp.text().await.unwrap_or_default();
        bail!("Millwright вернул HTTP {code}: {}", cut(&body, 200));
    }
    let body: serde_json::Value = resp.json().await.unwrap_or_default();
    Ok(body["id"]
        .as_str()
        .or_else(|| body["order"]["id"].as_str())
        .unwrap_or("queued")
        .to_owned())
}

/// Запускает фабрику разведки и чистки источников (`seismo-source-hunter`) в Millwright.
pub async fn trigger_source_hunter(mode: &str) -> Result<String> {
    let cfg = config()?;
    let mw_url = resolve_millwright_url()
        .context("URL Millwright не настроен (укажите MILLWRIGHT_URL или webhook на /desk/webhooks)")?;
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(12))
        .build()?;
    if let Some(existing_id) =
        find_active_millwright_order(&client, &mw_url, "seismo-source-hunter").await
    {
        return Ok(existing_id);
    }
    let outlet = if !cfg.server.public_url.trim().is_empty() {
        cfg.server.public_url.trim().trim_end_matches('/').to_owned()
    } else {
        format!("http://{}", cfg.server.bind)
    };
    let now = Local::now().timestamp();
    let slot = now / 900;
    let payload = json!({
        "graph_id": "seismo-source-hunter",
        "title": format!("Разведка источников радара ({mode})"),
        "idempotency_key": format!("hunt:{mode}:{slot}"),
        "priority": 40,
        "inputs": {
            "outlet": outlet,
            "mode": mode,
            "max_additions": 5,
        }
    });
    let mut req = client.post(format!("{mw_url}/api/orders")).json(&payload);
    if let Ok(tok) = std::env::var("MILLWRIGHT_API_TOKEN")
        && !tok.trim().is_empty()
    {
        req = req.bearer_auth(tok.trim());
    }
    let resp = req.send().await.context("Нет связи с Millwright")?;
    if !resp.status().is_success() {
        let code = resp.status();
        let body = resp.text().await.unwrap_or_default();
        bail!("Millwright вернул HTTP {code}: {}", cut(&body, 200));
    }
    let body: serde_json::Value = resp.json().await.unwrap_or_default();
    Ok(body["id"]
        .as_str()
        .or_else(|| body["order"]["id"].as_str())
        .unwrap_or("queued")
        .to_owned())
}

fn resolve_seismograph_url() -> Result<String> {
    let url = config()?
        .pulse
        .map(|p| p.seismograph_url.trim().trim_end_matches('/').to_owned())
        .unwrap_or_default();
    ensure!(
        !url.is_empty(),
        "Seismograph не настроен в [pulse].seismograph_url"
    );
    Ok(url)
}

fn seismo_auth(req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
    if let Ok(tok) = std::env::var("SEISMOGRAPH_API_TOKEN")
        && !tok.trim().is_empty()
    {
        req.bearer_auth(tok.trim())
    } else {
        req
    }
}

/// Возвращает список текущих станций Seismograph (здоровье + динамически добавленные `managed_stations`).
pub async fn radar_list_stations() -> Result<serde_json::Value> {
    let base = resolve_seismograph_url()?;
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(12))
        .build()?;
    let (h_res, m_res) = tokio::join!(
        seismo_auth(client.get(format!("{base}/api/stations"))).send(),
        seismo_auth(client.get(format!("{base}/api/managed-stations"))).send()
    );
    let health: serde_json::Value = match h_res {
        Ok(r) if r.status().is_success() => r.json().await.unwrap_or_else(|_| json!([])),
        Ok(r) => bail!("Seismograph /api/stations вернул HTTP {}", r.status()),
        Err(e) => bail!("Нет связи с Seismograph: {e}"),
    };
    let managed: serde_json::Value = match m_res {
        Ok(r) if r.status().is_success() => r.json().await.unwrap_or_else(|_| json!([])),
        _ => json!([]),
    };
    Ok(json!({
        "seismograph_url": base,
        "station_health": health,
        "managed_stations": managed,
        "supported_kinds": ["rss", "reddit", "bluesky", "telegram", "github_releases", "arxiv", "openalex", "hackernews", "json_api", "page_diff"]
    }))
}

/// Живая проверка источника-кандидата через Seismograph (`POST /api/stations/probe`).
pub async fn radar_probe_station(body: &serde_json::Value) -> Result<serde_json::Value> {
    let base = resolve_seismograph_url()?;
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(25))
        .build()?;
    let resp = seismo_auth(client.post(format!("{base}/api/stations/probe")).json(body))
        .send()
        .await
        .context("Нет связи с Seismograph")?;
    let status = resp.status();
    let val: serde_json::Value = resp
        .json()
        .await
        .unwrap_or_else(|_| json!({ "ok": false, "error": format!("HTTP {status}") }));
    Ok(val)
}

/// Добавляет проверенную станцию в `managed_stations` Seismograph (`POST /api/stations`).
pub async fn radar_add_station(body: &serde_json::Value) -> Result<serde_json::Value> {
    let base = resolve_seismograph_url()?;
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(25))
        .build()?;
    let resp = seismo_auth(client.post(format!("{base}/api/stations")).json(body))
        .send()
        .await
        .context("Нет связи с Seismograph")?;
    let status = resp.status();
    let val: serde_json::Value = resp
        .json()
        .await
        .unwrap_or_else(|_| json!({ "ok": false, "error": format!("HTTP {status}") }));
    if !status.is_success() {
        let err = val["error"]
            .as_str()
            .unwrap_or("Ошибка добавления станции в Seismograph");
        bail!("{err} (HTTP {status})");
    }
    record_audit(
        "radar",
        "editor",
        "station_added",
        val["station"]["id"].as_str().unwrap_or(""),
        val["station"]["target"].as_str().unwrap_or(""),
    );
    Ok(val)
}

/// Удаляет динамическую станцию из Seismograph (`DELETE /api/stations/{id}`).
pub async fn radar_delete_station(id: &str) -> Result<serde_json::Value> {
    let sid = id.trim();
    ensure!(!sid.is_empty(), "Укажите id станции");
    let base = resolve_seismograph_url()?;
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(12))
        .build()?;
    let resp = seismo_auth(client.delete(format!("{base}/api/stations/{sid}")))
        .send()
        .await
        .context("Нет связи с Seismograph")?;
    let status = resp.status();
    let val: serde_json::Value = resp
        .json()
        .await
        .unwrap_or_else(|_| json!({ "id": sid, "deleted": false }));
    if !status.is_success() {
        bail!("Seismograph DELETE /api/stations/{sid} вернул HTTP {status}");
    }
    record_audit("radar", "editor", "station_deleted", sid, "");
    Ok(val)
}
