//! AI-Native Knowledge Graph & Epistemic Gatekeeper для PorfCMS v1.0.
//!
//! Первоклассные сущности `Source Vault → Quotes → Claims → Stories → Entities`,
//! серверный контроль достоверности («No Quote — No Claim»),
//! политика автономии публикаций (`auto_publish_signals` / `auto_publish_deep_dives`)
//! и Петля вкуса (`Taste Diffs`).

use super::{fire_webhook_event, record_audit};
use crate::prelude::*;
use rusqlite::OptionalExtension;
use sha2::{Digest as _, Sha256};
use std::collections::HashSet;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceRecord {
    pub id: String,
    pub canonical_url: String,
    pub domain: String,
    pub source_type: String,
    pub tier: u8,
    pub title: String,
    pub published_at: String,
    pub fetched_at: i64,
    pub content_sha256: String,
    pub snapshot_excerpt: String,
    #[serde(default)]
    pub quote_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuoteRecord {
    pub id: String,
    pub source_id: String,
    pub verbatim_text: String,
    pub context_locator: String,
    pub extracted_at: i64,
    #[serde(default)]
    pub source_url: String,
    #[serde(default)]
    pub source_title: String,
    #[serde(default)]
    pub source_domain: String,
    #[serde(default)]
    pub source_tier: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClaimRecord {
    pub id: String,
    pub statement: String,
    pub epistemic_status: String,
    pub confidence: f64,
    pub verified_by: String,
    pub disputed_by_claim_id: String,
    pub correction_note: String,
    pub first_seen_at: i64,
    pub last_checked_at: i64,
    #[serde(default)]
    pub quotes: Vec<QuoteRecord>,
    #[serde(default)]
    pub story_ids: Vec<String>,
    #[serde(default)]
    pub entity_slugs: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EpistemicPassport {
    pub total_claims: usize,
    pub verified_claims: usize,
    pub single_source_claims: usize,
    pub disputed_claims: usize,
    pub retracted_claims: usize,
    pub tier1_sources: usize,
    pub unique_domains: usize,
    pub overall_status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutonomyPolicy {
    pub auto_publish_signals: bool,
    pub auto_publish_deep_dives: bool,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TasteDiffRecord {
    pub id: i64,
    pub story_id: String,
    pub before_text: String,
    pub after_text: String,
    pub extracted_rule: String,
    pub created_at: i64,
}

pub fn ensure_knowledge_schema(d: &Connection) -> Result<()> {
    d.execute_batch(
        "CREATE TABLE IF NOT EXISTS kg_sources(
            id TEXT PRIMARY KEY,
            canonical_url TEXT NOT NULL UNIQUE,
            domain TEXT NOT NULL DEFAULT '',
            source_type TEXT NOT NULL DEFAULT 'media',
            tier INTEGER NOT NULL DEFAULT 2,
            title TEXT NOT NULL DEFAULT '',
            published_at TEXT NOT NULL DEFAULT '',
            fetched_at INTEGER NOT NULL,
            content_sha256 TEXT NOT NULL DEFAULT '',
            snapshot_excerpt TEXT NOT NULL DEFAULT ''
        );
        CREATE INDEX IF NOT EXISTS idx_kg_sources_tier ON kg_sources(tier ASC, fetched_at DESC);
        CREATE TABLE IF NOT EXISTS kg_quotes(
            id TEXT PRIMARY KEY,
            source_id TEXT NOT NULL,
            verbatim_text TEXT NOT NULL,
            context_locator TEXT NOT NULL DEFAULT '',
            extracted_at INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_kg_quotes_source ON kg_quotes(source_id);
        CREATE TABLE IF NOT EXISTS kg_claims(
            id TEXT PRIMARY KEY,
            statement TEXT NOT NULL,
            epistemic_status TEXT NOT NULL DEFAULT 'single_source',
            confidence REAL NOT NULL DEFAULT 0.75,
            verified_by TEXT NOT NULL DEFAULT '',
            disputed_by_claim_id TEXT NOT NULL DEFAULT '',
            correction_note TEXT NOT NULL DEFAULT '',
            first_seen_at INTEGER NOT NULL,
            last_checked_at INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_kg_claims_status ON kg_claims(epistemic_status, last_checked_at DESC);
        CREATE TABLE IF NOT EXISTS kg_claim_quotes(
            claim_id TEXT NOT NULL,
            quote_id TEXT NOT NULL,
            PRIMARY KEY(claim_id, quote_id)
        );
        CREATE TABLE IF NOT EXISTS kg_story_claims(
            story_id TEXT NOT NULL,
            claim_id TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'fact',
            PRIMARY KEY(story_id, claim_id)
        );
        CREATE INDEX IF NOT EXISTS idx_kg_story_claims_claim ON kg_story_claims(claim_id);
        CREATE TABLE IF NOT EXISTS kg_entity_claims(
            entity_slug TEXT NOT NULL,
            claim_id TEXT NOT NULL,
            PRIMARY KEY(entity_slug, claim_id)
        );
        CREATE TABLE IF NOT EXISTS kg_taste_diffs(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            story_id TEXT NOT NULL,
            before_text TEXT NOT NULL,
            after_text TEXT NOT NULL,
            extracted_rule TEXT NOT NULL DEFAULT '',
            created_at INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS autonomy_settings(
            id INTEGER PRIMARY KEY CHECK(id=1),
            auto_publish_signals INTEGER NOT NULL DEFAULT 1,
            auto_publish_deep_dives INTEGER NOT NULL DEFAULT 0,
            updated_at INTEGER NOT NULL DEFAULT 0
        );",
    )?;
    Ok(())
}

// =============================== AUTONOMY POLICY & EP. GATEKEEPER ===============================

pub fn get_autonomy_policy() -> AutonomyPolicy {
    let cfg_domain = config().map(|c| c.domain).unwrap_or_default();
    if let Ok(d) = db()
        && let Ok(Some((sig, deep, ts))) = d
            .query_row(
                "SELECT auto_publish_signals, auto_publish_deep_dives, updated_at FROM autonomy_settings WHERE id=1",
                [],
                |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?, r.get::<_, i64>(2)?)),
            )
            .optional()
    {
        return AutonomyPolicy {
            auto_publish_signals: sig != 0,
            auto_publish_deep_dives: deep != 0,
            updated_at: ts,
        };
    }
    AutonomyPolicy {
        auto_publish_signals: cfg_domain.auto_publish_signals,
        auto_publish_deep_dives: cfg_domain.auto_publish_deep_dives,
        updated_at: 0,
    }
}

pub fn set_autonomy_policy(
    auto_publish_signals: bool,
    auto_publish_deep_dives: bool,
) -> Result<AutonomyPolicy> {
    let now = Local::now().timestamp();
    db()?.execute(
        "INSERT INTO autonomy_settings(id,auto_publish_signals,auto_publish_deep_dives,updated_at)
         VALUES(1,?1,?2,?3)
         ON CONFLICT(id) DO UPDATE SET auto_publish_signals=?1, auto_publish_deep_dives=?2, updated_at=?3",
        params![
            i64::from(auto_publish_signals),
            i64::from(auto_publish_deep_dives),
            now
        ],
    )?;
    record_audit(
        "desk",
        "admin",
        "autonomy.update",
        "autonomy_settings",
        &format!("signals={auto_publish_signals}, deep_dives={auto_publish_deep_dives}"),
    );
    Ok(AutonomyPolicy {
        auto_publish_signals,
        auto_publish_deep_dives,
        updated_at: now,
    })
}

/// Проверяет, разрешено ли перевести сюжет в `published` с учётом роли, политики автономии и Epistemic Gatekeeper.
/// Возвращает `None` если публикация разрешена, или `Some(reason)` если материал нужно удержать в `review`.
pub fn evaluate_publish_autonomy(
    article: &Article,
    actor_role: &str,
    bypass_for_human: bool,
) -> Option<String> {
    evaluate_publish_autonomy_with_claims(article, actor_role, bypass_for_human, 0)
}

pub fn evaluate_publish_autonomy_with_claims(
    article: &Article,
    actor_role: &str,
    bypass_for_human: bool,
    extra_claim_count: usize,
) -> Option<String> {
    if bypass_for_human || actor_role == "admin" {
        return None;
    }
    if !super::role_can_publish(actor_role) {
        return Some(format!(
            "Роль '{actor_role}' не имеет права прямой публикации — материал переведён в review."
        ));
    }
    let pol = get_autonomy_policy();
    let fmt = article.effective_format();
    if fmt == "deep" && !pol.auto_publish_deep_dives {
        return Some(
            "Автопубликация глубоких разборов выключена — материал переведён в очередь review для утверждения главредом."
                .into(),
        );
    }
    if fmt != "deep" && !pol.auto_publish_signals {
        return Some(
            "Автопубликация сигналов выключена — материал переведён в очередь review.".into(),
        );
    }
    let has_body = !article.story.blocks.is_empty();
    let passport = if article.id.trim().is_empty() {
        EpistemicPassport::default()
    } else {
        story_epistemic_passport(&article.id)
    };
    let grounded = passport.total_claims + article.evidence.len() + extra_claim_count;
    if has_body && grounded == 0 {
        return Some(
            "Epistemic Gatekeeper: материал не подкреплён ни одной верифицированной цитатой (Claim/Evidence) — удержан в review."
                .into(),
        );
    }
    if passport.retracted_claims > 0 {
        return Some(
            "Epistemic Gatekeeper: сюжет ссылается на опровергнутое утверждение (retracted) — требуется проверка главреда."
                .into(),
        );
    }
    None
}

// =============================== SOURCE VAULT & QUOTES ===============================

fn normalize_source_type(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "release" | "github" => "release",
        "paper" | "arxiv" | "preprint" => "paper",
        "postmortem" | "advisory" | "cve" => "postmortem",
        "filing" | "regulation" | "official" => "filing",
        "official_blog" | "blog" | "changelog" => "official_blog",
        _ => "media",
    }
}

pub fn normalize_claim_status(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "verified" => "verified",
        "disputed" => "disputed",
        "retracted" => "retracted",
        _ => "single_source",
    }
}

pub fn claim_status_label_ru(status: &str) -> &'static str {
    match status {
        "verified" => "Подтверждено",
        "disputed" => "Оспорено",
        "retracted" => "Опровергнуто",
        _ => "1 источник",
    }
}

pub fn upsert_source(
    url_raw: &str,
    title: &str,
    source_type: &str,
    tier: u8,
    published_at: &str,
    snapshot_excerpt: &str,
) -> Result<SourceRecord> {
    let clean_url = net::canonical(url_raw.trim())?;
    let parsed = reqwest::Url::parse(&clean_url)?;
    let domain = parsed
        .host_str()
        .unwrap_or_default()
        .trim_start_matches("www.")
        .to_ascii_lowercase();
    let stype = normalize_source_type(source_type);
    let clamped_tier = tier.clamp(1, 4);
    let id = format!("src-{}", &digest(&clean_url)[..12]);
    let now = Local::now().timestamp();
    let excerpt = cut(snapshot_excerpt.trim(), 2000);
    let sha = if excerpt.is_empty() {
        format!("{:x}", Sha256::digest(clean_url.as_bytes()))
    } else {
        format!("{:x}", Sha256::digest(excerpt.as_bytes()))
    };
    let clean_title = if title.trim().is_empty() {
        domain.clone()
    } else {
        cut(title.trim(), 220)
    };
    let pub_at = cut(published_at.trim(), 40);

    db()?.execute(
        "INSERT INTO kg_sources(id,canonical_url,domain,source_type,tier,title,published_at,fetched_at,content_sha256,snapshot_excerpt)
         VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)
         ON CONFLICT(canonical_url) DO UPDATE SET
           source_type=CASE WHEN excluded.source_type<>'media' THEN excluded.source_type ELSE kg_sources.source_type END,
           tier=MIN(kg_sources.tier, excluded.tier),
           title=CASE WHEN excluded.title<>'' THEN excluded.title ELSE kg_sources.title END,
           published_at=CASE WHEN excluded.published_at<>'' THEN excluded.published_at ELSE kg_sources.published_at END,
           fetched_at=excluded.fetched_at,
           content_sha256=CASE WHEN excluded.snapshot_excerpt<>'' THEN excluded.content_sha256 ELSE kg_sources.content_sha256 END,
           snapshot_excerpt=CASE WHEN excluded.snapshot_excerpt<>'' THEN excluded.snapshot_excerpt ELSE kg_sources.snapshot_excerpt END",
        params![
            id,
            clean_url,
            domain,
            stype,
            i64::from(clamped_tier),
            clean_title,
            pub_at,
            now,
            sha,
            excerpt
        ],
    )?;
    let actual_id: String = db()?
        .query_row(
            "SELECT id FROM kg_sources WHERE canonical_url=?",
            [&clean_url],
            |r| r.get(0),
        )
        .unwrap_or(id);
    Ok(SourceRecord {
        id: actual_id,
        canonical_url: clean_url,
        domain,
        source_type: stype.into(),
        tier: clamped_tier,
        title: clean_title,
        published_at: pub_at,
        fetched_at: now,
        content_sha256: sha,
        snapshot_excerpt: excerpt,
        quote_count: 0,
    })
}

pub fn upsert_quote(
    source_id: &str,
    verbatim_text: &str,
    context_locator: &str,
) -> Result<QuoteRecord> {
    let sid = source_id.trim();
    let quote = verbatim_text.trim();
    ensure!(!sid.is_empty(), "Укажите source_id из Source Vault");
    ensure!(
        quote.chars().count() >= 8,
        "Цитата должна содержать минимум 8 символов дословного текста"
    );
    let d = db()?;
    let src: Option<(String, String, String, u8)> = d
        .query_row(
            "SELECT canonical_url, title, domain, tier FROM kg_sources WHERE id=?",
            [sid],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get::<_, i64>(3)? as u8)),
        )
        .optional()?;
    let Some((src_url, src_title, src_domain, src_tier)) = src else {
        bail!("Источник '{sid}' не найден в Source Vault — сначала вызовите porf_upsert_source");
    };
    let clean_quote = cut(quote, 1200);
    let clean_loc = cut(context_locator.trim(), 160);
    let id = format!("qt-{}", &digest(&format!("{sid}:{clean_quote}"))[..12]);
    let now = Local::now().timestamp();
    d.execute(
        "INSERT OR REPLACE INTO kg_quotes(id,source_id,verbatim_text,context_locator,extracted_at)
         VALUES(?1,?2,?3,?4,?5)",
        params![id, sid, clean_quote, clean_loc, now],
    )?;
    Ok(QuoteRecord {
        id,
        source_id: sid.to_owned(),
        verbatim_text: clean_quote,
        context_locator: clean_loc,
        extracted_at: now,
        source_url: src_url,
        source_title: src_title,
        source_domain: src_domain,
        source_tier: src_tier,
    })
}

// =============================== CLAIMS GRAPH (NO QUOTE — NO CLAIM) ===============================

pub fn upsert_claim(
    id_opt: &str,
    statement: &str,
    quote_ids: &[String],
    verified_by: &str,
    entity_slugs: &[String],
) -> Result<ClaimRecord> {
    let stmt = statement.trim();
    ensure!(
        stmt.chars().count() >= 10,
        "Утверждение (statement) слишком короткое (минимум 10 символов)"
    );
    ensure!(
        !quote_ids.is_empty(),
        "Epistemic Gatekeeper (No Quote — No Claim): укажите хотя бы один quote_id из Source Vault"
    );

    let d = db()?;
    let mut valid_quotes = Vec::new();
    let mut domains = HashSet::new();
    let mut has_tier1 = false;
    for qid in quote_ids {
        let q = qid.trim();
        if q.is_empty() {
            continue;
        }
        let found: Option<QuoteRecord> = d
            .query_row(
                "SELECT q.id, q.source_id, q.verbatim_text, q.context_locator, q.extracted_at,
                        s.canonical_url, s.title, s.domain, s.tier
                 FROM kg_quotes q JOIN kg_sources s ON s.id = q.source_id
                 WHERE q.id=?",
                [q],
                |r| {
                    Ok(QuoteRecord {
                        id: r.get(0)?,
                        source_id: r.get(1)?,
                        verbatim_text: r.get(2)?,
                        context_locator: r.get(3)?,
                        extracted_at: r.get(4)?,
                        source_url: r.get(5)?,
                        source_title: r.get(6)?,
                        source_domain: r.get(7)?,
                        source_tier: r.get::<_, i64>(8)? as u8,
                    })
                },
            )
            .optional()?;
        if let Some(qr) = found {
            if qr.source_tier == 1 {
                has_tier1 = true;
            }
            if !qr.source_domain.is_empty() {
                domains.insert(qr.source_domain.clone());
            }
            valid_quotes.push(qr);
        }
    }
    ensure!(
        !valid_quotes.is_empty(),
        "Epistemic Gatekeeper: ни один из переданных quote_ids не найден в Source Vault"
    );

    let clean_stmt = cut(stmt, 500);
    let id = if id_opt.trim().is_empty() {
        format!("clm-{}", &digest(&clean_stmt.to_lowercase())[..12])
    } else {
        cut(id_opt.trim(), 48)
    };
    let status = if has_tier1 || domains.len() >= 2 {
        "verified"
    } else {
        "single_source"
    };
    let confidence = if has_tier1 && domains.len() >= 2 {
        0.95
    } else if has_tier1 || domains.len() >= 2 {
        0.85
    } else {
        0.65
    };
    let now = Local::now().timestamp();
    let actor = cut(verified_by.trim(), 80);

    d.execute(
        "INSERT INTO kg_claims(id,statement,epistemic_status,confidence,verified_by,disputed_by_claim_id,correction_note,first_seen_at,last_checked_at)
         VALUES(?1,?2,?3,?4,?5,'','',?6,?6)
         ON CONFLICT(id) DO UPDATE SET
           statement=excluded.statement,
           epistemic_status=CASE WHEN kg_claims.epistemic_status IN ('disputed','retracted') THEN kg_claims.epistemic_status ELSE excluded.epistemic_status END,
           confidence=MAX(kg_claims.confidence, excluded.confidence),
           verified_by=CASE WHEN excluded.verified_by<>'' THEN excluded.verified_by ELSE kg_claims.verified_by END,
           last_checked_at=excluded.last_checked_at",
        params![id, clean_stmt, status, confidence, actor, now],
    )?;
    for q in &valid_quotes {
        let _ = d.execute(
            "INSERT OR IGNORE INTO kg_claim_quotes(claim_id,quote_id) VALUES(?1,?2)",
            params![id, q.id],
        );
    }
    let mut linked_ents = Vec::new();
    for raw_ent in entity_slugs {
        let eslug = super::slugify(raw_ent);
        if !eslug.is_empty() {
            let _ = d.execute(
                "INSERT OR IGNORE INTO kg_entity_claims(entity_slug,claim_id) VALUES(?1,?2)",
                params![eslug, id],
            );
            linked_ents.push(eslug);
        }
    }

    get_claim(&id)?
        .ok_or_else(|| anyhow::anyhow!("Не удалось прочитать сохранённое утверждение '{id}'"))
}

/// Верифицирует, оспаривает или опровергает `Claim`.
/// При `disputed` / `retracted` автоматически распространяет прозрачную пометку исправления во все связанные сюжеты!
pub fn verify_claim(
    claim_id: &str,
    status_raw: &str,
    verified_by: &str,
    correction_note: &str,
    disputed_by_claim_id: &str,
) -> Result<ClaimRecord> {
    let cid = claim_id.trim();
    let status = normalize_claim_status(status_raw);
    let now = Local::now().timestamp();
    let note = cut(correction_note.trim(), 400);
    let disp = cut(disputed_by_claim_id.trim(), 48);
    let actor = cut(verified_by.trim(), 80);
    let confidence = match status {
        "verified" => 0.95,
        "single_source" => 0.65,
        "disputed" => 0.35,
        _ => 0.05,
    };

    let d = db()?;
    let changed = d.execute(
        "UPDATE kg_claims SET epistemic_status=?1, confidence=?2, verified_by=?3, correction_note=?4, disputed_by_claim_id=?5, last_checked_at=?6 WHERE id=?7",
        params![status, confidence, actor, note, disp, now, cid],
    )?;
    ensure!(changed > 0, "Утверждение '{cid}' не найдено в Claim Graph");

    let claim = get_claim(cid)?
        .ok_or_else(|| anyhow::anyhow!("Не удалось загрузить утверждение '{cid}'"))?;

    if matches!(status, "disputed" | "retracted") {
        let corr_text = if note.is_empty() {
            format!(
                "Статус утверждения «{}» обновлён на «{}».",
                cut(&claim.statement, 120),
                claim_status_label_ru(status)
            )
        } else {
            format!(
                "[{}] {} — {}",
                claim_status_label_ru(status),
                cut(&claim.statement, 100),
                note
            )
        };
        let today = Local::now().date_naive().to_string();
        for sid in &claim.story_ids {
            let _ = crate::store::update_article(sid, |_, a| {
                a.corrections.push(crate::store::Correction {
                    at: today.clone(),
                    note: corr_text.clone(),
                });
                Ok(())
            });
        }
        fire_webhook_event(
            "claim.disputed",
            json!({
                "claim_id": claim.id,
                "statement": claim.statement,
                "status": status,
                "correction_note": note,
                "affected_stories": claim.story_ids,
            }),
        );
    }

    record_audit(
        if actor.is_empty() { "agent" } else { &actor },
        "factchecker",
        "claim.verify",
        cid,
        &format!("status={status} note={note}"),
    );
    Ok(claim)
}

pub fn link_story_claims(story_id: &str, claim_ids: &[String], role: &str) -> Result<usize> {
    let d = db()?;
    let clean_role = match role.trim().to_ascii_lowercase().as_str() {
        "tldr" => "tldr",
        "update" => "update",
        "dispute" => "dispute",
        _ => "fact",
    };
    let mut linked = 0usize;
    for raw in claim_ids {
        let cid = raw.trim();
        if cid.is_empty() {
            continue;
        }
        let exists: bool = d
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM kg_claims WHERE id=?)",
                [cid],
                |r| r.get(0),
            )
            .unwrap_or(false);
        if exists {
            d.execute(
                "INSERT OR REPLACE INTO kg_story_claims(story_id,claim_id,role) VALUES(?1,?2,?3)",
                params![story_id, cid, clean_role],
            )?;
            linked += 1;
        }
    }
    Ok(linked)
}

/// Автоматически проецирует `sources` и `evidence` статьи в граф `kg_sources → kg_quotes → kg_claims → kg_story_claims`.
pub fn sync_article_evidence_to_kg(article: &Article) -> Result<usize> {
    let mut src_map = std::collections::HashMap::new();
    for s in &article.sources {
        let url = s.url.trim();
        if url.starts_with("https://")
            && let Ok(rec) = upsert_source(url, &s.title, "media", 2, &s.date, "")
        {
            src_map.insert(s.id.clone(), rec.id);
        }
    }
    let mut synced = 0usize;
    let ent_slugs: Vec<String> = super::get_article_entities(&article.id)
        .unwrap_or_default()
        .into_iter()
        .map(|e| e.slug)
        .collect();
    for ev in &article.evidence {
        let Some(src_id) = src_map.get(&ev.source) else {
            continue;
        };
        if let Ok(q) = upsert_quote(src_id, &ev.quote, "")
            && let Ok(c) = upsert_claim("", &ev.claim, &[q.id], "auto-sync", &ent_slugs)
        {
            let _ = link_story_claims(&article.id, &[c.id], "fact");
            synced += 1;
        }
    }
    Ok(synced)
}

fn hydrate_claim(d: &Connection, mut c: ClaimRecord) -> ClaimRecord {
    if let Ok(mut st) = d.prepare(
        "SELECT q.id, q.source_id, q.verbatim_text, q.context_locator, q.extracted_at,
                s.canonical_url, s.title, s.domain, s.tier
         FROM kg_claim_quotes cq
         JOIN kg_quotes q ON q.id = cq.quote_id
         JOIN kg_sources s ON s.id = q.source_id
         WHERE cq.claim_id = ?
         ORDER BY s.tier ASC, q.extracted_at DESC",
    ) && let Ok(rows) = st.query_map([&c.id], |r| {
        Ok(QuoteRecord {
            id: r.get(0)?,
            source_id: r.get(1)?,
            verbatim_text: r.get(2)?,
            context_locator: r.get(3)?,
            extracted_at: r.get(4)?,
            source_url: r.get(5)?,
            source_title: r.get(6)?,
            source_domain: r.get(7)?,
            source_tier: r.get::<_, i64>(8)? as u8,
        })
    }) {
        c.quotes = rows.flatten().collect();
    }
    if let Ok(mut st) = d.prepare("SELECT story_id FROM kg_story_claims WHERE claim_id=?")
        && let Ok(rows) = st.query_map([&c.id], |r| r.get::<_, String>(0))
    {
        c.story_ids = rows.flatten().collect();
    }
    if let Ok(mut st) = d.prepare("SELECT entity_slug FROM kg_entity_claims WHERE claim_id=?")
        && let Ok(rows) = st.query_map([&c.id], |r| r.get::<_, String>(0))
    {
        c.entity_slugs = rows.flatten().collect();
    }
    c
}

pub fn get_claim(id: &str) -> Result<Option<ClaimRecord>> {
    let d = db()?;
    let row: Option<ClaimRecord> = d
        .query_row(
            "SELECT id,statement,epistemic_status,confidence,verified_by,disputed_by_claim_id,correction_note,first_seen_at,last_checked_at
             FROM kg_claims WHERE id=?",
            [id],
            |r| {
                Ok(ClaimRecord {
                    id: r.get(0)?,
                    statement: r.get(1)?,
                    epistemic_status: r.get(2)?,
                    confidence: r.get(3)?,
                    verified_by: r.get(4)?,
                    disputed_by_claim_id: r.get(5)?,
                    correction_note: r.get(6)?,
                    first_seen_at: r.get(7)?,
                    last_checked_at: r.get(8)?,
                    quotes: Vec::new(),
                    story_ids: Vec::new(),
                    entity_slugs: Vec::new(),
                })
            },
        )
        .optional()?;
    Ok(row.map(|c| hydrate_claim(&d, c)))
}

pub fn list_claims(
    status_filter: &str,
    entity_filter: &str,
    query: &str,
    limit: usize,
) -> Result<Vec<ClaimRecord>> {
    let d = db()?;
    let cap = limit.clamp(1, 200) as i64;
    let mut st = d.prepare(
        "SELECT id,statement,epistemic_status,confidence,verified_by,disputed_by_claim_id,correction_note,first_seen_at,last_checked_at
         FROM kg_claims ORDER BY last_checked_at DESC LIMIT ?",
    )?;
    let raw: Vec<ClaimRecord> = st
        .query_map([cap * 3], |r| {
            Ok(ClaimRecord {
                id: r.get(0)?,
                statement: r.get(1)?,
                epistemic_status: r.get(2)?,
                confidence: r.get(3)?,
                verified_by: r.get(4)?,
                disputed_by_claim_id: r.get(5)?,
                correction_note: r.get(6)?,
                first_seen_at: r.get(7)?,
                last_checked_at: r.get(8)?,
                quotes: Vec::new(),
                story_ids: Vec::new(),
                entity_slugs: Vec::new(),
            })
        })?
        .filter_map(|r| r.ok())
        .collect();
    let sf = status_filter.trim().to_ascii_lowercase();
    let ef = entity_filter.trim().to_ascii_lowercase();
    let q = query.trim().to_lowercase();
    let mut out = Vec::new();
    for item in raw {
        if !sf.is_empty() && sf != "all" && item.epistemic_status != sf {
            continue;
        }
        let hyd = hydrate_claim(&d, item);
        if !ef.is_empty() && !hyd.entity_slugs.iter().any(|s| s == &ef) {
            continue;
        }
        if !q.is_empty()
            && !hyd.statement.to_lowercase().contains(&q)
            && !hyd
                .quotes
                .iter()
                .any(|qt| qt.verbatim_text.to_lowercase().contains(&q))
        {
            continue;
        }
        out.push(hyd);
        if out.len() >= limit.clamp(1, 200) {
            break;
        }
    }
    Ok(out)
}

pub fn get_story_claims(story_id: &str) -> Vec<ClaimRecord> {
    let Ok(d) = db() else {
        return Vec::new();
    };
    let Ok(mut st) = d.prepare(
        "SELECT c.id,c.statement,c.epistemic_status,c.confidence,c.verified_by,c.disputed_by_claim_id,c.correction_note,c.first_seen_at,c.last_checked_at
         FROM kg_story_claims sc JOIN kg_claims c ON c.id = sc.claim_id
         WHERE sc.story_id=?
         ORDER BY sc.rowid ASC, c.first_seen_at ASC",
    ) else {
        return Vec::new();
    };
    let rows: Vec<ClaimRecord> = st
        .query_map([story_id], |r| {
            Ok(ClaimRecord {
                id: r.get(0)?,
                statement: r.get(1)?,
                epistemic_status: r.get(2)?,
                confidence: r.get(3)?,
                verified_by: r.get(4)?,
                disputed_by_claim_id: r.get(5)?,
                correction_note: r.get(6)?,
                first_seen_at: r.get(7)?,
                last_checked_at: r.get(8)?,
                quotes: Vec::new(),
                story_ids: Vec::new(),
                entity_slugs: Vec::new(),
            })
        })
        .ok()
        .map(|it| it.flatten().collect())
        .unwrap_or_default();
    rows.into_iter().map(|c| hydrate_claim(&d, c)).collect()
}

pub fn story_epistemic_passport(story_id: &str) -> EpistemicPassport {
    let claims = get_story_claims(story_id);
    let mut domains = HashSet::new();
    let mut tier1_ids = HashSet::new();
    let mut verified = 0usize;
    let mut single = 0usize;
    let mut disputed = 0usize;
    let mut retracted = 0usize;
    for c in &claims {
        match c.epistemic_status.as_str() {
            "verified" => verified += 1,
            "disputed" => disputed += 1,
            "retracted" => retracted += 1,
            _ => single += 1,
        }
        for q in &c.quotes {
            if !q.source_domain.is_empty() {
                domains.insert(q.source_domain.clone());
            }
            if q.source_tier == 1 {
                tier1_ids.insert(q.source_id.clone());
            }
        }
    }
    let overall_status = if retracted > 0 {
        "Есть опровержения"
    } else if disputed > 0 {
        "Есть спорные тезисы"
    } else if verified > 0 && single == 0 {
        "Полностью подтверждено"
    } else if verified > 0 {
        "Подтверждено частично"
    } else if single > 0 {
        "Один источник"
    } else {
        "Ожидает привязки фактов"
    };
    EpistemicPassport {
        total_claims: claims.len(),
        verified_claims: verified,
        single_source_claims: single,
        disputed_claims: disputed,
        retracted_claims: retracted,
        tier1_sources: tier1_ids.len(),
        unique_domains: domains.len(),
        overall_status: overall_status.into(),
    }
}

pub fn list_sources(tier_filter: Option<u8>, limit: usize) -> Result<Vec<SourceRecord>> {
    let d = db()?;
    let cap = limit.clamp(1, 200) as i64;
    let mut st = d.prepare(
        "SELECT s.id,s.canonical_url,s.domain,s.source_type,s.tier,s.title,s.published_at,s.fetched_at,s.content_sha256,s.snapshot_excerpt,
                (SELECT COUNT(*) FROM kg_quotes q WHERE q.source_id = s.id)
         FROM kg_sources s
         ORDER BY s.tier ASC, s.fetched_at DESC LIMIT ?",
    )?;
    let rows = st
        .query_map([cap], |r| {
            Ok(SourceRecord {
                id: r.get(0)?,
                canonical_url: r.get(1)?,
                domain: r.get(2)?,
                source_type: r.get(3)?,
                tier: r.get::<_, i64>(4)? as u8,
                title: r.get(5)?,
                published_at: r.get(6)?,
                fetched_at: r.get(7)?,
                content_sha256: r.get(8)?,
                snapshot_excerpt: r.get(9)?,
                quote_count: r.get::<_, i64>(10)?.max(0) as usize,
            })
        })?
        .filter_map(|r| r.ok())
        .filter(|s| tier_filter.is_none_or(|t| s.tier == t))
        .collect();
    Ok(rows)
}

// =============================== TASTE DIFF LOOP ===============================

pub fn record_taste_diff(
    story_id: &str,
    before_text: &str,
    after_text: &str,
    extracted_rule: &str,
) -> Result<i64> {
    if before_text.trim() == after_text.trim() {
        return Ok(0);
    }
    let now = Local::now().timestamp();
    let d = db()?;
    d.execute(
        "INSERT INTO kg_taste_diffs(story_id,before_text,after_text,extracted_rule,created_at) VALUES(?1,?2,?3,?4,?5)",
        params![
            story_id,
            cut(before_text, 4000),
            cut(after_text, 4000),
            cut(extracted_rule.trim(), 400),
            now
        ],
    )?;
    let id = d.last_insert_rowid();
    fire_webhook_event(
        "article.human_edited",
        json!({
            "diff_id": id,
            "story_id": story_id,
            "before_preview": cut(before_text, 800),
            "after_preview": cut(after_text, 800),
        }),
    );
    Ok(id)
}

/// Сохраняет дистиллированное правило стиля (замыкает петлю `porf-taste-learner` → `kg_taste_diffs`).
pub fn save_taste_rule(story_id: &str, rule: &str) -> Result<i64> {
    let clean_rule = cut(rule.trim(), 400);
    ensure!(!clean_rule.is_empty(), "Правило стиля не может быть пустым");
    let now = Local::now().timestamp();
    let d = db()?;
    if !story_id.trim().is_empty()
        && let Ok(Some(existing_id)) = d
            .query_row(
                "SELECT id FROM kg_taste_diffs WHERE story_id=? ORDER BY id DESC LIMIT 1",
                [story_id.trim()],
                |r| r.get::<_, i64>(0),
            )
            .optional()
    {
        d.execute(
            "UPDATE kg_taste_diffs SET extracted_rule=?1 WHERE id=?2",
            params![clean_rule, existing_id],
        )?;
        record_audit("taste_learner", "editor", "taste.rule_saved", story_id, &clean_rule);
        return Ok(existing_id);
    }
    d.execute(
        "INSERT INTO kg_taste_diffs(story_id,before_text,after_text,extracted_rule,created_at) VALUES(?1,'','',?2,?3)",
        params![story_id.trim(), clean_rule, now],
    )?;
    let id = d.last_insert_rowid();
    record_audit("taste_learner", "editor", "taste.rule_saved", story_id, &clean_rule);
    Ok(id)
}

pub fn list_taste_diffs(limit: usize) -> Result<Vec<TasteDiffRecord>> {
    let d = db()?;
    let mut st = d.prepare(
        "SELECT id,story_id,before_text,after_text,extracted_rule,created_at FROM kg_taste_diffs ORDER BY id DESC LIMIT ?",
    )?;
    let rows = st
        .query_map([limit.clamp(1, 50) as i64], |r| {
            Ok(TasteDiffRecord {
                id: r.get(0)?,
                story_id: r.get(1)?,
                before_text: r.get(2)?,
                after_text: r.get(3)?,
                extracted_rule: r.get(4)?,
                created_at: r.get(5)?,
            })
        })?
        .filter_map(|r| r.ok())
        .collect();
    Ok(rows)
}
