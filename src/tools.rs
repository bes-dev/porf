//! Editorial tools & Source Vault for PORF Field Reporters (usable both via MCP over ACP
//! and directly from Rust code nodes / structured fallback loops).

use crate::{Evidence, Source, cut, db, desk, digest};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifiedFinding {
    pub claim: String,
    /// `"fact"` | `"vendor_claim"` | `"contradiction"` | `"code"` | `"metric"`
    #[serde(default = "default_kind")]
    pub kind: String,
    pub source_id: String,
    pub quote: String,
    #[serde(default)]
    pub caveat: String,
}

fn default_kind() -> String {
    "fact".into()
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VaultDossier {
    pub sources: Vec<Source>,
    pub findings: Vec<VerifiedFinding>,
    #[serde(default = "default_true")]
    pub viable: bool,
    #[serde(default)]
    pub reject_reason: String,
}

fn default_true() -> bool {
    true
}

impl VaultDossier {
    pub fn load(work_dir: &Path) -> Self {
        let p = work_dir.join("vault").join("dossier.json");
        fs::read_to_string(&p)
            .ok()
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .unwrap_or_else(|| Self {
                viable: true,
                ..Default::default()
            })
    }

    pub fn save(&self, work_dir: &Path) -> Result<()> {
        let dir = work_dir.join("vault");
        fs::create_dir_all(&dir)?;
        let path = dir.join("dossier.json");
        let tmp = dir.join(".dossier.json.tmp");
        fs::write(&tmp, serde_json::to_vec_pretty(self)?)?;
        fs::rename(tmp, path)?;
        Ok(())
    }

    pub fn add_source(&mut self, src: Source) {
        if let Some(existing) = self.sources.iter_mut().find(|s| s.id == src.id) {
            if src.text.len() > existing.text.len() {
                *existing = src;
            }
        } else {
            self.sources.push(src);
        }
    }

    pub fn record_finding(&mut self, mut f: VerifiedFinding) -> Result<()> {
        let src = self
            .sources
            .iter()
            .find(|s| s.id == f.source_id)
            .with_context(|| {
                format!(
                    "Источник '{}' не найден в Source Vault. Сначала вызови porf_fetch_source.",
                    f.source_id
                )
            })?;
        let cleaned_quote = desk::clean(&f.quote);
        ensure!(
            cleaned_quote.chars().count() >= 16,
            "Цитата слишком короткая (минимум 16 символов)"
        );
        ensure!(
            desk::clean(&src.text).contains(&cleaned_quote),
            "Цитата не найдена дословно в источнике '{}'. Скопируй точный непрерывный фрагмент.",
            f.source_id
        );
        f.quote = cleaned_quote;
        if !self
            .findings
            .iter()
            .any(|e| e.source_id == f.source_id && e.quote == f.quote)
        {
            self.findings.push(f);
        }
        Ok(())
    }

    pub fn to_evidence(&self) -> Vec<Evidence> {
        self.findings
            .iter()
            .map(|f| Evidence {
                claim: if f.caveat.is_empty() {
                    format!("[{}] {}", f.kind, f.claim)
                } else {
                    format!("[{}] {} (оговорка: {})", f.kind, f.claim, f.caveat)
                },
                source: f.source_id.clone(),
                quote: f.quote.clone(),
            })
            .collect()
    }
}

/// Multi-channel search across Hacker News (Algolia), OpenAlex, arXiv, and GitHub repositories.
pub async fn search_web(query: &str, scope: &str, limit: usize) -> Result<Value> {
    let cl = desk::client()?;
    let limit = limit.clamp(1, 10);
    let mut hits: Vec<Value> = Vec::new();

    if scope == "all" || scope == "hn" {
        let mut url = reqwest::Url::parse("https://hn.algolia.com/api/v1/search")?;
        url.query_pairs_mut().extend_pairs([
            ("query", query),
            ("tags", "story"),
            ("hitsPerPage", &limit.to_string()),
        ]);
        if let Ok(bytes) = desk::load(&cl, url.as_str()).await
            && let Ok(v) = serde_json::from_slice::<Value>(&bytes)
            && let Some(arr) = v["hits"].as_array()
        {
            for h in arr {
                let Some(link) = h["url"].as_str().filter(|u| u.starts_with("https://")) else {
                    continue;
                };
                let oid = h["objectID"].as_str().unwrap_or_default();
                hits.push(json!({
                    "channel": "hacker_news",
                    "title": h["title"].as_str().unwrap_or_default(),
                    "url": link,
                    "hn_discussion": format!("https://news.ycombinator.com/item?id={oid}"),
                    "points": h["points"].as_i64().unwrap_or_default(),
                    "comments": h["num_comments"].as_i64().unwrap_or_default(),
                    "date": h["created_at"].as_str().unwrap_or_default().get(..10).unwrap_or_default()
                }));
            }
        }
    }

    if scope == "all" || scope == "github" {
        let mut url = reqwest::Url::parse("https://api.github.com/search/repositories")?;
        url.query_pairs_mut().extend_pairs([
            ("q", query),
            ("sort", "stars"),
            ("per_page", &limit.min(5).to_string()),
        ]);
        if let Ok(bytes) = desk::load(&cl, url.as_str()).await
            && let Ok(v) = serde_json::from_slice::<Value>(&bytes)
            && let Some(arr) = v["items"].as_array()
        {
            for r in arr {
                let Some(link) = r["html_url"].as_str() else {
                    continue;
                };
                hits.push(json!({
                    "channel": "github",
                    "title": r["full_name"].as_str().unwrap_or_default(),
                    "url": link,
                    "stars": r["stargazers_count"].as_u64().unwrap_or_default(),
                    "description": cut(r["description"].as_str().unwrap_or_default(), 240),
                    "date": r["pushed_at"].as_str().unwrap_or_default().get(..10).unwrap_or_default()
                }));
            }
        }
    }

    if (scope == "all" || scope == "papers")
        && let Ok(docs) = desk::search(query).await
    {
        for d in docs.into_iter().take(limit.min(5)) {
            hits.push(json!({
                "channel": "openalex",
                "title": d.title,
                "url": d.url,
                "date": d.date,
                "excerpt": cut(&d.text, 300)
            }));
        }
    }

    Ok(json!({ "query": query, "count": hits.len(), "results": hits }))
}

/// Fetches an HTTPS URL (handling arXiv /abs/ -> /html/ and GitHub README cleanly),
/// stores the full cleaned text in the run's Source Vault, and returns metadata + excerpt.
pub async fn fetch_source(work_dir: &Path, raw_url: &str) -> Result<Value> {
    let mut url = desk::canonical(raw_url)?;
    if url.starts_with("https://arxiv.org/abs/") {
        url = url.replace("/abs/", "/html/");
    }
    let cl = desk::client()?;
    let bytes = desk::load(&cl, &url).await?;
    let (title, body) = desk::extract_html(&bytes);
    let text = if body.is_empty() {
        cut(&desk::clean(&String::from_utf8_lossy(&bytes)), 24000)
    } else {
        body
    };
    ensure!(
        text.chars().count() >= 120,
        "Не удалось извлечь содержательный текст со страницы {url}"
    );
    let id = digest(&url);
    let src = Source {
        id: id.clone(),
        title: if title.is_empty() { url.clone() } else { title },
        url: url.clone(),
        date: chrono::Local::now().date_naive().to_string(),
        text: text.clone(),
    };
    let mut dossier = VaultDossier::load(work_dir);
    dossier.add_source(src.clone());
    dossier.save(work_dir)?;

    Ok(json!({
        "source_id": id,
        "title": src.title,
        "url": src.url,
        "chars": text.chars().count(),
        "text": cut(&text, 10000)
    }))
}

/// Reads a specific character slice of an already vaulted source (for deep reading).
pub fn read_vault_source(
    work_dir: &Path,
    source_id: &str,
    offset: usize,
    limit: usize,
) -> Result<Value> {
    let dossier = VaultDossier::load(work_dir);
    let src = dossier
        .sources
        .iter()
        .find(|s| s.id == source_id)
        .with_context(|| format!("Источник '{source_id}' отсутствует в Vault"))?;
    let chunk: String = src
        .text
        .chars()
        .skip(offset)
        .take(limit.clamp(200, 12000))
        .collect();
    Ok(json!({
        "source_id": src.id,
        "title": src.title,
        "url": src.url,
        "offset": offset,
        "total_chars": src.text.chars().count(),
        "chunk": chunk
    }))
}

/// Searches PORF's own published archive and Editorial Memory storylines.
pub fn search_archive(query: &str, limit: usize) -> Result<Value> {
    let d = db()?;
    let mut out = Vec::new();
    let terms = query
        .split_whitespace()
        .take(8)
        .map(|w| format!("\"{}\"*", w.replace('"', "\"\"")))
        .collect::<Vec<_>>()
        .join(" ");
    if !terms.is_empty()
        && let Ok(mut stmt) = d.prepare("SELECT id, body FROM search WHERE search MATCH ? LIMIT ?")
        && let Ok(rows) = stmt.query_map(rusqlite::params![terms, limit as i64], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        })
    {
        for row in rows.flatten() {
            out.push(json!({
                "kind": "archive",
                "id": row.0,
                "snippet": cut(&row.1, 320)
            }));
        }
    }
    // Also query storylines memory if present.
    if let Ok(memories) = crate::memory::search(query, limit) {
        for m in memories {
            out.push(json!({
                "kind": "storyline",
                "topic": m.topic,
                "date": m.date,
                "article_id": m.article_id,
                "thesis": m.thesis,
                "open_question": m.open_question
            }));
        }
    }
    Ok(json!({ "query": query, "hits": out }))
}
