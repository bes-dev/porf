//! **Agent-Native Web Surface & REST JSON API (`/llms.txt`, `/a/{slug}.md`, `/api/v1/*`, OpenAPI 3.1)**.

use super::*;

pub(super) async fn llms_txt() -> Response {
    let base = public_base();
    match tokio::task::spawn_blocking(move || cms::render_llms_txt(&base, false)).await {
        Ok(Ok(txt)) => (
            [(
                axum::http::header::CONTENT_TYPE,
                "text/plain; charset=utf-8",
            )],
            txt,
        )
            .into_response(),
        _ => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}

pub(super) async fn llms_full_txt() -> Response {
    let base = public_base();
    match tokio::task::spawn_blocking(move || cms::render_llms_txt(&base, true)).await {
        Ok(Ok(txt)) => (
            [(
                axum::http::header::CONTENT_TYPE,
                "text/markdown; charset=utf-8",
            )],
            txt,
        )
            .into_response(),
        _ => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}

pub(super) fn article_markdown_by_slug(raw_slug: &str, is_admin: bool) -> Result<Response> {
    let slug = raw_slug.strip_suffix(".md").unwrap_or(raw_slug);
    let Some((_, issue, art)) = find_article_by_slug(slug)? else {
        bail!("Статья не найдена");
    };
    if !art.is_public() && !is_admin {
        bail!("Статья не найдена");
    }
    let md = cms::render_article_markdown(&public_base(), &issue.date, &art);
    Ok((
        [(
            axum::http::header::CONTENT_TYPE,
            "text/markdown; charset=utf-8",
        )],
        md,
    )
        .into_response())
}

pub(super) async fn api_v1_openapi() -> Response {
    let base = public_base();
    let spec = json!({
        "openapi": "3.1.0",
        "info": {
            "title": format!("{} · PorfCMS Agent Publishing API", profile::get().name),
            "version": env!("CARGO_PKG_VERSION"),
            "description": "Agent-Native Publishing API (mirroring the 47-tool Publishing MCP at POST /mcp/publish). Authenticate with Authorization: Bearer <scoped_token>."
        },
        "servers": [{ "url": base }],
        "components": {
            "securitySchemes": {
                "bearerAuth": { "type": "http", "scheme": "bearer" }
            }
        },
        "security": [{ "bearerAuth": [] }],
        "paths": {
            "/llms.txt": { "get": { "summary": "AI-readable publication directory (Markdown)" } },
            "/llms-full.txt": { "get": { "summary": "AI-readable full text of recent published articles" } },
            "/a/{slug}.md": { "get": { "summary": "Pure Markdown story with YAML frontmatter and verbatim sources (alias /s/{slug}.md)" } },
            "/mcp/read": { "post": { "summary": "Public read-only Reader MCP (JSON-RPC 2.0) for external AI citation of verified Claims & Stories" } },
            "/mcp/publish": { "post": { "summary": "JSON-RPC 2.0 Publishing MCP endpoint (47 tools, RBAC, Assignment Desk, Radar Source Management, Media Importer & Epistemic Gatekeeper enforced)" } },
            "/api/v1/charter": { "get": { "summary": "Machine-readable vertical Domain Charter, autonomy policy & Taste Loop lessons" } },
            "/api/v1/claims": {
                "get": { "summary": "Query the verified Claim Graph (?status=&entity=&q=&limit=30)" },
                "post": { "summary": "Upsert an atomic Claim anchored to Source Vault quote_ids (No Quote — No Claim)" }
            },
            "/api/v1/sources": {
                "get": { "summary": "List primary sources registered in Source Vault (?tier=1..4)" },
                "post": { "summary": "Register a canonical primary source with tier and SHA-256 snapshot" }
            },
            "/api/v1/quotes": { "post": { "summary": "Register a verbatim quote anchored to a Source Vault entry" } },
            "/api/seismograph/signal": { "post": { "summary": "Ingest cross-domain signal from Seismograph" } },
            "/api/v1/breaking": { "post": { "summary": "Update or clear breaking news banner (seismograph/editor/admin)" } },
            "/api/v1/articles/{id}/updates": { "post": { "summary": "Append chronological update to a Living Story in place" } },
            "/api/v1/entities": {
                "get": { "summary": "List vertical domain entities with story counts" },
                "post": { "summary": "Create or update a domain entity (/entity/{slug})" }
            },
            "/api/v1/digests": {
                "get": { "summary": "List assembled daily/weekly digests" },
                "post": { "summary": "Assemble a zero-LLM daily/weekly digest from published Living Stories" }
            },
            "/api/v1/context": { "get": { "summary": "Full editorial onboarding context (voice, rules, lessons, tags, recent titles)" } },
            "/api/v1/search": { "get": { "summary": "FTS5 BM25 archive search (?q=...&limit=15)" } },
            "/api/v1/analytics": { "get": { "summary": "Privacy-first readership analytics (?days=7)" } },
            "/api/v1/articles": { "post": { "summary": "Idempotent article/draft creation (supports Idempotency-Key header)" } },
            "/api/v1/articles/{id}": {
                "get": { "summary": "Fetch full article JSON with version and taxonomy" },
                "patch": { "summary": "Optimistic-locked partial update (expected_version) with revision snapshot" }
            },
            "/api/v1/articles/{id}/blocks": { "post": { "summary": "Surgical block patch (replace|insert|append|delete)" } },
            "/api/v1/lint": { "post": { "summary": "Run editorial anti-slop & structural Quality Gate on draft JSON" } },
            "/api/v1/webhooks": {
                "get": { "summary": "List configured outgoing HMAC-signed webhooks" },
                "post": { "summary": "Create or update an outgoing webhook" }
            }
        }
    });
    axum::Json(spec).into_response()
}

pub(super) async fn api_v1_context() -> Response {
    match tokio::task::spawn_blocking(cms::editorial_context_json).await {
        Ok(Ok(v)) => axum::Json(v).into_response(),
        Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct V1SearchQuery {
    q: String,
    limit: Option<usize>,
}

pub(super) async fn api_v1_search(Query(q): Query<V1SearchQuery>) -> Response {
    let lim = q.limit.unwrap_or(15).clamp(1, 50);
    match tokio::task::spawn_blocking(move || cms::search_articles_json(&q.q, lim)).await {
        Ok(Ok(v)) => axum::Json(v).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct V1DaysQuery {
    days: Option<u64>,
}

pub(super) async fn api_v1_analytics(Query(q): Query<V1DaysQuery>) -> Response {
    let days = q.days.unwrap_or(7).clamp(1, 90);
    match tokio::task::spawn_blocking(move || cms::analytics_summary_json(days)).await {
        Ok(Ok(v)) => axum::Json(v).into_response(),
        Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

pub(super) async fn api_v1_create_article(
    headers: axum::http::HeaderMap,
    axum::Json(mut input): axum::Json<cms::CreateArticleInput>,
) -> Response {
    let role = caller_role(&headers);
    let st = input.status.trim().to_lowercase();
    if (st == "published" || st == "scheduled") && !cms::role_can_publish(&role) {
        return (
            StatusCode::FORBIDDEN,
            format!("Роль '{role}' не может публиковать материалы напрямую (разрешено только status='draft' или 'review')"),
        )
            .into_response();
    }
    if input.idempotency_key.trim().is_empty()
        && let Some(k) = headers.get("idempotency-key").and_then(|v| v.to_str().ok())
    {
        input.idempotency_key = k.trim().to_owned();
    }
    match tokio::task::spawn_blocking(move || -> Result<(cms::ArticleMutationResult, Option<String>)> {
        let mut hold_reason = None;
        if cms::normalize_status(&input.status) == "published" {
            let probe = Article {
                format: input.format.clone(),
                story: Story {
                    title: input.title.clone(),
                    lead: input.lead.clone(),
                    blocks: input.blocks.clone(),
                },
                evidence: input.evidence.clone(),
                updates: input.updates.clone(),
                ..Default::default()
            };
            if let Some(reason) = cms::evaluate_publish_autonomy(&probe, &role, false) {
                input.status = "review".into();
                hold_reason = Some(reason);
            }
        }
        Ok((cms::create_article_idempotent(input)?, hold_reason))
    })
    .await
    {
        Ok(Ok((res, hold_reason))) => {
            let status = if res.created {
                StatusCode::CREATED
            } else {
                StatusCode::OK
            };
            let mut val = serde_json::to_value(&res).unwrap_or_default();
            if let Some(reason) = hold_reason {
                val["held_for_review"] = json!(true);
                val["gatekeeper_reason"] = json!(reason);
            }
            (status, axum::Json(val)).into_response()
        }
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

pub(super) async fn api_v1_get_article(Route(id): Route<String>) -> Response {
    let res = tokio::task::spawn_blocking(move || -> Result<serde_json::Value> {
        let (num, _, art) =
            find_article(&id)?.with_context(|| format!("Статья '{id}' не найдена"))?;
        let version = cms::article_version(&id)?;
        let taxonomy = cms::get_article_taxonomy(&id)?;
        Ok(json!({
            "issue_num": num,
            "version": version,
            "taxonomy": taxonomy,
            "article": art
        }))
    })
    .await;
    match res {
        Ok(Ok(v)) => axum::Json(v).into_response(),
        Ok(Err(e)) => (StatusCode::NOT_FOUND, e.to_string()).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

pub(super) async fn api_v1_patch_article(
    Route(id): Route<String>,
    headers: axum::http::HeaderMap,
    axum::Json(patch): axum::Json<cms::UpdateArticlePatch>,
) -> Response {
    let role = caller_role(&headers);
    if let Some(ref st) = patch.status {
        let low = st.trim().to_lowercase();
        if (low == "published" || low == "scheduled") && !cms::role_can_publish(&role) {
            return (
                StatusCode::FORBIDDEN,
                format!("Роль '{role}' не может переводить материал в статус '{low}'"),
            )
                .into_response();
        }
    }
    match tokio::task::spawn_blocking(move || -> Result<(cms::ArticleMutationResult, Option<String>)> {
        let mut patch = patch;
        let mut hold_reason = None;
        if patch
            .status
            .as_deref()
            .is_some_and(|s| cms::normalize_status(s) == "published")
            && let Some((_, _, mut cur)) = find_article(&id)?
        {
            if let Some(ref b) = patch.blocks {
                cur.story.blocks = b.clone();
            }
            if let Some(reason) = cms::evaluate_publish_autonomy(&cur, &role, false) {
                patch.status = Some("review".into());
                hold_reason = Some(reason);
            }
        }
        Ok((cms::update_article_versioned(&id, patch)?, hold_reason))
    })
    .await
    {
        Ok(Ok((res, hold_reason))) => {
            let mut val = serde_json::to_value(&res).unwrap_or_default();
            if let Some(reason) = hold_reason {
                val["held_for_review"] = json!(true);
                val["gatekeeper_reason"] = json!(reason);
            }
            axum::Json(val).into_response()
        }
        Ok(Err(e)) => {
            let msg = e.to_string();
            let code = if msg.contains("Конфликт версий") {
                StatusCode::CONFLICT
            } else {
                StatusCode::BAD_REQUEST
            };
            (code, msg).into_response()
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

#[derive(Deserialize)]
pub(super) struct V1PatchBlockBody {
    op: String,
    #[serde(default)]
    index: usize,
    #[serde(default)]
    block: Option<Block>,
    #[serde(default)]
    expected_version: Option<i64>,
    #[serde(default)]
    note: String,
}

pub(super) async fn api_v1_patch_block(
    Route(id): Route<String>,
    headers: axum::http::HeaderMap,
    axum::Json(body): axum::Json<V1PatchBlockBody>,
) -> Response {
    let role = caller_role(&headers);
    if !cms::role_can_publish(&role) {
        return (
            StatusCode::FORBIDDEN,
            format!("Роль '{role}' не может изменять блоки существующей статьи"),
        )
            .into_response();
    }
    match tokio::task::spawn_blocking(move || {
        cms::patch_article_block(
            &id,
            &body.op,
            body.index,
            body.block,
            body.expected_version,
            &body.note,
        )
    })
    .await
    {
        Ok(Ok(res)) => axum::Json(res).into_response(),
        Ok(Err(e)) => {
            let msg = e.to_string();
            let code = if msg.contains("Конфликт версий") {
                StatusCode::CONFLICT
            } else {
                StatusCode::BAD_REQUEST
            };
            (code, msg).into_response()
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

pub(super) async fn api_v1_lint(axum::Json(article): axum::Json<Article>) -> Response {
    match tokio::task::spawn_blocking(move || cms::lint_draft_json(&article)).await {
        Ok(Ok(v)) => axum::Json(v).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

pub(super) async fn api_v1_list_webhooks(headers: axum::http::HeaderMap) -> Response {
    let role = caller_role(&headers);
    if role != "admin" {
        return (StatusCode::FORBIDDEN, "Управление webhooks доступно только роли admin").into_response();
    }
    match tokio::task::spawn_blocking(cms::list_webhooks).await {
        Ok(Ok(v)) => {
            let redacted: Vec<serde_json::Value> = v
                .into_iter()
                .map(|w| {
                    json!({
                        "id": w.id,
                        "label": w.label,
                        "url": w.url,
                        "events": w.events,
                        "has_secret": !w.secret.trim().is_empty(),
                        "active": w.active,
                        "created_at": w.created_at
                    })
                })
                .collect();
            axum::Json(redacted).into_response()
        }
        _ => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct V1WebhookBody {
    label: String,
    url: String,
    events: String,
    secret: String,
}

pub(super) async fn api_v1_upsert_webhook(
    headers: axum::http::HeaderMap,
    axum::Json(b): axum::Json<V1WebhookBody>,
) -> Response {
    let role = caller_role(&headers);
    if role != "admin" {
        return (StatusCode::FORBIDDEN, "Управление webhooks доступно только роли admin").into_response();
    }
    match tokio::task::spawn_blocking(move || {
        cms::upsert_webhook(&b.label, &b.url, &b.events, &b.secret)
    })
    .await
    {
        Ok(Ok(v)) => (
            StatusCode::CREATED,
            axum::Json(json!({
                "id": v.id,
                "label": v.label,
                "url": v.url,
                "events": v.events,
                "has_secret": !v.secret.trim().is_empty(),
                "active": v.active,
                "created_at": v.created_at
            })),
        )
            .into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct V1BreakingBody {
    text: String,
    url: String,
    active: Option<bool>,
}

pub(super) async fn api_v1_set_breaking(
    headers: axum::http::HeaderMap,
    axum::Json(b): axum::Json<V1BreakingBody>,
) -> Response {
    let role = caller_role(&headers);
    if role != "seismograph" && !cms::role_can_publish(&role) {
        return (
            StatusCode::FORBIDDEN,
            format!("Роль '{role}' не может управлять баннером СРОЧНО"),
        )
            .into_response();
    }
    let active = b.active.unwrap_or(!b.text.trim().is_empty());
    match tokio::task::spawn_blocking(move || cms::set_breaking_banner(&b.text, &b.url, active))
        .await
    {
        Ok(Ok(v)) => axum::Json(v).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct V1StoryUpdateBody {
    headline: String,
    body: String,
    source_url: String,
    significance: Option<f64>,
    tldr: Option<Vec<String>>,
    expected_version: Option<i64>,
}

pub(super) async fn api_v1_append_update(
    Route(id): Route<String>,
    headers: axum::http::HeaderMap,
    axum::Json(b): axum::Json<V1StoryUpdateBody>,
) -> Response {
    let role = caller_role(&headers);
    if !cms::role_can_publish(&role) {
        return (
            StatusCode::FORBIDDEN,
            format!("Роль '{role}' не может публиковать обновления Живого Сюжета"),
        )
            .into_response();
    }
    match tokio::task::spawn_blocking(move || {
        cms::append_story_update(
            &id,
            &b.headline,
            &b.body,
            &b.source_url,
            b.significance,
            b.tldr,
            b.expected_version,
        )
    })
    .await
    {
        Ok(Ok(res)) => axum::Json(res).into_response(),
        Ok(Err(e)) => {
            let msg = e.to_string();
            let code = if msg.contains("Конфликт версий") {
                StatusCode::CONFLICT
            } else {
                StatusCode::BAD_REQUEST
            };
            (code, msg).into_response()
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

pub(super) async fn api_v1_list_entities() -> Response {
    match tokio::task::spawn_blocking(|| cms::list_entities(100)).await {
        Ok(Ok(v)) => axum::Json(v).into_response(),
        _ => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct V1EntityBody {
    slug: String,
    name: String,
    kind: String,
    summary: String,
}

pub(super) async fn api_v1_upsert_entity(axum::Json(b): axum::Json<V1EntityBody>) -> Response {
    match tokio::task::spawn_blocking(move || {
        cms::upsert_entity(&b.slug, &b.name, &b.kind, &b.summary)
    })
    .await
    {
        Ok(Ok(v)) => (StatusCode::CREATED, axum::Json(v)).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

pub(super) async fn api_v1_list_digests() -> Response {
    match tokio::task::spawn_blocking(|| cms::list_digests(30)).await {
        Ok(Ok(v)) => axum::Json(v).into_response(),
        _ => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct V1DigestBody {
    kind: String,
    hours: Option<i64>,
    min_significance: Option<f64>,
    title: String,
    intro: String,
}

pub(super) async fn api_v1_build_digest(
    headers: axum::http::HeaderMap,
    axum::Json(b): axum::Json<V1DigestBody>,
) -> Response {
    let role = caller_role(&headers);
    if !cms::role_can_publish(&role) {
        return (
            StatusCode::FORBIDDEN,
            format!("Роль '{role}' не может публиковать дайджесты"),
        )
            .into_response();
    }
    let base = public_base();
    match tokio::task::spawn_blocking(move || {
        cms::build_digest(
            if b.kind.is_empty() { "daily" } else { &b.kind },
            b.hours.unwrap_or(24),
            b.min_significance.unwrap_or(0.0),
            &b.title,
            &b.intro,
            &base,
        )
    })
    .await
    {
        Ok(Ok(v)) => (StatusCode::CREATED, axum::Json(v)).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

/// Публичный Read-Only Reader MCP (`POST /mcp/read`) для внешних ИИ-систем и цитирования фактов.
pub(super) async fn api_mcp_read(axum::Json(msg): axum::Json<serde_json::Value>) -> Response {
    match crate::mcp::handle_read_rpc(&msg).await {
        Some(v) => axum::Json(v).into_response(),
        None => StatusCode::NO_CONTENT.into_response(),
    }
}

/// Машиночитаемая Доменная Хартия (`GET /api/v1/charter`) — единый источник правды для Seismograph & Millwright.
pub(super) async fn api_v1_charter() -> Response {
    let res = tokio::task::spawn_blocking(|| -> Result<serde_json::Value> {
        let c = config()?;
        Ok(json!({
            "publication": {
                "name": c.publication.name,
                "lang": c.publication.lang,
                "tagline": c.publication.tagline,
            },
            "domain": c.domain,
            "autonomy": cms::get_autonomy_policy(),
            "sections": c.sections,
            "taste_diffs_count": cms::list_taste_diffs(50).map(|v| v.len()).unwrap_or(0),
            "reader_mcp": format!("{}/mcp/read", public_base()),
        }))
    })
    .await;
    match res {
        Ok(Ok(v)) => axum::Json(v).into_response(),
        Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct V1ClaimsQuery {
    status: String,
    entity: String,
    q: String,
    limit: Option<usize>,
}

pub(super) async fn api_v1_list_claims(Query(q): Query<V1ClaimsQuery>) -> Response {
    let lim = q.limit.unwrap_or(30).clamp(1, 200);
    match tokio::task::spawn_blocking(move || cms::list_claims(&q.status, &q.entity, &q.q, lim))
        .await
    {
        Ok(Ok(list)) => axum::Json(json!({ "count": list.len(), "claims": list })).into_response(),
        Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct V1UpsertClaimBody {
    id: String,
    statement: String,
    quote_ids: Vec<String>,
    entity_slugs: Vec<String>,
}

pub(super) async fn api_v1_upsert_claim(
    headers: axum::http::HeaderMap,
    axum::Json(b): axum::Json<V1UpsertClaimBody>,
) -> Response {
    let role = caller_role(&headers);
    match tokio::task::spawn_blocking(move || {
        cms::upsert_claim(&b.id, &b.statement, &b.quote_ids, &role, &b.entity_slugs)
    })
    .await
    {
        Ok(Ok(c)) => (StatusCode::CREATED, axum::Json(c)).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct V1SourcesQuery {
    tier: Option<u8>,
    limit: Option<usize>,
}

pub(super) async fn api_v1_list_sources(Query(q): Query<V1SourcesQuery>) -> Response {
    let lim = q.limit.unwrap_or(60).clamp(1, 200);
    match tokio::task::spawn_blocking(move || cms::list_sources(q.tier, lim)).await {
        Ok(Ok(list)) => axum::Json(json!({ "count": list.len(), "sources": list })).into_response(),
        Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct V1UpsertSourceBody {
    url: String,
    title: String,
    source_type: String,
    tier: Option<u8>,
    published_at: String,
    snapshot_excerpt: String,
}

pub(super) async fn api_v1_upsert_source(
    axum::Json(b): axum::Json<V1UpsertSourceBody>,
) -> Response {
    match tokio::task::spawn_blocking(move || {
        cms::upsert_source(
            &b.url,
            &b.title,
            if b.source_type.is_empty() {
                "media"
            } else {
                &b.source_type
            },
            b.tier.unwrap_or(2),
            &b.published_at,
            &b.snapshot_excerpt,
        )
    })
    .await
    {
        Ok(Ok(s)) => (StatusCode::CREATED, axum::Json(s)).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct V1UpsertQuoteBody {
    source_id: String,
    verbatim_text: String,
    context_locator: String,
}

pub(super) async fn api_v1_upsert_quote(axum::Json(b): axum::Json<V1UpsertQuoteBody>) -> Response {
    match tokio::task::spawn_blocking(move || {
        cms::upsert_quote(&b.source_id, &b.verbatim_text, &b.context_locator)
    })
    .await
    {
        Ok(Ok(q)) => (StatusCode::CREATED, axum::Json(q)).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct V1PitchesQuery {
    decision: String,
    status: String,
    limit: Option<usize>,
}

pub(super) async fn api_v1_list_pitches(
    Query(q): Query<V1PitchesQuery>,
) -> Response {
    match tokio::task::spawn_blocking(move || {
        cms::list_pitches(&q.decision, &q.status, q.limit.unwrap_or(60))
    })
    .await
    {
        Ok(Ok(list)) => axum::Json(list).into_response(),
        Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

pub(super) async fn api_v1_record_pitch(
    headers: axum::http::HeaderMap,
    axum::Json(input): axum::Json<cms::PitchInput>,
) -> Response {
    let role = caller_role(&headers);
    if !cms::role_can_publish(&role) {
        return (
            StatusCode::FORBIDDEN,
            format!("Роль '{role}' не может фиксировать решения Планёрки"),
        )
            .into_response();
    }
    match tokio::task::spawn_blocking(move || cms::record_pitch(input)).await {
        Ok(Ok(p)) => (StatusCode::CREATED, axum::Json(p)).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct V1EditorialContextQuery {
    window_hours: Option<i64>,
    limit: Option<usize>,
}

pub(super) async fn api_v1_editorial_context(
    Query(q): Query<V1EditorialContextQuery>,
) -> Response {
    let wh = q.window_hours.unwrap_or(48).clamp(1, 168);
    let lim = q.limit.unwrap_or(45).clamp(1, 80);
    let cands = cms::fetch_seismograph_candidates(wh, lim).await;
    match tokio::task::spawn_blocking(move || cms::build_editorial_context(wh, cands)).await {
        Ok(Ok(v)) => axum::Json(v).into_response(),
        Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}
