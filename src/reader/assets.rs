//! Статические ресурсы (CSS/JS, favicon, manifest), кэш OG PNG, отдача `/media/{id}`, подписки и Prometheus `/metrics`.

use super::*;

pub(super) fn serve_asset(
    headers: &axum::http::HeaderMap,
    etag: &str,
    content_type: &'static str,
    body: &'static str,
) -> Response {
    let quoted = format!("\"{etag}\"");
    if headers
        .get("if-none-match")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.trim() == quoted)
    {
        return (
            StatusCode::NOT_MODIFIED,
            [
                (axum::http::header::ETAG, quoted),
                (
                    axum::http::header::CACHE_CONTROL,
                    "public, max-age=31536000, immutable".to_owned(),
                ),
            ],
        )
            .into_response();
    }
    (
        [
            (axum::http::header::CONTENT_TYPE, content_type.to_owned()),
            (axum::http::header::ETAG, quoted),
            (
                axum::http::header::CACHE_CONTROL,
                "public, max-age=31536000, immutable".to_owned(),
            ),
        ],
        body,
    )
        .into_response()
}
pub(super) async fn asset_css(headers: axum::http::HeaderMap) -> Response {
    serve_asset(&headers, css_ver(), "text/css; charset=utf-8", CSS)
}
pub(super) async fn asset_js(headers: axum::http::HeaderMap) -> Response {
    serve_asset(
        &headers,
        js_ver(),
        "application/javascript; charset=utf-8",
        JS,
    )
}
pub(super) fn og_cache() -> &'static Mutex<std::collections::HashMap<String, Vec<u8>>> {
    static CACHE: OnceLock<Mutex<std::collections::HashMap<String, Vec<u8>>>> = OnceLock::new();
    CACHE.get_or_init(Default::default)
}

pub(super) async fn og_cached_response(
    headers: &axum::http::HeaderMap,
    key: String,
    render_fn: impl FnOnce() -> Vec<u8> + Send + 'static,
) -> Response {
    let etag = format!("\"{}\"", &digest(&key)[..12]);
    if headers
        .get("if-none-match")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.trim() == etag)
    {
        return (
            StatusCode::NOT_MODIFIED,
            [
                (axum::http::header::ETAG, etag),
                (
                    axum::http::header::CACHE_CONTROL,
                    "public, max-age=86400".to_owned(),
                ),
            ],
        )
            .into_response();
    }
    let bytes = if let Some(hit) = og_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&key)
        .cloned()
    {
        hit
    } else {
        let Ok(rendered) = tokio::task::spawn_blocking(render_fn).await else {
            return StatusCode::INTERNAL_SERVER_ERROR.into_response();
        };
        let mut cache = og_cache().lock().unwrap_or_else(|e| e.into_inner());
        if cache.len() >= 64 {
            cache.clear();
        }
        cache.insert(key, rendered.clone());
        rendered
    };
    (
        [
            (axum::http::header::CONTENT_TYPE, "image/png".to_owned()),
            (axum::http::header::ETAG, etag),
            (
                axum::http::header::CACHE_CONTROL,
                "public, max-age=86400".to_owned(),
            ),
        ],
        bytes,
    )
        .into_response()
}

pub(super) async fn og_site_png(headers: axum::http::HeaderMap) -> Response {
    let p = profile::get();
    let brand = p.name.clone();
    let title = p.tagline.join(" ");
    let key = format!("site:{brand}:{title}");
    let seed = key.clone();
    og_cached_response(&headers, key, move || {
        og::render_card_png(&brand, "ONLINE EDITION", &title, "", &seed)
    })
    .await
}

pub(super) async fn og_article_png(
    Route(raw): Route<String>,
    headers: axum::http::HeaderMap,
) -> Response {
    let id = raw.strip_suffix(".png").unwrap_or(&raw).to_owned();
    let found = tokio::task::spawn_blocking(move || find_article(&id))
        .await
        .ok()
        .and_then(Result::ok)
        .flatten();
    let Some((num, _issue, art)) = found else {
        return og_site_png(headers).await;
    };
    let brand = profile::get().name.clone();
    let kicker = format!("№ {num:03} · {}", art.section);
    let key = format!(
        "{}:{}:{}:{}",
        art.id, art.story.title, art.story.lead, art.updated_at
    );
    let seed = key.clone();
    let title = art.story.title;
    let lead = art.story.lead;
    og_cached_response(&headers, key, move || {
        og::render_card_png(&brand, &kicker, &title, &lead, &seed)
    })
    .await
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct SubscribeForm {
    email: String,
    topics: String,
    cadence: String,
}

pub(super) async fn subscribe_email(Form(f): Form<SubscribeForm>) -> Response {
    let cfg = config().ok();
    let needs_confirm = cfg
        .as_ref()
        .and_then(|c| c.email.as_ref())
        .is_some_and(|e| e.is_ready() && e.needs_confirm());
    match delivery::subscribe_segmented(&f.email, needs_confirm, &f.topics, &f.cadence) {
        Ok((addr, confirm_token, true)) => {
            if let Some(c) = cfg
                && let Err(e) = delivery::send_confirm_email(&c, &addr, &confirm_token).await
            {
                warn!(
                    "email",
                    "Не удалось отправить подтверждение на {addr}: {e:#}"
                );
            }
            info!("email", "Запрос подписки (ожидает подтверждения): {addr}");
            format!("Отправлено письмо для подтверждения подписки на {addr}").into_response()
        }
        Ok((addr, _, false)) => {
            info!("email", "Новая подписка: {addr}");
            format!("Подписка оформлена для {addr}").into_response()
        }
        Err(e) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    }
}

pub(super) async fn confirm_subscribe(Route(token): Route<String>) -> Response {
    let msg = match delivery::confirm_subscription(&token) {
        Ok(true) => "Подписка подтверждена! Вы будете получать утренние брифинги.",
        Ok(false) => "Ссылка подтверждения уже использована или недействительна.",
        Err(_) => "Не удалось подтвердить подписку.",
    };
    shell(
        "Подтверждение подписки",
        format!(
            r#"<div class="cabinet"><section class="cab-card"><h3>Рассылка {NAME}</h3><p style="margin:10px 0">{msg}</p><a class="btn-link" href="/">← На главную</a></section></div>"#
        ),
    )
    .into_response()
}

pub(super) async fn unsubscribe_confirm_page(Route(token): Route<String>) -> Response {
    shell(
        "Отписка",
        format!(
            r#"<div class="cabinet"><section class="cab-card"><h3>Отписка от рассылки {NAME}</h3><p style="margin:10px 0">Нажмите кнопку ниже, чтобы подтвердить отписку от рассылки брифингов.</p><form method="post" action="/unsubscribe/{}"><button class="btn-primary">Подтвердить отписку</button></form></section></div>"#,
            esc(&token)
        ),
    )
    .into_response()
}

pub(super) async fn unsubscribe_email_post(Route(token): Route<String>) -> Response {
    let msg = match delivery::unsubscribe(&token) {
        Ok(true) => "Вы успешно отписались от рассылки брифингов.",
        Ok(false) => "Подписка уже отменена или ссылка недействительна.",
        Err(_) => "Не удалось обработать запрос отписки.",
    };
    shell(
        "Отписка",
        format!(
            r#"<div class="cabinet"><section class="cab-card"><h3>Рассылка {NAME}</h3><p style="margin:10px 0">{msg}</p><a class="btn-link" href="/">← На главную</a></section></div>"#
        ),
    )
    .into_response()
}

pub(super) async fn prometheus_metrics() -> Response {
    let Ok(text) = tokio::task::spawn_blocking(|| -> Result<String> {
        flush_pageviews();
        let d = db()?;
        let issues: i64 = d
            .query_row("SELECT count(DISTINCT issue_day) FROM articles", [], |r| r.get(0))
            .unwrap_or(0);
        let articles: i64 = d
            .query_row("SELECT count(*) FROM articles", [], |r| r.get(0))
            .unwrap_or(0);
        let published: i64 = d
            .query_row(
                "SELECT count(*) FROM articles WHERE status='published'",
                [],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let drafts: i64 = d
            .query_row(
                "SELECT count(*) FROM articles WHERE status='draft'",
                [],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let review: i64 = d
            .query_row(
                "SELECT count(*) FROM articles WHERE status='review'",
                [],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let scheduled: i64 = d
            .query_row(
                "SELECT count(*) FROM articles WHERE status='scheduled'",
                [],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let subs: i64 = d
            .query_row(
                "SELECT count(*) FROM subscribers WHERE status='active'",
                [],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let webhooks: i64 = d
            .query_row("SELECT count(*) FROM webhooks WHERE active=1", [], |r| {
                r.get(0)
            })
            .unwrap_or(0);
        let tokens: i64 = d
            .query_row("SELECT count(*) FROM api_tokens WHERE active=1", [], |r| {
                r.get(0)
            })
            .unwrap_or(0);
        let since7 = (Local::now().date_naive() - chrono::Days::new(7)).to_string();
        let views7: i64 = d
            .query_row(
                "SELECT coalesce(sum(views),0) FROM page_stats WHERE day>=?",
                [&since7],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let open_sigs = pulse::recent_signals(200, false)
            .map(|v| v.len())
            .unwrap_or(0);
        Ok(format!(
            "# HELP porf_issues_total Total published issues\n\
             # TYPE porf_issues_total gauge\n\
             porf_issues_total {issues}\n\
             # HELP porf_articles_total Total articles in CMS\n\
             # TYPE porf_articles_total gauge\n\
             porf_articles_total {articles}\n\
             # HELP porf_articles_by_status Articles grouped by editorial workflow status\n\
             # TYPE porf_articles_by_status gauge\n\
             porf_articles_by_status{{status=\"published\"}} {published}\n\
             porf_articles_by_status{{status=\"draft\"}} {drafts}\n\
             porf_articles_by_status{{status=\"review\"}} {review}\n\
             porf_articles_by_status{{status=\"scheduled\"}} {scheduled}\n\
             # HELP porf_subscribers_active Active email subscribers\n\
             # TYPE porf_subscribers_active gauge\n\
             porf_subscribers_active {subs}\n\
             # HELP porf_webhooks_active Active outgoing HMAC webhooks\n\
             # TYPE porf_webhooks_active gauge\n\
             porf_webhooks_active {webhooks}\n\
             # HELP porf_api_tokens_active Active scoped API tokens\n\
             # TYPE porf_api_tokens_active gauge\n\
             porf_api_tokens_active {tokens}\n\
             # HELP porf_pageviews_7d Privacy-first article views in last 7 days\n\
             # TYPE porf_pageviews_7d gauge\n\
             porf_pageviews_7d {views7}\n\
             # HELP porf_signals_open Open Seismograph signals in inbox\n\
             # TYPE porf_signals_open gauge\n\
             porf_signals_open {open_sigs}\n"
        ))
    })
    .await
    else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    match text {
        Ok(body) => (
            [(
                axum::http::header::CONTENT_TYPE,
                "text/plain; version=0.0.4; charset=utf-8",
            )],
            body,
        )
            .into_response(),
        Err(e) => (StatusCode::SERVICE_UNAVAILABLE, e.to_string()).into_response(),
    }
}

pub(super) async fn favicon_svg() -> Response {
    let letter = profile::get()
        .name
        .chars()
        .next()
        .unwrap_or('P')
        .to_uppercase()
        .to_string();
    let svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><rect width="64" height="64" rx="14" fill="#5031bf"/><text x="32" y="44" text-anchor="middle" font-family="Georgia,serif" font-size="36" font-weight="700" fill="#fff">{}</text></svg>"##,
        esc(&letter)
    );
    (
        [
            (
                axum::http::header::CONTENT_TYPE,
                "image/svg+xml; charset=utf-8".to_owned(),
            ),
            (
                axum::http::header::CACHE_CONTROL,
                "public, max-age=86400".to_owned(),
            ),
        ],
        svg,
    )
        .into_response()
}
pub(super) async fn manifest_json() -> Response {
    let p = profile::get();
    let doc = json!({
        "name": p.name,
        "short_name": p.name,
        "description": p.tagline.join(" "),
        "start_url": "/",
        "display": "standalone",
        "background_color": "#fbfaf7",
        "theme_color": "#5031bf",
        "icons": [{ "src": "/favicon.svg", "sizes": "any", "type": "image/svg+xml" }]
    });
    (
        [
            (
                axum::http::header::CONTENT_TYPE,
                "application/manifest+json; charset=utf-8".to_owned(),
            ),
            (
                axum::http::header::CACHE_CONTROL,
                "public, max-age=3600".to_owned(),
            ),
        ],
        doc.to_string(),
    )
        .into_response()
}

pub(super) async fn serve_media(
    Route(id): Route<String>,
    headers: axum::http::HeaderMap,
) -> Response {
    let Ok(Some(item)) = cms::get_media(&id) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let etag = format!("\"{}\"", item.id);
    if headers
        .get("if-none-match")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.trim() == etag)
    {
        return (
            StatusCode::NOT_MODIFIED,
            [
                (axum::http::header::ETAG, etag),
                (
                    axum::http::header::CACHE_CONTROL,
                    "public, max-age=31536000, immutable".to_owned(),
                ),
            ],
        )
            .into_response();
    }
    let Ok(bytes) = cms::read_media_bytes(&item) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    (
        [
            (axum::http::header::CONTENT_TYPE, item.mime),
            (axum::http::header::ETAG, etag),
            (
                axum::http::header::CACHE_CONTROL,
                "public, max-age=31536000, immutable".to_owned(),
            ),
            (
                axum::http::header::X_CONTENT_TYPE_OPTIONS,
                "nosniff".to_owned(),
            ),
        ],
        bytes,
    )
        .into_response()
}

pub(super) async fn health() -> Response {
    match ops::status() {
        Ok(state) => axum::Json(state).into_response(),
        Err(_) => StatusCode::SERVICE_UNAVAILABLE.into_response(),
    }
}
