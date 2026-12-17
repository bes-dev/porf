//! Статические ассеты, PNG OpenGraph-кэш, email-подписки (DOI), Prometheus /metrics, RSS/JSON Feed/OPML/Sitemap.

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

#[derive(Deserialize)]
pub(super) struct SubscribeForm {
    email: String,
}

pub(super) async fn subscribe_email(Form(f): Form<SubscribeForm>) -> Response {
    let cfg = config().ok();
    let needs_confirm = cfg
        .as_ref()
        .and_then(|c| c.email.as_ref())
        .is_some_and(|e| e.is_ready() && e.needs_confirm());
    match delivery::subscribe(&f.email, needs_confirm) {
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
        Ok(true) => "Подписка подтверждена! Вы будете получать новые выпуски.",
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
            r#"<div class="cabinet"><section class="cab-card"><h3>Отписка от рассылки {NAME}</h3><p style="margin:10px 0">Нажмите кнопку ниже, чтобы подтвердить отписку от почтовых выпусков.</p><form method="post" action="/unsubscribe/{}"><button class="btn-primary">Подтвердить отписку</button></form></section></div>"#,
            esc(&token)
        ),
    )
    .into_response()
}

pub(super) async fn unsubscribe_email_post(Route(token): Route<String>) -> Response {
    let msg = match delivery::unsubscribe(&token) {
        Ok(true) => "Вы успешно отписались от почтовых выпусков.",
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
            .query_row("SELECT count(*) FROM issues", [], |r| r.get(0))
            .unwrap_or(0);
        let articles: i64 = d
            .query_row("SELECT count(*) FROM articles", [], |r| r.get(0))
            .unwrap_or(0);
        let subs: i64 = d
            .query_row(
                "SELECT count(*) FROM subscribers WHERE status='active'",
                [],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let today = Local::now().date_naive().to_string();
        let calls: i64 = d
            .query_row("SELECT used FROM calls WHERE day=?", [&today], |r| r.get(0))
            .optional()?
            .unwrap_or(0);
        let since7 = (Local::now().date_naive() - chrono::Days::new(7)).to_string();
        let views7: i64 = d
            .query_row(
                "SELECT coalesce(sum(views),0) FROM page_stats WHERE day>=?",
                [&since7],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let now_s = Local::now().timestamp();
        let ev = factory::runtime::eval_stats(&d, now_s - 30 * 86400).unwrap_or_default();
        let day_ms = Local::now().timestamp_millis() - 86_400_000;
        let cost24: f64 = journal::models(day_ms)
            .unwrap_or_default()
            .iter()
            .map(|m| m.cost_usd)
            .sum();
        let (p_ok, p_tot) = pulse::scan()
            .ok()
            .flatten()
            .map(|s| (s.1, s.2))
            .unwrap_or((0, 0));
        Ok(format!(
            "# HELP porf_issues_total Total published issues\n\
             # TYPE porf_issues_total gauge\n\
             porf_issues_total {issues}\n\
             # HELP porf_articles_total Total published articles\n\
             # TYPE porf_articles_total gauge\n\
             porf_articles_total {articles}\n\
             # HELP porf_subscribers_active Active email subscribers\n\
             # TYPE porf_subscribers_active gauge\n\
             porf_subscribers_active {subs}\n\
             # HELP porf_llm_calls_today Cloud LLM calls used today\n\
             # TYPE porf_llm_calls_today gauge\n\
             porf_llm_calls_today {calls}\n\
             # HELP porf_llm_cost_24h_usd Estimated LLM spend over last 24h in USD\n\
             # TYPE porf_llm_cost_24h_usd gauge\n\
             porf_llm_cost_24h_usd {cost24:.6}\n\
             # HELP porf_pageviews_7d Privacy-first article views in last 7 days\n\
             # TYPE porf_pageviews_7d gauge\n\
             porf_pageviews_7d {views7}\n\
             # HELP porf_pulse_sources_ok Healthy Pulse sources in last scan\n\
             # TYPE porf_pulse_sources_ok gauge\n\
             porf_pulse_sources_ok {p_ok}\n\
             porf_pulse_sources_total {p_tot}\n\
             # HELP porf_factory_runs_30d Dark Factory runs in last 30 days by status\n\
             # TYPE porf_factory_runs_30d gauge\n\
             porf_factory_runs_30d{{status=\"done\"}} {}\n\
             porf_factory_runs_30d{{status=\"rejected\"}} {}\n\
             porf_factory_runs_30d{{status=\"error\"}} {}\n\
             porf_factory_runs_30d{{status=\"waiting_human\"}} {}\n",
            ev.done_runs, ev.rejected_runs, ev.error_runs, ev.waiting_runs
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
pub(super) async fn robots_txt() -> Response {
    let base = public_base();
    let txt = format!(
        "User-agent: *\nDisallow: /desk\nDisallow: /journal\nDisallow: /runs/\nDisallow: /preview/\nSitemap: {base}/sitemap.xml\nSitemap: {base}/news-sitemap.xml\n"
    );
    (
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; charset=utf-8",
        )],
        txt,
    )
        .into_response()
}

/// Google News Sitemap (строгое 48-часовое окно, протокол sitemap-news/0.9).
pub(super) async fn news_sitemap_xml() -> Response {
    let base = public_base();
    let pub_name = profile::get().name;
    let lang = profile::get().lang;
    let cutoff = Local::now().date_naive() - chrono::Days::new(2);
    let mut xml = String::from(
        r#"<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" xmlns:news="http://www.google.com/schemas/sitemap-news/0.9">"#,
    );
    if let Ok(issues) = archive() {
        for (_, i) in issues {
            let is_recent =
                chrono::NaiveDate::parse_from_str(&i.date, "%F").is_ok_and(|d| d >= cutoff);
            if !is_recent {
                continue;
            }
            for a in i.articles.into_iter().filter(Article::is_public) {
                let _ = write!(
                    xml,
                    "<url><loc>{}{}</loc><news:news><news:publication><news:name>{}</news:name><news:language>{}</news:language></news:publication><news:publication_date>{}T08:00:00Z</news:publication_date><news:title>{}</news:title></news:news></url>",
                    esc(&base),
                    esc(&a.canonical_path()),
                    esc(&pub_name),
                    esc(&lang),
                    esc(&i.date),
                    esc(&a.story.title),
                );
            }
        }
    }
    xml.push_str("</urlset>");
    (
        [(
            axum::http::header::CONTENT_TYPE,
            "application/xml; charset=utf-8",
        )],
        xml,
    )
        .into_response()
}

/// Публичная отдача файлов встроенной медиатеки (`/media/{id}`) с immutable кэшированием.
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
pub(super) async fn sitemap_xml() -> Response {
    let base = public_base();
    let mut xml = String::from(
        r#"<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">"#,
    );
    for path in ["/", "/archive", "/pulse", "/essays", "/notebook"] {
        let _ = write!(xml, "<url><loc>{}{path}</loc></url>", esc(&base));
    }
    if let Ok(issues) = archive() {
        for (n, i) in issues {
            let _ = write!(
                xml,
                "<url><loc>{}/issue/{n}</loc><lastmod>{}</lastmod></url>",
                esc(&base),
                esc(&i.date)
            );
            for a in i.articles.into_iter().filter(Article::is_public) {
                let _ = write!(
                    xml,
                    "<url><loc>{}{}</loc><lastmod>{}</lastmod></url>",
                    esc(&base),
                    esc(&a.canonical_path()),
                    esc(&i.date)
                );
            }
        }
    }
    if let Ok(pages) = cms::list_pages() {
        for p in pages {
            let _ = write!(
                xml,
                "<url><loc>{}/p/{}</loc></url>",
                esc(&base),
                esc(&p.slug)
            );
        }
    }
    if let Ok(tags) = cms::list_tags_with_counts() {
        for t in tags.into_iter().filter(|t| t.count > 0) {
            let _ = write!(
                xml,
                "<url><loc>{}/tag/{}</loc></url>",
                esc(&base),
                esc(&t.slug)
            );
        }
    }
    if let Ok(series) = cms::list_series() {
        for ser in series.into_iter().filter(|s| s.count > 0) {
            let _ = write!(
                xml,
                "<url><loc>{}/series/{}</loc></url>",
                esc(&base),
                esc(&ser.slug)
            );
        }
    }
    if let Ok(authors) = cms::list_authors() {
        for au in authors {
            let _ = write!(
                xml,
                "<url><loc>{}/author/{}</loc></url>",
                esc(&base),
                esc(&au.slug)
            );
        }
    }
    if !config().map(|c| c.server.public).unwrap_or(false)
        && let Ok(posts) = essays::list()
    {
        for p in posts.into_iter().take(120) {
            let _ = write!(
                xml,
                "<url><loc>{}/essay/{}</loc></url>",
                esc(&base),
                esc(&p.id)
            );
        }
    }
    xml.push_str("</urlset>");
    (
        [(
            axum::http::header::CONTENT_TYPE,
            "application/xml; charset=utf-8",
        )],
        xml,
    )
        .into_response()
}
pub(super) fn rfc2822_date(iso: &str) -> String {
    chrono::NaiveDate::parse_from_str(iso, "%F")
        .ok()
        .and_then(|d| d.and_hms_opt(8, 0, 0))
        .map(|dt| {
            chrono::DateTime::<chrono::Utc>::from_naive_utc_and_offset(dt, chrono::Utc).to_rfc2822()
        })
        .unwrap_or_default()
}
pub(super) fn render_rss(filter_section: Option<&str>) -> Result<String> {
    let issues = archive()?;
    let base = public_base();
    let name_esc = esc(&NAME.to_string());
    let title = match filter_section {
        Some(sec) => format!("{name_esc} · {}", esc(sec)),
        None => format!("{name_esc} · {}", esc(&PERSONA.to_string())),
    };
    let mut xml = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><rss version="2.0" xmlns:content="http://purl.org/rss/1.0/modules/content/"><channel><title>{title}</title><link>{}/</link><description>{}</description><language>{LANG}</language>"#,
        esc(&base),
        esc(&profile::get().tagline.join(" "))
    );
    let mut count = 0usize;
    for (n, i) in issues {
        let pub_date = rfc2822_date(&i.date);
        for a in i.articles.into_iter().filter(Article::is_public) {
            if let Some(sec) = filter_section
                && !a.section.eq_ignore_ascii_case(sec)
            {
                continue;
            }
            let u = format!("{base}{}", a.canonical_path());
            let html_body = prose(&a).replace("]]>", "]]]]><![CDATA[>");
            let _ = write!(
                xml,
                "<item><title>{}</title><link>{u}</link><guid>{u}</guid><category>{}</category>{}<description>{}</description><content:encoded><![CDATA[<p><em>Выпуск № {n:03}</em></p>{html_body}]]></content:encoded></item>",
                esc(&a.story.title),
                esc(&a.section),
                if pub_date.is_empty() {
                    String::new()
                } else {
                    format!("<pubDate>{pub_date}</pubDate>")
                },
                esc(&a.story.lead)
            );
            count += 1;
            if count >= 40 {
                break;
            }
        }
        if count >= 40 {
            break;
        }
    }
    xml.push_str("</channel></rss>");
    Ok(xml)
}
pub(super) async fn feed() -> Response {
    match render_rss(None) {
        Ok(xml) => (
            [(
                axum::http::header::CONTENT_TYPE,
                "application/rss+xml; charset=utf-8",
            )],
            xml,
        )
            .into_response(),
        Err(_) => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}
pub(super) async fn section_feed(Route(raw): Route<String>) -> Response {
    let sec = raw.strip_suffix(".xml").unwrap_or(&raw);
    match render_rss(Some(sec)) {
        Ok(xml) => (
            [(
                axum::http::header::CONTENT_TYPE,
                "application/rss+xml; charset=utf-8",
            )],
            xml,
        )
            .into_response(),
        Err(_) => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}
pub(super) async fn feed_json() -> Response {
    let Ok(issues) = archive() else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    let base = public_base();
    let p = profile::get();
    let mut items = Vec::new();
    for (n, i) in issues {
        for a in i.articles {
            items.push(json!({
                "id": a.id,
                "url": format!("{base}/read/{}", a.id),
                "title": a.story.title,
                "summary": a.story.lead,
                "content_html": prose(&a),
                "date_published": format!("{}T08:00:00Z", i.date),
                "tags": [a.section, format!("issue-{n:03}")],
                "authors": [{ "name": p.persona }],
            }));
            if items.len() >= 40 {
                break;
            }
        }
        if items.len() >= 40 {
            break;
        }
    }
    let doc = json!({
        "version": "https://jsonfeed.org/version/1.1",
        "title": p.name,
        "home_page_url": format!("{base}/"),
        "feed_url": format!("{base}/feed.json"),
        "description": p.tagline.join(" "),
        "language": p.lang,
        "items": items
    });
    (
        [(
            axum::http::header::CONTENT_TYPE,
            "application/feed+json; charset=utf-8",
        )],
        doc.to_string(),
    )
        .into_response()
}
pub(super) async fn opml_export() -> Response {
    let Ok(c) = config() else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    let mut xml = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><opml version="2.0"><head><title>{} Feeds</title></head><body>"#,
        esc(&NAME.to_string())
    );
    let mut seen = HashSet::new();
    if let Ok(lines) = pulse::lineup(&c) {
        xml.push_str(r#"<outline text="Pulse" title="Pulse">"#);
        for l in lines {
            if seen.insert(l.url.clone()) {
                let title = if l.label.is_empty() { &l.url } else { &l.label };
                let _ = write!(
                    xml,
                    r#"<outline type="rss" text="{0}" title="{0}" xmlUrl="{1}"/>"#,
                    esc(title),
                    esc(&l.url)
                );
            }
        }
        xml.push_str("</outline>");
    }
    if !c.authors.is_empty() {
        xml.push_str(r#"<outline text="Essayists" title="Essayists">"#);
        for (author, url) in &c.authors {
            if seen.insert(url.clone()) {
                let _ = write!(
                    xml,
                    r#"<outline type="rss" text="{0}" title="{0}" xmlUrl="{1}"/>"#,
                    esc(author),
                    esc(url)
                );
            }
        }
        xml.push_str("</outline>");
    }
    xml.push_str("</body></opml>");
    (
        [(
            axum::http::header::CONTENT_TYPE,
            "text/x-opml; charset=utf-8",
        )],
        xml,
    )
        .into_response()
}
#[derive(Deserialize)]
pub(super) struct OpmlForm {
    opml: String,
}
pub(super) fn parse_opml_urls(xml: &str) -> Vec<(String, String)> {
    let doc = scraper::Html::parse_fragment(xml);
    let Ok(sel) = scraper::Selector::parse("outline[xmlurl]") else {
        return vec![];
    };
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for el in doc.select(&sel) {
        let Some(url) = el.value().attr("xmlurl").map(str::trim) else {
            continue;
        };
        if url.starts_with("https://") && seen.insert(url.to_owned()) {
            let title = el
                .value()
                .attr("title")
                .or_else(|| el.value().attr("text"))
                .unwrap_or_default()
                .trim()
                .to_owned();
            out.push((url.to_owned(), title));
        }
    }
    out
}
pub(super) async fn opml_import(Form(f): Form<OpmlForm>) -> Response {
    let feeds = parse_opml_urls(&f.opml);
    if feeds.is_empty() {
        return (StatusCode::BAD_REQUEST, "В OPML не найдено HTTPS-лент").into_response();
    }
    let mut added = 0usize;
    for (url, title) in feeds.into_iter().take(200) {
        if channels::put(&url, &title, "active", "user", "OPML импорт").is_ok() {
            added += 1;
        }
    }
    format!("Импортировано источников из OPML: {added}").into_response()
}
pub(super) async fn export_notes_md() -> Response {
    let Ok(d) = db() else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    let Ok(issues) = archive() else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    let mut titles = std::collections::HashMap::new();
    for (n, i) in &issues {
        for a in &i.articles {
            titles.insert(a.id.as_str(), (n, i.date.as_str(), a.story.title.as_str()));
        }
    }
    let mut md = format!("# Заметки и полка — {NAME}\n\n");
    if let Ok(mut q) = d.prepare("SELECT id, quote, note, answer FROM notes ORDER BY n DESC")
        && let Ok(rows) = q.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
            ))
        })
    {
        for row in rows.flatten() {
            let (id, quote, note, answer) = row;
            let head = titles
                .get(id.as_str())
                .map(|(n, date, t)| format!("## {t} (№ {n:03}, {date})"))
                .unwrap_or_else(|| format!("## {id}"));
            let _ = writeln!(md, "{head}\n");
            if !quote.trim().is_empty() {
                let _ = writeln!(md, "> {}\n", quote.trim());
            }
            let _ = writeln!(md, "{}\n", note.trim());
            if !answer.trim().is_empty() {
                let _ = writeln!(md, "**Ответ редакции:** {}\n", answer.trim());
            }
        }
    }
    let slug = profile::slug();
    (
        [
            (
                axum::http::header::CONTENT_TYPE,
                "text/markdown; charset=utf-8".to_owned(),
            ),
            (
                axum::http::header::CONTENT_DISPOSITION,
                format!("attachment; filename=\"{slug}-notes.md\""),
            ),
        ],
        md,
    )
        .into_response()
}
pub(super) async fn health() -> Response {
    match ops::status() {
        Ok(state) => axum::Json(state).into_response(),
        Err(_) => StatusCode::SERVICE_UNAVAILABLE.into_response(),
    }
}
