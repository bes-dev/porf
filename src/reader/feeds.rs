//! SEO-карты (`robots.txt`, `sitemap.xml`, `news-sitemap.xml`), RSS, JSON Feed 1.1, OPML и экспорт заметок.

use super::*;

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

/// Google News Sitemap (строгое 48-часовое окно по реальному `updated_ts` живых сюжетов, протокол sitemap-news/0.9).
pub(super) async fn news_sitemap_xml() -> Response {
    let base = public_base();
    let pub_name = profile::get().name;
    let lang = profile::get().lang;
    let cutoff_ts = Local::now().timestamp() - 48 * 3600;
    let mut xml = String::from(
        r#"<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" xmlns:news="http://www.google.com/schemas/sitemap-news/0.9">"#,
    );
    if let Ok(stream) = cms::list_public_stream(80) {
        for entry in stream {
            if entry.updated_ts > 0 && entry.updated_ts < cutoff_ts {
                continue;
            }
            let pub_iso = chrono::DateTime::from_timestamp(entry.updated_ts, 0)
                .map(|d| d.to_rfc3339())
                .unwrap_or_else(|| format!("{}T08:00:00Z", Local::now().date_naive()));
            let _ = write!(
                xml,
                "<url><loc>{}{}</loc><news:news><news:publication><news:name>{}</news:name><news:language>{}</news:language></news:publication><news:publication_date>{}</news:publication_date><news:title>{}</news:title></news:news></url>",
                esc(&base),
                esc(&entry.article.canonical_path()),
                esc(&pub_name),
                esc(&lang),
                esc(&pub_iso),
                esc(&entry.article.story.title),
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

pub(super) async fn sitemap_xml() -> Response {
    let base = public_base();
    let mut xml = String::from(
        r#"<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">"#,
    );
    for path in [
        "/",
        "/digests",
        "/entities",
        "/claims",
        "/sources",
        "/charter",
        "/tags",
        "/authors",
    ] {
        let _ = write!(xml, "<url><loc>{}{path}</loc></url>", esc(&base));
    }
    if let Ok(stream) = cms::list_public_stream(200) {
        for entry in stream {
            let lastmod = chrono::DateTime::from_timestamp(entry.updated_ts, 0)
                .map(|d| d.format("%Y-%m-%d").to_string())
                .unwrap_or_else(|| Local::now().date_naive().to_string());
            let _ = write!(
                xml,
                "<url><loc>{}{}</loc><lastmod>{}</lastmod></url>",
                esc(&base),
                esc(&entry.article.canonical_path()),
                esc(&lastmod)
            );
        }
    }
    if let Ok(entities) = cms::list_entities(200) {
        for e in entities {
            let _ = write!(
                xml,
                "<url><loc>{}/entity/{}</loc></url>",
                esc(&base),
                esc(&e.slug)
            );
        }
    }
    if let Ok(digests) = cms::list_digests(100) {
        for d in digests {
            let _ = write!(
                xml,
                "<url><loc>{}/digest/{}</loc></url>",
                esc(&base),
                esc(&d.slug)
            );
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
    for (_, i) in issues {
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
                "<item><title>{}</title><link>{u}</link><guid>{u}</guid><category>{}</category>{}<description>{}</description><content:encoded><![CDATA[{html_body}]]></content:encoded></item>",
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
    for (_, i) in issues {
        for a in i.articles.into_iter().filter(Article::is_public) {
            items.push(json!({
                "id": a.id,
                "url": format!("{base}{}", a.canonical_path()),
                "title": a.story.title,
                "summary": a.story.lead,
                "content_html": prose(&a),
                "date_published": format!("{}T08:00:00Z", i.date),
                "tags": [a.section, a.effective_format()],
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
    if !c.feeds.is_empty() {
        xml.push_str(r#"<outline text="Editorial" title="Editorial">"#);
        for url in &c.feeds {
            if seen.insert(url.clone()) {
                let _ = write!(
                    xml,
                    r#"<outline type="rss" text="{0}" title="{0}" xmlUrl="{0}"/>"#,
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
#[cfg(test)]
fn xml_attr(tag: &str, name: &str) -> Option<String> {
    let lower = tag.to_lowercase();
    let needle = format!("{name}=\"");
    let start = lower.find(&needle)? + needle.len();
    let rest = &tag[start..];
    let end = rest.find('"')?;
    Some(rest[..end].trim().to_owned())
}

#[cfg(test)]
pub(super) fn parse_opml_urls(xml: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut rest = xml;
    while let Some(pos) = rest.find("<outline") {
        rest = &rest[pos + 8..];
        let Some(end) = rest.find('>') else {
            break;
        };
        let tag = &rest[..end];
        rest = &rest[end + 1..];
        if let Some(url) = xml_attr(tag, "xmlurl")
            && url.starts_with("https://")
            && seen.insert(url.clone())
        {
            let title = xml_attr(tag, "title")
                .or_else(|| xml_attr(tag, "text"))
                .unwrap_or_default();
            out.push((url, title));
        }
    }
    out
}
pub(super) async fn export_notes_md() -> Response {
    let Ok(d) = db() else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    let Ok(issues) = archive() else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    let mut titles = std::collections::HashMap::new();
    for (_, i) in &issues {
        for a in &i.articles {
            titles.insert(a.id.as_str(), (i.date.as_str(), a.story.title.as_str()));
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
                .map(|(date, t)| format!("## {t} ({date})"))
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
