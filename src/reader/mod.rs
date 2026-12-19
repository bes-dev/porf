//! Веб-сервер **PorfCMS**: модульный Axum-роутер, объединяющий публичное издание,
//! Центр управления редакцией (`/desk`), Agent-Native Publishing MCP/REST (`/mcp/publish`, `/api/v1/*`, `/llms.txt`),
//! SSE-мониторинг и фиды/SEO.

mod actions;
mod agent_api;
mod article_page;
mod assets;
mod auth;
mod cms_admin;
mod cms_pages;
mod desk_page;
mod editor_page;
mod feeds;
mod front;
mod html;
mod journal_page;
mod public;
mod pulse_page;
mod taxonomy_pages;

use actions::*;
use article_page::*;
use assets::*;
use auth::*;
use feeds::*;
use html::*;
use public::*;
use taxonomy_pages::*;

use crate::prelude::*;
use axum::{
    Router,
    extract::{Form, Path as Route, Query},
    http::StatusCode,
    response::{
        Html, IntoResponse, Response,
        sse::{Event as SseEvent, KeepAlive, Sse},
    },
    routing::{get, post},
};
use rusqlite::OptionalExtension;
use std::sync::{Mutex, OnceLock};
use std::{collections::HashSet, fmt::Write};

fn render(page: Result<Html<String>>) -> Response {
    match page {
        Ok(h) => h.into_response(),
        Err(e) => {
            warn!("web", "{e}");
            (StatusCode::NOT_FOUND, i18n::say("Страница недоступна")).into_response()
        }
    }
}
/// Кусок страницы, который скрипт подгружает отдельно: переводится так же, как страница.
fn fragment(html: Result<String>) -> Response {
    render(html.map(|h| Html(i18n::page(h))))
}
async fn blocking_render<F>(f: F) -> Response
where
    F: FnOnce() -> Result<Html<String>> + Send + 'static,
{
    match tokio::task::spawn_blocking(f).await {
        Ok(r) => render(r),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

async fn blocking_fragment<F>(f: F) -> Response
where
    F: FnOnce() -> Result<String> + Send + 'static,
{
    match tokio::task::spawn_blocking(f).await {
        Ok(r) => fragment(r),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

pub async fn serve(scheduled: bool) -> Result<()> {
    let addr = config()
        .map(|c| c.server.bind)
        .unwrap_or_else(|_| "127.0.0.1:47853".into());
    let app = Router::new()
        .route(
            "/desk",
            get(move || async move { blocking_render(move || desk_page::page(scheduled)).await }),
        )
        .route(
            "/desk/obs-panel",
            get(|| async { blocking_fragment(journal_page::obs_panel).await }),
        )
        .route("/desk/millwright-status", get(desk_page::millwright_status))
        .route("/desk/style-files", post(desk_page::save_style_files))
        .route(
            "/desk/content",
            get(|| async { blocking_render(cms_admin::content_page).await }),
        )
        .route(
            "/desk/settings",
            get(|| async { blocking_render(cms_admin::settings_page).await }),
        )
        .route(
            "/desk/pitches",
            get(|Query(q): Query<cms_admin::PitchesPageQuery>| async move {
                blocking_render(move || cms_admin::pitches_page(&q.view, &q.msg)).await
            }),
        )
        .route("/desk/pitches/run", post(cms_admin::pitches_run_now))
        .route("/desk/pitches/{id}/dispatch", post(cms_admin::pitch_dispatch_now))
        .route("/desk/pitches/{id}/reject", post(cms_admin::pitch_reject_now))
        .route(
            "/desk/radar",
            get(|Query(q): Query<pulse_page::RadarQuery>| async move {
                blocking_render(move || pulse_page::page(true, &q.msg)).await
            }),
        )
        .route("/desk/radar/hunt", post(pulse_page::hunt_sources))
        .route(
            "/desk/radar/station/{id}/delete",
            post(pulse_page::delete_station),
        )
        .route(
            "/desk/edit/{id}",
            get(|Route(id): Route<String>| async move {
                blocking_render(move || editor_page::edit_article_page(&id)).await
            })
            .post(editor_page::save_article_edit),
        )
        .route("/desk/unpublish/{id}", post(editor_page::unpublish_article))
        .route("/desk/approve/{id}", post(desk_page::approve_article))
        .route(
            "/desk/feedback/delete/{id}",
            post(desk_page::delete_feedback),
        )
        .route("/stream/events", get(sse_events))
        .route("/investigate", post(order_investigation))
        .route(
            "/pulse",
            get(|| async { axum::response::Redirect::permanent("/desk/radar") }),
        )
        .route("/pulse/like/{id}", post(pulse_page::heart_update))
        .route("/pulse/refresh", post(pulse_page::refresh))
        .route("/signals/status", post(pulse_page::signal_status))
        .route("/health", get(health))
        .route("/metrics", get(prometheus_metrics))
        .route("/mcp/publish", post(api_mcp_publish))
        .route("/mcp/read", post(agent_api::api_mcp_read))
        .route("/api/seismograph/signal", post(api_seismograph_signal))
        .route("/api/v1/breaking", post(agent_api::api_v1_set_breaking))
        .route("/api/v1/charter", get(agent_api::api_v1_charter))
        .route(
            "/api/v1/claims",
            get(agent_api::api_v1_list_claims).post(agent_api::api_v1_upsert_claim),
        )
        .route(
            "/api/v1/sources",
            get(agent_api::api_v1_list_sources).post(agent_api::api_v1_upsert_source),
        )
        .route("/api/v1/quotes", post(agent_api::api_v1_upsert_quote))
        .route(
            "/api/v1/pitches",
            get(agent_api::api_v1_list_pitches).post(agent_api::api_v1_record_pitch),
        )
        .route(
            "/api/v1/editorial-context",
            get(agent_api::api_v1_editorial_context),
        )
        .route("/llms.txt", get(agent_api::llms_txt))
        .route("/llms-full.txt", get(agent_api::llms_full_txt))
        .route("/api/v1/openapi.json", get(agent_api::api_v1_openapi))
        .route("/api/v1/context", get(agent_api::api_v1_context))
        .route("/api/v1/search", get(agent_api::api_v1_search))
        .route("/api/v1/analytics", get(agent_api::api_v1_analytics))
        .route("/api/v1/articles", post(agent_api::api_v1_create_article))
        .route(
            "/api/v1/articles/{id}",
            get(agent_api::api_v1_get_article).patch(agent_api::api_v1_patch_article),
        )
        .route(
            "/api/v1/articles/{id}/blocks",
            post(agent_api::api_v1_patch_block),
        )
        .route(
            "/api/v1/articles/{id}/updates",
            post(agent_api::api_v1_append_update),
        )
        .route(
            "/api/v1/entities",
            get(agent_api::api_v1_list_entities).post(agent_api::api_v1_upsert_entity),
        )
        .route(
            "/api/v1/digests",
            get(agent_api::api_v1_list_digests).post(agent_api::api_v1_build_digest),
        )
        .route("/api/v1/lint", post(agent_api::api_v1_lint))
        .route(
            "/api/v1/webhooks",
            get(agent_api::api_v1_list_webhooks).post(agent_api::api_v1_upsert_webhook),
        )
        .route(
            "/api/pulse",
            get(|| async {
                match tokio::task::spawn_blocking(pulse_page::api).await {
                    Ok(Ok(v)) => axum::Json(v).into_response(),
                    Ok(Err(e)) => (StatusCode::SERVICE_UNAVAILABLE, e.to_string()).into_response(),
                    Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
                }
            }),
        )
        .route("/assets/style.css", get(asset_css))
        .route("/assets/reader.js", get(asset_js))
        .route("/og/site.png", get(og_site_png))
        .route("/og/{id}", get(og_article_png))
        .route("/subscribe", post(subscribe_email))
        .route("/subscribe/confirm/{token}", get(confirm_subscribe))
        .route(
            "/unsubscribe/{token}",
            get(unsubscribe_confirm_page).post(unsubscribe_email_post),
        )
        .route("/favicon.svg", get(favicon_svg))
        .route("/manifest.webmanifest", get(manifest_json))
        .route("/robots.txt", get(robots_txt))
        .route("/sitemap.xml", get(sitemap_xml))
        .route("/news-sitemap.xml", get(news_sitemap_xml))
        .route("/media/{id}", get(serve_media))
        .route(
            "/a/{slug}",
            get(
                |Route(slug): Route<String>, headers: axum::http::HeaderMap| async move {
                    let srv = config().map(|c| c.server).unwrap_or_default();
                    let admin = has_admin_auth(&headers, &srv);
                    let wants_md = slug.ends_with(".md")
                        || headers
                            .get("accept")
                            .and_then(|v| v.to_str().ok())
                            .is_some_and(|v| v.contains("text/markdown"));
                    if wants_md {
                        return match tokio::task::spawn_blocking(move || {
                            agent_api::article_markdown_by_slug(&slug, admin)
                        })
                        .await
                        {
                            Ok(Ok(r)) => r,
                            _ => (StatusCode::NOT_FOUND, "Not found").into_response(),
                        };
                    }
                    blocking_render(move || reading_by_slug(&slug, admin)).await
                },
            ),
        )
        .route("/a/{slug}/ask", post(ask_story_question))
        .route(
            "/s/{slug}",
            get(
                |Route(slug): Route<String>, headers: axum::http::HeaderMap| async move {
                    let srv = config().map(|c| c.server).unwrap_or_default();
                    let admin = has_admin_auth(&headers, &srv);
                    let wants_md = slug.ends_with(".md")
                        || headers
                            .get("accept")
                            .and_then(|v| v.to_str().ok())
                            .is_some_and(|v| v.contains("text/markdown"));
                    if wants_md {
                        return match tokio::task::spawn_blocking(move || {
                            agent_api::article_markdown_by_slug(&slug, admin)
                        })
                        .await
                        {
                            Ok(Ok(r)) => r,
                            _ => (StatusCode::NOT_FOUND, "Not found").into_response(),
                        };
                    }
                    blocking_render(move || reading_by_slug(&slug, admin)).await
                },
            ),
        )
        .route("/s/{slug}/ask", post(ask_story_question))
        .route(
            "/claims",
            get(|| async { blocking_render(claims_index_page).await }),
        )
        .route(
            "/sources",
            get(|| async { blocking_render(sources_index_page).await }),
        )
        .route(
            "/charter",
            get(|| async { blocking_render(charter_page).await }),
        )
        .route("/desk/autonomy", post(desk_page::save_autonomy))
        .route(
            "/entities",
            get(|| async { blocking_render(entities_index_page).await }),
        )
        .route(
            "/entity/{slug}",
            get(|Route(slug): Route<String>| async move {
                blocking_render(move || entity_page(&slug)).await
            }),
        )
        .route(
            "/digests",
            get(|| async { blocking_render(digests_index_page).await }),
        )
        .route(
            "/digest/{slug}",
            get(|Route(slug): Route<String>| async move {
                blocking_render(move || digest_page(&slug)).await
            }),
        )
        .route(
            "/preview/{id}/{sig}",
            get(|Route((id, sig)): Route<(String, String)>| async move {
                blocking_render(move || preview_article(&id, &sig)).await
            }),
        )
        .route(
            "/p/{slug}",
            get(|Route(slug): Route<String>| async move {
                blocking_render(move || static_page(&slug)).await
            }),
        )
        .route(
            "/tags",
            get(|| async { blocking_render(tags_index_page).await }),
        )
        .route(
            "/tag/{slug}",
            get(|Route(slug): Route<String>| async move {
                blocking_render(move || tag_page(&slug)).await
            }),
        )
        .route(
            "/series/{slug}",
            get(|Route(slug): Route<String>| async move {
                blocking_render(move || series_page(&slug)).await
            }),
        )
        .route(
            "/authors",
            get(|| async { blocking_render(authors_index_page).await }),
        )
        .route(
            "/author/{slug}",
            get(|Route(slug): Route<String>| async move {
                blocking_render(move || author_page(&slug)).await
            }),
        )
        .route(
            "/desk/frontpage",
            get(|| async { blocking_render(cms_admin::frontpage_page).await }),
        )
        .route("/desk/frontpage/save", post(cms_admin::frontpage_save))
        .route(
            "/desk/taxonomy",
            get(|| async { blocking_render(cms_admin::taxonomy_page).await }),
        )
        .route("/desk/taxonomy/tag/save", post(cms_admin::tag_save))
        .route(
            "/desk/taxonomy/tag/{slug}/delete",
            post(cms_admin::tag_delete),
        )
        .route("/desk/taxonomy/series/save", post(cms_admin::series_save))
        .route(
            "/desk/taxonomy/series/{slug}/delete",
            post(cms_admin::series_delete),
        )
        .route("/desk/taxonomy/author/save", post(cms_admin::author_save))
        .route(
            "/desk/taxonomy/author/{slug}/delete",
            post(cms_admin::author_delete),
        )
        .route(
            "/desk/access",
            get(|| async { blocking_render(|| cms_admin::access_page(None)).await }),
        )
        .route("/desk/access/token/create", post(cms_admin::token_create))
        .route(
            "/desk/access/token/{id}/revoke",
            post(cms_admin::token_revoke),
        )
        .route(
            "/desk/newsletters",
            get(|| async { blocking_render(cms_admin::newsletters_page).await }),
        )
        .route("/desk/newsletters/send", post(cms_admin::newsletters_send))
        .route(
            "/desk/webhooks",
            get(|| async { blocking_render(cms_admin::webhooks_page).await }),
        )
        .route("/desk/webhooks/save", post(cms_admin::webhook_save))
        .route(
            "/desk/webhooks/{id}/delete",
            post(cms_admin::webhook_delete),
        )
        .route(
            "/desk/edit/{id}/crosspost",
            post(cms_admin::crosspost_submit),
        )
        .route(
            "/desk/media",
            get(|| async { blocking_render(cms_pages::media_page).await }),
        )
        .route("/desk/media/upload", post(cms_pages::media_upload))
        .route("/desk/media/{id}/delete", post(cms_pages::media_delete))
        .route(
            "/desk/pages",
            get(|| async { blocking_render(cms_pages::pages_admin).await }),
        )
        .route("/desk/pages/save", post(cms_pages::pages_save))
        .route("/desk/pages/{slug}/delete", post(cms_pages::pages_delete))
        .route(
            "/desk/redirects",
            get(|| async { blocking_render(cms_pages::redirects_admin).await }),
        )
        .route("/desk/redirects/add", post(cms_pages::redirects_add))
        .route("/desk/redirects/delete", post(cms_pages::redirects_delete))
        .route(
            "/desk/edit/{id}/revert/{rev_id}",
            post(cms_pages::revert_article_revision),
        )
        .route("/feed.xml", get(feed))
        .route("/feed/{section}", get(section_feed))
        .route("/feed.json", get(feed_json))
        .route("/opml.xml", get(opml_export))
        .route("/saved/notes.md", get(export_notes_md))
        .route("/control/{action}", post(control))
        .route("/build", post(build))
        .route(
            "/",
            get(|| async {
                match tokio::task::spawn_blocking(front::home).await {
                    Ok(r) => render(r),
                    Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
                }
            }),
        )
        .route(
            "/read/{id}",
            get(|Route(id): Route<String>| async move {
                match tokio::task::spawn_blocking(move || find_article(&id)).await {
                    Ok(Ok(Some((_, _, a)))) => {
                        axum::response::Redirect::permanent(&a.canonical_path()).into_response()
                    }
                    _ => (StatusCode::NOT_FOUND, "Материал не найден").into_response(),
                }
            }),
        )
        .route(
            "/section",
            get(|Query(s): Query<Search>| async move {
                blocking_render(move || listing("Рубрика", &s.q)).await
            }),
        )
        .route(
            "/saved",
            get(|| async { blocking_render(|| listing("Моя полка", "")).await }),
        )
        .route(
            "/search",
            get(|Query(s): Query<Search>| async move {
                blocking_render(move || listing("Поиск", &s.q)).await
            }),
        )
        .route("/action/{id}", post(update))
        .route(
            "/journal",
            get(|| async { blocking_render(journal_page::page).await }),
        )
        .route(
            "/journal/panels",
            get(|| async { blocking_fragment(journal_page::panels).await }),
        )
        .route(
            "/journal/rows",
            get(|Query(f): Query<journal::Filter>| async move {
                blocking_fragment(move || journal_page::rows(&f)).await
            }),
        )
        .route(
            "/journal/{id}",
            get(|Route(id): Route<i64>| async move {
                blocking_fragment(move || journal_page::detail(id)).await
            }),
        )
        .route("/login", post(login_submit))
        .route("/logout", post(logout_submit))
        .route("/control/run/{job}", post(run_job))
        .route("/desk/config", post(desk_page::save_config))
        .layer(axum::middleware::from_fn(access_guard));
    let socket = tokio::net::TcpListener::bind(&addr).await?;
    if scheduled {
        config()?;
        tokio::spawn(ops::schedule());
    }
    info!("web", "http://{addr}");
    axum::serve(socket, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    flush_pageviews();
    info!("web", "Сервер остановлен");
    journal::flush();
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chart_svg_renders_bars_and_ignores_header_row() {
        let rows = vec![
            vec!["Модель".into(), "Ток/с".into()],
            vec!["Alpha".into(), "120.5".into()],
            vec!["Beta".into(), "60".into()],
        ];
        let svg = render_chart_svg(&rows, "Скорость");
        assert!(svg.contains("<svg class=\"datachart\""));
        assert!(svg.contains("Alpha"));
        assert!(svg.contains("120.5"));
        assert!(!svg.contains("Модель"));
    }

    #[test]
    fn public_read_paths_protect_admin_routes() {
        assert!(is_public_read_path("/"));
        assert!(is_public_read_path("/read/abc"));
        assert!(is_public_read_path("/feed.json"));
        assert!(is_public_read_path("/entity/openai"));
        assert!(is_public_read_path("/assets/style.css"));
        assert!(is_public_read_path("/healthz"));
        assert!(is_public_read_path("/og/site.png"));
        assert!(is_public_read_path("/a/my-slug"));
        assert!(is_public_read_path("/p/about"));
        assert!(is_public_read_path("/media/abc123"));
        assert!(is_public_read_path("/news-sitemap.xml"));
        assert!(is_public_read_path("/preview/id/sig"));
        assert!(!is_public_read_path("/archive"));
        assert!(!is_public_read_path("/notebook"));
        assert!(!is_public_read_path("/porfiry"));
        assert!(!is_public_read_path("/issue/1"));
        assert!(!is_public_read_path("/saved"));
        assert!(!is_public_read_path("/essays"));
        assert!(!is_public_read_path("/essay/123"));
        assert!(!is_public_read_path("/desk"));
        assert!(!is_public_read_path("/desk/content"));
        assert!(!is_public_read_path("/desk/settings"));
        assert!(!is_public_read_path("/desk/pitches"));
        assert!(!is_public_read_path("/desk/radar"));
        assert!(!is_public_read_path("/pulse"));
        assert!(!is_public_read_path("/desk/media"));
        assert!(!is_public_read_path("/desk/pages"));
        assert!(!is_public_read_path("/desk/redirects"));
        assert!(!is_public_read_path("/mcp/publish"));
        assert!(!is_public_read_path("/journal"));
        assert!(!is_public_read_path("/health"));
        assert!(!is_public_read_path("/stream/events"));
        assert!(!is_public_read_path("/api/pulse"));
    }

    #[test]
    fn opml_parser_extracts_unique_https_feeds() {
        let xml = r#"<opml><body><outline text="A" xmlUrl="https://a.example.org/rss"/><outline text="Dup" xmlUrl="https://a.example.org/rss"/><outline text="Bad" xmlUrl="http://insecure.test/rss"/></body></opml>"#;
        let parsed = parse_opml_urls(xml);
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].0, "https://a.example.org/rss");
        assert_eq!(parsed[0].1, "A");
    }
}
