//! Авторизация, подписанные HMAC-сессии, защита CSRF и rate-limit middleware.

use super::*;

pub(super) fn ct_eq(a: &str, b: &str) -> bool {
    let (ab, bb) = (a.as_bytes(), b.as_bytes());
    let mut diff = ab.len() ^ bb.len();
    for i in 0..ab.len().min(bb.len()) {
        diff |= usize::from(ab[i] ^ bb[i]);
    }
    diff == 0
}

pub(super) fn origin_matches_host(req: &axum::extract::Request) -> bool {
    let Some(host) = req.headers().get("host").and_then(|v| v.to_str().ok()) else {
        return false;
    };
    if let Some(origin) = req.headers().get("origin").and_then(|v| v.to_str().ok()) {
        return reqwest::Url::parse(origin)
            .ok()
            .and_then(|u| {
                let h = u.host_str()?;
                Some(match u.port() {
                    Some(p) => format!("{h}:{p}"),
                    None => h.to_owned(),
                })
            })
            .is_some_and(|oh| oh.eq_ignore_ascii_case(host));
    }
    req.headers()
        .get("sec-fetch-site")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v == "same-origin")
}

#[derive(Deserialize)]
pub(super) struct LoginForm {
    token: String,
}

pub(super) fn sign_session_cookie(secret: &str, ttl_secs: i64) -> String {
    let exp = Local::now().timestamp() + ttl_secs;
    let mut rnd = [0u8; 12];
    let nonce = if let Ok(mut f) = fs::File::open("/dev/urandom")
        && std::io::Read::read_exact(&mut f, &mut rnd).is_ok()
    {
        ops::hex_lower(&rnd)
    } else {
        digest(&format!(
            "{exp}:{}",
            Local::now().timestamp_nanos_opt().unwrap_or(0)
        ))[..20]
            .to_owned()
    };
    let payload = format!("{exp}.{nonce}");
    let sig = ops::hex_lower(&ops::hmac_sha256(secret.as_bytes(), payload.as_bytes()));
    format!("{payload}.{sig}")
}

pub(super) fn verify_session_cookie(secret: &str, raw: &str) -> bool {
    let mut parts = raw.split('.');
    let (Some(exp_s), Some(nonce), Some(sig), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return false;
    };
    let Ok(exp) = exp_s.parse::<i64>() else {
        return false;
    };
    if Local::now().timestamp() > exp || nonce.is_empty() {
        return false;
    }
    let payload = format!("{exp_s}.{nonce}");
    let expected = ops::hex_lower(&ops::hmac_sha256(secret.as_bytes(), payload.as_bytes()));
    ct_eq(sig, &expected)
}

pub(super) async fn login_submit(
    headers: axum::http::HeaderMap,
    Form(f): Form<LoginForm>,
) -> Response {
    let srv = config().map(|c| c.server).unwrap_or_default();
    let tok = srv.token.trim();
    if tok.is_empty() || !ct_eq(f.token.trim(), tok) {
        return (StatusCode::UNAUTHORIZED, "Неверный токен доступа").into_response();
    }
    let secure = srv.public_url.trim().starts_with("https://")
        || headers
            .get("x-forwarded-proto")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.eq_ignore_ascii_case("https"));
    let sess = sign_session_cookie(tok, 7 * 86400);
    let cookie = format!(
        "porf_sess={sess}; Path=/; Max-Age=604800; HttpOnly; SameSite=Lax{}",
        if secure { "; Secure" } else { "" }
    );
    let mut res = axum::response::Redirect::to("/desk").into_response();
    if let Ok(val) = cookie.parse() {
        res.headers_mut().insert("set-cookie", val);
    }
    res
}

pub(super) async fn logout_submit() -> Response {
    let mut res = axum::response::Redirect::to("/").into_response();
    if let Ok(val) = "porf_sess=; Path=/; Max-Age=0; HttpOnly; SameSite=Lax".parse() {
        res.headers_mut().insert("set-cookie", val);
    }
    res
}

pub(super) fn login_page() -> Response {
    let body = format!(
        r#"<!doctype html><html lang="{LANG}"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Вход · {NAME}</title><style>{CSS}</style><body><main style="max-width:420px;margin:12vh auto"><div class="cab-card"><h3>Вход в {NAME}</h3><form method="post" action="/login" class="cab-form"><label>Токен доступа</label><input type="password" name="token" required autofocus autocomplete="current-password"><button class="btn-primary">Войти</button></form></div></main></body></html>"#
    );
    (StatusCode::UNAUTHORIZED, Html(i18n::page(body))).into_response()
}

pub(super) fn is_public_read_path(path: &str) -> bool {
    matches!(
        path,
        "/" | "/section"
            | "/pulse"
            | "/search"
            | "/tags"
            | "/authors"
            | "/entities"
            | "/digests"
            | "/claims"
            | "/sources"
            | "/charter"
            | "/feed.xml"
            | "/feed.json"
            | "/opml.xml"
            | "/sitemap.xml"
            | "/news-sitemap.xml"
            | "/llms.txt"
            | "/llms-full.txt"
            | "/api/v1/openapi.json"
            | "/api/v1/charter"
            | "/api/v1/claims"
            | "/api/v1/sources"
            | "/robots.txt"
            | "/favicon.svg"
            | "/manifest.webmanifest"
            | "/healthz"
    ) || path.starts_with("/read/")
        || path.starts_with("/a/")
        || path.starts_with("/s/")
        || path.starts_with("/p/")
        || path.starts_with("/media/")
        || path.starts_with("/preview/")
        || path.starts_with("/entity/")
        || path.starts_with("/digest/")
        || path.starts_with("/tag/")
        || path.starts_with("/series/")
        || path.starts_with("/author/")
        || path.starts_with("/feed/")
        || path.starts_with("/assets/")
        || path.starts_with("/og/")
        || path.starts_with("/subscribe/confirm/")
        || path.starts_with("/unsubscribe/")
}

pub(super) fn resolve_auth(
    headers: &axum::http::HeaderMap,
    srv: &ServerConfig,
) -> Option<(String, String, bool)> {
    let tok = srv.token.trim();
    if let Some(bearer) = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
    {
        if !tok.is_empty() && ct_eq(bearer, tok) {
            return Some(("master".into(), "admin".into(), true));
        }
        if let Some((label, role)) = cms::verify_scoped_token(bearer) {
            return Some((label, role, true));
        }
    }
    if !tok.is_empty() {
        let cookie_ok = headers
            .get("cookie")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|c| {
                c.split(';').any(|kv| {
                    kv.trim()
                        .strip_prefix("porf_sess=")
                        .is_some_and(|v| verify_session_cookie(tok, v))
                })
            });
        if cookie_ok {
            return Some(("session".into(), "admin".into(), false));
        }
        return None;
    }
    Some(("local".into(), "admin".into(), false))
}

pub(super) fn role_allows_path(role: &str, path: &str, method: &axum::http::Method) -> bool {
    match role {
        "admin" => true,
        "editor" => !path.starts_with("/desk/access") && path != "/desk/config",
        "reviewer" => {
            *method == axum::http::Method::GET
                || path.starts_with("/desk/approve/")
                || path.starts_with("/action/")
        }
        "api_agent" | "draft_agent" => {
            path == "/mcp/publish"
                || (path.starts_with("/api/")
                    && !path.starts_with("/api/v1/webhooks")
                    && !(role == "draft_agent" && path == "/api/v1/breaking"))
        }
        "seismograph" => {
            path == "/api/seismograph/signal"
                || path == "/api/v1/breaking"
                || path == "/api/v1/charter"
                || path == "/api/pulse"
                || path == "/health"
                || path == "/healthz"
        }
        "factchecker" | "reporter" => {
            path == "/mcp/publish"
                || (path.starts_with("/api/v1/")
                    && !path.starts_with("/api/v1/webhooks")
                    && path != "/api/v1/breaking")
                || path == "/health"
                || path == "/healthz"
        }
        _ => false,
    }
}

pub(super) fn caller_role(headers: &axum::http::HeaderMap) -> String {
    let srv = config().map(|c| c.server).unwrap_or_default();
    resolve_auth(headers, &srv)
        .map(|(_, role, _)| role)
        .unwrap_or_else(|| "admin".into())
}

pub(super) fn has_admin_auth(headers: &axum::http::HeaderMap, srv: &ServerConfig) -> bool {
    resolve_auth(headers, srv).is_some_and(|(_, role, _)| role == "admin" || role == "editor")
}

pub(super) fn rate_limit_ok(bucket: &str, max_per_min: usize) -> bool {
    static BUCKETS: OnceLock<Mutex<std::collections::HashMap<String, Vec<std::time::Instant>>>> =
        OnceLock::new();
    let now = std::time::Instant::now();
    let window = Duration::from_secs(60);
    let mut map = BUCKETS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if map.len() > 2048 {
        map.retain(|_, v| {
            v.retain(|t| now.duration_since(*t) < window);
            !v.is_empty()
        });
        if map.len() > 4096 {
            map.clear();
        }
    }
    let list = map.entry(bucket.to_owned()).or_default();
    list.retain(|t| now.duration_since(*t) < window);
    if list.len() >= max_per_min {
        return false;
    }
    list.push(now);
    true
}

pub(super) fn client_key(req: &axum::extract::Request) -> String {
    // Prefer X-Real-IP set by trusted reverse proxy (Caddy/Nginx), else rightmost X-Forwarded-For hop.
    if let Some(ip) = req
        .headers()
        .get("x-real-ip")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return ip.to_owned();
    }
    req.headers()
        .get("x-forwarded-for")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.rsplit(',').next())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("local")
        .to_owned()
}

pub(super) async fn access_guard(
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let srv = config().map(|c| c.server).unwrap_or_default();
    let path = req.uri().path().to_owned();
    let method = req.method().clone();
    if path == "/healthz" && method == "GET" {
        return (StatusCode::OK, "ok").into_response();
    }
    if (method == "GET" || method == "HEAD")
        && let Some((target, code)) = cms::lookup_redirect(&path)
    {
        let status = StatusCode::from_u16(code).unwrap_or(StatusCode::MOVED_PERMANENTLY);
        if let Ok(loc) = target.parse() {
            let mut resp = status.into_response();
            resp.headers_mut().insert(axum::http::header::LOCATION, loc);
            return resp;
        }
    }
    let if_none_match = req
        .headers()
        .get("if-none-match")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let is_login = path == "/login";
    let is_subscribe = path == "/subscribe" && method == "POST";
    let is_reader_mcp = path == "/mcp/read" && method == "POST";
    let is_story_ask = (path.starts_with("/a/") || path.starts_with("/s/"))
        && path.ends_with("/ask")
        && method == "POST";
    let is_unsub_post = path.starts_with("/unsubscribe/") && method == "POST";
    let is_public_get = srv.public && method == "GET" && is_public_read_path(&path);
    let auth_identity = resolve_auth(req.headers(), &srv);
    let is_admin = auth_identity
        .as_ref()
        .is_some_and(|(_, role, _)| role == "admin" || role == "editor");

    // Rate limiting on sensitive and public endpoints
    let ip = client_key(&req);
    if is_login && method == "POST" && !rate_limit_ok(&format!("login:{ip}"), 6) {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            [("retry-after", "60")],
            "Слишком много попыток входа. Попробуйте через минуту.",
        )
            .into_response();
    }
    if (is_subscribe || is_story_ask) && !rate_limit_ok(&format!("sub:{ip}"), 10) {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            [("retry-after", "60")],
            "Слишком много запросов. Попробуйте позже.",
        )
            .into_response();
    }
    if (is_public_get || is_reader_mcp)
        && !path.starts_with("/assets/")
        && !rate_limit_ok(&format!("pub:{ip}"), 240)
    {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            [("retry-after", "60")],
            "Превышен лимит запросов",
        )
            .into_response();
    }

    if (is_login && method == "POST" || is_subscribe || is_story_ask) && !origin_matches_host(&req)
    {
        return StatusCode::FORBIDDEN.into_response();
    }

    let is_mutating = !matches!(method.as_str(), "GET" | "HEAD" | "OPTIONS");
    if srv.token.trim().is_empty() {
        let host = req.headers().get("host").and_then(|v| v.to_str().ok());
        let is_service_api = path == "/api/seismograph/signal"
            || path.starts_with("/api/v1/")
            || path == "/mcp/publish";
        let has_valid_bearer = auth_identity.as_ref().is_some_and(|(_, _, is_b)| *is_b);
        let sec_fetch = req
            .headers()
            .get("sec-fetch-site")
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default();
        let has_browser_origin =
            req.headers().contains_key("origin") || req.headers().contains_key("referer");
        let service_mut_ok =
            is_service_api && !has_browser_origin && sec_fetch != "cross-site";
        if host != Some(srv.bind.as_str())
            || (is_mutating
                && !is_reader_mcp
                && !has_valid_bearer
                && !service_mut_ok
                && !origin_matches_host(&req))
        {
            return StatusCode::FORBIDDEN.into_response();
        }
    } else if !is_login
        && !is_public_get
        && !is_reader_mcp
        && !(srv.public && (is_subscribe || is_story_ask || is_unsub_post))
    {
        let Some((_, ref role, is_bearer)) = auth_identity else {
            let wants_html = req
                .headers()
                .get("accept")
                .and_then(|v| v.to_str().ok())
                .is_some_and(|v| v.contains("text/html"));
            return if wants_html && method == "GET" {
                login_page()
            } else {
                (
                    StatusCode::UNAUTHORIZED,
                    "Требуется авторизация (POST /login или Authorization: Bearer ...)",
                )
                    .into_response()
            };
        };
        if !role_allows_path(role, &path, &method) {
            return (
                StatusCode::FORBIDDEN,
                format!("Недостаточно прав для роли '{role}' на {path}"),
            )
                .into_response();
        }
        if is_mutating && !is_bearer && !origin_matches_host(&req) {
            return StatusCode::FORBIDDEN.into_response();
        }
    }
    let action =
        (is_mutating && !path.starts_with("/action/") && !is_login).then(|| (method.to_string(), path.clone()));
    let mut res = next.run(req).await;
    if let Some((m, p)) = action {
        let code = res.status().as_u16();
        info!("web", "{m} {p} → {code}");
        if let Some((actor, role, _)) = &auth_identity
            && (p.starts_with("/desk/") || p.starts_with("/mcp/") || p.starts_with("/api/"))
        {
            cms::record_audit(actor, role, &m, &p, &format!("HTTP {code}"));
        }
    }

    // Public anonymous GET HTML/Feed ETag + 304 Not Modified & Cache-Control
    // Never publicly cache authenticated admin responses or large binary EPUB downloads.
    if is_public_get
        && !is_admin
        && res.status() == StatusCode::OK
        && !res.headers().contains_key(axum::http::header::ETAG)
        && !path.starts_with("/assets/")
        && !path.starts_with("/og/")
    {
        let (mut parts, body) = res.into_parts();
        if let Ok(bytes) = axum::body::to_bytes(body, 2 * 1024 * 1024).await {
            let sum = format!("{:x}", Sha256::digest(&bytes));
            let tag = format!("\"{}\"", &sum[..12]);
            parts
                .headers
                .insert(axum::http::header::ETAG, tag.parse().unwrap());
            parts.headers.insert(
                axum::http::header::CACHE_CONTROL,
                "public, max-age=60, stale-while-revalidate=300"
                    .parse()
                    .unwrap(),
            );
            if if_none_match.as_deref().map(str::trim) == Some(tag.as_str()) {
                parts.status = StatusCode::NOT_MODIFIED;
                res = Response::from_parts(parts, axum::body::Body::empty());
            } else {
                res = Response::from_parts(parts, axum::body::Body::from(bytes));
            }
        } else {
            res = StatusCode::INTERNAL_SERVER_ERROR.into_response();
        }
    }

    let csp = "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'; form-action 'self'; base-uri 'none'";
    let h = res.headers_mut();
    h.insert("content-security-policy", csp.parse().unwrap());
    h.insert("x-content-type-options", "nosniff".parse().unwrap());
    h.insert("x-frame-options", "DENY".parse().unwrap());
    h.insert(
        "referrer-policy",
        "strict-origin-when-cross-origin".parse().unwrap(),
    );
    h.insert(
        "permissions-policy",
        "camera=(), microphone=(), geolocation=()".parse().unwrap(),
    );
    if !h.contains_key("cache-control") {
        h.insert("cache-control", "no-store".parse().unwrap());
    }
    res
}
