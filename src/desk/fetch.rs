//! SSRF-защищённая загрузка страниц/лент, парсинг HTML, OpenAlex и `scout`/`search`.

use super::*;

pub(crate) fn clean(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}
pub(super) fn is_forbidden_ip(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => {
            let o = v4.octets();
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_broadcast()
                || v4.is_documentation()
                || v4.is_unspecified()
                || v4.is_multicast()
                || (o[0] == 100 && (o[1] & 0xc0) == 64) // CGNAT 100.64.0.0/10
                || (o[0] == 192 && o[1] == 0 && o[2] == 0) // IETF Protocol Assignments 192.0.0.0/24
                || (o[0] == 198 && (o[1] == 18 || o[1] == 19)) // Benchmarking 198.18.0.0/15
                || o[0] == 0
        }
        std::net::IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                return is_forbidden_ip(std::net::IpAddr::V4(v4));
            }
            let seg = v6.segments();
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                || (seg[0] & 0xfe00) == 0xfc00 // Unique local fc00::/7
                || (seg[0] & 0xffc0) == 0xfe80 // Link-local fe80::/10
                || (seg[0] == 0x0064 && seg[1] == 0xff9b) // NAT64 64:ff9b::/96
        }
    }
}
pub(super) fn is_forbidden_host(host: &str) -> bool {
    let h = host.trim_end_matches('.').to_ascii_lowercase();
    if h.is_empty()
        || h == "localhost"
        || h.ends_with(".localhost")
        || h.ends_with(".local")
        || h.ends_with(".internal")
    {
        return true;
    }
    let bare = h.trim_start_matches('[').trim_end_matches(']');
    bare.parse::<std::net::IpAddr>().is_ok_and(is_forbidden_ip)
}
pub(crate) fn canonical(s: &str) -> Result<String> {
    let mut u = Url::parse(s)?;
    ensure!(
        u.scheme() == "https" && u.username().is_empty() && u.password().is_none(),
        "Нужен HTTPS"
    );
    let host = u.host_str().context("Не указан хост")?;
    ensure!(
        !is_forbidden_host(host),
        "Адрес во внутренней сети запрещён"
    );
    u.set_fragment(None);
    let pairs: Vec<_> = u
        .query_pairs()
        .filter(|(k, _)| !k.starts_with("utm_") && k != "fbclid")
        .map(|(k, v)| (k.into_owned(), v.into_owned()))
        .collect();
    u.set_query(None);
    if !pairs.is_empty() {
        u.query_pairs_mut().extend_pairs(pairs);
    }
    Ok(u.into())
}
pub(super) async fn verify_public_dns(url: &Url) -> Result<(String, std::net::SocketAddr)> {
    let host = url.host_str().context("Не указан хост")?;
    ensure!(
        !is_forbidden_host(host),
        "Адрес во внутренней сети запрещён"
    );
    let port = url.port_or_known_default().unwrap_or(443);
    let addrs = tokio::net::lookup_host((host, port))
        .await
        .with_context(|| format!("Не удалось разрешить DNS для {host}"))?;
    let mut first: Option<std::net::SocketAddr> = None;
    for addr in addrs {
        ensure!(
            !is_forbidden_ip(addr.ip()),
            "Адрес {host} ведёт во внутреннюю сеть ({})",
            addr.ip()
        );
        if first.is_none() {
            first = Some(addr);
        }
    }
    let pinned = first.with_context(|| format!("DNS не вернул адресов для {host}"))?;
    Ok((host.to_owned(), pinned))
}
pub(crate) async fn load(client: &Client, url: &str) -> Result<Vec<u8>> {
    let started = std::time::Instant::now();
    let result = download(client, url, None, false).await;
    let ms = started.elapsed().as_millis() as u64;
    let (level, msg) = match &result {
        Ok(Some(b)) => ("info", format!("{url} · {} КБ · {ms} мс", b.len() / 1024)),
        Ok(None) => ("info", format!("{url} · 304 · {ms} мс")),
        Err(e) => ("warn", format!("{url} · {e:#}")),
    };
    journal::write(level, "fetch", &msg, json!({"url":url,"ms":ms}), "");
    result?.context("Пустой ответ сервера")
}

/// Условная загрузка с поддержкой `If-None-Match` (ETag) и `If-Modified-Since` из SQLite `feed_cache`.
/// Возвращает `Ok(None)` при `304 Not Modified`.
pub(crate) async fn load_conditional(client: &Client, url: &str) -> Result<Option<Vec<u8>>> {
    let started = std::time::Instant::now();
    let cache: Option<(String, String)> = db().ok().and_then(|d| {
        d.query_row(
            "SELECT etag, last_modified FROM feed_cache WHERE url=?",
            [url],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .optional()
        .ok()
        .flatten()
    });
    let result = download(client, url, cache.as_ref(), true).await;
    let ms = started.elapsed().as_millis() as u64;
    let (level, msg) = match &result {
        Ok(Some(b)) => ("info", format!("{url} · {} КБ · {ms} мс", b.len() / 1024)),
        Ok(None) => ("info", format!("{url} · 304 Not Modified · {ms} мс")),
        Err(e) => ("warn", format!("{url} · {e:#}")),
    };
    journal::write(level, "fetch", &msg, json!({"url":url,"ms":ms}), "");
    result
}

pub(super) async fn download(
    _client: &Client,
    url: &str,
    cond: Option<&(String, String)>,
    save_cache: bool,
) -> Result<Option<Vec<u8>>> {
    let mut current = canonical(url)?;
    let mut response = None;
    for hop in 0..=5 {
        let parsed = Url::parse(&current)?;
        let (host, pinned) = verify_public_dns(&parsed).await?;
        let pinned_client = Client::builder()
            .user_agent("PORF/0.2 (+https://github.com/bes-dev/porf)")
            .https_only(true)
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(20))
            .resolve(&host, pinned)
            .build()?;
        let mut req = pinned_client.get(current.as_str());
        if hop == 0
            && let Some((etag, last_mod)) = cond
        {
            if !etag.is_empty() {
                req = req.header("If-None-Match", etag.as_str());
            }
            if !last_mod.is_empty() {
                req = req.header("If-Modified-Since", last_mod.as_str());
            }
        }
        let resp = req.send().await?;
        if resp.status() == reqwest::StatusCode::NOT_MODIFIED {
            if let Ok(d) = db() {
                let _ = d.execute(
                    "UPDATE feed_cache SET fetched_at=unixepoch() WHERE url=?",
                    [url],
                );
            }
            return Ok(None);
        }
        if resp.status().is_redirection()
            && let Some(loc) = resp.headers().get("location").and_then(|v| v.to_str().ok())
        {
            let next = parsed.join(loc)?;
            current = canonical(next.as_str())?;
            continue;
        }
        response = Some(resp.error_for_status()?);
        break;
    }
    let mut response = response.context("Слишком много перенаправлений")?;
    if save_cache {
        let etag = response
            .headers()
            .get("etag")
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default()
            .to_owned();
        let last_mod = response
            .headers()
            .get("last-modified")
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default()
            .to_owned();
        if (!etag.is_empty() || !last_mod.is_empty())
            && let Ok(d) = db()
        {
            let _ = d.execute(
                "INSERT INTO feed_cache(url,etag,last_modified,fetched_at) VALUES(?1,?2,?3,unixepoch())
                 ON CONFLICT(url) DO UPDATE SET etag=excluded.etag,last_modified=excluded.last_modified,fetched_at=excluded.fetched_at",
                params![url, etag, last_mod],
            );
        }
    }
    let mut body = Vec::new();
    while let Some(b) = response.chunk().await? {
        ensure!(body.len() + b.len() < 12_000_000, "Страница слишком велика");
        body.extend(b)
    }
    Ok(Some(body))
}
pub(crate) fn extract(bytes: &[u8]) -> (String, String) {
    let doc = Html::parse_document(&String::from_utf8_lossy(bytes));
    let read = |css: &str| {
        doc.select(&Selector::parse(css).unwrap())
            .map(|e| clean(&e.text().collect::<String>()))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let title = read("title");
    for css in ["blockquote.abstract", "article p", "main p", "p"] {
        let s = read(css);
        if s.chars().count() > 220 {
            return (title, cut(&s, 24000));
        }
    }
    (title, String::new())
}
pub(super) fn save(src: &Source) -> Result<()> {
    if !src.text.is_empty() {
        db()?.execute(
            "INSERT OR REPLACE INTO sources VALUES(?,?)",
            params![src.id, serde_json::to_string(src)?],
        )?;
    }
    Ok(())
}
pub(super) fn sources() -> Result<Vec<Source>> {
    let d = db()?;
    let mut q = d.prepare("SELECT doc FROM sources ORDER BY rowid DESC LIMIT 500")?;
    q.query_map([], |r| r.get::<_, String>(0))?
        .map(|r| Ok(serde_json::from_str(&r?)?))
        .collect()
}
pub(super) async fn page(client: &Client, mut s: Source) -> Result<Source> {
    let (title, body) = extract(&load(client, &s.url).await?);
    if s.title.is_empty() {
        s.title = title
    }
    if body.len() > s.text.len() {
        s.text = body
    }
    ensure!(!s.text.is_empty(), "Пустая страница");
    save(&s)?;
    Ok(s)
}
pub(crate) fn client() -> Result<Client> {
    let ua = format!("{}/0.2 personal reader", profile::slug());
    Ok(Client::builder()
        .https_only(true)
        .redirect(reqwest::redirect::Policy::none())
        .user_agent(ua)
        .timeout(Duration::from_secs(20))
        .build()?)
}
pub async fn scout(c: &Config) -> Result<()> {
    let cl = client()?;
    let mut count = 0;
    let mut warnings = Vec::new();
    let mut known: HashSet<String> = db()?
        .prepare("SELECT id FROM sources")?
        .query_map([], |r| r.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    for f in &c.feeds {
        let raw = match load_conditional(&cl, f).await {
            Ok(Some(b)) => b,
            Ok(None) => continue,
            Err(e) => {
                warnings.push(Url::parse(f)?.host_str().unwrap_or_default().to_owned());
                warn!("desk", "{f}: {e}");
                continue;
            }
        };
        let feed = match feed_rs::parser::parse(&raw[..]) {
            Ok(x) => x,
            Err(e) => {
                warnings.push(Url::parse(f)?.host_str().unwrap_or_default().to_owned());
                warn!("desk", "{f}: {e}");
                continue;
            }
        };
        for entry in feed.entries.into_iter().take(24) {
            let Some(url) = entry.links.iter().find_map(|l| canonical(&l.href).ok()) else {
                continue;
            };
            let id = digest(&url);
            if !known.insert(id.clone()) {
                continue;
            }
            let raw = entry.summary.map(|s| s.content).unwrap_or_default();
            let text = clean(
                &Html::parse_fragment(&raw)
                    .root_element()
                    .text()
                    .collect::<String>(),
            );
            let title = entry.title.map(|s| s.content).unwrap_or_default();
            save(&Source {
                id,
                title: title.clone(),
                date: entry
                    .published
                    .or(entry.updated)
                    .map(|d| d.date_naive().to_string())
                    .unwrap_or_default(),
                url,
                text: if text.is_empty() {
                    title
                } else {
                    cut(&text, 4000)
                },
            })?;
            count += 1;
        }
    }
    for url in &c.pages {
        let url = canonical(url)?;
        let id = digest(&url);
        if known.contains(&id) {
            continue;
        }
        let s = Source {
            id,
            url,
            title: String::new(),
            text: String::new(),
            date: String::new(),
        };
        match page(&cl, s).await {
            Ok(s) => {
                count += 1;
                info!("desk", "{}", s.title)
            }
            Err(e) => warn!("desk", "{e}"),
        }
    }
    let pause = std::path::Path::new("var/catalog-pause");
    let limited = fs::metadata(pause)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.elapsed().ok())
        .is_some_and(|age| age < Duration::from_secs(3600));
    if !limited {
        for term in &c.searches {
            if let Err(e) = search(term).await {
                if e.downcast_ref::<reqwest::Error>().and_then(|r| r.status())
                    == Some(reqwest::StatusCode::TOO_MANY_REQUESTS)
                {
                    fs::write(pause, [])?;
                    warn!(
                        "desk",
                        "Лимит OpenAlex. Автоматический поиск приостановлен на час."
                    );
                    break;
                }
                warn!("desk", "OpenAlex: {e}")
            }
        }
    }
    ops::event("feeds", &warnings.join(", "))?;
    if !warnings.is_empty() && warnings.len() == c.feeds.len() {
        bail!("Все новостные ленты недоступны")
    }
    info!("desk", "Добавлено {count}. В подборке {}", sources()?.len());
    Ok(())
}
#[derive(Deserialize)]
pub(super) struct Work {
    title: Option<String>,
    doi: Option<String>,
    publication_date: Option<String>,
    abstract_inverted_index: Option<BTreeMap<String, Vec<usize>>>,
}
#[derive(Deserialize)]
pub(super) struct Works {
    results: Vec<Work>,
}
pub(super) fn abstract_text(words: BTreeMap<String, Vec<usize>>) -> String {
    let mut positions = BTreeMap::new();
    for (word, indices) in words.iter() {
        for i in indices {
            positions.insert(*i, word.as_str());
        }
    }
    positions.into_values().collect::<Vec<_>>().join(" ")
}
pub async fn search(term: &str) -> Result<Vec<Source>> {
    let mut url = Url::parse("https://api.openalex.org/works")?;
    url.query_pairs_mut().extend_pairs([
        ("search", term),
        ("per_page", "12"),
        (
            "select",
            "title,doi,publication_date,abstract_inverted_index",
        ),
    ]);
    let results: Works = serde_json::from_slice(&load(&client()?, url.as_str()).await?)?;
    let mut docs = Vec::new();
    for work in results.results {
        let (Some(title), Some(doi), Some(index)) =
            (work.title, work.doi, work.abstract_inverted_index)
        else {
            continue;
        };
        let Ok(url) = canonical(&doi) else { continue };
        let text = abstract_text(index);
        if text.chars().count() < 240 {
            continue;
        }
        let s = Source {
            id: digest(&url),
            title,
            url,
            date: work.publication_date.unwrap_or_default(),
            text: cut(&text, 12000),
        };
        db()?.execute(
            "INSERT OR IGNORE INTO sources VALUES(?,?)",
            params![s.id, serde_json::to_string(&s)?],
        )?;
        info!("desk", "{} · {}", s.date, s.title);
        docs.push(s)
    }
    ensure!(!docs.is_empty(), "Нет научных аннотаций по запросу {term}");
    Ok(docs)
}
