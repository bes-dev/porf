pub mod edition;
pub mod ideas;
use super::*;
use reqwest::{Client, Url};
use scraper::{Html, Selector};
use std::collections::{BTreeMap, HashSet};
use std::path::Path;

pub(crate) fn clean(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}
fn is_forbidden_ip(ip: std::net::IpAddr) -> bool {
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
fn is_forbidden_host(host: &str) -> bool {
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
async fn verify_public_dns(url: &Url) -> Result<(String, std::net::SocketAddr)> {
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

async fn download(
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
fn save(src: &Source) -> Result<()> {
    if !src.text.is_empty() {
        db()?.execute(
            "INSERT OR REPLACE INTO sources VALUES(?,?)",
            params![src.id, serde_json::to_string(src)?],
        )?;
    }
    Ok(())
}
fn sources() -> Result<Vec<Source>> {
    let d = db()?;
    let mut q = d.prepare("SELECT doc FROM sources ORDER BY rowid DESC LIMIT 500")?;
    q.query_map([], |r| r.get::<_, String>(0))?
        .map(|r| Ok(serde_json::from_str(&r?)?))
        .collect()
}
async fn page(client: &Client, mut s: Source) -> Result<Source> {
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
pub async fn model(c: &Config, prompt: &str) -> Result<String> {
    model_role(c, "writer", prompt).await
}
pub async fn model_role(c: &Config, role: &str, prompt: &str) -> Result<String> {
    let cwd = Path::new("var/jobs");
    let _ = fs::create_dir_all(cwd);
    let comp = factory::router::complete(
        c,
        factory::router::CallOptions {
            role,
            system: factory::router::SYSTEM,
            cwd,
            mcp_servers: &[],
            tool_work_dir: None,
            timeout: Duration::from_secs(480),
            strip_markdown_json: true,
            cancel: None,
        },
        prompt,
        |_, _| {},
    )
    .await?;
    Ok(comp.text)
}
fn role_for_stage(label: &str) -> &'static str {
    match label {
        "plan" | "cover" | "column" | "ideas" | "pitch" => "editor",
        "brief" | "headlines" | "translate" | "news" | "science" | "repos" | "finds" => "fast",
        _ => "writer",
    }
}
pub(crate) async fn stage<T: serde::de::DeserializeOwned + Serialize>(
    c: &Config,
    label: &str,
    prompt: String,
    check: impl Fn(&T) -> Result<()>,
) -> Result<T> {
    let role = role_for_stage(label);
    let backend_key = c.roles.for_role(role, &c.model).key();
    let key = digest(&format!("{backend_key}{label}{prompt}"));
    let file = format!("var/jobs/{label}-{key}.json");
    if let Ok(raw) = fs::read_to_string(&file) {
        let t = serde_json::from_str(&raw)?;
        check(&t)?;
        return Ok(t);
    }
    info!("desk", "→ {label}");
    ops::event("stage", label)?;
    let mut input = prompt.clone();
    for attempt in 0..3 {
        let raw = journal::within(label, model_role(c, role, &input)).await?;
        let parsed = serde_json::from_str(&raw)
            .map_err(anyhow::Error::from)
            .and_then(|v| {
                check(&v)?;
                Ok(v)
            });
        match parsed {
            Ok(t) => {
                atomic::write_json(std::path::Path::new(&file), &t)?;
                return Ok(t);
            }
            Err(e) => {
                warn!("desk", "{label}: {e}");
                if attempt == 2 {
                    return Err(e);
                }
                input = format!(
                    "{prompt}\nИсправь ошибку {e} в прошлом ответе и верни полный JSON: {raw}"
                );
            }
        }
    }
    unreachable!()
}
#[derive(Serialize, Deserialize)]
struct Plan {
    title: String,
    letter: String,
    stories: Vec<Brief>,
}
#[derive(Serialize, Deserialize)]
struct Brief {
    section: String,
    thread: String,
    angle: String,
    ids: Vec<String>,
}
async fn plan(
    c: &Config,
    date: &str,
    board: Option<&ideas::Board>,
) -> Result<(Plan, BTreeMap<String, Source>)> {
    let mut seen = HashSet::new();
    let mut history = Vec::new();
    let d = db()?;
    for (_, i) in archive()? {
        for a in i.articles {
            let (follow, star, done): (bool, bool, bool) = d
                .query_row(
                    "SELECT follow,star,done FROM marks WHERE id=?",
                    [&a.id],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                )
                .unwrap_or_default();
            seen.extend(a.sources.into_iter().map(|s| s.id));
            if follow || star || history.len() < 30 {
                history.push(json!([
                    i.date,
                    a.thread,
                    a.story.title,
                    a.story.lead,
                    follow,
                    star,
                    done
                ]));
            }
        }
    }
    let mut pool = sources()?;
    if let Some(topic) = topics::next(c)? {
        for post in essays::list()?
            .into_iter()
            .filter(|p| c.authors.contains_key(&p.author) && topic.matches(&p.title))
        {
            if post.url.starts_with("https://") && !pool.iter().any(|s| s.id == post.id) {
                pool.push(Source {
                    id: post.id,
                    title: format!("{} · {}", post.author, post.title),
                    date: post.date,
                    url: post.url,
                    text: cut(&post.body, 24000),
                });
            }
        }
        pool.sort_by_key(|s| !topic.matches(&s.title));
    }
    if let Some(b) = board {
        b.reserve(&mut pool);
    }
    let available: BTreeMap<_, _> = pool
        .into_iter()
        .filter(|s| !seen.contains(&s.id))
        .take(160)
        .map(|s| (s.id.clone(), s))
        .collect();
    ensure!(
        available.len() >= c.articles,
        "Недостаточно новых источников"
    );
    let list = available
        .values()
        .map(|s| json!([s.id, s.date, s.title, cut(&s.text, 260)]))
        .collect::<Vec<_>>();
    let issue_date = chrono::NaiveDate::parse_from_str(date, "%F")?;
    let slots = json!(c.sections);
    let ideas = board.map(ideas::Board::seed).unwrap_or_default();
    let hints: String = c
        .section_rules
        .iter()
        .filter(|(_, r)| !r.plan.is_empty())
        .map(|(name, r)| format!("Рубрика «{name}»: {} ", r.plan))
        .collect();
    let p=stage(c,"plan",format!(r#"Ты главный редактор. Дата {date}. {ideas} Обязательные рубрики {slots}. В точности воспроизведи их в section по одной в указанном порядке, если список задан. {hints} Меняй ракурс по отношению к архиву. {POLICY} Письмо редактора — небольшое авторское наблюдение, связывающее сюжеты, без перечисления оглавления. Интересы: {}. {}. Составь связный выпуск из {} разных историй. Первая — главный очерк по нескольким работам, затем аналитика и короткие находки. Приоритет сильным первоисточникам и исследованиям. Группируй родственные материалы. Избегай повторов, продолжай отмеченные сюжеты с прежним thread. Не выдавай старое за новости. Верни {{"title":"название номера до 5 слов","letter":"короткое предисловие","stories":[{{"section":"точное имя рубрики","thread":"постоянное имя сюжета","angle":"вопрос и конфликт","ids":["точный id"]}}]}}. По 1–3 разных источника, не повторяй между статьями. Архив [дата,сюжет,название,лид,слежу,звезда,прочитано]: {}. Кандидаты [id,дата,название,фрагмент]: {}"#,c.interests,c.voice,c.articles,json!(history),json!(list)),|p:&Plan|{
 ensure!(p.stories.len()==c.articles,"Нужно {} статей",c.articles);
 ensure!(c.sections.is_empty() || p.stories.iter().map(|b|&b.section).eq(c.sections.iter()),"Соблюдай рубрики {slots}");
 for b in &p.stories{
 if let Some(days)=c.section_rules.get(&b.section).and_then(|r|r.fresh_days){ensure!(b.ids.iter().filter_map(|id|available.get(id)).any(|x|chrono::NaiveDate::parse_from_str(&x.date,"%F").is_ok_and(|d|(0..days).contains(&(issue_date-d).num_days()))),"Рубрике «{}» нужен датированный источник за последние {days} дней",b.section);}
 }
 let mut used=HashSet::new();
 for b in &p.stories{ensure!((1..=3).contains(&b.ids.len()),"Нужно 1–3 источника");for id in &b.ids{ensure!(available.contains_key(id)&&used.insert(id),"Неверный или повторный id {id}");}}
 Ok(())}).await?;
    Ok((p, available))
}
pub fn audit(i: &Issue) -> Result<()> {
    ensure!(!i.articles.is_empty(), "Пустой выпуск");
    if !i.ideas.is_empty() {
        ensure!(
            i.ideas.iter().map(Vec::len).eq(ideas::QUOTAS),
            "Неверные доли планёрки"
        );
    }
    let mut ids = HashSet::new();
    for a in &i.articles {
        ensure!(ids.insert(&a.id), "Повтор статьи {}", a.id);
        validate(&a.story, a.evidence.len())?;
        check_quotes(&a.evidence, &a.sources)?;
    }
    Ok(())
}

fn check_quotes(evidence: &[Evidence], docs: &[Source]) -> Result<()> {
    for e in evidence {
        let src = docs
            .iter()
            .find(|s| s.id == e.source)
            .context("Неизвестный источник")?;
        let quote = clean(&e.quote);
        ensure!(
            quote.chars().count() >= 16 && clean(&src.text).contains(&quote),
            "Цитата отсутствует в {}: {}. Скопируй короткий непрерывный фрагмент.",
            e.source,
            e.quote
        );
    }
    for s in docs {
        ensure!(
            evidence.iter().any(|e| e.source == s.id),
            "Нет свидетельства для {}",
            s.id
        )
    }
    Ok(())
}
fn validate(s: &Story, n: usize) -> Result<()> {
    ensure!(
        !s.title.trim().is_empty() && !s.lead.is_empty() && s.blocks.len() >= 3,
        "Пустой текст"
    );
    for b in &s.blocks {
        let has_content = !b.text.trim().is_empty()
            || (matches!(b.kind.as_str(), "table" | "chart") && !b.rows.is_empty());
        ensure!(
            has_content && !b.refs.is_empty() && b.refs.iter().all(|i| (1..=n).contains(i)),
            "Каждый абзац должен иметь ссылки 1..{n}"
        )
    }
    Ok(())
}

fn story_words(c: &Config, section: &str, index: usize) -> usize {
    if let Some(words) = c.section_rules.get(section).and_then(|r| r.words)
        && words >= 200
    {
        return words;
    }
    match index {
        _ if section == ideas::personal() => 1200,
        _ if section == ideas::discovery() => 850,
        _ if c.topics.iter().any(|t| t.name == section) => c.feature_words,
        0 => c.feature_words,
        1 => 800,
        3 => 400,
        _ => 600,
    }
}

fn story_brief(c: &Config, section: &str) -> String {
    match section {
        s if s == ideas::personal() => format!(
            "Личный исследовательский очерк от первого лица, автор — {PERSONA}. Начни с зацепившей тебя конкретной странности, дай честную первоначальную догадку, испытай её возражением из второго источника. Покажи, где ты мог ошибиться. Не приписывай себе выполненных экспериментов. Заверши проверяемым вопросом."
        ),
        s if s == ideas::discovery() => format!(
            "Свободное эссе. В первой трети задержись в чужой области, дай ей собственную ценность и конкретную деталь. Затем покажи читателю ({READER}) один переносимый механизм. Назови место, где аналогия перестаёт работать. Не придумывай причинных связей или намерений автора."
        ),
        section => c
            .section_rules
            .get(section)
            .map(|r| r.brief.clone())
            .filter(|brief| !brief.is_empty())
            .unwrap_or_else(|| "Выбери жанр по материалу.".into()),
    }
}
// Feed order and article summaries change when full texts arrive. Pin the
// selected issue so a retry can reuse the same research and writing jobs.
async fn checkpoint(
    c: &Config,
    date: &str,
    board: Option<&ideas::Board>,
) -> Result<(Plan, BTreeMap<String, Source>)> {
    let key = digest(&format!(
        "{date}{}{}{}{}{:?}{:?}{:?}{:?}{}",
        c.model,
        c.interests,
        c.voice,
        c.articles,
        c.sections,
        c.feeds,
        c.pages,
        c.searches,
        board.map(ideas::Board::seed).unwrap_or_default()
    ));
    let file = format!("var/jobs/edition-{date}-{key}.json");
    if let Ok(raw) = fs::read(&file) {
        return Ok(serde_json::from_slice(&raw)?);
    }
    let (plan, mut available) = plan(c, date, board).await?;
    let ids = plan
        .stories
        .iter()
        .flat_map(|s| &s.ids)
        .collect::<HashSet<_>>();
    available.retain(|id, _| ids.contains(id));
    let snapshot = (plan, available);
    atomic::write_json(std::path::Path::new(&file), &snapshot)?;
    Ok(snapshot)
}

pub async fn issue() -> Result<()> {
    issue_for(&Local::now().date_naive().to_string()).await?;
    let c = config()?;
    if c.pulse.as_ref().is_some_and(|p| {
        p.papers || !p.repos.is_empty() || !p.feeds.is_empty() || !c.feeds.is_empty()
    }) {
        if !c.authors.is_empty() && essays::list()?.len() >= 2 {
            voice::column().await?;
        }
        ops::weekly(&c).await?;
    }
    Ok(())
}
pub async fn issue_for(date: &str) -> Result<()> {
    let lock = fs::File::create("var/desk.lock")?;
    lock.try_lock().context("Уже идёт сборка")?;
    let mut c = config()?;
    topics::prepare(&mut c)?;
    let date = date.to_owned();
    if archive()?.first().is_some_and(|(_, i)| i.date >= date) {
        info!("desk", "Выпуск уже готов");
        return Ok(());
    }
    edition::run(c, &date).await
}
pub async fn issue_resume(run_id: &str) -> Result<()> {
    let date = run_id
        .strip_prefix("issue-")
        .filter(|s| s.len() == 10)
        .map(str::to_owned)
        .unwrap_or_else(|| Local::now().date_naive().to_string());
    let lock = fs::File::create("var/desk.lock")?;
    lock.try_lock().context("Уже идёт сборка")?;
    let mut c = config()?;
    topics::prepare(&mut c)?;
    edition::run(c, &date).await
}

#[derive(Deserialize)]
struct Work {
    title: Option<String>,
    doi: Option<String>,
    publication_date: Option<String>,
    abstract_inverted_index: Option<BTreeMap<String, Vec<usize>>>,
}
#[derive(Deserialize)]
struct Works {
    results: Vec<Work>,
}
fn abstract_text(words: BTreeMap<String, Vec<usize>>) -> String {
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

async fn from_likes(
    c: &Config,
    date: &str,
    articles: &[Article],
) -> Result<Option<(Article, Vec<String>)>> {
    let planned = articles
        .iter()
        .map(|a| a.story.title.clone())
        .collect::<Vec<_>>();
    let Some(p) = pulse::assign(c, date, &planned).await? else {
        return Ok(None);
    };
    let cl = client()?;
    let mut docs = vec![];
    for i in p.sources {
        let mut s = i.as_source();
        if s.text.len() < 1000
            && i.kind == "news"
            && let Ok(full) = page(&cl, s.clone()).await
        {
            s = full
        }
        if s.text.chars().count() < 100 {
            info!(
                "likes",
                "Разбор по лайкам отменён: не удалось прочитать {}", s.url
            );
            return Ok(None);
        }
        docs.push(s)
    }
    let section = profile::get().likes_section;
    let brief = story_brief(c, &section);
    let Some(a) = newsroom::article_for_issue(
        c,
        newsroom::Assignment {
            run_id: format!("issue-{date}-likes"),
            topic: &p.angle,
            thread: &p.topic,
            section: &section,
            brief: &brief,
            words: story_words(c, &section, 1),
            date,
            docs: &docs,
            min_sources: 1,
        },
    )
    .await?
    else {
        warn!(
            "likes",
            "Разбор по лайкам отклонён проверкой и не пойдёт в номер"
        );
        return Ok(None);
    };
    for id in &p.liked {
        if !a.story.blocks.iter().flat_map(|b| &b.refs).any(|n| {
            n.checked_sub(1)
                .and_then(|i| a.evidence.get(i))
                .is_some_and(|e| e.source == *id)
        }) {
            return Ok(None);
        }
    }
    Ok(Some((a, p.liked)))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn canonical_urls() -> Result<()> {
        assert_eq!(
            canonical("https://example.org/a?utm_source=a&lang=ru#top")?,
            "https://example.org/a?lang=ru"
        );
        assert!(canonical("file:///etc/hosts").is_err());
        assert!(canonical("https://127.0.0.1/admin").is_err());
        assert!(canonical("https://169.254.169.254/latest/meta-data/").is_err());
        assert!(canonical("https://10.0.0.1/").is_err());
        assert!(canonical("https://[::1]/").is_err());
        assert!(canonical("https://localhost/").is_err());
        Ok(())
    }
    #[test]
    fn prefer_paper_to_navigation() {
        let abstract_text = "A detailed paper about typography. ".repeat(10);
        let html = format!(
            "<main><p>{}</p><blockquote class=abstract>{abstract_text}</blockquote></main>",
            "navigation ".repeat(70)
        );
        assert_eq!(extract(html.as_bytes()).1, abstract_text.trim());
    }
    #[test]
    fn evidence_belongs_to_correct_source() {
        let docs = [Source {
            id: "s".into(),
            url: "https://example.org".into(),
            date: String::new(),
            title: "test".into(),
            text: "A long and verifiable quotation. Another independent sentence.".into(),
        }];
        let mut ev = vec![Evidence {
            source: "s".into(),
            claim: String::new(),
            quote: "A long and verifiable quotation.".into(),
        }];
        assert!(check_quotes(&ev, &docs).is_ok());
        ev[0].quote.push('!');
        assert!(check_quotes(&ev, &docs).is_err());
        ev[0].source = "unknown".into();
        assert!(check_quotes(&ev, &docs).is_err());
    }
    #[test]
    fn abstract_in_order() {
        assert_eq!(
            abstract_text(BTreeMap::from([
                ("and".into(), vec![1]),
                ("again".into(), vec![0, 2])
            ])),
            "again and again"
        )
    }
}
