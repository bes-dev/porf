use crate::prelude::*;
use desk::{canonical, clean, client, load, stage};
use reqwest::{Client, Url};
use scraper::{Html, Selector};
use std::collections::BTreeMap;

/// Декларативные правила разбора авторского индекса без RSS или особого извлечения текста.
#[derive(Clone, Default, Deserialize)]
#[serde(default)]
pub struct AuthorRule {
    /// CSS-селектор ссылок на посты, если URL автора — HTML-индекс, а не RSS/Atom.
    pub link_selector: String,
    /// Не скачивать страницу поста, если текст уже пришёл в фиде.
    pub skip_fetch: bool,
    /// Всегда предпочитать HTML-версию страницы краткому содержимому фида.
    pub prefer_page: bool,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Post {
    pub id: String,
    pub author: String,
    pub title: String,
    pub date: String,
    pub url: String,
    pub russian: String,
    pub intro: String,
    pub body: String,
    pub translation: String,
}
impl Post {
    pub fn display_title(&self) -> &str {
        if self.russian.is_empty() {
            &self.title
        } else {
            &self.russian
        }
    }
}
pub fn list() -> Result<Vec<Post>> {
    let d = db()?;
    let mut q = d.prepare(
        "SELECT doc,translated FROM essays ORDER BY json_extract(doc,'$.date') DESC,id LIMIT 250",
    )?;
    q.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?
        .map(|row| {
            let (raw, tr) = row?;
            let mut p: Post = serde_json::from_str(&raw)?;
            p.translation = tr;
            Ok(p)
        })
        .collect()
}
pub fn get(id: &str) -> Result<Post> {
    let (raw, tr): (String, String) =
        db()?.query_row("SELECT doc,translated FROM essays WHERE id=?", [id], |r| {
            Ok((r.get(0)?, r.get(1)?))
        })?;
    let mut p: Post = serde_json::from_str(&raw)?;
    p.translation = tr;
    Ok(p)
}
fn save(p: &Post) -> Result<()> {
    db()?.execute(
        "INSERT INTO essays(id,doc) VALUES(?1,?2) ON CONFLICT(id) DO UPDATE SET doc=excluded.doc",
        params![p.id, serde_json::to_string(p)?],
    )?;
    Ok(())
}
fn select(css: &str) -> Selector {
    Selector::parse(css).unwrap()
}
fn paragraphs(doc: &Html) -> String {
    let nodes = select("p,li,h2,h3,h4,pre");
    for css in [
        ".essay-body",
        "[data-permalink-context]",
        "#markdownBody",
        ".prose",
        "article",
        "main",
        ".content",
    ] {
        let Some(root) = doc.select(&select(css)).next() else {
            continue;
        };
        let mut blocks = Vec::new();
        for n in root.select(&nodes) {
            if n.value().name() == "li" && n.select(&nodes).next().is_some() {
                continue;
            }
            if n.ancestors()
                .filter_map(scraper::ElementRef::wrap)
                .any(|a| {
                    matches!(a.value().name(), "nav" | "footer" | "form" | "aside")
                        || a.value()
                            .classes()
                            .any(|c| matches!(c, "signup-embed" | "footnotes" | "entryFooter"))
                })
            {
                continue;
            }
            let raw = n.text().collect::<String>();
            let text = match n.value().name() {
                "pre" => format!("```\n{raw}\n```"),
                "h2" | "h3" | "h4" => format!("## {}", clean(&raw).trim_start_matches('#')),
                "li" => format!("• {}", clean(&raw)),
                _ => clean(&raw),
            };
            if !text.is_empty() {
                blocks.push(text)
            }
        }
        let body = blocks.join("\n\n");
        if body.len() > 250 {
            return body;
        }
    }
    String::new()
}
struct Entry {
    title: String,
    url: String,
    date: String,
    feed_body: String,
}
const SUTTON: &str = "http://www.incompleteideas.net/";
const GRAHAM: &str = "https://www.paulgraham.com/articles.html";
fn sutton_url(url: &str) -> bool {
    if url == SUTTON {
        return true;
    }
    url.strip_prefix("http://www.incompleteideas.net/IncIdeas/")
        .and_then(|n| n.strip_suffix(".html"))
        .is_some_and(|s| !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '-'))
}
async fn download(cl: &Client, url: &str) -> Result<Vec<u8>> {
    if !sutton_url(url) {
        return load(cl, url).await;
    }
    // The original archive serves plain HTTP. Never follow redirects or pass credentials.
    let mut r = Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(12))
        .build()?
        .get(url)
        .send()
        .await?
        .error_for_status()?;
    ensure!(r.status().is_success(), "Ответ архива {}", r.status());
    let mut data = Vec::new();
    while let Some(bytes) = r.chunk().await? {
        ensure!(
            data.len() + bytes.len() < 1_000_000,
            "Слишком большой документ"
        );
        data.extend(bytes)
    }
    Ok(data)
}
fn index_entries(url: &str, data: &[u8]) -> Result<Vec<Entry>> {
    let base = Url::parse(url)?;
    let doc = Html::parse_document(&String::from_utf8_lossy(data));
    let mut items = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for a in doc.select(&select("a[href]")) {
        let href = a.attr("href").unwrap_or_default();
        let title = clean(&a.text().collect::<String>());
        if title.is_empty() || !href.ends_with(".html") || !seen.insert(href) {
            continue;
        }
        let link = base.join(href)?.to_string();
        let mut date = String::new();
        if url == SUTTON {
            if !sutton_url(&link) {
                continue;
            }
            let suffix = a
                .next_siblings()
                .filter_map(|s| s.value().as_text())
                .map(|s| s.trim())
                .find(|s| !s.is_empty())
                .unwrap_or_default();
            date = match chrono::NaiveDate::parse_from_str(
                suffix,
                if suffix.len() >= 9 {
                    "%m/%d/%Y"
                } else {
                    "%m/%d/%y"
                },
            ) {
                Ok(d) => d.to_string(),
                Err(_) if suffix.len() == 4 => suffix.into(),
                _ => continue,
            };
        } else if href.contains('/') || href.contains(':') || href.contains('?') {
            continue;
        }
        items.push(Entry {
            title,
            url: link,
            date,
            feed_body: String::new(),
        });
    }
    items.sort_by(|a, b| b.date.cmp(&a.date));
    items.truncate(4);
    Ok(items)
}
fn legacy_html(doc: &Html, author: &str, date: &mut String) -> Result<String> {
    let root = doc
        .select(&select(if author == "Paul Graham" {
            "font[face][size]"
        } else {
            "body"
        }))
        .max_by_key(|e| e.text().map(str::len).sum::<usize>())
        .context("Не найден текст эссе")?;
    let mut parts = Vec::new();
    let mut line = String::new();
    for n in root.descendants() {
        if let Some(t) = n.value().as_text() {
            line.push_str(t)
        }
        if n.value()
            .as_element()
            .is_some_and(|e| matches!(e.name(), "br" | "p" | "h1" | "h2" | "h3" | "hr"))
        {
            if !line.trim().is_empty() {
                parts.push(clean(&line))
            }
            line.clear();
        }
    }
    if !line.trim().is_empty() {
        parts.push(clean(&line))
    }
    if author == "Paul Graham" {
        let first = parts.first().context("Нет даты")?;
        let month = first
            .split_whitespace()
            .take(2)
            .collect::<Vec<_>>()
            .join(" ");
        *date = chrono::NaiveDate::parse_from_str(&format!("1 {month}"), "%d %B %Y")?
            .format("%Y-%m")
            .to_string();
        if first == &month {
            parts.remove(0);
        }
    }
    Ok(parts.join("\n\n"))
}

fn entries(url: &str, data: &[u8], rule: Option<&AuthorRule>) -> Result<Vec<Entry>> {
    if let Some(r) = rule
        && !r.link_selector.trim().is_empty()
    {
        let base = Url::parse(url)?;
        let doc = Html::parse_document(&String::from_utf8_lossy(data));
        let sel = Selector::parse(&r.link_selector)
            .map_err(|_| anyhow::anyhow!("Неверный CSS-селектор {}", r.link_selector))?;
        let mut seen = std::collections::HashSet::new();
        return Ok(doc
            .select(&sel)
            .filter_map(|a| {
                let href = a.attr("href")?;
                let link = base.join(href).ok()?.to_string();
                if !seen.insert(link.clone()) {
                    return None;
                }
                let title = clean(&a.text().collect::<String>());
                if title.is_empty() {
                    return None;
                }
                Some(Entry {
                    title,
                    url: link,
                    date: String::new(),
                    feed_body: String::new(),
                })
            })
            .take(6)
            .collect());
    }
    if url == SUTTON || url == GRAHAM {
        return index_entries(url, data);
    }
    if url == "https://gwern.net/blog/newest" {
        let base = Url::parse(url)?;
        let doc = Html::parse_document(&String::from_utf8_lossy(data));
        return Ok(doc
            .select(&select("#newest-list a[href^='/blog/']"))
            .take(4)
            .filter_map(|a| {
                let url = base.join(a.attr("href")?).ok()?.to_string();
                Some(Entry {
                    title: clean(&a.text().collect::<String>()),
                    url,
                    date: String::new(),
                    feed_body: String::new(),
                })
            })
            .collect());
    }
    let feed = feed_rs::parser::parse(data)?;
    Ok(feed
        .entries
        .into_iter()
        .filter_map(|e| {
            let url = e
                .links
                .iter()
                .find_map(|l| canonical(&l.href.replacen("http://", "https://", 1)).ok())?;
            let date = e.published.or(e.updated)?.date_naive().to_string();
            let raw = e
                .content
                .and_then(|c| c.body)
                .or_else(|| e.summary.map(|s| s.content))
                .unwrap_or_default();
            let feed_body = paragraphs(&Html::parse_fragment(&format!("<article>{raw}</article>")));
            Some(Entry {
                title: e.title?.content,
                url,
                date,
                feed_body,
            })
        })
        .take(4)
        .collect())
}
async fn acquire(cl: &Client, author: &str, e: Entry, rule: Option<&AuthorRule>) -> Result<Post> {
    let mut date = e.date;
    let mut body = e.feed_body;
    let skip_fetch = rule.is_some_and(|r| r.skip_fetch)
        || matches!(author, "Ethan Mollick" | "Sebastian Raschka");
    let prefer_page = rule.is_some_and(|r| r.prefer_page) || author == "Craig Mod";
    if !skip_fetch || body.is_empty() {
        match download(cl, &e.url).await {
            Ok(raw) => {
                let doc = Html::parse_document(&String::from_utf8_lossy(&raw));
                if date.is_empty() {
                    date = doc
                        .select(&select(
                            "meta[name='dc.date.issued'], meta[property='article:published_time'], time[datetime]",
                        ))
                        .next()
                        .and_then(|a| a.attr("content").or_else(|| a.attr("datetime")))
                        .map(|s| s.chars().take(10).collect())
                        .unwrap_or_default();
                }
                let full = if matches!(author, "Paul Graham" | "Richard Sutton") {
                    legacy_html(&doc, author, &mut date)?
                } else {
                    paragraphs(&doc)
                };
                if full.len() > body.len() || (prefer_page && !full.is_empty()) {
                    body = full
                }
            }
            Err(err) if body.is_empty() => return Err(err),
            Err(_) => (),
        }
    }
    if date.is_empty() {
        date = Local::now().date_naive().to_string();
    }
    ensure!(
        !date.is_empty() && !body.is_empty(),
        "Нет даты или текста {}",
        e.url
    );
    Ok(Post {
        id: digest(&e.url),
        author: author.into(),
        title: e.title,
        date,
        url: e.url,
        body,
        russian: String::new(),
        intro: String::new(),
        translation: String::new(),
    })
}
#[derive(Deserialize, Serialize)]
struct Card {
    id: String,
    title: String,
    intro: String,
}
pub async fn refresh(c: &Config) -> Result<()> {
    let lock = fs::File::create("var/essays.lock")?;
    lock.try_lock()?;
    let cl = client()?;
    let mut known: BTreeMap<_, _> = list()?.into_iter().map(|p| (p.id.clone(), p)).collect();
    for (author, url) in &c.authors {
        let rule = c.author_rules.get(author);
        let items = match download(&cl, url)
            .await
            .and_then(|data| entries(url, &data, rule))
        {
            Ok(items) => items,
            Err(e) => {
                warn!("essays", "{author}: {e}");
                continue;
            }
        };
        for entry in items {
            if known.contains_key(&digest(&entry.url)) {
                continue;
            }
            match acquire(&cl, author, entry, rule).await {
                Ok(p) => {
                    info!(
                        "essays",
                        "{} {} {} {} {}",
                        p.author,
                        p.id,
                        p.date,
                        p.body.len(),
                        p.title
                    );
                    save(&p)?;
                    known.insert(p.id.clone(), p);
                }
                Err(e) => warn!("essays", "{author}: {e}"),
            }
        }
    }
    let missing: Vec<_> = known
        .values()
        .filter(|p| p.russian.is_empty() && c.authors.contains_key(&p.author))
        .collect();
    for chunk in missing.chunks(14) {
        let input = chunk
            .iter()
            .enumerate()
            .map(|(i, p)| json!([i.to_string(), p.author, p.title, cut(&p.body, 800)]))
            .collect::<Vec<_>>();
        let cards:Vec<Card>=stage(c,"headlines",format!(r#"Переведи {TO_LANGUAGE} заголовки авторских постов, сохрани названия продуктов. Напиши по одному ясному предложению {IN_LANGUAGE} о предмете каждого текста по его началу, без домыслов. Верни JSON-массив в том же порядке [{{"id":"0","title":"заголовок","intro":"о чём текст"}}]. Данные {}"#,json!(input)),|cards:&Vec<Card>|{ensure!(cards.len()==chunk.len()&&cards.iter().enumerate().all(|(i,x)|x.id==i.to_string()&&!x.title.is_empty()),"Нарушена нумерация");Ok(())}).await?;
        for (p, h) in chunk.iter().zip(cards) {
            let mut post = (**p).clone();
            post.russian = h.title;
            post.intro = h.intro;
            save(&post)?
        }
    }
    Ok(())
}
pub async fn translate(id: &str) -> Result<()> {
    let p = get(id)?;
    if !p.translation.is_empty() {
        return Ok(());
    }
    let lock = fs::File::create(format!("var/jobs/translate-{}.lock", p.id))?;

    let c = config()?;
    let chunks = split(&p);
    lock.try_lock().context("Перевод уже идёт")?;
    let out = parts(c, p.clone(), chunks).await?;
    db()?.execute(
        "UPDATE essays SET translated=? WHERE id=?",
        params![out.join("\n\n"), p.id],
    )?;
    Ok(())
}

fn split(p: &Post) -> Vec<Vec<String>> {
    let mut chunks = vec![Vec::<String>::new()];
    let mut len = 0;
    for b in p.body.split("\n\n") {
        if len > 0 && len + b.len() > 6800 {
            chunks.push(vec![]);
            len = 0;
        }
        chunks.last_mut().unwrap().push(b.to_owned());
        len += b.len();
    }

    chunks
}
async fn parts(c: Config, p: Post, chunks: Vec<Vec<String>>) -> Result<Vec<String>> {
    let mut jobs = tokio::task::JoinSet::new();
    let permits = std::sync::Arc::new(tokio::sync::Semaphore::new(3));
    for (idx, chunk) in chunks.into_iter().enumerate() {
        let c = c.clone();
        let p = p.clone();
        let permits = permits.clone();
        jobs.spawn(journal::carry(async move{
 let _permit=permits.acquire().await?;
         let lines:Vec<String>=stage(&c,"translate",format!(r#"Переведи целиком {TO_LANGUAGE} фрагмент поста {} «{}». Сохрани авторский голос, тон, шутки и точные оговорки. Без стилизации под голос издания, пересказа, дополнений или купюр. Не меняй имена продуктов, код и URL. Оставь маркеры заголовков ##. Верни JSON-массив строк, строго по одной строке на каждый входной абзац, всего {}. Входные данные {}"#,p.author,p.title,chunk.len(),json!(chunk)),|a:&Vec<String>|{ensure!(a.len()==chunk.len()&&a.iter().all(|s|!s.trim().is_empty()),"Нужно {} непустых абзацев",chunk.len());Ok(())}).await?;
 Ok::<_,anyhow::Error>((idx,lines))
 }));
    }
    let mut sorted = BTreeMap::new();
    while let Some(done) = jobs.join_next().await {
        let (idx, lines) = done??;
        sorted.insert(idx, lines);
    }
    Ok(sorted.into_values().flatten().collect())
}

fn recent(p: &Post, c: &Config, day: chrono::NaiveDate) -> bool {
    c.authors.contains_key(&p.author)
        && p.translation.is_empty()
        && chrono::NaiveDate::parse_from_str(&p.date, "%F")
            .is_ok_and(|d| (0..7).contains(&(day - d).num_days()))
}

pub async fn daily(c: &Config) -> Result<()> {
    if c.authors.is_empty() {
        info!("essays", "Пропуск: в конфигурации нет авторов");
        return Ok(());
    }
    let day = Local::now().date_naive();
    let marker = format!("var/jobs/authors-{day}.done");
    if std::path::Path::new(&marker).exists() {
        info!("essays", "Пропуск: авторов сегодня уже обходили");
        return Ok(());
    }
    refresh(c).await?;
    // Reserve the daily allowance before spending it, including across restarts.
    fs::File::create_new(marker)?;
    for p in list()?
        .into_iter()
        .filter(|p| recent(p, c, day))
        .take(c.daily_translations)
    {
        if let Err(e) = translate(&p.id).await {
            warn!("essays", "Перевод {}: {e}", p.title)
        }
    }
    Ok(())
}

// Keep long original texts and translations out of the home page's working set.
#[derive(Deserialize)]
pub struct Summary {
    pub id: String,
    pub date: String,
    pub title: String,
    pub russian: String,
    pub author: String,
    pub intro: String,
    pub ready: bool,
}
pub fn catalog(c: &Config, terms: Option<&[String]>) -> Result<Vec<Summary>> {
    let d = db()?;
    let mut q=d.prepare("SELECT json_set(json_remove(doc,'$.body','$.translation'),'$.ready',json(CASE WHEN translated='' THEN 'false' ELSE 'true' END)),
        CASE WHEN ?1 THEN json_extract(doc,'$.body') END,
        CASE WHEN ?1 THEN translated END
        FROM essays ORDER BY json_extract(doc,'$.date') DESC,id")?;
    let mut rows = q.query([terms.is_some()])?;
    let mut posts = Vec::new();
    while let Some(row) = rows.next()? {
        let p: Summary = serde_json::from_str(row.get_ref(0)?.as_str()?)?;
        if !c.authors.contains_key(&p.author) {
            continue;
        }
        if let Some(words) = terms {
            let text = format!(
                "{} {} {} {} {} {}",
                p.author,
                p.russian,
                p.title,
                p.intro,
                row.get_ref(1)?.as_str()?,
                row.get_ref(2)?.as_str()?
            )
            .to_lowercase();
            if !words.iter().all(|w| text.contains(w)) {
                continue;
            }
        }
        posts.push(p)
    }
    Ok(posts)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nested_lists_and_code() {
        let html = Html::parse_fragment(&format!(
            "<article><h2>Title</h2><p>{}</p><ul><li><p>Only once</p></li></ul><pre>let n = 1;</pre></article>",
            "word ".repeat(80)
        ));
        let body = paragraphs(&html);
        assert!(body.starts_with("## Title"));
        assert_eq!(body.matches("Only once").count(), 1);
        assert!(body.contains("let n = 1;"));
    }
    #[test]
    fn gwern_is_an_index_not_a_newsletter() -> Result<()> {
        let v=entries("https://gwern.net/blog/newest",br#"<div id="newest-list"><a href="/blog/2026/test">An idea</a><a href="/doc">Skip</a></div>"#, None)?;
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].url, "https://gwern.net/blog/2026/test");
        let custom = AuthorRule {
            link_selector: "ul.posts a".into(),
            ..Default::default()
        };
        let v2 = entries(
            "https://example.org/blog/",
            br#"<ul class="posts"><li><a href="post1.html">First Post</a></li></ul>"#,
            Some(&custom),
        )?;
        assert_eq!(v2.len(), 1);
        assert_eq!(v2[0].url, "https://example.org/blog/post1.html");
        Ok(())
    }
    #[test]
    fn translation_keeps_order() {
        let body = format!("{}\n\nsecond\n\n{}", "я".repeat(3400), "b".repeat(6850));
        let p = Post {
            body: body.clone(),
            title: String::new(),
            id: String::new(),
            date: String::new(),
            author: String::new(),
            intro: String::new(),
            url: String::new(),
            russian: String::new(),
            translation: String::new(),
        };
        let chunks = split(&p);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks.concat().join("\n\n"), body);
    }
}

#[cfg(test)]
mod archive_tests {
    use super::*;
    #[test]
    fn fixed_archive_boundaries() {
        assert!(sutton_url(
            "http://www.incompleteideas.net/IncIdeas/BitterLesson.html"
        ));
        for url in [
            "http://www.incompleteideas.net/IncIdeas/../index.html",
            "http://www.incompleteideas.net.evil/IncIdeas/BitterLesson.html",
            "http://127.0.0.1/IncIdeas/Test.html",
        ] {
            assert!(!sutton_url(url))
        }
    }
    #[test]
    fn author_indices_keep_precision() -> Result<()> {
        let raw=br#"<li><a href="IncIdeas/Old.html">Old</a> 11/12/01</li><li><a href="IncIdeas/BitterLesson.html">Lesson</a> 3/13/2019</li>"#;
        let entries = index_entries(SUTTON, raw)?;
        assert_eq!(entries[0].date, "2019-03-13");
        assert_eq!(entries[1].date, "2001-11-12");
        let doc = Html::parse_document(
            "<font size='2' face='verdana'>September 2026<br><br>One.<br>Two.</font>",
        );
        let mut date = String::new();
        assert_eq!(legacy_html(&doc, "Paul Graham", &mut date)?, "One.\n\nTwo.");
        assert_eq!(date, "2026-09");
        Ok(())
    }
}
