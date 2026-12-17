mod edition;
pub mod ideas;
use super::*;
use reqwest::{Client, Url};
use scraper::{Html, Selector};
use std::collections::{BTreeMap, HashSet};
use std::path::Path;

pub(crate) fn clean(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}
pub(crate) fn canonical(s: &str) -> Result<String> {
    let mut u = Url::parse(s)?;
    ensure!(
        u.scheme() == "https" && u.username().is_empty() && u.password().is_none(),
        "Нужен HTTPS"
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
pub(crate) async fn load(client: &Client, url: &str) -> Result<Vec<u8>> {
    let started = std::time::Instant::now();
    let result = download(client, url).await;
    let ms = started.elapsed().as_millis() as u64;
    let (level, msg) = match &result {
        Ok(b) => ("info", format!("{url} · {} КБ · {ms} мс", b.len() / 1024)),
        Err(e) => ("warn", format!("{url} · {e:#}")),
    };
    journal::write(level, "fetch", &msg, json!({"url":url,"ms":ms}), "");
    result
}
async fn download(client: &Client, url: &str) -> Result<Vec<u8>> {
    let mut response = client
        .get(canonical(url)?)
        .send()
        .await?
        .error_for_status()?;
    let mut body = Vec::new();
    while let Some(b) = response.chunk().await? {
        ensure!(body.len() + b.len() < 12_000_000, "Страница слишком велика");
        body.extend(b)
    }
    Ok(body)
}
pub(crate) fn extract_html(bytes: &[u8]) -> (String, String) {
    extract(bytes)
}
fn extract(bytes: &[u8]) -> (String, String) {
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
    Ok(Client::builder()
        .https_only(true)
        .user_agent("PORF/0.1 personal reader")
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
        let feed = match load(&cl, f)
            .await
            .and_then(|b| Ok(feed_rs::parser::parse(&b[..])?))
        {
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
            system: transport::SYSTEM,
            cwd,
            mcp_servers: &[],
            timeout: Duration::from_secs(480),
            strip_markdown_json: true,
        },
        prompt,
        |_, _| {},
    )
    .await?;
    Ok(comp.text)
}
fn role_for_stage(label: &str) -> &'static str {
    match label {
        "write" => "writer",
        "review" => "factchecker",
        "research" | "peer" => "reporter",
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
    let key = digest(&format!("{}{}{}", c.model, label, prompt));
    let file = format!("var/jobs/{label}-{key}.json");
    if let Ok(raw) = fs::read_to_string(&file) {
        let t = serde_json::from_str(&raw)?;
        check(&t)?;
        return Ok(t);
    }
    info!("desk", "→ {label}");
    ops::event("stage", label)?;
    let role = role_for_stage(label);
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
    let p=stage(c,"plan",format!(r#"Ты главный редактор. Дата {date}. {ideas} Обязательные рубрики {slots}. В точности воспроизведи их в section по одной в указанном порядке, если список задан. {hints} Меняй ракурс по отношению к архиву. {POLICY} Письмо редактора — небольшое авторское наблюдение, связывающее сюжеты, без перечисления оглавления. Интересы: {}. {}. Составь связный выпуск из {} разных историй. Первая — главный очерк по нескольким работам, затем аналитика и короткие находки. Приоритет научным статьям. Группируй родственные исследования. Избегай повторов, продолжай отмеченные сюжеты с прежним thread. Не выдавай старое за новости. Верни {{"title":"название номера до 5 слов","letter":"короткое предисловие","stories":[{{"section":"точное имя рубрики","thread":"постоянное имя сюжета","angle":"вопрос и конфликт","ids":["точный id"]}}]}}. По 1–3 разных источника, не повторяй между статьями. Архив [дата,сюжет,название,лид,слежу,звезда,прочитано]: {}. Кандидаты [id,дата,название,фрагмент]: {}"#,c.interests,c.voice,c.articles,json!(history),json!(list)),|p:&Plan|{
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
#[derive(Serialize, Deserialize)]
struct Dossier {
    outline: String,
    counterargument: String,
    open_questions: Vec<String>,
    evidence: Vec<Evidence>,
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

fn verify(d: &Dossier, docs: &[Source]) -> Result<()> {
    check_quotes(&d.evidence, docs)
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
        let has_content = !b.text.trim().is_empty() || (b.kind == "table" && !b.rows.is_empty());
        ensure!(
            has_content && !b.refs.is_empty() && b.refs.iter().all(|i| (1..=n).contains(i)),
            "Каждый абзац должен иметь ссылки 1..{n}"
        )
    }
    Ok(())
}
#[derive(Serialize, Deserialize)]
struct Review {
    critique: String,
    approved: bool,
    story: Story,
}
async fn article(
    c: &Config,
    b: &Brief,
    docs: Vec<Source>,
    index: usize,
    date: &str,
) -> Result<Article> {
    let words = match index {
        _ if b.section == ideas::personal() => 1200,
        _ if b.section == ideas::discovery() => 850,
        _ if c.topics.iter().any(|t| t.name == b.section) => c.feature_words,
        0 => c.feature_words,
        1 => 800,
        3 => 400,
        _ => 600,
    };
    let brief = json!(b);
    let data = docs
        .iter()
        .map(|s| json!([s.id, s.title, cut(&s.text, 12000)]))
        .collect::<Vec<_>>();
    let mut d = research(c, &docs, &brief, words).await?;
    if (index == 0 || c.topics.iter().any(|t| t.name == b.section)) && c.deep {
        deepen(c, &mut d, &brief, &data).await?;
    }
    let register = match b.section.as_str() {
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
    };
    let dates = json!(docs.iter().map(|s| (&s.title, &s.date)).collect::<Vec<_>>());
    let style = voice::guide(&c.voice);
    let rules = format!(
        r#"{style}
{register} Даты публикации {dates}. Дата номера {date}. Задание: {brief}. Объём около {words} слов. Факты только из досье. Избегай одинаковых конструкций в начале абзацев. Не используй точку с запятой в прозе. Не называй сгенерированные фрагменты выходами. В каждом блоке refs — номера свидетельств evidence по порядку от 1, укажи все подтверждающие. Не пиши номера в тексте. Поддерживаются богатые журнальные блоки (поле kind): "prose" (обычный абзац), "info" / "warning" / "tldr" (врезка), "code" (реальный фрагмент кода/команды из досье + поле lang), "table" (таблица сравнения в поле rows: массив строк). Формат статьи {{"title":"заголовок","lead":"одно предложение до 25 слов, главное наблюдение простыми словами","blocks":[{{"kind":"prose","heading":"подзаголовок или пустая строка","text":"один абзац","refs":[1]}}]}}. Один подзаголовок на 3–5 абзацев, 1–2 врезки или таблица там, где это помогает читателю. Досье: {}"#,
        json!(d)
    );
    let check = |s: &Story| -> Result<()> {
        validate(s, d.evidence.len())?;
        if [ideas::personal(), ideas::discovery()].contains(&b.section) {
            let cited = s
                .blocks
                .iter()
                .flat_map(|block| &block.refs)
                .map(|id| &d.evidence[*id - 1].source)
                .collect::<HashSet<_>>();
            ensure!(
                cited.len() >= 2,
                "Используй подтверждения хотя бы из двух разных источников"
            );
        }
        Ok(())
    };
    let draft = stage(
        c,
        "write",
        format!("Ты автор {NAME}. Верни статью целиком. {rules}"),
        check,
    )
    .await?;
    let review=stage(c,"review",format!(r#"Ты независимый фактчекер и литературный редактор. Сверь каждую деталь и ссылку с цитатами и оригиналами, убери домыслы, повторы и штампы. Выполни литературную вычитку по памятке редакции. В critique назови конкретное слабое место и как изменил его. Сохрани авторский ритм. Исправь текст целиком. approved=true только если исправленный материал годится в печать. Верни {{"critique":"ошибки и правки","approved":true,"story":СТАТЬЯ}}. {rules} Оригиналы: {}. Черновик: {}"#,json!(data),json!(draft)),|r:&Review|check(&r.story)).await?;
    ensure!(
        review.approved,
        "Редактор отклонил материал: {}",
        review.critique
    );
    Ok(Article {
        id: digest(&format!("{date}{brief}")),
        section: b.section.clone(),
        thread: b.thread.clone(),
        story: review.story,
        evidence: d.evidence,
        sources: docs,
    })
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
#[derive(Serialize, Deserialize)]
struct Pick {
    line: usize,
    claim: String,
}
#[derive(Serialize, Deserialize)]
struct Research {
    outline: String,
    counterargument: String,
    open_questions: Vec<String>,
    evidence: Vec<Pick>,
}
fn passages(docs: &[Source]) -> Vec<(&str, String)> {
    let mut lines = Vec::new();
    for s in docs {
        for p in cut(&s.text, 12000).lines() {
            for sentence in p.split_inclusive(". ") {
                let quote = clean(sentence);
                if quote.chars().count() >= 16 {
                    lines.push((s.id.as_str(), quote))
                }
            }
        }
    }
    lines
}
async fn research(
    c: &Config,
    docs: &[Source],
    brief: &serde_json::Value,
    words: usize,
) -> Result<Dossier> {
    let lines = passages(docs);
    let data = lines
        .iter()
        .enumerate()
        .map(|(i, (id, q))| format!("{i}: {id} {q}"))
        .collect::<Vec<_>>()
        .join("\n");
    let r=stage(c,"research",format!(r#"Исследуй задание {brief} для статьи на {words} слов. Обсуди с позиций исследователя, скептика и практика. Предложи сюжетную дугу. Отделяй выводы авторов от фактов. Верни {{"outline":"план","counterargument":"сильное возражение","open_questions":["вопрос"],"evidence":[{{"line":0,"claim":"конкретный тезис {IN_LANGUAGE}, подкреплённый только этой строкой"}}]}}. По 3–5 свидетельств из каждого источника. line — номер строки перед двоеточием. Источники:\n{data}"#),|r:&Research|{
 let mut used=HashSet::new();
 for e in &r.evidence{ensure!(e.line<lines.len()&&used.insert(e.line),"Неверная или повторная строка {}",e.line)}
 for s in docs{ensure!(r.evidence.iter().any(|e|lines[e.line].0==s.id),"Нет строки из {}",s.id)}
 Ok(())}).await?;
    let dossier = Dossier {
        outline: r.outline,
        counterargument: r.counterargument,
        open_questions: r.open_questions,
        evidence: r
            .evidence
            .into_iter()
            .map(|e| Evidence {
                source: lines[e.line].0.into(),
                quote: lines[e.line].1.clone(),
                claim: e.claim,
            })
            .collect(),
    };
    verify(&dossier, docs)?;
    Ok(dossier)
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
#[derive(Deserialize, Serialize)]
struct Peer {
    objection: String,
    question: String,
    refs: Vec<usize>,
}
async fn deepen(
    c: &Config,
    d: &mut Dossier,
    brief: &serde_json::Value,
    data: &[serde_json::Value],
) -> Result<()> {
    let mut debate = Vec::new();
    for role in ["Специалист по методологии", "Практик из отрасли"]
    {
        let p:Peer=stage(c,"peer",format!(r#"{role}. Разбери выводы исследователя и возражения других участников. Найди ограничение или конфликт интерпретаций. Ссылайся только на номера evidence (от 1). JSON {{"objection":"аргумент","question":"проверяемый вопрос","refs":[1]}}. Тема {brief}. Досье {}. Участники {}. Источники {}"#,json!(d),json!(debate),json!(data)),|p:&Peer|{ensure!(!p.refs.is_empty()&&p.refs.iter().all(|n|(1..=d.evidence.len()).contains(n)),"Проверь номера свидетельств"); Ok(())}).await?;
        debate.push(p)
    }
    for p in debate {
        d.counterargument
            .push_str(&format!("\n{} {:?}", p.objection, p.refs));
        d.open_questions.push(p.question);
    }
    Ok(())
}
#[allow(dead_code)]
pub async fn special(topic: &str) -> Result<()> {
    let mut c = config()?;
    c.deep = true;
    #[derive(Serialize, Deserialize)]
    struct Queries {
        queries: Vec<String>,
    }
    let query:Queries=stage(&c,"questions",format!(r#"Разложи тему {topic} на два разных поисковых запроса для научной базы OpenAlex, каждый на английском до 6 слов. JSON {{"queries":["...", "..."]}}"#),|q:&Queries|{ensure!(q.queries.len()==2,"Нужны два запроса");Ok(())}).await?;
    let mut docs = Vec::new();
    for q in &query.queries {
        match search(q).await {
            Ok(v) => {
                for s in v
                    .into_iter()
                    .filter(|s| !docs.iter().any(|d: &Source| d.id == s.id))
                    .take(2)
                    .collect::<Vec<_>>()
                {
                    docs.push(s)
                }
            }
            Err(e) => warn!("desk", "{e}"),
        }
    }
    ensure!(docs.len() >= 2, "Нужно хотя бы две работы");
    let date = Local::now().date_naive().to_string();
    let b = Brief {
        section: profile::get().special_section,
        thread: topic.into(),
        angle: topic.into(),
        ids: docs.iter().map(|s| s.id.clone()).collect(),
    };
    let a = article(&c, &b, docs, 0, &date).await?;
    let i = Issue {
        date: date.clone(),
        title: topic.into(),
        letter: a.story.lead.clone(),
        articles: vec![a],
        ideas: Vec::new(),
    };
    let stem = format!("var/{date}-{}", digest(topic));
    atomic::write_json(std::path::Path::new(&format!("{stem}.json")), &i)?;
    reader::export_to(&i, &format!("{stem}.html"))?;
    info!("desk", "{stem}.html");
    Ok(())
}

// An editor can add a sourced investigation without rewriting existing articles.
pub async fn investigation(args: &[String]) -> Result<()> {
    ensure!(args.len() >= 3, "Нужны тема и как минимум два ID Пульса");
    let lock = fs::File::create("var/desk.lock")?;
    lock.try_lock()?;
    let (n, mut i) = archive()?.into_iter().next().context("Нет номера")?;
    let ids = &args[1..];
    let b = Brief {
        section: "Исследование".into(),
        thread: args[0].clone(),
        angle: args[0].clone(),
        ids: ids.to_vec(),
    };
    let key = digest(&format!("{}{}", i.date, json!(b)));
    if i.articles.iter().any(|a| a.id == key) {
        return Ok(());
    }
    let d = pulse::store()?;
    let mut docs = vec![];
    let mut used = HashSet::new();
    for id in ids {
        ensure!(used.insert(id), "Повтор источника");
        let x: pulse::Item =
            serde_json::from_str(&d.query_row("SELECT doc FROM wire WHERE id=?", [id], |r| {
                r.get::<_, String>(0)
            })?)?;
        let mut src = x.as_source();
        if src.url.starts_with("https://arxiv.org/abs/") {
            let html = src.url.replace("/abs/", "/html/");
            if let Ok(bytes) = load(&client()?, &html).await {
                let (_, full) = extract(&bytes);
                if full.len() > src.text.len() {
                    src.url = html;
                    src.text = full;
                }
            }
        }
        docs.push(src)
    }
    let a = article(&config()?, &b, docs, 0, &i.date).await?;
    let old = serde_json::to_string(&i)?;
    i.articles.push(a);
    audit(&i)?;
    let mut d = db()?;
    let tx = d.transaction()?;
    ensure!(
        tx.execute(
            "UPDATE issues SET doc=? WHERE num=? AND doc=?",
            params![serde_json::to_string(&i)?, n, old]
        )? == 1,
        "Номер изменён"
    );
    for a in &i.articles {
        tx.execute("DELETE FROM search WHERE id=?", [&a.id])?;
    }
    index_articles(&tx, &i)?;
    tx.commit()?;
    ops::export(&i)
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
    let b = Brief {
        section: profile::get().likes_section,
        thread: p.topic,
        angle: p.angle,
        ids: docs.iter().map(|s| s.id.clone()).collect(),
    };
    let a = article(c, &b, docs, 1, date).await?;
    for id in &p.liked {
        if !a
            .story
            .blocks
            .iter()
            .flat_map(|b| &b.refs)
            .any(|n| a.evidence[*n - 1].source == *id)
        {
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
        let mut d = Dossier {
            outline: String::new(),
            counterargument: String::new(),
            open_questions: vec![],
            evidence: vec![Evidence {
                source: "s".into(),
                claim: String::new(),
                quote: passages(&docs)[0].1.clone(),
            }],
        };
        assert!(verify(&d, &docs).is_ok());
        d.evidence[0].quote.push('!');
        assert!(verify(&d, &docs).is_err());
        d.evidence[0].source = "unknown".into();
        assert!(verify(&d, &docs).is_err());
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
