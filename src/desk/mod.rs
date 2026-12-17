//! Редакционный стол PORF: планёрка, выпуск номера, аудит доказательности и работа с источниками.

mod audit;
pub mod edition;
mod fetch;
pub mod ideas;
use crate::prelude::*;
use reqwest::{Client, Url};
use scraper::{Html, Selector};
use std::collections::{BTreeMap, HashSet};
use std::path::Path;

pub use audit::audit;
use audit::*;
use fetch::*;
pub(crate) use fetch::{canonical, clean, client, extract, load, load_conditional};
pub use fetch::{scout, search};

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
