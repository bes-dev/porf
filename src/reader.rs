mod desk_page;
mod front;
mod journal_page;
mod pulse_page;
use super::*;
use axum::{
    Router,
    extract::{Form, Path as Route, Query},
    http::StatusCode,
    response::{Html, IntoResponse, Response},
    routing::{get, post},
};
use rusqlite::OptionalExtension;
use std::{collections::HashSet, fmt::Write};
const CSS: &str = include_str!("../web/style.css");
const JS: &str = include_str!("../web/reader.js");
fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}
fn day(s: &str) -> String {
    let months = [
        "января",
        "февраля",
        "марта",
        "апреля",
        "мая",
        "июня",
        "июля",
        "августа",
        "сентября",
        "октября",
        "ноября",
        "декабря",
    ];
    match chrono::NaiveDate::parse_from_str(s, "%F") {
        Ok(d) => format!("{} {} {}", d.day(), months[d.month0() as usize], d.year()),
        Err(_) => esc(s),
    }
}
fn minutes(a: &Article) -> usize {
    a.story
        .blocks
        .iter()
        .map(|b| b.text.split_whitespace().count())
        .sum::<usize>()
        .div_ceil(185)
        .max(1)
}
fn art(index: usize, id: &str) -> String {
    let seed = usize::from_str_radix(&id[..4], 16).unwrap_or_default();
    let (bg, ink, sun) = [
        ("#a79aff", "#171544", "#ff6239"),
        ("#ffa36a", "#63163d", "#ffe391"),
        ("#78d4ce", "#072c55", "#e8fc9b"),
        ("#ffc4d8", "#571637", "#ff5736"),
    ][index % 4];
    let mut svg = format!(
        r#"<svg class="art" viewBox="0 0 760 510" aria-hidden="true" preserveAspectRatio="xMidYMid slice"><rect width="760" height="510" fill="{bg}"/><circle cx="{}" cy="148" r="115" fill="{sun}"/><g stroke="{ink}" stroke-width="2.4" fill="none">"#,
        470 + seed % 125
    );
    for i in 0..86 {
        let t = i as f64 / 85.;
        let a = (t * std::f64::consts::PI).sin();
        match index % 3 {
            0 => {
                let y = 162. + t * 226.;
                let x = 380. + 45. * a;
                write!(
                    svg,
                    r#"<path d="M-20 {} C140 {} 210 {} {x} {} C540 {} 645 {} 800 {}"/>"#,
                    y + 70.,
                    y + 18. - 170. * a,
                    y - 137. + 110. * a,
                    y + 80. - 72. * a,
                    y - 200. - 100. * a,
                    y + 155. - 235. * a,
                    y - 40.
                )
                .unwrap()
            }
            1 => write!(
                svg,
                r#"<ellipse cx="{}" cy="255" rx="245" ry="{}" transform="rotate({} 380 255)"/>"#,
                295. + 160. * t,
                125. * a + 18.,
                135. * t
            )
            .unwrap(),
            _ => write!(
                svg,
                r#"<ellipse cx="380" cy="255" rx="{}" ry="{}" transform="rotate({} 380 255)"/>"#,
                215. + 64. * a,
                65. + 12. * a,
                t * 180.
            )
            .unwrap(),
        }
    }
    svg.push_str("</g></svg>");
    svg
}
fn shell(title: &str, body: String) -> Html<String> {
    Html(relabel(format!(
        r#"<!doctype html><html lang="{LANG}"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><link rel="alternate" type="application/rss+xml" href="/feed.xml"><link rel="alternate" type="application/rss+xml" href="/podcast.xml" title="{NAME} Podcast"><title>{} · {NAME}</title><script>try{{const t=localStorage.getItem('porf-theme');if(t)document.documentElement.dataset.theme=t}}catch{{}}</script><style>{CSS}</style><body id="top"><header class="site-header"><div class="header-inner"><a class="brand-lockup" href="/" title="На главную"><span class="brand">{NAME}</span><span class="brand-sub">{TAGLINE_LINES}</span></a><nav class="main-nav" aria-label="Разделы"><a href="/archive">Выпуски</a><a href="/essays">Эссеисты</a><a href="/pulse">Пульс</a><a href="/saved">Полка</a></nav><div class="header-tools"><form class="header-search" action="/search"><input type="search" name="q" placeholder="Поиск   /" aria-label="Поиск"></form><button id="theme-toggle" type="button" title="Светлая / Сепия / Тёмная" aria-label="Переключить тему">◐</button><a class="cab-link" href="/desk">Кабинет</a></div></div></header><main>{body}</main><footer class="site-footer"><div class="footer-inner"><div class="footer-brand"><b>{NAME}</b><span>{TAGLINE}</span></div><nav class="footer-nav"><a href="/pulse">Пульс</a><a href="/porfiry">Записная книжка</a><a href="/feed.xml">RSS</a><a href="/podcast.xml">Подкаст</a><a href="/desk">Кабинет редакции</a></nav></div></footer><script>{JS}</script></body></html>"#,
        esc(title)
    )))
}
/// Подписи издания из `[publication.labels]`: заменяются целые текстовые узлы и значения
/// атрибутов, слова внутри текста не трогаются.
fn relabel(mut html: String) -> String {
    for (from, to) in profile::get().labels {
        let (from, to) = (esc(&from), esc(&to));
        html = html
            .replace(&format!(">{from}<"), &format!(">{to}<"))
            .replace(&format!("\"{from}\""), &format!("\"{to}\""));
    }
    html
}
#[derive(Default)]
struct Marks {
    star: bool,
    done: bool,
    progress: u8,
    follow: bool,
}
fn marks(d: &Connection, id: &str) -> Result<Marks> {
    Ok(d.query_row(
        "SELECT star,done,progress,follow FROM marks WHERE id=?",
        [id],
        |r| {
            Ok(Marks {
                star: r.get(0)?,
                done: r.get(1)?,
                progress: r.get(2)?,
                follow: r.get(3)?,
            })
        },
    )
    .optional()?
    .unwrap_or_default())
}
fn card(d: &Connection, a: &Article, j: usize, hero: bool) -> Result<String> {
    let m = marks(d, &a.id)?;
    let status = if m.done {
        " · Прочитано".into()
    } else if m.progress > 0 {
        format!(" · {}%", m.progress)
    } else {
        String::new()
    };
    Ok(format!(
        r#"<a class="card {}" href="/read/{}">{}<div><label>{}{} &nbsp; / &nbsp; {} мин{}</label><h2>{}</h2><p>{}</p><strong>{} &nbsp; ↗</strong></div></a>"#,
        if hero { "hero" } else { "" },
        a.id,
        art(j, &a.id),
        if m.star { "★ " } else { "" },
        esc(&a.section),
        minutes(a),
        status,
        esc(&a.story.title),
        esc(&a.story.lead),
        if m.progress > 0 && !m.done {
            "Продолжить"
        } else {
            "Читать"
        }
    ))
}
fn number(n: i64, i: &Issue) -> Result<String> {
    let extra = if let Some(w) = pulse::weekly(n)? {
        let notes: usize = w
            .sections
            .iter()
            .flat_map(|x| &x.digest.notes)
            .map(|a| a.text.split_whitespace().count())
            .sum();
        let translations: usize = w
            .essays
            .iter()
            .filter_map(|(id, _, _)| essays::get(id).ok())
            .map(|p| p.translation.split_whitespace().count())
            .sum();
        let col = voice::letters()?
            .iter()
            .find(|(num, _)| *num == n)
            .map(|(_, l)| l.paragraphs.join(" ").split_whitespace().count())
            .unwrap_or_default();
        (notes + translations + col).div_ceil(185)
    } else {
        0
    };
    Ok(format!(
        r#"<div class="line"><label>Выпуск № {n:03} &nbsp; / &nbsp; {}</label><label>{} мин чтения</label></div>"#,
        day(&i.date),
        extra + i.articles.iter().map(minutes).sum::<usize>()
    ))
}
fn sections(names: impl IntoIterator<Item = String>) -> String {
    let mut s = String::from("<div class=sections>");
    for name in names {
        let q =
            reqwest::Url::parse_with_params("https://localhost/", [("q", name.as_str())]).unwrap();
        write!(
            s,
            r#"<a href="/section?{}">{}</a>"#,
            esc(q.query().unwrap_or_default()),
            esc(&name)
        )
        .unwrap();
    }
    s.push_str("</div>");
    s
}
fn issue_page(n: i64) -> Result<Html<String>> {
    let d = db()?;
    let Some((num, i)) = archive()?.into_iter().find(|(k, _)| *k == n) else {
        return Ok(shell("Редакция","<h1>Готовим номер</h1><p>Запустите <code>porf issue</code> в каталоге журнала и обновите страницу.</p>".into()));
    };
    let mut s = format!(
        r#"<div class="line"><a class="back" href="/">← Главная</a><a class="back" href="/issue/{num}/epub">Скачать EPUB ↓</a></div>{}"#,
        number(num, &i)?
    );
    s.push_str(&sections(i.articles.iter().map(|a| a.section.clone())));
    let week = pulse::weekly(num)?;
    if let Some(w) = &week {
        write!(
            s,
            r#"<div class="toc-week"><label>Материалов в номере · {}</label>"#,
            i.articles.len()
                + w.essays.len()
                + w.sections
                    .iter()
                    .map(|x| x.digest.notes.len())
                    .sum::<usize>()
                + usize::from(voice::letters()?.iter().any(|(id, _)| *id == num))
        )?;
        for (idx, sec) in w.sections.iter().enumerate() {
            write!(
                s,
                r##"<a href="#week-{idx}">{} · {}</a>"##,
                esc(&sec.digest.title),
                sec.digest.notes.len()
            )?;
        }
        if !w.essays.is_empty() {
            s.push_str(r##"<a href="#translations">Переводы</a>"##)
        }
        if voice::letters()?.iter().any(|(id, _)| *id == num) {
            s.push_str(r##"<a href="#after">Колонка</a>"##)
        }
        s.push_str("</div>");
    }
    s.push_str(&card(&d, &i.articles[0], 0, true)?);
    write!(
        s,
        r#"<section class="letter"><div><label>От редактора</label><h3>{}</h3></div><p>{}<a class="signature" href="/porfiry#column-{num}">Записная книжка {PERSONA_OF} ↗</a></p></section><div class="grid">"#,
        esc(&i.title),
        esc(&i.letter)
    )?;
    for (j, a) in i.articles.iter().enumerate().skip(1) {
        s.push_str(&card(&d, a, j, false)?)
    }
    s.push_str("</div>");
    if let Some(w) = week {
        pulse_page::week(&mut s, num, &w, false)?
    }
    Ok(shell(&i.title, s))
}
fn listing(mode: &str, q: &str) -> Result<Html<String>> {
    let d = db()?;
    let mut s = format!(
        "<h1>{}</h1>",
        if mode == "Архив" {
            "Архив выпусков".to_owned()
        } else {
            esc(mode)
        }
    );
    if mode == "Рубрика" {
        s = format!("<h1>{}</h1>", esc(q));
    }
    if mode == "Архив" || mode == "Рубрика" {
        let mut names = config()?.sections;
        for (_, i) in archive()? {
            for a in i.articles {
                if !names.contains(&a.section) {
                    names.push(a.section);
                }
            }
        }
        s.push_str(&sections(names));
    }
    let mut found = false;
    let mut hits = HashSet::new();
    if mode == "Поиск" {
        write!(s, "<p>{}</p>", esc(q))?;
        let terms = q
            .split_whitespace()
            .take(12)
            .map(|w| format!("\"{}\"*", w.replace('"', "\"\"")))
            .collect::<Vec<_>>()
            .join(" ");
        if !terms.is_empty() {
            let mut stmt = d.prepare("SELECT id FROM search WHERE search MATCH ?")?;
            for id in stmt.query_map([terms], |r| r.get::<_, String>(0))? {
                hits.insert(id?);
            }
        }
    }
    let words = q
        .split_whitespace()
        .map(str::to_lowercase)
        .collect::<Vec<_>>();
    for (n, i) in archive()? {
        if mode == "Архив" {
            found = true;
            write!(
                s,
                "<a class=issue href=/issue/{n}>{}<h2>{} ↗</h2><p>{}</p></a>",
                number(n, &i)?,
                esc(&i.title),
                esc(&i.letter)
            )?;
            continue;
        }
        for (j, a) in i.articles.iter().enumerate() {
            let m = marks(&d, &a.id)?;
            let saved = m.star
                || m.follow
                || d.query_row(
                    "SELECT EXISTS(SELECT 1 FROM notes WHERE id=?)",
                    [&a.id],
                    |r| r.get::<_, bool>(0),
                )?;
            let matches = match mode {
                "Поиск" => {
                    hits.contains(&a.id)
                        || (!words.is_empty()
                            && words
                                .iter()
                                .all(|word| a.section.to_lowercase().contains(word)))
                }
                "Рубрика" => a.section == q,
                _ => saved,
            };
            if matches {
                s.push_str(&card(&d, a, j, false)?);
                found = true;
            }
        }
    }
    if mode == "Поиск" {
        found |= front::find_more(q, &mut s)?;
    }
    if mode == "Рубрика" {
        found |= front::section_essays(q, &mut s)?;
    }
    if mode == "Моя полка" {
        found |= front::saved_wire(&d, &mut s)?;
    }
    if !found {
        s.push_str(if mode == "Моя полка" {
            "Здесь появятся статьи с закладками, подписками и заметками."
        } else {
            "Пока ничего нет."
        })
    }
    Ok(shell(mode, s))
}
fn prose(a: &Article) -> String {
    let mut s = String::new();
    for b in &a.story.blocks {
        if !b.heading.is_empty() {
            write!(s, "<h3>{}</h3>", esc(&b.heading)).unwrap()
        }
        let mut refs_html = String::new();
        for n in &b.refs {
            write!(
                refs_html,
                r##" <a class="ref" href="#e{}-{n}">{n}</a>"##,
                a.id
            )
            .unwrap();
        }
        match b.kind.as_str() {
            "info" | "warning" | "tldr" => {
                let label = match b.kind.as_str() {
                    "warning" => "WARNING",
                    "tldr" => "TL;DR",
                    _ => "INFO",
                };
                write!(
                    s,
                    r#"<aside class="box {}"><label>{label}</label><p>{}{refs_html}</p></aside>"#,
                    esc(&b.kind),
                    esc(&b.text)
                )
                .unwrap();
            }
            "code" => {
                let lang = if b.lang.is_empty() { "code" } else { &b.lang };
                write!(
                    s,
                    r#"<div class="codeblock"><div class="codehead"><label>{}</label><span>{refs_html}</span></div><pre><code>{}</code></pre></div>"#,
                    esc(lang),
                    esc(&b.text)
                )
                .unwrap();
            }
            "table" if !b.rows.is_empty() => {
                s.push_str(r#"<div class="tablewrap"><table class="datatable">"#);
                for (ri, row) in b.rows.iter().enumerate() {
                    s.push_str("<tr>");
                    let tag = if ri == 0 { "th" } else { "td" };
                    for cell in row {
                        write!(s, "<{tag}>{}</{tag}>", esc(cell)).unwrap();
                    }
                    s.push_str("</tr>");
                }
                write!(
                    s,
                    "</table><div class=\"tablerefs\">{refs_html}</div></div>"
                )
                .unwrap();
            }
            _ => {
                write!(s, "<p>{}{refs_html}</p>", esc(&b.text)).unwrap();
            }
        }
    }
    s.push_str("<h3 id=sources>Источники и свидетельства</h3>");
    for (j, e) in a.evidence.iter().enumerate() {
        let Some(src) = a.sources.iter().find(|x| x.id == e.source) else {
            continue;
        };
        write!(s,r#"<details id="e{}-{}"><summary>{} · {}</summary><blockquote>{}</blockquote><a href="{}" target="_blank" rel="noreferrer">{} ↗</a></details>"#,a.id,j+1,j+1,esc(&e.claim),esc(&e.quote),esc(&src.url),esc(&src.title)).unwrap();
    }
    s
}
fn heading(a: &Article) -> String {
    format!(
        "<label>{} &nbsp; / &nbsp; {} мин &nbsp; / &nbsp; источников {}</label><h1>{}</h1><p class=lead>{}</p>",
        esc(&a.section),
        minutes(a),
        a.sources.len(),
        esc(&a.story.title),
        esc(&a.story.lead)
    )
}
pub fn export(i: &Issue) -> Result<()> {
    export_to(i, &format!("var/{}.html", i.date))
}
pub fn export_to(i: &Issue, path: &str) -> Result<()> {
    let mut html = format!(
        "<!doctype html><html lang=ru><meta charset=utf-8><meta name=viewport content='width=device-width, initial-scale=1'><title>{}</title><style>{CSS}</style><main><h1>{NAME} · {}</h1><p>{}</p>",
        esc(&i.title),
        esc(&i.title),
        esc(&i.letter)
    );
    html.push_str("<ol class=toc>");
    for (j, a) in i.articles.iter().enumerate() {
        write!(
            html,
            r##"<li><a href="#article-{j}">{} · {}</a></li>"##,
            esc(&a.section),
            esc(&a.story.title)
        )?;
    }
    html.push_str("</ol>");
    for (j, a) in i.articles.iter().enumerate() {
        write!(
            html,
            "<article id=article-{j}>{}{}{}</article>",
            heading(a),
            art(j, &a.id),
            prose(a)
        )?;
    }
    if let Some((n, _)) = archive()?
        .into_iter()
        .find(|(_, published)| published.date == i.date && published.title == i.title)
        && let Some(w) = pulse::weekly(n)?
    {
        pulse_page::week(&mut html, n, &w, true)?;
    }
    atomic::write(
        std::path::Path::new(path),
        format!("{html}</main></html>").as_bytes(),
        atomic::Options::default(),
    )?;
    Ok(())
}
fn reading(id: &str) -> Result<Html<String>> {
    let d = db()?;
    let all = archive()?;
    for (n, i) in &all {
        let Some((j, a)) = i.articles.iter().enumerate().find(|(_, a)| a.id == id) else {
            continue;
        };
        let m = marks(&d, id)?;
        let mut s = format!(
            r##"<a class="back" href="/issue/{n}">← Номер {n:03} &nbsp; / &nbsp; {}</a><article data-id="{id}" data-progress="{}">{}<div class="actions">"##,
            esc(&i.title),
            m.progress,
            heading(a)
        );
        for (op, on, title, active) in [
            ("star", m.star, "☆ Сохранить", "★ На полке"),
            ("done", m.done, "Отметить прочитанным", "✓ Прочитано"),
            ("follow", m.follow, "+ Следить", "✓ Слежу"),
        ] {
            write!(
                s,
                r#"<button data-op="{op}" aria-pressed="{on}" data-on="{active}" data-off="{title}">{}</button>"#,
                if on { active } else { title }
            )?;
        }
        write!(
            s,
            r##"<button data-op="exemplar" aria-pressed="false" data-on="✓ В эталонах стиля" data-off="✦ В эталоны стиля">✦ В эталоны стиля</button><a href="#notes">Заметки ↓</a></div>{}{}</article><section id="notes"><h3>На полях</h3>"##,
            art(j, id),
            prose(a)
        )?;
        let mut q = d.prepare("SELECT n,quote,note,answer FROM notes WHERE id=? ORDER BY n")?;
        let mut rows = q.query([id])?;
        while let Some(r) = rows.next()? {
            write!(
                s,
                r#"<div class=note><blockquote>{}</blockquote><b>{}</b><p>{}</p><button data-remove="{}">Удалить</button></div>"#,
                esc(&r.get::<_, String>(1)?),
                esc(&r.get::<_, String>(2)?),
                esc(&r.get::<_, String>(3)?),
                r.get::<_, i64>(0)?
            )?;
        }
        s.push_str(r#"<form id="note"><textarea name="quote" placeholder="Выделите фрагмент статьи или вставьте цитату" maxlength="4000"></textarea><textarea name="note" placeholder="Ваша заметка, вопрос по статье или замечание по стилю" required maxlength="2000"></textarea><button value="note">Сохранить</button> <button value="ask">Спросить редакцию ↗</button> <button value="anti">⚑ Урок по стилю</button><output></output></form></section><button id="clip" hidden>На поля ↘</button>"#);
        for (_, other) in &all {
            for o in &other.articles {
                if o.id != id && o.thread == a.thread {
                    write!(
                        s,
                        "<p>По теме · <a href=/read/{}>{}</a></p>",
                        o.id,
                        esc(&o.story.title)
                    )?
                }
            }
        }
        if let Some(next) = i.articles.get(j + 1) {
            write!(
                s,
                "<h3>Далее в номере</h3>{}",
                card(&d, next, j + 1, false)?
            )?;
        }
        s.push_str(&front::related(
            id,
            Some(&a.section),
            i.articles.get(j + 1).map(|a| a.id.as_str()),
            &format!("{} {} {}", a.section, a.story.title, a.story.lead),
        )?);
        return Ok(shell(&a.story.title, s));
    }
    bail!("Статья не найдена")
}
#[derive(Deserialize, Default)]
#[serde(default)]
struct Action {
    op: String,
    quote: String,
    note: String,
    value: i64,
}
async fn change(id: String, a: Action) -> Result<String> {
    let item = archive()?
        .into_iter()
        .flat_map(|(_, i)| i.articles)
        .find(|s| s.id == id)
        .context("Статья не найдена")?;
    let d = db()?;
    match a.op.as_str() {
        "star" | "done" | "follow" | "progress" => {
            let field = a.op;
            let val = if field == "progress" {
                a.value.clamp(0, 100)
            } else {
                a.value.clamp(0, 1)
            };
            d.execute(&format!("INSERT INTO marks(id,{field}) VALUES(?1,?2) ON CONFLICT(id) DO UPDATE SET {field}=?2"),params![id,val])?;
        }
        "exemplar" => {
            let excerpt = if !a.quote.trim().is_empty() {
                a.quote
            } else {
                item.story
                    .blocks
                    .iter()
                    .filter(|b| b.kind.is_empty() || b.kind == "prose")
                    .take(2)
                    .map(|b| b.text.as_str())
                    .collect::<Vec<_>>()
                    .join("\n\n")
            };
            memory::save_feedback(&id, "exemplar", &excerpt, "Одобрено как эталон стиля")?;
        }
        "anti" => {
            ensure!(!a.note.trim().is_empty(), "Опишите замечание по стилю");
            memory::save_feedback(&id, "anti", &a.quote, &a.note)?;
        }
        "remove" => {
            d.execute("DELETE FROM notes WHERE n=? AND id=?", params![a.value, id])?;
        }
        "note" | "ask" => {
            ensure!(
                a.quote.chars().count() <= 4000
                    && a.note.chars().count() <= 2000
                    && !a.note.trim().is_empty(),
                "Проверьте длину заметки"
            );
            let answer = if a.op == "ask" {
                let response=desk::model(&config()?,&format!(r#"Ответь на вопрос по статье по-русски только из переданных данных. Отметь недостаток данных. JSON {{"answer":"ответ"}}. {}"#,json!({"story":item.story,"evidence":item.evidence,"quote":a.quote,"question":a.note}))).await?;
                serde_json::from_str::<serde_json::Value>(&response)?["answer"]
                    .as_str()
                    .context("Нет ответа")?
                    .to_owned()
            } else {
                String::new()
            };
            d.execute(
                "INSERT INTO notes(id,quote,note,answer) VALUES(?,?,?,?)",
                params![id, a.quote, a.note, answer],
            )?;
        }
        _ => bail!("Неизвестная команда"),
    }
    Ok("OK".into())
}
fn render(page: Result<Html<String>>) -> Response {
    match page {
        Ok(h) => h.into_response(),
        Err(e) => {
            warn!("web", "{e}");
            (StatusCode::NOT_FOUND, "Страница недоступна").into_response()
        }
    }
}
#[derive(Deserialize)]
struct Search {
    q: String,
}
async fn update(Route(id): Route<String>, Form(a): Form<Action>) -> Response {
    match change(id, a).await {
        Ok(s) => s.into_response(),
        Err(e) => {
            warn!("web", "{e:#}");
            (
                StatusCode::BAD_REQUEST,
                "Не удалось сохранить. Проверьте журнал редакции.",
            )
                .into_response()
        }
    }
}

async fn access_guard(req: axum::extract::Request, next: axum::middleware::Next) -> Response {
    let srv = config().map(|c| c.server).unwrap_or_default();
    let mut set_cookie = false;
    if srv.token.trim().is_empty() {
        let host = req.headers().get("host").and_then(|v| v.to_str().ok());
        let origin = req.headers().get("origin").and_then(|v| v.to_str().ok());
        let expected_origin = format!("http://{}", srv.bind);
        if host != Some(srv.bind.as_str())
            || (req.method() == "POST" && origin != Some(expected_origin.as_str()))
        {
            return StatusCode::FORBIDDEN.into_response();
        }
    } else {
        let tok = srv.token.trim();
        let bearer_ok = req
            .headers()
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "))
            .is_some_and(|v| v == tok);
        let cookie_ok = req
            .headers()
            .get("cookie")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|c| {
                c.split(';')
                    .any(|kv| kv.trim() == format!("porf_token={tok}"))
            });
        let query_ok = req
            .uri()
            .query()
            .is_some_and(|q| q.split('&').any(|kv| kv == format!("token={tok}")));
        if !(bearer_ok || cookie_ok || query_ok) {
            return (
                StatusCode::UNAUTHORIZED,
                "Требуется токен доступа (?token=... или Authorization: Bearer ...)",
            )
                .into_response();
        }
        if query_ok && !cookie_ok {
            set_cookie = true;
        }
    }
    let action = (req.method() == "POST" && !req.uri().path().starts_with("/action/"))
        .then(|| req.uri().path().to_owned());
    let mut res = next.run(req).await;
    if let Some(path) = action {
        info!("web", "POST {path} → {}", res.status().as_u16());
    }
    if set_cookie {
        let cookie = format!(
            "porf_token={}; Path=/; HttpOnly; SameSite=Lax",
            srv.token.trim()
        );
        if let Ok(val) = cookie.parse() {
            res.headers_mut().insert("set-cookie", val);
        }
    }
    let csp = "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'; form-action 'self'; base-uri 'none'";
    res.headers_mut()
        .insert("content-security-policy", csp.parse().unwrap());
    res.headers_mut()
        .insert("cache-control", "no-store".parse().unwrap());
    res
}
pub async fn serve(scheduled: bool) -> Result<()> {
    let addr = config()
        .map(|c| c.server.bind)
        .unwrap_or_else(|_| "127.0.0.1:47853".into());
    let app = Router::new()
        .route(
            "/desk",
            get(move || async move { render(desk_page::page(scheduled)) }),
        )
        .route("/desk/agents", post(desk_page::save_agents))
        .route("/desk/sources", post(desk_page::save_sources))
        .route("/desk/ping", post(desk_page::ping_agent))
        .route("/desk/style-files", post(desk_page::save_style_files))
        .route(
            "/desk/feedback/delete/{id}",
            post(desk_page::delete_feedback),
        )
        .route("/events", get(live_events))
        .route("/investigate", post(order_investigation))
        .route("/stream/post", post(stream_post))
        .route("/stream/investigate/{id}", post(stream_investigate))
        .route("/stream/save/{id}", post(stream_save))
        .route("/stream/delete/{id}", post(stream_delete))
        .route("/stream/check", get(stream_check))
        .route("/porfiry", get(|| async { render(notebook()) }))
        .route("/pulse", get(|| async { render(pulse_page::page()) }))
        .route("/pulse/like/{id}", post(pulse_page::heart_update))
        .route("/pulse/refresh", post(pulse_page::refresh))
        .route(
            "/pulse/check",
            get(|| async { axum::Json(pulse::scan().ok().flatten().map(|x| x.0)) }),
        )
        .route("/health", get(health))
        .route(
            "/api/pulse",
            get(|| async {
                match pulse_page::api() {
                    Ok(v) => axum::Json(v).into_response(),
                    Err(e) => (StatusCode::SERVICE_UNAVAILABLE, e.to_string()).into_response(),
                }
            }),
        )
        .route("/feed.xml", get(feed))
        .route("/podcast.xml", get(podcast_feed))
        .route("/audio/{name}", get(serve_audio))
        .route("/control/{action}", post(control))
        .route("/settings", post(preferences))
        .route("/build", post(build))
        .route("/", get(|| async { render(front::home()) }))
        .route(
            "/issue/{n}",
            get(|Route(n): Route<i64>| async move { render(issue_page(n)) }),
        )
        .route("/issue/{n}/epub", get(download_epub))
        .route(
            "/read/{id}",
            get(|Route(id): Route<String>| async move { render(reading(&id)) }),
        )
        .route(
            "/section",
            get(|Query(s): Query<Search>| async move { render(listing("Рубрика", &s.q)) }),
        )
        .route(
            "/essays",
            get(|Query(filter): Query<Filter>| async move { render(essays_page(filter)) }),
        )
        .route(
            "/essay/{id}",
            get(|Route(id): Route<String>| async move { render(essay_page(&id)) }),
        )
        .route("/translate/{id}", post(translate_post))
        .route("/refresh-essays", post(refresh_posts))
        .route("/archive", get(|| async { render(listing("Архив", "")) }))
        .route("/saved", get(|| async { render(listing("Моя полка", "")) }))
        .route(
            "/search",
            get(|Query(s): Query<Search>| async move { render(listing("Поиск", &s.q)) }),
        )
        .route("/action/{id}", post(update))
        .route("/journal", get(|| async { render(journal_page::page()) }))
        .route(
            "/journal/panels",
            get(|| async { render(journal_page::panels().map(Html)) }),
        )
        .route(
            "/journal/rows",
            get(|Query(f): Query<journal::Filter>| async move {
                render(journal_page::rows(&f).map(Html))
            }),
        )
        .route(
            "/journal/{id}",
            get(|Route(id): Route<i64>| async move { render(journal_page::detail(id).map(Html)) }),
        )
        .route("/control/run/{job}", post(run_job))
        .route("/channels", post(channel_action))
        .route("/desk/config", post(desk_page::save_config))
        .layer(axum::middleware::from_fn(access_guard));
    let socket = tokio::net::TcpListener::bind(&addr).await?;
    if scheduled {
        config()?;
        tokio::spawn(ops::schedule());
    }
    info!("web", "http://{addr}");
    axum::serve(socket, app).await?;
    Ok(())
}

fn ideas_panel() -> Result<String> {
    let mut out = String::new();
    let Some((n, i)) = archive()?.into_iter().find(|(_, i)| !i.ideas.is_empty()) else {
        return Ok(out);
    };
    write!(
        out,
        r#"<section id="ideas"><h3>Как {PERSONA} выбирал темы</h3><p>Планёрка № {n:03} · 20 идей. Доли показывают, сколько вопросов редакция рассмотрела в каждой группе.</p>"#
    )?;
    let labels = [
        "Постоянные интересы",
        "Тренды недели",
        &desk::ideas::personal(),
        &desk::ideas::discovery(),
    ];
    for (name, group) in labels.iter().zip(i.ideas) {
        write!(
            out,
            r#"<details><summary>{name} · {}% · {}</summary><ol>"#,
            group.len() * 5,
            group.len()
        )?;
        for (question, why) in group {
            write!(out, "<li><b>{}</b><p>{}</p>", esc(&question), esc(&why))?;
            if let Some(article) = i
                .articles
                .iter()
                .find(|a| a.thread == question && a.section == *name)
            {
                write!(
                    out,
                    "<a href=/read/{}>В номере · {} ↗</a>",
                    article.id,
                    esc(&article.story.title)
                )?;
            }
            out.push_str("</li>");
        }
        out.push_str("</ol></details>");
    }
    out.push_str("</section>");
    Ok(out)
}
async fn preferences(Form(p): Form<Preferences>) -> Response {
    if p.interests.trim().is_empty() || p.voice.trim().is_empty() || p.searches.lines().count() > 10
    {
        return (
            StatusCode::BAD_REQUEST,
            "Заполните темы и стиль, оставьте не более 10 запросов",
        )
            .into_response();
    }
    match atomic::write_json(std::path::Path::new("var/preferences.json"), &p) {
        Ok(()) => "Сохранено для следующих выпусков".into_response(),
        Err(_) => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}
async fn build() -> Response {
    match tokio::spawn(desk::issue()).await {
        Ok(Ok(())) => "Готово".into_response(),
        Ok(Err(e)) => {
            warn!("web", "{e:#}");
            (
                StatusCode::CONFLICT,
                format!("Не удалось собрать выпуск. {e}"),
            )
                .into_response()
        }
        Err(_) => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct Filter {
    author: String,
    ready: bool,
}
fn essays_page(filter: Filter) -> Result<Html<String>> {
    let c = config()?;
    let mut s = String::from(
        r#"<div class="essayhead"><h1>Эссеисты</h1><button data-post="/refresh-essays">Обновить ленты</button></div><output role="status"></output><div class="sections"><a href="/essays">Все авторы</a><a href="/essays?ready=true">Уже переведены</a>"#,
    );
    for name in c.authors.keys() {
        let u = reqwest::Url::parse_with_params("https://localhost/", [("author", name)])?;
        write!(
            s,
            r#"<a aria-current="{}" href="/essays?{}">{}</a>"#,
            filter.author == *name,
            esc(u.query().unwrap_or_default()),
            esc(name)
        )?;
    }
    s.push_str("</div>");
    let mut count = 0;
    for p in essays::list()? {
        if !c.authors.contains_key(&p.author)
            || !filter.author.is_empty() && filter.author != p.author
            || filter.ready && p.translation.is_empty()
        {
            continue;
        }
        count += 1;
        let status = if p.translation.is_empty() {
            "Перевод по запросу"
        } else {
            "Читать по-русски"
        };
        let title = if p.russian.is_empty() {
            &p.title
        } else {
            &p.russian
        };
        write!(
            s,
            r#"<a class="post" href="/essay/{}"><div><strong>{}</strong><time>{}</time></div><div><h2>{}</h2><p>{}</p><label>{status} ↗</label></div></a>"#,
            p.id,
            esc(&p.author),
            day(&p.date),
            esc(title),
            esc(&p.intro)
        )?;
    }
    if count == 0 {
        s.push_str("<p>Здесь пока нет публикаций. Попробуйте обновить ленты или выбрать другого автора.</p>")
    }
    Ok(shell("Эссеисты", s))
}
fn render_post(text: &str) -> String {
    let mut s = String::new();
    for b in text.split("\n\n") {
        if let Some(h) = b.strip_prefix("## ") {
            write!(s, "<h3>{}</h3>", esc(h)).unwrap()
        } else if b.starts_with("```") {
            write!(s, "<pre>{}</pre>", esc(b.trim_matches('`'))).unwrap()
        } else {
            write!(s, "<p>{}</p>", esc(b)).unwrap()
        }
    }
    s
}
fn essay_page(id: &str) -> Result<Html<String>> {
    let p = essays::get(id)?;
    let title = if p.russian.is_empty() {
        &p.title
    } else {
        &p.russian
    };
    let mut s = format!(
        r#"<a class="back" href="/essays">← Эссеисты</a><article class="essay"><label>{} &nbsp; / &nbsp; {}</label><h1>{}</h1><p class="lead">{}</p><div class="actions">"#,
        esc(&p.author),
        day(&p.date),
        esc(title),
        esc(&p.title)
    );
    let ready = !p.translation.is_empty();
    if ready {
        s.push_str(r#"<button data-lang="ru" aria-pressed="true">Перевод</button><button data-lang="en" aria-pressed="false">Оригинал</button>"#)
    } else {
        write!(
            s,
            r#"<button data-post="/translate/{id}">Перевести на русский</button>"#
        )?
    }
    write!(
        s,
        r#"<a href="{}" target="_blank" rel="noreferrer">Сайт автора ↗</a></div><output role="status"></output>"#,
        esc(&p.url)
    )?;
    if ready {
        write!(
            s,
            r#"<div id="ru" lang="ru"><small>Машинный перевод {NAME} по тексту публикации</small>{}</div>"#,
            render_post(&p.translation)
        )?
    } else {
        s.push_str("<small>Перевод использует лимит подписки и сохранится в библиотеке.</small>")
    }
    write!(
        s,
        r#"<div id="en" lang="en" {}>{}</div></article>"#,
        if ready { "hidden" } else { "" },
        render_post(&p.body)
    )?;
    s.push_str(&front::related(
        id,
        None,
        None,
        &format!("{} {} {}", p.title, p.russian, p.intro),
    )?);
    Ok(shell(title, s))
}
async fn translate_post(Route(id): Route<String>) -> Response {
    background(tokio::spawn(async move { essays::translate(&id).await })).await
}
async fn refresh_posts() -> Response {
    background(tokio::spawn(
        async move { essays::refresh(&config()?).await },
    ))
    .await
}
async fn background(job: tokio::task::JoinHandle<Result<()>>) -> Response {
    match job.await {
        Ok(Ok(())) => StatusCode::OK.into_response(),
        Ok(Err(e)) => {
            warn!("web", "{e:#}");
            (
                StatusCode::CONFLICT,
                "Операция уже идёт или недоступна. Обновите страницу через несколько минут.",
            )
                .into_response()
        }
        Err(_) => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}

fn notebook() -> Result<Html<String>> {
    let issues = archive()?;
    let c = config()?;
    let authors = essays::list()?;
    let next = topics::next(&c)?.map(|t| t.name.as_str());
    let letters = voice::letters()?;
    let mut s = String::from(
        r##"<div class="line"><label>Записная книжка</label><a class="back" href="#themes">Семь направлений ↓</a></div>"##,
    );
    for (pos, (n, l)) in letters.iter().enumerate() {
        if pos > 0 {
            write!(
                s,
                "<details><summary>№ {n:03} · {}</summary>",
                esc(&l.title)
            )?;
        }
        write!(
            s,
            r#"<article class="column" id="column-{n}"><a href="/issue/{n}"><label>{PERSONA} · После сдачи № {n:03} ↗</label></a><h1>{}</h1>"#,
            esc(&l.title)
        )?;
        for p in &l.paragraphs {
            write!(s, "<p>{}</p>", esc(p))?
        }
        write!(
            s,
            "<blockquote>{}</blockquote><h3>Я бы прочитал следом</h3>",
            esc(&l.question)
        )?;
        for pick in &l.reading {
            if let Ok(p) = essays::get(&pick.id) {
                write!(
                    s,
                    r#"<a class="choice" href="/essay/{}"><label>{} ↗</label><h3>{}</h3><p>{}</p></a>"#,
                    p.id,
                    esc(&p.author),
                    esc(&p.russian),
                    esc(&pick.why)
                )?;
            }
        }
        s.push_str("</article>");
        if pos > 0 {
            s.push_str("</details>")
        }
    }
    s.push_str("<h2 id=themes>Направления исследований</h2><p>К пяти постоянным рубрикам каждый раз добавляется одна из этих тем.</p><div class=topics>");
    for t in &c.topics {
        write!(
            s,
            "<section><label>{}</label><h3>{}</h3><p>{}</p>",
            if next == Some(t.name.as_str()) {
                "Следующий номер"
            } else {
                "В работе"
            },
            esc(&t.name),
            esc(&t.question)
        )?;
        for a in issues
            .iter()
            .flat_map(|(_, i)| &i.articles)
            .filter(|a| {
                a.section == t.name || t.matches(&format!("{} {}", a.story.title, a.story.lead))
            })
            .take(2)
        {
            write!(
                s,
                "<a href=/read/{}>{NAME} · {} ↗</a>",
                a.id,
                esc(&a.story.title)
            )?;
        }
        let mut related: Vec<_> = authors
            .iter()
            .filter(|p| {
                c.authors.contains_key(&p.author)
                    && t.matches(&format!("{} {} {}", p.title, p.russian, p.intro))
            })
            .collect();
        related.sort_by_key(|p| p.translation.is_empty());
        for p in related.iter().take(2) {
            write!(
                s,
                "<a href=/essay/{}>{} · {} ↗</a>",
                p.id,
                esc(&p.author),
                esc(if p.russian.is_empty() {
                    &p.title
                } else {
                    &p.russian
                })
            )?;
        }
        s.push_str("</section>");
    }
    s.push_str("</div>");
    Ok(shell(&PERSONA.to_string(), s))
}
async fn feed() -> Response {
    let Ok(issues) = archive() else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    let mut xml = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><rss version="2.0"><channel><title>{NAME} · {PERSONA}</title><link>http://127.0.0.1:47853/</link><description>{TAGLINE}</description><language>ru</language>"#
    );
    for (n, i) in issues.into_iter().take(30) {
        let u = format!("http://127.0.0.1:47853/issue/{n}");
        write!(xml,"<item><title>№ {n:03} · {}</title><link>{u}</link><guid>{u}</guid><description>{}</description></item>",esc(&i.title),esc(&i.letter)).unwrap();
    }
    xml.push_str("</channel></rss>");
    (
        [(
            axum::http::header::CONTENT_TYPE,
            "application/rss+xml; charset=utf-8",
        )],
        xml,
    )
        .into_response()
}
async fn health() -> Response {
    match ops::status() {
        Ok(state) => axum::Json(state).into_response(),
        Err(_) => StatusCode::SERVICE_UNAVAILABLE.into_response(),
    }
}
#[derive(Deserialize)]
struct ChannelForm {
    url: String,
    action: String,
}
async fn channel_action(Form(f): Form<ChannelForm>) -> Response {
    let done = if f.action == "remove" {
        channels::remove(&f.url)
    } else {
        channels::put(&f.url, "", &f.action, "user", "вручную")
    };
    match done {
        Ok(()) => StatusCode::OK.into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    }
}
async fn run_job(Route(job): Route<String>) -> Response {
    if !ops::MANUAL.contains(&job.as_str()) {
        return StatusCode::NOT_FOUND.into_response();
    }
    tokio::spawn(async move { ops::run_now(&job).await });
    StatusCode::ACCEPTED.into_response()
}
async fn control(Route(action): Route<String>) -> Response {
    let result = match action.as_str() {
        "pause" => ops::toggle_pause(true),
        "resume" => ops::toggle_pause(false),
        "backup" => config().and_then(|c| ops::backup(&c)),
        "clear-cooldowns" => {
            factory::router::clear_cooldowns();
            Ok(())
        }
        _ => return StatusCode::NOT_FOUND.into_response(),
    };
    match result {
        Ok(()) => StatusCode::OK.into_response(),
        Err(e) => (StatusCode::CONFLICT, e.to_string()).into_response(),
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct SinceQuery {
    since: u64,
}

async fn live_events(Query(q): Query<SinceQuery>) -> Response {
    let existing = factory::runtime::hub().since(q.since);
    if !existing.is_empty() {
        return axum::Json(existing).into_response();
    }
    let mut rx = factory::runtime::hub().subscribe();
    let waited = tokio::time::timeout(Duration::from_secs(20), rx.recv()).await;
    let events = match waited {
        Ok(Ok(ev)) if ev.seq > q.since => vec![ev],
        _ => factory::runtime::hub().since(q.since),
    };
    axum::Json(events).into_response()
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct InvestigateForm {
    topic: String,
    urls: String,
}

async fn order_investigation(Form(f): Form<InvestigateForm>) -> Response {
    let topic = f.topic.trim().to_owned();
    let urls = f.urls.trim().to_owned();
    if topic.is_empty() || topic.chars().count() > 300 {
        return (
            StatusCode::BAD_REQUEST,
            "Укажите тему расследования (до 300 символов)",
        )
            .into_response();
    }
    let title_copy = topic.clone();
    tokio::spawn(async move {
        if let Err(e) =
            newsroom::run_investigation(&topic, &urls, &profile::get().special_section).await
        {
            warn!("web", "DarkFactory investigation error: {e:#}");
        }
    });
    format!(
        "Запущен DarkFactory-разбор «{title_copy}». Прогресс отображается ниже в реальном времени."
    )
    .into_response()
}

async fn download_epub(Route(n): Route<i64>) -> Response {
    let Ok(all) = archive() else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    let Some((num, issue)) = all.into_iter().find(|(k, _)| *k == n) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let bytes = delivery::build_epub(num, &issue);
    let disp = format!("attachment; filename=\"porf-{num:03}-{}.epub\"", issue.date);
    (
        [
            (
                axum::http::header::CONTENT_TYPE,
                "application/epub+zip".to_owned(),
            ),
            (axum::http::header::CONTENT_DISPOSITION, disp),
        ],
        bytes,
    )
        .into_response()
}

async fn podcast_feed() -> Response {
    let Ok(c) = config() else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    (
        [(
            axum::http::header::CONTENT_TYPE,
            "application/rss+xml; charset=utf-8",
        )],
        delivery::podcast_rss(&c),
    )
        .into_response()
}

async fn serve_audio(Route(name): Route<String>) -> Response {
    if name.contains('/') || name.contains('\\') || name.contains("..") {
        return StatusCode::BAD_REQUEST.into_response();
    }
    let path = std::path::Path::new("var/audio").join(&name);
    let Ok(bytes) = tokio::fs::read(&path).await else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let mime = if name.ends_with(".m4a") {
        "audio/mp4"
    } else {
        "audio/mpeg"
    };
    ([(axum::http::header::CONTENT_TYPE, mime)], bytes).into_response()
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct StreamPostForm {
    text: String,
    mode: String,
}

async fn stream_post(Form(f): Form<StreamPostForm>) -> Response {
    let text = f.text.trim();
    if text.is_empty() || text.chars().count() > 2000 {
        return (StatusCode::BAD_REQUEST, "Напишите текст (до 2000 символов)").into_response();
    }
    // Auto-extract first https:// URL if present in the post text.
    let url = text
        .split_whitespace()
        .find(|w| w.starts_with("https://"))
        .unwrap_or_default()
        .trim_end_matches([',', '.', ')', ']'])
        .to_owned();
    let item = match pulse::post_note(text, &url) {
        Ok(i) => i,
        Err(e) => return (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    };
    match f.mode.as_str() {
        "like" => {
            let _ = pulse::like(&item.id, true);
            "Опубликовано в потоке и добавлено в заявки ♥".into_response()
        }
        "investigate" => {
            let topic = item.title.clone();
            let seed = item.url.clone();
            tokio::spawn(async move {
                if let Err(e) =
                    newsroom::run_investigation(&topic, &seed, &profile::get().special_section)
                        .await
                {
                    warn!("web", "DarkFactory error: {e:#}");
                }
            });
            "Опубликовано и отправлено в цех DarkFactory ⚡".into_response()
        }
        _ => "Опубликовано в потоке".into_response(),
    }
}

async fn stream_investigate(Route(id): Route<String>) -> Response {
    let Ok(Some(item)) = pulse::get_item(&id) else {
        return (StatusCode::NOT_FOUND, "Запись не найдена").into_response();
    };
    let topic = item.title.clone();
    let url = item.url.clone();
    tokio::spawn(async move {
        if let Err(e) =
            newsroom::run_investigation(&topic, &url, &profile::get().special_section).await
        {
            warn!("web", "DarkFactory stream error: {e:#}");
        }
    });
    format!("Отправлено в DarkFactory: «{}»", cut(&item.title, 70)).into_response()
}

async fn stream_save(Route(id): Route<String>, Form(a): Form<Action>) -> Response {
    let Ok(d) = db() else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    let val = a.value.clamp(0, 1);
    match d.execute(
        "INSERT INTO marks(id,star) VALUES(?1,?2) ON CONFLICT(id) DO UPDATE SET star=?2",
        params![id, val],
    ) {
        Ok(_) => StatusCode::OK.into_response(),
        Err(_) => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}

async fn stream_delete(Route(id): Route<String>) -> Response {
    match pulse::delete_note(&id) {
        Ok(()) => StatusCode::OK.into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct StreamCheckQuery {
    since: i64,
}

async fn stream_check(Query(q): Query<StreamCheckQuery>) -> Response {
    match pulse::count_since(q.since) {
        Ok((count, latest)) => {
            axum::Json(json!({"count": count, "latest": latest})).into_response()
        }
        Err(_) => axum::Json(json!({"count": 0, "latest": q.since})).into_response(),
    }
}
