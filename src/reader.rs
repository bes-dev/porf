mod desk_page;
mod front;
mod journal_page;
mod pulse_page;
mod runs_page;
use super::*;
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
use std::{collections::HashSet, fmt::Write};
const CSS: &str = include_str!("../web/style.css");
const JS: &str = include_str!("../web/reader.js");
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
    let prefix: String = id.chars().take(4).collect();
    let seed = usize::from_str_radix(&prefix, 16).unwrap_or_default();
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
fn css_ver() -> &'static str {
    static VER: OnceLock<String> = OnceLock::new();
    VER.get_or_init(|| digest(CSS)[..10].to_owned())
}
fn js_ver() -> &'static str {
    static VER: OnceLock<String> = OnceLock::new();
    VER.get_or_init(|| digest(JS)[..10].to_owned())
}
fn public_base() -> String {
    if let Ok(c) = config() {
        let u = c.server.public_url.trim().trim_end_matches('/');
        if !u.is_empty() {
            return u.to_owned();
        }
        return format!("http://{}", c.server.bind);
    }
    format!("http://{}", default_bind())
}

struct PageMeta<'a> {
    title: &'a str,
    description: &'a str,
    url_path: &'a str,
    og_type: &'a str,
    json_ld: Option<String>,
}

fn shell(title: &str, body: String) -> Html<String> {
    shell_meta(
        PageMeta {
            title,
            description: "",
            url_path: "",
            og_type: "website",
            json_ld: None,
        },
        body,
    )
}

fn shell_meta(meta: PageMeta<'_>, body: String) -> Html<String> {
    let base = public_base();
    let desc = if meta.description.trim().is_empty() {
        profile::get().tagline.join(" ")
    } else {
        meta.description.trim().to_owned()
    };
    let canonical_tag = if meta.url_path.is_empty() {
        String::new()
    } else {
        let full = format!("{base}{}", meta.url_path);
        format!(
            r#"<link rel="canonical" href="{0}"><meta property="og:url" content="{0}">"#,
            esc(&full)
        )
    };
    let ld_tag = meta
        .json_ld
        .map(|j| {
            format!(
                r#"<script type="application/ld+json">{}</script>"#,
                j.replace("</", "<\\/")
            )
        })
        .unwrap_or_default();
    let og_img = if let Some(id) = meta.url_path.strip_prefix("/read/") {
        format!("{base}/og/{id}.png")
    } else {
        format!("{base}/og/site.png")
    };
    let sub_form = if config()
        .ok()
        .and_then(|c| c.email)
        .is_some_and(|e| e.is_ready())
    {
        r#"<form action="/subscribe" method="post" class="inline-form" style="margin-right:12px"><input type="email" name="email" required placeholder="Почта для выпусков" aria-label="Подписка по почте" style="padding:5px 9px;font-size:12.5px"><button class="btn-sm">Подписаться</button><output></output></form>"#
    } else {
        ""
    };
    let cv = css_ver();
    let jv = js_ver();
    Html(i18n::page(format!(
        r#"<!doctype html><html lang="{LANG}"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="description" content="{desc_esc}"><meta property="og:title" content="{title_esc} · {NAME}"><meta property="og:description" content="{desc_esc}"><meta property="og:type" content="{og_type}"><meta property="og:site_name" content="{NAME}"><meta property="og:image" content="{og_img_esc}"><meta property="og:image:width" content="1200"><meta property="og:image:height" content="630"><meta name="twitter:card" content="summary_large_image"><meta name="twitter:image" content="{og_img_esc}">{canonical_tag}<link rel="icon" href="/favicon.svg" type="image/svg+xml"><link rel="manifest" href="/manifest.webmanifest"><link rel="alternate" type="application/rss+xml" title="{NAME} RSS" href="/feed.xml"><link rel="alternate" type="application/feed+json" title="{NAME} JSON Feed" href="/feed.json"><title>{title_esc} · {NAME}</title><script>try{{const t=localStorage.getItem('porf-theme');if(t)document.documentElement.dataset.theme=t}}catch{{}}</script><link rel="stylesheet" href="/assets/style.css?v={cv}">{ld_tag}<body id="top"><header class="site-header"><div class="header-inner"><a class="brand-lockup" href="/" title="На главную"><span class="brand">{NAME}</span><span class="brand-sub">{TAGLINE_LINES}</span></a><nav class="main-nav" aria-label="Разделы"><a href="/archive">Выпуски</a><a href="/essays">Эссеисты</a><a href="/pulse">Пульс</a><a href="/saved">Полка</a></nav><div class="header-tools"><form class="header-search" action="/search"><input type="search" name="q" placeholder="Поиск   /" aria-label="Поиск"></form><button id="theme-toggle" type="button" title="Светлая / Сепия / Тёмная" aria-label="Переключить тему">◐</button><a class="cab-link" href="/desk">Кабинет</a></div></div></header><main>{body}</main><footer class="site-footer"><div class="footer-inner"><div class="footer-brand"><b>{NAME}</b><span>{TAGLINE}</span></div><nav class="footer-nav">{sub_form}<a href="/pulse">Пульс</a><a href="/notebook">Записная книжка</a><a href="/feed.xml">RSS</a><a href="/feed.json">JSON Feed</a><a href="/opml.xml">OPML</a><a href="/desk">Кабинет редакции</a></nav></div></footer><script>const L={i18n_js};</script><script defer src="/assets/reader.js?v={jv}"></script></body></html>"#,
        title_esc = esc(meta.title),
        desc_esc = esc(&desc),
        og_type = esc(meta.og_type),
        og_img_esc = esc(&og_img),
        i18n_js = i18n::script(),
    )))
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
    let Some(i) = get_issue(n)? else {
        return Ok(shell("Редакция","<h1>Готовим номер</h1><p>Запустите <code>porf issue</code> в каталоге журнала и обновите страницу.</p>".into()));
    };
    let num = n;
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
    if let Some(lead) = i.articles.first() {
        s.push_str(&card(&d, lead, 0, true)?);
    }
    write!(
        s,
        r#"<section class="letter"><div><label>От редактора</label><h3>{}</h3></div><p>{}<a class="signature" href="/notebook#column-{num}">Записная книжка {PERSONA_OF} ↗</a></p></section><div class="grid">"#,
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
    if mode == "Моя полка" {
        s.push_str(r#"<div class="line"><a class="back" href="/saved/notes.md">Экспорт заметок (Markdown) ↓</a></div>"#);
    }
    let mut found = false;
    let mut fts_ranked: Vec<(String, String)> = Vec::new();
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
            let mut stmt = d.prepare(
                "SELECT id, snippet(search, 1, '[[H]]', '[[/H]]', '…', 22) FROM search WHERE search MATCH ? ORDER BY bm25(search) LIMIT 40",
            )?;
            for row in stmt.query_map([terms], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })? {
                let (id, snip) = row?;
                hits.insert(id.clone());
                fts_ranked.push((id, snip));
            }
        }
    }
    let words = q
        .split_whitespace()
        .map(str::to_lowercase)
        .collect::<Vec<_>>();
    let issues = archive()?;
    if mode == "Поиск" && !fts_ranked.is_empty() {
        let mut by_id = std::collections::HashMap::new();
        for (_, i) in &issues {
            for (j, a) in i.articles.iter().enumerate() {
                by_id.insert(a.id.as_str(), (j, a, i.date.as_str()));
            }
        }
        for (id, raw_snip) in &fts_ranked {
            if let Some(&(j, a, date)) = by_id.get(id.as_str()) {
                let safe_snip = esc(raw_snip)
                    .replace("[[H]]", "<mark>")
                    .replace("[[/H]]", "</mark>");
                write!(
                    s,
                    r#"<a class="row" href="/read/{}"><time>{}</time><div><span>{} · {} мин</span><h3>{}</h3><p>{safe_snip}</p></div><small>Статья ↗</small></a>"#,
                    a.id,
                    day(date),
                    esc(&a.section),
                    minutes(a),
                    esc(&a.story.title),
                )?;
                let _ = j;
                found = true;
            }
        }
    }
    for (n, i) in issues {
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
                    !hits.contains(&a.id)
                        && !words.is_empty()
                        && words
                            .iter()
                            .all(|word| a.section.to_lowercase().contains(word))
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
pub(crate) fn render_chart_svg(rows: &[Vec<String>], caption: &str) -> String {
    let mut pairs: Vec<(&str, f64, &str)> = Vec::new();
    for row in rows {
        if row.len() < 2 {
            continue;
        }
        let raw_val = row[1].trim();
        let cleaned: String = raw_val
            .chars()
            .filter(|c| c.is_ascii_digit() || matches!(c, '.' | '-' | ','))
            .collect();
        let norm = cleaned.replace(',', ".");
        if let Ok(val) = norm.parse::<f64>()
            && val.is_finite()
        {
            pairs.push((row[0].trim(), val, raw_val));
        }
    }
    if pairs.is_empty() {
        return String::new();
    }
    let max_abs = pairs
        .iter()
        .map(|(_, v, _)| v.abs())
        .fold(0.0f64, f64::max)
        .max(1e-6);
    let row_h = 30usize;
    let h = pairs.len() * row_h + 24;
    let mut svg = format!(
        r#"<svg class="datachart" viewBox="0 0 640 {h}" role="img" aria-label="{}">"#,
        esc(if caption.is_empty() {
            "Диаграмма"
        } else {
            caption
        })
    );
    for (idx, (label, val, raw)) in pairs.iter().enumerate() {
        let y = 10 + idx * row_h;
        let bar_w = ((val.abs() / max_abs) * 320.0).round().max(4.0) as usize;
        let fill = if *val < 0.0 { "#c62828" } else { "#5031bf" };
        let _ = write!(
            svg,
            r#"<text x="4" y="{}" font-size="12" fill="currentColor">{}</text><rect x="210" y="{}" width="{bar_w}" height="18" rx="4" fill="{fill}" fill-opacity=".85"/><text x="{}" y="{}" font-size="12" font-family="monospace" fill="currentColor">{}</text>"#,
            y + 14,
            esc(&cut(label, 28)),
            y + 1,
            218 + bar_w,
            y + 14,
            esc(raw)
        );
    }
    svg.push_str("</svg>");
    svg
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
            "chart" if !b.rows.is_empty() => {
                let svg = render_chart_svg(&b.rows, &b.text);
                if !svg.is_empty() {
                    let cap = if b.text.trim().is_empty() {
                        String::new()
                    } else {
                        format!("<figcaption>{}</figcaption>", esc(&b.text))
                    };
                    write!(
                        s,
                        r#"<figure class="chartwrap">{svg}{cap}<div class="tablerefs">{refs_html}</div></figure>"#
                    )
                    .unwrap();
                }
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
        "<label>{} &nbsp; / &nbsp; {} мин &nbsp; / &nbsp; {}</label><h1>{}</h1><p class=lead>{}</p>",
        esc(&a.section),
        minutes(a),
        i18n::plural(a.sources.len(), ["источник", "источника", "источников"]),
        esc(&a.story.title),
        esc(&a.story.lead)
    )
}
pub fn export(i: &Issue) -> Result<()> {
    export_to(i, &format!("var/{}.html", i.date))
}
pub fn export_to(i: &Issue, path: &str) -> Result<()> {
    let mut html = format!(
        "<!doctype html><html lang={LANG}><meta charset=utf-8><meta name=viewport content='width=device-width, initial-scale=1'><title>{}</title><style>{CSS}</style><main><h1>{NAME} · {}</h1><p>{}</p>",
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
        i18n::page(format!("{html}</main></html>")).as_bytes(),
        atomic::Options::default(),
    )?;
    Ok(())
}
fn reading(id: &str, is_admin: bool) -> Result<Html<String>> {
    let d = db()?;
    let all = archive()?;
    for (n, i) in &all {
        let Some((j, a)) = i.articles.iter().enumerate().find(|(_, a)| a.id == id) else {
            continue;
        };
        record_pageview(&format!("/read/{id}"), &a.story.title);
        let corr_box = if a.corrections.is_empty() {
            String::new()
        } else {
            let items: String = a
                .corrections
                .iter()
                .map(|c| format!("<li><b>{}</b> — {}</li>", esc(&c.at), esc(&c.note)))
                .collect();
            format!(
                r#"<div class="box"><label>Исправления и уточнения редакции</label><ul style="margin:6px 0 0 18px;padding:0;font-size:14.5px">{items}</ul></div>"#
            )
        };
        let mut s = if is_admin {
            let m = marks(&d, id)?;
            let mut out = format!(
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
                    out,
                    r#"<button data-op="{op}" aria-pressed="{on}" data-on="{active}" data-off="{title}">{}</button>"#,
                    if on { active } else { title }
                )?;
            }
            write!(
                out,
                r##"<button data-op="exemplar" aria-pressed="false" data-on="✓ В эталонах стиля" data-off="✦ В эталоны стиля">✦ В эталоны стиля</button><a href="#notes">Заметки ↓</a><a href="/desk/edit/{id}">Править</a></div>{}{}{corr_box}</article><section id="notes"><h3>На полях</h3>"##,
                art(j, id),
                prose(a)
            )?;
            let mut q = d.prepare("SELECT n,quote,note,answer FROM notes WHERE id=? ORDER BY n")?;
            let mut rows = q.query([id])?;
            while let Some(r) = rows.next()? {
                write!(
                    out,
                    r#"<div class=note><blockquote>{}</blockquote><b>{}</b><p>{}</p><button data-remove="{}">Удалить</button></div>"#,
                    esc(&r.get::<_, String>(1)?),
                    esc(&r.get::<_, String>(2)?),
                    esc(&r.get::<_, String>(3)?),
                    r.get::<_, i64>(0)?
                )?;
            }
            out.push_str(r#"<form id="note"><textarea name="quote" placeholder="Выделите фрагмент статьи или вставьте цитату" maxlength="4000"></textarea><textarea name="note" placeholder="Ваша заметка, вопрос по статье или замечание по стилю" required maxlength="2000"></textarea><button value="note">Сохранить</button> <button value="ask">Спросить редакцию ↗</button> <button value="anti">⚑ Урок по стилю</button><output></output></form></section><button id="clip" hidden>На поля ↘</button>"#);
            out
        } else {
            format!(
                r##"<a class="back" href="/issue/{n}">← Номер {n:03} &nbsp; / &nbsp; {}</a><article>{}{}{}{corr_box}</article>"##,
                esc(&i.title),
                heading(a),
                art(j, id),
                prose(a)
            )
        };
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
        let base = public_base();
        let ld = json!({
            "@context": "https://schema.org",
            "@type": "NewsArticle",
            "headline": a.story.title,
            "description": a.story.lead,
            "image": format!("{base}/og/{}.png", a.id),
            "datePublished": i.date,
            "dateModified": if a.updated_at.is_empty() { i.date.as_str() } else { a.updated_at.as_str() },
            "articleSection": a.section,
            "author": { "@type": "Person", "name": profile::get().persona },
            "publisher": {
                "@type": "Organization",
                "name": profile::get().name,
                "logo": { "@type": "ImageObject", "url": format!("{base}/og/site.png") }
            },
            "mainEntityOfPage": format!("{base}/read/{}", a.id),
        })
        .to_string();
        return Ok(shell_meta(
            PageMeta {
                title: &a.story.title,
                description: &a.story.lead,
                url_path: &format!("/read/{}", a.id),
                og_type: "article",
                json_ld: Some(ld),
            },
            s,
        ));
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
    let (_, _, item) = find_article(&id)?.context("Статья не найдена")?;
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
                let response=desk::model(&config()?,&format!(r#"Ответь на вопрос по статье {IN_LANGUAGE} только из переданных данных. Отметь недостаток данных. JSON {{"answer":"ответ"}}. {}"#,json!({"story":item.story,"evidence":item.evidence,"quote":a.quote,"question":a.note}))).await?;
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
            (StatusCode::NOT_FOUND, i18n::say("Страница недоступна")).into_response()
        }
    }
}
/// Кусок страницы, который скрипт подгружает отдельно: переводится так же, как страница.
fn fragment(html: Result<String>) -> Response {
    render(html.map(|h| Html(i18n::page(h))))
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

fn ct_eq(a: &str, b: &str) -> bool {
    let (ab, bb) = (a.as_bytes(), b.as_bytes());
    let mut diff = ab.len() ^ bb.len();
    for i in 0..ab.len().min(bb.len()) {
        diff |= usize::from(ab[i] ^ bb[i]);
    }
    diff == 0
}

fn origin_matches_host(req: &axum::extract::Request) -> bool {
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
struct LoginForm {
    token: String,
}

fn sign_session_cookie(secret: &str, ttl_secs: i64) -> String {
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

fn verify_session_cookie(secret: &str, raw: &str) -> bool {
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

async fn login_submit(headers: axum::http::HeaderMap, Form(f): Form<LoginForm>) -> Response {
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

async fn logout_submit() -> Response {
    let mut res = axum::response::Redirect::to("/").into_response();
    if let Ok(val) = "porf_sess=; Path=/; Max-Age=0; HttpOnly; SameSite=Lax".parse() {
        res.headers_mut().insert("set-cookie", val);
    }
    res
}

fn login_page() -> Response {
    let body = format!(
        r#"<!doctype html><html lang="{LANG}"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Вход · {NAME}</title><style>{CSS}</style><body><main style="max-width:420px;margin:12vh auto"><div class="cab-card"><h3>Вход в {NAME}</h3><form method="post" action="/login" class="cab-form"><label>Токен доступа</label><input type="password" name="token" required autofocus autocomplete="current-password"><button class="btn-primary">Войти</button></form></div></main></body></html>"#
    );
    (StatusCode::UNAUTHORIZED, Html(i18n::page(body))).into_response()
}

fn is_public_read_path(path: &str) -> bool {
    matches!(
        path,
        "/" | "/archive"
            | "/section"
            | "/pulse"
            | "/notebook"
            | "/porfiry"
            | "/search"
            | "/feed.xml"
            | "/feed.json"
            | "/opml.xml"
            | "/sitemap.xml"
            | "/robots.txt"
            | "/favicon.svg"
            | "/manifest.webmanifest"
            | "/healthz"
    ) || path.starts_with("/issue/")
        || path.starts_with("/read/")
        || path.starts_with("/entity/")
        || path.starts_with("/feed/")
        || path.starts_with("/assets/")
        || path.starts_with("/og/")
        || path.starts_with("/subscribe/confirm/")
        || path.starts_with("/unsubscribe/")
}

fn has_admin_auth(headers: &axum::http::HeaderMap, srv: &ServerConfig) -> bool {
    let tok = srv.token.trim();
    if tok.is_empty() {
        return true;
    }
    let bearer_ok = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .is_some_and(|v| ct_eq(v, tok));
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
    bearer_ok || cookie_ok
}

fn rate_limit_ok(bucket: &str, max_per_min: usize) -> bool {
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

fn client_key(req: &axum::extract::Request) -> String {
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

async fn access_guard(req: axum::extract::Request, next: axum::middleware::Next) -> Response {
    let srv = config().map(|c| c.server).unwrap_or_default();
    let path = req.uri().path().to_owned();
    let method = req.method().clone();
    if path == "/healthz" && method == "GET" {
        return (StatusCode::OK, "ok").into_response();
    }
    let if_none_match = req
        .headers()
        .get("if-none-match")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let is_login = path == "/login";
    let is_subscribe = path == "/subscribe" && method == "POST";
    let is_unsub_post = path.starts_with("/unsubscribe/") && method == "POST";
    let is_public_get = srv.public && method == "GET" && is_public_read_path(&path);
    let is_admin = has_admin_auth(req.headers(), &srv);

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
    if is_subscribe && !rate_limit_ok(&format!("sub:{ip}"), 10) {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            [("retry-after", "60")],
            "Слишком много запросов подписки. Попробуйте позже.",
        )
            .into_response();
    }
    if is_public_get && !path.starts_with("/assets/") && !rate_limit_ok(&format!("pub:{ip}"), 240) {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            [("retry-after", "60")],
            "Превышен лимит запросов",
        )
            .into_response();
    }

    if (is_login && method == "POST" || is_subscribe) && !origin_matches_host(&req) {
        return StatusCode::FORBIDDEN.into_response();
    }

    if srv.token.trim().is_empty() {
        let host = req.headers().get("host").and_then(|v| v.to_str().ok());
        if host != Some(srv.bind.as_str()) || (method == "POST" && !origin_matches_host(&req)) {
            return StatusCode::FORBIDDEN.into_response();
        }
    } else if !is_login && !is_public_get && !(srv.public && (is_subscribe || is_unsub_post)) {
        let tok = srv.token.trim();
        let bearer_ok = req
            .headers()
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "))
            .is_some_and(|v| ct_eq(v, tok));
        if !is_admin {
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
        }
        if method == "POST" && !bearer_ok && !origin_matches_host(&req) {
            return StatusCode::FORBIDDEN.into_response();
        }
    }
    let action =
        (method == "POST" && !path.starts_with("/action/") && !is_login).then(|| path.clone());
    let mut res = next.run(req).await;
    if let Some(p) = action {
        info!("web", "POST {p} → {}", res.status().as_u16());
    }

    // Public anonymous GET HTML/Feed ETag + 304 Not Modified & Cache-Control
    // Never publicly cache authenticated admin responses or large binary EPUB downloads.
    if is_public_get
        && !is_admin
        && res.status() == StatusCode::OK
        && !res.headers().contains_key(axum::http::header::ETAG)
        && !path.starts_with("/assets/")
        && !path.starts_with("/og/")
        && !path.ends_with("/epub")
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
        .route("/desk/style-files", post(desk_page::save_style_files))
        .route(
            "/desk/edit/{id}",
            get(|Route(id): Route<String>| async move {
                blocking_render(move || desk_page::edit_article_page(&id)).await
            })
            .post(desk_page::save_article_edit),
        )
        .route("/desk/unpublish/{id}", post(desk_page::unpublish_article))
        .route(
            "/desk/feedback/delete/{id}",
            post(desk_page::delete_feedback),
        )
        .route("/events", get(live_events))
        .route("/stream/events", get(sse_events))
        .route(
            "/runs/{id}",
            get(|Route(id): Route<String>| async move {
                blocking_render(move || runs_page::page(&id)).await
            }),
        )
        .route(
            "/runs/{id}/fragment",
            get(|Route(id): Route<String>| async move {
                blocking_fragment(move || runs_page::body_fragment(&id)).await
            }),
        )
        .route("/runs/{id}/cancel", post(runs_page::cancel))
        .route("/runs/{id}/retry", post(runs_page::retry))
        .route("/runs/{id}/approve", post(runs_page::approve))
        .route("/runs/{id}/replay/{state}", post(runs_page::replay))
        .route("/channels/test", post(channel_test))
        .route("/investigate", post(order_investigation))
        .route("/stream/post", post(stream_post))
        .route("/stream/investigate/{id}", post(stream_investigate))
        .route("/stream/save/{id}", post(stream_save))
        .route("/stream/delete/{id}", post(stream_delete))
        .route("/stream/check", get(stream_check))
        .route(
            "/notebook",
            get(|| async { blocking_render(notebook).await }),
        )
        .route(
            "/porfiry",
            get(|| async { axum::response::Redirect::permanent("/notebook") }),
        )
        .route(
            "/pulse",
            get(|| async { blocking_render(pulse_page::page).await }),
        )
        .route("/pulse/like/{id}", post(pulse_page::heart_update))
        .route("/pulse/refresh", post(pulse_page::refresh))
        .route("/signals/status", post(pulse_page::signal_status))
        .route(
            "/entity/{slug}",
            get(|Route(slug): Route<String>| async move {
                blocking_render(move || pulse_page::entity_page(&slug)).await
            }),
        )
        .route("/health", get(health))
        .route("/metrics", get(prometheus_metrics))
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
        .route("/feed.xml", get(feed))
        .route("/feed/{section}", get(section_feed))
        .route("/feed.json", get(feed_json))
        .route("/opml.xml", get(opml_export))
        .route("/opml/import", post(opml_import))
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
            "/issue/{n}",
            get(|Route(n): Route<i64>| async move {
                match tokio::task::spawn_blocking(move || issue_page(n)).await {
                    Ok(r) => render(r),
                    Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
                }
            }),
        )
        .route("/issue/{n}/epub", get(download_epub))
        .route(
            "/read/{id}",
            get(
                |Route(id): Route<String>, headers: axum::http::HeaderMap| async move {
                    let srv = config().map(|c| c.server).unwrap_or_default();
                    let is_admin = !srv.public || has_admin_auth(&headers, &srv);
                    match tokio::task::spawn_blocking(move || reading(&id, is_admin)).await {
                        Ok(r) => render(r),
                        Err(e) => {
                            (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response()
                        }
                    }
                },
            ),
        )
        .route(
            "/section",
            get(|Query(s): Query<Search>| async move {
                blocking_render(move || listing("Рубрика", &s.q)).await
            }),
        )
        .route(
            "/essays",
            get(|Query(filter): Query<Filter>| async move {
                blocking_render(move || essays_page(filter)).await
            }),
        )
        .route(
            "/essay/{id}",
            get(|Route(id): Route<String>| async move {
                blocking_render(move || essay_page(&id)).await
            }),
        )
        .route("/translate/{id}", post(translate_post))
        .route("/refresh-essays", post(refresh_posts))
        .route(
            "/archive",
            get(|| async { blocking_render(|| listing("Архив", "")).await }),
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
        .route("/channels", post(channel_action))
        .route("/desk/config", post(desk_page::save_config))
        .layer(axum::middleware::from_fn(access_guard));
    if let Ok(d) = db()
        && let Ok(n) = factory::runtime::mark_interrupted(&d)
        && n > 0
    {
        warn!("web", "Помечено прерванных прогонов фабрики: {n}");
    }
    let socket = tokio::net::TcpListener::bind(&addr).await?;
    if scheduled {
        config()?;
        tokio::spawn(ops::schedule());
    }
    info!("web", "http://{addr}");
    axum::serve(socket, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    factory::runtime::cancel_all_active();
    flush_pageviews();
    if let Ok(d) = db() {
        let _ = factory::runtime::mark_interrupted(&d);
    }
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
fn active_tasks() -> &'static Mutex<HashSet<String>> {
    static TASKS: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    TASKS.get_or_init(|| Mutex::new(HashSet::new()))
}

fn try_claim_task(key: &str) -> bool {
    let mut g = active_tasks().lock().unwrap_or_else(|e| e.into_inner());
    g.len() < 8 && g.insert(key.to_owned())
}

fn release_task(key: &str) {
    if let Ok(mut g) = active_tasks().lock() {
        g.remove(key);
    }
}

async fn build() -> Response {
    if !try_claim_task("issue-build") {
        return (StatusCode::CONFLICT, "Сборка выпуска уже идёт").into_response();
    }
    tokio::spawn(async move {
        if let Err(e) = desk::issue().await {
            warn!("web", "Сборка выпуска завершилась ошибкой: {e:#}");
        }
        release_task("issue-build");
    });
    (
        StatusCode::ACCEPTED,
        "Сборка выпуска запущена — прогресс виден ниже и в Журнале",
    )
        .into_response()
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
            "Читать перевод"
        };
        let title = p.display_title();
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
    let title = p.display_title();
    let mut s = format!(
        r#"<a class="back" href="/essays">← Эссеисты</a><article class="essay"><label>{} &nbsp; / &nbsp; {}</label><h1>{}</h1><p class="lead">{}</p><div class="actions">"#,
        esc(&p.author),
        day(&p.date),
        esc(title),
        esc(&p.title)
    );
    let ready = !p.translation.is_empty();
    if ready {
        s.push_str(r#"<button data-lang="translated" aria-pressed="true">Перевод</button><button data-lang="original" aria-pressed="false">Оригинал</button>"#)
    } else {
        write!(
            s,
            r#"<button data-post="/translate/{id}">Перевести {TO_LANGUAGE}</button>"#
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
            r#"<div id="translated" lang="{LANG}"><small>Машинный перевод {NAME} по тексту публикации</small>{}</div>"#,
            render_post(&p.translation)
        )?
    } else {
        s.push_str("<small>Перевод использует лимит подписки и сохранится в библиотеке.</small>")
    }
    write!(
        s,
        r#"<div id="original" {}>{}</div></article>"#,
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
    let themes_jump = if c.topics.is_empty() {
        String::new()
    } else {
        format!(
            r##"<a class="back" href="#themes">{} ↓</a>"##,
            i18n::plural(
                c.topics.len(),
                ["направление", "направления", "направлений"]
            )
        )
    };
    let mut s = format!(r#"<div class="line"><label>Записная книжка</label>{themes_jump}</div>"#);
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
    if !c.topics.is_empty() {
        let base_sections = if c.sections.is_empty() {
            c.articles
        } else {
            c.sections.len()
        };
        write!(
            s,
            "<h2 id=themes>Направления исследований</h2><p>К {} постоянным рубрикам каждый раз добавляется одна из этих тем.</p><div class=topics>",
            base_sections
        )?;
    } else {
        s.push_str("<div class=topics>");
    }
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
                esc(p.display_title())
            )?;
        }
        s.push_str("</section>");
    }
    s.push_str("</div>");
    Ok(shell(&PERSONA.to_string(), s))
}
fn serve_asset(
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
async fn asset_css(headers: axum::http::HeaderMap) -> Response {
    serve_asset(&headers, css_ver(), "text/css; charset=utf-8", CSS)
}
async fn asset_js(headers: axum::http::HeaderMap) -> Response {
    serve_asset(
        &headers,
        js_ver(),
        "application/javascript; charset=utf-8",
        JS,
    )
}
fn og_cache() -> &'static Mutex<std::collections::HashMap<String, Vec<u8>>> {
    static CACHE: OnceLock<Mutex<std::collections::HashMap<String, Vec<u8>>>> = OnceLock::new();
    CACHE.get_or_init(Default::default)
}

async fn og_cached_response(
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

async fn og_site_png(headers: axum::http::HeaderMap) -> Response {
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

async fn og_article_png(Route(raw): Route<String>, headers: axum::http::HeaderMap) -> Response {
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
struct SubscribeForm {
    email: String,
}

async fn subscribe_email(Form(f): Form<SubscribeForm>) -> Response {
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

async fn confirm_subscribe(Route(token): Route<String>) -> Response {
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

async fn unsubscribe_confirm_page(Route(token): Route<String>) -> Response {
    shell(
        "Отписка",
        format!(
            r#"<div class="cabinet"><section class="cab-card"><h3>Отписка от рассылки {NAME}</h3><p style="margin:10px 0">Нажмите кнопку ниже, чтобы подтвердить отписку от почтовых выпусков.</p><form method="post" action="/unsubscribe/{}"><button class="btn-primary">Подтвердить отписку</button></form></section></div>"#,
            esc(&token)
        ),
    )
    .into_response()
}

async fn unsubscribe_email_post(Route(token): Route<String>) -> Response {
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

async fn prometheus_metrics() -> Response {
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

async fn favicon_svg() -> Response {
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
async fn manifest_json() -> Response {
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
async fn robots_txt() -> Response {
    let base = public_base();
    let txt = format!(
        "User-agent: *\nDisallow: /desk\nDisallow: /journal\nDisallow: /runs/\nSitemap: {base}/sitemap.xml\n"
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
async fn sitemap_xml() -> Response {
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
            for a in i.articles {
                let _ = write!(
                    xml,
                    "<url><loc>{}/read/{}</loc><lastmod>{}</lastmod></url>",
                    esc(&base),
                    esc(&a.id),
                    esc(&i.date)
                );
            }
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
fn rfc2822_date(iso: &str) -> String {
    chrono::NaiveDate::parse_from_str(iso, "%F")
        .ok()
        .and_then(|d| d.and_hms_opt(8, 0, 0))
        .map(|dt| {
            chrono::DateTime::<chrono::Utc>::from_naive_utc_and_offset(dt, chrono::Utc).to_rfc2822()
        })
        .unwrap_or_default()
}
fn render_rss(filter_section: Option<&str>) -> Result<String> {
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
        for a in i.articles {
            if let Some(sec) = filter_section
                && !a.section.eq_ignore_ascii_case(sec)
            {
                continue;
            }
            let u = format!("{base}/read/{}", a.id);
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
async fn feed() -> Response {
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
async fn section_feed(Route(raw): Route<String>) -> Response {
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
async fn feed_json() -> Response {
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
async fn opml_export() -> Response {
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
struct OpmlForm {
    opml: String,
}
fn parse_opml_urls(xml: &str) -> Vec<(String, String)> {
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
async fn opml_import(Form(f): Form<OpmlForm>) -> Response {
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
async fn export_notes_md() -> Response {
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
        "backup" => tokio::task::spawn_blocking(|| config().and_then(|c| ops::backup(&c)))
            .await
            .unwrap_or_else(|e| Err(e.into())),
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

async fn channel_test(Form(f): Form<ChannelForm>) -> Response {
    let raw = f.url.trim();
    if raw.is_empty() {
        return (StatusCode::BAD_REQUEST, "Укажите URL источника").into_response();
    }
    let (url, _, _) = channels::classify(raw);
    let Ok(cl) = desk::client() else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    let started = std::time::Instant::now();
    match desk::load(&cl, &url).await {
        Ok(bytes) => {
            let ms = started.elapsed().as_millis();
            if let Ok(feed) = feed_rs::parser::parse(&bytes[..]) {
                let sample: Vec<String> = feed
                    .entries
                    .iter()
                    .take(3)
                    .filter_map(|e| e.title.as_ref().map(|t| cut(&t.content, 60)))
                    .collect();
                format!(
                    "OK · {ms} мс · {} записей{}",
                    feed.entries.len(),
                    if sample.is_empty() {
                        String::new()
                    } else {
                        format!(" · {}", sample.join(" | "))
                    }
                )
                .into_response()
            } else if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes) {
                let hits = v["hits"]
                    .as_array()
                    .or_else(|| v.as_array())
                    .map_or(0, Vec::len);
                format!(
                    "OK · {ms} мс · JSON ({hits} элементов, {} КБ)",
                    bytes.len() / 1024
                )
                .into_response()
            } else {
                let (title, body) = desk::extract(&bytes);
                format!(
                    "OK · {ms} мс · HTML «{}» ({} симв.)",
                    cut(&title, 60),
                    body.chars().count()
                )
                .into_response()
            }
        }
        Err(e) => (StatusCode::BAD_GATEWAY, format!("Ошибка: {e:#}")).into_response(),
    }
}

async fn sse_events()
-> Sse<impl futures_core::Stream<Item = Result<SseEvent, std::convert::Infallible>>> {
    let mut f_rx = factory::runtime::hub().subscribe();
    let mut j_rx = journal::subscribe();
    let (tx, rx) = tokio::sync::mpsc::channel::<SseEvent>(64);
    tokio::spawn(async move {
        loop {
            tokio::select! {
                ev = f_rx.recv() => {
                    if let Ok(ev) = ev
                        && let Ok(data) = serde_json::to_string(&ev)
                        && tx.send(SseEvent::default().event("factory").data(data)).await.is_err()
                    {
                        break;
                    }
                }
                ev = j_rx.recv() => {
                    if let Ok(ev) = ev
                        && let Ok(data) = serde_json::to_string(&ev)
                        && tx.send(SseEvent::default().event("journal").data(data)).await.is_err()
                    {
                        break;
                    }
                }
                _ = tx.closed() => break,
                else => break,
            }
        }
    });
    let stream = SseChannelStream(rx);
    Sse::new(stream).keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
}

struct SseChannelStream(tokio::sync::mpsc::Receiver<SseEvent>);

impl futures_core::Stream for SseChannelStream {
    type Item = Result<SseEvent, std::convert::Infallible>;
    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        self.0.poll_recv(cx).map(|opt| opt.map(Ok))
    }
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

fn spawn_investigation(topic: String, urls: String) -> bool {
    let key = format!("inv:{}", digest(&format!("{topic}{urls}")));
    if !try_claim_task(&key) {
        return false;
    }
    tokio::spawn(async move {
        if let Err(e) =
            newsroom::run_investigation(&topic, &urls, &profile::get().special_section).await
        {
            warn!("web", "DarkFactory investigation error: {e:#}");
        }
        release_task(&key);
    });
    true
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
    if !spawn_investigation(topic, urls) {
        return (
            StatusCode::CONFLICT,
            "Такое расследование уже выполняется или очередь переполнена",
        )
            .into_response();
    }
    format!(
        "Запущен DarkFactory-разбор «{title_copy}». Прогресс отображается ниже в реальном времени."
    )
    .into_response()
}

async fn download_epub(Route(n): Route<i64>) -> Response {
    let Ok(Some(issue)) = get_issue(n) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let date = issue.date.clone();
    let Ok(bytes) = tokio::task::spawn_blocking(move || delivery::build_epub(n, &issue)).await
    else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    let slug = profile::slug();
    let disp = format!("attachment; filename=\"{slug}-{n:03}-{date}.epub\"");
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
            if !spawn_investigation(item.title, item.url) {
                return (StatusCode::CONFLICT, "Расследование уже идёт").into_response();
            }
            "Опубликовано и отправлено в цех DarkFactory ⚡".into_response()
        }
        _ => "Опубликовано в потоке".into_response(),
    }
}

async fn stream_investigate(Route(id): Route<String>) -> Response {
    let Ok(Some(item)) = pulse::get_item(&id) else {
        return (StatusCode::NOT_FOUND, "Запись не найдена").into_response();
    };
    let preview = cut(&item.title, 70);
    if !spawn_investigation(item.title, item.url) {
        return (StatusCode::CONFLICT, "Расследование уже идёт").into_response();
    }
    format!("Отправлено в DarkFactory: «{preview}»").into_response()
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
        assert!(!is_public_read_path("/saved"));
        assert!(!is_public_read_path("/essays"));
        assert!(!is_public_read_path("/essay/123"));
        assert!(!is_public_read_path("/desk"));
        assert!(!is_public_read_path("/journal"));
        assert!(!is_public_read_path("/runs/inv-1"));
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
