//! HTML-каркас, CSS/JS-шаблоны, карточки статей, SVG-графики и экспорт выпуска.

use super::*;

pub(super) const CSS: &str = include_str!("../../web/style.css");
pub(super) const JS: &str = include_str!("../../web/reader.js");
pub(super) fn day(s: &str) -> String {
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
pub(super) fn minutes(a: &Article) -> usize {
    a.story
        .blocks
        .iter()
        .map(|b| b.text.split_whitespace().count())
        .sum::<usize>()
        .div_ceil(185)
        .max(1)
}
pub(super) fn art(index: usize, id: &str) -> String {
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
pub(super) fn css_ver() -> &'static str {
    static VER: OnceLock<String> = OnceLock::new();
    VER.get_or_init(|| digest(CSS)[..10].to_owned())
}
pub(super) fn js_ver() -> &'static str {
    static VER: OnceLock<String> = OnceLock::new();
    VER.get_or_init(|| digest(JS)[..10].to_owned())
}
pub(super) fn public_base() -> String {
    if let Ok(c) = config() {
        let u = c.server.public_url.trim().trim_end_matches('/');
        if !u.is_empty() {
            return u.to_owned();
        }
        return format!("http://{}", c.server.bind);
    }
    format!("http://{}", default_bind())
}

pub(super) struct PageMeta<'a> {
    pub(super) title: &'a str,
    pub(super) description: &'a str,
    pub(super) url_path: &'a str,
    pub(super) og_type: &'a str,
    pub(super) json_ld: Option<String>,
}

pub(super) fn shell(title: &str, body: String) -> Html<String> {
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

pub(super) fn shell_meta(meta: PageMeta<'_>, body: String) -> Html<String> {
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
    } else if let Some(slug) = meta.url_path.strip_prefix("/a/") {
        find_article_by_slug(slug)
            .ok()
            .flatten()
            .map(|(_, _, a)| {
                if !a.hero_media.trim().is_empty() {
                    if a.hero_media.starts_with("http") {
                        a.hero_media
                    } else if a.hero_media.starts_with('/') {
                        format!("{base}{}", a.hero_media)
                    } else {
                        format!("{base}/media/{}", a.hero_media)
                    }
                } else {
                    format!("{base}/og/{}.png", a.id)
                }
            })
            .unwrap_or_else(|| format!("{base}/og/site.png"))
    } else {
        format!("{base}/og/site.png")
    };
    let page_links: String = cms::list_pages()
        .unwrap_or_default()
        .into_iter()
        .filter(|p| p.show_in_nav)
        .map(|p| format!(r#"<a href="/p/{}">{}</a>"#, esc(&p.slug), esc(&p.title)))
        .collect();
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
        r#"<!doctype html><html lang="{LANG}"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="description" content="{desc_esc}"><meta property="og:title" content="{title_esc} · {NAME}"><meta property="og:description" content="{desc_esc}"><meta property="og:type" content="{og_type}"><meta property="og:site_name" content="{NAME}"><meta property="og:image" content="{og_img_esc}"><meta property="og:image:width" content="1200"><meta property="og:image:height" content="630"><meta name="twitter:card" content="summary_large_image"><meta name="twitter:image" content="{og_img_esc}">{canonical_tag}<link rel="icon" href="/favicon.svg" type="image/svg+xml"><link rel="manifest" href="/manifest.webmanifest"><link rel="alternate" type="application/rss+xml" title="{NAME} RSS" href="/feed.xml"><link rel="alternate" type="application/feed+json" title="{NAME} JSON Feed" href="/feed.json"><title>{title_esc} · {NAME}</title><script>try{{const t=localStorage.getItem('porf-theme');if(t)document.documentElement.dataset.theme=t}}catch{{}}</script><link rel="stylesheet" href="/assets/style.css?v={cv}">{ld_tag}<body id="top"><header class="site-header"><div class="header-inner"><a class="brand-lockup" href="/" title="На главную"><span class="brand">{NAME}</span><span class="brand-sub">{TAGLINE_LINES}</span></a><nav class="main-nav" aria-label="Разделы"><a href="/digests">Дайджесты</a><a href="/entities">Сущности</a><a href="/pulse">Пульс</a><a href="/archive">Архив</a><a href="/saved">Полка</a></nav><div class="header-tools"><form class="header-search" action="/search"><input type="search" name="q" placeholder="Поиск   /" aria-label="Поиск"></form><button id="theme-toggle" type="button" title="Светлая / Сепия / Тёмная" aria-label="Переключить тему">◐</button><a class="cab-link" href="/desk">Кабинет</a></div></div></header><main>{body}</main><footer class="site-footer"><div class="footer-inner"><div class="footer-brand"><b>{NAME}</b><span>{TAGLINE}</span></div><nav class="footer-nav">{sub_form}{page_links}<a href="/pulse">Пульс</a><a href="/notebook">Записная книжка</a><a href="/feed.xml">RSS</a><a href="/feed.json">JSON Feed</a><a href="/news-sitemap.xml">News Sitemap</a><a href="/opml.xml">OPML</a><a href="/desk">Кабинет редакции</a></nav></div></footer><script>const L={i18n_js};</script><script defer src="/assets/reader.js?v={jv}"></script></body></html>"#,
        title_esc = esc(meta.title),
        desc_esc = esc(&desc),
        og_type = esc(meta.og_type),
        og_img_esc = esc(&og_img),
        i18n_js = i18n::script(),
    )))
}
#[derive(Default)]
pub(super) struct Marks {
    pub(super) star: bool,
    pub(super) done: bool,
    pub(super) progress: u8,
    pub(super) follow: bool,
}
pub(super) fn marks(d: &Connection, id: &str) -> Result<Marks> {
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
pub(super) fn card(d: &Connection, a: &Article, j: usize, hero: bool) -> Result<String> {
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
pub(super) fn number(n: i64, i: &Issue) -> Result<String> {
    let extra = voice::letters()?
        .iter()
        .find(|(num, _)| *num == n)
        .map(|(_, l)| l.paragraphs.join(" ").split_whitespace().count())
        .unwrap_or_default()
        .div_ceil(185);
    Ok(format!(
        r#"<div class="line"><label>Выпуск № {n:03} &nbsp; / &nbsp; {}</label><label>{} мин чтения</label></div>"#,
        day(&i.date),
        extra + i.articles.iter().map(minutes).sum::<usize>()
    ))
}
pub(super) fn sections(names: impl IntoIterator<Item = String>) -> String {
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

pub(super) fn prose(a: &Article) -> String {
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
            "news" | "view" | "opposite" | "doubt" | "update" => {
                let (label, cls) = match b.kind.as_str() {
                    "news" => ("ЧТО ПРОИЗОШЛО · ФАКТЫ", "sf-news"),
                    "view" => ("АНАЛИЗ РЕДАКЦИИ", "sf-view"),
                    "opposite" => ("ДРУГОЙ РАКУРС · OPPOSITE SIDES", "sf-opposite"),
                    "doubt" => ("ЗОНА СОМНЕНИЙ", "sf-doubt"),
                    _ => ("ОБНОВЛЕНИЕ СЮЖЕТА", "sf-update"),
                };
                let stamp = if b.lang.trim().is_empty() {
                    String::new()
                } else {
                    format!(r#" <time class="sf-time">{}</time>"#, esc(b.lang.trim()))
                };
                write!(
                    s,
                    r#"<section class="semaform-box {cls}"><div class="sf-head"><label>{label}</label>{stamp}</div><p>{}{refs_html}</p></section>"#,
                    esc(&b.text)
                )
                .unwrap();
            }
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
            "image" if !b.text.trim().is_empty() => {
                let src = b.text.trim();
                let alt = if b.heading.is_empty() {
                    a.story.title.as_str()
                } else {
                    b.heading.as_str()
                };
                let credit = if b.lang.trim().is_empty() {
                    String::new()
                } else {
                    format!(r#" <span class="credit">{}</span>"#, esc(b.lang.trim()))
                };
                let cap = if b.heading.trim().is_empty() && credit.is_empty() {
                    String::new()
                } else {
                    format!("<figcaption>{}{credit}</figcaption>", esc(b.heading.trim()))
                };
                write!(
                    s,
                    r#"<figure class="art-figure"><img src="{}" alt="{}" loading="lazy" style="max-width:100%;height:auto;border-radius:6px"/>{cap}<div class="tablerefs">{refs_html}</div></figure>"#,
                    esc(src),
                    esc(alt)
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
        write!(
            s,
            r#"<details id="e{}-{}"><summary>{} · {}</summary><blockquote>{}</blockquote><a href="{}" target="_blank" rel="noreferrer">{} ↗</a></details>"#,
            a.id,
            j + 1,
            j + 1,
            esc(&e.claim),
            esc(&e.quote),
            esc(&src.url),
            esc(&src.title)
        )
        .unwrap();
    }
    s
}

/// Liquid Content рендеринг сюжета (Particle × Semafor):
/// 3 мгновенных уровня глубины (`⚡ 30 секунд` / `📐 Разбор` / `🔍 Источники`) + таймлайн Living Story + Opposite Sides.
pub(super) fn render_liquid_article(a: &Article) -> String {
    let bullets: Vec<String> = if !a.tldr.is_empty() {
        a.tldr.clone()
    } else if !a.evidence.is_empty() {
        a.evidence.iter().take(4).map(|e| e.claim.clone()).collect()
    } else {
        a.story
            .blocks
            .iter()
            .filter(|b| !b.text.trim().is_empty())
            .take(3)
            .map(|b| cut(b.text.trim(), 190))
            .collect()
    };

    let mut brief_html = String::from(r#"<div class="liquid-pane" data-depth="brief" hidden>"#);
    if !a.blindspot.trim().is_empty() {
        let _ = write!(
            brief_html,
            r#"<div class="box warning"><label>BLINDSPOT · СЛЕПАЯ ЗОНА</label><p>{}</p></div>"#,
            esc(&a.blindspot)
        );
    }
    brief_html.push_str(
        r#"<div class="box tldr"><label>⚡ ГЛАВНОЕ ЗА 30 СЕКУНД</label><ul class="tldr-list">"#,
    );
    for b in &bullets {
        let _ = write!(brief_html, "<li>{}</li>", esc(b));
    }
    brief_html.push_str("</ul></div>");
    if let Some(latest) = a.updates.first() {
        let _ = write!(
            brief_html,
            r#"<div class="box info"><label>ПОСЛЕДНЕЕ ОБНОВЛЕНИЕ · {}</label><p><b>{}</b> — {}</p></div>"#,
            esc(&latest.at),
            esc(&latest.headline),
            esc(&latest.body)
        );
    }
    brief_html.push_str("</div>");

    let mut full_html = String::from(r#"<div class="liquid-pane" data-depth="full">"#);
    if !a.updates.is_empty() {
        full_html.push_str(r#"<section class="story-timeline"><div class="st-head"><label>● ХРОНОЛОГИЯ ЖИВОГО СЮЖЕТА</label><span>"#);
        let _ = write!(
            full_html,
            "{}</span></div>",
            i18n::plural(a.updates.len(), ["обновление", "обновления", "обновлений"])
        );
        for u in &a.updates {
            let link = if u.source_url.trim().is_empty() {
                String::new()
            } else {
                format!(
                    r#" <a href="{}" target="_blank" rel="noreferrer">Источник ↗</a>"#,
                    esc(u.source_url.trim())
                )
            };
            let _ = write!(
                full_html,
                r#"<div class="st-item"><time>{}</time><div><b>{}</b><p>{}{link}</p></div></div>"#,
                esc(&u.at),
                esc(&u.headline),
                esc(&u.body)
            );
        }
        full_html.push_str("</section>");
    }
    full_html.push_str(&prose(a));
    if !a.perspectives.is_empty() {
        full_html.push_str(r#"<section class="opposite-wrap"><h3>Другие ракурсы · Opposite Sides</h3><div class="opposite-grid">"#);
        for p in &a.perspectives {
            let src_link = if p.url.trim().is_empty() {
                esc(&p.source)
            } else {
                format!(
                    r#"<a href="{}" target="_blank" rel="noreferrer">{} ↗</a>"#,
                    esc(p.url.trim()),
                    esc(if p.source.trim().is_empty() {
                        "Источник"
                    } else {
                        p.source.trim()
                    })
                )
            };
            let _ = write!(
                full_html,
                r#"<div class="opp-card"><label>{}</label><p>{}</p><small>{src_link}</small></div>"#,
                esc(&p.side),
                esc(&p.view)
            );
        }
        full_html.push_str("</div></section>");
    }
    full_html.push_str("</div>");

    let mut src_html = String::from(r#"<div class="liquid-pane" data-depth="sources" hidden>"#);
    if !a.evidence.is_empty() {
        src_html.push_str("<h3>Верифицированные цитаты (Evidence)</h3>");
        for (j, e) in a.evidence.iter().enumerate() {
            let src_link = a
                .sources
                .iter()
                .find(|x| x.id == e.source)
                .map(|src| {
                    format!(
                        r#"<a href="{}" target="_blank" rel="noreferrer">{} ↗</a>"#,
                        esc(&src.url),
                        esc(&src.title)
                    )
                })
                .unwrap_or_else(|| esc(&e.source));
            let _ = write!(
                src_html,
                r#"<div class="box"><label>ТЕЗИС #{}</label><p><b>{}</b></p><blockquote>{}</blockquote><small>{src_link}</small></div>"#,
                j + 1,
                esc(&e.claim),
                esc(&e.quote)
            );
        }
    }
    if !a.sources.is_empty() {
        src_html.push_str("<h3>Первоисточники</h3><ul class=\"src-list\">");
        for src in &a.sources {
            let _ = write!(
                src_html,
                r#"<li><a href="{}" target="_blank" rel="noreferrer">{} ↗</a> <small>{}</small></li>"#,
                esc(&src.url),
                esc(&src.title),
                esc(&src.date)
            );
        }
        src_html.push_str("</ul>");
    }
    src_html.push_str("</div>");

    let src_cnt = a.sources.len().max(a.evidence.len());
    format!(
        r#"<div class="liquid-wrap" data-liquid>
  <div class="liquid-bar" role="tablist" aria-label="Глубина чтения">
    <button type="button" class="liq-btn" data-depth-btn="brief" aria-pressed="false">⚡ 30 секунд</button>
    <button type="button" class="liq-btn" data-depth-btn="full" aria-pressed="true">📐 Разбор</button>
    <button type="button" class="liq-btn" data-depth-btn="sources" aria-pressed="false">🔍 Источники ({src_cnt})</button>
  </div>
  {brief_html}{full_html}{src_html}
</div>"#
    )
}

pub(super) fn heading(a: &Article) -> String {
    let fmt = a.effective_format();
    let fmt_lbl = cms::format_label_ru(fmt);
    let sig_badge = if a.significance > 0.0 {
        format!(r#"<span class="sig-badge">M {:.1}</span>"#, a.significance)
    } else {
        String::new()
    };
    let upd_badge = if !a.updates.is_empty() {
        format!(
            r#"<span class="upd-badge">↻ {}</span>"#,
            i18n::plural(a.updates.len(), ["обн.", "обн.", "обн."])
        )
    } else {
        String::new()
    };
    format!(
        r#"<div class="story-kicker"><span class="fmt-pill fmt-{fmt}">{fmt_lbl}</span>{sig_badge}{upd_badge}<label>{} &nbsp; / &nbsp; {} мин &nbsp; / &nbsp; {}</label></div><h1>{}</h1><p class="lead">{}</p>"#,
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
    atomic::write(
        std::path::Path::new(path),
        i18n::page(format!("{html}</main></html>")).as_bytes(),
        atomic::Options::default(),
    )?;
    Ok(())
}
