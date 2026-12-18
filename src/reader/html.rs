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
/// Рендерит реальную обложку статьи (если `hero_media` задан), иначе возвращает пустую строку
/// (Zero Placeholder Policy: никаких геометрических SVG-заглушек).
pub(super) fn render_hero_media_card(a: &Article, href: &str, eager: bool) -> String {
    let raw = a.hero_media.trim();
    if raw.is_empty() {
        return String::new();
    }
    let loading = if eager { "eager" } else { "lazy" };
    let (src, alt, credit) = if !raw.starts_with('/')
        && !raw.starts_with("http")
        && let Ok(Some(m)) = cms::get_media(raw)
    {
        (
            format!("/media/{}", m.id),
            if m.alt.trim().is_empty() {
                a.story.title.clone()
            } else {
                m.alt
            },
            m.credit,
        )
    } else if raw.starts_with('/') || raw.starts_with("http") {
        (raw.to_owned(), a.story.title.clone(), String::new())
    } else {
        (
            format!("/media/{raw}"),
            a.story.title.clone(),
            String::new(),
        )
    };
    let cap = if credit.trim().is_empty() {
        String::new()
    } else {
        format!(r#"<figcaption>Иллюстрация: {}</figcaption>"#, esc(credit.trim()))
    };
    format!(
        r#"<figure class="hero-art"><a href="{}" aria-label="{}"><img class="art" src="{}" alt="{}" loading="{loading}" decoding="async"></a>{cap}</figure>"#,
        esc(href),
        esc(&a.story.title),
        esc(&src),
        esc(&alt),
    )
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
    let cfg_opt = config().ok();
    let is_public_site = cfg_opt
        .as_ref()
        .is_some_and(|c| c.server.public && !c.server.token.trim().is_empty());
    let sub_form = if cfg_opt
        .as_ref()
        .and_then(|c| c.email.as_ref())
        .is_some_and(|e| e.is_ready())
    {
        r#"<form action="/subscribe" method="post" class="inline-form" data-ajax-sub style="margin-right:12px"><input type="email" name="email" required placeholder="Email для утреннего брифинга" aria-label="Подписка по почте" style="padding:5px 9px;font-size:12.5px"><button class="btn-sm">Подписаться</button><output></output></form>"#
    } else {
        ""
    };
    let saved_nav = if is_public_site {
        ""
    } else {
        r#"<a href="/saved">Полка</a>"#
    };
    let desk_header_link = if is_public_site {
        ""
    } else {
        r#"<a class="cab-link" href="/desk">Кабинет</a>"#
    };
    let desk_footer_link = if is_public_site {
        ""
    } else {
        r#"<a href="/desk">Кабинет редакции</a>"#
    };
    let cv = css_ver();
    let jv = js_ver();
    Html(i18n::page(format!(
        r##"<!doctype html><html lang="{LANG}"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="description" content="{desc_esc}"><meta property="og:title" content="{title_esc} · {NAME}"><meta property="og:description" content="{desc_esc}"><meta property="og:type" content="{og_type}"><meta property="og:site_name" content="{NAME}"><meta property="og:image" content="{og_img_esc}"><meta property="og:image:width" content="1200"><meta property="og:image:height" content="630"><meta name="twitter:card" content="summary_large_image"><meta name="twitter:image" content="{og_img_esc}">{canonical_tag}<link rel="icon" href="/favicon.svg" type="image/svg+xml"><link rel="manifest" href="/manifest.webmanifest"><link rel="alternate" type="application/rss+xml" title="{NAME} RSS" href="/feed.xml"><link rel="alternate" type="application/feed+json" title="{NAME} JSON Feed" href="/feed.json"><title>{title_esc} · {NAME}</title><script>try{{const t=localStorage.getItem('porf-theme');if(t)document.documentElement.dataset.theme=t}}catch{{}}</script><link rel="stylesheet" href="/assets/style.css?v={cv}">{ld_tag}<body id="top"><a class="skip-link" href="#main-content">Перейти к содержанию</a><header class="site-header"><div class="header-inner"><a class="brand-lockup" href="/" title="На главную"><span class="brand">{NAME}</span><span class="brand-sub">{TAGLINE_LINES}</span></a><nav class="main-nav" aria-label="Разделы"><a href="/">Сюжеты</a><a href="/digests">Дайджесты</a><a href="/entities">Сущности</a><a href="/claims">Факты</a><a href="/sources">Источники</a>{saved_nav}</nav><div class="header-tools"><form class="header-search" action="/search"><input type="search" name="q" placeholder="Поиск   /" aria-label="Поиск"></form><button id="theme-toggle" type="button" title="Светлая / Сепия / Тёмная" aria-label="Переключить тему">◐</button>{desk_header_link}</div></div></header><main id="main-content">{body}</main><footer class="site-footer"><div class="footer-inner"><div class="footer-brand"><b>{NAME}</b><span>{TAGLINE}</span></div><nav class="footer-nav">{sub_form}{page_links}<a href="/charter">Хартия</a><a href="/digests">Дайджесты</a><a href="/entities">Сущности</a><a href="/claims">Факты</a><a href="/sources">Источники</a><a href="/tags">Теги</a><a href="/authors">Авторы</a><a href="/llms.txt">llms.txt</a><a href="/feed.xml">RSS</a><a href="/feed.json">JSON Feed</a><a href="/sitemap.xml">Sitemap</a>{desk_footer_link}</nav></div></footer><script>const L={i18n_js};</script><script defer src="/assets/reader.js?v={jv}"></script></body></html>"##,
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
pub(super) fn card(d: &Connection, a: &Article, _j: usize, hero: bool) -> Result<String> {
    let m = marks(d, &a.id)?;
    let status = if m.done {
        " · Прочитано".into()
    } else if m.progress > 0 {
        format!(" · {}%", m.progress)
    } else {
        String::new()
    };
    let img_html = if !a.hero_media.trim().is_empty() {
        let src = if a.hero_media.starts_with('/') || a.hero_media.starts_with("http") {
            a.hero_media.clone()
        } else {
            format!("/media/{}", a.hero_media)
        };
        format!(
            r#"<img class="art" src="{}" alt="{}" loading="lazy" decoding="async">"#,
            esc(&src),
            esc(&a.story.title)
        )
    } else {
        String::new()
    };
    let cls = match (hero, img_html.is_empty()) {
        (true, false) => "hero",
        (true, true) => "hero no-art",
        (false, true) => "no-art",
        (false, false) => "",
    };
    Ok(format!(
        r#"<a class="card {cls}" href="{}">{img_html}<div><label>{}{} &nbsp; / &nbsp; {} мин{}</label><h2>{}</h2><p>{}</p><strong>{} &nbsp; ↗</strong></div></a>"#,
        esc(&a.canonical_path()),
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
        let fill = if *val < 0.0 { "var(--live)" } else { "var(--accent)" };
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

fn render_paragraphs(raw: &str, refs_html: &str) -> String {
    let paras: Vec<&str> = raw
        .split("\n\n")
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .collect();
    if paras.is_empty() {
        return String::new();
    }
    let last = paras.len() - 1;
    let mut out = String::new();
    for (i, p) in paras.into_iter().enumerate() {
        let suffix = if i == last { refs_html } else { "" };
        let _ = write!(out, "<p>{}{suffix}</p>", esc(p));
    }
    out
}

pub(super) fn prose(a: &Article) -> String {
    let mut s = String::new();
    let kg_claims = cms::get_story_claims(&a.id);
    for b in &a.story.blocks {
        if !b.heading.is_empty() {
            write!(s, "<h3>{}</h3>", esc(&b.heading)).unwrap()
        }
        let mut refs_html = String::new();
        for n in &b.refs {
            let idx = n.saturating_sub(1);
            let (cite_quote, cite_src, cite_url, cite_status) = if let Some(c) = kg_claims.get(idx)
            {
                let q = c.quotes.first();
                (
                    q.map(|x| x.verbatim_text.as_str())
                        .unwrap_or(c.statement.as_str()),
                    q.map(|x| x.source_title.as_str()).unwrap_or("Первоисточник"),
                    q.map(|x| x.source_url.as_str()).unwrap_or(""),
                    cms::claim_status_label_ru(&c.epistemic_status),
                )
            } else if let Some(ev) = a.evidence.get(idx) {
                let url = a
                    .sources
                    .iter()
                    .find(|x| x.id == ev.source || x.title == ev.source)
                    .map(|x| x.url.as_str())
                    .unwrap_or("");
                (
                    ev.quote.as_str(),
                    ev.source.as_str(),
                    url,
                    "Цитата первоисточника",
                )
            } else {
                ("", "", "", "")
            };
            let target_anchor = if !kg_claims.is_empty() {
                format!("#claim-{}-{n}", a.id)
            } else {
                format!("#e{}-{n}", a.id)
            };
            write!(
                refs_html,
                r##" <a class="ref" href="{target_anchor}" data-cite-quote="{}" data-cite-src="{}" data-cite-url="{}" data-cite-status="{}">{n}</a>"##,
                esc(&cut(cite_quote, 260)),
                esc(cite_src),
                esc(cite_url),
                esc(cite_status),
            )
            .unwrap();
        }
        match b.kind.as_str() {
            "news" | "view" | "opposite" | "doubt" | "update" => {
                let (label, cls) = match b.kind.as_str() {
                    "news" => ("ЧТО ПРОИЗОШЛО · ФАКТЫ", "sf-news"),
                    "view" => ("АНАЛИЗ РЕДАКЦИИ", "sf-view"),
                    "opposite" => ("ДРУГОЙ РАКУРС", "sf-opposite"),
                    "doubt" => ("ЗОНА СОМНЕНИЙ", "sf-doubt"),
                    _ => ("ОБНОВЛЕНИЕ СЮЖЕТА", "sf-update"),
                };
                let stamp = if b.lang.trim().is_empty() {
                    String::new()
                } else {
                    format!(r#" <time class="sf-time">{}</time>"#, esc(b.lang.trim()))
                };
                let body_p = render_paragraphs(&b.text, &refs_html);
                write!(
                    s,
                    r#"<section class="semaform-box {cls}"><div class="sf-head"><label>{label}</label>{stamp}</div>{body_p}</section>"#,
                )
                .unwrap();
            }
            "info" | "warning" | "tldr" => {
                let label = match b.kind.as_str() {
                    "warning" => "ВНИМАНИЕ",
                    "tldr" => "КОРОТКО",
                    _ => "СПРАВКА",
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
            "quote" => {
                write!(s, "<blockquote><p>{}{refs_html}</p></blockquote>", esc(&b.text)).unwrap();
            }
            _ => {
                s.push_str(&render_paragraphs(&b.text, &refs_html));
            }
        }
    }
    if !a.evidence.is_empty() {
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
            r#"<div class="box warning"><label>СЛЕПАЯ ЗОНА</label><p>{}</p></div>"#,
            esc(&a.blindspot)
        );
    }
    brief_html.push_str(
        r#"<div class="box tldr"><label>ГЛАВНОЕ ЗА 30 СЕКУНД</label><ul class="tldr-list">"#,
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
        full_html.push_str(r#"<section class="story-timeline"><div class="st-head"><label>ХРОНОЛОГИЯ СЮЖЕТА</label><span>"#);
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
        full_html.push_str(
            r#"<section class="opposite-wrap"><h3>Другие ракурсы</h3><div class="opposite-grid">"#,
        );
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
    let kg_claims = cms::get_story_claims(&a.id);
    if !kg_claims.is_empty() {
        src_html.push_str(r#"<h3>Проверенные факты и цитаты</h3>"#);
        for (idx, c) in kg_claims.iter().enumerate() {
            let st_lbl = cms::claim_status_label_ru(&c.epistemic_status);
            let mut q_html = String::new();
            for q in &c.quotes {
                let _ = write!(
                    q_html,
                    r#"<blockquote>«{}» — <a href="{}" target="_blank" rel="noreferrer">{} · Уровень {} ↗</a></blockquote>"#,
                    esc(&q.verbatim_text),
                    esc(&q.source_url),
                    esc(&q.source_title),
                    q.source_tier,
                );
            }
            let _ = write!(
                src_html,
                r#"<div class="claim-row claim-{}" id="claim-{}-{}"><div class="claim-meta"><span class="fmt-pill claim-st-{}">{st_lbl}</span><span>Факт #{}</span></div><p><b>{}</b></p>{q_html}</div>"#,
                esc(&c.epistemic_status),
                esc(&a.id),
                idx + 1,
                esc(&c.epistemic_status),
                idx + 1,
                esc(&c.statement),
            );
        }
    } else if !a.evidence.is_empty() {
        src_html.push_str("<h3>Подтверждённые цитаты</h3>");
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

    let src_cnt = a.sources.len().max(kg_claims.len()).max(a.evidence.len());
    format!(
        r#"<div class="liquid-wrap" data-liquid>
  <div class="liquid-bar" role="group" aria-label="Глубина чтения">
    <button type="button" class="liq-btn" data-depth-btn="brief" aria-pressed="false">30 секунд</button>
    <button type="button" class="liq-btn" data-depth-btn="full" aria-pressed="true">Разбор</button>
    <button type="button" class="liq-btn" data-depth-btn="sources" aria-pressed="false">Источники ({src_cnt})</button>
  </div>
  {brief_html}{full_html}{src_html}
</div>"#
    )
}

pub(super) fn heading(a: &Article) -> String {
    let fmt = a.effective_format();
    let fmt_lbl = cms::format_label_ru(fmt);
    let norm_sig = cms::normalize_significance(a.significance);
    let sig_badge = if norm_sig > 0.0 {
        format!(
            r#"<span class="sig-badge" title="Индекс значимости события (0–10)">M {:.1}</span>"#,
            norm_sig
        )
    } else {
        String::new()
    };
    let upd_badge = if !a.updates.is_empty() {
        format!(
            r#"<span class="upd-badge">{}</span>"#,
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
