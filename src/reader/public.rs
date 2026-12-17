//! Публичные и читательские страницы: выпуск, архив/поиск/полка, чтение статьи, эссеисты и записная книжка.

use super::*;

pub(super) fn issue_page(n: i64) -> Result<Html<String>> {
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
pub(super) fn listing(mode: &str, q: &str) -> Result<Html<String>> {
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
pub(super) fn reading(id: &str, is_admin: bool) -> Result<Html<String>> {
    reading_inner(id, is_admin, false)
}

pub(super) fn reading_by_slug(slug: &str, is_admin: bool) -> Result<Html<String>> {
    let Some((_, _, art)) = find_article_by_slug(slug)? else {
        bail!("Статья не найдена");
    };
    reading_inner(&art.id, is_admin, false)
}

pub(super) fn preview_article(id: &str, sig: &str) -> Result<Html<String>> {
    ensure!(
        cms::verify_preview_token(id, sig),
        "Недействительная ссылка предпросмотра"
    );
    reading_inner(id, false, true)
}

pub(super) fn static_page(slug: &str) -> Result<Html<String>> {
    let Some(p) = cms::get_page(slug)? else {
        bail!("Страница не найдена");
    };
    record_pageview(&format!("/p/{}", p.slug), &p.title);
    let body = format!(
        r#"<div class="line"><a class="back" href="/">← Главная</a></div><article class="static-page"><h1>{}</h1>{}</article>"#,
        esc(&p.title),
        cms::render_markdown(&p.body_md)
    );
    Ok(shell_meta(
        PageMeta {
            title: &p.title,
            description: if p.description.is_empty() {
                &p.title
            } else {
                &p.description
            },
            url_path: &format!("/p/{}", p.slug),
            og_type: "website",
            json_ld: None,
        },
        body,
    ))
}

fn reading_inner(id: &str, is_admin: bool, is_preview: bool) -> Result<Html<String>> {
    let d = db()?;
    let all = archive()?;
    for (n, i) in &all {
        let Some((j, a)) = i.articles.iter().enumerate().find(|(_, a)| a.id == id) else {
            continue;
        };
        if !a.is_public() && !is_admin && !is_preview {
            bail!("Статья не найдена");
        }
        if !is_preview {
            record_pageview(&a.canonical_path(), &a.story.title);
        }
        let status_banner = if !a.is_public() || is_preview {
            let st = cms::normalize_status(&a.status);
            let sched = if a.publish_at.is_empty() {
                String::new()
            } else {
                format!(" · публикация {}", esc(&a.publish_at))
            };
            format!(
                r#"<div class="box warning"><label>ПРЕДПРОСМОТР · СТАТУС: {}</label><p>Эта статья не отображается публично{sched}.</p></div>"#,
                esc(&st.to_uppercase())
            )
        } else {
            String::new()
        };
        let taxonomy = cms::get_article_taxonomy(id).unwrap_or_default();
        let author_obj = if !taxonomy.author_slug.is_empty() {
            cms::get_author(&taxonomy.author_slug).ok().flatten()
        } else {
            None
        };
        let series_obj = if !taxonomy.series_slug.is_empty() {
            cms::get_series(&taxonomy.series_slug).ok().flatten()
        } else {
            None
        };
        let mut tax_bar = String::new();
        if let Some(ref au) = author_obj {
            let _ = write!(
                tax_bar,
                r#"<a class="tax-pill tax-author" href="/author/{}">{}</a>"#,
                esc(&au.slug),
                esc(&au.name)
            );
        }
        if let Some(ref ser) = series_obj {
            let _ = write!(
                tax_bar,
                r#"<a class="tax-pill tax-series" href="/series/{}">Серия: {}</a>"#,
                esc(&ser.slug),
                esc(&ser.title)
            );
        }
        for tag in &taxonomy.tags {
            let _ = write!(
                tax_bar,
                r#"<a class="tax-pill" href="/tag/{}">#{}</a>"#,
                esc(&tag.slug),
                esc(&tag.name)
            );
        }
        let tax_html = if tax_bar.is_empty() {
            String::new()
        } else {
            format!(
                r#"<div class="tax-bar" style="display:flex;flex-wrap:wrap;gap:6px;margin:8px 0 14px">{tax_bar}</div>"#
            )
        };
        let hero_html = if !a.hero_media.trim().is_empty() {
            if !a.hero_media.starts_with('/')
                && !a.hero_media.starts_with("http")
                && let Ok(Some(m)) = cms::get_media(&a.hero_media)
            {
                cms::render_media_figure(&m)
            } else {
                let src = if a.hero_media.starts_with('/') || a.hero_media.starts_with("http") {
                    a.hero_media.clone()
                } else {
                    format!("/media/{}", a.hero_media)
                };
                format!(
                    r#"<figure class="art-figure hero-figure"><img src="{}" alt="{}" loading="lazy" decoding="async" style="width:100%;max-height:460px;object-fit:cover;border-radius:8px"/></figure>"#,
                    esc(&src),
                    esc(&a.story.title)
                )
            }
        } else {
            art(j, id)
        };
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
                r##"<a class="back" href="/issue/{n}">← Номер {n:03} &nbsp; / &nbsp; {}</a>{status_banner}<article data-id="{id}" data-progress="{}">{}<div class="actions">"##,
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
                r##"<button data-op="exemplar" aria-pressed="false" data-on="✓ В эталонах стиля" data-off="✦ В эталоны стиля">✦ В эталоны стиля</button><a href="#notes">Заметки ↓</a><a href="/desk/edit/{id}">Править</a></div>{tax_html}{}{}{corr_box}</article><section id="notes"><h3>На полях</h3>"##,
                hero_html,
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
                r##"<a class="back" href="/issue/{n}">← Номер {n:03} &nbsp; / &nbsp; {}</a>{status_banner}<article>{}{tax_html}{}{}{corr_box}</article>"##,
                esc(&i.title),
                heading(a),
                hero_html,
                prose(a)
            )
        };
        for (_, other) in &all {
            for o in &other.articles {
                if o.id != id && o.is_public() && o.thread == a.thread {
                    write!(
                        s,
                        "<p>По теме · <a href={}>{}</a></p>",
                        esc(&o.canonical_path()),
                        esc(&o.story.title)
                    )?
                }
            }
        }
        if let Some(next) = i.articles.get(j + 1).filter(|n| n.is_public()) {
            write!(
                s,
                "<h3>Далее в номере</h3>{}",
                card(&d, next, j + 1, false)?
            )?;
        }
        if let Ok(rel) = cms::related_articles(id, &a.section, 4)
            && !rel.is_empty()
        {
            s.push_str(
                r#"<section class="related-cms"><h3>Читайте также</h3><div class="sec-row">"#,
            );
            for r in rel {
                let _ = write!(
                    s,
                    r#"<a class="sec-card" href="{}"><label>{} · № {:03}</label><h4>{}</h4><p>{}</p></a>"#,
                    esc(&r.href()),
                    esc(&r.section),
                    r.issue_num,
                    esc(&r.title),
                    esc(&cut(&r.lead, 110))
                );
            }
            s.push_str("</div></section>");
        }
        s.push_str(&front::related(
            id,
            Some(&a.section),
            i.articles.get(j + 1).map(|a| a.id.as_str()),
            &format!("{} {} {}", a.section, a.story.title, a.story.lead),
        )?);
        let base = public_base();
        let canonical = a.canonical_path();
        let seo_t = if a.seo_title.is_empty() {
            a.story.title.as_str()
        } else {
            a.seo_title.as_str()
        };
        let seo_d = if a.seo_description.is_empty() {
            a.story.lead.as_str()
        } else {
            a.seo_description.as_str()
        };
        let og_img_url = if !a.hero_media.trim().is_empty() {
            if a.hero_media.starts_with("http") {
                a.hero_media.clone()
            } else if a.hero_media.starts_with('/') {
                format!("{base}{}", a.hero_media)
            } else {
                format!("{base}/media/{}", a.hero_media)
            }
        } else {
            format!("{base}/og/{}.png", a.id)
        };
        let author_ld = if let Some(ref au) = author_obj {
            json!({
                "@type": "Person",
                "name": au.name,
                "url": format!("{base}/author/{}", au.slug),
                "jobTitle": au.role
            })
        } else {
            json!({ "@type": "Person", "name": profile::get().persona })
        };
        let ld = json!({
            "@context": "https://schema.org",
            "@type": "NewsArticle",
            "headline": seo_t,
            "description": seo_d,
            "image": og_img_url,
            "datePublished": i.date,
            "dateModified": if a.updated_at.is_empty() { i.date.as_str() } else { a.updated_at.as_str() },
            "articleSection": a.section,
            "keywords": taxonomy.tags.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(),
            "author": author_ld,
            "publisher": {
                "@type": "Organization",
                "name": profile::get().name,
                "logo": { "@type": "ImageObject", "url": format!("{base}/og/site.png") }
            },
            "mainEntityOfPage": format!("{base}{canonical}"),
        })
        .to_string();
        return Ok(shell_meta(
            PageMeta {
                title: seo_t,
                description: seo_d,
                url_path: &canonical,
                og_type: "article",
                json_ld: Some(ld),
            },
            s,
        ));
    }
    bail!("Статья не найдена")
}
pub(super) fn ideas_panel() -> Result<String> {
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
#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct Filter {
    author: String,
    ready: bool,
}
pub(super) fn essays_page(filter: Filter) -> Result<Html<String>> {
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
pub(super) fn render_post(text: &str) -> String {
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
pub(super) fn essay_page(id: &str) -> Result<Html<String>> {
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
pub(super) fn notebook() -> Result<Html<String>> {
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

fn render_summary_list(items: &[cms::ArticleSummary]) -> String {
    if items.is_empty() {
        return "<p>Пока нет опубликованных материалов.</p>".into();
    }
    let mut s = String::new();
    for a in items {
        let _ = write!(
            s,
            r#"<a class="row" href="{}"><time>{}</time><div><span>{} · № {:03}</span><h3>{}</h3><p>{}</p></div><small>Читать ↗</small></a>"#,
            esc(&a.href()),
            day(&a.date),
            esc(&a.section),
            a.issue_num,
            esc(&a.title),
            esc(&cut(&a.lead, 150))
        );
    }
    s
}

pub(super) fn tags_index_page() -> Result<Html<String>> {
    let tags = cms::list_tags_with_counts()?;
    let series = cms::list_series()?;
    let mut s = String::from(
        r#"<div class="line"><a class="back" href="/">← Главная</a></div><h1>Теги и сюжетные серии</h1>"#,
    );
    if !series.is_empty() {
        s.push_str(r#"<h2>Серии и спецпроекты</h2><div class="sec-row">"#);
        for ser in &series {
            let _ = write!(
                s,
                r#"<a class="sec-card" href="/series/{}"><label>{}</label><h3>{}</h3><p>{}</p></a>"#,
                esc(&ser.slug),
                i18n::plural(ser.count, ["материал", "материала", "материалов"]),
                esc(&ser.title),
                esc(&cut(&ser.description, 120))
            );
        }
        s.push_str("</div>");
    }
    s.push_str(
        r#"<h2>Облако тегов</h2><div style="display:flex;flex-wrap:wrap;gap:8px;margin-top:10px">"#,
    );
    if tags.is_empty() {
        s.push_str("<p>Теги пока не добавлены. Их можно назначить в редакторе статьи или в Кабинете → Таксономия.</p>");
    } else {
        for t in tags {
            let _ = write!(
                s,
                r#"<a class="tax-pill" href="/tag/{}">#{} <small style="opacity:.7">({})</small></a>"#,
                esc(&t.slug),
                esc(&t.name),
                t.count
            );
        }
    }
    s.push_str("</div>");
    Ok(shell("Теги и серии", s))
}

pub(super) fn tag_page(slug: &str) -> Result<Html<String>> {
    let tags = cms::list_tags_with_counts()?;
    let tag = tags
        .into_iter()
        .find(|t| t.slug == slug)
        .with_context(|| format!("Тег '{slug}' не найден"))?;
    let items = cms::articles_by_tag(&tag.slug, 50)?;
    let desc = if tag.description.is_empty() {
        String::new()
    } else {
        format!("<p>{}</p>", esc(&tag.description))
    };
    let s = format!(
        r#"<div class="line"><a class="back" href="/tags">← Все теги</a></div><h1>#{}</h1>{desc}{}"#,
        esc(&tag.name),
        render_summary_list(&items)
    );
    Ok(shell_meta(
        PageMeta {
            title: &format!("#{}", tag.name),
            description: if tag.description.is_empty() {
                &tag.name
            } else {
                &tag.description
            },
            url_path: &format!("/tag/{}", tag.slug),
            og_type: "website",
            json_ld: None,
        },
        s,
    ))
}

pub(super) fn series_page(slug: &str) -> Result<Html<String>> {
    let ser = cms::get_series(slug)?.with_context(|| format!("Серия '{slug}' не найдена"))?;
    let items = cms::articles_by_series(&ser.slug, 50)?;
    let cover = if !ser.cover_media_id.is_empty()
        && let Ok(Some(m)) = cms::get_media(&ser.cover_media_id)
    {
        cms::render_media_figure(&m)
    } else {
        String::new()
    };
    let s = format!(
        r#"<div class="line"><a class="back" href="/tags">← Все серии и теги</a></div><h1>{}</h1><p>{}</p>{cover}{}"#,
        esc(&ser.title),
        esc(&ser.description),
        render_summary_list(&items)
    );
    Ok(shell_meta(
        PageMeta {
            title: &ser.title,
            description: if ser.description.is_empty() {
                &ser.title
            } else {
                &ser.description
            },
            url_path: &format!("/series/{}", ser.slug),
            og_type: "website",
            json_ld: None,
        },
        s,
    ))
}

pub(super) fn authors_index_page() -> Result<Html<String>> {
    let authors = cms::list_authors()?;
    let mut s = String::from(
        r#"<div class="line"><a class="back" href="/">← Главная</a></div><h1>Авторы и редакция</h1><div class="sec-row">"#,
    );
    for a in authors {
        let badge = if a.is_ai {
            "AI-редакция"
        } else {
            "Автор"
        };
        let _ = write!(
            s,
            r#"<a class="sec-card" href="/author/{}"><label>{badge} · {}</label><h3>{}</h3><p>{}</p></a>"#,
            esc(&a.slug),
            i18n::plural(a.count, ["материал", "материала", "материалов"]),
            esc(&a.name),
            esc(&cut(&a.bio, 130))
        );
    }
    s.push_str("</div>");
    Ok(shell("Авторы", s))
}

pub(super) fn author_page(slug: &str) -> Result<Html<String>> {
    let a = cms::get_author(slug)?.with_context(|| format!("Автор '{slug}' не найден"))?;
    let items = cms::articles_by_author(&a.slug, 50)?;
    let base = public_base();
    let ld = json!({
        "@context": "https://schema.org",
        "@type": "Person",
        "name": a.name,
        "jobTitle": a.role,
        "description": a.bio,
        "url": format!("{base}/author/{}", a.slug),
    })
    .to_string();
    let badge = if a.is_ai {
        "AI-редакция"
    } else {
        "Редакция"
    };
    let s = format!(
        r#"<div class="line"><a class="back" href="/authors">← Все авторы</a></div><div class="box"><label>{badge} · {}</label><h1 style="margin:4px 0 8px">{}</h1><p style="margin:0">{}</p></div><h2>Материалы</h2>{}"#,
        esc(&a.role),
        esc(&a.name),
        esc(&a.bio),
        render_summary_list(&items)
    );
    Ok(shell_meta(
        PageMeta {
            title: &a.name,
            description: if a.bio.is_empty() { &a.name } else { &a.bio },
            url_path: &format!("/author/{}", a.slug),
            og_type: "profile",
            json_ld: Some(ld),
        },
        s,
    ))
}
