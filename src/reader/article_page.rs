//! Страница чтения статьи (`/read/{id}`, `/a/{slug}`), подписанный предпросмотр и статические страницы `/p/{slug}`.

use super::*;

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
        for ent in cms::get_article_entities(id).unwrap_or_default() {
            let _ = write!(
                tax_bar,
                r#"<a class="tax-pill entity-pill" href="/entity/{}">◆ {}</a>"#,
                esc(&ent.slug),
                esc(&ent.name)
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
        let answered_qa = {
            let mut qa_html = String::new();
            if let Ok(mut q) = d.prepare(
                "SELECT note, answer FROM notes WHERE id=? AND answer<>'' ORDER BY n DESC LIMIT 10",
            ) && let Ok(rows) = q.query_map([id], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            }) {
                for (question, answer) in rows.flatten() {
                    let _ = write!(
                        qa_html,
                        r#"<div class="qa-item"><b>В: {}</b><p>{}</p></div>"#,
                        esc(&question),
                        esc(&answer)
                    );
                }
            }
            format!(
                r#"<section class="story-qa" id="story-qa"><h3>Вопросы по сюжету</h3>{qa_html}<form id="story-ask-form" action="/a/{}/ask" method="post" class="inline-form" style="margin-top:10px"><input name="question" required maxlength="600" placeholder="Задайте вопрос по первоисточникам этого сюжета…"><button class="btn-sm btn-primary">Спросить агента</button><output></output></form></section>"#,
                esc(&a.effective_slug())
            )
        };
        let liquid_body = render_liquid_article(a);
        let mut s = if is_admin {
            let m = marks(&d, id)?;
            let mut out = format!(
                r##"<div class="line"><a class="back" href="/">← Лента сюжетов</a><a class="back" href="/issue/{n}">Выпуск № {n:03}</a></div>{status_banner}<article data-id="{id}" data-progress="{}">{}<div class="actions">"##,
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
                r##"<button data-op="exemplar" aria-pressed="false" data-on="✓ В эталонах стиля" data-off="✦ В эталоны стиля">✦ В эталоны стиля</button><a href="#notes">Заметки ↓</a><a href="/desk/edit/{id}">Править</a></div>{tax_html}{}{}{corr_box}{answered_qa}</article><section id="notes"><h3>На полях</h3>"##,
                hero_html, liquid_body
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
                r##"<div class="line"><a class="back" href="/">← Лента сюжетов</a><a class="back" href="/digests">Дайджесты</a></div>{status_banner}<article>{}{tax_html}{}{}{corr_box}{answered_qa}</article>"##,
                heading(a),
                hero_html,
                liquid_body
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
