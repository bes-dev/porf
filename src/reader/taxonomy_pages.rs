//! Публичные страницы таксономии: `/tags`, `/tag/{slug}`, `/series/{slug}`, `/authors`, `/author/{slug}`.

use super::*;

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
