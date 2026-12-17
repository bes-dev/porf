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

// =============================== ENTITY PAGES (Particle-style) ===============================

pub(super) fn entities_index_page() -> Result<Html<String>> {
    let entities = cms::list_entities(120)?;
    let c = config().ok();
    let niche = c
        .as_ref()
        .map(|cfg| cfg.domain.niche.trim().to_owned())
        .unwrap_or_default();
    let sub = if niche.is_empty() {
        "Ключевые компании, модели, протоколы и технологии издания".to_owned()
    } else {
        format!("Граф ключевых сущностей ниши: {niche}")
    };
    let mut s = format!(
        r#"<div class="line"><a class="back" href="/">← Лента сюжетов</a></div><h1>Сущности домена</h1><p class="lead">{}</p>"#,
        esc(&sub)
    );
    if entities.is_empty() {
        s.push_str(r#"<div class="cab-card" style="margin-top:16px"><p class="muted-sm">Сущности появляются автоматически по мере публикации Живых Сюжетов и сигналов (через MCP <code>porf_upsert_entity</code> / <code>porf_link_entities</code>).</p></div>"#);
    } else {
        s.push_str(
            r#"<div class="ent-directory-bar">
  <div class="feed-tabs" id="ent-kind-tabs">
    <button type="button" class="feed-tab" data-ent-kind="all" aria-pressed="true">Все</button>
    <button type="button" class="feed-tab" data-ent-kind="company" aria-pressed="false">Компании</button>
    <button type="button" class="feed-tab" data-ent-kind="model" aria-pressed="false">Модели</button>
    <button type="button" class="feed-tab" data-ent-kind="protocol" aria-pressed="false">Протоколы</button>
    <button type="button" class="feed-tab" data-ent-kind="repo" aria-pressed="false">Репо</button>
    <button type="button" class="feed-tab" data-ent-kind="regulation" aria-pressed="false">Регуляторы</button>
    <button type="button" class="feed-tab" data-ent-kind="concept" aria-pressed="false">Темы</button>
  </div>
  <input id="ent-search" type="search" placeholder="Фильтр сущностей…" aria-label="Поиск сущностей" style="min-width:210px">
</div>
<div class="ent-grid" id="ent-grid">"#,
        );
        for e in &entities {
            let initial = e
                .name
                .chars()
                .next()
                .unwrap_or('◆')
                .to_uppercase()
                .to_string();
            let _ = write!(
                s,
                r#"<a class="ent-card" data-kind="{}" data-name="{}" href="/entity/{}"><div class="ent-card-head"><span class="ent-mono">{}</span><span class="fmt-pill fmt-deep">{}</span></div><h3>{}</h3><p>{}</p><div class="sc-foot"><span>{}</span><span>Досье →</span></div></a>"#,
                esc(&e.kind),
                esc(&e.name.to_lowercase()),
                esc(&e.slug),
                esc(&initial),
                esc(&e.kind),
                esc(&e.name),
                esc(&cut(&e.summary, 115)),
                i18n::plural(e.count, ["сюжет", "сюжета", "сюжетов"]),
            );
        }
        s.push_str("</div>");
    }
    Ok(shell("Сущности домена", s))
}

pub(super) fn entity_page(slug: &str) -> Result<Html<String>> {
    let ent = cms::get_entity(slug)?.with_context(|| format!("Сущность '{slug}' не найдена"))?;
    let items = cms::articles_by_entity(&ent.slug, 50)?;
    let now = pulse::now();
    let name_low = ent.name.to_lowercase();
    let wire_hits: Vec<_> = pulse::items(now - 30 * 86400, now + 60)
        .unwrap_or_default()
        .into_iter()
        .filter(|w| {
            w.title.to_lowercase().contains(&name_low) || w.text.to_lowercase().contains(&name_low)
        })
        .take(12)
        .collect();
    let mut wire_html = String::new();
    if wire_hits.is_empty() {
        wire_html.push_str(
            r#"<p class="muted-sm">Свежих упоминаний в Пульсе за 30 дней не найдено.</p>"#,
        );
    } else {
        for w in &wire_hits {
            let _ = write!(
                wire_html,
                r#"<a class="sig-row" href="{}" target="_blank" rel="noreferrer"><div><b>{}</b><small>{} · {}</small></div></a>"#,
                esc(&w.url),
                esc(&w.title),
                esc(&w.source),
                esc(&pulse::datetime(w.at)),
            );
        }
    }
    let summary_html = if ent.summary.trim().is_empty() {
        String::new()
    } else {
        format!(
            r#"<p class="lead" style="margin:6px 0 0">{}</p>"#,
            esc(&ent.summary)
        )
    };
    let initial = ent
        .name
        .chars()
        .next()
        .unwrap_or('◆')
        .to_uppercase()
        .to_string();
    let s = format!(
        r#"<div class="line"><a class="back" href="/entities">← Все сущности</a></div>
<section class="ent-hero">
  <span class="ent-mono">{}</span>
  <div>
    <span class="fmt-pill fmt-deep">◆ {}</span>
    <h1 style="margin:6px 0 2px">{}</h1>
    {summary_html}
    <div class="dr-stats" style="margin-top:10px"><span><b>{}</b> {}</span><span>·</span><span><b>{}</b> упоминаний в Пульсе</span></div>
  </div>
</section>
<div class="ent-dossier">
  <div><h2>Живые сюжеты и разборы</h2>{}</div>
  <aside class="cab-card"><h3>Радар Пульса (30д)</h3><div class="sig-list">{wire_html}</div></aside>
</div>"#,
        esc(&initial),
        esc(&ent.kind),
        esc(&ent.name),
        items.len(),
        i18n::plural(items.len(), ["сюжет", "сюжета", "сюжетов"])
            .split_whitespace()
            .last()
            .unwrap_or("сюжетов"),
        wire_hits.len(),
        render_summary_list(&items),
    );
    Ok(shell_meta(
        PageMeta {
            title: &ent.name,
            description: if ent.summary.is_empty() {
                &ent.name
            } else {
                &ent.summary
            },
            url_path: &format!("/entity/{}", ent.slug),
            og_type: "website",
            json_ld: None,
        },
        s,
    ))
}

// =============================== DIGESTS (Zero-LLM Packaging) ===============================

pub(super) fn digests_index_page() -> Result<Html<String>> {
    let digests = cms::list_digests(40)?;
    let mut s = String::from(
        r#"<div class="line"><a class="back" href="/">← Лента сюжетов</a><a class="back" href="/archive">Архив выпусков</a></div><h1>Дайджесты и брифинги</h1><p class="lead">Короткие утренние и недельные сводки лучших живых сюжетов и сигналов — без шума.</p>"#,
    );
    if digests.is_empty() {
        s.push_str(r#"<div class="cab-card" style="margin-top:16px"><p class="muted-sm">Дайджестов пока нет — агенты или редактор могут собрать брифинг в 1 клик через <code>porf_build_digest</code> или <code>POST /api/v1/digests</code>.</p></div>"#);
    } else {
        s.push_str(r#"<div class="digest-grid">"#);
        for dig in &digests {
            let (kind_lbl, cls) = if dig.kind == "weekly" {
                ("Срез недели", "fmt-deep")
            } else {
                ("Утренний брифинг", "fmt-story")
            };
            let _ = write!(
                s,
                r#"<a class="digest-card" href="/digest/{}"><div class="sc-top"><span class="fmt-pill {cls}">{kind_lbl}</span><span>{}</span></div><h3>{}</h3><p>{}</p><div class="sc-foot"><span>{}</span><span>Открыть →</span></div></a>"#,
                esc(&dig.slug),
                esc(&pulse::datetime(dig.created_at)),
                esc(&dig.title),
                esc(&cut(&dig.intro, 140)),
                i18n::plural(dig.article_ids.len(), ["сюжет", "сюжета", "сюжетов"]),
            );
        }
        s.push_str("</div>");
    }
    Ok(shell("Дайджесты", s))
}

pub(super) fn digest_page(slug: &str) -> Result<Html<String>> {
    let dig = cms::get_digest(slug)?.with_context(|| format!("Дайджест '{slug}' не найден"))?;
    let kind_lbl = if dig.kind == "weekly" {
        "СРЕЗ НЕДЕЛИ"
    } else {
        "УТРЕННИЙ БРИФИНГ"
    };
    let s = format!(
        r#"<div class="line"><a class="back" href="/digests">← Все дайджесты</a><button type="button" class="btn-sm" data-copy-text="{}">⎘ Копировать Markdown</button></div><article><div class="story-kicker"><span class="fmt-pill fmt-story">{kind_lbl}</span><label>{} · {}</label></div><h1>{}</h1>{}</article>"#,
        esc(&dig.markdown),
        esc(&pulse::datetime(dig.created_at)),
        i18n::plural(dig.article_ids.len(), ["сюжет", "сюжета", "сюжетов"]),
        esc(&dig.title),
        dig.html
    );
    Ok(shell_meta(
        PageMeta {
            title: &dig.title,
            description: &dig.intro,
            url_path: &format!("/digest/{}", dig.slug),
            og_type: "article",
            json_ld: None,
        },
        s,
    ))
}
