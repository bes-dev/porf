//! Страница чтения статьи (`/read/{id}`, `/a/{slug}`), подписанный предпросмотр и статические страницы `/p/{slug}`.

use super::*;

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
    let Some((n, i, a)) = find_article(id)? else {
        bail!("Статья не найдена");
    };
    let _ = 0usize;
    {
        let a = &a;
        let i = &i;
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
        let entities = cms::get_article_entities(id).unwrap_or_default();
        for ent in &entities {
            let _ = write!(
                tax_bar,
                r#"<a class="tax-pill entity-pill" href="/entity/{}">{}</a>"#,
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
            String::new()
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
                "SELECT note, answer FROM notes WHERE id=? ORDER BY n DESC LIMIT 12",
            ) && let Ok(rows) = q.query_map([id], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            }) {
                for (question, answer) in rows.flatten() {
                    if answer.trim().is_empty() {
                        let _ = write!(
                            qa_html,
                            r#"<div class="qa-item qa-pending"><b>В: {}</b><p>Вопрос в обработке — редакция проверяет первоисточники.</p></div>"#,
                            esc(&question),
                        );
                    } else {
                        let _ = write!(
                            qa_html,
                            r#"<div class="qa-item"><b>В: {}</b><p>{}</p></div>"#,
                            esc(&question),
                            esc(&answer)
                        );
                    }
                }
            }
            format!(
                r#"<section class="story-qa" id="story-qa"><h3>Вопросы по сюжету</h3><p class="muted-sm">Задайте уточняющий вопрос — редакция ответит строго по верифицированным первоисточникам этого сюжета.</p>{qa_html}<form id="story-ask-form" action="/a/{}/ask" method="post"><div class="qa-form-row"><input name="question" required maxlength="600" placeholder="Задайте вопрос по фактам или первоисточникам сюжета…"><button class="btn-sm btn-primary">Спросить редакцию</button></div><output></output></form></section>"#,
                esc(&a.effective_slug())
            )
        };
        let liquid_body = render_liquid_article(a);
        let ver = cms::article_version(id).unwrap_or(1);
        let passport = cms::story_epistemic_passport(id);
        let story_claims = cms::get_story_claims(id);
        let quote_cnt: usize = story_claims
            .iter()
            .map(|c| c.quotes.len())
            .sum::<usize>()
            .max(a.evidence.len());
        let src_cnt = a
            .sources
            .len()
            .max(story_claims.len())
            .max(a.evidence.len());
        let passport_rows = if passport.total_claims > 0 {
            format!(
                r#"<span>Статус проверки</span><b>{}</b><span>Проверено фактов</span><b>{} / {}</b><span>Первоисточники (Ур. 1)</span><b>{}</b><span>Доменов</span><b>{}</b>"#,
                esc(&passport.overall_status),
                passport.verified_claims,
                passport.total_claims,
                passport.tier1_sources,
                passport.unique_domains,
            )
        } else {
            format!(r#"<span>Источники</span><b>{}</b>"#, a.sources.len())
        };
        let norm_sig = cms::normalize_significance(a.significance);
        let sig_row = if norm_sig > 0.0 {
            let pct = (norm_sig * 10.0).clamp(5.0, 100.0);
            format!(
                r#"<div class="rail-kv"><span>Значимость</span><b>M {:.1} / 10</b></div><div class="sig-meter"><i style="width:{pct:.0}%"></i></div>"#,
                norm_sig
            )
        } else {
            String::new()
        };
        let upd_row = if !a.updates.is_empty() {
            format!(r#"<span>Обновлений</span><b>{}</b>"#, a.updates.len())
        } else {
            String::new()
        };
        let rail_entities = if entities.is_empty() {
            String::new()
        } else {
            let links: String = entities
                .iter()
                .map(|e| {
                    format!(
                        r#"<a class="entity-link" href="/entity/{}">{}</a>"#,
                        esc(&e.slug),
                        esc(&e.name)
                    )
                })
                .collect();
            format!(
                r#"<div class="rail-card"><label>Сущности сюжета</label><div class="entity-index">{links}</div></div>"#
            )
        };
        let md_path = format!("/a/{}.md", a.effective_slug());
        let m = if is_admin {
            marks(&d, id)?
        } else {
            Marks::default()
        };
        let admin_rail_acts = if is_admin {
            let mut acts = String::new();
            for (op, on, title, active) in [
                ("star", m.star, "На полку", "На полке"),
                ("done", m.done, "Отметить прочитанным", "Прочитано"),
                ("follow", m.follow, "Следить за сюжетом", "Слежу за сюжетом"),
            ] {
                let _ = write!(
                    acts,
                    r#"<button type="button" data-op="{op}" aria-pressed="{on}" data-on="{active}" data-off="{title}">{}</button>"#,
                    if on { active } else { title }
                );
            }
            let _ = write!(
                acts,
                r##"<button type="button" data-op="exemplar" aria-pressed="false" data-on="В эталонах стиля" data-off="В эталоны стиля">В эталоны стиля</button><a href="/desk/edit/{id}"><span>Править сюжет</span><span>→</span></a>"##
            );
            acts
        } else {
            String::new()
        };

        let story_rail = format!(
            r##"<aside class="story-rail" aria-label="Панель сюжета">
  <div class="rail-card">
    <label>Глубина чтения</label>
    <div class="rail-depth">
      <button type="button" class="liq-btn" data-depth-btn="brief" aria-pressed="false"><span>30 секунд</span><kbd>1</kbd></button>
      <button type="button" class="liq-btn" data-depth-btn="full" aria-pressed="true"><span>Разбор</span><kbd>2</kbd></button>
      <button type="button" class="liq-btn" data-depth-btn="sources" aria-pressed="false"><span>Источники ({src_cnt})</span><kbd>3</kbd></button>
    </div>
  </div>
  <div class="rail-card">
    <label>Паспорт достоверности</label>
    {sig_row}
    <div class="rail-kv">
      <span>Формат</span><b>{}</b>
      {passport_rows}
      <span>Цитат в архиве</span><b>{}</b>
      {upd_row}
      <span>Версия</span><b>v{ver}</b>
    </div>
  </div>
  {rail_entities}
  <div class="rail-card">
    <label>Действия</label>
    <div class="rail-acts">
      <button type="button" data-copy-md="{}"><span>Копировать Markdown</span><span>.md</span></button>
      <a href="#story-qa"><span>Вопросы по сюжету</span><span>↓</span></a>
      {admin_rail_acts}
    </div>
  </div>
</aside>"##,
            cms::format_label_ru(a.effective_format()),
            quote_cnt,
            esc(&md_path),
        );

        let _ = n;
        let mut s = if is_admin {
            let mut out = format!(
                r##"<div class="read-progress" id="read-progress"></div><div class="line"><a class="back" href="/">← Лента сюжетов</a><a class="back" href="/digests">Дайджесты</a></div>{status_banner}<div class="story-shell"><div class="story-main"><article data-id="{id}" data-progress="{}">{}{tax_html}{}{}{corr_box}{answered_qa}</article><details class="ed-notes-wrap"><summary>Редакторские заметки на полях и уроки стиля</summary><section id="notes">"##,
                m.progress,
                heading(a),
                hero_html,
                liquid_body
            );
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
            out.push_str(r#"<form id="note"><textarea name="quote" placeholder="Выделите фрагмент статьи или вставьте цитату" maxlength="4000"></textarea><textarea name="note" placeholder="Редакторская заметка или урок по стилю" required maxlength="2000"></textarea><button value="note">Сохранить заметку</button> <button value="anti">Урок по стилю</button><output></output></form></section></details></div>"#);
            out.push_str(&story_rail);
            out.push_str(r#"</div><button id="clip" hidden>На поля ↘</button>"#);
            out
        } else {
            format!(
                r##"<div class="read-progress" id="read-progress"></div><div class="line"><a class="back" href="/">← Лента сюжетов</a><a class="back" href="/digests">Дайджесты</a></div>{status_banner}<div class="story-shell"><div class="story-main"><article data-id="{id}">{}{tax_html}{}{}{corr_box}{answered_qa}</article></div>{story_rail}</div>"##,
                heading(a),
                hero_html,
                liquid_body
            )
        };
        if !a.thread.is_empty()
            && let Ok(mut st) = d.prepare(
                "SELECT slug, title FROM articles WHERE thread=?1 AND id<>?2 AND status='published' ORDER BY updated_ts DESC LIMIT 5",
            )
            && let Ok(rows) = st.query_map(params![a.thread, id], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })
        {
            for (oslug, otitle) in rows.flatten() {
                write!(
                    s,
                    "<p>По теме · <a href=\"/a/{}\">{}</a></p>",
                    esc(&oslug),
                    esc(&otitle)
                )?;
            }
        }
        if let Ok(rel) = cms::related_articles(id, &a.section, 3)
            && !rel.is_empty()
        {
            s.push_str(
                r#"<section class="related-cms"><h3>Читайте также</h3><div class="sec-row">"#,
            );
            for r in rel {
                let _ = write!(
                    s,
                    r#"<a class="sec-card" href="{}"><label>{} · {}</label><h4>{}</h4><p>{}</p></a>"#,
                    esc(&r.href()),
                    esc(&r.section),
                    day(&r.date),
                    esc(&r.title),
                    esc(&cut(&r.lead, 110))
                );
            }
            s.push_str("</div></section>");
        }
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
        let claim_reviews: Vec<serde_json::Value> = story_claims
            .iter()
            .take(5)
            .map(|c| {
                json!({
                    "@type": "ClaimReview",
                    "url": format!("{base}{canonical}"),
                    "claimReviewed": c.statement,
                    "author": { "@type": "Organization", "name": profile::get().name },
                    "reviewRating": {
                        "@type": "Rating",
                        "alternateName": cms::claim_status_label_ru(&c.epistemic_status),
                    }
                })
            })
            .collect();
        let news_ld = json!({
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
        });
        let ld = if claim_reviews.is_empty() {
            let mut obj = news_ld;
            obj["@context"] = json!("https://schema.org");
            obj.to_string()
        } else {
            let mut graph = vec![news_ld];
            graph.extend(claim_reviews);
            json!({ "@context": "https://schema.org", "@graph": graph }).to_string()
        };
        Ok(shell_meta(
            PageMeta {
                title: seo_t,
                description: seo_d,
                url_path: &canonical,
                og_type: "article",
                json_ld: Some(ld),
            },
            s,
        ))
    }
}
