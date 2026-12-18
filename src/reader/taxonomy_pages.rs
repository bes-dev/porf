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
            r#"<a class="row" href="{}"><time>{}</time><div><span>{}</span><h3>{}</h3><p>{}</p></div><small>Читать ↗</small></a>"#,
            esc(&a.href()),
            day(&a.date),
            esc(&a.section),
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
        r#"<div class="line"><a class="back" href="/">← Главная</a></div><h1>Авторы и редакция</h1>"#,
    );
    if authors.is_empty() {
        s.push_str(r#"<div class="ed-empty-lead"><label>Редакция</label><p>Материалы готовятся редакционной коллегией с обязательной верификацией каждого тезиса по первоисточникам. Профили авторов появятся здесь по мере выхода публикаций.</p></div>"#);
    } else {
        s.push_str(r#"<div class="sec-row">"#);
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
    }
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

fn entity_kind_ru(kind: &str) -> &'static str {
    match kind {
        "company" => "Компания",
        "model" => "Модель",
        "protocol" => "Протокол",
        "repo" => "Репозиторий",
        "person" => "Персона",
        "regulation" => "Регулятор",
        _ => "Тема",
    }
}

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
        s.push_str(r#"<div class="ed-empty-lead"><label>Карта домена</label><p>Досье компаний, моделей и протоколов формируются автоматически по мере выхода сюжетов и сигналов.</p></div>"#);
    } else {
        s.push_str(
            r#"<div class="ent-directory-bar">
  <div class="feed-tabs" id="ent-kind-tabs" role="group" aria-label="Фильтр типа сущностей">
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
            let cnt_label = if e.count == 0 {
                "Под наблюдением".to_owned()
            } else {
                i18n::plural(e.count, ["сюжет", "сюжета", "сюжетов"])
            };
            let _ = write!(
                s,
                r#"<a class="ent-card" data-kind="{}" data-name="{}" href="/entity/{}"><div class="ent-card-head"><span class="fmt-pill fmt-deep">{}</span><span>{cnt_label}</span></div><h3>{}</h3><p>{}</p></a>"#,
                esc(&e.kind),
                esc(&e.name.to_lowercase()),
                esc(&e.slug),
                entity_kind_ru(&e.kind),
                esc(&e.name),
                esc(&cut(&e.summary, 130)),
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
            let hay = format!("{} {}", w.title, w.text).to_lowercase();
            if name_low.len() <= 4 {
                hay.split(|c: char| !c.is_alphanumeric())
                    .any(|word| word == name_low)
            } else {
                hay.contains(&name_low)
            }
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
    let entity_claims = cms::list_claims("", &ent.slug, "", 20).unwrap_or_default();
    let claims_html = if entity_claims.is_empty() {
        String::new()
    } else {
        let mut ch =
            String::from(r#"<section class="ent-claims"><h2>Хронология проверенных фактов</h2>"#);
        for c in &entity_claims {
            let st_lbl = cms::claim_status_label_ru(&c.epistemic_status);
            let src_ref = c
                .quotes
                .first()
                .map(|q| {
                    format!(
                        r#"<a href="{}" target="_blank" rel="noreferrer">{} · Уровень {} ↗</a>"#,
                        esc(&q.source_url),
                        esc(&q.source_domain),
                        q.source_tier
                    )
                })
                .unwrap_or_default();
            let _ = write!(
                ch,
                r#"<div class="claim-row claim-{}"><div class="claim-meta"><span class="fmt-pill claim-st-{}">{st_lbl}</span><span>{src_ref}</span></div><p>{}</p></div>"#,
                esc(&c.epistemic_status),
                esc(&c.epistemic_status),
                esc(&c.statement),
            );
        }
        ch.push_str("</section>");
        ch
    };
    let s = format!(
        r#"<div class="line"><a class="back" href="/entities">← Все сущности</a></div>
<section class="ent-hero">
  <span class="fmt-pill fmt-deep">{}</span>
  <h1 style="margin:6px 0 4px">{}</h1>
  {summary_html}
  <div class="dr-stats" style="margin-top:10px"><span><b>{}</b> {}</span><span>·</span><span><b>{}</b> фактов</span><span>·</span><span><b>{}</b> упоминаний в Пульсе</span></div>
</section>
<div class="ent-dossier">
  <div><h2>Живые сюжеты и разборы</h2>{}{claims_html}</div>
  <aside class="ent-wire-col"><div class="ed-kicker"><label>Радар Пульса · 30 дней</label></div><div class="sig-list">{wire_html}</div></aside>
</div>"#,
        entity_kind_ru(&ent.kind),
        esc(&ent.name),
        items.len(),
        i18n::plural(items.len(), ["сюжет", "сюжета", "сюжетов"])
            .split_whitespace()
            .last()
            .unwrap_or("сюжетов"),
        entity_claims.len(),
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
        r#"<div class="line"><a class="back" href="/">← Лента сюжетов</a></div><h1>Дайджесты и брифинги</h1><p class="lead">Короткие утренние и недельные сводки лучших живых сюжетов и сигналов — без шума.</p>"#,
    );
    if digests.is_empty() {
        s.push_str(r#"<div class="ed-empty-lead"><label>Брифинги</label><p>Первый утренний брифинг появится здесь автоматически, как только выйдут дебютные сюжеты редакции.</p></div>"#);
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
        r#"<div class="line"><a class="back" href="/digests">← Все дайджесты</a><button type="button" class="ed-text-btn" data-copy-text="{}">Копировать Markdown</button></div><article><div class="story-kicker"><span class="fmt-pill fmt-story">{kind_lbl}</span><label>{} · {}</label></div><h1>{}</h1>{}</article>"#,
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

// =============================== CLAIM GRAPH & SOURCE VAULT PAGES ===============================

fn source_type_ru(kind: &str) -> &'static str {
    match kind {
        "official_blog" => "Официальный блог",
        "release" | "github_release" | "repo" => "Релиз",
        "paper" | "arxiv" => "Научная статья",
        "docs" => "Документация",
        "postmortem" => "Постмортем",
        "filing" => "Документ / Регулятор",
        "advisory" | "security" => "Бюллетень безопасности",
        "benchmark" => "Бенчмарк",
        "media" | "news" => "Публикация СМИ",
        _ => "Первоисточник",
    }
}

fn tier_label_ru(tier: u8) -> &'static str {
    match tier {
        1 => "Уровень 1 · Первоисточник",
        2 => "Уровень 2 · Профильный разбор",
        _ => "Уровень 3 · Вторичный источник",
    }
}

pub(super) fn claims_index_page() -> Result<Html<String>> {
    let claims = cms::list_claims("", "", "", 100)?;
    let mut s = String::from(
        r#"<div class="line"><a class="back" href="/">← Лента сюжетов</a><a class="back" href="/sources">Реестр первоисточников →</a></div><h1>Реестр проверенных фактов</h1><p class="lead">Каждое утверждение редакции привязано к дословной цитате первоисточника и имеет открытый статус проверки.</p>"#,
    );
    if claims.is_empty() {
        s.push_str(r#"<div class="ed-empty-lead"><label>Верификация фактов</label><p>Реестр заполняется автоматически по мере выхода сюжетов: каждый факт проходит проверку по первоисточникам и получает статус подтверждения.</p><div class="ed-empty-acts"><a class="ed-text-btn" href="/charter">Как мы проверяем факты</a></div></div>"#);
    } else {
        let verified_cnt = claims
            .iter()
            .filter(|c| c.epistemic_status == "verified")
            .count();
        let single_cnt = claims
            .iter()
            .filter(|c| c.epistemic_status == "single_source")
            .count();
        let disputed_cnt = claims
            .iter()
            .filter(|c| c.epistemic_status == "disputed")
            .count();
        let retracted_cnt = claims
            .iter()
            .filter(|c| c.epistemic_status == "retracted")
            .count();
        let _ = write!(
            s,
            r#"<div class="feed-toolbar"><div class="feed-tabs" id="claim-status-tabs">
  <button type="button" class="feed-tab" data-claim-filter="all" aria-pressed="true">Все ({})</button>
  <button type="button" class="feed-tab" data-claim-filter="verified" aria-pressed="false">Подтверждено ({verified_cnt})</button>
  <button type="button" class="feed-tab" data-claim-filter="single_source" aria-pressed="false">1 источник ({single_cnt})</button>
  <button type="button" class="feed-tab" data-claim-filter="disputed" aria-pressed="false">Оспорено ({disputed_cnt})</button>
  <button type="button" class="feed-tab" data-claim-filter="retracted" aria-pressed="false">Опровергнуто ({retracted_cnt})</button>
</div></div><div class="claims-ledger" id="claims-ledger">"#,
            claims.len()
        );
        for c in &claims {
            let st_lbl = cms::claim_status_label_ru(&c.epistemic_status);
            let mut quotes_html = String::new();
            for q in c.quotes.iter().take(3) {
                let _ = write!(
                    quotes_html,
                    r#"<blockquote>«{}» — <a href="{}" target="_blank" rel="noreferrer">{} · Уровень {} ↗</a></blockquote>"#,
                    esc(&cut(&q.verbatim_text, 240)),
                    esc(&q.source_url),
                    esc(&q.source_title),
                    q.source_tier,
                );
            }
            let mut stories_html = String::new();
            for sid in c.story_ids.iter().take(3) {
                if let Ok(Some(sum)) = cms::article_summary_by_id(sid) {
                    let _ = write!(
                        stories_html,
                        r#"<a class="entity-link" href="{}">Сюжет: {} →</a>"#,
                        esc(&sum.href()),
                        esc(&cut(&sum.title, 70))
                    );
                }
            }
            let stories_wrap = if stories_html.is_empty() {
                String::new()
            } else {
                format!(r#"<div class="entity-index" style="margin-top:8px">{stories_html}</div>"#)
            };
            let corr = if c.correction_note.trim().is_empty() {
                String::new()
            } else {
                format!(
                    r#"<div class="claim-corr"><b>Уточнение:</b> {}</div>"#,
                    esc(&c.correction_note)
                )
            };
            let _ = write!(
                s,
                r#"<article class="claim-row claim-{}" data-claim-status="{}"><div class="claim-meta"><span class="fmt-pill claim-st-{}">{st_lbl}</span><span>Проверено: {}</span></div><h3>{}</h3>{quotes_html}{corr}{stories_wrap}</article>"#,
                esc(&c.epistemic_status),
                esc(&c.epistemic_status),
                esc(&c.epistemic_status),
                esc(&pulse::datetime(c.last_checked_at)),
                esc(&c.statement),
            );
        }
        s.push_str("</div>");
    }
    Ok(shell("Реестр фактов", s))
}

pub(super) fn sources_index_page() -> Result<Html<String>> {
    let sources = cms::list_sources(None, 150)?;
    let mut s = String::from(
        r#"<div class="line"><a class="back" href="/claims">← Реестр фактов</a></div><h1>Первоисточники редакции</h1><p class="lead">Открытый каталог всех первоисточников, на которые опираются материалы издания: официальные релизы, научные препринты, документация и инженерные отчёты.</p>"#,
    );
    if sources.is_empty() {
        s.push_str(r#"<div class="ed-empty-lead"><label>Каталог первоисточников</label><p>Ссылки на первоисточники и их зафиксированные фрагменты появляются здесь автоматически по мере выхода материалов.</p></div>"#);
    } else {
        s.push_str(r#"<div class="sources-ledger">"#);
        for src in &sources {
            let _ = write!(
                s,
                r#"<a class="row" href="{}" target="_blank" rel="noreferrer"><time>{}</time><div><span>{} · {} · {}</span><h3>{}</h3></div><small title="Контрольная сумма архивной копии {}">Архив ↗</small></a>"#,
                esc(&src.canonical_url),
                tier_label_ru(src.tier),
                source_type_ru(&src.source_type),
                esc(&src.domain),
                i18n::plural(src.quote_count, ["цитата", "цитаты", "цитат"]),
                esc(&src.title),
                esc(&cut(&src.content_sha256, 8)),
            );
        }
        s.push_str("</div>");
    }
    Ok(shell("Первоисточники", s))
}

pub(super) fn charter_page() -> Result<Html<String>> {
    let c = config()?;
    let prof = profile::get();
    let entities = cms::list_entities(30).unwrap_or_default();
    let niche = if c.domain.niche.trim().is_empty() {
        prof.tagline.join(" · ")
    } else {
        c.domain.niche.clone()
    };
    let audience = if c.domain.audience.trim().is_empty() {
        prof.reader.clone()
    } else {
        c.domain.audience.clone()
    };
    let primary_li: String = c
        .domain
        .primary_sources
        .iter()
        .map(|x| format!("<li>{}</li>", esc(x)))
        .collect();
    let scope_li: String = c
        .domain
        .out_of_scope
        .iter()
        .map(|x| format!("<li>{}</li>", esc(x)))
        .collect();
    let ent_links: String = entities
        .iter()
        .map(|e| format!(r#"<a class="entity-link" href="/entity/{}">{}</a>"#, esc(&e.slug), esc(&e.name)))
        .collect();
    let s = format!(
        r#"<div class="line"><a class="back" href="/">← Главная</a></div>
<article class="charter-page">
  <div class="story-kicker"><label>ХАРТИЯ И СТАНДАРТЫ РЕДАКЦИИ</label></div>
  <h1>Принципы работы {}</h1>
  <p class="lead">{}</p>
  <section class="semaform-box sf-news"><div class="sf-head"><label>ДЛЯ КОГО МЫ ПИШЕМ</label></div><p>{}</p></section>
  <section class="semaform-box sf-view"><div class="sf-head"><label>СТАНДАРТ ПРОВЕРКИ ФАКТОВ</label></div><p>Каждое фактическое утверждение проходит проверку по дословной цитате из первоисточника. Если факт оспаривается или опровергается позже, исправление публикуется открыто во всех связанных материалах и в <a href="/claims">реестре фактов</a>.</p></section>
  <div class="charter-cols">
    <div class="box"><label>ПРИОРИТЕТНЫЕ ПЕРВОИСТОЧНИКИ</label><ul>{primary_li}</ul></div>
    <div class="box"><label>ЧТО МЫ СОЗНАТЕЛЬНО ИГНОРИРУЕМ</label><ul>{scope_li}</ul></div>
  </div>
  <section style="margin-top:24px"><h3>Ключевые сущности под наблюдением</h3><div class="entity-index">{ent_links}</div></section>
  <p class="muted-sm" style="margin-top:28px;border-top:1px solid var(--line);padding-top:12px">Открытые машиночитаемые интерфейсы издания: <a href="/llms.txt">/llms.txt</a> · <a href="/feed.xml">RSS</a> · <a href="/feed.json">JSON Feed</a> · <a href="/api/v1/charter">JSON Charter</a>.</p>
</article>"#,
        esc(&prof.name),
        esc(&niche),
        esc(&audience),
    );
    Ok(shell_meta(
        PageMeta {
            title: "Хартия редакции",
            description: &niche,
            url_path: "/charter",
            og_type: "website",
            json_ld: None,
        },
        s,
    ))
}
