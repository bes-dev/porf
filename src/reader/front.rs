use super::*;
use pulse::datetime;

fn clean_excerpt(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("comments") {
        return String::new();
    }
    let without_disc = trimmed
        .split_once("Обсуждение: http")
        .map_or(trimmed, |(head, _)| head.trim().trim_end_matches('.'));
    without_disc
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn snippet(raw: &str, n: usize) -> String {
    let clean = clean_excerpt(raw);
    if clean.is_empty() {
        return String::new();
    }
    if clean.chars().count() <= n {
        return esc(&clean);
    }
    let prefix = cut(&clean, n);
    let words = prefix.rsplit_once(' ').map_or(prefix.as_str(), |(s, _)| s);
    format!(
        "{}…",
        esc(words.trim_end_matches([',', '.', ':', ';', '—']))
    )
}

pub(super) fn home() -> Result<Html<String>> {
    let c = config()?;
    let today = Local::now().date_naive().to_string();
    let stream = cms::list_public_stream(36).unwrap_or_default();
    let all_entities = cms::list_entities(12).unwrap_or_default();
    let latest_digest = cms::list_digests(1).ok().and_then(|mut v| v.pop());
    let verified_claims = cms::list_claims("verified", "", "", 5).unwrap_or_default();
    let niche_label = if !c.domain.niche.trim().is_empty() {
        c.domain.niche.trim().to_owned()
    } else {
        profile::get().tagline.join(" · ")
    };

    // Pure Newspaper Dateline Strip (never displays ugly zero counters on Day-0)
    let dr_stats = if stream.is_empty() {
        format!(
            r#"<span>{}</span><span>·</span><span>Прямой мониторинг</span>"#,
            day(&today)
        )
    } else {
        format!(
            r#"<span><b>{}</b> {}</span><span>·</span><span>{}</span>"#,
            stream.len(),
            i18n::plural(stream.len(), ["сюжет", "сюжета", "сюжетов"])
                .split_whitespace()
                .last()
                .unwrap_or("сюжетов"),
            day(&today),
        )
    };
    let mut s = format!(
        r#"<div class="domain-ribbon">
  <span class="dr-niche">{}</span>
  <div class="dr-stats">{dr_stats}</div>
</div>
<div class="front-stage">"#,
        esc(&niche_label),
    );

    // ===== LEFT ZONE: LIVING VERTICAL INTELLIGENCE FEED =====
    s.push_str(r#"<div class="editorial-col">"#);
    let fp = cms::get_frontpage_config().unwrap_or_default();
    if fp.breaking_active && !fp.breaking_text.trim().is_empty() {
        let href = if fp.breaking_url.trim().is_empty() {
            "/"
        } else {
            fp.breaking_url.trim()
        };
        write!(
            s,
            r#"<a class="breaking-banner" href="{}"><span class="breaking-pill">СРОЧНО</span><b>{}</b><span style="margin-left:auto;opacity:.75">↗</span></a>"#,
            esc(href),
            esc(&fp.breaking_text)
        )?;
    }

    let curated_hero: Option<&cms::StreamEntry> = if !fp.hero_article_id.trim().is_empty() {
        stream
            .iter()
            .find(|e| e.article.id == fp.hero_article_id.trim())
    } else {
        None
    };

    let lead_entry = curated_hero
        .or_else(|| {
            stream
                .iter()
                .find(|e| e.article.effective_format() != "signal")
        })
        .or_else(|| stream.first());

    if let Some(lead_e) = lead_entry {
        let lead = &lead_e.article;
        let fmt = lead.effective_format();
        let fmt_lbl = cms::format_label_ru(fmt);
        let lead_sig = cms::normalize_significance(lead.significance);
        let sig_html = if lead_sig > 0.0 {
            format!(
                r#"<span class="sig-badge" title="Индекс значимости события (0–10)">M {:.1}</span>"#,
                lead_sig
            )
        } else {
            String::new()
        };
        let upd_html = if !lead.updates.is_empty() {
            format!(
                r#"<span class="upd-badge">{} обн.</span>"#,
                lead.updates.len()
            )
        } else {
            String::new()
        };
        let lead_bullets: Vec<String> = if !lead.tldr.is_empty() {
            lead.tldr.iter().take(4).cloned().collect()
        } else if !lead.evidence.is_empty() {
            lead.evidence
                .iter()
                .take(3)
                .map(|e| e.claim.clone())
                .collect()
        } else {
            lead.story
                .blocks
                .iter()
                .filter(|b| !b.text.trim().is_empty())
                .take(3)
                .map(|b| cut(b.text.trim(), 160))
                .collect()
        };
        let tldr_li: String = lead_bullets
            .iter()
            .map(|b| format!("<li>{}</li>", esc(b)))
            .collect();
        let lead_ents: String = cms::get_article_entities(&lead.id)
            .unwrap_or_default()
            .into_iter()
            .take(4)
            .map(|e| {
                format!(
                    r#"<a class="sc-ent" href="/entity/{}">{}</a>"#,
                    esc(&e.slug),
                    esc(&e.name)
                )
            })
            .collect();
        let lead_href = lead.canonical_path();
        let hero_art_html = render_hero_media_card(lead, &lead_href, true);
        let hero_cls = if hero_art_html.is_empty() {
            "hero-story hero-no-art"
        } else {
            "hero-story"
        };

        write!(
            s,
            r#"<section class="{hero_cls}">
  <div class="hero-body">
    <div class="hero-meta">
      <span class="fmt-pill fmt-{fmt}">{fmt_lbl}</span>{sig_html}{upd_html}
      <span class="sc-sec">{}</span>
      <span>{} мин · {}</span>
    </div>
    <h1 class="hero-title"><a href="{href}">{}</a></h1>
    <p class="hero-lead">{}</p>
    <div id="hero-tldr" class="hero-tldr-box" hidden><label>ГЛАВНОЕ ЗА 30 СЕКУНД</label><ul>{tldr_li}</ul></div>
    <div class="hero-foot">
      <div class="sc-ents">{lead_ents}</div>
      <div class="hero-acts">
        <button type="button" class="ed-text-btn" id="hero-tldr-btn" aria-expanded="false">Тезисы · 30 сек</button>
        <a class="ed-read-link" href="{href}">Читать сюжет →</a>
      </div>
    </div>
  </div>
  {hero_art_html}
</section>"#,
            esc(&lead.section),
            minutes(lead),
            i18n::plural(lead.sources.len(), ["источник", "источника", "источников"]),
            esc(&lead.story.title),
            esc(&lead.story.lead),
            href = esc(&lead_href),
        )?;

        let mut feed_cards: Vec<&cms::StreamEntry> = stream
            .iter()
            .filter(|e| e.pinned && e.article.id != lead.id)
            .collect();
        for e in &stream {
            if e.article.id != lead.id && !feed_cards.iter().any(|x| x.article.id == e.article.id) {
                feed_cards.push(e);
            }
        }
        let visible_cards: Vec<&cms::StreamEntry> = feed_cards.into_iter().take(12).collect();
        let story_cnt = visible_cards
            .iter()
            .filter(|e| e.article.effective_format() == "story")
            .count();
        let sig_cnt = visible_cards
            .iter()
            .filter(|e| e.article.effective_format() == "signal")
            .count();
        let deep_cnt = visible_cards
            .iter()
            .filter(|e| e.article.effective_format() == "deep")
            .count();

        if !visible_cards.is_empty() {
            write!(
                s,
                r#"<div class="feed-toolbar">
  <div class="feed-tabs" role="group" aria-label="Фильтр формата">
    <button type="button" class="feed-tab" data-feed-filter="all" aria-pressed="true">Все ({})</button>
    <button type="button" class="feed-tab" data-feed-filter="story" aria-pressed="false">Живые сюжеты ({story_cnt})</button>
    <button type="button" class="feed-tab" data-feed-filter="signal" aria-pressed="false">Сигналы ({sig_cnt})</button>
    <button type="button" class="feed-tab" data-feed-filter="deep" aria-pressed="false">Разборы ({deep_cnt})</button>
  </div>
  <span id="feed-visible-count" class="feed-count">{}</span>
</div>
<div class="story-grid" id="front-story-grid">"#,
                visible_cards.len(),
                i18n::plural(visible_cards.len(), ["материал", "материала", "материалов"]),
            )?;
            for entry in &visible_cards {
                let a = &entry.article;
                let afmt = a.effective_format();
                let afmt_lbl = cms::format_label_ru(afmt);
                let pin_mark = if entry.pinned {
                    r#"<span class="sc-pin">Закреплено</span>"#
                } else {
                    ""
                };
                let card_sig = cms::normalize_significance(a.significance);
                let sig = if card_sig > 0.0 {
                    format!(
                        r#"<span class="sig-badge" title="Индекс значимости события (0–10)">M {:.1}</span>"#,
                        card_sig
                    )
                } else {
                    String::new()
                };
                let upd = if !a.updates.is_empty() {
                    format!(r#"<span class="upd-badge">{} обн.</span>"#, a.updates.len())
                } else {
                    String::new()
                };
                let ents_html: String = cms::get_article_entities(&a.id)
                    .unwrap_or_default()
                    .into_iter()
                    .take(2)
                    .map(|e| format!(r#"<span class="sc-ent">{}</span>"#, esc(&e.name)))
                    .collect();
                write!(
                    s,
                    r#"<a class="story-card" data-fmt="{afmt}" href="{}">
  <div class="sc-top">{pin_mark}<span class="fmt-pill fmt-{afmt}">{afmt_lbl}</span>{sig}{upd}<span class="sc-sec">{}</span></div>
  <h3>{}</h3>
  <p>{}</p>
  <div class="sc-foot"><div class="sc-ents">{ents_html}</div><span>{} мин · {}</span></div>
</a>"#,
                    esc(&a.canonical_path()),
                    esc(&a.section),
                    esc(&a.story.title),
                    snippet(&a.story.lead, 145),
                    minutes(a),
                    i18n::plural(a.sources.len(), ["ист.", "ист.", "ист."]),
                )?;
            }
            s.push_str("</div>");
        } else {
            let claims_preview = cms::list_claims("verified", "", "", 4).unwrap_or_default();
            if !claims_preview.is_empty() {
                s.push_str(r#"<section style="margin-top:20px"><div class="ed-kicker"><label>Последние подтверждённые факты</label><a href="/claims">Весь реестр ↗</a></div><div class="claims-ledger" style="margin-top:0;border-top:0">"#);
                for cl in &claims_preview {
                    let src_link = cl
                        .quotes
                        .first()
                        .map(|q| {
                            format!(
                                r#"<a href="{}" target="_blank" rel="noreferrer">{} ↗</a>"#,
                                esc(&q.source_url),
                                esc(&q.source_domain)
                            )
                        })
                        .unwrap_or_default();
                    let _ = write!(
                        s,
                        r#"<div class="claim-row"><div class="claim-meta"><span class="fmt-pill claim-st-verified">Подтверждено</span><span>{src_link}</span></div><p><b>{}</b></p></div>"#,
                        esc(&cl.statement)
                    );
                }
                s.push_str("</div></section>");
            }
        }

        let series_list = cms::list_series().unwrap_or_default();
        if !series_list.is_empty() {
            s.push_str(r#"<section class="series-strip"><div class="ed-kicker"><label>Спецпроекты и серии</label><a href="/tags">Все теги ↗</a></div><div class="story-grid">"#);
            let featured_slug = fp.featured_series.trim();
            let mut ordered = series_list;
            if !featured_slug.is_empty() {
                ordered.sort_by_key(|ser| ser.slug != featured_slug);
            }
            for ser in ordered.into_iter().take(4) {
                let _ = write!(
                    s,
                    r#"<a class="story-card" href="/series/{}"><div class="sc-top"><span class="fmt-pill fmt-deep">Серия</span><span class="sc-sec">{}</span></div><h3>{}</h3><p>{}</p></a>"#,
                    esc(&ser.slug),
                    i18n::plural(ser.count, ["материал", "материала", "материалов"]),
                    esc(&ser.title),
                    esc(&cut(&ser.description, 120))
                );
            }
            s.push_str("</div></section>");
        }
    } else {
        let primary_src = if c.domain.primary_sources.is_empty() {
            "официальные релизы, научные препринты и инженерные отчёты".to_owned()
        } else {
            c.domain.primary_sources.join(", ")
        };
        let out_scope = if c.domain.out_of_scope.is_empty() {
            "слухи и пересказы без первоисточников".to_owned()
        } else {
            c.domain.out_of_scope.join(", ")
        };
        let audience = if c.domain.audience.trim().is_empty() {
            profile::get().reader
        } else {
            c.domain.audience.clone()
        };
        let _ = write!(
            s,
            r#"<section class="ed-empty-lead">
  <label>Специализированное аналитическое издание</label>
  <h1>{}</h1>
  <p>Мы готовим первую полосу проверенных материалов для аудитории: {}. Каждый сюжет проходит верификацию по первоисточникам и обновляется по мере развития событий.</p>
  <div class="charter-grid">
    <div class="charter-col">
      <b>Опора на первоисточники</b>
      <p>{}</p>
    </div>
    <div class="charter-col">
      <b>Без факта без цитаты</b>
      <p>Каждое утверждение связано с дословной цитатой и проверяемой ссылкой на оригинал.</p>
    </div>
    <div class="charter-col">
      <b>Что мы не публикуем</b>
      <p>{}</p>
    </div>
  </div>
  <div class="ed-empty-acts">
    <a class="ed-read-link" href="/entities">Досье ключевых сущностей ({}) →</a>
    <a class="ed-text-btn" href="/sources">Реестр первоисточников</a>
    <a class="ed-text-btn" href="/charter">Хартия редакции</a>
  </div>
</section>"#,
            esc(&niche_label),
            esc(&audience),
            esc(&primary_src),
            esc(&out_scope),
            all_entities.len(),
        );
    }
    s.push_str("</div>");

    // ===== RIGHT ZONE: EDITORIAL SIDEBAR (Digest + High-Signal Radar + Domain Entities) =====
    s.push_str(r#"<aside class="ed-sidebar" aria-label="Сводка редакции">"#);

    // 1. Latest Morning / Weekly Digest
    s.push_str(r#"<section class="sb-block"><div class="ed-kicker"><label>Утренний брифинг</label><a href="/digests">Все ↗</a></div>"#);
    if let Some(dig) = &latest_digest {
        let _ = write!(
            s,
            r#"<a class="sb-digest" href="/digest/{}"><h3>{}</h3><p>{}</p><span>{} · Открыть →</span></a>"#,
            esc(&dig.slug),
            esc(&dig.title),
            esc(&cut(&dig.intro, 150)),
            i18n::plural(dig.article_ids.len(), ["сюжет", "сюжета", "сюжетов"]),
        );
    } else {
        s.push_str(r#"<p class="sb-note">Ежедневный утренний брифинг и срез недели собираются автоматически из опубликованных материалов редакции.</p>"#);
    }
    s.push_str("</section>");

    // 2. Verified Claims Ledger (100% editorially verified facts, zero raw radar noise)
    s.push_str(r#"<section class="sb-block"><div class="ed-kicker"><label>Проверенные факты</label><a href="/claims">Весь реестр ↗</a></div>"#);
    if verified_claims.is_empty() {
        s.push_str(r#"<p class="sb-note">Редакция отбирает только подтверждённые первоисточниками события. Если значимых новостей выше порога нет — лента остаётся чистой.</p>"#);
    } else {
        for cl in &verified_claims {
            let src = cl
                .quotes
                .first()
                .map(|q| format!("{} · Уровень {}", q.source_domain, q.source_tier))
                .unwrap_or_else(|| "Подтверждённый тезис".into());
            let href = cl
                .quotes
                .first()
                .map(|q| q.source_url.as_str())
                .filter(|u| !u.is_empty())
                .unwrap_or("/claims");
            let target = if href.starts_with("http") {
                r#" target="_blank" rel="noreferrer""#
            } else {
                ""
            };
            let _ = write!(
                s,
                r#"<a class="sb-sig-item" href="{}"{target}><b>{}</b><small>{}</small></a>"#,
                esc(href),
                esc(&cut(&cl.statement, 125)),
                esc(&src),
            );
        }
    }
    s.push_str("</section>");

    // 3. Domain Entities Index
    if !all_entities.is_empty() {
        s.push_str(r#"<section class="sb-block"><div class="ed-kicker"><label>Сущности домена</label><a href="/entities">Все ↗</a></div><div class="entity-index">"#);
        for ent in all_entities.iter().take(12) {
            let _ = write!(
                s,
                r#"<a class="entity-link" href="/entity/{}">{} <span>({})</span></a>"#,
                esc(&ent.slug),
                esc(&ent.name),
                ent.count
            );
        }
        s.push_str("</div></section>");
    }

    s.push_str("</aside></div>");

    Ok(shell("Главная", s))
}

pub(super) fn find_more(q: &str, s: &mut String) -> Result<bool> {
    let terms: Vec<_> = q
        .split_whitespace()
        .take(12)
        .map(|w| w.to_lowercase())
        .collect();
    if terms.is_empty() {
        return Ok(false);
    }
    let mut found = false;
    if let Ok(ents) = cms::list_entities(120) {
        let ent_hits: Vec<_> = ents
            .into_iter()
            .filter(|e| {
                let hay = format!("{} {} {}", e.name, e.kind, e.summary).to_lowercase();
                terms.iter().all(|w| hay.contains(w))
            })
            .take(8)
            .collect();
        if !ent_hits.is_empty() {
            s.push_str("<h2>Сущности</h2>");
            for e in ent_hits {
                let _ = write!(
                    s,
                    r#"<a class="row" href="/entity/{}"><time>{}</time><div><span>{}</span><h3>{}</h3><p>{}</p></div><small>Досье ↗</small></a>"#,
                    esc(&e.slug),
                    i18n::plural(e.count, ["сюжет", "сюжета", "сюжетов"]),
                    esc(&e.kind),
                    esc(&e.name),
                    esc(&cut(&e.summary, 140)),
                );
            }
            found = true;
        }
    }
    if let Ok(digests) = cms::list_digests(30) {
        let dig_hits: Vec<_> = digests
            .into_iter()
            .filter(|d| {
                let hay = format!("{} {}", d.title, d.intro).to_lowercase();
                terms.iter().all(|w| hay.contains(w))
            })
            .take(5)
            .collect();
        if !dig_hits.is_empty() {
            s.push_str("<h2>Дайджесты</h2>");
            for d in dig_hits {
                let _ = write!(
                    s,
                    r#"<a class="row" href="/digest/{}"><time>{}</time><div><span>Дайджест</span><h3>{}</h3><p>{}</p></div><small>Открыть ↗</small></a>"#,
                    esc(&d.slug),
                    datetime(d.created_at),
                    esc(&d.title),
                    esc(&cut(&d.intro, 140)),
                );
            }
            found = true;
        }
    }
    Ok(found)
}

pub(super) fn saved_wire(d: &Connection, s: &mut String) -> Result<bool> {
    let ids: Vec<String> = d
        .prepare("SELECT id FROM marks WHERE star=1")?
        .query_map([], |r| r.get(0))?
        .filter_map(|r| r.ok())
        .collect();
    let mut found = false;
    let mut cards = String::new();
    for id in ids {
        if let Ok(Some(item)) = pulse::get_item(&id) {
            found = true;
            let _ = write!(
                cards,
                r#"<a class="row" href="{}" target="_blank" rel="noreferrer"><time>{}</time><div><span>{}</span><h3>{}</h3></div><small>{}</small></a>"#,
                esc(&item.url),
                datetime(item.at),
                esc(&item.source),
                esc(&item.title),
                esc(&item.kind)
            );
        }
    }
    if found {
        s.push_str("<h2>Сохранённое из ленты</h2>");
        s.push_str(&cards);
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn previews_are_safe_at_word_boundaries() {
        assert_eq!(snippet("Шаг <2> дальше", 10), "Шаг &lt;2&gt;…");
        assert_eq!(snippet("Текст & ещё", 20), "Текст &amp; ещё");
    }
}
