use super::*;
use pulse::{Item, datetime};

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

fn relative_time(at: i64, now: i64) -> String {
    let diff = (now - at).max(0);
    if diff < 60 {
        "сейчас".into()
    } else if diff < 3600 {
        format!("{}м", diff / 60)
    } else if diff < 86400 {
        format!("{}ч", diff / 3600)
    } else if diff < 7 * 86400 {
        format!("{}д", diff / 86400)
    } else {
        datetime(at)
    }
}

fn source_dot(source: &str, kind: &str) -> &'static str {
    let lower = source.to_lowercase();
    if kind == "note" {
        "dot-me"
    } else if kind == "essay" {
        "dot-essay"
    } else if lower.contains("hacker news") {
        "dot-hn"
    } else if lower.contains("lobste") {
        "dot-lob"
    } else if kind == "release" || lower.contains('/') {
        "dot-gh"
    } else if kind == "paper" || lower.contains("arxiv") || lower.contains("huggingface") {
        "dot-paper"
    } else if lower.contains("openai") || lower.contains("deepmind") || lower.contains("anthropic")
    {
        "dot-lab"
    } else {
        "dot-news"
    }
}

fn kind_label(kind: &str) -> &'static str {
    match kind {
        "release" => "Релиз",
        "paper" => "Наука",
        "note" => "Заметка",
        "essay" => "Эссе",
        _ => "Новость",
    }
}

/// Deduplicates noisy CI/nightly releases (e.g. llama.cpp b13390..b13380) to at most 1 per repo.
fn curate_wire(items: Vec<Item>) -> Vec<Item> {
    let mut seen_repos = HashSet::new();
    let mut out = Vec::new();
    for i in items {
        if i.kind == "release" && !seen_repos.insert(i.source.clone()) {
            continue;
        }
        out.push(i);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn render_pulse_rail_item(
    i: &Item,
    sources_count: usize,
    blindspot: Option<&str>,
    now: i64,
    tag_ids: &str,
    liked: bool,
    published_id: Option<&str>,
    starred: bool,
) -> String {
    let dot = source_dot(&i.source, &i.kind);
    let rel = relative_time(i.at, now);
    let multi = if sources_count > 1 {
        format!(r#"<span class="pr-multi">{sources_count} ист.</span>"#)
    } else {
        String::new()
    };
    let bs = blindspot
        .map(|b| format!(r#"<span class="bs-tag">{}</span>"#, esc(b)))
        .unwrap_or_default();

    let headline = if i.url.is_empty() {
        format!(r#"<span class="pr-title">{}</span>"#, esc(&i.title))
    } else if i.url.starts_with('/') {
        format!(
            r#"<a class="pr-title" href="{}">{}</a>"#,
            esc(&i.url),
            esc(&i.title)
        )
    } else {
        format!(
            r#"<a class="pr-title" href="{}" target="_blank" rel="noreferrer">{}</a>"#,
            esc(&i.url),
            esc(&i.title)
        )
    };

    let heart = if let Some(art_id) = published_id {
        format!(r#"<a class="ss-act ss-pub" href="/read/{art_id}" title="В номере">✓</a>"#)
    } else if i.kind != "essay" {
        format!(
            r#"<button class="ss-act" data-heart="{}" aria-pressed="{liked}" title="В еженедельный номер">{}</button>"#,
            i.id,
            if liked { "♥" } else { "♡" }
        )
    } else {
        String::new()
    };

    let save = format!(
        r#"<button class="ss-act" data-save="{}" aria-pressed="{starred}" title="На полку">{}</button>"#,
        i.id,
        if starred { "★" } else { "☆" }
    );

    let dig = if i.kind != "essay" {
        format!(
            r#"<button class="ss-act ss-dig" data-dig="{}" title="Отправить в редакцию">→</button>"#,
            i.id
        )
    } else {
        String::new()
    };

    let del = if i.kind == "note" {
        format!(
            r#"<button class="ss-act ss-del" data-del-note="{}" title="Удалить заметку">×</button>"#,
            i.id
        )
    } else {
        String::new()
    };

    format!(
        r#"<div class="ss-entry pr-item" data-id="{}" data-kind="{}" data-tags="{tag_ids}" data-liked="{liked}" data-stamp="{}">
  <div class="pr-top">
    <span class="pr-src"><time title="{}">{rel}</time><span class="dot {dot}"></span><b>{}</b>{multi}{bs}</span>
    <span class="ss-actions">{heart}{save}{dig}{del}</span>
  </div>
  {headline}
</div>"#,
        i.id,
        esc(&i.kind),
        i.at,
        datetime(i.at),
        esc(&i.source)
    )
}

pub(super) fn home() -> Result<Html<String>> {
    let d = db()?;
    let c = config()?;
    let now = pulse::now();
    let today = Local::now().date_naive().to_string();
    let likes = pulse::likes().unwrap_or_default();
    let raw_wire = pulse::unique(pulse::items(now - 14 * 86400, now + 60).unwrap_or_default());
    let wire_items: Vec<(Item, usize, Option<String>)> = curate_wire(raw_wire)
        .into_iter()
        .map(|i| (i, 1, None))
        .collect();
    let latest_stamp = wire_items.first().map(|(i, _, _)| i.at).unwrap_or(0);

    let starred_ids: HashSet<String> = d
        .prepare("SELECT id FROM marks WHERE star=1")?
        .query_map([], |r| r.get(0))?
        .filter_map(|r| r.ok())
        .collect();

    let topic_keys: Vec<String> = c
        .pulse
        .as_ref()
        .map(|p| p.topics.keys().cloned().collect())
        .unwrap_or_default();

    let stream = cms::list_public_stream(36).unwrap_or_default();
    let all_entities = cms::list_entities(12).unwrap_or_default();
    let niche_label = if !c.domain.niche.trim().is_empty() {
        c.domain.niche.trim().to_owned()
    } else {
        profile::get().tagline.join(" · ")
    };

    // Pure Newspaper Dateline Strip (no duplicate nav links — main-nav is the single top menu)
    let mut s = format!(
        r#"<div class="domain-ribbon">
  <span class="dr-niche">{}</span>
  <div class="dr-stats"><span><b>{}</b> {}</span><span>·</span><span><b>{}</b> в Пульсе</span><span>·</span><span>{}</span></div>
</div>
<div class="front-stage" data-latest="{latest_stamp}">"#,
        esc(&niche_label),
        stream.len(),
        i18n::plural(stream.len(), ["сюжет", "сюжета", "сюжетов"])
            .split_whitespace()
            .last()
            .unwrap_or("сюжетов"),
        wire_items.len(),
        day(&today),
    );

    // ===== LEFT ZONE: LIVING VERTICAL INTELLIGENCE FEED =====
    s.push_str(r#"<div class="editorial-col">"#);
    let fp = cms::get_frontpage_config().unwrap_or_default();
    if fp.breaking_active && !fp.breaking_text.trim().is_empty() {
        let href = if fp.breaking_url.trim().is_empty() {
            "/pulse"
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

    let mut hero_ids: HashSet<String> = HashSet::new();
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
        let sig_html = if lead.significance > 0.0 {
            format!(
                r#"<span class="sig-badge">M {:.1}</span>"#,
                lead.significance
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

        write!(
            s,
            r#"<section class="hero-story">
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
  <a class="hero-art" href="{href}" aria-label="{}">{}</a>
</section>"#,
            esc(&lead.section),
            minutes(lead),
            i18n::plural(lead.sources.len(), ["источник", "источника", "источников"]),
            esc(&lead.story.title),
            esc(&lead.story.lead),
            esc(&lead.story.title),
            art(0, &lead.id),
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
        let story_cnt = feed_cards
            .iter()
            .filter(|e| e.article.effective_format() == "story")
            .count();
        let sig_cnt = feed_cards
            .iter()
            .filter(|e| e.article.effective_format() == "signal")
            .count();
        let deep_cnt = feed_cards
            .iter()
            .filter(|e| e.article.effective_format() == "deep")
            .count();

        if !feed_cards.is_empty() {
            write!(
                s,
                r#"<div class="feed-toolbar">
  <div class="feed-tabs" role="tablist" aria-label="Фильтр формата">
    <button type="button" class="feed-tab" data-feed-filter="all" aria-pressed="true">Все ({})</button>
    <button type="button" class="feed-tab" data-feed-filter="story" aria-pressed="false">Живые сюжеты ({story_cnt})</button>
    <button type="button" class="feed-tab" data-feed-filter="signal" aria-pressed="false">Сигналы ({sig_cnt})</button>
    <button type="button" class="feed-tab" data-feed-filter="deep" aria-pressed="false">Разборы ({deep_cnt})</button>
  </div>
  <span id="feed-visible-count" class="feed-count">{} материалов</span>
</div>
<div class="story-grid" id="front-story-grid">"#,
                feed_cards.len(),
                feed_cards.len().min(12),
            )?;
            for entry in feed_cards.iter().take(12) {
                let a = &entry.article;
                let afmt = a.effective_format();
                let afmt_lbl = cms::format_label_ru(afmt);
                let pin_mark = if entry.pinned {
                    r#"<span class="sc-pin">Закреплено</span>"#
                } else {
                    ""
                };
                let sig = if a.significance > 0.0 {
                    format!(r#"<span class="sig-badge">M {:.1}</span>"#, a.significance)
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
        }

        // Top Domain Entities Strip (Editorial Index Line)
        if !all_entities.is_empty() {
            s.push_str(r#"<section class="entities-strip"><div class="ed-kicker"><label>Ключевые сущности</label><a href="/entities">Все сущности ↗</a></div><div class="entity-index">"#);
            for ent in all_entities.iter().take(10) {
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
    } else if !wire_items.is_empty() {
        let lead = wire_items
            .iter()
            .find(|(i, _, _)| i.kind == "news" && i.text.chars().count() > 140)
            .or_else(|| wire_items.first())
            .map(|(i, _, _)| i)
            .unwrap();
        hero_ids.insert(lead.id.clone());

        write!(
            s,
            r#"<a class="lead-split" href="{}" target="_blank" rel="noreferrer"><div class="lead-copy"><label>Из Пульса · {} · {}</label><h1>{}</h1><p>{}</p></div><div class="lead-art">{}</div></a>"#,
            esc(&lead.url),
            esc(&lead.source),
            relative_time(lead.at, now),
            esc(&lead.title),
            snippet(&lead.text, 230),
            art(0, &lead.id),
        )?;

        s.push_str(r#"<div class="sec-row">"#);
        for want_kind in ["paper", "release", "news"] {
            if let Some((item, _, _)) = wire_items
                .iter()
                .find(|(i, _, _)| i.kind == want_kind && !hero_ids.contains(&i.id))
            {
                hero_ids.insert(item.id.clone());
                let ex = snippet(&item.text, 105);
                let ex_html = if ex.is_empty() {
                    String::new()
                } else {
                    format!("<p>{ex}</p>")
                };
                write!(
                    s,
                    r#"<a class="sec-card" href="{}" target="_blank" rel="noreferrer"><label>{} · {}</label><h3>{}</h3>{ex_html}</a>"#,
                    esc(&item.url),
                    kind_label(&item.kind),
                    esc(&item.source),
                    esc(&item.title),
                )?;
            }
        }
        s.push_str("</div>");
    }
    s.push_str("</div>");

    // ===== RIGHT ZONE: UNIFIED «ПУЛЬС» LIVE RAIL =====
    s.push_str(r#"<aside class="pulse-rail" id="tweetstream">"#);
    s.push_str(
        r#"<div class="pr-head">
  <a class="pr-brand" href="/pulse"><span class="ss-live"></span><span>Пульс</span><em id="wire-count"></em></a>
  <div class="pr-tools">
    <button id="toggle-composer" class="pr-icon" type="button" title="Добавить заметку">+</button>
    <button id="home-refresh" class="pr-icon" type="button" title="Обновить Пульс">↻</button>
  </div>
</div>"#,
    );

    for x in pulse::recent_signals(3, false)
        .unwrap_or_default()
        .iter()
        .filter(|x| now - x.at < 2 * 86400)
    {
        write!(
            s,
            r#"<a class="pr-brief pr-signal" href="/pulse#headlines"><label>Seismograph</label><b>{}</b><p>{}</p></a>"#,
            esc(&x.title),
            esc(&x.detail)
        )?;
    }

    s.push_str(
        r#"<form id="composer" class="pr-composer" action="/stream/post" hidden>
  <textarea name="text" required maxlength="2000" placeholder="Ссылка, тезис или вопрос в Пульс…"></textarea>
  <div class="ed-composer-bar">
    <button type="submit" value="note">В ленту</button>
    <button type="submit" value="like" class="ss-soft">♥ В номер</button>
    <button type="submit" value="investigate" class="ss-primary">Разобрать</button>
    <output id="composer-out"></output>
  </div>
</form>"#,
    );

    let mut feed_entries: Vec<(i64, Item, usize, Option<String>)> = wire_items
        .iter()
        .filter(|(i, _, _)| !hero_ids.contains(&i.id))
        .take(100)
        .cloned()
        .map(|(i, cnt, bs)| (i.at, i, cnt, bs))
        .collect();
    feed_entries.sort_by_key(|a| std::cmp::Reverse(a.0));

    // Unified Pulse Controls: Type Tabs + Topic Radar Chips (exact counts over rendered feed!) + Inline Search
    s.push_str(
        r#"<div class="pr-controls">
  <div class="stream-tabs" role="tablist">
    <button data-tab="all" aria-pressed="true">Всё</button>
    <button data-tab="news" aria-pressed="false">Новости</button>
    <button data-tab="release" aria-pressed="false">Релизы</button>
    <button data-tab="paper" aria-pressed="false">Наука</button>
    <button data-tab="mine" aria-pressed="false">♥</button>
  </div>"#,
    );

    if let Some(p) = &c.pulse {
        let mut ranked = Vec::new();
        for (idx, name) in p.topics.keys().enumerate() {
            let count = feed_entries
                .iter()
                .filter(|(_, i, _, _)| pulse::tags(i, p).contains(&name.as_str()))
                .count();
            if count > 0 {
                ranked.push((count, idx, name));
            }
        }
        ranked.sort_by_key(|x| std::cmp::Reverse(x.0));
        if !ranked.is_empty() {
            s.push_str(r#"<div class="pr-topics" aria-label="Темы Пульса">"#);
            for (cnt, idx, name) in ranked.into_iter().take(6) {
                write!(
                    s,
                    r#"<button class="pr-chip" data-topic-filter="{idx}" aria-pressed="false">{} <span>{cnt}</span></button>"#,
                    esc(name)
                )?;
            }
            s.push_str("</div>");
        }
    }

    s.push_str(
        r#"<input id="stream-q" class="pr-search" type="search" placeholder="Поиск по Пульсу…" aria-label="Фильтр Пульса">
</div>
<button id="new-tweets" class="new-tweets-pill" hidden>↑ Новые публикации — обновить</button>
<div class="pr-scroll"><div id="tweets" class="pr-list">"#,
    );

    for (_, item, sources_count, blindspot) in &feed_entries {
        let tags = c
            .pulse
            .as_ref()
            .map(|p| pulse::tags(item, p))
            .unwrap_or_default();
        let tag_ids = topic_keys
            .iter()
            .enumerate()
            .filter(|(_, name)| tags.contains(&name.as_str()))
            .map(|(i, _)| i.to_string())
            .collect::<Vec<_>>()
            .join(" ");
        let (liked, pub_id) = match likes.get(&item.id) {
            Some((_, link)) => (true, link.as_deref()),
            None => (false, None),
        };
        let starred = starred_ids.contains(&item.id);
        s.push_str(&render_pulse_rail_item(
            item,
            *sources_count,
            blindspot.as_deref(),
            now,
            &tag_ids,
            liked,
            pub_id,
            starred,
        ));
    }
    s.push_str(r#"</div></div><div class="pr-foot"><span>♡ в план · ☆ полка · → разбор</span><a href="/pulse">Все события ↗</a></div></aside></div>"#);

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
    let now = pulse::now();
    let mut wire_hits = Vec::new();
    for item in pulse::items(now - 30 * 86400, now + 60).unwrap_or_default() {
        let hay = format!("{} {} {}", item.title, item.text, item.source).to_lowercase();
        if terms.iter().all(|w| hay.contains(w)) {
            wire_hits.push(item);
            if wire_hits.len() >= 20 {
                break;
            }
        }
    }
    if !wire_hits.is_empty() {
        s.push_str("<h2>В ленте Пульса</h2>");
        for item in wire_hits {
            let _ = write!(
                s,
                r#"<a class="row" href="{}" target="_blank" rel="noreferrer"><time>{}</time><div><span>{}</span><h3>{}</h3></div><small>{}</small></a>"#,
                esc(&item.url),
                datetime(item.at),
                esc(&item.source),
                esc(&item.title),
                kind_label(&item.kind)
            );
        }
        found = true;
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
                kind_label(&item.kind)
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
