use super::*;
use essays::Summary as Post;
use pulse::{Item, datetime};

fn title(p: &Post) -> &str {
    if p.russian.is_empty() {
        &p.title
    } else {
        &p.russian
    }
}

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

fn essay_tile(p: &Post) -> String {
    let lang_badge = if p.ready {
        format!(" · {}", profile::get().lang.to_uppercase())
    } else {
        String::new()
    };
    let intro = snippet(&p.intro, 110);
    let intro_html = if intro.is_empty() {
        String::new()
    } else {
        format!("<p>{intro}</p>")
    };
    format!(
        r#"<a class="essay-tile" href="/essay/{}"><span class="et-meta">{} · {}{lang_badge}</span><h4>{}</h4>{intro_html}</a>"#,
        p.id,
        esc(&p.author),
        day(&p.date),
        esc(title(p))
    )
}

fn column(n: i64, l: &voice::Letter) -> String {
    format!(
        r#"<a class="ed-quote" href="/notebook#column-{n}"><label>Колонка {PERSONA_OF}</label><h3>{}</h3><p>{}</p><span>Читать целиком ↗</span></a>"#,
        esc(&l.title),
        snippet(l.paragraphs.first().map_or("", String::as_str), 165)
    )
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
            r#"<button class="ss-act ss-dig" data-dig="{}" title="Разобрать в DarkFactory">⚡</button>"#,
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
    let issues = archive()?;
    let letters = voice::letters()?;
    let posts = essays::catalog(&c, None)?;
    let now = pulse::now();
    let today = Local::now().date_naive().to_string();
    let likes = pulse::likes().unwrap_or_default();
    let clustered = c
        .pulse
        .as_ref()
        .and_then(|p| stories::recent(p, now - 14 * 86400, now).ok());
    let wire_items: Vec<(Item, usize, Option<String>)> = if let Some(list) = clustered {
        let mut seen_repos = HashSet::new();
        list.into_iter()
            .filter_map(|st| {
                let lead = st.lead().clone();
                if lead.kind == "release" && !seen_repos.insert(lead.source.clone()) {
                    return None;
                }
                Some((lead, st.sources, st.blindspot))
            })
            .collect()
    } else {
        let raw_wire = pulse::unique(pulse::items(now - 14 * 86400, now + 60).unwrap_or_default());
        curate_wire(raw_wire)
            .into_iter()
            .map(|i| (i, 1, None))
            .collect()
    };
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

    let current = issues.first().filter(|(_, i)| !i.articles.is_empty());
    let edition_meta = if let Some((n, i)) = current {
        format!(
            r#"<a class="dl-issue" href="/issue/{n}">Выпуск № {n:03} · {} — {} ↗</a>"#,
            day(&i.date),
            esc(&i.title)
        )
    } else {
        format!(r#"<span class="dl-date">{}</span>"#, day(&today))
    };

    // 2-Zone World-Class Editorial Architecture (FT / Bloomberg / The Verge):
    // Left (~68%): Main Broadsheet (Lead Split + 3-Col Secondary + Opinion & 2x2 Essayists)
    // Right (360px): Unified «ПУЛЬС» Live Rail (type filters + topic radar pills + scrollable wire)
    let mut s = format!(r#"<div class="front-stage" data-latest="{latest_stamp}">"#);

    // ===== LEFT ZONE: MAIN EDITORIAL BROADSHEET =====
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
            r#"<a class="breaking-banner" href="{}" style="display:flex;align-items:center;gap:10px;padding:10px 14px;margin-bottom:14px;border-radius:8px;background:rgba(185,28,28,.12);border:1px solid rgba(185,28,28,.38);color:inherit;text-decoration:none"><strong style="background:#b91c1c;color:#fff;font-size:11px;padding:2px 7px;border-radius:4px;letter-spacing:.6px">СРОЧНО</strong><span style="font-weight:600">{}</span><span style="margin-left:auto;opacity:.75">↗</span></a>"#,
            esc(href),
            esc(&fp.breaking_text)
        )?;
    }
    write!(
        s,
        r#"<div class="ed-dateline"><div>{edition_meta}</div><div style="display:flex;gap:12px"><a href="/tags">Теги</a><a href="/authors">Авторы</a><a href="/notebook">Записная книжка ↗</a></div></div>"#
    )?;

    let mut hero_ids: HashSet<String> = HashSet::new();
    let curated_hero: Option<(i64, &Article)> = if !fp.hero_article_id.trim().is_empty() {
        issues.iter().find_map(|(num, iss)| {
            iss.articles
                .iter()
                .find(|a| a.id == fp.hero_article_id.trim() && a.is_public())
                .map(|a| (*num, a))
        })
    } else {
        None
    };

    if let Some((n, i)) = current {
        let lead = curated_hero.map(|(_, a)| a).unwrap_or(&i.articles[0]);
        write!(
            s,
            r#"<a class="lead-split" href="{}"><div class="lead-copy"><label>{} · {} мин · {}</label><h1>{}</h1><p>{}</p></div><div class="lead-art">{}</div></a>"#,
            esc(&lead.canonical_path()),
            esc(&lead.section),
            minutes(lead),
            i18n::plural(lead.sources.len(), ["источник", "источника", "источников"]),
            esc(&lead.story.title),
            esc(&lead.story.lead),
            art(0, &lead.id),
        )?;
        let _ = n;
        let pinned = cms::pinned_articles(3).unwrap_or_default();
        let mut shown_sec: HashSet<String> = HashSet::from([lead.id.clone()]);
        s.push_str(r#"<div class="sec-row">"#);
        let mut sec_count = 0usize;
        for p_art in &pinned {
            if sec_count >= 3 {
                break;
            }
            if shown_sec.insert(p_art.id.clone()) {
                write!(
                    s,
                    r#"<a class="sec-card" href="{}"><label>★ {} · № {:03}</label><h3>{}</h3><p>{}</p></a>"#,
                    esc(&p_art.href()),
                    esc(&p_art.section),
                    p_art.issue_num,
                    esc(&p_art.title),
                    snippet(&p_art.lead, 115)
                )?;
                sec_count += 1;
            }
        }
        for a in i
            .articles
            .iter()
            .filter(|a| a.is_public() && shown_sec.insert(a.id.clone()))
            .take(3usize.saturating_sub(sec_count))
        {
            write!(
                s,
                r#"<a class="sec-card" href="{}"><label>{} · {} мин</label><h3>{}</h3><p>{}</p></a>"#,
                esc(&a.canonical_path()),
                esc(&a.section),
                minutes(a),
                esc(&a.story.title),
                snippet(&a.story.lead, 115)
            )?;
        }
        s.push_str("</div>");
        let series_list = cms::list_series().unwrap_or_default();
        if !series_list.is_empty() {
            s.push_str(r#"<section class="series-strip" style="margin:14px 0"><div class="shelf"><h2>Спецпроекты и серии</h2><a href="/tags">Все теги ↗</a></div><div class="sec-row">"#);
            let featured_slug = fp.featured_series.trim();
            let mut ordered = series_list;
            if !featured_slug.is_empty() {
                ordered.sort_by_key(|ser| ser.slug != featured_slug);
            }
            for ser in ordered.into_iter().take(3) {
                let _ = write!(
                    s,
                    r#"<a class="sec-card" href="/series/{}"><label>Серия · {}</label><h3>{}</h3><p>{}</p></a>"#,
                    esc(&ser.slug),
                    i18n::plural(ser.count, ["материал", "материала", "материалов"]),
                    esc(&ser.title),
                    esc(&cut(&ser.description, 110))
                );
            }
            s.push_str("</div></section>");
        }
        if i.articles.len() > 4 {
            write!(
                s,
                r#"<div class="ed-more-row"><a href="/issue/{n}">Все материалы выпуска № {n:03} ({}) ↗</a></div>"#,
                i.articles.len()
            )?;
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
            r#"<a class="lead-split" href="{}" target="_blank" rel="noreferrer"><div class="lead-copy"><label>Главный сюжет · {} · {}</label><h1>{}</h1><p>{}</p></div><div class="lead-art">{}</div></a>"#,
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

    // Lower Editorial Tier: Opinion / Porfiry + 2×2 Essayists Grid
    s.push_str(r#"<section class="ed-lower"><div class="ed-opinion">"#);
    if let Some((n, l)) = letters.first() {
        s.push_str(&column(*n, l));
    } else if let Some(t) = topics::next(&c)? {
        write!(
            s,
            r##"<a class="ed-quote" href="/notebook#themes"><label>Вопрос редакции · {}</label><h3>{}</h3><span>Записная книжка ↗</span></a>"##,
            esc(&t.name),
            esc(&t.question)
        )?;
    }
    s.push_str("</div>");
    if !posts.is_empty() {
        s.push_str(r#"<div class="ed-essays"><div class="ed-kicker"><label>Эссеисты</label><a href="/essays">Все ↗</a></div><div class="essays-grid">"#);
        for p in posts.iter().take(4) {
            s.push_str(&essay_tile(p));
        }
        s.push_str("</div></div>");
    }
    s.push_str("</section></div>");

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

    if let Some(b) = pulse::latest().ok().flatten() {
        write!(
            s,
            r#"<a class="pr-brief" href="/pulse"><label>Сводка дня</label><b>{}</b><p>{}</p></a>"#,
            esc(&b.digest.title),
            snippet(&b.digest.intro, 110)
        )?;
    }

    for x in signals::recent(2)
        .unwrap_or_default()
        .iter()
        .filter(|x| now - x.at < 86400)
    {
        write!(
            s,
            r#"<a class="pr-brief pr-signal" href="/pulse#headlines"><label>Сигнал</label><b>{}</b><p>{}</p></a>"#,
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
    s.push_str(r#"</div></div><div class="pr-foot"><span>♡ номер · ☆ полка · ⚡ разбор</span><a href="/pulse">Все события ↗</a></div></aside></div>"#);

    Ok(shell("Главная", s))
}

struct Row<'a> {
    date: &'a str,
    kind: &'static str,
    source: String,
    title: &'a str,
    url: String,
}
impl<'a> Row<'a> {
    fn essay(p: &'a Post) -> Self {
        Self {
            date: &p.date,
            kind: if !p.ready { "original" } else { "translated" },
            source: p.author.clone(),
            title: title(p),
            url: format!("/essay/{}", p.id),
        }
    }
    fn html(&self) -> String {
        let info = match self.kind {
            "original" => "Перевод по запросу",
            "translated" => "Переведено",
            _ => "",
        };
        format!(
            r#"<a class="row" data-kind="{}" href="{}"><time>{}</time><div><span>{}</span><h3>{}</h3></div><small>{info}</small></a>"#,
            self.kind,
            self.url,
            day(self.date),
            esc(&self.source),
            esc(self.title)
        )
    }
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
    for (n, i) in archive()? {
        if let Some(w) = pulse::weekly(n)? {
            for section in w.sections {
                for note in section.digest.notes {
                    let text = format!("{} {} {}", section.digest.title, note.title, note.text)
                        .to_lowercase();
                    if terms.iter().all(|word| text.contains(word)) {
                        found = true;
                        s.push_str(
                            &Row {
                                date: &i.date,
                                kind: "weekly",
                                source: format!("{NAME} № {n:03} · {}", section.digest.title),
                                title: &note.title,
                                url: format!("/issue/{n}#note-{}", note.id),
                            }
                            .html(),
                        );
                    }
                }
            }
        }
    }
    for (n, l) in voice::letters()? {
        let text = format!(
            "{PERSONA} {} {} {}",
            l.title,
            l.paragraphs.join(" "),
            l.question
        )
        .to_lowercase();
        if terms.iter().all(|word| text.contains(word)) {
            s.push_str(&column(n, &l));
            found = true;
        }
    }
    for p in essays::catalog(&config()?, Some(&terms))? {
        s.push_str(&Row::essay(&p).html());
        found = true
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

pub(super) fn related(
    id: &str,
    section: Option<&str>,
    next: Option<&str>,
    text: &str,
) -> Result<String> {
    let c = config()?;
    let topics: Vec<_> = c.topics.iter().filter(|t| t.matches(text)).collect();
    let mut links = Vec::new();
    for (_, i) in archive()? {
        for a in i.articles {
            if a.id == id || Some(a.id.as_str()) == next {
                continue;
            }
            let candidate = format!("{} {} {}", a.section, a.story.title, a.story.lead);
            if topics
                .iter()
                .any(|t| t.name == a.section || t.matches(&candidate))
            {
                links.push(format!(
                    r#"<a class="brief" href="/read/{}"><span>{NAME} · {}</span><h3>{}</h3></a>"#,
                    a.id,
                    esc(&a.section),
                    esc(&a.story.title)
                ));
                break;
            }
        }
        if !links.is_empty() {
            break;
        }
    }
    let mut posts = essays::catalog(&c, None)?;
    let author = posts.iter().find(|p| p.id == id).map(|p| p.author.clone());
    let words = section.and_then(|name| c.section_keywords.get(name));
    posts.sort_by_cached_key(|p| {
        (
            !words.is_some_and(|tags| in_section(p, tags)),
            !topics
                .iter()
                .any(|t| t.matches(&format!("{} {} {}", p.title, p.russian, p.intro))),
            Some(&p.author) != author.as_ref(),
            !p.ready,
        )
    });
    for p in posts.iter().filter(|p| p.id != id).take(3 - links.len()) {
        links.push(essay_tile(p))
    }
    Ok(format!(
        r##"<section class="next"><div class="shelf"><h2>Читать дальше</h2><a href="/">На главную ↗</a></div><div>{}</div></section>"##,
        links.join("")
    ))
}

fn in_section(p: &Post, keywords: &[String]) -> bool {
    let text = format!("{} {} {}", p.title, p.russian, p.intro).to_lowercase();
    keywords
        .iter()
        .any(|k| !k.is_empty() && text.contains(&k.to_lowercase()))
}

pub(super) fn section_essays(section: &str, s: &mut String) -> Result<bool> {
    let c = config()?;
    let Some(words) = c.section_keywords.get(section).or_else(|| {
        c.topics
            .iter()
            .find(|t| t.name == section)
            .map(|t| &t.keywords)
    }) else {
        return Ok(false);
    };
    let mut found = false;
    for p in essays::catalog(&c, None)?
        .iter()
        .filter(|p| in_section(p, words))
    {
        if !found {
            s.push_str("<h2>Эссе по теме</h2>");
            found = true;
        }
        s.push_str(&Row::essay(p).html());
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
    #[test]
    fn essay_language_is_visible_in_the_index() {
        let mut p = Post {
            id: "abc".into(),
            title: "A".into(),
            date: "2026-03".into(),
            author: "Автор".into(),
            russian: "Б".into(),
            intro: String::new(),
            ready: false,
        };
        let row = Row::essay(&p);
        assert_eq!(row.kind, "original");
        assert_eq!(row.title, "Б");
        assert!(row.html().contains("/essay/abc"));
        p.ready = true;
        assert_eq!(Row::essay(&p).kind, "translated");
    }
}
