use super::*;
use pulse::{Item, Snapshot, Week, datetime};
use std::collections::BTreeMap;
use stories::Story;
type Likes = BTreeMap<String, (Item, Option<String>)>;
fn heart(id: &str, likes: &Likes) -> String {
    if let Some((_, Some(article))) = likes.get(id) {
        return format!(r#"<a class="published" href="/read/{article}">Разбор ↗</a>"#);
    }
    let on = likes.contains_key(id);
    format!(
        r#"<button class="heart" data-heart="{id}" aria-label="Заявка на разбор" title="Предложить разбор в еженедельный номер" aria-pressed="{on}">{}</button>"#,
        if on { "♥" } else { "♡" }
    )
}
fn source(i: &Item) -> String {
    format!(
        r#"<a class="origin" target="_blank" rel="noreferrer" href="{}">{} ↗</a>"#,
        esc(&i.url),
        esc(&i.source)
    )
}
fn kind(i: &Item) -> &str {
    match i.kind.as_str() {
        "release" => "Релиз",
        "paper" => "Исследование",
        _ => "Новость",
    }
}
fn notes(snap: &Snapshot, likes: Option<&Likes>) -> String {
    let mut s = String::new();
    for n in &snap.digest.notes {
        if let Some(i) = snap.sources.iter().find(|i| i.id == n.id) {
            let action = likes.map(|l| heart(&i.id, l)).unwrap_or_default();
            write!(s,r#"<section id="note-{}" class="dispatch-note"><div>{}<time>{}</time>{action}</div><h3>{}</h3><p>{}</p></section>"#,i.id,source(i),datetime(i.at),esc(&n.title),inline_code(&n.text)).unwrap();
        }
    }
    s
}
fn chart(label: &str, counts: &[usize]) -> String {
    let peak = counts.iter().max().copied().unwrap_or(1).max(1);
    let mut s = format!(
        r#"<svg viewBox="0 0 140 32" role="img" aria-label="{} · {:?}">"#,
        esc(label),
        counts
    );
    for (j, x) in counts.iter().enumerate() {
        let height = (x * 30 / peak).max(1);
        write!(s,r#"<rect x="{}" y="{}" width="8" height="{height}" rx="1" fill="{}"><title>{}</title></rect>"#,10*j,31-height,if j<7{"#cac5e9"}else{"#5031bf"},i18n::plural(*x,["публикация","публикации","публикаций"])).unwrap();
    }
    s.push_str("</svg>");
    s
}
fn dynamics(items: &[Item], stamp: i64, p: &pulse::Settings) -> String {
    let mut s = String::from(
        r#"<aside class="momentum"><h2>Динамика тем</h2><p>Предыдущие сутки → последние 24 часа. Сверху темы с наибольшим приростом публикаций.</p>"#,
    );
    let mut ranked = Vec::new();
    for (idx, name) in p.topics.keys().enumerate() {
        let mut counts = [0usize; 14];
        let mut prev: i32 = 0;
        let mut current = 0;
        for i in items {
            let age = (stamp - i.at).max(0);
            if age >= 14 * 86400 || !pulse::tags(i, p).contains(&name.as_str()) {
                continue;
            }
            counts[13 - (age / 86400) as usize] += 1;
            if age < 86400 {
                current += 1
            } else if age < 172800 {
                prev += 1
            }
        }
        ranked.push((current - prev, current, prev, idx, name, counts));
    }
    ranked.sort_by_key(|x| std::cmp::Reverse((x.0, x.1)));
    for (_, current, prev, idx, name, counts) in ranked {
        write!(s,r#"<button data-trend="{idx}" aria-pressed="false"><span>{}</span>{}<b>{prev} → {current}</b></button>"#,esc(name),chart(name,&counts)).unwrap();
    }
    s.push_str("<small>Один столбик за сутки, слева направо за 14 дней. Одна запись может относиться к нескольким темам. Данные в начале наблюдений могут быть неполными. Нажмите тему, чтобы отфильтровать ленту.</small></aside>");
    s
}
fn names(s: &Story) -> String {
    let mut seen = std::collections::HashSet::new();
    s.items
        .iter()
        .filter(|i| seen.insert(i.source.as_str()))
        .map(|i| {
            format!(
                r#"<a href="{}" target="_blank" rel="noreferrer">{}</a>"#,
                esc(&i.url),
                esc(&i.source)
            )
        })
        .collect::<Vec<_>>()
        .join(", ")
}
fn line(story: &Story, l: &Likes, p: &pulse::Settings, stamp: i64) -> String {
    let i = story.lead();
    let ids = p
        .topics
        .keys()
        .enumerate()
        .filter(|(_, name)| story.topics.contains(name))
        .map(|(j, _)| j.to_string())
        .collect::<Vec<_>>()
        .join(" ");
    let mut notes = esc(&story.topics.join(" · "));
    if let Some(bs) = &story.blindspot {
        if !notes.is_empty() {
            notes.push_str(" · ");
        }
        write!(
            notes,
            r#"<span class="bs-tag">Blindspot: {}</span>"#,
            esc(bs)
        )
        .unwrap();
    }
    if story.items.len() > 1 {
        if !notes.is_empty() {
            notes.push_str(" · ");
        }
        write!(
            notes,
            "{} · источники: {}",
            i18n::plural(story.items.len(), ["запись", "записи", "записей"]),
            names(story)
        )
        .unwrap();
    }
    if !story.entities.is_empty() {
        let ents = story
            .entities
            .iter()
            .take(4)
            .map(|e| {
                format!(
                    r#"<a class="ent-chip" href="/entity/{}">{}</a>"#,
                    esc(&e.slug),
                    esc(&e.name)
                )
            })
            .collect::<Vec<_>>()
            .join(" ");
        if !notes.is_empty() {
            notes.push_str(" · ");
        }
        notes.push_str(&ents);
    }
    format!(
        r#"<div class="wireitem" data-key="{}" data-tags="{ids}" data-stamp="{}" data-type="{}"><div><time>{}</time><label>{}</label>{}</div><div><a href="{}" target="_blank" rel="noreferrer">{}</a><small>{notes}</small></div>{}</div>"#,
        i.id,
        story.last.min(stamp),
        i.kind,
        datetime(story.last),
        kind(i),
        source(i),
        esc(&i.url),
        esc(&i.title),
        heart(&i.id, l)
    )
}
/// Сигналы и сюжеты, о которых пишут сразу несколько источников.
fn top(stories: &[Story], p: &pulse::Settings, stamp: i64) -> Result<String> {
    let recent = |at: i64| stamp - at < 2 * 86400;
    let topic_index = |key: &str| -> Option<usize> {
        let topic_name = key.split(':').nth(1)?;
        p.topics.keys().position(|k| k == topic_name)
    };
    let signals: String = signals::recent(10)?
        .iter()
        .filter(|x| recent(x.at))
        .map(|x| {
            let kind_badge = match x.kind.as_str() {
                "watchlist" => "Watchlist",
                "velocity" => "Ускорение 3ч",
                "spike" => "Всплеск",
                "novelty" => "Новая волна",
                "seismo:cross_domain" => "Seismograph · Cross-Domain",
                "seismo:blindspot" => "Seismograph · Blindspot",
                "seismo:rule_match" => "Seismograph · Rule",
                "seismo:burst" => "Seismograph · Burst",
                k if k.starts_with("seismo") => "Seismograph",
                _ => "Подхвачено",
            };
            let is_seismo = x.kind.starts_with("seismo");
            let badge_cls = if x.kind == "seismo:blindspot" {
                r#" class="seismo-badge seismo-bs""#
            } else if is_seismo {
                r#" class="seismo-badge""#
            } else {
                ""
            };
            let inv_btn = if is_seismo {
                format!(
                    r#"<form method="post" action="/investigate" style="display:inline"><input type="hidden" name="topic" value="{}"><input type="hidden" name="urls" value="{}"><button class="btn-sm" title="Запустить расследование в Millwright">⚡</button></form>"#,
                    esc(&cut(&x.title, 200)),
                    esc(&x.url)
                )
            } else {
                String::new()
            };
            let sev_cls = match x.severity.as_str() {
                "critical" => "sig-crit",
                "high" => "sig-high",
                _ => "sig-info",
            };
            let spike_attr = if matches!(x.kind.as_str(), "spike" | "velocity") {
                topic_index(&x.key)
                    .map(|idx| format!(r#" data-spike-topic="{idx}""#))
                    .unwrap_or_default()
            } else {
                String::new()
            };
            let link = if x.url.is_empty() {
                format!(
                    r##"<a href="#wire"{spike_attr}><b>{}</b></a>"##,
                    esc(&x.title)
                )
            } else {
                format!(
                    r#"<a href="{}" target="_blank" rel="noreferrer"><b>{}</b></a>"#,
                    esc(&x.url),
                    esc(&x.title)
                )
            };
            format!(
                r#"<div class="signal {sev_cls}" data-sig-key="{}"><div class="sig-head"><label{badge_cls}>{kind_badge}</label><span class="sig-acts">{inv_btn}<button type="button" class="btn-sm" data-sig-act="ack" title="Подтвердить">✓</button><button type="button" class="btn-sm" data-sig-act="muted" title="Скрыть">×</button></span></div>{link}<span>{} · {}</span></div>"#,
                esc(&x.key),
                esc(&x.detail),
                datetime(x.at)
            )
        })
        .collect();
    let mut ranked: Vec<&Story> = stories
        .iter()
        .filter(|x| recent(x.last) && x.sources > 1 && x.lead().kind != "release")
        .collect();
    ranked.sort_by(|a, b| b.score.total_cmp(&a.score));
    let leading: String = ranked
        .iter()
        .take(8)
        .map(|x| {
            let bs = x
                .blindspot
                .as_deref()
                .map(|b| format!(r#" · <span class="bs-tag">Blindspot: {}</span>"#, esc(b)))
                .unwrap_or_default();
            format!(
                r#"<div class="topstory"><label>{}{}{bs}</label><h3><a href="{}" target="_blank" rel="noreferrer">{}</a></h3><small>{} · {}</small></div>"#,
                i18n::plural(x.sources, ["источник", "источника", "источников"]),
                x.topics.first().map(|t| format!(" · {}", esc(t))).unwrap_or_default(),
                esc(&x.lead().url),
                esc(&x.lead().title),
                names(x),
                datetime(x.last)
            )
        })
        .collect();
    if signals.is_empty() && leading.is_empty() {
        return Ok(String::new());
    }
    Ok(format!(
        r#"<section id="headlines"><h2>Главное за двое суток</h2><p>Сигналы watchlists, ускорения, всплески, новые волны и сюжеты с несколькими источниками.</p><div class="signals">{signals}</div><div class="topstories">{leading}</div></section>"#
    ))
}
/// Пульс для программ: сигналы, сюжеты за неделю, сущности и темы.
pub(super) fn api() -> Result<serde_json::Value> {
    let p = config()?.pulse.context("Мониторинг отключён")?;
    let stamp = pulse::now();
    let stories = stories::recent(&p, stamp - 7 * 86400, stamp)?;
    Ok(json!({
        "signals": signals::recent(50)?,
        "stories": stories,
        "entities": entities::top(7, 25)?,
        "topics": p.topics
    }))
}
pub(super) fn page() -> Result<Html<String>> {
    let Some(p) = config()?.pulse else {
        return Ok(shell("Пульс", "Мониторинг отключён".into()));
    };
    let stamp = pulse::now();
    let likes = pulse::likes()?;
    let stories = stories::recent(&p, stamp - 14 * 86400, stamp)?;
    let items: Vec<Item> = stories.iter().map(|s| s.lead().clone()).collect();
    let mut s = String::new();
    let (time, ok, total, failed) = pulse::scan()?.unwrap_or_default();
    let label = if time == 0 {
        "Ожидаем первый сбор".into()
    } else {
        format!(
            "Проверка {} · получено ответов {ok}/{total}",
            datetime(time)
        )
    };
    let active = ok > 0 && !ops::paused() && stamp - time < i64::from(p.interval_minutes) * 120;
    let seismo_link = if p.seismograph_url.trim().is_empty() {
        String::new()
    } else {
        format!(
            r#"<a href="{}" target="_blank" rel="noreferrer">Seismograph Deck ↗</a>"#,
            esc(p.seismograph_url.trim())
        )
    };
    write!(
        s,
        r##"<div class="pulsebar" data-check="{time}"><a href="/pulse"><b>Пульс</b></a><span class="{}">{label}</span>{seismo_link}<a href="#liked">♥ Мои заявки <span id="like-count">{}</span></a><button id="refresh-wire">Обновить</button></div><output id="message" aria-live="polite"></output>"##,
        if active { "online" } else { "stale" },
        likes.len()
    )?;
    if !active {
        s.push_str("<p>Автоматическое обновление приостановлено или данные устарели.</p>")
    }
    if !failed.is_empty() {
        write!(s, "<p>Нет ответа от {}</p>", esc(&failed))?
    }
    s.push_str(r#"<div class="monitor"><div>"#);
    if let Some(b) = pulse::latest()? {
        write!(
            s,
            r#"<label>Сводка {PERSONA_OF} · {}</label><h1>{}</h1><p class="deck">{}</p><div class="digest">{}</div>"#,
            datetime(b.stamp),
            esc(&b.digest.title),
            esc(&b.digest.intro),
            notes(&b, Some(&likes))
        )?;
    } else {
        s.push_str("<h1>Пульс</h1><p>Пока нет сводки. Ниже доступны сообщения источников.</p>")
    }
    s.push_str("</div>");
    s.push_str(&dynamics(&items, stamp, &p));
    s.push_str("</div>");
    s.push_str(&top(&stories, &p, stamp)?);
    let top_ents = entities::top(7, 14).unwrap_or_default();
    if !top_ents.is_empty() {
        s.push_str(r#"<section class="ent-bar"><label>Ключевые сущности за 7 дней</label><div class="ent-chips">"#);
        for e in top_ents {
            write!(
                s,
                r#"<a class="ent-chip" href="/entity/{}">{} <span>{}</span></a>"#,
                esc(&e.slug),
                esc(&e.name),
                e.count
            )?;
        }
        s.push_str("</div></section>");
    }
    write!(
        s,
        r#"<section id="liked"><h2>Мои заявки</h2><p>Отметьте событие сердцем. {PERSONA} выберет один сюжет на неделю и проверит его по нескольким источникам. Связанные лайки усиливают тему. Остальные заявки останутся здесь.</p><div id="queue">"#
    )?;
    for (i, link) in likes.values() {
        write!(
            s,
            r#"<div class="request" data-request="{}"><a href="{}" target="_blank" rel="noreferrer">{}</a><span>{}</span>{}</div>"#,
            i.id,
            esc(&i.url),
            esc(&i.title),
            if link.is_some() {
                "Опубликовано"
            } else {
                "В очереди"
            },
            heart(&i.id, &likes)
        )?;
    }
    s.push_str("</div></section>");
    write!(
        s,
        r#"<section id="wire"><h2>Лента событий</h2><p>Обход каждые {} мин. Сводка обновляется при изменениях не чаще раза в {} ч. Время местное.</p><div class="sections wirefilters"><select aria-label="Период" id="window"><option value="1">За сутки</option><option value="3" selected>За 72 часа</option><option value="7">За неделю</option><option value="14">За 14 дней</option></select><select id="topic" aria-label="Тема"><option value="">Все темы</option>"#,
        p.interval_minutes, p.brief_hours
    )?;
    for (idx, name) in p.topics.keys().enumerate() {
        write!(s, r#"<option value="{idx}">{}</option>"#, esc(name))?;
    }
    s.push_str(r#"</select><select id="kind" aria-label="Тип"><option value="">Все источники</option><option value="news">Новости</option><option value="release">Релизы</option><option value="paper">Исследования</option></select><input id="wire-search" type="search" aria-label="Поиск по событиям" placeholder="Найти в ленте"></div><output id="total"></output>"#);
    for story in &stories {
        s.push_str(&line(story, &likes, &p, stamp))
    }
    s.push_str(r#"<button id="wire-more" hidden>Ещё события ↓</button></section>"#);
    Ok(shell("Пульс", s))
}
pub(super) async fn heart_update(Route(id): Route<String>, Form(action): Form<Action>) -> Response {
    match pulse::like(&id, action.value == 1) {
        Ok(()) => StatusCode::OK.into_response(),
        Err(_) => StatusCode::CONFLICT.into_response(),
    }
}
#[derive(Deserialize)]
pub(super) struct SignalStatusForm {
    key: String,
    status: String,
}
pub(super) async fn signal_status(Form(f): Form<SignalStatusForm>) -> Response {
    match signals::set_status(&f.key, &f.status) {
        Ok(()) => StatusCode::OK.into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    }
}
pub(super) fn entity_page(slug: &str) -> Result<Html<String>> {
    let (name, items, co) = entities::timeline(slug, 60)?;
    let mut s = format!(
        r#"<div class="line"><a class="back" href="/pulse">← Пульс</a><label>Сущность · {}</label></div><h1>{}</h1>"#,
        i18n::plural(items.len(), ["упоминание", "упоминания", "упоминаний"]),
        esc(&name)
    );
    if !co.is_empty() {
        s.push_str(r#"<div class="ent-bar"><label>Часто рядом</label><div class="ent-chips">"#);
        for e in &co {
            write!(
                s,
                r#"<a class="ent-chip" href="/entity/{}">{} <span>{}</span></a>"#,
                esc(&e.slug),
                esc(&e.name),
                e.count
            )?;
        }
        s.push_str("</div></div>");
    }
    // Related published articles from the edition archive
    let needle = name.to_lowercase();
    let mut matched_articles = String::new();
    for (num, issue) in archive()? {
        for a in issue.articles {
            let hay = format!("{} {} {}", a.story.title, a.story.lead, a.thread).to_lowercase();
            if hay.contains(&needle) {
                let _ = write!(
                    matched_articles,
                    r#"<a class="row" href="/read/{}"><time>№ {num:03} · {}</time><div><span>{}</span><h3>{}</h3></div></a>"#,
                    a.id,
                    day(&issue.date),
                    esc(&a.section),
                    esc(&a.story.title)
                );
            }
        }
    }
    if !matched_articles.is_empty() {
        write!(
            s,
            "<section><h2>В выпусках {NAME}</h2>{matched_articles}</section>"
        )?;
    }
    s.push_str("<section><h2>Хронология Пульса</h2>");
    if items.is_empty() {
        s.push_str("<p>Упоминаний этой сущности за последние 60 дней не найдено.</p>");
    } else {
        for i in &items {
            write!(
                s,
                r#"<div class="wireitem"><div><time>{}</time><label>{}</label>{}</div><div><a href="{}" target="_blank" rel="noreferrer">{}</a><small>{}</small></div></div>"#,
                datetime(i.at),
                kind(i),
                source(i),
                esc(&i.url),
                esc(&i.title),
                esc(&cut(&i.text, 180))
            )?;
        }
    }
    s.push_str("</section>");
    Ok(shell(&name, s))
}
pub(super) async fn refresh() -> Response {
    background(tokio::spawn(async {
        if pulse::scan()?.is_none_or(|(t, _, _, _)| pulse::now() - t >= 60) {
            pulse::collect(&config()?).await?;
        }
        Ok(())
    }))
    .await
}
pub(super) fn week(s: &mut String, n: i64, week: &Week, offline: bool) -> Result<()> {
    for (idx, section) in week.sections.iter().enumerate() {
        write!(
            s,
            r#"<section class="week" id="week-{idx}"><h2>{}</h2><p class="deck">{}</p><div class="digest">{}</div></section>"#,
            esc(&section.digest.title),
            esc(&section.digest.intro),
            notes(section, None)
        )?;
    }
    if !week.essays.is_empty() {
        s.push_str(r#"<section class="week" id="translations"><h2>Переводы недели</h2>"#);
        for (id, author, title) in &week.essays {
            if offline {
                let p = essays::get(id)?;
                write!(
                    s,
                    r#"<article class="essay"><label>{}</label><h2>{}</h2><a href="{}">Оригинал ↗</a>{}</article>"#,
                    esc(author),
                    esc(title),
                    esc(&p.url),
                    render_post(&p.translation)
                )?;
                continue;
            }
            write!(
                s,
                r#"<a class="choice" href="/essay/{id}"><label>{}</label><h3>{} ↗</h3></a>"#,
                esc(author),
                esc(title)
            )?;
        }
        s.push_str("</section>");
    }
    if let Some((_, l)) = voice::letters()?.into_iter().find(|(num, _)| *num == n) {
        write!(
            s,
            r#"<article class="column" id="after"><label>{PERSONA} · После сдачи</label><h2>{}</h2>"#,
            esc(&l.title)
        )?;
        for p in l.paragraphs {
            write!(s, "<p>{}</p>", esc(&p))?;
        }
        write!(s, "<blockquote>{}</blockquote></article>", esc(&l.question))?;
    }
    Ok(())
}

fn inline_code(raw: &str) -> String {
    let mut result = String::new();
    for (i, part) in raw.split(char::from(96)).enumerate() {
        if i % 2 == 1 {
            write!(result, "<code>{}</code>", esc(part)).unwrap()
        } else {
            result.push_str(&esc(part))
        }
    }
    result
}
