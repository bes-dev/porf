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
#[allow(dead_code)]
pub(super) fn strip() -> Result<String> {
    let Some(b) = pulse::latest()? else {
        return Ok(String::new());
    };
    Ok(format!(
        r#"<a class="flash" href="/pulse"><b>Пульс</b><span>{}</span><time>{} ↗</time></a>"#,
        esc(&b.digest.title),
        datetime(b.stamp)
    ))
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
fn top(stories: &[Story], stamp: i64) -> Result<String> {
    let recent = |at: i64| stamp - at < 2 * 86400;
    let signals: String = signals::recent(6)?
        .iter()
        .filter(|x| recent(x.at))
        .map(|x| {
            format!(
                r##"<a class="signal" href="{}"><label>{}</label><b>{}</b><span>{} · {}</span></a>"##,
                if x.url.is_empty() { "#wire".into() } else { esc(&x.url) },
                if x.kind == "spike" { "Всплеск" } else { "Подхвачено" },
                esc(&x.title),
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
            format!(
                r#"<div class="topstory"><label>{}{}</label><h3><a href="{}" target="_blank" rel="noreferrer">{}</a></h3><small>{} · {}</small></div>"#,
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
        r#"<section id="headlines"><h2>Главное за двое суток</h2><p>Темы, которые растут быстрее обычного, и сюжеты, о которых пишут сразу несколько источников.</p><div class="signals">{signals}</div><div class="topstories">{leading}</div></section>"#
    ))
}
/// Пульс для программ: сигналы, сюжеты за неделю и темы.
pub(super) fn api() -> Result<serde_json::Value> {
    let p = config()?.pulse.context("Мониторинг отключён")?;
    let stamp = pulse::now();
    let stories = stories::recent(&p, stamp - 7 * 86400, stamp)?;
    Ok(json!({"signals":signals::recent(50)?,"stories":stories,"topics":p.topics}))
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
    write!(
        s,
        r##"<div class="pulsebar" data-check="{time}"><a href="/pulse"><b>Пульс</b></a><span class="{}">{label}</span><a href="#liked">♥ Мои заявки <span id="like-count">{}</span></a><button id="refresh-wire">Обновить</button></div><output id="message" aria-live="polite"></output>"##,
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
    s.push_str(&top(&stories, stamp)?);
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
