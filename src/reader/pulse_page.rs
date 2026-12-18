//! Страница «Пульс» в PORF — входящие сигналы от внешнего монитора **Seismograph**,
//! редакционная лента (`wire`), заявки читателя (`likes`) и быстрый запуск расследований в Millwright.

use super::*;
use pulse::{Item, datetime};
use std::collections::BTreeMap;

type Likes = BTreeMap<String, (Item, Option<String>)>;

fn heart(id: &str, likes: &Likes) -> String {
    if let Some((_, Some(article))) = likes.get(id) {
        return format!(r#"<a class="published" href="/read/{article}">Разбор ↗</a>"#);
    }
    let on = likes.contains_key(id);
    format!(
        r#"<button class="heart" data-heart="{id}" aria-label="Заявка на разбор" title="Предложить разбор в выпуск" aria-pressed="{on}">{}</button>"#,
        if on { "♥" } else { "♡" }
    )
}

fn kind_label(kind: &str) -> &'static str {
    match kind {
        "seismo" => "Seismograph",
        "release" => "Релиз",
        "paper" => "Исследование",
        "note" => "Заметка",
        _ => "Новость",
    }
}

fn clean_wire_text(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("comments") {
        return String::new();
    }
    let without_disc = trimmed
        .split_once("Обсуждение: http")
        .map_or(trimmed, |(head, _)| head.trim().trim_end_matches('.'));
    cut(
        &without_disc
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" "),
        220,
    )
}

pub(super) fn api() -> Result<serde_json::Value> {
    let stamp = pulse::now();
    let items = pulse::unique(pulse::items(stamp - 7 * 86400, stamp + 60)?);
    let signals = pulse::recent_signals(50, false)?;
    let seismo_url = config()
        .ok()
        .and_then(|c| c.pulse)
        .map(|p| p.seismograph_url)
        .unwrap_or_default();
    Ok(json!({
        "seismograph_url": seismo_url,
        "signals": signals,
        "items": items
    }))
}

pub(super) fn page() -> Result<Html<String>> {
    let p = config()?.pulse.unwrap_or_default();
    let stamp = pulse::now();
    let likes = pulse::likes()?;
    let signals = pulse::recent_signals(25, false)?;
    let items = pulse::unique(pulse::items(stamp - 14 * 86400, stamp + 60)?);
    let topic_keys: Vec<String> = p.topics.keys().cloned().collect();

    let seismo_link = if p.seismograph_url.trim().is_empty() {
        r#"<span>Seismograph webhook: <code>POST /api/seismograph/signal</code></span>"#.to_owned()
    } else {
        format!(
            r#"<a href="{}" target="_blank" rel="noreferrer">Seismograph Deck ↗</a>"#,
            esc(p.seismograph_url.trim())
        )
    };
    let pending_count = likes.values().filter(|(_, a)| a.is_none()).count();

    let mut s = format!(
        r##"<div class="pulsebar">
  <a href="/pulse"><b>Пульс</b></a>
  {seismo_link}
  <a href="#liked">♥ Заявки <span id="like-count">{pending_count}</span></a>
  <button id="refresh-wire">Синхронизировать</button>
</div>
<output id="message" aria-live="polite"></output>"##,
    );

    if !signals.is_empty() {
        s.push_str(
            r#"<section id="headlines"><h2>Сигналы Seismograph</h2><p>Кросс-доменные события, слепые зоны (Blindspots) и аномалии. Нажмите ⚡, чтобы отправить тему в Millwright.</p><div class="signals">"#,
        );
        for x in &signals {
            let kind_badge = match x.kind.as_str() {
                "seismo:cross_domain" => "Seismograph · Cross-Domain",
                "seismo:blindspot" => "Seismograph · Blindspot",
                "seismo:rule_match" => "Seismograph · Rule",
                "seismo:burst" => "Seismograph · Burst",
                _ => "Seismograph",
            };
            let sev_cls = match x.severity.as_str() {
                "critical" => "sig-crit",
                "high" => "sig-high",
                _ => "sig-info",
            };
            let badge_cls = if x.kind == "seismo:blindspot" {
                r#" class="seismo-badge seismo-bs""#
            } else {
                r#" class="seismo-badge""#
            };
            let inv_btn = format!(
                r#"<form method="post" action="/investigate" style="display:inline"><input type="hidden" name="topic" value="{}"><input type="hidden" name="urls" value="{}"><button class="btn-sm" title="Отправить в Millwright">⚡</button></form>"#,
                esc(&cut(&x.title, 200)),
                esc(&x.url)
            );
            let link = if x.url.is_empty() {
                format!(r#"<b>{}</b>"#, esc(&x.title))
            } else {
                format!(
                    r#"<a href="{}" target="_blank" rel="noreferrer"><b>{}</b></a>"#,
                    esc(&x.url),
                    esc(&x.title)
                )
            };
            let _ = write!(
                s,
                r#"<div class="signal {sev_cls}" data-sig-key="{}"><div class="sig-head"><label{badge_cls}>{kind_badge}</label><span class="sig-acts">{inv_btn}<button type="button" class="btn-sm" data-sig-act="ack" title="Подтвердить">✓</button><button type="button" class="btn-sm" data-sig-act="muted" title="Скрыть">×</button></span></div>{link}<span>{} · {}</span></div>"#,
                esc(&x.key),
                esc(&x.detail),
                datetime(x.at)
            );
        }
        s.push_str("</div></section>");
    }

    let topic_opts: String = topic_keys
        .iter()
        .enumerate()
        .map(|(i, name)| format!(r#"<option value="{i}">{}</option>"#, esc(name)))
        .collect();

    let _ = write!(
        s,
        r##"<section id="wire">
  <h2>Входящая лента</h2>
  <div class="wirefilters">
    <select id="topic" aria-label="Тема"><option value="">Все темы</option>{topic_opts}</select>
    <select id="window" aria-label="Период">
      <option value="1">За сутки</option>
      <option value="3">За 3 дня</option>
      <option value="7">За неделю</option>
      <option value="14" selected>За 2 недели</option>
    </select>
    <select id="kind" aria-label="Тип">
      <option value="">Все типы</option>
      <option value="seismo">Seismograph</option>
      <option value="news">Новости</option>
      <option value="paper">Исследования</option>
      <option value="release">Релизы</option>
      <option value="note">Заметки</option>
    </select>
    <input id="wire-search" type="search" placeholder="Фильтр по заголовку и источнику…">
    <span id="total" style="margin-left:auto;align-self:center;font-size:13px;color:var(--muted)"></span>
  </div>"##
    );

    if items.is_empty() {
        s.push_str(
            r#"<p>Лента пуста. Направьте <code>[dispatch] webhook_url = "http://127.0.0.1:47853/api/seismograph/signal"</code> в <b>Seismograph</b> или укажите <code>pulse.seismograph_url</code> в <code>magazine.toml</code>.</p>"#,
        );
    } else {
        for i in &items {
            let item_tags = pulse::tags(i, &p);
            let tag_ids = topic_keys
                .iter()
                .enumerate()
                .filter(|(_, name)| item_tags.contains(&name.as_str()))
                .map(|(idx, _)| idx.to_string())
                .collect::<Vec<_>>()
                .join(" ");
            let excerpt = clean_wire_text(&i.text);
            let excerpt_html = if excerpt.is_empty() {
                String::new()
            } else {
                format!("<small>{}</small>", esc(&excerpt))
            };
            let title_html = if i.url.is_empty() {
                format!("<span>{}</span>", esc(&i.title))
            } else {
                format!(
                    r#"<a href="{}" target="_blank" rel="noreferrer">{}</a>"#,
                    esc(&i.url),
                    esc(&i.title)
                )
            };
            let _ = write!(
                s,
                r#"<div class="wireitem" data-stamp="{}" data-tags="{tag_ids}" data-type="{}"><div><time>{}</time><small class="origin">{}</small><small>{}</small></div><div>{title_html}{excerpt_html}</div>{}</div>"#,
                i.at,
                esc(&i.kind),
                datetime(i.at),
                esc(&i.source),
                kind_label(&i.kind),
                heart(&i.id, &likes)
            );
        }
    }
    s.push_str(r#"<button id="wire-more" class="more" hidden>Показать ещё</button></section>"#);

    s.push_str(r#"<section id="liked"><h2>Заявки редакции (лайки)</h2><div id="queue">"#);
    let pending: Vec<_> = likes.values().filter(|(_, a)| a.is_none()).collect();
    if pending.is_empty() {
        s.push_str("<p>Отметьте сердечком ♥ интересные сигналы — они попадут в подборку следующего выпуска.</p>");
    } else {
        for (i, _) in pending {
            let _ = write!(
                s,
                r#"<div class="request"><a href="{}" target="_blank" rel="noreferrer">{}</a><small>{} · {}</small>{}</div>"#,
                esc(&i.url),
                esc(&i.title),
                esc(&i.source),
                datetime(i.at),
                heart(&i.id, &likes)
            );
        }
    }
    s.push_str("</div></section>");
    Ok(shell("Пульс", s))
}

pub(super) async fn heart_update(Route(id): Route<String>, Form(a): Form<Action>) -> Response {
    match pulse::like(&id, a.value != 0) {
        Ok(()) => StatusCode::OK.into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    }
}

pub(super) async fn refresh() -> Response {
    match config() {
        Ok(c) => match pulse::sync_seismograph_with_sweep(&c, true).await {
            Ok(n) => format!("Синхронизировано записей из Seismograph: {n}").into_response(),
            Err(e) => (
                StatusCode::BAD_GATEWAY,
                format!("Ошибка Seismograph: {e:#}"),
            )
                .into_response(),
        },
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

#[derive(Deserialize)]
pub(super) struct SignalAction {
    key: String,
    status: String,
}

pub(super) async fn signal_status(Form(f): Form<SignalAction>) -> Response {
    match pulse::set_signal_status(&f.key, &f.status) {
        Ok(true) => StatusCode::OK.into_response(),
        Ok(false) => (StatusCode::NOT_FOUND, "Сигнал не найден").into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    }
}
