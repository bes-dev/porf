//! Страница «Пульс» в PORF — входящие сигналы от внешнего монитора **Seismograph**,
//! редакционная лента (`wire`), заявки читателя (`likes`) и быстрый запуск расследований в Millwright.

use super::*;
use pulse::{Item, datetime};
use std::collections::BTreeMap;

type Likes = BTreeMap<String, (Item, Option<String>)>;

fn heart(id: &str, likes: &Likes, is_admin: bool) -> String {
    if let Some((_, Some(article))) = likes.get(id) {
        let href = find_article(article)
            .ok()
            .flatten()
            .map(|(_, _, a)| a.canonical_path())
            .unwrap_or_else(|| format!("/read/{article}"));
        return format!(r#"<a class="published" href="{}">Сюжет ↗</a>"#, esc(&href));
    }
    if !is_admin {
        return String::new();
    }
    let on = likes.contains_key(id);
    format!(
        r#"<button class="heart" data-heart="{id}" aria-label="В очередь редакции" title="Отправить в очередь сюжетов" aria-pressed="{on}">{}</button>"#,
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

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct RadarQuery {
    pub msg: String,
}

pub(super) fn page(is_admin: bool, msg: &str) -> Result<Html<String>> {
    let p = config()?.pulse.unwrap_or_default();
    let stamp = pulse::now();
    let likes = pulse::likes()?;
    let signals = pulse::recent_signals(25, false)?;
    let all_items = pulse::unique(pulse::items(stamp - 14 * 86400, stamp + 60)?);
    let total_wire = all_items.len();
    let items: Vec<_> = all_items.into_iter().take(60).collect();
    let topic_keys: Vec<String> = p.topics.keys().cloned().collect();

    let pending_count = likes.values().filter(|(_, a)| a.is_none()).count();
    let admin_bar = if is_admin {
        let seismo_link = if p.seismograph_url.trim().is_empty() {
            String::new()
        } else {
            format!(
                r#"<a href="{}" target="_blank" rel="noreferrer">Радар Seismograph ↗</a>"#,
                esc(p.seismograph_url.trim())
            )
        };
        format!(
            r##"{seismo_link}<a href="#liked">♥ Заявки <span id="like-count">{pending_count}</span></a><button id="refresh-wire">Синхронизировать</button>"##
        )
    } else {
        r#"<span class="muted-sm">Мониторинг первоисточников в реальном времени</span>"#.to_owned()
    };

    let nav = cms_admin::cms_nav_bar("/desk/radar");
    let notice = match msg {
        "hunt" => r#"<div class="mc-toast show" style="margin-bottom:12px">Разведка источников запущена в Millwright (seismo-source-hunter) — новые проверенные каналы появятся в Seismograph через 1–2 минуты.</div>"#,
        "deleted" => r#"<div class="mc-toast show" style="margin-bottom:12px">Динамическая станция удалена из радара Seismograph.</div>"#,
        _ => "",
    };
    let mut s = format!(
        r##"<div class="mc-page">
  <header class="mc-head">
    <div><span class="mc-kicker">ВНУТРЕННИЙ РАДАР · СЫРОЙ ПОТОК (НЕ ПУБЛИКУЕТСЯ НА САЙТЕ)</span><h1>Радар источников</h1></div>
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
      <form method="post" action="/desk/radar/hunt" style="margin:0"><button class="btn-ghost">Найти новые источники</button></form>
      <form method="post" action="/desk/pitches/run" style="margin:0"><button class="btn-primary">Провести планёрку</button></form>
    </div>
  </header>
  {nav}
  {notice}
<div class="pulsebar">
  <a href="/desk/radar"><b>Сырой радар</b></a>
  {admin_bar}
</div>
<output id="message" aria-live="polite"></output>"##,
    );

    if !signals.is_empty() {
        let lead_note = if is_admin {
            "Кросс-доменные события, слепые зоны и всплески упоминаний. Нажмите «В работу», чтобы отправить сигнал в редакцию Millwright."
        } else {
            "Автоматически выявленные всплески упоминаний и кросс-доменные события в отслеживаемых первоисточниках."
        };
        s.push_str(&format!(
            r#"<section id="headlines"><h2>Сигналы отрасли</h2><p>{lead_note}</p><div class="signals">"#,
        ));
        for x in &signals {
            let kind_badge = match x.kind.as_str() {
                "seismo:cross_domain" => "Кросс-доменный сигнал",
                "seismo:blindspot" => "Слепая зона",
                "seismo:rule_match" => "Приоритетное правило",
                "seismo:burst" => "Всплеск упоминаний",
                _ => "Сигнал",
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
            let sig_acts = if is_admin {
                format!(
                    r#"<span class="sig-acts"><form method="post" action="/investigate" style="display:inline"><input type="hidden" name="topic" value="{}"><input type="hidden" name="urls" value="{}"><button class="btn-sm" title="Отправить в редакцию Millwright">В работу</button></form><button type="button" class="btn-sm" data-sig-act="ack" title="Подтвердить">✓</button><button type="button" class="btn-sm" data-sig-act="muted" title="Скрыть">×</button></span>"#,
                    esc(&cut(&x.title, 200)),
                    esc(&x.url)
                )
            } else {
                String::new()
            };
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
                r#"<div class="signal {sev_cls}" data-sig-key="{}"><div class="sig-head"><label{badge_cls}>{kind_badge}</label>{sig_acts}</div>{link}<span>{} · {}</span></div>"#,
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
    <span id="total" style="margin-left:auto;align-self:center;font-size:13px;color:var(--muted)">Последние {} из {total_wire}</span>
  </div>"##,
        items.len()
    );

    if items.is_empty() {
        s.push_str(
            r#"<p class="muted-sm">Свежие публикации первоисточников появятся здесь после ближайшего цикла мониторинга.</p>"#,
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
                heart(&i.id, &likes, is_admin)
            );
        }
    }
    s.push_str(r#"<button id="wire-more" class="more" hidden>Показать ещё</button></section>"#);

    if is_admin {
        s.push_str(r#"<section id="liked"><h2>Заявки редакции</h2><div id="queue">"#);
        let pending: Vec<_> = likes.values().filter(|(_, a)| a.is_none()).collect();
        if pending.is_empty() {
            s.push_str("<p class=\"muted-sm\">Отметьте сердечком ♥ интересные сигналы — они автоматически уйдут в очередь редакции Millwright.</p>");
        } else {
            for (i, _) in pending {
                let _ = write!(
                    s,
                    r#"<div class="request"><a href="{}" target="_blank" rel="noreferrer">{}</a><small>{} · {}</small>{}</div>"#,
                    esc(&i.url),
                    esc(&i.title),
                    esc(&i.source),
                    datetime(i.at),
                    heart(&i.id, &likes, is_admin)
                );
            }
        }
        s.push_str("</div></section>");
    }
    s.push_str("</div>");
    Ok(shell("Радар источников", s))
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

pub(super) async fn hunt_sources() -> Response {
    match cms::trigger_source_hunter("manual").await {
        Ok(_) => axum::response::Redirect::to("/desk/radar?msg=hunt").into_response(),
        Err(e) => (StatusCode::BAD_GATEWAY, format!("Ошибка запуска разведки: {e:#}")).into_response(),
    }
}

pub(super) async fn delete_station(Route(id): Route<String>) -> Response {
    match cms::radar_delete_station(&id).await {
        Ok(_) => axum::response::Redirect::to("/desk/radar?msg=deleted").into_response(),
        Err(e) => (StatusCode::BAD_GATEWAY, format!("Ошибка удаления станции: {e:#}")).into_response(),
    }
}
