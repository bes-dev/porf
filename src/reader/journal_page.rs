//! Журнал редакции (/journal): живой поток событий CMS, задачи, читаемость и аудит.
use super::*;
use chrono::DateTime;

fn clock(ms: i64) -> String {
    let t = DateTime::from_timestamp_millis(ms)
        .unwrap_or_default()
        .with_timezone(&Local);
    let today = t.date_naive() == Local::now().date_naive();
    t.format(if today { "%T" } else { "%d.%m %T" }).to_string()
}

fn span(secs: i64) -> String {
    match secs {
        ..90 => format!("{secs} с"),
        90..5400 => format!("{} мин", secs / 60),
        _ => format!("{} ч", secs / 3600),
    }
}

fn line(class: &str, name: &str, value: &str) -> String {
    format!(
        r#"<div class="{class}"><b>{}</b><span>{}</span></div>"#,
        esc(name),
        esc(value)
    )
}

fn now_card() -> Result<String> {
    let s = ops::status()?;
    let now = Local::now().timestamp();
    let mut out: String = journal::active()
        .iter()
        .map(|(start, scope, what)| {
            line(
                "running",
                what,
                &format!("{scope} · идёт {}", span(now - start)),
            )
        })
        .collect();
    if out.is_empty() {
        out = line("", "Простой", "фоновых задач нет");
    }
    out += &line(
        "",
        "Планировщик CMS",
        if s["paused"] == true {
            "на паузе"
        } else {
            "активен"
        },
    );
    out += &line(
        "",
        "Опубликовано / черновики / ревью",
        &format!(
            "{} / {} / {}",
            s["published_count"], s["drafts_count"], s["review_count"]
        ),
    );
    out += &line("", "Отложено к выходу", &s["scheduled_count"].to_string());
    out += &line(
        "",
        "Активные вебхуки / подписчики",
        &format!("{} / {}", s["webhooks_count"], s["subscribers_count"]),
    );
    Ok(out)
}

fn jobs_card() -> Result<String> {
    ops::MANUAL
        .iter()
        .map(|name| {
            let (class, note) = match journal::last("job", &format!("{name}:"))? {
                Some((at, level, msg)) => (
                    if level == "info" { "done" } else { "error" },
                    format!("{} · {}", clock(at), msg),
                ),
                None => ("", "запусков в журнале нет".into()),
            };
            Ok(format!(
                r#"<div class="{class}"><b>{name}</b><span>{}</span><button class="btn-sm" data-run="{name}">Запустить</button></div>"#,
                esc(&note)
            ))
        })
        .collect()
}

fn pipeline_card() -> Result<String> {
    let d = db()?;
    let issues: i64 = d.query_row("SELECT count(DISTINCT issue_day) FROM articles", [], |r| r.get(0))?;
    let published: i64 = d.query_row(
        "SELECT count(*) FROM articles WHERE status='published'",
        [],
        |r| r.get(0),
    )?;
    let review: i64 = d.query_row(
        "SELECT count(*) FROM articles WHERE status='review'",
        [],
        |r| r.get(0),
    )?;
    let drafts: i64 = d.query_row(
        "SELECT count(*) FROM articles WHERE status='draft'",
        [],
        |r| r.get(0),
    )?;
    let scheduled: i64 = d.query_row(
        "SELECT count(*) FROM articles WHERE status='scheduled'",
        [],
        |r| r.get(0),
    )?;
    let tokens: i64 = d
        .query_row("SELECT count(*) FROM api_tokens WHERE active=1", [], |r| {
            r.get(0)
        })
        .unwrap_or(0);
    let webhooks: i64 = d
        .query_row("SELECT count(*) FROM webhooks WHERE active=1", [], |r| {
            r.get(0)
        })
        .unwrap_or(0);
    let mut out = String::new();
    out += &line(
        "",
        "Выпусков / опубликованных статей",
        &format!("{issues} / {published}"),
    );
    out += &line(
        if review > 0 { "running" } else { "" },
        "На ревью (ждут утверждения)",
        &review.to_string(),
    );
    out += &line(
        "",
        "Черновики / отложенные",
        &format!("{drafts} / {scheduled}"),
    );
    out += &line("", "Активных API-токенов (RBAC)", &tokens.to_string());
    out += &line("", "Активных исходящих вебхуков", &webhooks.to_string());
    Ok(out)
}

fn readership_card() -> Result<String> {
    crate::flush_pageviews();
    let d = db()?;
    let since = (Local::now().date_naive() - chrono::Days::new(7)).to_string();
    let total: i64 = d
        .query_row(
            "SELECT coalesce(sum(views),0) FROM page_stats WHERE day >= ?",
            [&since],
            |r| r.get(0),
        )
        .unwrap_or(0);
    let mut stmt = d.prepare(
        "SELECT path, max(title), sum(views) AS v FROM page_stats WHERE day >= ? GROUP BY path ORDER BY v DESC LIMIT 10",
    )?;
    let rows: String = stmt
        .query_map([&since], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, i64>(2)?,
            ))
        })?
        .flatten()
        .map(|(path, title, views)| {
            let label = if title.is_empty() {
                path.clone()
            } else {
                title
            };
            format!(
                r#"<tr><td><a href="{}">{}</a></td><td style="text-align:right"><b>{views}</b></td></tr>"#,
                esc(&path),
                esc(&cut(&label, 80))
            )
        })
        .collect();
    if rows.is_empty() {
        return Ok(
            r#"<p class="muted-sm">Пока нет просмотров за последние 7 дней. Учёт ведётся без кук и персональных данных.</p>"#
                .into(),
        );
    }
    Ok(format!(
        r#"<p class="mono-sm" style="margin-bottom:8px">Всего просмотров за 7 дней: {total} · без кук и трекеров</p><table class="jn-table"><thead><tr><th>Страница / статья</th><th style="text-align:right">Просмотров</th></tr></thead><tbody>{rows}</tbody></table>"#
    ))
}

/// Единая панель наблюдаемости PorfCMS для вкладки `/desk#sources`.
pub(super) fn obs_panel() -> Result<String> {
    Ok(format!(
        r#"<div class="jn-grid">
<section class="cab-card"><h3>Состояние контента и API</h3><div class="cab-list">{}</div></section>
<section class="cab-card"><h3>Службы CMS</h3><div class="cab-list">{}</div></section>
<section class="cab-card jn-wide"><div class="cab-card-head"><h3>Читаемость за 7 дней</h3><small>Приватная агрегация без кук, IP и внешних счётчиков</small></div>{}</section>
</div>"#,
        pipeline_card()?,
        jobs_card()?,
        readership_card()?,
    ))
}

pub(super) fn panels() -> Result<String> {
    Ok(format!(
        r#"<div class="jn-grid">
<section class="cab-card"><h3>Сейчас</h3><div class="cab-list">{}</div></section>
<section class="cab-card"><h3>Задачи CMS</h3><div class="cab-list">{}</div></section>
<section class="cab-card jn-wide"><h3>Состояние контента и API</h3><div class="cab-list">{}</div></section>
<section class="cab-card jn-wide"><h3>Читаемость за 7 дней</h3>{}</section>
</div>"#,
        now_card()?,
        jobs_card()?,
        pipeline_card()?,
        readership_card()?,
    ))
}

pub(super) fn rows(f: &journal::Filter) -> Result<String> {
    Ok(journal::rows(f)?
        .iter()
        .map(|r| {
            let ctx = if r.ctx.is_empty() {
                String::new()
            } else {
                format!("<b>{}</b> ", esc(&r.ctx))
            };
            format!(
                r#"<tr class="{}" data-id="{}"{}><td class="jt">{}</td><td class="jl">{}</td><td class="js">{}</td><td class="jm">{ctx}{}</td></tr>"#,
                esc(&r.level),
                r.id,
                if r.detail { " data-detail" } else { "" },
                clock(r.at),
                esc(&r.level),
                esc(&r.scope),
                esc(&r.msg)
            )
        })
        .collect())
}

pub(super) fn detail(id: i64) -> Result<String> {
    let (data, body) = journal::detail(id)?;
    let data = serde_json::from_str::<serde_json::Value>(&data)
        .and_then(|v| serde_json::to_string_pretty(&v))
        .unwrap_or_default();
    Ok(format!(
        r#"<tr class="jn-detail"><td colspan="4"><pre>{}</pre><pre>{}</pre></td></tr>"#,
        esc(&data),
        esc(&body)
    ))
}

pub(super) fn page() -> Result<Html<String>> {
    let scopes: String = journal::scopes()?
        .iter()
        .map(|s| format!("<option>{}</option>", esc(s)))
        .collect();
    Ok(shell(
        "Сырые логи",
        format!(
            r#"<div class="journal">
<header class="mc-head">
  <div class="mc-head-left"><h1>Журнал событий PorfCMS</h1></div>
  <div class="mc-head-actions">
    <a class="cab-jump" href="/desk">← Центр управления</a>
    <a class="cab-jump" href="/desk/access">Доступ и аудит ↗</a>
  </div>
</header>
<section class="cab-card"><div class="cab-card-head"><h3>Поток логов (нажмите на строку для деталей)</h3>
<form id="jn-filter"><select name="level" aria-label="Уровень"><option value="">Все записи</option><option value="warn">Сбои и ошибки</option><option value="error">Только ошибки</option></select>
<select name="scope" aria-label="Область"><option value="">Все области</option>{scopes}</select>
<input type="search" name="q" placeholder="Поиск по журналу…" aria-label="Поиск по журналу">
<label><input type="checkbox" name="live" checked> SSE</label></form></div>
<table class="jn-log"><tbody id="jn-rows">{}</tbody></table></section>
</div>"#,
            rows(&journal::Filter::default())?
        ),
    ))
}
