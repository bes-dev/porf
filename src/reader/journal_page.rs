//! Журнал редакции (/journal): что идёт сейчас, задачи, источники, модели и живой лог.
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
        out = line("", "Простой", "ничего не выполняется");
    }
    out += &line(
        "",
        "Расписание",
        if s["paused"] == true {
            "на паузе"
        } else {
            "активно"
        },
    );
    out += &line(
        "",
        "Запросы к моделям сегодня",
        &format!("{} из {}", s["used"], s["limit"]),
    );
    if let (Some(checked), Some(p)) = (s["pulse_checked"].as_i64(), config()?.pulse) {
        let left = checked + i64::from(p.interval_minutes) * 60 - now;
        out += &line(
            "",
            "Следующая проверка Пульса",
            &format!("через {}", span(left.max(0))),
        );
    }
    out += &line(
        "",
        "Следующий номер",
        s["next"].as_str().unwrap_or_default(),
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
/// Здоровье постоянных источников: лент Пульса и номера, эссеистов, реестра. Разовые
/// загрузки агентов сюда не попадают — они видны в логе.
fn sources_card(since: i64) -> Result<String> {
    let c = crate::config()?;
    let mut known: HashSet<String> = c.feeds.iter().chain(&c.discovery_feeds).cloned().collect();
    known.extend(c.authors.values().cloned());
    if c.pulse.is_some() {
        known.extend(pulse::lineup(&c)?.into_iter().map(|l| l.url));
    }
    let list: Vec<_> = journal::sources(since)?
        .into_iter()
        .filter(|s| known.contains(&s.url))
        .collect();
    let err_cnt = list.iter().filter(|s| !s.last_ok).count();
    let rows: String = list
        .iter()
        .map(|s| {
            let state = if s.last_ok { "ok" } else { "error" };
            format!(
                r#"<tr class="{}" data-src-state="{state}"><td><a href="{url}" target="_blank" rel="noreferrer">{url}</a></td><td>{}/{}</td><td>{} мс</td><td>{}</td><td>{}</td><td class="jn-acts">{}{}</td></tr>"#,
                if s.last_ok { "" } else { "error" },
                s.ok,
                s.total,
                s.ms,
                clock(s.last_at),
                if s.last_ok {
                    "ок".into()
                } else {
                    esc(s.last_msg.trim_start_matches(&s.url).trim_start_matches(" · "))
                },
                act("test", &s.url, "Тест"),
                act("muted", &s.url, "Заглушить"),
                url = esc(&s.url),
            )
        })
        .collect();
    Ok(format!(
        r#"<div class="mc-filter-bar"><button type="button" class="mc-pill" data-src-filter="all" aria-pressed="true">Все ({})</button><button type="button" class="mc-pill" data-src-filter="error" aria-pressed="false">С ошибками ({err_cnt})</button></div><div class="jn-scroll"><table class="jn-table"><thead><tr><th>Источник</th><th>Успешно</th><th>В среднем</th><th>Последний раз</th><th>Состояние</th><th></th></tr></thead><tbody>{rows}</tbody></table></div>"#,
        list.len()
    ))
}
fn act(action: &str, url: &str, label: &str) -> String {
    format!(
        r#"<button class="btn-sm" data-ch="{action}" data-url="{}">{label}</button>"#,
        esc(url)
    )
}
fn registry_card() -> Result<String> {
    let rows: String = channels::all()?
        .iter()
        .map(|c| {
            let (state, toggle) = match c.state.as_str() {
                "active" => ("подключён", act("muted", &c.url, "Заглушить")),
                "candidate" => ("ждёт решения", act("active", &c.url, "Подключить")),
                _ => ("заглушён", act("active", &c.url, "Включить")),
            };
            format!(
                r#"<tr class="{}"><td><a href="{url}" target="_blank" rel="noreferrer">{}</a></td><td>{state}</td><td>{}</td><td>{}</td><td>{}</td><td class="jn-acts">{}{toggle}{}</td></tr>"#,
                if c.state == "muted" { "error" } else { "" },
                esc(if c.title.is_empty() { &c.url } else { &c.title }),
                match c.origin.as_str() {
                    "agent" => "разведчик",
                    "user" => "вручную",
                    _ => "magazine.toml",
                },
                clock(c.added * 1000),
                esc(&c.note),
                act("test", &c.url, "Тест"),
                act("remove", &c.url, "Убрать"),
                url = esc(&c.url),
            )
        })
        .collect();
    Ok(format!(
        r#"<div class="jn-scroll"><table class="jn-table"><thead><tr><th>Источник</th><th>Состояние</th><th>Кто добавил</th><th>Когда</th><th>Почему</th><th></th></tr></thead><tbody>{rows}</tbody></table></div>"#
    ))
}
fn models_card(since: i64) -> Result<String> {
    let list = journal::models(since)?;
    let total_cost: f64 = list.iter().map(|m| m.cost_usd).sum();
    let rows: String = list
        .iter()
        .map(|m| {
            let cost = if m.cost_usd > 0.0 {
                format!("${:.4}", m.cost_usd)
            } else {
                "—".into()
            };
            let toks = if m.tokens > 0 {
                format!("{} ({}+{})", m.tokens, m.input_tokens, m.output_tokens)
            } else {
                "—".into()
            };
            format!(
                r#"<tr class="{}"><td>{}</td><td>{}</td><td>{}</td><td>{:.1} с</td><td>{toks}</td><td>{cost}</td><td>{}</td></tr>"#,
                if m.failed > 0 { "warn" } else { "" },
                esc(&m.role),
                esc(&m.backend),
                m.calls,
                f64::from(m.ms) / 1000.0,
                m.failed
            )
        })
        .collect();
    let foot = if total_cost > 0.0 {
        format!(r#"<p class="mono-sm">Оценка расхода за период: ${total_cost:.4}</p>"#)
    } else {
        String::new()
    };
    Ok(format!(
        r#"<table class="jn-table"><thead><tr><th>Роль</th><th>Модель</th><th>Вызовов</th><th>В среднем</th><th>Токенов (in+out)</th><th>Стоимость</th><th>Сбоев</th></tr></thead><tbody>{rows}</tbody></table>{foot}"#
    ))
}
fn eval_card() -> Result<String> {
    let month = Local::now().timestamp() - 30 * 86400;
    let st = factory::runtime::eval_stats(&*db()?, month)?;
    let first_pass = if st.newsroom_done > 0 {
        format!(
            "{:.0}% ({}/{})",
            100.0 * st.first_pass_done as f64 / st.newsroom_done as f64,
            st.first_pass_done,
            st.newsroom_done
        )
    } else {
        "—".into()
    };
    let avg_iters = if st.newsroom_done > 0 {
        format!("{:.2}", st.avg_qa_iters)
    } else {
        "—".into()
    };
    let mut out = String::new();
    out += &line(
        "",
        "Прогонов за 30 дней",
        &format!(
            "{} (готово {}, отклонено {}, сбоев {}, ждут проверки {})",
            st.total_runs, st.done_runs, st.rejected_runs, st.error_runs, st.waiting_runs
        ),
    );
    out += &line("", "ОТК с первого прохода", &first_pass);
    out += &line("", "Среднее число кругов ОТК", &avg_iters);
    if st.total_tokens > 0 {
        out += &line(
            "",
            "Всего запросов / токенов фабрики",
            &format!("{} / {}", st.total_requests, st.total_tokens),
        );
    } else {
        out += &line("", "Всего запросов фабрики", &st.total_requests.to_string());
    }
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

/// Единая панель наблюдаемости источников, моделей и качества для вкладки `/desk#sources`.
pub(super) fn obs_panel() -> Result<String> {
    let day = Local::now().timestamp_millis() - 86_400_000;
    Ok(format!(
        r#"<div class="jn-grid">
<section class="cab-card"><h3>Качество и телеметрия фабрики (30 дней)</h3><div class="cab-list">{}</div></section>
<section class="cab-card"><h3>Модели и расход за сутки</h3>{}</section>
<section class="cab-card jn-wide"><div class="cab-card-head"><h3>Читаемость за 7 дней</h3><small>Приватная агрегация без кук, IP и внешних счётчиков</small></div>{}</section>
<section class="cab-card jn-wide">
  <div class="cab-card-head"><h3>Реестр источников</h3><small>Найденные разведчиком, добавленные вручную и заглушённые</small></div>
  <form id="desk-add-src" class="inline-form" style="margin-bottom:10px"><input name="url" required placeholder="Адрес RSS/Atom, запрос Hacker News или owner/repo" aria-label="Новый источник"><button class="btn-sm btn-primary">Подключить</button><output id="desk-src-out"></output></form>
  {}
  <details class="cab-details"><summary>Импорт / экспорт OPML</summary><p class="mono-sm"><a href="/opml.xml">Скачать текущий OPML ↗</a></p><form id="desk-opml" action="/opml/import" class="cab-form"><textarea name="opml" rows="3" placeholder="Вставьте содержимое файла .opml…" required></textarea><button class="btn-sm">Импортировать OPML</button><output></output></form></details>
</section>
<section class="cab-card jn-wide"><div class="cab-card-head"><h3>Здоровье источников за сутки</h3><small>Нажмите «Тест» для мгновенной проверки доступности</small></div>{}</section>
</div>"#,
        eval_card()?,
        models_card(day)?,
        readership_card()?,
        registry_card()?,
        sources_card(day)?
    ))
}
pub(super) fn panels() -> Result<String> {
    let day = Local::now().timestamp_millis() - 86_400_000;
    Ok(format!(
        r#"<div class="jn-grid">
<section class="cab-card"><h3>Сейчас</h3><div class="cab-list">{}</div></section>
<section class="cab-card"><h3>Задачи</h3><div class="cab-list">{}</div></section>
<section class="cab-card jn-wide"><h3>Качество и телеметрия фабрики (30 дней)</h3><div class="cab-list">{}</div></section>
<section class="cab-card jn-wide"><h3>Модели за сутки</h3>{}</section>
<section class="cab-card jn-wide"><h3>Реестр источников</h3><p class="mono-sm">Источники сверх magazine.toml: найденные разведчиком и добавленные вручную, а также заглушённые.</p>{}</section>
<section class="cab-card jn-wide"><h3>Источники за сутки</h3>{}</section>
</div>"#,
        now_card()?,
        jobs_card()?,
        eval_card()?,
        models_card(day)?,
        registry_card()?,
        sources_card(day)?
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
  <div class="mc-head-left"><h1>Журнал событий и запросов</h1></div>
  <div class="mc-head-actions">
    <a class="cab-jump" href="/desk">← Центр управления</a>
    <a class="cab-jump" href="/desk#sources">Источники и модели ↗</a>
  </div>
</header>
<section class="cab-card"><div class="cab-card-head"><h3>Поток логов (нажмите на строку для промпта/ответа)</h3>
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
