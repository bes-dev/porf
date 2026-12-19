//! Центр управления PorfCMS (/desk):
//! - Единый Command Bar: очередь публикации, выпуск/заявка внешним агентам (webhook), пауза, навигация по CMS;
//! - 4 ясные вкладки: Очередь и процессы · Наблюдаемость и API · Стиль и редакция · Конфигурация.

use super::*;

pub(super) fn page(scheduled: bool) -> Result<Html<String>> {
    let d = db()?;
    let published_cnt: i64 = d
        .query_row(
            "SELECT COUNT(*) FROM articles WHERE status='published'",
            [],
            |r| r.get(0),
        )
        .unwrap_or(0);
    let review_cnt: i64 = d
        .query_row(
            "SELECT COUNT(*) FROM articles WHERE status='review'",
            [],
            |r| r.get(0),
        )
        .unwrap_or(0);
    let draft_cnt: i64 = d
        .query_row(
            "SELECT COUNT(*) FROM articles WHERE status='draft'",
            [],
            |r| r.get(0),
        )
        .unwrap_or(0);
    let sched_cnt: i64 = d
        .query_row(
            "SELECT COUNT(*) FROM articles WHERE status='scheduled'",
            [],
            |r| r.get(0),
        )
        .unwrap_or(0);
    let proposed_pitches: i64 = d
        .query_row(
            "SELECT COUNT(*) FROM pitches WHERE status IN ('proposed','approved')",
            [],
            |r| r.get(0),
        )
        .unwrap_or(0);
    let active_pitches: i64 = d
        .query_row(
            "SELECT COUNT(*) FROM pitches WHERE status='dispatched'",
            [],
            |r| r.get(0),
        )
        .unwrap_or(0);

    let paused = ops::paused();
    let mode_txt = if paused {
        "На паузе"
    } else if scheduled {
        "Активен"
    } else {
        "Ручной режим"
    };
    let toggle_action = if paused { "resume" } else { "pause" };
    let toggle_label = if paused {
        "Возобновить"
    } else {
        "На паузу"
    };

    // Build editorial approval queue (review / draft / scheduled)
    let mut queue_rows = String::new();
    let mut stmt = d.prepare(
        "SELECT id, section, title, status, updated_ts, publish_at, doc FROM articles WHERE status IN ('review','draft','scheduled') ORDER BY CASE status WHEN 'review' THEN 0 WHEN 'scheduled' THEN 1 ELSE 2 END, updated_ts DESC LIMIT 20",
    )?;
    let pending: Vec<(String, String, String, String, i64, String, String)> = stmt
        .query_map([], |r| {
            Ok((
                r.get(0)?,
                r.get(1)?,
                r.get(2)?,
                r.get(3)?,
                r.get(4)?,
                r.get(5)?,
                r.get(6)?,
            ))
        })?
        .flatten()
        .collect();
    if pending.is_empty() {
        queue_rows.push_str(
            r#"<p class="muted-sm">Очередь пуста — все готовые материалы уже на сайте.</p>"#,
        );
    } else {
        queue_rows.push_str(
            r#"<div class="jn-scroll"><table class="jn-table"><thead><tr><th>Статус</th><th>Материал</th><th>Факты</th><th>Действия</th></tr></thead><tbody>"#,
        );
        for (id, section, title, status, updated_ts, publish_at, doc_json) in &pending {
            let badge = match status.as_str() {
                "review" => "На ревью",
                "scheduled" => "Отложен",
                _ => "Черновик",
            };
            let art_opt = serde_json::from_str::<Article>(doc_json).ok();
            let fmt_label = art_opt
                .as_ref()
                .map(|a| cms::format_label_ru(a.effective_format()))
                .unwrap_or("Материал");
            let passport = cms::story_epistemic_passport(id);
            let fact_cell = if passport.total_claims > 0 {
                format!("{}/{} факт.", passport.verified_claims, passport.total_claims)
            } else {
                "—".into()
            };
            let when = if status == "scheduled" && !publish_at.is_empty() {
                format!("выход: {publish_at}")
            } else if *updated_ts > 0 {
                pulse::datetime(*updated_ts)
            } else {
                "—".into()
            };
            let _ = write!(
                queue_rows,
                r#"<tr><td><b>{badge}</b></td><td><a href="/desk/edit/{id}"><b>{}</b></a><br><span class="muted-sm">{} · {fmt_label} · {when}</span></td><td>{fact_cell}</td><td class="jn-acts"><form method="post" action="/desk/approve/{id}" style="display:inline"><button class="btn-sm btn-primary">Опубликовать</button></form> <a class="btn-sm" href="/desk/edit/{id}">Редактор</a></td></tr>"#,
                esc(title),
                esc(section),
                id = esc(id),
            );
        }
        queue_rows.push_str("</tbody></table></div>");
    }

    let autonomy = cms::get_autonomy_policy();
    let auto_sig_chk = if autonomy.auto_publish_signals {
        " checked"
    } else {
        ""
    };
    let auto_deep_chk = if autonomy.auto_publish_deep_dives {
        " checked"
    } else {
        ""
    };
    let queue_total = review_cnt + draft_cnt + sched_cnt;
    let nav = cms_admin::cms_nav_bar("/desk");

    let body = format!(
        r#"<div class="cabinet mc-root" data-scheduled="{scheduled}" data-paused="{paused}">
  <header class="mc-head">
    <div class="mc-head-left">
      <h1>Пульт редакции</h1>
      <span id="mc-status-badge" class="mc-badge {}"><span class="mc-dot"></span><span id="mc-status-txt">{mode_txt}</span></span>
    </div>
    <div class="mc-head-actions">
      <form method="post" action="/desk/pitches/run" style="margin:0"><button class="btn-primary">Провести планёрку</button></form>
      <button type="button" class="btn-ghost" id="mc-open-inv">+ Заказать тему</button>
      <button type="button" class="btn-ghost" data-control="{toggle_action}">{toggle_label}</button>
    </div>
  </header>
  {nav}

  <output id="signal" class="mc-toast" role="status"></output>

  <section id="mc-inv-drawer" class="cab-card mc-drawer" hidden>
    <div class="cab-card-head">
      <h3>Заказать материал редакции Millwright</h3>
      <button type="button" class="btn-sm" id="mc-close-inv">Закрыть ×</button>
    </div>
    <p class="muted-sm">Укажите тему или вопрос — редакция соберёт первоисточники, проверит факты и принесёт готовый материал.</p>
    <form id="investigate" action="/investigate" class="cab-form">
      <label>Тема или исследовательский вопрос</label>
      <input required name="topic" placeholder="Например: Как переход к полнодуплексным моделям меняет архитектуру AI-агентов" maxlength="300">
      <label>Стартовые ссылки (необязательно, по одной в строке)</label>
      <textarea name="urls" rows="2" placeholder="https://..." maxlength="2000"></textarea>
      <div class="cab-actions">
        <button class="btn-primary">Отправить в работу</button>
        <output></output>
      </div>
    </form>
  </section>

  <section class="mc-gauges" style="grid-template-columns:repeat(3,minmax(0,1fr))" aria-label="Сводка редакции">
    <a class="mc-gauge" href="/desk/content" style="text-decoration:none;color:inherit">
      <label>На сайте</label>
      <strong>{published_cnt}</strong>
      <small>открыть список материалов →</small>
    </a>
    <a class="mc-gauge" href="/desk/pitches" style="text-decoration:none;color:inherit">
      <label>Планёрка</label>
      <strong>{proposed_pitches} ждут · {active_pitches} в работе</strong>
      <small>открыть Pitch Board и Kill Log →</small>
    </a>
    <div class="mc-gauge">
      <label>Очередь утверждения</label>
      <strong>{queue_total}</strong>
      <small>ревью: {review_cnt} · черновики: {draft_cnt}</small>
    </div>
  </section>

  <div class="mc-split" style="margin-top:16px">
    <div class="mc-col-main">
      <div class="cab-card">
        <div class="cab-card-head">
          <h3>Очередь утверждения</h3>
          <a class="btn-sm" href="/desk/content">Все материалы →</a>
        </div>
        {queue_rows}
      </div>

      <div class="cab-card" style="margin-top:16px">
        <div class="cab-card-head">
          <h3>Редакция сейчас в работе (Millwright)</h3>
          <a class="btn-sm" id="mc-mw-link" href="/desk/pitches">Планёрка →</a>
        </div>
        <div id="mc-millwright-box" class="muted-sm">Подключаемся к Millwright…</div>
      </div>
    </div>

    <aside class="mc-col-side">
      <div class="cab-card">
        <div class="cab-card-head"><h3>Автономия редакции</h3></div>
        <form action="/desk/autonomy" method="post" class="cab-form">
          <label style="display:flex;align-items:center;gap:8px;text-transform:none;letter-spacing:0;font-size:13.5px"><input type="checkbox" name="auto_publish_signals" value="1"{auto_sig_chk}> Автопубликация Сигналов (после проверки цитат)</label>
          <label style="display:flex;align-items:center;gap:8px;text-transform:none;letter-spacing:0;font-size:13.5px"><input type="checkbox" name="auto_publish_deep_dives" value="1"{auto_deep_chk}> Автопубликация больших разборов</label>
          <button class="btn-sm btn-primary" style="align-self:flex-start;margin-top:4px">Сохранить</button>
          <output></output>
        </form>
      </div>
      <div class="cab-card" style="margin-top:16px">
        <div class="cab-card-head">
          <h3>Службы</h3>
          <button type="button" class="btn-sm" id="mc-build-btn">Собрать брифинг</button>
        </div>
        <div id="mc-services" class="mc-services"></div>
      </div>
    </aside>
  </div>
</div>"#,
        if paused { "is-warn" } else { "is-ok" }
    );

    Ok(shell("Пульт редакции", body))
}

/// Утвердить и опубликовать черновик / ревью в 1 клик из очереди `/desk`.
pub(super) async fn approve_article(Route(id): Route<String>) -> Response {
    let res = tokio::task::spawn_blocking(move || {
        let r = cms::update_article_versioned(
            &id,
            cms::UpdateArticlePatch {
                status: Some("published".into()),
                note: "Утверждено в Центре управления".into(),
                ..Default::default()
            },
        )?;
        ops::refresh_today_briefing_if_needed();
        Ok::<_, anyhow::Error>(r)
    })
    .await;
    match res {
        Ok(Ok(_)) => axum::response::Redirect::to("/desk").into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct StyleFilesForm {
    voice: String,
    examples: String,
}

/// Проксирует живой статус заказов и прогонов Millwright (`GET /desk/millwright-status`) для `/desk`.
pub(super) async fn millwright_status() -> Response {
    let base = std::env::var("MILLWRIGHT_URL")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            cms::list_webhooks().ok().and_then(|list| {
                list.into_iter().find_map(|w| {
                    let u = w.url.trim();
                    u.find("/api/").map(|idx| u[..idx].to_owned())
                })
            })
        })
        .unwrap_or_else(|| "http://127.0.0.1:7420".into());
    let cl = match reqwest::Client::builder()
        .timeout(std::time::Duration::from_millis(1500))
        .build()
    {
        Ok(c) => c,
        Err(_) => {
            return axum::Json(json!({ "connected": false, "orders": [], "runs": [] }))
                .into_response();
        }
    };
    let orders_req = cl.get(format!("{base}/api/orders")).send();
    let runs_req = cl.get(format!("{base}/api/runs")).send();
    let (orders_res, runs_res) = tokio::join!(orders_req, runs_req);
    let orders: serde_json::Value = match orders_res {
        Ok(r) if r.status().is_success() => r.json().await.unwrap_or_else(|_| json!([])),
        _ => {
            return axum::Json(json!({ "connected": false, "base": base, "orders": [], "runs": [] }))
                .into_response();
        }
    };
    let runs: serde_json::Value = match runs_res {
        Ok(r) if r.status().is_success() => r.json().await.unwrap_or_else(|_| json!([])),
        _ => json!([]),
    };
    axum::Json(json!({
        "connected": true,
        "base": base,
        "orders": orders,
        "runs": runs
    }))
    .into_response()
}

fn confined_path(rel: &str) -> Result<std::path::PathBuf> {
    let root = std::env::current_dir()?.canonicalize()?;
    let target = std::path::Path::new(rel);
    ensure!(!target.is_absolute(), "Разрешены только относительные пути");
    for comp in target.components() {
        ensure!(
            !matches!(comp, std::path::Component::ParentDir),
            "Запрещён выход за каталог издания"
        );
    }
    let full = root.join(target);
    if let Some(parent) = full.parent()
        && parent.exists()
    {
        ensure!(
            parent.canonicalize()?.starts_with(&root),
            "Путь выходит за каталог издания"
        );
    }
    Ok(full)
}

pub(super) async fn save_style_files(Form(f): Form<StyleFilesForm>) -> Response {
    let voice_text = &f.voice;
    if voice_text.trim().is_empty() || f.examples.trim().is_empty() {
        return (StatusCode::BAD_REQUEST, "Файлы стиля не могут быть пустыми").into_response();
    }
    let p = profile::get();
    for (file, text) in [(&p.voice_file, voice_text), (&p.examples_file, &f.examples)] {
        let Ok(path) = confined_path(file) else {
            return (StatusCode::BAD_REQUEST, "Недопустимый путь к файлу стиля").into_response();
        };
        if let Err(e) = atomic::write(&path, text.as_bytes(), Default::default()) {
            return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response();
        }
    }
    format!("Сохранено в {} и {}", p.voice_file, p.examples_file).into_response()
}

#[derive(Deserialize)]
pub(super) struct ConfigForm {
    toml: String,
}

/// Сохраняет magazine.toml после проверки; прежняя версия остаётся в var/backups (с редакцией секретов).
pub(super) async fn save_config(Form(f): Form<ConfigForm>) -> Response {
    let saved = crate::config::parse(&f.toml).and_then(|new_cfg| {
        if let Ok(cur_cfg) = crate::config()
            && cur_cfg.server.is_exec_config_locked()
        {
            ensure!(
                new_cfg.server.lock_exec_config == cur_cfg.server.lock_exec_config,
                "Снятие server.lock_exec_config возможно только напрямую на диске"
            );
        }
        fs::create_dir_all("var/backups")?;
        if let Ok(raw) = fs::read_to_string("magazine.toml") {
            let sanitized = ops::redact_config_secrets(&raw);
            let _ = atomic::write(
                std::path::Path::new(&format!(
                    "var/backups/magazine-{}.toml",
                    Local::now().format("%F-%H%M%S")
                )),
                sanitized.as_bytes(),
                atomic::Options {
                    mode: Some(0o600),
                    ..Default::default()
                },
            );
        }
        atomic::write(
            std::path::Path::new("magazine.toml"),
            f.toml.as_bytes(),
            atomic::Options {
                mode: Some(0o600),
                ..Default::default()
            },
        )
    });
    match saved {
        Ok(()) => {
            crate::config::invalidate_config_cache();
            let _ = crate::config();
            info!("config", "magazine.toml сохранён из Центра управления");
            "Сохранено. Действует сразу; адрес сервера — после перезапуска.".into_response()
        }
        Err(e) => (StatusCode::BAD_REQUEST, format!("Не сохранено: {e:#}")).into_response(),
    }
}

pub(super) async fn delete_feedback(Route(id): Route<i64>) -> Response {
    match memory::delete_feedback(id) {
        Ok(()) => StatusCode::OK.into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct AutonomyForm {
    auto_publish_signals: Option<String>,
    auto_publish_deep_dives: Option<String>,
}

pub(super) async fn save_autonomy(Form(f): Form<AutonomyForm>) -> Response {
    let sig = f.auto_publish_signals.is_some();
    let deep = f.auto_publish_deep_dives.is_some();
    match cms::set_autonomy_policy(sig, deep) {
        Ok(p) => format!(
            "Сохранено: сигналы = {}, глубокие разборы = {}",
            if p.auto_publish_signals {
                "авто"
            } else {
                "ревью"
            },
            if p.auto_publish_deep_dives {
                "авто"
            } else {
                "ревью"
            }
        )
        .into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}
