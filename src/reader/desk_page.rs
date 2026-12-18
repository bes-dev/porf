//! Центр управления PorfCMS (/desk):
//! - Единый Command Bar: очередь публикации, выпуск/заявка внешним агентам (webhook), пауза, навигация по CMS;
//! - 4 ясные вкладки: Очередь и процессы · Наблюдаемость и API · Стиль и редакция · Конфигурация.

use super::*;

pub(super) fn page(scheduled: bool) -> Result<Html<String>> {
    let c = config()?;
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
    let webhooks_cnt: i64 = d
        .query_row("SELECT COUNT(*) FROM webhooks WHERE active=1", [], |r| {
            r.get(0)
        })
        .unwrap_or(0);
    let wire_cnt: i64 = pulse::store()?
        .query_row("SELECT COUNT(*) FROM wire", [], |r| r.get(0))
        .unwrap_or(0);
    let open_signals = pulse::recent_signals(50, false)
        .map(|v| v.len())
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
        "SELECT id, section, title, status, updated_ts, publish_at, doc FROM articles WHERE status != 'published' ORDER BY CASE status WHEN 'review' THEN 0 WHEN 'scheduled' THEN 1 ELSE 2 END, updated_ts DESC LIMIT 30",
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
            r#"<p class="muted-sm">Очередь пуста — все материалы опубликованы. Новые черновики из редакции появятся здесь автоматически.</p>"#,
        );
    } else {
        queue_rows.push_str(
            r#"<div class="jn-scroll"><table class="jn-table"><thead><tr><th>Статус</th><th>Формат</th><th>Материал</th><th>Факты</th><th>Обновлён</th><th>Действия</th></tr></thead><tbody>"#,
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
                .map(|a| match a.effective_format() {
                    "signal" => "Сигнал",
                    "story" => "Сюжет",
                    _ => "Разбор",
                })
                .unwrap_or("Материал");
            let sig_str = art_opt
                .as_ref()
                .filter(|a| a.significance > 0.0)
                .map(|a| format!(" · {:.1}", a.significance))
                .unwrap_or_default();
            let passport = cms::story_epistemic_passport(id);
            let ev_count = art_opt.as_ref().map(|a| a.evidence.len()).unwrap_or(0);
            let fact_cell = if passport.total_claims > 0 {
                format!(
                    "{}/{} · {}",
                    passport.verified_claims,
                    passport.total_claims,
                    esc(&passport.overall_status)
                )
            } else if ev_count > 0 {
                format!("цитат: {ev_count}")
            } else {
                "нет цитат".into()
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
                r#"<tr><td><b>{badge}</b></td><td>{fmt_label}{sig_str}<br><span class="muted-sm">{}</span></td><td><a href="/desk/edit/{id}">{}</a></td><td>{fact_cell}</td><td>{}</td><td class="jn-acts"><form method="post" action="/desk/approve/{id}" style="display:inline"><button class="btn-sm btn-primary">Опубликовать</button></form> <a class="btn-sm" href="/desk/edit/{id}">Редактор</a></td></tr>"#,
                esc(section),
                esc(title),
                esc(&when),
                id = esc(id),
            );
        }
        queue_rows.push_str("</tbody></table></div>");
    }

    // Recent audit log (who/which agent touched what)
    let mut audit_rows = String::new();
    let audit = cms::recent_audit(12).unwrap_or_default();
    if audit.is_empty() {
        audit_rows.push_str(r#"<p class="muted-sm">Записей аудита пока нет.</p>"#);
    } else {
        audit_rows.push_str(
            r#"<div class="jn-scroll"><table class="jn-table"><thead><tr><th>Время</th><th>Актор</th><th>Действие</th><th>Цель</th></tr></thead><tbody>"#,
        );
        for a in &audit {
            let _ = write!(
                audit_rows,
                r#"<tr><td>{}</td><td>{} <small>({})</small></td><td><b>{}</b></td><td><code>{}</code></td></tr>"#,
                esc(&pulse::datetime(a.at)),
                esc(&a.actor),
                esc(&a.role),
                esc(&a.action),
                esc(&a.target),
            );
        }
        audit_rows.push_str("</tbody></table></div>");
    }

    let (voice_md, examples_md) = voice::style_files();
    let feedback_rows = memory::list_feedback(20).unwrap_or_default();
    let taste_diffs = cms::list_taste_diffs(12).unwrap_or_default();
    let mut fb_html = String::new();
    if !taste_diffs.is_empty() {
        fb_html.push_str(r#"<div class="taste-rules">"#);
        for td in &taste_diffs {
            let text = if !td.extracted_rule.trim().is_empty() {
                format!("Правило: {}", td.extracted_rule)
            } else {
                format!("Правка сюжета {} ({})", td.story_id, pulse::datetime(td.created_at))
            };
            let _ = write!(
                fb_html,
                r#"<div class="fb-row"><div><span class="fb-tag">Taste Diff</span><p>{}</p></div></div>"#,
                esc(&text),
            );
        }
        fb_html.push_str("</div>");
    }
    if feedback_rows.is_empty() && taste_diffs.is_empty() {
        fb_html.push_str(
            r#"<p class="muted-sm">Пока нет записей. Редактируйте сюжеты в визуальном редакторе или нажимайте «В эталоны стиля» на статье — агенты получают эти уроки автоматически.</p>"#,
        );
    } else {
        for item in feedback_rows {
            let badge = if item.kind == "exemplar" {
                "Эталон"
            } else {
                "Урок"
            };
            let body = if item.kind == "exemplar" {
                cut(&item.excerpt, 180)
            } else {
                item.note.clone()
            };
            let _ = write!(
                fb_html,
                r#"<div class="fb-row"><div><span class="fb-tag">{badge}</span><p>{}</p></div><button type="button" class="btn-sm" data-del-fb="{}">Удалить</button></div>"#,
                esc(&body),
                item.id
            );
        }
    }

    let seismo_status = match c.pulse.as_ref().map(|p| p.seismograph_url.trim()) {
        Some(u) if !u.is_empty() => format!("Подключён ({u})"),
        _ => "Только push (POST /api/seismograph/signal)".into(),
    };
    let tg_status = if c
        .telegram
        .as_ref()
        .is_some_and(|t| t.token().is_some() && !t.chat_id.is_empty())
    {
        "Подключён"
    } else {
        "Не настроен"
    };
    let sub_cnt = delivery::subscriber_count();
    let email_status = match &c.email {
        Some(e) if e.is_ready() => format!(
            "Подключён ({}) · подписчиков: {sub_cnt}",
            if e.provider.is_empty() {
                "resend"
            } else {
                e.provider.as_str()
            }
        ),
        _ => format!("Не настроен (подписчиков: {sub_cnt})"),
    };
    let alerts_status = match (
        !c.alerts.webhook_url.trim().is_empty(),
        !c.alerts.ntfy_url.trim().is_empty(),
    ) {
        (true, true) => "Webhook + ntfy",
        (true, false) => "Webhook",
        (false, true) => "ntfy",
        (false, false) => "Журнал / исходящие вебхуки",
    };
    let auth_status = if c.server.token.trim().is_empty() {
        format!("Только localhost ({})", c.server.bind)
    } else if c.server.public {
        format!("Публичное чтение + RBAC-токены ({})", c.server.bind)
    } else {
        format!("Токен включён ({})", c.server.bind)
    };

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
    let obs_html = journal_page::obs_panel()?;
    let voice_esc = esc(&voice_md);
    let examples_esc = esc(&examples_md);
    let config_esc = esc(&fs::read_to_string("magazine.toml").unwrap_or_default());
    let queue_total = review_cnt + draft_cnt + sched_cnt;
    let nav = cms_admin::cms_nav_bar("/desk");

    let body = format!(
        r#"<div class="cabinet mc-root" data-scheduled="{scheduled}" data-paused="{paused}">
  <header class="mc-head">
    <div class="mc-head-left">
      <h1>Центр управления</h1>
      <span id="mc-status-badge" class="mc-badge {}"><span class="mc-dot"></span><span id="mc-status-txt">{mode_txt}</span></span>
    </div>
    <div class="mc-head-actions">
      <button type="button" class="btn-primary" id="mc-open-inv">+ Заказать материал</button>
      <button type="button" class="btn-ghost" id="mc-build-btn">Собрать дайджест</button>
      <button type="button" class="btn-ghost" data-control="{toggle_action}">{toggle_label}</button>
    </div>
  </header>
  {nav}

  <output id="signal" class="mc-toast" role="status"></output>

  <section id="mc-inv-drawer" class="cab-card mc-drawer" hidden>
    <div class="cab-card-head">
      <h3>Заказать материал внешним агентам (Webhook → Millwright)</h3>
      <button type="button" class="btn-sm" id="mc-close-inv">Закрыть ×</button>
    </div>
    <p class="muted-sm">PorfCMS отправит подписанный HMAC-SHA256 webhook <code>investigation.requested</code> подключённым фабрикам и агентам. Готовый черновик вернётся сюда в очередь публикации.</p>
    <form id="investigate" action="/investigate" class="cab-form">
      <label>Тема или исследовательский вопрос</label>
      <input required name="topic" placeholder="Например: Главный сдвиг недели и что за ним стоит" maxlength="300">
      <label>Стартовые HTTPS-ссылки (необязательно, по одной в строке)</label>
      <textarea name="urls" rows="2" placeholder="https://..." maxlength="2000"></textarea>
      <div class="cab-actions">
        <button class="btn-primary">Отправить заявку агентам</button>
        <output></output>
      </div>
    </form>
  </section>

  <section class="mc-gauges" aria-label="Состояние CMS">
    <div class="mc-gauge">
      <label>Очередь публикации</label>
      <strong>{queue_total}</strong>
      <small>ревью: {review_cnt} · черновики: {draft_cnt} · отложено: {sched_cnt}</small>
    </div>
    <div class="mc-gauge">
      <label>Опубликовано</label>
      <strong>{published_cnt} ст.</strong>
      <small>/llms.txt · Markdown API · RSS</small>
    </div>
    <div class="mc-gauge">
      <label>Пульс (Seismograph)</label>
      <strong>{wire_cnt} в ленте</strong>
      <small>открытых сигналов: {open_signals}</small>
    </div>
    <div class="mc-gauge">
      <label>Доставка и агенты</label>
      <strong>{webhooks_cnt} вебхуков</strong>
      <small>подписчиков email: {sub_cnt}</small>
    </div>
  </section>

  <nav class="cab-tabs mc-tabs" role="group" aria-label="Вкладки центра управления">
    <button class="cab-tab" data-cab="overview" aria-pressed="true">Очередь и процессы</button>
    <button class="cab-tab" data-cab="sources" aria-pressed="false">Наблюдаемость и API</button>
    <button class="cab-tab" data-cab="editorial" aria-pressed="false">Стиль и редакция</button>
    <button class="cab-tab" data-cab="config" aria-pressed="false">Конфигурация</button>
  </nav>

  <div class="cab-main">
    <section class="cab-pane" data-pane="overview">
      <div class="mc-split">
        <div class="mc-col-main">
          <div class="cab-card">
            <div class="cab-card-head">
              <h3>Очередь утверждения и черновики</h3>
              <a class="btn-sm" href="/desk/frontpage">Витрина главной ↗</a>
            </div>
            {queue_rows}
          </div>

          <div class="cab-card" style="margin-top:16px">
            <div class="cab-card-head">
              <h3>Редакция Millwright (живые заказы и запуски)</h3>
              <a class="btn-sm" id="mc-mw-link" href="/desk/webhooks">Mission Control ↗</a>
            </div>
            <div id="mc-millwright-box" class="muted-sm">Подключаемся к Millwright…</div>
          </div>

          <div class="cab-card" style="margin-top:16px">
            <div class="cab-card-head">
              <h3>Последняя активность редакции и агентов</h3>
              <a class="btn-sm" href="/desk/access">Полный аудит ↗</a>
            </div>
            {audit_rows}
          </div>

          <details id="mc-stream-details" class="cab-card mc-stream-box">
            <summary>
              <span><b>Живой поток событий CMS</b> <span id="mc-stream-count" class="mono-sm"></span></span>
              <span class="mc-stream-hint">SSE-трансляция событий сервера в реальном времени</span>
            </summary>
            <div class="mc-filter-bar" style="margin:10px 0 8px">
              <button type="button" class="mc-pill" data-sf="all" aria-pressed="true">Всё</button>
              <button type="button" class="mc-pill" data-sf="error" aria-pressed="false">Только сбои</button>
              <a class="btn-sm" href="/journal" style="margin-left:auto">Открыть журнал ↗</a>
            </div>
            <div id="mc-event-feed" class="mc-event-feed"></div>
          </details>
        </div>

        <aside class="mc-col-side">
          <div class="cab-card">
            <div class="cab-card-head">
              <h3>Политика автономии</h3>
            </div>
            <p class="muted-sm" style="margin-bottom:10px">Epistemic Gatekeeper проверяет цитаты на сервере. Управляйте автопубликацией без перезапуска:</p>
            <form action="/desk/autonomy" method="post" class="cab-form">
              <label style="display:flex;align-items:center;gap:8px;text-transform:none;letter-spacing:0;font-size:13.5px"><input type="checkbox" name="auto_publish_signals" value="1"{auto_sig_chk}> Автопубликация Сигналов и апдейтов (при 100% подтверждённых цитатах)</label>
              <label style="display:flex;align-items:center;gap:8px;text-transform:none;letter-spacing:0;font-size:13.5px"><input type="checkbox" name="auto_publish_deep_dives" value="1"{auto_deep_chk}> Автопубликация глубоких Semaform-разборов (опционально)</label>
              <button class="btn-sm btn-primary" style="align-self:flex-start;margin-top:4px">Сохранить политику</button>
              <output></output>
            </form>
          </div>
          <div class="cab-card" style="margin-top:16px">
            <div class="cab-card-head">
              <h3>Службы CMS</h3>
              <button type="button" class="btn-sm" data-control="backup">Бэкап базы</button>
            </div>
            <p class="muted-sm" style="margin-bottom:10px">Синхронизация Seismograph, отложенные публикации, утренний брифинг и резервные копии.</p>
            <div id="mc-services" class="mc-services"></div>
          </div>
        </aside>
      </div>
    </section>

    <section class="cab-pane" data-pane="sources" hidden>
      <div id="mc-obs-panel">{obs_html}</div>
      <section class="cab-card" style="margin-top:16px">
        <div class="cab-card-head"><h3>Agent-Native шлюзы и доставка</h3></div>
        <dl class="sys-dl">
          <dt>Publishing MCP</dt><dd><code>POST /mcp/publish</code> (38 инструментов, RBAC + Epistemic Gatekeeper) · <code>porf mcp-publish</code></dd>
          <dt>Reader MCP (Public)</dt><dd><code>POST /mcp/read</code> (5 read-only инструментов для цитирования Claim Graph внешними ИИ)</dd>
          <dt>Publisher ACP</dt><dd><code>porf acp</code> (Agent Client Protocol v1)</dd>
          <dt>REST &amp; Charter</dt><dd><a href="/api/v1/openapi.json">/api/v1/openapi.json ↗</a> · <a href="/api/v1/charter">/api/v1/charter ↗</a> · <a href="/api/v1/claims">/api/v1/claims ↗</a></dd>
          <dt>AI-индексы</dt><dd><a href="/llms.txt">/llms.txt ↗</a> · <a href="/llms-full.txt">/llms-full.txt ↗</a> · <code>/a/{{slug}}.md</code></dd>
          <dt>Seismograph</dt><dd>{seismo_status}</dd>
          <dt>Доступ</dt><dd>{auth_status}</dd>
          <dt>Telegram</dt><dd>{tg_status}</dd>
          <dt>Email</dt><dd>{email_status}</dd>
          <dt>Алерты</dt><dd>{alerts_status}</dd>
          <dt>Фиды</dt><dd><a href="/feed.xml">RSS ↗</a> · <a href="/feed.json">JSON Feed ↗</a> · <a href="/opml.xml">OPML ↗</a> · <a href="/sitemap.xml">Sitemap ↗</a></dd>
        </dl>
      </section>
    </section>

    <section class="cab-pane" data-pane="editorial" hidden>
      <div class="cab-two-col">
        <div class="cab-card">
          <div class="cab-card-head"><h3>Голос издания (Style Guide для агентов)</h3><small>Отдаётся внешним агентам через <code>porf_editorial_context</code></small></div>
          <form id="style-files-form" action="/desk/style-files" class="cab-form">
            <label>Памятка голоса</label>
            <textarea name="voice" class="code-ta" rows="10">{voice_esc}</textarea>
            <label>Эталонные примеры</label>
            <textarea name="examples" class="code-ta" rows="12">{examples_esc}</textarea>
            <button class="btn-primary">Сохранить файлы стиля</button>
            <output id="style-files-out"></output>
          </form>
        </div>

        <div class="cab-stack">
          <div class="cab-card">
            <div class="cab-card-head">
              <h3>Петля вкуса читателя</h3>
              <div class="cab-actions">
                <button type="button" class="btn-sm" data-post="/pulse/refresh">↻ Пульс</button>
              </div>
            </div>
            <div id="feedback-list">{fb_html}</div>
          </div>
        </div>
      </div>
    </section>

    <section class="cab-pane" data-pane="config" hidden>
      <div class="cab-card">
        <div class="cab-card-head"><h3>magazine.toml</h3><small>Конфигурация PorfCMS: профиль издания, рубрики, Seismograph, линтер, сервер, рассылка</small></div>
        <p class="mono-sm">Файл проверяется перед сохранением, прежняя версия автоматически сохраняется в var/backups.</p>
        <form action="/desk/config" class="cab-form">
          <textarea name="toml" class="code-ta" rows="32" spellcheck="false">{config_esc}</textarea>
          <button class="btn-primary">Проверить и сохранить</button>
          <output></output>
        </form>
      </div>
    </section>
  </div>
</div>"#,
        if paused { "is-warn" } else { "is-ok" }
    );

    Ok(shell("Центр управления", body))
}

/// Утвердить и опубликовать черновик / ревью в 1 клик из очереди `/desk`.
pub(super) async fn approve_article(Route(id): Route<String>) -> Response {
    let res = tokio::task::spawn_blocking(move || {
        cms::update_article_versioned(
            &id,
            cms::UpdateArticlePatch {
                status: Some("published".into()),
                note: "Утверждено в Центре управления".into(),
                ..Default::default()
            },
        )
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
