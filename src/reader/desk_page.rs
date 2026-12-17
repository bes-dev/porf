//! Центр управления редакцией (/desk):
//! - Единый Command Bar с общим статусом, главными действиями и 4 индикаторами здоровья;
//! - Автоматический блок «Требует внимания» (HITL-утверждения, сбои, проблемные источники);
//! - 4 ясные вкладки: Процессы · Источники и модели · Стиль и редакция · Конфигурация.

use super::*;

pub(super) fn page(scheduled: bool) -> Result<Html<String>> {
    let c = config()?;
    let d = db()?;
    let issues_cnt: i64 = d.query_row("SELECT COUNT(*) FROM issues", [], |r| r.get(0))?;
    let wire_cnt: i64 = pulse::store()?
        .query_row("SELECT COUNT(*) FROM wire", [], |r| r.get(0))
        .unwrap_or(0);
    let paused = ops::paused();
    let mode_txt = if paused {
        "На паузе"
    } else if scheduled {
        "Автопилот"
    } else {
        "Ручной режим"
    };
    let toggle_action = if paused { "resume" } else { "pause" };
    let toggle_label = if paused {
        "Возобновить"
    } else {
        "На паузу"
    };

    let (porfiry_md, xakep_md) = voice::style_files();

    let feedback_rows = memory::list_feedback(20).unwrap_or_default();
    let mut fb_html = String::new();
    if feedback_rows.is_empty() {
        fb_html.push_str(
            r#"<p class="muted-sm">Пока нет записей. На странице любой статьи нажимайте «✦ В эталоны стиля» или «⚑ Урок по стилю».</p>"#,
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

    let days = [
        "По понедельникам",
        "По вторникам",
        "По средам",
        "По четвергам",
        "По пятницам",
        "По субботам",
        "По воскресеньям",
    ];
    let weekday = days[(c.weekday - 1) as usize];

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
        (false, false) => "Только журнал / Telegram",
    };
    let auth_status = if c.server.token.trim().is_empty() {
        format!("Только localhost ({})", c.server.bind)
    } else if c.server.public {
        format!("Публичное чтение + токен админки ({})", c.server.bind)
    } else {
        format!("Токен включён ({})", c.server.bind)
    };
    let active_model = {
        let w = c.roles.for_role("writer", &c.model);
        let cmd = if w.command.is_empty() {
            w.effective_driver()
        } else {
            w.command.as_str()
        };
        format!("{} · {} ({})", w.effective_driver(), cmd, w.model)
    };
    let graph_status = match factory::check::analyze(&newsroom::investigation_graph()) {
        Ok(rep) => format!(
            "OK · {} состояний, финалов: {}",
            rep.reachable.len(),
            rep.finals.len()
        ),
        Err(e) => format!("Ошибка: {e}"),
    };

    let obs_html = journal_page::obs_panel()?;
    let ideas_block = {
        let raw = ideas_panel()?;
        if raw.is_empty() {
            String::new()
        } else {
            format!(r#"<div class="cab-card">{raw}</div>"#)
        }
    };
    let hour_str = format!("{:02}", c.hour);
    let daily_calls = c.daily_calls;
    let porfiry_esc = esc(&porfiry_md);
    let xakep_esc = esc(&xakep_md);
    let config_esc = esc(&fs::read_to_string("magazine.toml").unwrap_or_default());

    let body = format!(
        r#"<div class="cabinet mc-root" data-scheduled="{scheduled}" data-paused="{paused}">
  <header class="mc-head">
    <div class="mc-head-left">
      <h1>Центр управления</h1>
      <span id="mc-status-badge" class="mc-badge {}"><span class="mc-dot"></span><span id="mc-status-txt">{mode_txt}</span></span>
    </div>
    <div class="mc-head-actions">
      <button type="button" class="btn-primary" id="mc-open-inv">+ Новое расследование</button>
      <button type="button" class="btn-ghost" id="mc-build-btn">Собрать выпуск</button>
      <button type="button" class="btn-ghost" data-control="{toggle_action}">{toggle_label}</button>
      <a class="cab-jump" href="/desk/frontpage">Главная</a>
      <a class="cab-jump" href="/desk/taxonomy">Таксономия</a>
      <a class="cab-jump" href="/desk/media">Медиа</a>
      <a class="cab-jump" href="/desk/newsletters">Рассылки</a>
      <a class="cab-jump" href="/desk/access">Доступ</a>
      <a class="cab-jump" href="/journal" title="Сырые логи и запросы моделей">Сырые логи ↗</a>
    </div>
  </header>

  <output id="signal" class="mc-toast" role="status"></output>

  <section id="mc-inv-drawer" class="cab-card mc-drawer" hidden>
    <div class="cab-card-head">
      <h3>Запустить спецразбор (DarkFactory)</h3>
      <button type="button" class="btn-sm" id="mc-close-inv">Закрыть ×</button>
    </div>
    <p class="muted-sm">Агент сам изучит первоисточники, соберёт досье с проверяемыми цитатами, напишет текст, прогонит ОТК и опубликует материал (или остановится на проверке, если включён <code>require_approval</code>).</p>
    <form id="investigate" action="/investigate" class="cab-form">
      <label>Тема или исследовательский вопрос</label>
      <input required name="topic" placeholder="Например: Главный сдвиг недели и что за ним стоит" maxlength="300">
      <label>Стартовые HTTPS-ссылки (необязательно, по одной в строке)</label>
      <textarea name="urls" rows="2" placeholder="https://..." maxlength="2000"></textarea>
      <div class="cab-actions">
        <button class="btn-primary">Запустить расследование</button>
        <output></output>
      </div>
    </form>
  </section>

  <section class="mc-gauges" aria-label="Состояние системы">
    <div class="mc-gauge" id="g-active">
      <label>Сейчас в работе</label>
      <strong id="g-active-val">Простой</strong>
      <small id="g-active-sub">Все задачи завершены</small>
    </div>
    <div class="mc-gauge" id="g-quota">
      <label>Квота моделей (день)</label>
      <strong id="g-quota-val">— / {daily_calls}</strong>
      <div class="mc-bar"><div id="g-quota-bar" style="width:0%"></div></div>
      <small id="g-quota-sub">Расход за 24ч: —</small>
    </div>
    <div class="mc-gauge" id="g-pulse">
      <label>Пульс и источники</label>
      <strong id="g-pulse-val">{wire_cnt} в ленте</strong>
      <small id="g-pulse-sub">Проверка источников…</small>
    </div>
    <div class="mc-gauge" id="g-quality">
      <label>Выпуски и качество ОТК</label>
      <strong id="g-quality-val">{issues_cnt} вып.</strong>
      <small id="g-quality-sub">{weekday}, {hour_str}:00</small>
    </div>
  </section>

  <section id="mc-attention" class="mc-attention" hidden aria-label="Требует внимания"></section>

  <nav class="cab-tabs mc-tabs" role="tablist">
    <button class="cab-tab" data-cab="overview" aria-pressed="true">Процессы</button>
    <button class="cab-tab" data-cab="sources" aria-pressed="false">Источники и модели <span id="tab-src-badge" class="mc-tab-badge" hidden></span></button>
    <button class="cab-tab" data-cab="editorial" aria-pressed="false">Стиль и редакция</button>
    <button class="cab-tab" data-cab="config" aria-pressed="false">Конфигурация</button>
    <a class="cab-tab" href="/desk/media" style="text-decoration:none">Медиатека ↗</a>
    <a class="cab-tab" href="/desk/pages" style="text-decoration:none">Страницы ↗</a>
    <a class="cab-tab" href="/desk/redirects" style="text-decoration:none">Редиректы ↗</a>
  </nav>

  <div class="cab-main">
    <section class="cab-pane" data-pane="overview">
      <div class="mc-split">
        <div class="mc-col-main">
          <div class="cab-card">
            <div class="cab-card-head">
              <h3>Конвейеры и расследования</h3>
              <div class="mc-filter-bar" id="mc-run-filters">
                <button type="button" class="mc-pill" data-rf="all" aria-pressed="true">Все</button>
                <button type="button" class="mc-pill" data-rf="active" aria-pressed="false">Активные</button>
                <button type="button" class="mc-pill" data-rf="attention" aria-pressed="false">Нужно внимание</button>
                <button type="button" class="mc-pill" data-rf="done" aria-pressed="false">Готовые</button>
              </div>
            </div>
            <div id="mc-pipelines" class="mc-pipelines">
              <p class="muted-sm">Загружаю состояние процессов…</p>
            </div>
          </div>

          <details id="mc-stream-details" class="cab-card mc-stream-box">
            <summary>
              <span><b>Живой поток событий</b> <span id="mc-stream-count" class="mono-sm"></span></span>
              <span class="mc-stream-hint">Нажмите, чтобы раскрыть детали в реальном времени</span>
            </summary>
            <div class="mc-filter-bar" style="margin:10px 0 8px">
              <button type="button" class="mc-pill" data-sf="all" aria-pressed="true">Всё</button>
              <button type="button" class="mc-pill" data-sf="error" aria-pressed="false">Только сбои</button>
              <a class="btn-sm" href="/journal" style="margin-left:auto">Открыть полный журнал ↗</a>
            </div>
            <div id="mc-event-feed" class="mc-event-feed"></div>
          </details>
        </div>

        <aside class="mc-col-side">
          <div class="cab-card">
            <div class="cab-card-head">
              <h3>Службы и расписание</h3>
              <button type="button" class="btn-sm" data-control="backup">Бэкап базы</button>
            </div>
            <p class="muted-sm" style="margin-bottom:10px">Любую службу можно запустить вручную в один клик.</p>
            <div id="mc-services" class="mc-services"></div>
          </div>
        </aside>
      </div>
    </section>

    <section class="cab-pane" data-pane="sources" hidden>
      <div id="mc-obs-panel">{obs_html}</div>
      <section class="cab-card" style="margin-top:16px">
        <div class="cab-card-head"><h3>Система и доставка</h3></div>
        <dl class="sys-dl">
          <dt>Расписание</dt><dd>{weekday}, {hour_str}:00 · лимит {daily_calls} запросов/день</dd>
          <dt>Модель</dt><dd>{active_model}</dd>
          <dt>Фабрика</dt><dd>{graph_status}</dd>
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
          <div class="cab-card-head"><h3>Голос издания</h3><small>Памятка и эталонные примеры из профиля</small></div>
          <form id="style-files-form" action="/desk/style-files" class="cab-form">
            <label>Памятка голоса</label>
            <textarea name="porfiry" class="code-ta" rows="10">{porfiry_esc}</textarea>
            <label>Эталонные примеры</label>
            <textarea name="examples" class="code-ta" rows="12">{xakep_esc}</textarea>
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
                <button type="button" class="btn-sm" data-post="/refresh-essays">↻ Эссе</button>
              </div>
            </div>
            <div id="feedback-list">{fb_html}</div>
          </div>
          {ideas_block}
        </div>
      </div>
    </section>

    <section class="cab-pane" data-pane="config" hidden>
      <div class="cab-card">
        <div class="cab-card-head"><h3>magazine.toml</h3><small>Единый источник настроек: профиль издания, рубрики, расписание, Пульс, роли моделей, алерты, сервер</small></div>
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

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct StyleFilesForm {
    porfiry: String,
    examples: String,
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
    if f.porfiry.trim().is_empty() || f.examples.trim().is_empty() {
        return (StatusCode::BAD_REQUEST, "Файлы стиля не могут быть пустыми").into_response();
    }
    let p = profile::get();
    for (file, text) in [(&p.voice_file, &f.porfiry), (&p.examples_file, &f.examples)] {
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

fn exec_surface(c: &Config) -> Vec<(String, String, Vec<String>)> {
    let mut out = Vec::new();
    for (name, spec) in [
        ("default", &c.roles.default),
        ("scout", &c.roles.scout),
        ("reporter", &c.roles.reporter),
        ("writer", &c.roles.writer),
        ("factchecker", &c.roles.factchecker),
        ("editor", &c.roles.editor),
        ("fast", &c.roles.fast),
    ] {
        if let Some(s) = spec {
            out.push((name.to_owned(), s.command.clone(), s.args.clone()));
            if let Some(ref fb) = s.fallback {
                out.push((
                    format!("{name}.fallback"),
                    fb.command.clone(),
                    fb.args.clone(),
                ));
            }
        }
    }
    if let Some(ref p) = c.pulse {
        for w in &p.watchers {
            if w.kind == "command" {
                out.push((format!("watcher:{}", w.name), w.url.clone(), vec![]));
            }
        }
    }
    out
}

/// Сохраняет magazine.toml после проверки; прежняя версия остаётся в var/backups (с редакцией секретов).
pub(super) async fn save_config(Form(f): Form<ConfigForm>) -> Response {
    let saved = crate::config::parse(&f.toml).and_then(|new_cfg| {
        if let Ok(cur_cfg) = crate::config()
            && cur_cfg.server.is_exec_config_locked()
        {
            ensure!(
                exec_surface(&cur_cfg) == exec_surface(&new_cfg),
                "Изменение OS-команд (roles.*.command / args / command-watchers) заблокировано в публичном режиме (server.lock_exec_config)"
            );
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
        Ok(atomic::write(
            std::path::Path::new("magazine.toml"),
            f.toml.as_bytes(),
            atomic::Options {
                mode: Some(0o600),
                ..Default::default()
            },
        )?)
    });
    match saved {
        Ok(()) => {
            crate::config::invalidate_config_cache();
            let _ = crate::config();
            info!("config", "magazine.toml сохранён из Центра управления");
            "Сохранено. Действует со следующей задачи; адрес сервера — после перезапуска."
                .into_response()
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

/// Встроенный редактор опубликованной статьи с прозрачной историей исправлений.
pub(super) fn edit_article_page(id: &str) -> Result<Html<String>> {
    let Some((num, _issue, article)) = find_article(id)? else {
        bail!("Статья '{id}' не найдена");
    };
    let blocks_json = serde_json::to_string_pretty(&article.story.blocks)?;
    let mut corr_html = String::new();
    for c in &article.corrections {
        let _ = write!(
            corr_html,
            r#"<div><b>{}</b><span>{}</span></div>"#,
            esc(&c.at),
            esc(&c.note)
        );
    }
    let corr_block = if corr_html.is_empty() {
        String::new()
    } else {
        format!(
            r#"<section class="cab-card"><h3>История исправлений</h3><div class="cab-list">{corr_html}</div></section>"#
        )
    };
    let revs = cms::list_revisions(id, 12).unwrap_or_default();
    let cur_plain_text = article
        .story
        .blocks
        .iter()
        .map(|b| format!("{}\n{}", b.heading, b.text))
        .collect::<Vec<_>>()
        .join("\n\n");
    let mut rev_rows = String::new();
    for r in &revs {
        let ts = chrono::DateTime::from_timestamp(r.created_at, 0)
            .map(|dt| dt.with_timezone(&Local).format("%d.%m %H:%M").to_string())
            .unwrap_or_default();
        let diff_html = cms::get_revision_article(r.id)
            .ok()
            .flatten()
            .map(|(_, old_art)| {
                let old_plain = old_art
                    .story
                    .blocks
                    .iter()
                    .map(|b| format!("{}\n{}", b.heading, b.text))
                    .collect::<Vec<_>>()
                    .join("\n\n");
                cms::diff_lines_html(&old_plain, &cur_plain_text)
            })
            .unwrap_or_default();
        let _ = write!(
            rev_rows,
            r#"<tr><td>#{}</td><td>{}</td><td>{}</td><td>{}<details style="margin-top:4px"><summary style="cursor:pointer;font-size:12px">Diff с текущей версией</summary>{diff_html}</details></td><td>{}</td><td><form method="post" action="/desk/edit/{}/revert/{}"><button class="btn-sm">↶ Откатить</button></form></td></tr>"#,
            r.id,
            esc(&ts),
            esc(&r.status),
            esc(&r.title),
            esc(&r.note),
            esc(id),
            r.id
        );
    }
    let rev_block = if rev_rows.is_empty() {
        String::new()
    } else {
        format!(
            r#"<section class="cab-card"><h3>Ревизии статьи ({})</h3><div class="jn-scroll"><table class="jn-table"><thead><tr><th>ID</th><th>Время</th><th>Статус</th><th>Заголовок и diff</th><th>Заметка</th><th></th></tr></thead><tbody>{rev_rows}</tbody></table></div></section>"#,
            revs.len()
        )
    };
    let taxonomy = cms::get_article_taxonomy(id).unwrap_or_default();
    let tags_csv = taxonomy
        .tags
        .iter()
        .map(|t| t.name.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    let mut ser_opts = String::from(r#"<option value="">Без серии</option>"#);
    for s in cms::list_series().unwrap_or_default() {
        let sel = if s.slug == taxonomy.series_slug {
            " selected"
        } else {
            ""
        };
        let _ = write!(
            ser_opts,
            r#"<option value="{}"{sel}>{}</option>"#,
            esc(&s.slug),
            esc(&s.title)
        );
    }
    let mut au_opts = String::from(r#"<option value="">По умолчанию (редакция)</option>"#);
    for a in cms::list_authors().unwrap_or_default() {
        let sel = if a.slug == taxonomy.author_slug {
            " selected"
        } else {
            ""
        };
        let _ = write!(
            au_opts,
            r#"<option value="{}"{sel}>{} ({})</option>"#,
            esc(&a.slug),
            esc(&a.name),
            esc(&a.role)
        );
    }
    let pinned_chk = if taxonomy.pinned { " checked" } else { "" };
    let media_items = cms::list_media(16).unwrap_or_default();
    let media_picker: String = if media_items.is_empty() {
        r#"<span class="muted-sm">Медиатека пуста — <a href="/desk/media" target="_blank">загрузить изображения ↗</a></span>"#.into()
    } else {
        media_items
            .iter()
            .map(|m| {
                format!(
                    r#"<div style="display:flex;flex-direction:column;gap:4px;width:110px;border:1px solid var(--line);border-radius:6px;padding:5px">
  <img src="/media/{id}" alt="{alt}" style="width:100%;height:56px;object-fit:cover;border-radius:4px"/>
  <button type="button" class="btn-sm" onclick="document.querySelector('[name=hero_media]').value='{id}'">Обложка</button>
  <button type="button" class="btn-sm" onclick="insertMediaBlock('{id}','{alt}')">+ В текст</button>
</div>"#,
                    id = esc(&m.id),
                    alt = esc(&m.alt.replace('\'', "")),
                )
            })
            .collect()
    };
    let crossposts = cms::list_crossposts(id).unwrap_or_default();
    let cp_status: String = if crossposts.is_empty() {
        "Ещё не анонсировалось".into()
    } else {
        crossposts
            .iter()
            .map(|c| {
                format!(
                    "{}: {} ({})",
                    c.channel,
                    c.status,
                    pulse::datetime(c.sent_at)
                )
            })
            .collect::<Vec<_>>()
            .join(" · ")
    };
    let cur_slug = article.effective_slug();
    let cur_status = cms::normalize_status(&article.status);
    let preview_url = format!("/preview/{}/{}", esc(id), cms::preview_token(id));
    let status_opts: String = cms::VALID_STATUSES
        .iter()
        .map(|st| {
            format!(
                r#"<option value="{st}"{}>{st}</option>"#,
                if *st == cur_status { " selected" } else { "" }
            )
        })
        .collect();
    let body = format!(
        r###"<div class="cabinet">
  <header class="mc-head">
    <div class="mc-head-left">
      <h1>Редактор статьи</h1>
      <span class="mc-badge is-muted">Выпуск № {num:03} · {cur_status}</span>
    </div>
    <div class="mc-head-actions">
      <a class="cab-jump" href="/a/{slug_esc}">← К статье (/a/{slug_esc})</a>
      <a class="cab-jump" href="{preview_url}" target="_blank">Предпросмотр ↗</a>
      <a class="cab-jump" href="/desk/media" target="_blank">Медиатека</a>
      <a class="cab-jump" href="/desk/taxonomy" target="_blank">Таксономия</a>
      <a class="cab-jump" href="/desk">Центр управления</a>
    </div>
  </header>
  <output id="mc-toast" class="mc-toast" role="status"></output>
  <section class="cab-card">
    <form id="edit-article-form" action="/desk/edit/{id_esc}" class="cab-form">
      <label>Заголовок</label>
      <input name="title" required maxlength="240" value="{title_esc}">
      <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px">
        <div><label>ЧПУ-слаг (/a/slug · авто 301)</label><input name="slug" maxlength="100" value="{slug_esc}"></div>
        <div><label>Статус публикации</label><select name="status">{status_opts}</select></div>
        <div><label>Отложенная публикация</label><input name="publish_at" maxlength="32" value="{pub_at_esc}" placeholder="2026-12-18T09:00"></div>
      </div>
      <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px">
        <div><label>Рубрика</label><input name="section" required maxlength="100" value="{sec_esc}"></div>
        <div><label>Серия / спецпроект</label><select name="series_slug">{ser_opts}</select></div>
        <div><label>Автор / персона</label><select name="author_slug">{au_opts}</select></div>
      </div>
      <div style="display:grid;grid-template-columns:2fr 1fr;gap:10px;align-items:end">
        <div><label>Теги (через запятую)</label><input name="tags_csv" maxlength="240" value="{tags_esc}" placeholder="AI Agents, Безопасность, Rust"></div>
        <label style="display:flex;align-items:center;gap:8px;padding-bottom:8px"><input type="checkbox" name="pinned" value="1"{pinned_chk} style="width:auto"> Закрепить (Pinned)</label>
      </div>
      <label>Обложка статьи (ID из Медиатеки или /media/ID)</label>
      <input name="hero_media" maxlength="200" value="{hero_esc}" placeholder="Например: a1b2c3d4...">
      <details style="margin:6px 0 10px">
        <summary style="cursor:pointer;font-size:13px">Галерея Медиатеки — выбрать обложку или вставить блок картинки</summary>
        <div style="display:flex;flex-wrap:wrap;gap:8px;margin-top:8px">{media_picker}</div>
      </details>
      <label>Лид</label>
      <textarea name="lead" rows="2" required maxlength="600">{lead_esc}</textarea>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px">
        <div><label>SEO Title</label><input name="seo_title" maxlength="240" value="{seo_t_esc}"></div>
        <div><label>SEO Description</label><input name="seo_description" maxlength="320" value="{seo_d_esc}"></div>
      </div>
      <label>Блоки статьи (JSON) и живой предпросмотр</label>
      <div style="display:grid;grid-template-columns:1.15fr 0.85fr;gap:12px;align-items:start">
        <textarea id="blocks-ta" name="blocks_json" class="code-ta" rows="22" spellcheck="false" required>{blocks_esc}</textarea>
        <div id="live-preview" class="box" style="margin:0;max-height:460px;overflow:auto;font-size:14px"></div>
      </div>
      <label>Пометка об исправлении (необязательно — будет видна читателям как прозрачный changelog)</label>
      <input name="correction" maxlength="400" placeholder="Например: Уточнена формулировка в абзаце 3 по данным первоисточника">
      <div class="cab-actions" style="margin-top:8px">
        <button class="btn-primary">Сохранить правки</button>
        <button type="button" class="btn-ghost" data-unpublish="{id_esc}">Снять с публикации</button>
      </div>
      <output></output>
    </form>
  </section>
  <section class="cab-card">
    <h3>Дистрибуция и кросспостинг (идемпотентно, с UTM и /og/{id_esc}.png)</h3>
    <p class="muted-sm">Статус: {cp_esc}</p>
    <div style="display:flex;gap:8px;flex-wrap:wrap">
      <form method="post" action="/desk/edit/{id_esc}/crosspost"><input type="hidden" name="channel" value="telegram"><button class="btn-ghost">✈ Анонсировать в Telegram</button></form>
      <form method="post" action="/desk/edit/{id_esc}/crosspost"><input type="hidden" name="channel" value="webhook"><button class="btn-ghost">↗ Отправить в Webhook</button></form>
    </div>
  </section>
  {rev_block}
  {corr_block}
</div>
{EDIT_PREVIEW_JS}"###,
        id_esc = esc(id),
        slug_esc = esc(&cur_slug),
        pub_at_esc = esc(&article.publish_at),
        hero_esc = esc(&article.hero_media),
        seo_t_esc = esc(&article.seo_title),
        seo_d_esc = esc(&article.seo_description),
        tags_esc = esc(&tags_csv),
        cp_esc = esc(&cp_status),
        title_esc = esc(&article.story.title),
        lead_esc = esc(&article.story.lead),
        sec_esc = esc(&article.section),
        blocks_esc = esc(&blocks_json),
    );
    Ok(shell(&format!("Правка · {}", article.story.title), body))
}

const EDIT_PREVIEW_JS: &str = r###"<script>
(function(){
  const ta = document.getElementById('blocks-ta');
  const pv = document.getElementById('live-preview');
  const esc = s => String(s||'').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
  function renderPreview(){
    try {
      const blocks = JSON.parse(ta.value);
      const t = document.querySelector('[name=title]').value;
      const l = document.querySelector('[name=lead]').value;
      let h = '<h3 style="margin-top:0">' + esc(t) + '</h3><p><em>' + esc(l) + '</em></p>';
      for (const b of blocks) {
        if (b.heading) h += '<h4>' + esc(b.heading) + '</h4>';
        if (b.kind === 'image') h += '<figure><img src="' + esc(b.text) + '" style="max-width:100%;border-radius:6px"/></figure>';
        else if (b.kind === 'code') h += '<pre><code>' + esc(b.text) + '</code></pre>';
        else h += '<p>' + esc(b.text).replace(/\n/g,'<br>') + '</p>';
      }
      pv.innerHTML = h;
    } catch(e) {
      pv.innerHTML = '<div style="color:#b91c1c">Ошибка JSON: ' + esc(e.message) + '</div>';
    }
  }
  window.insertMediaBlock = function(id, alt){
    try {
      const arr = JSON.parse(ta.value);
      arr.push({kind:'image', heading: alt||'Иллюстрация', text:'/media/'+id, lang:'', rows:[], refs:[]});
      ta.value = JSON.stringify(arr, null, 2);
      renderPreview();
    } catch(e) { alert('Сначала исправьте JSON блоков'); }
  };
  ta.addEventListener('input', renderPreview);
  document.querySelector('[name=title]').addEventListener('input', renderPreview);
  document.querySelector('[name=lead]').addEventListener('input', renderPreview);
  renderPreview();
})();
</script>"###;

#[derive(Deserialize)]
pub(super) struct EditArticleForm {
    title: String,
    #[serde(default)]
    slug: String,
    #[serde(default)]
    status: String,
    #[serde(default)]
    publish_at: String,
    #[serde(default)]
    hero_media: String,
    #[serde(default)]
    seo_title: String,
    #[serde(default)]
    seo_description: String,
    #[serde(default)]
    tags_csv: String,
    #[serde(default)]
    series_slug: String,
    #[serde(default)]
    author_slug: String,
    #[serde(default)]
    pinned: String,
    lead: String,
    section: String,
    blocks_json: String,
    #[serde(default)]
    correction: String,
}

pub(super) async fn save_article_edit(
    Route(id): Route<String>,
    Form(f): Form<EditArticleForm>,
) -> Response {
    let title = f.title.trim();
    let lead = f.lead.trim();
    let section = f.section.trim();
    if title.is_empty() || lead.is_empty() || section.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            "Заголовок, лид и рубрика не могут быть пустыми",
        )
            .into_response();
    }
    let blocks: Vec<Block> = match serde_json::from_str(&f.blocks_json) {
        Ok(b) => b,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                format!("Невалидный JSON блоков: {e}"),
            )
                .into_response();
        }
    };
    if blocks.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            "Статья должна содержать хотя бы один блок",
        )
            .into_response();
    }
    let Ok(Some((num, mut issue, prev_art))) = find_article(&id) else {
        return (StatusCode::NOT_FOUND, "Статья не найдена").into_response();
    };
    let Ok(old_raw) = serde_json::to_string(&issue) else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    let old_slug = prev_art.effective_slug();
    let new_slug = if f.slug.trim().is_empty() {
        cms::slugify(title)
    } else {
        cms::slugify(&f.slug)
    };
    let now_str = Local::now().format("%Y-%m-%d %H:%M").to_string();
    if let Ok(d) = db() {
        let _ = cms::save_revision(&d, num, &prev_art, f.correction.trim());
    }
    if let Some(a) = issue.articles.iter_mut().find(|a| a.id == id) {
        a.story.title = title.to_owned();
        a.story.lead = lead.to_owned();
        a.section = section.to_owned();
        a.slug = new_slug.clone();
        a.status = cms::normalize_status(&f.status).to_owned();
        a.publish_at = f.publish_at.trim().to_owned();
        a.hero_media = f.hero_media.trim().to_owned();
        a.seo_title = f.seo_title.trim().to_owned();
        a.seo_description = f.seo_description.trim().to_owned();
        a.story.blocks = blocks;
        a.updated_at = now_str.clone();
        let note = f.correction.trim();
        if !note.is_empty() {
            a.corrections.push(Correction {
                at: now_str,
                note: note.to_owned(),
            });
        }
    }
    match replace_issue(num, &old_raw, &issue) {
        Ok(()) => {
            let _ = cms::set_article_taxonomy(
                &id,
                &f.series_slug,
                &f.author_slug,
                !f.pinned.is_empty(),
                &f.tags_csv,
            );
            if !old_slug.is_empty() && old_slug != new_slug {
                let _ = cms::add_redirect(
                    &format!("/a/{old_slug}"),
                    &format!("/a/{new_slug}"),
                    301,
                    "Авторедирект при смене слага",
                );
            }
            info!("desk", "Отредактирована статья {id} в выпуске №{num}");
            "Правки сохранены, таксономия и ревизия записаны, поиск обновлён".into_response()
        }
        Err(e) => (
            StatusCode::BAD_REQUEST,
            format!("Не удалось сохранить: {e:#}"),
        )
            .into_response(),
    }
}

pub(super) async fn unpublish_article(Route(id): Route<String>) -> Response {
    let Ok(Some((num, mut issue, art))) = find_article(&id) else {
        return (StatusCode::NOT_FOUND, "Статья не найдена").into_response();
    };
    let Ok(old_raw) = serde_json::to_string(&issue) else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    issue.articles.retain(|a| a.id != id);
    let Ok(mut d) = db() else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    let res: Result<()> = (|| {
        let tx = d.transaction()?;
        tx.execute("DELETE FROM search WHERE id=?", [&id])?;
        tx.execute("DELETE FROM articles WHERE id=?", [&id])?;
        if issue.articles.is_empty() {
            tx.execute("DELETE FROM issues WHERE num=?", [num])?;
        } else {
            ensure!(
                tx.execute(
                    "UPDATE issues SET doc=? WHERE num=? AND doc=?",
                    params![serde_json::to_string(&issue)?, num, old_raw]
                )? == 1,
                "Выпуск изменился во время обновления"
            );
        }
        tx.commit()?;
        Ok(())
    })();
    match res {
        Ok(()) => {
            info!(
                "desk",
                "Снята с публикации статья «{}» ({id}) из выпуска №{num}", art.story.title
            );
            "Статья снята с публикации".into_response()
        }
        Err(e) => (StatusCode::CONFLICT, e.to_string()).into_response(),
    }
}
