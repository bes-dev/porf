//! Кабинет редакции (/desk): цех и статус, стиль и вкус, единый редактор magazine.toml.

use super::*;

pub(super) fn page(scheduled: bool) -> Result<Html<String>> {
    let c = config()?;
    let d = db()?;
    let sources_cnt: i64 = d.query_row("SELECT COUNT(*) FROM sources", [], |r| r.get(0))?;
    let wire_cnt: i64 = pulse::store()?
        .query_row("SELECT COUNT(*) FROM wire", [], |r| r.get(0))
        .unwrap_or(0);
    let likes_cnt = pulse::likes().map(|m| m.len()).unwrap_or(0);
    let issues_cnt: i64 = d.query_row("SELECT COUNT(*) FROM issues", [], |r| r.get(0))?;
    let paused = ops::paused();
    let state_txt = if paused {
        "На паузе"
    } else if scheduled {
        "Автопилот активен"
    } else {
        "Ручной режим"
    };
    let toggle_action = if paused { "resume" } else { "pause" };
    let toggle_label = if paused {
        "Возобновить расписание"
    } else {
        "Поставить на паузу"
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

    let graph_info = match factory::check::analyze(&newsroom::investigation_graph()) {
        Ok(rep) => format!(
            "OK · граф porf-newsroom верифицирован ({} состояний, финалов: {})",
            rep.reachable.len(),
            rep.finals.len()
        ),
        Err(e) => format!("Ошибка графа: {e}"),
    };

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
        "Не настроен (укажите [telegram] в magazine.toml)"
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

    let ideas_html = ideas_panel()?;
    let hour_str = format!("{:02}", c.hour);
    let daily_calls = c.daily_calls;
    let porfiry_esc = esc(&porfiry_md);
    let xakep_esc = esc(&xakep_md);
    let config_esc = esc(&fs::read_to_string("magazine.toml").unwrap_or_default());

    let body = format!(
        r#"<div class="cabinet">
  <div class="cab-top">
    <div class="cab-top-left">
      <h1>Кабинет редакции</h1>
      <span class="cab-state-pill">{state_txt}</span>
    </div>
    <nav class="cab-tabs" role="tablist">
      <button class="cab-tab" data-cab="overview" aria-pressed="true">Цех и статус</button>
      <button class="cab-tab" data-cab="editorial" aria-pressed="false">Стиль и вкус</button>
      <button class="cab-tab" data-cab="config" aria-pressed="false">Конфигурация</button>
      <a class="cab-jump" href="/journal">Журнал ↗</a>
    </nav>
  </div>

  <div class="cab-main">
    <section class="cab-pane" data-pane="overview">
      <div class="cab-toolbar">
        <div class="kpi-strip">
          <span><b>{issues_cnt}</b> выпусков</span>
          <span><b>{wire_cnt}</b> в ленте</span>
          <span><b>{sources_cnt}</b> источников</span>
          <span><b>{likes_cnt}</b> заявок ♥</span>
        </div>
        <div class="cab-actions">
          <form id="build" action="/build" class="inline-form"><button class="btn-primary">Собрать выпуск</button><output></output></form>
          <button type="button" class="btn-ghost" data-control="{toggle_action}">{toggle_label}</button>
          <button type="button" class="btn-ghost" data-control="backup">Бэкап</button>
        </div>
      </div>
      <output id="signal" class="cab-signal"></output>

      <div class="cab-two-col">
        <div class="cab-card">
          <div class="cab-card-head"><h3>Заказать спецразбор (DarkFactory)</h3><small>ACP + MCP → Beat Sheet → черновик → ОТК</small></div>
          <form id="investigate" action="/investigate" class="cab-form">
            <label>Тема или вопрос</label>
            <input required name="topic" placeholder="Например: Главный сдвиг недели и что за ним стоит" maxlength="300">
            <label>Стартовые HTTPS-ссылки (опционально)</label>
            <textarea name="urls" rows="2" placeholder="https://..." maxlength="2000"></textarea>
            <button class="btn-primary">Запустить расследование</button>
            <output></output>
          </form>
          <div id="factory-runs" class="cab-list"></div>
          <pre id="live-log" class="live-log"></pre>
        </div>

        <div class="cab-stack">
          <div class="cab-card">
            <div class="cab-card-head"><h3>Службы и квота</h3><span id="calls" class="mono-sm"></span></div>
            <div id="runs" class="cab-list"></div>
            <small id="phase" class="mono-sm"></small>
          </div>
          <div class="cab-card">
            <div class="cab-card-head"><h3>Система и доставка</h3></div>
            <dl class="sys-dl">
              <dt>Выпуск</dt><dd>{weekday}, {hour_str}:00 · лимит {daily_calls}/день</dd>
              <dt>Модель</dt><dd>{active_model}</dd>
              <dt>Фабрика</dt><dd>{graph_info}</dd>
              <dt>Доступ</dt><dd>{auth_status}</dd>
              <dt>Telegram</dt><dd>{tg_status}</dd>
              <dt>Фиды</dt><dd><a href="/feed.xml">RSS ↗</a> · <a href="/feed.json">JSON Feed ↗</a> · <a href="/opml.xml">OPML ↗</a> · <a href="/sitemap.xml">Sitemap ↗</a></dd>
            </dl>
          </div>
        </div>
      </div>
      {ideas_html}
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
        </div>
      </div>
    </section>

    <section class="cab-pane" data-pane="config" hidden>
      <div class="cab-card">
        <div class="cab-card-head"><h3>magazine.toml</h3><small>Единый источник настроек: профиль издания, рубрики, расписание, Пульс, разведка, роли моделей, сервер</small></div>
        <p class="mono-sm">Файл проверяется перед сохранением, прежняя версия сохраняется в var/backups.</p>
        <form action="/desk/config" class="cab-form">
          <textarea name="toml" class="code-ta" rows="32" spellcheck="false">{config_esc}</textarea>
          <button class="btn-primary">Проверить и сохранить</button>
          <output></output>
        </form>
      </div>
    </section>
  </div>
</div>"#
    );

    Ok(shell("Кабинет редакции", body))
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

/// Сохраняет magazine.toml после проверки; прежняя версия остаётся в var/backups.
pub(super) async fn save_config(Form(f): Form<ConfigForm>) -> Response {
    let saved = crate::parse(&f.toml).and_then(|_| {
        fs::create_dir_all("var/backups")?;
        fs::copy(
            "magazine.toml",
            format!(
                "var/backups/magazine-{}.toml",
                Local::now().format("%F-%H%M%S")
            ),
        )?;
        Ok(atomic::write(
            std::path::Path::new("magazine.toml"),
            f.toml.as_bytes(),
            Default::default(),
        )?)
    });
    match saved {
        Ok(()) => {
            crate::invalidate_config_cache();
            let _ = crate::config();
            info!("config", "magazine.toml сохранён из Кабинета");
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
