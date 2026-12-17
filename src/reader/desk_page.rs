//! Full-fledged «Кабинет редакции» (/desk) — Newsroom Admin Panel with visual ACP Agent
//! & Role Router configuration, live test-ping, style/few-shot editors, and DarkFactory monitor.

use super::*;
use crate::factory::router::{BackendSpec, RolePolicy, RolesConfig};
use std::process::Command as StdCommand;

fn detect_cli_tools() -> Vec<(&'static str, bool)> {
    ["elmee", "claude", "codex", "agy"]
        .into_iter()
        .map(|bin| {
            let ok = StdCommand::new("which")
                .arg(bin)
                .output()
                .is_ok_and(|o| o.status.success());
            (bin, ok)
        })
        .collect()
}

fn discover_elmee_models() -> Vec<String> {
    let bin = std::env::var("PORF_ELMEE").unwrap_or_else(|_| "elmee".into());
    let Ok(out) = StdCommand::new(bin).arg("--list-models").output() else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#') && l.contains('/'))
        .map(str::to_owned)
        .collect()
}

fn role_card(key: &str, title: &str, desc: &str, spec: &BackendSpec) -> String {
    let drv = spec.effective_driver();
    let args_str = if spec.args.is_empty() {
        if drv == "acp" {
            "--acp --no-session".to_owned()
        } else {
            String::new()
        }
    } else {
        spec.args.join(" ")
    };
    let cmd_val = if !spec.command.is_empty() {
        spec.command.as_str()
    } else {
        match drv {
            "agy" => "agy",
            "claude" => "claude",
            "codex_cli" => "codex",
            "acp" => "elmee",
            _ => "",
        }
    };
    let effort = if spec.effort.is_empty() {
        "low"
    } else {
        spec.effort.as_str()
    };
    let opt = |val: &str, label: &str, cur: &str| -> String {
        format!(
            r#"<option value="{val}"{}>{label}</option>"#,
            if cur == val { " selected" } else { "" }
        )
    };
    format!(
        r#"<div class="agent-card" data-role="{key}">
  <div class="agent-card-head">
    <div><h4>{title}</h4><p>{desc}</p></div>
    <button type="button" class="btn-sm btn-ping" data-ping="{key}">Проверить (Ping)</button>
  </div>
  <div class="agent-grid">
    <div><label>Драйвер</label><select name="{key}_driver">{}{}{}{}{}{}{}</select></div>
    <div><label>Модель</label><input name="{key}_model" list="known-models" value="{}" placeholder="default или имя модели"></div>
    <div><label>Reasoning effort</label><select name="{key}_effort">{}{}{}{}</select></div>
    <div><label>Команда (ACP / CLI)</label><input name="{key}_command" value="{}" placeholder="agy / claude / codex / elmee"></div>
    <div><label>Аргументы ACP</label><input name="{key}_args" value="{}" placeholder="acp --dangerously-skip-permissions"></div>
    <div><label>Base URL (OpenAI/MLX)</label><input name="{key}_base_url" value="{}" placeholder="http://127.0.0.1:1234/v1"></div>
  </div>
  <output class="ping-out" id="ping-{key}"></output>
</div>"#,
        opt("acp", "ACP v1 (stdio + MCP)", drv),
        opt("agy", "Antigravity CLI (agy -p)", drv),
        opt("claude", "Claude Code (claude -p)", drv),
        opt("codex_cli", "Codex CLI (codex exec)", drv),
        opt("openai", "OpenAI / LM Studio / MLX", drv),
        opt("codex", "Codex OAuth (прямой SSE)", drv),
        opt("elmee", "Elmee CLI (headless)", drv),
        esc(&spec.model),
        opt("low", "low", effort),
        opt("medium", "medium", effort),
        opt("high", "high", effort),
        opt("none", "none", effort),
        esc(cmd_val),
        esc(&args_str),
        esc(&spec.base_url),
    )
}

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

    let known_models = discover_elmee_models();
    let mut datalist = String::from(r#"<datalist id="known-models">"#);
    for m in &known_models {
        let _ = write!(datalist, r#"<option value="{}">"#, esc(m));
    }
    datalist.push_str("</datalist>");

    let cli_badges: String = detect_cli_tools()
        .into_iter()
        .map(|(name, ok)| {
            format!(
                r#"<span class="env-pill {}">{} {}</span>"#,
                if ok { "ok" } else { "off" },
                if ok { "●" } else { "○" },
                name
            )
        })
        .collect();

    let spec_for = |role: &str| -> BackendSpec {
        c.roles
            .chain_for(role, &c.model)
            .into_iter()
            .next()
            .unwrap_or(BackendSpec {
                driver: "acp".into(),
                model: c.model.clone(),
                ..Default::default()
            })
    };
    let fb_spec = c.roles.fallback.first().cloned().unwrap_or(BackendSpec {
        driver: "acp".into(),
        model: "codex/gpt-6.3-astra".into(),
        effort: "low".into(),
        ..Default::default()
    });

    let porfiry_md = fs::read_to_string(profile::get().voice_file)
        .unwrap_or_else(|_| include_str!("../../docs/porfiry.md").to_owned());
    let xakep_md = fs::read_to_string(profile::get().examples_file)
        .unwrap_or_else(|_| include_str!("../../docs/xakep_examples.md").to_owned());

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
    } else {
        format!("Токен включён ({})", c.server.bind)
    };

    let feeds_text = esc(&c.feeds.join("\n"));
    let pulse_feeds_text = esc(&c
        .pulse
        .as_ref()
        .map(|p| p.feeds.join("\n"))
        .unwrap_or_default());
    let repos_text = esc(&c
        .pulse
        .as_ref()
        .map(|p| p.repos.join("\n"))
        .unwrap_or_default());
    let authors_text = esc(&c
        .authors
        .iter()
        .map(|(k, v)| format!("{k} | {v}"))
        .collect::<Vec<_>>()
        .join("\n"));
    let topics_text = esc(&c
        .pulse
        .as_ref()
        .map(|p| {
            p.topics
                .iter()
                .map(|(k, v)| format!("{k}: {}", v.join(", ")))
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default());
    let hn_checked = if c.pulse.as_ref().is_some_and(|p| p.hn) {
        " checked"
    } else {
        ""
    };
    let lob_checked = if c.pulse.as_ref().is_some_and(|p| p.lobsters) {
        " checked"
    } else {
        ""
    };
    let papers_checked = if c.pulse.as_ref().is_some_and(|p| p.papers) {
        " checked"
    } else {
        ""
    };
    let active_summary = {
        let w = spec_for("writer");
        let cmd = if w.command.is_empty() {
            w.effective_driver()
        } else {
            w.command.as_str()
        };
        format!("{} · {} ({})", w.effective_driver(), cmd, w.model)
    };

    let ideas_html = ideas_panel()?;
    let models_cnt = known_models.len();
    let hour_str = format!("{:02}", c.hour);
    let daily_calls = c.daily_calls;
    let feeds_cnt = c.feeds.len();
    let authors_cnt = c.authors.len();
    let roles_html = [
        role_card(
            "reporter",
            "Корреспондент (reporter)",
            "ACP + MCP: поиск первоисточников, Source Vault, цитаты.",
            &spec_for("reporter"),
        ),
        role_card(
            "writer",
            "Автор лонгридов (writer)",
            "Статьи в стиле издания с врезками, кодом и таблицами.",
            &spec_for("writer"),
        ),
        role_card(
            "factchecker",
            "Фактчекер ОТК (factchecker)",
            "Кросс-модельная сверка фактов и цифр с Vault.",
            &spec_for("factchecker"),
        ),
        role_card(
            "editor",
            "Шеф-редактор (editor)",
            "Планёрка, Beat Sheet, обложка, заголовки и колонка.",
            &spec_for("editor"),
        ),
        role_card(
            "fast",
            "Быстрая рутина (fast / scout)",
            "Пульс, переводы, первичный отбор (идеально для MLX).",
            &spec_for("fast"),
        ),
        role_card(
            "fallback",
            "Резерв (fallback)",
            "Подхватывает при usage_limit_reached основного агента.",
            &fb_spec,
        ),
    ]
    .join("");
    let interests_esc = esc(&c.interests);
    let voice_esc = esc(&c.voice);
    let searches_esc = esc(&c.searches.join("\n"));
    let porfiry_esc = esc(&porfiry_md);
    let xakep_esc = esc(&xakep_md);

    let body = format!(
        r#"{datalist}
<div class="cabinet">
  <div class="cab-top">
    <div class="cab-top-left">
      <h1>Кабинет редакции</h1>
      <span class="cab-state-pill">{state_txt}</span>
    </div>
    <nav class="cab-tabs" role="tablist">
      <button class="cab-tab" data-cab="overview" aria-pressed="true">Цех и статус</button>
      <button class="cab-tab" data-cab="agents" aria-pressed="false">ACP-агенты</button>
      <button class="cab-tab" data-cab="editorial" aria-pressed="false">Стиль и источники</button>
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
          <button type="button" class="btn-ghost" data-control="clear-cooldowns">Сбросить cooldowns</button>
          <button type="button" class="btn-ghost" data-control="backup">Бэкап</button>
        </div>
      </div>
      <output id="signal" class="cab-signal"></output>

      <div class="cab-two-col">
        <div class="cab-card">
          <div class="cab-card-head"><h3>Заказать спецразбор (DarkFactory)</h3><small>ACP + MCP → Beat Sheet → черновик → ОТК</small></div>
          <form id="investigate" action="/investigate" class="cab-form">
            <label>Тема или вопрос</label>
            <input required name="topic" placeholder="Например: Как устроен ACP v1 и почему он меняет харнессы" maxlength="300">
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
              <dt>Фабрика</dt><dd>{graph_info}</dd>
              <dt>Доступ</dt><dd>{auth_status}</dd>
              <dt>Telegram</dt><dd>{tg_status}</dd>
              <dt>Фиды</dt><dd><a href="/feed.xml">RSS ↗</a> · <a href="/podcast.xml">Подкаст ↗</a></dd>
            </dl>
          </div>
        </div>
      </div>
      {ideas_html}
    </section>

    <section class="cab-pane" data-pane="agents" hidden>
      <div class="cab-card cab-env-card">
        <div class="cab-card-head">
          <div>
            <h3>Быстрый пресет для всех ролей сразу</h3>
            <small>Сейчас активно: <b>{active_summary}</b> · моделей Elmee: <b>{models_cnt}</b> · сохраняется в <code>var/roles.json</code></small>
          </div>
          <div class="env-row">{cli_badges}</div>
        </div>
        <div class="preset-grid">
          <button type="button" class="preset-btn" data-preset="agy-acp"><b>⚡ Antigravity (agy acp)</b><span>ACP v1 + MCP поверх agy</span></button>
          <button type="button" class="preset-btn" data-preset="agy-cli"><b>Antigravity CLI (agy -p)</b><span>Прямой headless-вызов agy</span></button>
          <button type="button" class="preset-btn" data-preset="claude"><b>Claude Code (claude -p)</b><span>Opus/Sonnet/Haiku через CLI</span></button>
          <button type="button" class="preset-btn" data-preset="codex"><b>Codex CLI (codex exec)</b><span>Неинтерактивный Codex CLI</span></button>
          <button type="button" class="preset-btn" data-preset="elmee"><b>Elmee ACP</b><span>Sol + Astra + Terra через elmee</span></button>
          <button type="button" class="preset-btn" data-preset="local"><b>Локальный MLX / LM Studio</b><span>Бесплатно · 127.0.0.1:1234</span></button>
        </div>
        <output id="preset-out" class="preset-out"></output>
      </div>
      <form id="agents-form" action="/desk/agents" class="agents-form">
        <div class="roles-grid">{roles_html}</div>
        <div class="agents-save-bar">
          <button type="submit" class="btn-primary">Сохранить ручные правки ролей</button>
          <output id="agents-out"></output>
        </div>
      </form>
    </section>

    <section class="cab-pane" data-pane="editorial" hidden>
      <div class="cab-two-col">
        <div class="cab-card">
          <div class="cab-card-head">
            <h3>Источники ({feeds_cnt} RSS · {authors_cnt} эссеистов)</h3>
            <div class="cab-actions">
              <button type="button" class="btn-sm" data-post="/pulse/refresh">↻ Пульс</button>
              <button type="button" class="btn-sm" data-post="/refresh-essays">↻ Эссе</button>
            </div>
          </div>
          <form id="sources-form" action="/desk/sources" class="cab-form">
            <div class="check-row">
              <label class="chk"><input type="checkbox" name="hn" value="1"{hn_checked}> Hacker News</label>
              <label class="chk"><input type="checkbox" name="lobsters" value="1"{lob_checked}> Lobste.rs</label>
              <label class="chk"><input type="checkbox" name="papers" value="1"{papers_checked}> arXiv / HF Papers</label>
            </div>
            <label>RSS-ленты Пульса (URL по одному на строку)</label>
            <textarea name="pulse_feeds" class="code-ta" rows="4">{pulse_feeds_text}</textarea>
            <label>GitHub-релизы (owner/repo, по одному на строку)</label>
            <textarea name="repos" class="code-ta" rows="4">{repos_text}</textarea>
            <label>RSS-ленты еженедельного выпуска (URL по одному на строку)</label>
            <textarea name="feeds" class="code-ta" rows="3">{feeds_text}</textarea>
            <label>Эссеисты (Имя | URL, по одному на строку)</label>
            <textarea name="authors" class="code-ta" rows="5">{authors_text}</textarea>
            <label>Темы радара (Название: слово1, слово2, ...)</label>
            <textarea name="topics" class="code-ta" rows="4">{topics_text}</textarea>
            <button type="submit" class="btn-primary">Сохранить источники</button>
            <output id="sources-out"></output>
          </form>
        </div>

        <div class="cab-stack">
          <div class="cab-card">
            <h3>Интересы и авторский голос</h3>
            <form id="settings" action="/settings" class="cab-form">
              <label for="topics">Редакционные интересы</label>
              <textarea required maxlength="3000" rows="4" name="interests" id="topics">{interests_esc}</textarea>
              <label for="voice">Авторский голос</label>
              <textarea required maxlength="3000" rows="4" name="voice" id="voice">{voice_esc}</textarea>
              <label for="queries">Запросы к OpenAlex (по одному на строку)</label>
              <textarea name="searches" id="queries" rows="3" maxlength="800">{searches_esc}</textarea>
              <button class="btn-primary">Сохранить настройки</button>
              <output></output>
            </form>
          </div>
          <div class="cab-card">
            <h3>Петля вкуса читателя (динамический few-shot)</h3>
            <div id="feedback-list">{fb_html}</div>
          </div>
        </div>
      </div>

      <details class="cab-card cab-details">
        <summary><b>Голос издания</b> · памятка и эталонные примеры из профиля</summary>
        <form id="style-files-form" action="/desk/style-files" class="cab-form">
          <label>Памятка голоса</label>
          <textarea name="porfiry" class="code-ta" rows="8">{porfiry_esc}</textarea>
          <label>Эталонные примеры</label>
          <textarea name="examples" class="code-ta" rows="10">{xakep_esc}</textarea>
          <button class="btn-primary">Сохранить файлы стиля</button>
          <output id="style-files-out"></output>
        </form>
      </details>
    </section>
    <section class="cab-pane" data-pane="config" hidden>
      <div class="cab-card">
        <div class="cab-card-head"><h3>magazine.toml</h3><small>Профиль издания, рубрики и их правила, темы, расписание, Пульс, разведка, роли моделей, сервер</small></div>
        <p class="mono-sm">Файл проверяется перед сохранением, прежняя версия уходит в var/backups. Формы на соседних вкладках сохраняют свои значения отдельно (var/preferences.json, var/roles.json, var/sources.json) и перекрывают этот файл.</p>
        <form action="/desk/config" class="cab-form">
          <textarea name="toml" class="code-ta" rows="32" spellcheck="false">{config_esc}</textarea>
          <button class="btn-primary">Проверить и сохранить</button>
          <output></output>
        </form>
      </div>
    </section>
  </div>
</div>"#,
        config_esc = esc(&fs::read_to_string("magazine.toml").unwrap_or_default())
    );

    Ok(shell("Кабинет редакции", body))
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct AgentsForm {
    reporter_driver: String,
    reporter_model: String,
    reporter_effort: String,
    reporter_command: String,
    reporter_args: String,
    reporter_base_url: String,
    writer_driver: String,
    writer_model: String,
    writer_effort: String,
    writer_command: String,
    writer_args: String,
    writer_base_url: String,
    factchecker_driver: String,
    factchecker_model: String,
    factchecker_effort: String,
    factchecker_command: String,
    factchecker_args: String,
    factchecker_base_url: String,
    editor_driver: String,
    editor_model: String,
    editor_effort: String,
    editor_command: String,
    editor_args: String,
    editor_base_url: String,
    fast_driver: String,
    fast_model: String,
    fast_effort: String,
    fast_command: String,
    fast_args: String,
    fast_base_url: String,
    fallback_driver: String,
    fallback_model: String,
    fallback_effort: String,
    fallback_command: String,
    fallback_args: String,
    fallback_base_url: String,
}

fn build_spec(
    driver: String,
    model: String,
    effort: String,
    command: String,
    args: String,
    base_url: String,
) -> Option<BackendSpec> {
    let drv = driver.trim().to_owned();
    let mut model = model.trim().to_owned();
    if model.is_empty() {
        if matches!(drv.as_str(), "acp" | "agy" | "claude" | "codex_cli") {
            model = "default".into();
        } else {
            return None;
        }
    }
    Some(BackendSpec {
        driver: drv,
        model,
        command: command.trim().to_owned(),
        args: args.split_whitespace().map(str::to_owned).collect(),
        base_url: base_url.trim().to_owned(),
        api_key_env: String::new(),
        effort: effort.trim().to_owned(),
    })
}

pub(super) async fn save_agents(Form(f): Form<AgentsForm>) -> Response {
    let to_pol = |spec: Option<BackendSpec>| spec.map(|s| RolePolicy { chain: vec![s] });
    let roles = RolesConfig {
        scout: None,
        reporter: to_pol(build_spec(
            f.reporter_driver,
            f.reporter_model,
            f.reporter_effort,
            f.reporter_command,
            f.reporter_args,
            f.reporter_base_url,
        )),
        writer: to_pol(build_spec(
            f.writer_driver,
            f.writer_model,
            f.writer_effort,
            f.writer_command,
            f.writer_args,
            f.writer_base_url,
        )),
        factchecker: to_pol(build_spec(
            f.factchecker_driver,
            f.factchecker_model,
            f.factchecker_effort,
            f.factchecker_command,
            f.factchecker_args,
            f.factchecker_base_url,
        )),
        editor: to_pol(build_spec(
            f.editor_driver,
            f.editor_model,
            f.editor_effort,
            f.editor_command,
            f.editor_args,
            f.editor_base_url,
        )),
        fast: to_pol(build_spec(
            f.fast_driver,
            f.fast_model,
            f.fast_effort,
            f.fast_command,
            f.fast_args,
            f.fast_base_url,
        )),
        fallback: build_spec(
            f.fallback_driver,
            f.fallback_model,
            f.fallback_effort,
            f.fallback_command,
            f.fallback_args,
            f.fallback_base_url,
        )
        .into_iter()
        .collect(),
    };
    match atomic::write_json(std::path::Path::new("var/roles.json"), &roles) {
        Ok(()) => {
            factory::router::clear_cooldowns();
            "Конфигурация ACP-агентов сохранена в var/roles.json (cooldowns сброшены)"
                .into_response()
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct PingForm {
    driver: String,
    model: String,
    effort: String,
    command: String,
    args: String,
    base_url: String,
}

pub(super) async fn ping_agent(Form(f): Form<PingForm>) -> Response {
    let Ok(c) = config() else {
        return (StatusCode::INTERNAL_SERVER_ERROR, "Ошибка конфигурации").into_response();
    };
    let Some(spec) = build_spec(f.driver, f.model, f.effort, f.command, f.args, f.base_url) else {
        return (StatusCode::BAD_REQUEST, "Укажите имя модели").into_response();
    };
    match factory::router::ping_backend(&c, &spec).await {
        Ok((ms, reply)) => format!("OK · {ms} мс · ответ: {}", cut(&reply, 80)).into_response(),
        Err(e) => (StatusCode::BAD_GATEWAY, format!("Ошибка: {e}")).into_response(),
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct StyleFilesForm {
    porfiry: String,
    examples: String,
}

pub(super) async fn save_style_files(Form(f): Form<StyleFilesForm>) -> Response {
    if f.porfiry.trim().is_empty() || f.examples.trim().is_empty() {
        return (StatusCode::BAD_REQUEST, "Файлы стиля не могут быть пустыми").into_response();
    }
    let p = profile::get();
    for (file, text) in [(&p.voice_file, &f.porfiry), (&p.examples_file, &f.examples)] {
        if let Err(e) = atomic::write(
            std::path::Path::new(file),
            text.as_bytes(),
            Default::default(),
        ) {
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

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct SourcesForm {
    hn: String,
    lobsters: String,
    papers: String,
    feeds: String,
    pulse_feeds: String,
    repos: String,
    authors: String,
    topics: String,
}

pub(super) async fn save_sources(Form(f): Form<SourcesForm>) -> Response {
    let lines = |raw: &str| -> Vec<String> {
        raw.lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .map(str::to_owned)
            .collect()
    };
    let feeds = lines(&f.feeds);
    let pulse_feeds = lines(&f.pulse_feeds);
    let repos = lines(&f.repos);
    let mut authors = std::collections::BTreeMap::new();
    for line in lines(&f.authors) {
        if let Some((name, url)) = line.split_once('|') {
            let n = name.trim();
            let u = url.trim();
            if !n.is_empty() && u.starts_with("http") {
                authors.insert(n.to_owned(), u.to_owned());
            }
        }
    }
    let mut topics = std::collections::BTreeMap::new();
    for line in lines(&f.topics) {
        if let Some((name, rest)) = line.split_once(':') {
            let n = name.trim();
            let kws: Vec<String> = rest
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect();
            if !n.is_empty() && !kws.is_empty() {
                topics.insert(n.to_owned(), kws);
            }
        }
    }
    let ov = crate::SourcesOverride {
        feeds: feeds.clone(),
        pulse_feeds: pulse_feeds.clone(),
        repos: repos.clone(),
        authors: authors.clone(),
        topics: topics.clone(),
        hn: !f.hn.is_empty(),
        lobsters: !f.lobsters.is_empty(),
        papers: !f.papers.is_empty(),
    };
    match atomic::write_json(std::path::Path::new("var/sources.json"), &ov) {
        Ok(()) => format!(
            "Источники сохранены: {} RSS Пульса, {} GitHub-репо, {} RSS выпуска, {} эссеистов, {} тем",
            pulse_feeds.len(),
            repos.len(),
            feeds.len(),
            authors.len(),
            topics.len()
        )
        .into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}
