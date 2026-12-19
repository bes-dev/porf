//! Административные панели взрослой AI-CMS (P1 + P2):
//! - Курируемая главная и Breaking Banner (`/desk/frontpage`)
//! - Таксономия: теги, серии/спецпроекты, авторы (`/desk/taxonomy`)
//! - Ролевой доступ (RBAC API-токены) и журнал аудита (`/desk/access`)
//! - Рассылки, сегменты подписчиков и предпросмотр дайджеста (`/desk/newsletters`)

use super::*;

pub(super) fn cms_nav_bar(active: &str) -> String {
    let section = match active {
        "/desk" => "/desk",
        "/desk/pitches" => "/desk/pitches",
        "/desk/content" | "/desk/frontpage" | "/desk/media" | "/desk/pages" => "/desk/content",
        _ => "/desk/settings",
    };
    let links = [
        ("/desk", "Пульт"),
        ("/desk/pitches", "Планёрка"),
        ("/desk/content", "Материалы"),
        ("/desk/settings", "Настройки"),
    ];
    let items: String = links
        .iter()
        .map(|(href, label)| {
            let cls = if *href == section {
                "cab-jump is-active"
            } else {
                "cab-jump"
            };
            format!(r#"<a class="{cls}" href="{href}">{label}</a>"#)
        })
        .collect();
    format!(r#"<nav class="mc-head-actions cms-subnav" aria-label="Разделы кабинета">{items}</nav>"#)
}

// =============================== /desk/content (Unified Content Hub) ===============================

pub(super) fn content_page() -> Result<Html<String>> {
    let d = db()?;
    let fp = cms::get_frontpage_config().unwrap_or_default();
    let mut st = d.prepare(
        "SELECT id, slug, section, title, status, format, significance, hero_media, updated_ts
         FROM articles
         ORDER BY CASE status WHEN 'review' THEN 0 WHEN 'draft' THEN 1 WHEN 'scheduled' THEN 2 WHEN 'published' THEN 3 ELSE 4 END, updated_ts DESC
         LIMIT 80",
    )?;
    struct ContentRow {
        id: String,
        slug: String,
        section: String,
        title: String,
        status: String,
        format: String,
        sig: f64,
        hero_media: String,
        updated_ts: i64,
    }
    let rows_data: Vec<ContentRow> = st
        .query_map([], |r| {
            Ok(ContentRow {
                id: r.get(0)?,
                slug: r.get(1)?,
                section: r.get(2)?,
                title: r.get(3)?,
                status: r.get(4)?,
                format: r.get(5)?,
                sig: r.get(6)?,
                hero_media: r.get(7)?,
                updated_ts: r.get(8)?,
            })
        })?
        .flatten()
        .collect();

    let mut rows = String::new();
    for row in &rows_data {
        let ContentRow {
            id,
            slug,
            section,
            title,
            status,
            format,
            sig,
            hero_media,
            updated_ts,
        } = row;
        let st_badge = match status.as_str() {
            "published" => r#"<span class="fmt-pill fmt-living">На сайте</span>"#,
            "review" => r#"<span class="fmt-pill fmt-deep">На ревью</span>"#,
            "scheduled" => r#"<span class="fmt-pill fmt-signal">Отложен</span>"#,
            "archived" => r#"<span class="fmt-pill">Архив</span>"#,
            _ => r#"<span class="fmt-pill">Черновик</span>"#,
        };
        let is_hero = if fp.hero_article_id == *id {
            r#" <span class="fmt-pill fmt-signal">Главный</span>"#
        } else {
            ""
        };
        let thumb = if hero_media.trim().is_empty() {
            r#"<span class="muted-sm">—</span>"#.to_owned()
        } else {
            let src = if hero_media.starts_with('/') || hero_media.starts_with("http") {
                hero_media.clone()
            } else {
                format!("/media/{hero_media}")
            };
            format!(
                r#"<img src="{}" alt="" style="width:56px;height:36px;object-fit:cover;border-radius:3px;border:1px solid var(--line)">"#,
                esc(&src)
            )
        };
        let fmt_lbl = cms::format_label_ru(format);
        let norm_sig = cms::normalize_significance(*sig);
        let sig_txt = if norm_sig > 0.0 {
            format!("M {norm_sig:.1}")
        } else {
            "—".into()
        };
        let when = if *updated_ts > 0 {
            pulse::datetime(*updated_ts)
        } else {
            "—".into()
        };
        let view_href = if !slug.is_empty() {
            format!("/a/{slug}")
        } else {
            format!("/read/{id}")
        };
        let pub_btn = if status != "published" {
            format!(
                r#"<form method="post" action="/desk/approve/{id}" style="display:inline;margin:0"><button class="btn-sm btn-primary">Опубликовать</button></form> "#,
                id = esc(id)
            )
        } else {
            String::new()
        };
        let _ = write!(
            rows,
            r#"<tr>
  <td>{thumb}</td>
  <td>{st_badge}{is_hero}</td>
  <td><a href="/desk/edit/{id}"><b>{}</b></a><br><span class="muted-sm">{} · {fmt_lbl} · {sig_txt} · {when}</span></td>
  <td class="jn-acts">{pub_btn}<a class="btn-sm" href="/desk/edit/{id}">Редактор</a> <a class="btn-sm" href="{view}" target="_blank">Открыть ↗</a></td>
</tr>"#,
            esc(title),
            esc(section),
            id = esc(id),
            view = esc(&view_href),
        );
    }
    if rows.is_empty() {
        rows = r#"<tr><td colspan="4" class="muted-sm">Материалов пока нет. Перейдите в «Планёрку», чтобы выбрать первые темы.</td></tr>"#.to_owned();
    }

    let digests = cms::list_digests(5).unwrap_or_default();
    let dig_info = if let Some(d) = digests.first() {
        format!(
            r#"Последний брифинг: <a href="/digest/{}" target="_blank">{}</a> ({})"#,
            esc(&d.slug),
            esc(&d.title),
            i18n::plural(d.article_ids.len(), ["сюжет", "сюжета", "сюжетов"])
        )
    } else {
        "Утренний брифинг ещё не собирался.".into()
    };

    let nav = cms_nav_bar("/desk/content");
    let body = format!(
        r#"<div class="mc-page">
  <header class="mc-head">
    <div><span class="mc-kicker">МАТЕРИАЛЫ И ВИТРИНА</span><h1>Материалы ({})</h1></div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">
      <button type="button" class="btn-primary" id="mc-build-btn">Собрать брифинг</button>
      <a class="btn-sm" href="/desk/frontpage">Витрина главной</a>
      <a class="btn-sm" href="/desk/media">Медиатека</a>
      <a class="btn-sm" href="/desk/pages">Страницы</a>
    </div>
  </header>
  {nav}
  <output id="signal" class="mc-toast" role="status"></output>
  <p class="muted-sm" style="margin:6px 0 12px">{dig_info}</p>
  <section class="cab-card">
    <div class="jn-scroll"><table class="jn-table"><thead><tr><th>Обложка</th><th>Статус</th><th>Материал</th><th>Действия</th></tr></thead><tbody>{rows}</tbody></table></div>
  </section>
</div>"#,
        rows_data.len()
    );
    Ok(shell("Материалы", body))
}

// =============================== /desk/settings (Unified Settings & Tools) ===============================

pub(super) fn settings_page() -> Result<Html<String>> {
    let c = config()?;
    let (voice_md, examples_md) = voice::style_files();
    let voice_esc = esc(&voice_md);
    let examples_esc = esc(&examples_md);
    let config_esc = esc(&fs::read_to_string("magazine.toml").unwrap_or_default());

    let taste_diffs = cms::list_taste_diffs(12).unwrap_or_default();
    let feedback_rows = memory::list_feedback(20).unwrap_or_default();
    let mut fb_html = String::new();
    for td in &taste_diffs {
        let text = if !td.extracted_rule.trim().is_empty() {
            td.extracted_rule.clone()
        } else {
            format!("Правка сюжета {} ({})", td.story_id, pulse::datetime(td.created_at))
        };
        let _ = write!(
            fb_html,
            r#"<div class="fb-row"><div><span class="fb-tag">Правило вкуса</span><p>{}</p></div></div>"#,
            esc(&text),
        );
    }
    for item in feedback_rows {
        let badge = if item.kind == "exemplar" { "Эталон" } else { "Урок" };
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
    if fb_html.is_empty() {
        fb_html = r#"<p class="muted-sm">Пока пусто. Отклоняйте ненужные питчи в «Планёрке» с причиной — правила вкуса накопятся здесь автоматически.</p>"#.to_owned();
    }

    let seismo_status = match c.pulse.as_ref().map(|p| p.seismograph_url.trim()) {
        Some(u) if !u.is_empty() => format!("Подключён ({u})"),
        _ => "Не задан".into(),
    };
    let sub_cnt = delivery::subscriber_count();
    let nav = cms_nav_bar("/desk/settings");
    let body = format!(
        r#"<div class="mc-page">
  <header class="mc-head">
    <div><span class="mc-kicker">НАСТРОЙКИ И ИНСТРУМЕНТЫ</span><h1>Настройки издания</h1></div>
    <div style="display:flex;gap:8px;flex-wrap:wrap">
      <button type="button" class="btn-sm" data-control="backup">Сделать бэкап БД</button>
    </div>
  </header>
  {nav}
  <output id="signal" class="mc-toast" role="status"></output>

  <section class="cab-card">
    <h3 style="margin-top:0">Инструменты редакции и интеграции</h3>
    <div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:10px;margin-top:10px">
      <a class="cab-card" href="/desk/radar" style="padding:12px;text-decoration:none;display:block"><b>Радар источников ↗</b><br><span class="muted-sm">Сырой поток Seismograph</span></a>
      <a class="cab-card" href="/desk/taxonomy" style="padding:12px;text-decoration:none;display:block"><b>Таксономия ↗</b><br><span class="muted-sm">Авторы, серии, теги</span></a>
      <a class="cab-card" href="/desk/newsletters" style="padding:12px;text-decoration:none;display:block"><b>Рассылки ↗</b><br><span class="muted-sm">Подписчиков: {sub_cnt}</span></a>
      <a class="cab-card" href="/desk/webhooks" style="padding:12px;text-decoration:none;display:block"><b>Вебхуки ↗</b><br><span class="muted-sm">Связь с Millwright</span></a>
      <a class="cab-card" href="/desk/access" style="padding:12px;text-decoration:none;display:block"><b>Доступ и аудит ↗</b><br><span class="muted-sm">API-токены и журнал</span></a>
      <a class="cab-card" href="/desk/redirects" style="padding:12px;text-decoration:none;display:block"><b>Редиректы ↗</b><br><span class="muted-sm">301/302 правила</span></a>
      <a class="cab-card" href="/journal" style="padding:12px;text-decoration:none;display:block"><b>Логи и метрики ↗</b><br><span class="muted-sm">Системный журнал</span></a>
    </div>
  </section>

  <div class="cab-two-col" style="margin-top:16px">
    <section class="cab-card">
      <div class="cab-card-head"><h3>Голос редакции</h3><small>Передаётся агентам через MCP</small></div>
      <form id="style-files-form" action="/desk/style-files" class="cab-form">
        <label>Памятка стиля (docs/voice.md)</label>
        <textarea name="voice" class="code-ta" rows="9">{voice_esc}</textarea>
        <label>Эталонные примеры (docs/examples.md)</label>
        <textarea name="examples" class="code-ta" rows="9">{examples_esc}</textarea>
        <button class="btn-primary">Сохранить стиль</button>
        <output id="style-files-out"></output>
      </form>
    </section>

    <section class="cab-card">
      <div class="cab-card-head"><h3>Память вкуса редакции</h3></div>
      <div id="feedback-list">{fb_html}</div>
    </section>
  </div>

  <details class="cab-card" style="margin-top:16px">
    <summary style="cursor:pointer;font-weight:600">Конфигурация magazine.toml (продвинутое)</summary>
    <p class="mono-sm" style="margin-top:8px">Проверяется перед сохранением; резервная копия пишется в var/backups.</p>
    <form action="/desk/config" class="cab-form">
      <textarea name="toml" class="code-ta" rows="24" spellcheck="false">{config_esc}</textarea>
      <button class="btn-primary">Проверить и сохранить</button>
      <output></output>
    </form>
  </details>

  <details class="cab-card" style="margin-top:12px">
    <summary style="cursor:pointer;font-weight:600">API, MCP и внешние шлюзы</summary>
    <dl class="sys-dl" style="margin-top:10px">
      <dt>Publishing MCP</dt><dd><code>POST /mcp/publish</code> (47 инструментов, RBAC + Epistemic Gatekeeper + Радар)</dd>
      <dt>Reader MCP</dt><dd><code>POST /mcp/read</code> (5 read-only инструментов для внешних ИИ)</dd>
      <dt>Seismograph</dt><dd>{seismo_status}</dd>
      <dt>OpenAPI и индексы</dt><dd><a href="/api/v1/openapi.json">OpenAPI ↗</a> · <a href="/llms.txt">llms.txt ↗</a> · <a href="/feed.xml">RSS ↗</a> · <a href="/sitemap.xml">Sitemap ↗</a></dd>
    </dl>
  </details>
</div>"#
    );
    Ok(shell("Настройки", body))
}

// =============================== /desk/frontpage ===============================

pub(super) fn frontpage_page() -> Result<Html<String>> {
    let fp = cms::get_frontpage_config()?;
    let issues = archive()?;
    let series = cms::list_series()?;
    let mut art_opts = String::from(
        r#"<option value="">Автоматически (главный материал полосы)</option>"#,
    );
    for (_, iss) in issues.iter().take(15) {
        for a in &iss.articles {
            let sel = if a.id == fp.hero_article_id {
                " selected"
            } else {
                ""
            };
            let st_tag = if a.is_public() {
                ""
            } else {
                " [черновик]"
            };
            let _ = write!(
                art_opts,
                r#"<option value="{}"{sel}>{} · {} — {}{st_tag}</option>"#,
                esc(&a.id),
                esc(&iss.date),
                esc(&a.section),
                esc(&cut(&a.story.title, 70))
            );
        }
    }
    let mut ser_opts =
        String::from(r#"<option value="">По умолчанию (по числу материалов)</option>"#);
    for s in &series {
        let sel = if s.slug == fp.featured_series {
            " selected"
        } else {
            ""
        };
        let _ = write!(
            ser_opts,
            r#"<option value="{}"{sel}>{} ({})</option>"#,
            esc(&s.slug),
            esc(&s.title),
            s.count
        );
    }
    let checked = if fp.breaking_active { " checked" } else { "" };
    let nav = cms_nav_bar("/desk/frontpage");
    let body = format!(
        r###"<div class="cabinet">
  <header class="mc-head">
    <div class="mc-head-left"><h1>Курирование главной</h1><span class="mc-badge is-muted">Frontpage &amp; Breaking</span></div>
    {nav}
  </header>
  <section class="cab-card">
    <h3>Обложка и плашка «Срочно»</h3>
    <form method="post" action="/desk/frontpage/save" class="cab-form">
      <label>Закреплённый главный материал (Hero Lead)</label>
      <select name="hero_article_id">{art_opts}</select>
      <label>Приоритетная серия (Спецпроект в шапке)</label>
      <select name="featured_series">{ser_opts}</select>
      <label style="display:flex;align-items:center;gap:8px;margin-top:8px">
        <input type="checkbox" name="breaking_active" value="1"{checked} style="width:auto">
        Показать плашку «СРОЧНО» на главной
      </label>
      <label>Текст плашки «СРОЧНО»</label>
      <input name="breaking_text" maxlength="240" value="{bt}" placeholder="Например: Экстренный разбор уязвимости или важный сигнал Seismograph">
      <label>Ссылка плашки (например /a/slug или /pulse)</label>
      <input name="breaking_url" maxlength="240" value="{bu}" placeholder="/pulse">
      <div class="cab-actions" style="margin-top:8px">
        <button class="btn-primary">Сохранить настройки главной</button>
        <a class="cab-jump" href="/" target="_blank">Открыть главную ↗</a>
      </div>
    </form>
  </section>
</div>"###,
        bt = esc(&fp.breaking_text),
        bu = esc(&fp.breaking_url),
    );
    Ok(shell("Курирование главной", body))
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct FrontpageForm {
    hero_article_id: String,
    breaking_text: String,
    breaking_url: String,
    breaking_active: String,
    featured_series: String,
}

pub(super) async fn frontpage_save(Form(f): Form<FrontpageForm>) -> Response {
    let cfg = cms::FrontpageConfig {
        hero_article_id: f.hero_article_id,
        breaking_text: f.breaking_text,
        breaking_url: f.breaking_url,
        breaking_active: !f.breaking_active.is_empty(),
        featured_series: f.featured_series,
        updated_at: Local::now().timestamp(),
    };
    match cms::save_frontpage_config(&cfg) {
        Ok(()) => axum::response::Redirect::to("/desk/frontpage").into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    }
}

// =============================== /desk/taxonomy ===============================

pub(super) fn taxonomy_page() -> Result<Html<String>> {
    let tags = cms::list_tags_with_counts()?;
    let series = cms::list_series()?;
    let authors = cms::list_authors()?;
    let mut tag_rows = String::new();
    for t in &tags {
        let _ = write!(
            tag_rows,
            r#"<tr><td><a href="/tag/{s}" target="_blank">#{n}</a></td><td><code>{s}</code></td><td>{c}</td><td>{d}</td><td><form method="post" action="/desk/taxonomy/tag/{s}/delete"><button class="btn-sm">Удалить</button></form></td></tr>"#,
            s = esc(&t.slug),
            n = esc(&t.name),
            c = t.count,
            d = esc(&t.description),
        );
    }
    let mut ser_rows = String::new();
    for s in &series {
        let _ = write!(
            ser_rows,
            r#"<tr><td><a href="/series/{sl}" target="_blank">{t}</a></td><td><code>{sl}</code></td><td>{c}</td><td>{d}</td><td><form method="post" action="/desk/taxonomy/series/{sl}/delete"><button class="btn-sm">Удалить</button></form></td></tr>"#,
            sl = esc(&s.slug),
            t = esc(&s.title),
            c = s.count,
            d = esc(&cut(&s.description, 90)),
        );
    }
    let mut au_rows = String::new();
    for a in &authors {
        let kind = if a.is_ai { "AI" } else { "Человек" };
        let _ = write!(
            au_rows,
            r#"<tr><td><a href="/author/{sl}" target="_blank">{n}</a></td><td>{r}</td><td>{kind}</td><td>{c}</td><td><form method="post" action="/desk/taxonomy/author/{sl}/delete"><button class="btn-sm">Удалить</button></form></td></tr>"#,
            sl = esc(&a.slug),
            n = esc(&a.name),
            r = esc(&a.role),
            c = a.count,
        );
    }
    let nav = cms_nav_bar("/desk/taxonomy");
    let body = format!(
        r###"<div class="cabinet">
  <header class="mc-head">
    <div class="mc-head-left"><h1>Таксономия и авторы</h1><span class="mc-badge is-muted">{} тег. · {} сер. · {} авт.</span></div>
    {nav}
  </header>
  <section class="cab-card">
    <h3>Теги</h3>
    <form method="post" action="/desk/taxonomy/tag/save" class="cab-form" style="display:grid;grid-template-columns:1fr 2fr auto;gap:8px;align-items:end">
      <div><label>Название</label><input name="name" required placeholder="AI Agents"></div>
      <div><label>Описание (SEO)</label><input name="description" placeholder="Агентные системы, MCP и оркестрация"></div>
      <button class="btn-primary">Добавить тег</button>
    </form>
    <div class="jn-scroll" style="margin-top:10px"><table class="jn-table"><thead><tr><th>Тег</th><th>Слаг</th><th>Статей</th><th>Описание</th><th></th></tr></thead><tbody>{tag_rows}</tbody></table></div>
  </section>
  <section class="cab-card">
    <h3>Серии и спецпроекты</h3>
    <form method="post" action="/desk/taxonomy/series/save" class="cab-form">
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px">
        <div><label>Название серии</label><input name="title" required placeholder="Анатомия автономных фабрик"></div>
        <div><label>Слаг (необязательно)</label><input name="slug" placeholder="dark-factories"></div>
      </div>
      <label>Описание спецпроекта</label>
      <input name="description" placeholder="Цикл расследований о графовых фабриках и проверке фактов">
      <label>ID обложки из Медиатеки (необязательно)</label>
      <input name="cover_media_id" placeholder="ID медиафайла">
      <button class="btn-primary" style="margin-top:8px">Сохранить серию</button>
    </form>
    <div class="jn-scroll" style="margin-top:10px"><table class="jn-table"><thead><tr><th>Серия</th><th>Слаг</th><th>Статей</th><th>Описание</th><th></th></tr></thead><tbody>{ser_rows}</tbody></table></div>
  </section>
  <section class="cab-card">
    <h3>Авторы и редакционные персоны</h3>
    <form method="post" action="/desk/taxonomy/author/save" class="cab-form">
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px">
        <div><label>Имя</label><input name="name" required placeholder="Отдел расследований PORF"></div>
        <div><label>Должность / специализация</label><input name="role" placeholder="Корреспондент · Безопасность и инфраструктура"></div>
      </div>
      <label>Биография</label>
      <textarea name="bio" rows="2" placeholder="Специализируется на первоисточниках, CVE и распределённых системах."></textarea>
      <label style="display:flex;align-items:center;gap:8px"><input type="checkbox" name="is_ai" value="1" checked style="width:auto"> AI-редакция (прозрачная маркировка на странице автора)</label>
      <button class="btn-primary" style="margin-top:8px">Сохранить автора</button>
    </form>
    <div class="jn-scroll" style="margin-top:10px"><table class="jn-table"><thead><tr><th>Автор</th><th>Роль</th><th>Тип</th><th>Статей</th><th></th></tr></thead><tbody>{au_rows}</tbody></table></div>
  </section>
</div>"###,
        tags.len(),
        series.len(),
        authors.len(),
    );
    Ok(shell("Таксономия и авторы", body))
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct TagForm {
    name: String,
    description: String,
}
pub(super) async fn tag_save(Form(f): Form<TagForm>) -> Response {
    match cms::upsert_tag(&f.name, &f.description) {
        Ok(_) => axum::response::Redirect::to("/desk/taxonomy").into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    }
}
pub(super) async fn tag_delete(Route(slug): Route<String>) -> Response {
    let _ = cms::delete_tag(&slug);
    axum::response::Redirect::to("/desk/taxonomy").into_response()
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct SeriesForm {
    slug: String,
    title: String,
    description: String,
    cover_media_id: String,
}
pub(super) async fn series_save(Form(f): Form<SeriesForm>) -> Response {
    match cms::upsert_series(&f.slug, &f.title, &f.description, &f.cover_media_id) {
        Ok(_) => axum::response::Redirect::to("/desk/taxonomy").into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    }
}
pub(super) async fn series_delete(Route(slug): Route<String>) -> Response {
    let _ = cms::delete_series(&slug);
    axum::response::Redirect::to("/desk/taxonomy").into_response()
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct AuthorForm {
    slug: String,
    name: String,
    role: String,
    bio: String,
    avatar_url: String,
    is_ai: String,
}
pub(super) async fn author_save(Form(f): Form<AuthorForm>) -> Response {
    match cms::upsert_author(
        &f.slug,
        &f.name,
        &f.role,
        &f.bio,
        &f.avatar_url,
        !f.is_ai.is_empty(),
    ) {
        Ok(_) => axum::response::Redirect::to("/desk/taxonomy").into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    }
}
pub(super) async fn author_delete(Route(slug): Route<String>) -> Response {
    let _ = cms::delete_author(&slug);
    axum::response::Redirect::to("/desk/taxonomy").into_response()
}

// =============================== /desk/access (RBAC & AUDIT) ===============================

pub(super) fn access_page(created_token: Option<(String, String)>) -> Result<Html<String>> {
    let tokens = cms::list_api_tokens()?;
    let audit = cms::recent_audit(60)?;
    let created_banner = if let Some((label, secret)) = created_token {
        format!(
            r#"<div class="box warning"><label>НОВЫЙ SCOPED-ТОКЕН СОЗДАН ({}) — СКОПИРУЙТЕ СЕЙЧАС</label><p>Секрет показывается один раз (в базе хранится только SHA-256): <code>{}</code></p></div>"#,
            esc(&label),
            esc(&secret)
        )
    } else {
        String::new()
    };
    let mut tok_rows = String::new();
    for t in &tokens {
        let state = if t.active {
            "активен"
        } else {
            "отозван"
        };
        let last = if t.last_used_at > 0 {
            pulse::datetime(t.last_used_at)
        } else {
            "—".into()
        };
        let btn = if t.active {
            format!(
                r#"<form method="post" action="/desk/access/token/{}/revoke"><button class="btn-sm">Отозвать</button></form>"#,
                esc(&t.id)
            )
        } else {
            String::new()
        };
        let _ = write!(
            tok_rows,
            r#"<tr><td><code>{}</code></td><td>{}</td><td><b>{}</b></td><td>{state}</td><td>{}</td><td>{btn}</td></tr>"#,
            esc(&t.id),
            esc(&t.label),
            esc(&t.role),
            esc(&last)
        );
    }
    let mut aud_rows = String::new();
    for a in &audit {
        let _ = write!(
            aud_rows,
            r#"<tr><td>{}</td><td>{} <small>({})</small></td><td><b>{}</b></td><td><code>{}</code></td><td>{}</td></tr>"#,
            esc(&pulse::datetime(a.at)),
            esc(&a.actor),
            esc(&a.role),
            esc(&a.action),
            esc(&a.target),
            esc(&a.detail),
        );
    }
    let role_opts: String = cms::VALID_ROLES
        .iter()
        .map(|r| format!(r#"<option value="{r}">{r}</option>"#))
        .collect();
    let nav = cms_nav_bar("/desk/access");
    let body = format!(
        r###"<div class="cabinet">
  <header class="mc-head">
    <div class="mc-head-left"><h1>Доступ (RBAC) и журнал аудита</h1><span class="mc-badge is-muted">{} токенов</span></div>
    {nav}
  </header>
  {created_banner}
  <section class="cab-card">
    <h3>Создать ролевой API-токен</h3>
    <p class="muted-sm">Роли: <code>admin</code> (полный доступ), <code>editor</code> (контент и главная), <code>reviewer</code> (чтение + аппрув), <code>api_agent</code> (полный Publishing MCP и API), <code>draft_agent</code> (MCP/API только в <code>draft</code>/<code>review</code> — публикация запрещена), <code>seismograph</code> (приём сигналов <code>/api/seismograph/signal</code> и плашка срочных новостей <code>/api/v1/breaking</code>).</p>
    <form method="post" action="/desk/access/token/create" class="cab-form" style="display:grid;grid-template-columns:2fr 1fr auto;gap:8px;align-items:end">
      <div><label>Название токена</label><input name="label" required placeholder="Seismograph Bridge / Millwright Agent"></div>
      <div><label>Роль</label><select name="role">{role_opts}</select></div>
      <button class="btn-primary">Выпустить токен</button>
    </form>
    <div class="jn-scroll" style="margin-top:10px"><table class="jn-table"><thead><tr><th>ID</th><th>Название</th><th>Роль</th><th>Статус</th><th>Последний вход</th><th></th></tr></thead><tbody>{tok_rows}</tbody></table></div>
  </section>
  <section class="cab-card">
    <h3>Журнал аудита (последние 60 действий)</h3>
    <div class="jn-scroll"><table class="jn-table"><thead><tr><th>Время</th><th>Актор</th><th>Действие</th><th>Цель</th><th>Детали</th></tr></thead><tbody>{aud_rows}</tbody></table></div>
  </section>
</div>"###,
        tokens.len()
    );
    Ok(shell("Доступ и аудит", body))
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct CreateTokenForm {
    label: String,
    role: String,
}

pub(super) async fn token_create(Form(f): Form<CreateTokenForm>) -> Response {
    match cms::create_api_token(&f.label, &f.role) {
        Ok((info, secret)) => {
            cms::record_audit("admin", "admin", "token_create", &info.id, &info.role);
            render(access_page(Some((info.label, secret))))
        }
        Err(e) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    }
}

pub(super) async fn token_revoke(Route(id): Route<String>) -> Response {
    let _ = cms::revoke_api_token(&id);
    cms::record_audit("admin", "admin", "token_revoke", &id, "");
    axum::response::Redirect::to("/desk/access").into_response()
}

// =============================== /desk/newsletters (P2) ===============================

pub(super) fn newsletters_page() -> Result<Html<String>> {
    let d = db()?;
    let mut sub_rows = String::new();
    let mut active_cnt = 0usize;
    let mut pending_cnt = 0usize;
    if let Ok(mut st) = d.prepare(
        "SELECT email,status,COALESCE(topics,''),COALESCE(cadence,'daily'),created_at
         FROM subscribers ORDER BY created_at DESC LIMIT 100",
    ) {
        let rows = st.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, i64>(4)?,
            ))
        });
        if let Ok(iter) = rows {
            for (email, status, topics, cadence, created) in iter.flatten() {
                if status == "active" {
                    active_cnt += 1;
                } else if status == "pending" {
                    pending_cnt += 1;
                }
                let _ = write!(
                    sub_rows,
                    r#"<tr><td>{}</td><td><b>{}</b></td><td>{}</td><td>{}</td><td>{}</td></tr>"#,
                    esc(&email),
                    esc(&status),
                    esc(if topics.is_empty() {
                        "Все рубрики"
                    } else {
                        &topics
                    }),
                    esc(&cadence),
                    esc(&pulse::datetime(created))
                );
            }
        }
    }
    let digests = cms::list_digests(1).unwrap_or_default();
    let preview = if let Some(dig) = digests.first() {
        format!(
            r#"<div class="box"><label>ПРЕДПРОСМОТР ПИСЬМА · БРИФИНГ /digest/{}</label><h3 style="margin:6px 0">{}</h3><p>{}</p><div class="digest-body">{}</div></div>"#,
            esc(&dig.slug),
            esc(&dig.title),
            esc(&dig.intro),
            dig.html
        )
    } else {
        "<p class=\"muted-sm\">Собранных брифингов пока нет — они формируются автоматически из опубликованных материалов.</p>".into()
    };
    let can_send = !digests.is_empty() && active_cnt > 0;
    let send_btn = if can_send {
        r#"<form method="post" action="/desk/newsletters/send" style="display:inline" onsubmit="return confirm('Отправить брифинг всем активным подписчикам?')"><button class="btn-primary btn-sm">Отправить брифинг подписчикам</button></form>"#
    } else {
        r#"<button class="btn-sm" disabled title="Нужен хотя бы 1 брифинг и 1 активный подписчик">Отправить брифинг подписчикам</button>"#
    };
    let nav = cms_nav_bar("/desk/newsletters");
    let body = format!(
        r###"<div class="cabinet">
  <header class="mc-head">
    <div class="mc-head-left"><h1>Рассылки и сегменты</h1><span class="mc-badge is-muted">{active_cnt} активн. · {pending_cnt} ждут подтверждения</span></div>
    {nav}
  </header>
  <section class="cab-card">
    <div class="cab-card-head">
      <h3>Предпросмотр свежего брифинга</h3>
      {send_btn}
    </div>
    {preview}
  </section>
  <section class="cab-card">
    <h3>Подписчики и сегменты</h3>
    <div class="jn-scroll"><table class="jn-table"><thead><tr><th>Email</th><th>Статус</th><th>Сегмент / рубрики</th><th>Периодичность</th><th>Дата</th></tr></thead><tbody>{sub_rows}</tbody></table></div>
  </section>
</div>"###
    );
    Ok(shell("Рассылки и сегменты", body))
}

pub(super) async fn newsletters_send() -> Response {
    let Ok(c) = config() else {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Не удалось прочитать конфиг",
        )
            .into_response();
    };
    let Ok(digests) = cms::list_digests(1) else {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Не удалось прочитать брифинги",
        )
            .into_response();
    };
    let Some(dig) = digests.into_iter().next() else {
        return (StatusCode::BAD_REQUEST, "Нет собранных брифингов для отправки").into_response();
    };
    match delivery::send_email_digest(&c, &dig).await {
        Ok(sent) => {
            info!(
                "email",
                "Рассылка брифинга '{}' отправлена: {sent} писем", dig.slug
            );
            axum::response::Redirect::to("/desk/newsletters").into_response()
        }
        Err(e) => (StatusCode::BAD_REQUEST, format!("Ошибка рассылки: {e:#}")).into_response(),
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct CrosspostForm {
    channel: String,
}

pub(super) async fn crosspost_submit(
    Route(id): Route<String>,
    Form(f): Form<CrosspostForm>,
) -> Response {
    match cms::crosspost_article(&id, &f.channel).await {
        Ok(_) => axum::response::Redirect::to(&format!("/desk/edit/{id}")).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            format!("Ошибка кросспостинга: {e:#}"),
        )
            .into_response(),
    }
}

// =============================== /desk/webhooks (Outgoing Event Bus) ===============================

pub(super) fn webhooks_page() -> Result<Html<String>> {
    let list = cms::list_webhooks()?;
    let mut rows = String::new();
    for w in &list {
        let has_sec = if w.secret.is_empty() {
            "нет"
        } else {
            "HMAC-SHA256"
        };
        let _ = write!(
            rows,
            r#"<tr><td><b>{}</b></td><td><code>{}</code></td><td><code>{}</code></td><td>{has_sec}</td><td><form method="post" action="/desk/webhooks/{}/delete"><button class="btn-sm">Удалить</button></form></td></tr>"#,
            esc(&w.label),
            esc(&w.url),
            esc(&w.events),
            esc(&w.id),
        );
    }
    let nav = cms_nav_bar("/desk/webhooks");
    let body = format!(
        r###"<div class="cabinet">
  <header class="mc-head">
    <div class="mc-head-left"><h1>Исходящие Webhooks (Event Bus)</h1><span class="mc-badge is-muted">{} шт.</span></div>
    {nav}
  </header>
  <section class="cab-card">
    <h3>Добавить webhook (двусторонняя связь с Millwright / внешними агентами)</h3>
    <p class="muted-sm">События: <code>*</code>, <code>investigation.requested</code>, <code>signal.liked</code>, <code>reader.question_asked</code>, <code>article.human_edited</code>, <code>claim.disputed</code>, <code>article.published</code>. При указании секрета добавляется заголовок <code>X-Porf-Signature: sha256=...</code>.</p>
    <form method="post" action="/desk/webhooks/save" class="cab-form">
      <div style="display:grid;grid-template-columns:1fr 2fr;gap:8px">
        <div><label>Название</label><input name="label" required placeholder="Millwright Editorial Hook"></div>
        <div><label>Endpoint URL</label><input name="url" required placeholder="http://127.0.0.1:7420/api/webhooks/cms"></div>
      </div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px">
        <div><label>События (через запятую или *)</label><input name="events" value="investigation.requested,signal.liked,reader.question_asked,article.human_edited,claim.disputed"></div>
        <div><label>HMAC-секрет (необязательно)</label><input name="secret" placeholder="secret-key"></div>
      </div>
      <button class="btn-primary" style="margin-top:8px">Сохранить webhook</button>
    </form>
    <div class="jn-scroll" style="margin-top:12px"><table class="jn-table"><thead><tr><th>Название</th><th>URL</th><th>События</th><th>Подпись</th><th></th></tr></thead><tbody>{rows}</tbody></table></div>
  </section>
  <section class="cab-card">
    <h3>Ссылки для ИИ-агентов</h3>
    <div style="display:flex;gap:10px;flex-wrap:wrap">
      <a class="cab-jump" href="/llms.txt" target="_blank">/llms.txt ↗</a>
      <a class="cab-jump" href="/llms-full.txt" target="_blank">/llms-full.txt ↗</a>
      <a class="cab-jump" href="/api/v1/openapi.json" target="_blank">/api/v1/openapi.json ↗</a>
    </div>
  </section>
</div>"###,
        list.len()
    );
    Ok(shell("Исходящие Webhooks", body))
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct WebhookForm {
    label: String,
    url: String,
    events: String,
    secret: String,
}

pub(super) async fn webhook_save(Form(f): Form<WebhookForm>) -> Response {
    match cms::upsert_webhook(&f.label, &f.url, &f.events, &f.secret) {
        Ok(_) => axum::response::Redirect::to("/desk/webhooks").into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    }
}

pub(super) async fn webhook_delete(Route(id): Route<String>) -> Response {
    let _ = cms::delete_webhook(&id);
    axum::response::Redirect::to("/desk/webhooks").into_response()
}

// =============================== /desk/pitches (Assignment Desk & Kill Log) ===============================

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct PitchesPageQuery {
    pub(super) view: String,
    pub(super) msg: String,
}

pub(super) fn pitches_page(view: &str, msg: &str) -> Result<Html<String>> {
    let all = cms::list_pitches("", "", 120)?;
    let accepted_cnt = all
        .iter()
        .filter(|p| matches!(p.decision.as_str(), "deep_semaform" | "fast_signal" | "update_story"))
        .count();
    let watch_cnt = all.iter().filter(|p| p.decision == "watch").count();
    let kill_cnt = all.iter().filter(|p| p.decision == "reject" || p.status == "rejected_by_human").count();

    let filtered: Vec<&cms::PitchRecord> = all
        .iter()
        .filter(|p| match view {
            "accepted" => matches!(p.decision.as_str(), "deep_semaform" | "fast_signal" | "update_story") && p.status != "rejected_by_human",
            "watch" => p.decision == "watch",
            "kill" => p.decision == "reject" || p.status == "rejected_by_human",
            _ => true,
        })
        .collect();

    let banner_txt = match msg.trim() {
        "run" => "Планёрка поставлена в очередь Millwright.",
        "dispatched" => "Питч отправлен репортёру в Millwright.",
        "rejected" => "Питч отклонён, правило вкуса сохранено для следующих планёрок.",
        other => other,
    };
    let banner = if banner_txt.is_empty() {
        String::new()
    } else {
        format!(r#"<div class="cab-card" style="border-left:3px solid var(--accent)"><b>{}</b></div>"#, esc(banner_txt))
    };

    let mut rows = String::new();
    for p in &filtered {
        let dec_lbl = cms::decision_label_ru(&p.decision);
        let arch_lbl = cms::archetype_label_ru(&p.archetype);
        let dec_cls = match p.decision.as_str() {
            "deep_semaform" => "fmt-deep",
            "fast_signal" | "update_story" => "fmt-signal",
            "watch" => "fmt-living",
            _ => "",
        };
        let url_link = if p.lead_url.starts_with("http") {
            format!(
                r#"<a href="{}" target="_blank" rel="noreferrer" class="muted-sm">Первоисточник ↗</a>"#,
                esc(&p.lead_url)
            )
        } else {
            String::new()
        };
        let angle_html = if p.angle.trim().is_empty() {
            String::new()
        } else {
            format!(r#"<p style="margin:6px 0 0;font-size:.92rem"><b>Угол:</b> {}</p>"#, esc(&p.angle))
        };
        let order_html = if p.millwright_order_id.is_empty() {
            String::new()
        } else {
            format!(r#"<span class="muted-sm">Заказ: <code>{}</code></span>"#, esc(&p.millwright_order_id))
        };
        let actions = if matches!(p.status.as_str(), "proposed" | "approved" | "watching") {
            format!(
                r#"<div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:8px;align-items:center">
  <form method="post" action="/desk/pitches/{id}/dispatch" style="margin:0"><button class="btn-primary">Запустить репортёра</button></form>
  <form method="post" action="/desk/pitches/{id}/reject" style="display:flex;gap:6px;margin:0;flex:1;min-width:240px">
    <input name="reason" placeholder="Причина отказа (уйдёт в правила вкуса)" required style="flex:1">
    <button class="btn-sm">Отклонить</button>
  </form>
</div>"#,
                id = esc(&p.id)
            )
        } else if p.status == "dispatched" {
            format!(r#"<div style="margin-top:6px"><span class="fmt-pill fmt-signal">В работе у репортёра</span> {order_html}</div>"#)
        } else if p.status == "published" {
            r#"<div style="margin-top:6px"><span class="fmt-pill fmt-living">Опубликовано</span></div>"#.to_owned()
        } else {
            String::new()
        };
        let _ = write!(
            rows,
            r#"<article class="cab-card" style="padding:14px 16px">
  <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:6px">
    <span class="fmt-pill {dec_cls}">{dec_lbl}</span>
    <span class="fmt-pill">{arch_lbl}</span>
    <b>M {:.1}</b>
    <span class="muted-sm">Impact {:.1} · Evidence {:.1} · Novelty {:.1} · Статус: {}</span>
    <span style="margin-left:auto">{url_link}</span>
  </div>
  <h3 style="margin:0 0 4px;font-size:1.05rem">{}</h3>
  <p class="muted-sm" style="margin:0">{}</p>
  {angle_html}
  {actions}
</article>"#,
            p.significance,
            p.impact_score,
            p.evidence_score,
            p.novelty_score,
            esc(&p.status),
            esc(&p.title),
            esc(&p.reason),
        );
    }
    if rows.is_empty() {
        rows = r#"<div class="cab-card"><p class="muted-sm">Решений планёрки пока нет. Нажмите «Провести планёрку сейчас», чтобы Выпускающий стол разобрал свежий пул кандидатов из Seismograph.</p></div>"#.to_owned();
    }

    let nav = cms_nav_bar("/desk/pitches");
    let tab = |k: &str, label: &str, cnt: usize| {
        let cls = if view == k { "cab-jump is-active" } else { "cab-jump" };
        let href = if k.is_empty() {
            "/desk/pitches".to_owned()
        } else {
            format!("/desk/pitches?view={k}")
        };
        format!(r#"<a class="{cls}" href="{href}">{label} ({cnt})</a>"#)
    };
    let tabs = format!(
        "{}{}{}{}",
        tab("", "Все", all.len()),
        tab("accepted", "Принятые", accepted_cnt),
        tab("watch", "Наблюдение", watch_cnt),
        tab("kill", "Kill Log", kill_cnt),
    );
    let body = format!(
        r#"<div class="mc-page">
  <header class="mc-head">
    <div><span class="mc-kicker">ASSIGNMENT DESK · PITCH BOARD &amp; KILL LOG</span><h1>Редакционная планёрка</h1></div>
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
      <form method="post" action="/desk/pitches/run" style="margin:0"><button class="btn-primary">Провести планёрку сейчас</button></form>
    </div>
  </header>
  {nav}
  {banner}
  <div class="mc-head-actions" style="margin:12px 0">{tabs}</div>
  <div style="display:grid;gap:12px">{rows}</div>
</div>"#
    );
    Ok(shell("Редакционная планёрка", body))
}

pub(super) async fn pitches_run_now() -> Response {
    match cms::trigger_editorial_desk("manual", "").await {
        Ok(_) => axum::response::Redirect::to("/desk/pitches?msg=run").into_response(),
        Err(e) => (StatusCode::BAD_GATEWAY, format!("Не удалось запустить планёрку: {e:#}")).into_response(),
    }
}

pub(super) async fn pitch_dispatch_now(Route(id): Route<String>) -> Response {
    let pitch = match tokio::task::spawn_blocking(move || cms::get_pitch(&id)).await {
        Ok(Ok(Some(p))) => p,
        Ok(Ok(None)) => return (StatusCode::NOT_FOUND, "Питч не найден").into_response(),
        _ => return (StatusCode::INTERNAL_SERVER_ERROR, "Ошибка БД").into_response(),
    };
    let mut dispatchable = pitch;
    if dispatchable.decision == "watch" {
        dispatchable.decision = "fast_signal".into();
    }
    match cms::dispatch_pitch_to_millwright(&dispatchable).await {
        Ok(_) => axum::response::Redirect::to("/desk/pitches?msg=dispatched").into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, format!("Ошибка запуска репортёра: {e:#}")).into_response(),
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct PitchRejectForm {
    reason: String,
}

pub(super) async fn pitch_reject_now(
    Route(id): Route<String>,
    Form(f): Form<PitchRejectForm>,
) -> Response {
    match tokio::task::spawn_blocking(move || {
        cms::update_pitch_status(&id, "rejected_by_human", "", &f.reason)
    })
    .await
    {
        Ok(Ok(_)) => axum::response::Redirect::to("/desk/pitches?msg=rejected").into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}
