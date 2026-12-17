//! Административные страницы AI-CMS в Кабинете:
//! - Медиатека (`/desk/media`, загрузка изображений PNG/JPEG/WebP/GIF/SVG, alt/caption/credit)
//! - Статические страницы (`/desk/pages` → `/p/{slug}`)
//! - Движок 301/302-редиректов (`/desk/redirects`)
//! - Откат ревизий статьи (`/desk/edit/{id}/revert/{rev_id}`)

use super::*;

fn decode_base64_std(raw: &str) -> Result<Vec<u8>> {
    let clean: String = raw
        .trim()
        .split(',')
        .next_back()
        .unwrap_or(raw)
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    let val = |b: u8| -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' | b'-' => Some(62),
            b'/' | b'_' => Some(63),
            _ => None,
        }
    };
    let bytes = clean.as_bytes();
    ensure!(bytes.len().is_multiple_of(4), "Некорректная длина base64");
    let mut out = Vec::with_capacity(bytes.len() * 3 / 4);
    for chunk in bytes.as_chunks::<4>().0 {
        let a = val(chunk[0]).context("Некорректный символ base64")?;
        let b = val(chunk[1]).context("Некорректный символ base64")?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = val(chunk[2]).context("Некорректный символ base64")?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = val(chunk[3]).context("Некорректный символ base64")?;
                out.push((c << 6) | d);
            }
        }
    }
    Ok(out)
}

pub(super) fn media_page() -> Result<Html<String>> {
    let items = cms::list_media(100)?;
    let mut grid = String::new();
    for m in &items {
        let dims = if m.width > 0 && m.height > 0 {
            format!("{}×{} · ", m.width, m.height)
        } else {
            String::new()
        };
        let kb = (m.bytes as f64 / 1024.0).max(0.1);
        let snippet = serde_json::json!({
            "kind": "image",
            "heading": if m.caption.is_empty() { &m.alt } else { &m.caption },
            "text": format!("/media/{}", m.id),
            "lang": m.credit,
            "refs": [1]
        })
        .to_string();
        let _ = write!(
            grid,
            r#"<div class="cab-card" style="display:flex;gap:14px;align-items:center">
  <img src="/media/{id}" alt="{alt}" style="width:96px;height:68px;object-fit:cover;border-radius:6px;border:1px solid var(--line)"/>
  <div style="flex:1;min-width:0">
    <div><b>{name}</b> <code class="mono-sm">/media/{id}</code></div>
    <div class="mono-sm">{dims}{kb:.1} КБ · {mime} · alt: {alt}</div>
    <div class="mono-sm" style="margin-top:4px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">Блок: <code>{snip}</code></div>
  </div>
  <form method="post" action="/desk/media/{id}/delete"><button class="btn-ghost">Удалить</button></form>
</div>"#,
            id = esc(&m.id),
            name = esc(&m.filename),
            mime = esc(&m.mime),
            alt = esc(&m.alt),
            snip = esc(&snippet),
        );
    }
    if grid.is_empty() {
        grid.push_str(r#"<p class="mono-sm">Медиатека пуста — загрузите PNG, JPEG, WebP, GIF или SVG выше.</p>"#);
    }
    let body = format!(
        r#"<div class="cabinet">
  <header class="mc-head">
    <div class="mc-head-left"><h1>Медиатека</h1><span class="mc-badge is-muted">{} файлов</span></div>
    <div class="mc-head-actions">
      <a class="cab-jump" href="/desk">← Центр управления</a>
      <a class="cab-jump" href="/desk/pages">Страницы</a>
      <a class="cab-jump" href="/desk/redirects">Редиректы</a>
    </div>
  </header>
  <section class="cab-card">
    <h3>Загрузить изображение (до 8 МБ · PNG / JPEG / WebP / GIF / SVG)</h3>
    <form id="media-upload-form" class="cab-form">
      <label>Файл</label>
      <input type="file" id="media-file" accept="image/png,image/jpeg,image/webp,image/gif,image/svg+xml" required>
      <label>Alt-текст (для SEO и доступности)</label>
      <input id="media-alt" maxlength="240" placeholder="Краткое описание изображения">
      <label>Подпись (caption)</label>
      <input id="media-caption" maxlength="300" placeholder="Подпись под иллюстрацией">
      <label>Автор / источник (credit)</label>
      <input id="media-credit" maxlength="160" placeholder="Фото: Reuters / Архив редакции">
      <button class="btn-primary" type="submit">Загрузить в медиатеку</button>
      <output id="media-out"></output>
    </form>
  </section>
  {grid}
</div>
<script>
document.getElementById('media-upload-form').addEventListener('submit', async (e) => {{
  e.preventDefault();
  const out = document.getElementById('media-out');
  const file = document.getElementById('media-file').files[0];
  if (!file) return;
  out.textContent = 'Загрузка...';
  const b64 = await new Promise((res, rej) => {{
    const r = new FileReader();
    r.onload = () => res(r.result);
    r.onerror = rej;
    r.readAsDataURL(file);
  }});
  const resp = await fetch('/desk/media/upload', {{
    method: 'POST',
    headers: {{ 'content-type': 'application/json' }},
    body: JSON.stringify({{
      filename: file.name,
      data_base64: b64,
      alt: document.getElementById('media-alt').value,
      caption: document.getElementById('media-caption').value,
      credit: document.getElementById('media-credit').value
    }})
  }});
  if (resp.ok) {{ location.reload(); }} else {{ out.textContent = await resp.text(); }}
}});
</script>"#,
        items.len()
    );
    Ok(shell("Медиатека · Кабинет", body))
}

#[derive(Deserialize)]
pub(super) struct UploadMediaBody {
    filename: String,
    data_base64: String,
    #[serde(default)]
    alt: String,
    #[serde(default)]
    caption: String,
    #[serde(default)]
    credit: String,
}

pub(super) async fn media_upload(axum::Json(b): axum::Json<UploadMediaBody>) -> Response {
    let bytes = match decode_base64_std(&b.data_base64) {
        Ok(v) => v,
        Err(e) => return (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    };
    let res = tokio::task::spawn_blocking(move || {
        cms::store_media(&b.filename, &bytes, &b.alt, &b.caption, &b.credit)
    })
    .await;
    match res {
        Ok(Ok(item)) => axum::Json(item).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

pub(super) async fn media_delete(Route(id): Route<String>) -> Response {
    let _ = tokio::task::spawn_blocking(move || cms::delete_media(&id)).await;
    axum::response::Redirect::to("/desk/media").into_response()
}

pub(super) fn pages_admin() -> Result<Html<String>> {
    let pages = cms::list_pages()?;
    let mut rows = String::new();
    for p in &pages {
        let _ = write!(
            rows,
            r#"<section class="cab-card">
  <div class="cab-card-head">
    <h3>{} <code class="mono-sm">/p/{}</code></h3>
    <div class="cab-actions">
      <a class="cab-jump" href="/p/{}" target="_blank">Открыть ↗</a>
      <form method="post" action="/desk/pages/{}/delete" style="display:inline"><button class="btn-ghost">Удалить</button></form>
    </div>
  </div>
  <form method="post" action="/desk/pages/save" class="cab-form">
    <input type="hidden" name="slug" value="{}">
    <label>Заголовок</label><input name="title" value="{}" required>
    <label>Описание (meta description)</label><input name="description" value="{}">
    <label>Текст (Markdown: ##, ###, **жирный**, `код`, - списки, &gt; цитаты)</label>
    <textarea name="body_md" rows="8" required>{}</textarea>
    <label><input type="checkbox" name="show_in_nav" value="1"{}> Показывать в навигации сайта</label>
    <button class="btn-primary">Сохранить страницу</button>
  </form>
</section>"#,
            esc(&p.title),
            esc(&p.slug),
            esc(&p.slug),
            esc(&p.slug),
            esc(&p.slug),
            esc(&p.title),
            esc(&p.description),
            esc(&p.body_md),
            if p.show_in_nav { " checked" } else { "" },
        );
    }
    let body = format!(
        r###"<div class="cabinet">
  <header class="mc-head">
    <div class="mc-head-left"><h1>Статические страницы</h1><span class="mc-badge is-muted">{} шт.</span></div>
    <div class="mc-head-actions">
      <a class="cab-jump" href="/desk">← Центр управления</a>
      <a class="cab-jump" href="/desk/media">Медиатека</a>
      <a class="cab-jump" href="/desk/redirects">Редиректы</a>
    </div>
  </header>
  <section class="cab-card">
    <h3>Создать новую страницу (/p/slug)</h3>
    <form method="post" action="/desk/pages/save" class="cab-form">
      <label>Slug (например: contact, privacy, manifesto)</label><input name="slug" required placeholder="contact">
      <label>Заголовок</label><input name="title" required placeholder="Контакты редакции">
      <label>Описание</label><input name="description" placeholder="Как связаться с редакцией">
      <label>Текст (Markdown)</label><textarea name="body_md" rows="5" required placeholder="## Контакты"></textarea>
      <label><input type="checkbox" name="show_in_nav" value="1" checked> Показывать в навигации сайта</label>
      <button class="btn-primary">Создать страницу</button>
    </form>
  </section>
  {rows}
</div>"###,
        pages.len()
    );
    Ok(shell("Страницы · Кабинет", body))
}

#[derive(Deserialize)]
pub(super) struct SavePageForm {
    slug: String,
    title: String,
    #[serde(default)]
    description: String,
    body_md: String,
    #[serde(default)]
    show_in_nav: String,
}

pub(super) async fn pages_save(Form(f): Form<SavePageForm>) -> Response {
    let nav = !f.show_in_nav.is_empty();
    let res = tokio::task::spawn_blocking(move || {
        cms::upsert_page(&f.slug, &f.title, &f.description, &f.body_md, nav)
    })
    .await;
    match res {
        Ok(Ok(_)) => axum::response::Redirect::to("/desk/pages").into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

pub(super) async fn pages_delete(Route(slug): Route<String>) -> Response {
    let _ = tokio::task::spawn_blocking(move || cms::delete_page(&slug)).await;
    axum::response::Redirect::to("/desk/pages").into_response()
}

pub(super) fn redirects_admin() -> Result<Html<String>> {
    let list = cms::list_redirects()?;
    let mut rows = String::new();
    for r in &list {
        let _ = write!(
            rows,
            r#"<tr><td><code>{}</code></td><td>→ <code>{}</code></td><td>{}</td><td>{}</td><td><form method="post" action="/desk/redirects/delete"><input type="hidden" name="from_path" value="{}"><button class="btn-sm">Удалить</button></form></td></tr>"#,
            esc(&r.from_path),
            esc(&r.to_path),
            r.code,
            esc(&r.note),
            esc(&r.from_path),
        );
    }
    if rows.is_empty() {
        rows.push_str(r#"<tr><td colspan="5">Редиректов пока нет — они также создаются автоматически при смене slug статьи.</td></tr>"#);
    }
    let body = format!(
        r#"<div class="cabinet">
  <header class="mc-head">
    <div class="mc-head-left"><h1>301 / 302 Редиректы</h1><span class="mc-badge is-muted">{} правил</span></div>
    <div class="mc-head-actions">
      <a class="cab-jump" href="/desk">← Центр управления</a>
      <a class="cab-jump" href="/desk/media">Медиатека</a>
      <a class="cab-jump" href="/desk/pages">Страницы</a>
    </div>
  </header>
  <section class="cab-card">
    <h3>Добавить редирект (с автоматической защитой от петель)</h3>
    <form method="post" action="/desk/redirects/add" class="cab-form">
      <label>Откуда (путь)</label><input name="from_path" required placeholder="/a/old-slug">
      <label>Куда (путь)</label><input name="to_path" required placeholder="/a/new-slug">
      <label>Код HTTP</label>
      <select name="code"><option value="301">301 Moved Permanently</option><option value="302">302 Found</option></select>
      <label>Комментарий</label><input name="note" placeholder="Переименование слага">
      <button class="btn-primary">Добавить</button>
    </form>
  </section>
  <section class="cab-card">
    <div class="jn-scroll"><table class="jn-table"><thead><tr><th>Откуда</th><th>Куда</th><th>Код</th><th>Заметка</th><th></th></tr></thead><tbody>{rows}</tbody></table></div>
  </section>
</div>"#,
        list.len()
    );
    Ok(shell("Редиректы · Кабинет", body))
}

#[derive(Deserialize)]
pub(super) struct AddRedirectForm {
    from_path: String,
    to_path: String,
    #[serde(default = "default_301")]
    code: u16,
    #[serde(default)]
    note: String,
}

fn default_301() -> u16 {
    301
}

pub(super) async fn redirects_add(Form(f): Form<AddRedirectForm>) -> Response {
    let res = tokio::task::spawn_blocking(move || {
        cms::add_redirect(&f.from_path, &f.to_path, f.code, &f.note)
    })
    .await;
    match res {
        Ok(Ok(_)) => axum::response::Redirect::to("/desk/redirects").into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

#[derive(Deserialize)]
pub(super) struct DelRedirectForm {
    from_path: String,
}

pub(super) async fn redirects_delete(Form(f): Form<DelRedirectForm>) -> Response {
    let _ = tokio::task::spawn_blocking(move || cms::remove_redirect(&f.from_path)).await;
    axum::response::Redirect::to("/desk/redirects").into_response()
}

/// Откатывает статью к сохранённой ревизии `rev_id`, предварительно сохранив текущую версию в ревизии.
pub(super) async fn revert_article_revision(Route((id, rev_id)): Route<(String, i64)>) -> Response {
    let id_c = id.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<()> {
        let Some((rev_issue, rev_art)) = cms::get_revision_article(rev_id)? else {
            bail!("Ревизия #{rev_id} не найдена");
        };
        ensure!(
            rev_art.id == id_c,
            "Ревизия #{rev_id} принадлежит другой статье"
        );
        let Some((num, mut issue, current)) = find_article(&id_c)? else {
            bail!("Статья '{id_c}' не найдена");
        };
        ensure!(num == rev_issue, "Несовпадение выпуска ревизии");
        let old_raw = serde_json::to_string(&issue)?;
        let d = db()?;
        cms::save_revision(
            &d,
            num,
            &current,
            &format!("Автосохранение перед откатом к #{rev_id}"),
        )?;
        drop(d);
        if let Some(a) = issue.articles.iter_mut().find(|a| a.id == id_c) {
            *a = rev_art;
            a.updated_at = Local::now().format("%Y-%m-%d %H:%M").to_string();
        }
        replace_issue(num, &old_raw, &issue)?;
        Ok(())
    })
    .await;
    match res {
        Ok(Ok(())) => axum::response::Redirect::to(&format!("/desk/edit/{id}")).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}
