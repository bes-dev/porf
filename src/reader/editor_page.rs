//! Редактор статьи (`/desk/edit/{id}`) с live-предпросмотром, Медиатекой, diff ревизий и снятием с публикации.

use super::*;

pub(super) fn edit_article_page(id: &str) -> Result<Html<String>> {
    let Some((_num, _issue, article)) = find_article(id)? else {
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
      <h1>Редактор сюжета</h1>
      <span class="mc-badge is-muted">{cur_status}</span>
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
      <div style="display:flex;justify-content:space-between;align-items:center;margin-top:8px">
        <label>Секции сюжета (визуальный редактор — правки обучают стиль редакции)</label>
        <button type="button" class="btn-sm" id="add-block-btn">+ Добавить секцию</button>
      </div>
      <div style="display:grid;grid-template-columns:1.15fr 0.85fr;gap:14px;align-items:start">
        <div>
          <div id="visual-blocks" class="block-editor-list"></div>
          <details style="margin-top:10px">
            <summary style="cursor:pointer;font-size:12.5px;color:var(--muted)">Расширенный режим (сырой JSON блоков)</summary>
            <textarea id="blocks-ta" name="blocks_json" class="code-ta" rows="16" spellcheck="false" required style="margin-top:6px">{blocks_esc}</textarea>
          </details>
        </div>
        <div id="live-preview" class="box" style="margin:0;max-height:560px;overflow:auto;font-size:14px"></div>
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
  const vb = document.getElementById('visual-blocks');
  const KINDS = [
    ['news','Факты (news)'],
    ['view','Анализ (view)'],
    ['opposite','Другой ракурс (opposite)'],
    ['doubt','Сомнения (doubt)'],
    ['update','Обновление (update)'],
    ['text','Текст (text)'],
    ['quote','Цитата (quote)'],
    ['code','Код (code)'],
    ['image','Картинка (image)']
  ];
  let blocks = [];
  try { blocks = JSON.parse(ta.value); } catch { blocks = []; }
  function syncToTextarea(){
    ta.value = JSON.stringify(blocks, null, 2);
    renderPreview();
  }
  function renderVisual(){
    if(!vb) return;
    vb.innerHTML = '';
    blocks.forEach((b, idx) => {
      const card = document.createElement('div');
      card.className = 'block-editor-card';
      const bar = document.createElement('div');
      bar.className = 'block-editor-bar';
      const sel = document.createElement('select');
      for(const [k, lbl] of KINDS){
        const o = document.createElement('option');
        o.value = k; o.textContent = lbl;
        if((b.kind||'text') === k) o.selected = true;
        sel.appendChild(o);
      }
      sel.onchange = () => { b.kind = sel.value; syncToTextarea(); };
      const hd = document.createElement('input');
      hd.placeholder = 'Подзаголовок секции (необязательно)';
      hd.value = b.heading || '';
      hd.oninput = () => { b.heading = hd.value; syncToTextarea(); };
      const up = document.createElement('button');
      up.type = 'button'; up.className = 'btn-sm'; up.textContent = '↑';
      up.disabled = idx === 0;
      up.onclick = () => { [blocks[idx-1], blocks[idx]] = [blocks[idx], blocks[idx-1]]; syncToTextarea(); renderVisual(); };
      const dn = document.createElement('button');
      dn.type = 'button'; dn.className = 'btn-sm'; dn.textContent = '↓';
      dn.disabled = idx === blocks.length - 1;
      dn.onclick = () => { [blocks[idx+1], blocks[idx]] = [blocks[idx], blocks[idx+1]]; syncToTextarea(); renderVisual(); };
      const rm = document.createElement('button');
      rm.type = 'button'; rm.className = 'btn-sm'; rm.textContent = '×';
      rm.disabled = blocks.length <= 1;
      rm.onclick = () => { blocks.splice(idx, 1); syncToTextarea(); renderVisual(); };
      bar.append(sel, hd, up, dn, rm);
      const txt = document.createElement('textarea');
      txt.rows = Math.max(3, Math.min(10, Math.ceil((b.text||'').length / 72)));
      txt.value = b.text || '';
      txt.placeholder = 'Текст секции…';
      txt.oninput = () => { b.text = txt.value; syncToTextarea(); };
      card.append(bar, txt);
      vb.appendChild(card);
    });
  }
  document.getElementById('add-block-btn')?.addEventListener('click', () => {
    blocks.push({kind:'view', heading:'', text:'', lang:'', rows:[], refs:[]});
    syncToTextarea();
    renderVisual();
  });
  function renderPreview(){
    try {
      const parsed = JSON.parse(ta.value);
      const t = document.querySelector('[name=title]').value;
      const l = document.querySelector('[name=lead]').value;
      let h = '<h3 style="margin-top:0">' + esc(t) + '</h3><p><em>' + esc(l) + '</em></p>';
      for (const b of parsed) {
        if (b.heading) h += '<h4>' + esc(b.heading) + '</h4>';
        if (b.kind === 'image') h += '<figure><img src="' + esc(b.text) + '" style="max-width:100%;border-radius:4px"/></figure>';
        else if (b.kind === 'code') h += '<pre><code>' + esc(b.text) + '</code></pre>';
        else h += '<p>' + esc(b.text).replace(/\n/g,'<br>') + '</p>';
      }
      pv.innerHTML = h;
    } catch(e) {
      pv.innerHTML = '<div style="color:#b91c1c">Ошибка JSON: ' + esc(e.message) + '</div>';
    }
  }
  window.insertMediaBlock = function(id, alt){
    blocks.push({kind:'image', heading: alt||'Иллюстрация', text:'/media/'+id, lang:'', rows:[], refs:[]});
    syncToTextarea();
    renderVisual();
  };
  ta.addEventListener('input', () => {
    try { blocks = JSON.parse(ta.value); renderVisual(); } catch {}
    renderPreview();
  });
  document.querySelector('[name=title]').addEventListener('input', renderPreview);
  document.querySelector('[name=lead]').addEventListener('input', renderPreview);
  renderVisual();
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
    let prev_body_text = prev_art
        .story
        .blocks
        .iter()
        .map(|b| b.text.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");
    let new_body_text = blocks
        .iter()
        .map(|b| b.text.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");
    let prev_title = prev_art.story.title.clone();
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
            let before_snap = format!("{prev_title}\n\n{prev_body_text}");
            let after_snap = format!("{title}\n\n{new_body_text}");
            let _ = cms::record_taste_diff(&id, &before_snap, &after_snap, "");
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
    let Ok(Some((_, _, art))) = find_article(&id) else {
        return (StatusCode::NOT_FOUND, "Статья не найдена").into_response();
    };
    match crate::store::delete_article(&id) {
        Ok(()) => {
            info!("desk", "Удалена статья «{}» ({id})", art.story.title);
            "Статья снята с публикации".into_response()
        }
        Err(e) => (StatusCode::CONFLICT, e.to_string()).into_response(),
    }
}
