//! Редактируемые статические страницы (`/p/{slug}`) и безопасный Markdown-рендерер.

use super::*;

// =============================== STATIC PAGES ===============================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StaticPage {
    pub slug: String,
    pub title: String,
    pub description: String,
    pub body_md: String,
    pub show_in_nav: bool,
    pub updated_at: i64,
}

pub fn get_page(slug: &str) -> Result<Option<StaticPage>> {
    db()?
        .query_row(
            "SELECT slug,title,description,body_md,show_in_nav,updated_at FROM pages WHERE slug=?",
            [slug],
            |r| {
                Ok(StaticPage {
                    slug: r.get(0)?,
                    title: r.get(1)?,
                    description: r.get(2)?,
                    body_md: r.get(3)?,
                    show_in_nav: r.get::<_, i64>(4)? != 0,
                    updated_at: r.get(5)?,
                })
            },
        )
        .optional()
        .map_err(Into::into)
}

pub fn list_pages() -> Result<Vec<StaticPage>> {
    let d = db()?;
    let mut st = d.prepare(
        "SELECT slug,title,description,body_md,show_in_nav,updated_at FROM pages ORDER BY slug ASC",
    )?;
    let rows = st
        .query_map([], |r| {
            Ok(StaticPage {
                slug: r.get(0)?,
                title: r.get(1)?,
                description: r.get(2)?,
                body_md: r.get(3)?,
                show_in_nav: r.get::<_, i64>(4)? != 0,
                updated_at: r.get(5)?,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

pub fn upsert_page(
    raw_slug: &str,
    title: &str,
    description: &str,
    body_md: &str,
    show_in_nav: bool,
) -> Result<StaticPage> {
    let slug = slugify(raw_slug);
    ensure!(
        !title.trim().is_empty(),
        "Заголовок страницы не может быть пустым"
    );
    let now = Local::now().timestamp();
    db()?.execute(
        "INSERT INTO pages(slug,title,description,body_md,show_in_nav,updated_at) VALUES(?1,?2,?3,?4,?5,?6)
         ON CONFLICT(slug) DO UPDATE SET title=excluded.title, description=excluded.description, body_md=excluded.body_md, show_in_nav=excluded.show_in_nav, updated_at=excluded.updated_at",
        params![
            slug,
            cut(title.trim(), 160),
            cut(description.trim(), 300),
            body_md,
            i64::from(show_in_nav),
            now
        ],
    )?;
    get_page(&slug)?.context("Страница не найдена после сохранения")
}

pub fn delete_page(slug: &str) -> Result<()> {
    db()?.execute("DELETE FROM pages WHERE slug=?", [slug])?;
    Ok(())
}

/// Безопасный Markdown → HTML рендерер (весь пользовательский текст экранируется через `esc`).
pub fn render_markdown(md: &str) -> String {
    let mut out = String::new();
    let mut in_list = false;
    let close_list = |out: &mut String, in_list: &mut bool| {
        if *in_list {
            out.push_str("</ul>");
            *in_list = false;
        }
    };
    for line in md.lines() {
        let t = line.trim();
        if t.is_empty() {
            close_list(&mut out, &mut in_list);
            continue;
        }
        if let Some(rest) = t.strip_prefix("### ") {
            close_list(&mut out, &mut in_list);
            out.push_str(&format!("<h3>{}</h3>", render_inline(rest)));
        } else if let Some(rest) = t.strip_prefix("## ") {
            close_list(&mut out, &mut in_list);
            out.push_str(&format!("<h2>{}</h2>", render_inline(rest)));
        } else if let Some(rest) = t.strip_prefix("# ") {
            close_list(&mut out, &mut in_list);
            out.push_str(&format!("<h1>{}</h1>", render_inline(rest)));
        } else if let Some(rest) = t.strip_prefix("> ") {
            close_list(&mut out, &mut in_list);
            out.push_str(&format!("<blockquote>{}</blockquote>", render_inline(rest)));
        } else if let Some(rest) = t.strip_prefix("- ").or_else(|| t.strip_prefix("* ")) {
            if !in_list {
                out.push_str("<ul>");
                in_list = true;
            }
            out.push_str(&format!("<li>{}</li>", render_inline(rest)));
        } else {
            close_list(&mut out, &mut in_list);
            out.push_str(&format!("<p>{}</p>", render_inline(t)));
        }
    }
    close_list(&mut out, &mut in_list);
    out
}

fn render_inline(raw: &str) -> String {
    // Экранируем HTML, затем аккуратно раскрываем **bold** и `code`.
    let escaped = esc(raw);
    let mut s = String::new();
    let mut rest = escaped.as_str();
    while let Some(pos) = rest.find("**") {
        s.push_str(&rest[..pos]);
        let after = &rest[pos + 2..];
        if let Some(end) = after.find("**") {
            s.push_str("<strong>");
            s.push_str(&after[..end]);
            s.push_str("</strong>");
            rest = &after[end + 2..];
        } else {
            s.push_str("**");
            rest = after;
        }
    }
    s.push_str(rest);
    // Inline `code`
    let mut out = String::new();
    let mut r = s.as_str();
    while let Some(pos) = r.find('`') {
        out.push_str(&r[..pos]);
        let after = &r[pos + 1..];
        if let Some(end) = after.find('`') {
            out.push_str("<code>");
            out.push_str(&after[..end]);
            out.push_str("</code>");
            r = &after[end + 1..];
        } else {
            out.push('`');
            r = after;
        }
    }
    out.push_str(r);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markdown_escapes_html_and_renders_blocks() {
        let html = render_markdown(
            "## Заголовок\n\nТекст **жирный** и `код` <script>x</script>\n- Пункт 1",
        );
        assert!(html.contains("<h2>Заголовок</h2>"));
        assert!(html.contains("<strong>жирный</strong>"));
        assert!(html.contains("<code>код</code>"));
        assert!(html.contains("&lt;script&gt;"));
        assert!(html.contains("<ul><li>Пункт 1</li></ul>"));
    }
}
