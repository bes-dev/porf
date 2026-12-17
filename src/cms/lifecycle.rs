//! Жизненный цикл статей: статусы, подписанные HMAC-превью, история ревизий, отложенная публикация и визуальный diff.

use super::*;
use std::fmt::Write as _;
use std::path::Path;

// =============================== REVISIONS & PREVIEW ===============================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RevisionSummary {
    pub id: i64,
    pub article_id: String,
    pub issue_num: i64,
    pub title: String,
    pub status: String,
    pub note: String,
    pub created_at: i64,
}

pub fn save_revision(d: &Connection, issue_num: i64, article: &Article, note: &str) -> Result<i64> {
    let now = Local::now().timestamp();
    d.execute(
        "INSERT INTO article_revisions(article_id,issue_num,title,lead,status,note,doc,created_at) VALUES(?1,?2,?3,?4,?5,?6,?7,?8)",
        params![
            article.id,
            issue_num,
            article.story.title,
            article.story.lead,
            normalize_status(&article.status),
            cut(note, 240),
            serde_json::to_string(article)?,
            now
        ],
    )?;
    Ok(d.last_insert_rowid())
}

pub fn list_revisions(article_id: &str, limit: usize) -> Result<Vec<RevisionSummary>> {
    let d = db()?;
    let mut st = d.prepare(
        "SELECT id,article_id,issue_num,title,status,note,created_at FROM article_revisions WHERE article_id=? ORDER BY id DESC LIMIT ?",
    )?;
    let rows = st
        .query_map(params![article_id, limit as i64], |r| {
            Ok(RevisionSummary {
                id: r.get(0)?,
                article_id: r.get(1)?,
                issue_num: r.get(2)?,
                title: r.get(3)?,
                status: r.get(4)?,
                note: r.get(5)?,
                created_at: r.get(6)?,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

pub fn get_revision_article(rev_id: i64) -> Result<Option<(i64, Article)>> {
    let d = db()?;
    let row: Option<(i64, String)> = d
        .query_row(
            "SELECT issue_num, doc FROM article_revisions WHERE id=?",
            [rev_id],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .optional()?;
    row.map(|(num, raw)| Ok((num, serde_json::from_str(&raw)?)))
        .transpose()
}

fn preview_secret() -> String {
    if let Ok(c) = config()
        && !c.server.token.trim().is_empty()
    {
        return c.server.token;
    }
    let path = Path::new("var/preview.key");
    if let Ok(s) = fs::read_to_string(path)
        && !s.trim().is_empty()
    {
        return s.trim().to_owned();
    }
    let key = digest(&format!(
        "porf-preview-{}",
        Local::now().timestamp_nanos_opt().unwrap_or(0)
    ));
    let _ = atomic::write(
        path,
        key.as_bytes(),
        atomic::Options {
            mode: Some(0o600),
            ..Default::default()
        },
    );
    key
}

/// Подписанный HMAC-токен для приватной ссылки предпросмотра черновика `/preview/{id}/{sig}`.
pub fn preview_token(article_id: &str) -> String {
    let secret = preview_secret();
    let mac = ops::hmac_sha256(
        secret.as_bytes(),
        format!("preview:{article_id}").as_bytes(),
    );
    mac.iter().take(12).map(|b| format!("{b:02x}")).collect()
}

pub fn verify_preview_token(article_id: &str, token: &str) -> bool {
    let expected = preview_token(article_id);
    if expected.len() != token.len() {
        return false;
    }
    let mut diff = 0u8;
    for (a, b) in expected.bytes().zip(token.bytes()) {
        diff |= a ^ b;
    }
    diff == 0
}

/// Автоматически переводит отложенные (`scheduled`) статьи, чей `publish_at <= now`, в `published`.
pub fn publish_due_scheduled() -> Result<usize> {
    let now_iso = Local::now().format("%Y-%m-%dT%H:%M").to_string();
    let d = db()?;
    let mut st = d.prepare(
        "SELECT id, issue_num FROM articles WHERE status='scheduled' AND publish_at<>'' AND publish_at<=?",
    )?;
    let due: Vec<(String, i64)> = st
        .query_map([&now_iso], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    drop(st);
    let mut count = 0usize;
    for (id, num) in due {
        let Some(mut issue) = get_issue(num)? else {
            continue;
        };
        let old = serde_json::to_string(&issue)?;
        if let Some(a) = issue.articles.iter_mut().find(|a| a.id == id) {
            let _ = save_revision(&d, num, a, "Автопубликация по расписанию");
            a.status = "published".into();
            a.updated_at = Local::now().format("%Y-%m-%d %H:%M").to_string();
        }
        if replace_issue(num, &old, &issue).is_ok() {
            info!(
                "cms",
                "Опубликована по расписанию статья {id} (выпуск №{num})"
            );
            count += 1;
        }
    }
    Ok(count)
}

/// Построчный визуальный diff двух текстов (безопасный HTML для редактора ревизий).
pub fn diff_lines_html(old_text: &str, new_text: &str) -> String {
    let a: Vec<&str> = old_text.lines().collect();
    let b: Vec<&str> = new_text.lines().collect();
    let mut out = String::from(r#"<pre class="rev-diff">"#);
    let max_len = a.len().max(b.len());
    let mut changes = 0usize;
    for i in 0..max_len {
        match (a.get(i), b.get(i)) {
            (Some(la), Some(lb)) if la == lb => {
                let _ = writeln!(out, r#"<span class="diff-ctx">  {}</span>"#, esc(la));
            }
            (Some(la), Some(lb)) => {
                changes += 1;
                let _ = writeln!(out, r#"<span class="diff-del">- {}</span>"#, esc(la));
                let _ = writeln!(out, r#"<span class="diff-add">+ {}</span>"#, esc(lb));
            }
            (Some(la), None) => {
                changes += 1;
                let _ = writeln!(out, r#"<span class="diff-del">- {}</span>"#, esc(la));
            }
            (None, Some(lb)) => {
                changes += 1;
                let _ = writeln!(out, r#"<span class="diff-add">+ {}</span>"#, esc(lb));
            }
            (None, None) => {}
        }
    }
    if changes == 0 {
        out.push_str(r#"<span class="diff-ctx">Текст идентичен текущей версии.</span>"#);
    }
    out.push_str("</pre>");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diff_lines_renders_additions_and_removals() {
        let html = diff_lines_html("Строка 1\nСтарый текст\n", "Строка 1\nНовый текст\n");
        assert!(html.contains("diff-ctx"));
        assert!(html.contains("- Старый текст"));
        assert!(html.contains("+ Новый текст"));
    }
}
