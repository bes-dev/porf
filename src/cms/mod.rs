//! Ядро взрослой AI-CMS для PORF (модульная структура: redirects, lifecycle, media, pages, taxonomy, access).

mod access;
mod agent;
mod knowledge;
mod lifecycle;
mod living;
mod media;
mod pages;
mod pitches;
mod taxonomy;

pub use access::*;
pub use agent::*;
pub use knowledge::*;
pub use lifecycle::*;
pub use living::*;
pub use media::*;
pub use pages::*;
pub use pitches::*;
pub use taxonomy::*;

use crate::prelude::*;

pub const VALID_STATUSES: &[&str] = &["published", "draft", "review", "scheduled", "archived"];

/// Нормализует статус статьи (`""` трактуется как `"published"` для обратной совместимости).
pub fn normalize_status(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "draft" => "draft",
        "review" => "review",
        "scheduled" => "scheduled",
        "archived" => "archived",
        _ => "published",
    }
}

pub fn is_public_status(raw: &str) -> bool {
    normalize_status(raw) == "published"
}

/// Транслитерирует кириллицу и произвольный текст в чистый SEO-слаг (до 80 символов).
pub fn slugify(raw: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in raw.chars() {
        let piece: &str = match ch.to_ascii_lowercase() {
            'a'..='z' | '0'..='9' => {
                out.push(ch.to_ascii_lowercase());
                prev_dash = false;
                if out.len() >= 80 {
                    break;
                }
                continue;
            }
            _ => match ch.to_lowercase().next().unwrap_or(ch) {
                'а' => "a",
                'б' => "b",
                'в' => "v",
                'г' => "g",
                'д' => "d",
                'е' | 'ё' => "e",
                'ж' => "zh",
                'з' => "z",
                'и' | 'й' => "i",
                'к' => "k",
                'л' => "l",
                'м' => "m",
                'н' => "n",
                'о' => "o",
                'п' => "p",
                'р' => "r",
                'с' => "s",
                'т' => "t",
                'у' => "u",
                'ф' => "f",
                'х' => "h",
                'ц' => "ts",
                'ч' => "ch",
                'ш' => "sh",
                'щ' => "shch",
                'ъ' | 'ь' => "",
                'ы' => "y",
                'э' => "e",
                'ю' => "yu",
                'я' => "ya",
                _ => {
                    if !out.is_empty() && !prev_dash {
                        out.push('-');
                        prev_dash = true;
                    }
                    continue;
                }
            },
        };
        if !piece.is_empty() {
            out.push_str(piece);
            prev_dash = false;
            if out.len() >= 80 {
                break;
            }
        }
    }
    let trimmed = out.trim_matches('-').to_owned();
    if trimmed.is_empty() {
        "post".into()
    } else {
        trimmed
    }
}

/// Подбирает уникальный слаг статьи в таблице `articles`, добавляя суффикс `-2`, `-3` при коллизии.
pub fn unique_article_slug(d: &Connection, article_id: &str, preferred: &str) -> String {
    let base = slugify(preferred);
    for suffix in 0..50usize {
        let cand = if suffix == 0 {
            base.clone()
        } else {
            format!("{base}-{}", suffix + 1)
        };
        let conflict: Option<String> = d
            .query_row(
                "SELECT id FROM articles WHERE slug=? AND id<>? LIMIT 1",
                params![cand, article_id],
                |r| r.get(0),
            )
            .optional()
            .unwrap_or(None);
        if conflict.is_none() {
            return cand;
        }
    }
    format!("{base}-{}", &article_id[..article_id.len().min(6)])
}

/// Создаёт таблицы взрослой CMS и мигрирует колонки `articles`.
pub fn ensure_schema(d: &Connection) -> Result<()> {
    d.execute_batch(
        "CREATE TABLE IF NOT EXISTS redirects(
            from_path TEXT PRIMARY KEY,
            to_path TEXT NOT NULL,
            code INTEGER NOT NULL DEFAULT 301,
            created_at INTEGER NOT NULL,
            note TEXT NOT NULL DEFAULT ''
        );
        CREATE TABLE IF NOT EXISTS article_revisions(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            article_id TEXT NOT NULL,
            issue_num INTEGER NOT NULL,
            title TEXT NOT NULL,
            lead TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'published',
            note TEXT NOT NULL DEFAULT '',
            doc TEXT NOT NULL,
            created_at INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_art_rev_article ON article_revisions(article_id, id DESC);
        CREATE TABLE IF NOT EXISTS media(
            id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            mime TEXT NOT NULL,
            bytes INTEGER NOT NULL,
            width INTEGER NOT NULL DEFAULT 0,
            height INTEGER NOT NULL DEFAULT 0,
            alt TEXT NOT NULL DEFAULT '',
            caption TEXT NOT NULL DEFAULT '',
            credit TEXT NOT NULL DEFAULT '',
            created_at INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS pages(
            slug TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            body_md TEXT NOT NULL,
            show_in_nav INTEGER NOT NULL DEFAULT 1,
            updated_at INTEGER NOT NULL
        );",
    )?;
    for sql in [
        "ALTER TABLE articles ADD COLUMN slug TEXT NOT NULL DEFAULT ''",
        "ALTER TABLE articles ADD COLUMN status TEXT NOT NULL DEFAULT 'published'",
        "ALTER TABLE articles ADD COLUMN publish_at TEXT NOT NULL DEFAULT ''",
        "ALTER TABLE articles ADD COLUMN hero_media TEXT NOT NULL DEFAULT ''",
        "ALTER TABLE articles ADD COLUMN seo_title TEXT NOT NULL DEFAULT ''",
        "ALTER TABLE articles ADD COLUMN seo_description TEXT NOT NULL DEFAULT ''",
        "CREATE INDEX IF NOT EXISTS articles_slug ON articles(slug)",
        "CREATE INDEX IF NOT EXISTS articles_status ON articles(status)",
    ] {
        let _ = d.execute(sql, []);
    }
    seed_default_pages(d)?;
    backfill_slugs(d)?;
    taxonomy::ensure_ext_schema(d)?;
    agent::ensure_agent_schema(d)?;
    living::ensure_living_schema(d)?;
    knowledge::ensure_knowledge_schema(d)?;
    pitches::ensure_pitches_schema(d)?;
    Ok(())
}

fn seed_default_pages(d: &Connection) -> Result<()> {
    let count: i64 = d
        .query_row("SELECT count(*) FROM pages", [], |r| r.get(0))
        .unwrap_or(0);
    if count > 0 {
        return Ok(());
    }
    let now = Local::now().timestamp();
    let about_md = format!(
        "## О редакции {NAME}\n\n\
         {NAME} — независимое исследовательское издание, работающее поверх верифицируемого конвейера **Millwright**.\n\n\
         Каждый материал опирается на первоисточники, сохраняемые в локальном Source Vault, и проходит автоматическую проверку дословности цитат перед публикацией.\n\n\
         ### Как мы работаем\n\n\
         - Сбор первичных сигналов, научных статей и официальных релизов в Пульсе.\n\
         - Проверка всех цитат и ссылок на первоисточники перед публикацией.\n\
         - Прозрачный журнал исправлений (`corrections`) на каждой статье."
    );
    let policy_md = "\
## Редакционная политика и проверка фактов

### 1. Приоритет первоисточников
Каждый ключевой тезис должен опираться на дословную цитату из первоисточника — научной работы, официальной документации, отчёта или публичного заявления.

### 2. Политика исправлений
Если после публикации обнаружена неточность, редакция вносит правку и публикует датированную заметку в блоке «Исправления» в шапке статьи. Предыдущие ревизии сохраняются в архиве редакции.

### 3. Прозрачность автоматизации
Сбор, фактчекинг и верстка выполняются детерминированным графом с жёстким аудитом ссылок и человеческим контролем на финальном этапе.";

    d.execute(
        "INSERT OR IGNORE INTO pages(slug,title,description,body_md,show_in_nav,updated_at) VALUES(?1,?2,?3,?4,1,?5)",
        params!["about", "О редакции", "Миссия и устройство издания", about_md, now],
    )?;
    d.execute(
        "INSERT OR IGNORE INTO pages(slug,title,description,body_md,show_in_nav,updated_at) VALUES(?1,?2,?3,?4,1,?5)",
        params![
            "editorial-policy",
            "Редакционная политика",
            "Стандарты фактчекинга и исправлений",
            policy_md,
            now
        ],
    )?;
    Ok(())
}

fn backfill_slugs(d: &Connection) -> Result<()> {
    let mut stmt =
        d.prepare("SELECT id, title FROM articles WHERE slug='' ORDER BY issue_num ASC, pos ASC")?;
    let rows: Vec<(String, String)> = stmt
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    drop(stmt);
    for (id, title) in rows {
        let sl = unique_article_slug(d, &id, &title);
        let _ = d.execute("UPDATE articles SET slug=? WHERE id=?", params![sl, id]);
    }
    Ok(())
}

// =============================== REDIRECTS ===============================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RedirectRule {
    pub from_path: String,
    pub to_path: String,
    pub code: u16,
    pub created_at: i64,
    pub note: String,
}

fn norm_path(p: &str) -> Result<String> {
    let t = p.trim();
    ensure!(t.starts_with('/'), "Путь редиректа должен начинаться с '/'");
    ensure!(
        !t.contains(' ') && !t.contains('\n'),
        "Некорректный путь редиректа"
    );
    let clean = if t.len() > 1 {
        t.trim_end_matches('/').to_owned()
    } else {
        t.to_owned()
    };
    Ok(clean)
}

pub fn lookup_redirect(path: &str) -> Option<(String, u16)> {
    let d = db().ok()?;
    let norm = if path.len() > 1 {
        path.trim_end_matches('/')
    } else {
        path
    };
    d.query_row(
        "SELECT to_path, code FROM redirects WHERE from_path=?",
        [norm],
        |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? as u16)),
    )
    .optional()
    .ok()
    .flatten()
}

/// Добавляет 301/302-редирект, блокируя петли и цепочки длиннее 5 переходов.
pub fn add_redirect(from_raw: &str, to_raw: &str, code: u16, note: &str) -> Result<RedirectRule> {
    let from = norm_path(from_raw)?;
    let to = norm_path(to_raw)?;
    ensure!(from != to, "Редирект на самого себя запрещён ({from})");
    ensure!(
        matches!(code, 301 | 302 | 307 | 308),
        "Код должен быть 301/302/307/308"
    );

    let d = db()?;
    // Проверка циклов: идём по существующим редиректам от `to`.
    let mut cur = to.clone();
    for _ in 0..6 {
        if cur == from {
            bail!("Обнаружен цикл редиректов: {from} -> ... -> {from}");
        }
        let next: Option<String> = d
            .query_row(
                "SELECT to_path FROM redirects WHERE from_path=?",
                [&cur],
                |r| r.get(0),
            )
            .optional()?;
        match next {
            Some(n) => cur = n,
            None => break,
        }
    }
    let now = Local::now().timestamp();
    d.execute(
        "INSERT INTO redirects(from_path,to_path,code,created_at,note) VALUES(?1,?2,?3,?4,?5)
         ON CONFLICT(from_path) DO UPDATE SET to_path=excluded.to_path, code=excluded.code, created_at=excluded.created_at, note=excluded.note",
        params![from, to, i64::from(code), now, cut(note.trim(), 200)],
    )?;
    Ok(RedirectRule {
        from_path: from,
        to_path: to,
        code,
        created_at: now,
        note: note.trim().to_owned(),
    })
}

pub fn remove_redirect(from_path: &str) -> Result<()> {
    db()?.execute("DELETE FROM redirects WHERE from_path=?", [from_path])?;
    Ok(())
}

pub fn list_redirects() -> Result<Vec<RedirectRule>> {
    let d = db()?;
    let mut st = d.prepare(
        "SELECT from_path,to_path,code,created_at,note FROM redirects ORDER BY created_at DESC LIMIT 200",
    )?;
    let rows = st
        .query_map([], |r| {
            Ok(RedirectRule {
                from_path: r.get(0)?,
                to_path: r.get(1)?,
                code: r.get::<_, i64>(2)? as u16,
                created_at: r.get(3)?,
                note: r.get(4)?,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slugify_transliterates_cyrillic_cleanly() {
        assert_eq!(
            slugify("Агент падает, а метрика зелёная!"),
            "agent-padaet-a-metrika-zelenaya"
        );
        assert_eq!(slugify("  Rust 2026 & AI-CMS  "), "rust-2026-ai-cms");
    }
}
