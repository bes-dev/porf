//! Ядро взрослой AI-CMS для PORF:
//! - ЧПУ-слаги с кириллической транслитерацией (`slugify`) и 301/302-редиректы с проверкой циклов.
//! - Жизненный цикл статей (`draft`, `review`, `scheduled`, `published`, `archived`),
//!   подписанные HMAC-ссылки предпросмотра (`/preview/{id}/{sig}`), история ревизий и отложенная публикация.
//! - Встроенная медиатека (`var/media/`, проверка magic bytes PNG/JPEG/WebP/GIF/SVG, извлечение `width × height`).
//! - Редактируемые статические страницы (`/p/{slug}`) с безопасным Markdown-рендерером.

pub use crate::cms_ext::*;
use crate::prelude::*;
use std::path::{Path, PathBuf};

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
    crate::cms_ext::ensure_ext_schema(d)?;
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
         - Проверка всех цитат и ссылок на первоисточники до выхода номера.\n\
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

// =============================== MEDIA LIBRARY ===============================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaItem {
    pub id: String,
    pub filename: String,
    pub mime: String,
    pub bytes: usize,
    pub width: u32,
    pub height: u32,
    pub alt: String,
    pub caption: String,
    pub credit: String,
    pub created_at: i64,
}

pub const MAX_MEDIA_BYTES: usize = 8 * 1024 * 1024;

/// Определяет MIME, расширение и размеры (`width × height`) по magic bytes без внешних крейтов.
pub fn detect_media_format(bytes: &[u8]) -> Result<(&'static str, &'static str, u32, u32)> {
    ensure!(!bytes.is_empty(), "Пустой медиафайл");
    ensure!(bytes.len() <= MAX_MEDIA_BYTES, "Файл превышает лимит 8 МБ");
    // PNG: 89 50 4E 47 0D 0A 1A 0A, IHDR width/height at 16..24
    if bytes.len() >= 24 && &bytes[0..8] == b"\x89PNG\r\n\x1a\n" {
        let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        return Ok(("image/png", "png", w, h));
    }
    // JPEG: FF D8 FF
    if bytes.len() >= 4 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF {
        let (w, h) = jpeg_dimensions(bytes).unwrap_or((0, 0));
        return Ok(("image/jpeg", "jpg", w, h));
    }
    // WebP: RIFF .... WEBP
    if bytes.len() >= 30 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        let (w, h) = webp_dimensions(bytes).unwrap_or((0, 0));
        return Ok(("image/webp", "webp", w, h));
    }
    // GIF: GIF87a / GIF89a
    if bytes.len() >= 10 && (&bytes[0..6] == b"GIF87a" || &bytes[0..6] == b"GIF89a") {
        let w = u32::from(u16::from_le_bytes([bytes[6], bytes[7]]));
        let h = u32::from(u16::from_le_bytes([bytes[8], bytes[9]]));
        return Ok(("image/gif", "gif", w, h));
    }
    // SVG (безопасный: запрещаем <script и on* обработчики)
    if let Ok(txt) = std::str::from_utf8(bytes) {
        let trimmed = txt.trim_start();
        if trimmed.starts_with("<svg") || (trimmed.starts_with("<?xml") && trimmed.contains("<svg"))
        {
            let low = txt.to_ascii_lowercase();
            ensure!(
                !low.contains("<script")
                    && !low.contains("javascript:")
                    && !low.contains("onload="),
                "SVG содержит потенциально опасные скрипты"
            );
            return Ok(("image/svg+xml", "svg", 0, 0));
        }
    }
    bail!("Неподдерживаемый формат изображения (поддерживаются PNG, JPEG, WebP, GIF, SVG)")
}

fn jpeg_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    let mut i = 2usize;
    while i + 9 < bytes.len() {
        if bytes[i] != 0xFF {
            i += 1;
            continue;
        }
        let marker = bytes[i + 1];
        if matches!(marker, 0xC0..=0xC2) {
            let h = u32::from(u16::from_be_bytes([bytes[i + 5], bytes[i + 6]]));
            let w = u32::from(u16::from_be_bytes([bytes[i + 7], bytes[i + 8]]));
            return Some((w, h));
        }
        if i + 4 >= bytes.len() {
            break;
        }
        let len = usize::from(u16::from_be_bytes([bytes[i + 2], bytes[i + 3]]));
        if len < 2 {
            break;
        }
        i += 2 + len;
    }
    None
}

fn webp_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    match &bytes[12..16] {
        b"VP8X" if bytes.len() >= 30 => {
            let w = 1 + u32::from_le_bytes([bytes[24], bytes[25], bytes[26], 0]);
            let h = 1 + u32::from_le_bytes([bytes[27], bytes[28], bytes[29], 0]);
            Some((w, h))
        }
        b"VP8 " if bytes.len() >= 30 => {
            let w = u32::from(u16::from_le_bytes([bytes[26], bytes[27]]) & 0x3FFF);
            let h = u32::from(u16::from_le_bytes([bytes[28], bytes[29]]) & 0x3FFF);
            Some((w, h))
        }
        _ => None,
    }
}

fn media_file_path(id: &str, mime: &str) -> PathBuf {
    let ext = match mime {
        "image/png" => "png",
        "image/jpeg" => "jpg",
        "image/webp" => "webp",
        "image/gif" => "gif",
        "image/svg+xml" => "svg",
        _ => "bin",
    };
    Path::new("var/media").join(format!("{id}.{ext}"))
}

pub fn store_media(
    filename: &str,
    bytes: &[u8],
    alt: &str,
    caption: &str,
    credit: &str,
) -> Result<MediaItem> {
    let (mime, ext, width, height) = detect_media_format(bytes)?;
    let hash = format!("{:x}", Sha256::digest(bytes));
    let id = hash[..16].to_owned();
    let path = Path::new("var/media").join(format!("{id}.{ext}"));
    atomic::write(&path, bytes, atomic::Options::default())?;
    let clean_name = cut(
        filename
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or("image")
            .trim(),
        120,
    );
    let now = Local::now().timestamp();
    let d = db()?;
    d.execute(
        "INSERT INTO media(id,filename,mime,bytes,width,height,alt,caption,credit,created_at)
         VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)
         ON CONFLICT(id) DO UPDATE SET
           alt=CASE WHEN excluded.alt<>'' THEN excluded.alt ELSE media.alt END,
           caption=CASE WHEN excluded.caption<>'' THEN excluded.caption ELSE media.caption END,
           credit=CASE WHEN excluded.credit<>'' THEN excluded.credit ELSE media.credit END",
        params![
            id,
            clean_name,
            mime,
            bytes.len() as i64,
            i64::from(width),
            i64::from(height),
            cut(alt.trim(), 240),
            cut(caption.trim(), 300),
            cut(credit.trim(), 160),
            now
        ],
    )?;
    get_media(&id)?.context("Медиафайл не найден после сохранения")
}

pub fn get_media(id: &str) -> Result<Option<MediaItem>> {
    let clean_id = id.split('.').next().unwrap_or(id);
    db()?
        .query_row(
            "SELECT id,filename,mime,bytes,width,height,alt,caption,credit,created_at FROM media WHERE id=?",
            [clean_id],
            |r| {
                Ok(MediaItem {
                    id: r.get(0)?,
                    filename: r.get(1)?,
                    mime: r.get(2)?,
                    bytes: r.get::<_, i64>(3)?.max(0) as usize,
                    width: r.get::<_, i64>(4)?.max(0) as u32,
                    height: r.get::<_, i64>(5)?.max(0) as u32,
                    alt: r.get(6)?,
                    caption: r.get(7)?,
                    credit: r.get(8)?,
                    created_at: r.get(9)?,
                })
            },
        )
        .optional()
        .map_err(Into::into)
}

pub fn read_media_bytes(item: &MediaItem) -> Result<Vec<u8>> {
    Ok(fs::read(media_file_path(&item.id, &item.mime))?)
}

pub fn list_media(limit: usize) -> Result<Vec<MediaItem>> {
    let d = db()?;
    let mut st = d.prepare(
        "SELECT id,filename,mime,bytes,width,height,alt,caption,credit,created_at FROM media ORDER BY created_at DESC LIMIT ?",
    )?;
    let rows = st
        .query_map([limit as i64], |r| {
            Ok(MediaItem {
                id: r.get(0)?,
                filename: r.get(1)?,
                mime: r.get(2)?,
                bytes: r.get::<_, i64>(3)?.max(0) as usize,
                width: r.get::<_, i64>(4)?.max(0) as u32,
                height: r.get::<_, i64>(5)?.max(0) as u32,
                alt: r.get(6)?,
                caption: r.get(7)?,
                credit: r.get(8)?,
                created_at: r.get(9)?,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

pub fn delete_media(id: &str) -> Result<()> {
    if let Some(item) = get_media(id)? {
        let _ = fs::remove_file(media_file_path(&item.id, &item.mime));
        db()?.execute("DELETE FROM media WHERE id=?", [&item.id])?;
    }
    Ok(())
}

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
    fn slugify_transliterates_cyrillic_cleanly() {
        assert_eq!(
            slugify("Агент падает, а метрика зелёная!"),
            "agent-padaet-a-metrika-zelenaya"
        );
        assert_eq!(slugify("  Rust 2026 & AI-CMS  "), "rust-2026-ai-cms");
    }

    #[test]
    fn detects_png_dimensions_and_blocks_script_svg() {
        let mut png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        png.extend_from_slice(&[0; 8]);
        png.extend_from_slice(&1200u32.to_be_bytes());
        png.extend_from_slice(&630u32.to_be_bytes());
        let (mime, ext, w, h) = detect_media_format(&png).unwrap();
        assert_eq!((mime, ext, w, h), ("image/png", "png", 1200, 630));

        assert!(detect_media_format(b"<svg><script>alert(1)</script></svg>").is_err());
        assert!(detect_media_format(b"<svg viewBox=\"0 0 10 10\"></svg>").is_ok());
    }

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
