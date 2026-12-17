//! Встроенная медиатека PORF (`var/media/`, проверка magic bytes PNG/JPEG/WebP/GIF/SVG, извлечение размеров и CLS-safe рендер).

use super::*;
use std::path::{Path, PathBuf};

/// Декодирует стандартный или URL-safe Base64 (включая `data:...;base64,...` префикс).
pub fn decode_base64(raw: &str) -> Result<Vec<u8>> {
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

pub fn render_media_figure(item: &MediaItem) -> String {
    let dims = if item.width > 0 && item.height > 0 {
        format!(r#" width="{}" height="{}""#, item.width, item.height)
    } else {
        String::new()
    };
    let cap = match (item.caption.is_empty(), item.credit.is_empty()) {
        (true, true) => String::new(),
        (false, true) => format!("<figcaption>{}</figcaption>", esc(&item.caption)),
        (true, false) => format!("<figcaption>Источник: {}</figcaption>", esc(&item.credit)),
        (false, false) => format!(
            "<figcaption>{} · <span>{}</span></figcaption>",
            esc(&item.caption),
            esc(&item.credit)
        ),
    };
    format!(
        r#"<figure class="media-fig"><img src="/media/{}" alt="{}"{dims} loading="lazy" decoding="async">{cap}</figure>"#,
        esc(&item.id),
        esc(&item.alt),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn media_figure_includes_cls_dimensions_and_lazy() {
        let m = MediaItem {
            id: "abc123".into(),
            filename: "hero.png".into(),
            mime: "image/png".into(),
            bytes: 1200,
            width: 1200,
            height: 630,
            alt: "График".into(),
            caption: "Динамика".into(),
            credit: "PORF".into(),
            created_at: 0,
        };
        let fig = render_media_figure(&m);
        assert!(fig.contains(r#"width="1200" height="630""#));
        assert!(fig.contains(r#"loading="lazy""#));
        assert!(fig.contains("Динамика"));
    }
}
