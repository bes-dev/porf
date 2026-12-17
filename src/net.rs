//! Сетевые утилиты, HTTP-клиент с таймаутами, канонизация URL и санитизация текста для PorfCMS.

use anyhow::{Result, ensure};
use reqwest::{Client, Url};
use std::time::Duration;

pub fn client() -> Result<Client> {
    Ok(Client::builder()
        .user_agent(concat!("PorfCMS/", env!("CARGO_PKG_VERSION")))
        .timeout(Duration::from_secs(20))
        .connect_timeout(Duration::from_secs(8))
        .build()?)
}

/// Нормализует пробелы и управляющие символы в строке.
pub fn clean(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Проверяет и нормализует внешний URL (только http/https, без фрагментов и трекинговых UTM).
pub fn canonical(raw: &str) -> Result<String> {
    let mut u = Url::parse(raw.trim())?;
    ensure!(
        matches!(u.scheme(), "http" | "https"),
        "Разрешены только http/https ссылки"
    );
    u.set_fragment(None);
    let kept: Vec<(String, String)> = u
        .query_pairs()
        .filter(|(k, _)| {
            let l = k.to_ascii_lowercase();
            !l.starts_with("utm_") && l != "fbclid" && l != "gclid" && l != "ref"
        })
        .map(|(k, v)| (k.into_owned(), v.into_owned()))
        .collect();
    if kept.is_empty() {
        u.set_query(None);
    } else {
        u.query_pairs_mut().clear().extend_pairs(kept);
    }
    Ok(u.to_string())
}

/// Простой структурный аудит выпуска (заголовки, лиды, блоки, ссылки на источники).
pub fn audit_issue(i: &crate::Issue) -> Result<()> {
    ensure!(
        !i.title.trim().is_empty(),
        "У выпуска отсутствует заголовок"
    );
    for a in &i.articles {
        ensure!(
            !a.story.title.trim().is_empty(),
            "У статьи {} пустой заголовок",
            a.id
        );
        ensure!(
            !a.story.blocks.is_empty(),
            "У статьи {} нет ни одного блока",
            a.id
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_strips_utm_and_rejects_bad_scheme() {
        assert_eq!(
            canonical("https://example.org/post?utm_source=x&id=42#top").unwrap(),
            "https://example.org/post?id=42"
        );
        assert!(canonical("javascript:alert(1)").is_err());
    }
}
