//! Язык интерфейса. Шаблоны пишутся по-русски, а готовая страница переводится по словарю
//! целыми подписями: текстовый узел или значение атрибута. Ключ словаря может содержать
//! места `{1}`, `{2}`…: «Проверка {1} · получено ответов {2}». Подставленные значения
//! переводятся тем же словарём, поэтому дата внутри фразы тоже переводится. Место `{1#}`
//! принимает только число. Текст, склеенный разделителями ( · , — , / ), переводится
//! по частям.
use super::*;
use std::{
    collections::{BTreeMap, HashMap},
    sync::LazyLock,
};

/// Встроенные словари по коду языка из `[publication] lang`.
const BUILT_IN: [(&str, &str); 1] = [("en", include_str!("../web/i18n/en.toml"))];
const SEPARATORS: [&str; 3] = [" · ", " \u{a0} / \u{a0} ", " — "];

#[derive(Default, Serialize)]
pub struct Dictionary {
    exact: HashMap<String, String>,
    /// Ключи с местами, длинные первыми: более точный шаблон важнее общего.
    patterns: Vec<(String, String)>,
}
impl Dictionary {
    fn current() -> Self {
        static BASE: LazyLock<HashMap<&str, BTreeMap<String, String>>> = LazyLock::new(|| {
            BUILT_IN
                .iter()
                .map(|(lang, raw)| (*lang, toml::from_str(raw).expect("словарь интерфейса")))
                .collect()
        });
        let p = profile::get();
        let mut all = BASE.get(p.lang.as_str()).cloned().unwrap_or_default();
        all.extend(p.labels);
        let (mut patterns, exact): (Vec<_>, Vec<_>) =
            all.into_iter().partition(|(k, _)| k.contains('{'));
        patterns.sort_by_key(|(k, _)| std::cmp::Reverse(k.len()));
        Self {
            exact: exact.into_iter().collect(),
            patterns,
        }
    }
    fn say(&self, text: &str, depth: u8) -> Option<String> {
        if let Some(t) = self.exact.get(text) {
            return Some(t.clone());
        }
        if depth == 0 {
            return None;
        }
        for (key, value) in &self.patterns {
            if let Some(caps) = fill(key, text) {
                let mut out = value.clone();
                for (i, c) in caps.iter().enumerate() {
                    let c = self.say(c, depth - 1).unwrap_or_else(|| (*c).to_owned());
                    out = out.replace(&format!("{{{}}}", i + 1), &c);
                }
                return Some(out);
            }
        }
        SEPARATORS.iter().find_map(|sep| {
            let parts: Vec<&str> = text.split(sep).collect();
            let done: Vec<_> = parts.iter().map(|p| self.say(p, depth - 1)).collect();
            (parts.len() > 1 && done.iter().any(Option::is_some)).then(|| {
                parts
                    .iter()
                    .zip(done)
                    .map(|(p, t)| t.unwrap_or_else(|| (*p).to_owned()))
                    .collect::<Vec<_>>()
                    .join(sep)
            })
        })
    }
}
/// Значения на местах ключа в тексте или None, если текст под ключ не подходит.
fn fill<'a>(key: &str, text: &'a str) -> Option<Vec<&'a str>> {
    let (mut literals, mut numeric) = (vec![], vec![]);
    let mut rest = key;
    while let Some(a) = rest.find('{') {
        let b = a + rest[a..].find('}')?;
        literals.push(&rest[..a]);
        numeric.push(rest[..b].ends_with('#'));
        rest = &rest[b + 1..];
    }
    literals.push(rest);
    let mut t = text.strip_prefix(literals[0])?;
    let mut caps = vec![];
    for (i, lit) in literals.iter().enumerate().skip(1) {
        let end = if i == literals.len() - 1 {
            t.strip_suffix(lit)?.len()
        } else {
            t.find(lit).filter(|_| !lit.is_empty())?
        };
        let cap = &t[..end];
        let number = |c: char| c.is_ascii_digit() || ".,:/ \u{a0}-".contains(c);
        if cap.is_empty() || numeric[i - 1] && !cap.chars().all(number) {
            return None;
        }
        caps.push(cap);
        t = &t[end + lit.len()..];
    }
    Some(caps)
}
fn plain(s: &str) -> String {
    s.replace("&nbsp;", "\u{a0}")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&amp;", "&")
}
fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}
/// Перевод одной подписи вне страницы: письма, сообщения бота.
pub fn say(text: &str) -> String {
    Dictionary::current()
        .say(text, 3)
        .unwrap_or_else(|| text.to_owned())
}
/// Словарь для скрипта страницы: подписи, которые он вставляет на лету.
pub fn script() -> String {
    serde_json::to_string(&Dictionary::current()).unwrap_or_else(|_| "{}".into())
}
/// Переводит текстовые узлы и подписи в атрибутах; скрипты и стили не трогает.
pub fn page(html: String) -> String {
    let d = Dictionary::current();
    if d.exact.is_empty() && d.patterns.is_empty() {
        return html;
    }
    let node = |raw: &str| {
        let text = raw.trim();
        match d.say(&plain(text), 3).filter(|_| !text.is_empty()) {
            Some(t) => raw.replacen(text, &esc(&t), 1),
            None => raw.to_owned(),
        }
    };
    let mut out = String::with_capacity(html.len());
    let mut rest = html.as_str();
    while let Some(lt) = rest.find('<') {
        out.push_str(&node(&rest[..lt]));
        let tail = &rest[lt..];
        let gt = tail.find('>').map_or(tail.len(), |i| i + 1);
        let mut tag = tail[..gt].to_owned();
        for name in ["placeholder", "aria-label", "title", "alt"] {
            let open = format!(" {name}=\"");
            if let Some(a) = tag.find(&open).map(|a| a + open.len())
                && let Some(len) = tag[a..].find('"')
                && let Some(t) = d.say(&plain(&tag[a..a + len]), 3)
            {
                tag.replace_range(a..a + len, &esc(&t));
            }
        }
        out.push_str(&tag);
        rest = &tail[gt..];
        for raw in ["<script", "<style"] {
            if tag.starts_with(raw) {
                let end = rest
                    .find(&format!("</{}>", &raw[1..]))
                    .unwrap_or(rest.len());
                out.push_str(&rest[..end]);
                rest = &rest[end..];
            }
        }
    }
    out.push_str(&node(rest));
    out
}
/// Русское число с существительным: plural(3, ["источник", "источника", "источников"]).
pub fn plural(n: usize, forms: [&str; 3]) -> String {
    let form = match (n % 10, n % 100) {
        (1, x) if x != 11 => forms[0],
        (2..=4, x) if !(12..=14).contains(&x) => forms[1],
        _ => forms[2],
    };
    format!("{n} {form}")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn built_in_dictionaries_parse_and_every_pattern_has_text() {
        for (lang, raw) in BUILT_IN {
            let d: BTreeMap<String, String> = toml::from_str(raw).unwrap();
            for key in d.keys().filter(|k| k.contains('{')) {
                let sample = (1..10).fold(key.clone(), |k, n| {
                    k.replace(&format!("{{{n}#}}"), "7")
                        .replace(&format!("{{{n}}}"), "x")
                });
                assert!(fill(key, &sample).is_some(), "{lang}: {key}");
            }
        }
    }
    #[test]
    fn phrases_dates_and_parts_are_translated() {
        let d = Dictionary {
            exact: [("Пульс", "Pulse"), ("17 декабря 2026", "December 17, 2026")]
                .map(|(a, b)| (a.to_owned(), b.to_owned()))
                .into(),
            patterns: vec![
                ("Выпуск № {1} / {2}".into(), "Issue {1} / {2}".into()),
                ("{1#} мин чтения".into(), "{1} min read".into()),
                ("{1#}м".into(), "{1}m".into()),
            ],
        };
        assert_eq!(
            d.say("Выпуск № 001 / 17 декабря 2026", 3).unwrap(),
            "Issue 001 / December 17, 2026"
        );
        assert_eq!(d.say("Пульс · ORBIT", 3).unwrap(), "Pulse · ORBIT");
        assert_eq!(d.say("34 мин чтения", 3).unwrap(), "34 min read");
        assert!(d.say("Нечто", 3).is_none());
        assert_eq!(d.say("8м", 3).unwrap(), "8m");
        assert!(d.say("Пишем", 3).is_none(), "число на месте числа");
        assert_eq!(d.say("Пульс — 8м", 3).unwrap(), "Pulse — 8m");
        assert_eq!(plural(21, ["сюжет", "сюжета", "сюжетов"]), "21 сюжет");
        assert_eq!(plural(13, ["сюжет", "сюжета", "сюжетов"]), "13 сюжетов");
        assert_eq!(plural(3, ["сюжет", "сюжета", "сюжетов"]), "3 сюжета");
    }
}
