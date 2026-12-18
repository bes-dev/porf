//! Профиль издания: имя, персона и редакционные правила. Подставляются в задания моделям
//! и в интерфейс, так что тему и голос задаёт magazine.toml, а не код.
use crate::prelude::*;
use std::{collections::BTreeMap, fmt, sync::RwLock};

#[derive(Clone, Deserialize)]
#[serde(default)]
pub struct Publication {
    pub name: String,
    /// Расшифровка под логотипом, по строке на элемент.
    pub tagline: Vec<String>,
    pub persona: String,
    /// Имя персоны в родительном падеже: «колонка …».
    pub persona_of: String,
    /// Кто читатель, в именительном падеже.
    pub reader: String,
    /// Стилевой ориентир, в именительном падеже.
    pub style: String,
    /// Жёсткое редакционное правило, добавляется в задания.
    pub policy: String,
    /// Памятка голоса и эталонные примеры: читаются с диска при каждом задании.
    pub voice_file: String,
    pub examples_file: String,
    /// Язык текстов для читателя. Пусто — как в заданиях, то есть русский.
    pub language: String,
    /// Код языка страниц: атрибут lang.
    pub lang: String,
    /// Названия служебных рубрик.
    pub personal_section: String,
    pub discovery_section: String,
    pub likes_section: String,
    pub special_section: String,
    /// Свои подписи интерфейса: исходная подпись → замена. Меняются целые подписи
    /// (пункты меню, заголовки, кнопки, подсказки полей), а не слова внутри текста.
    pub labels: BTreeMap<String, String>,
}
impl Default for Publication {
    fn default() -> Self {
        Self {
            name: "PORF".into(),
            tagline: vec![
                "Personal Observatory".into(),
                "for Research & Features".into(),
            ],
            persona: "Редакция".into(),
            persona_of: "Редакции".into(),
            reader: "инженер, который сам собирает ИИ-системы".into(),
            style: "строгая техническая аналитика без воды".into(),
            policy: "В безопасности — только защитный аспект. Ни одного факта без дословной цитаты первоисточника.".into(),
            voice_file: "docs/voice.md".into(),
            examples_file: "docs/examples.md".into(),
            language: String::new(),
            lang: "ru".into(),
            personal_section: "Личный интерес редакции".into(),
            discovery_section: "Неожиданная находка".into(),
            likes_section: "По вашим лайкам".into(),
            special_section: "Спецпроект".into(),
            labels: BTreeMap::new(),
        }
    }
}
/// Правила постоянной рубрики.
#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SectionRule {
    /// Жанр и ход статьи — задание автору.
    pub brief: String,
    /// Как выбирать сюжет — подсказка планёрке.
    pub plan: String,
    /// Рубрике нужен источник не старше стольких дней.
    pub fresh_days: Option<i64>,
    /// Целевой объём статьи рубрики в словах (если не задан — по позиции).
    pub words: Option<usize>,
    /// Минимум разных первоисточников в досье статьи рубрики.
    pub min_sources: Option<usize>,
}

static CURRENT: RwLock<Option<Publication>> = RwLock::new(None);
pub fn set(p: &Publication) {
    *CURRENT.write().unwrap() = Some(p.clone())
}
pub fn get() -> Publication {
    CURRENT.read().unwrap().clone().unwrap_or_default()
}
/// ASCII-слаг имени издания для имён файлов, URN и User-Agent.
pub fn slug() -> String {
    let raw = get().name;
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    let trimmed = out.trim_end_matches('-');
    if trimmed.is_empty() {
        "edition".into()
    } else {
        trimmed.to_owned()
    }
}

/// Слово из профиля, которое подставляется прямо в format!: `"Ты {PERSONA}"`.
pub struct Word(fn(Publication) -> String);
impl fmt::Display for Word {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&(self.0)(get()))
    }
}
pub const NAME: Word = Word(|p| p.name);
pub const TAGLINE: Word = Word(|p| p.tagline.join(" ").replace('&', "&amp;"));
pub const TAGLINE_LINES: Word = Word(|p| p.tagline.join("<br>").replace('&', "&amp;"));
pub const PERSONA: Word = Word(|p| p.persona);
pub const LANG: Word = Word(|p| p.lang);
