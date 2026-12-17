//! Стартовые пресеты для запуска собственного СМИ на любую тему:
//! `porf init [general|ai|finance|biotech|geopolitics] [--force]`

use anyhow::{Result, bail, ensure};
use std::fs;
use std::path::Path;

pub const PRESETS: &[&str] = &["general", "ai", "finance", "biotech", "geopolitics"];

pub fn init(preset: &str, force: bool) -> Result<()> {
    let name = if preset.is_empty() { "general" } else { preset };
    ensure!(
        PRESETS.contains(&name),
        "Неизвестный пресет «{name}». Доступны: {}",
        PRESETS.join(", ")
    );
    let toml_path = Path::new("magazine.toml");
    if toml_path.exists() && !force {
        bail!("Файл magazine.toml уже существует. Используйте --force для перезаписи.");
    }
    let (toml_text, voice_text, examples_text) = render(name);
    crate::config::parse(&toml_text)?;
    fs::create_dir_all("docs")?;
    fs::write(toml_path, toml_text)?;
    let voice_path = Path::new("docs/voice.md");
    if force || !voice_path.exists() {
        fs::write(voice_path, voice_text)?;
    }
    let examples_path = Path::new("docs/examples.md");
    if force || !examples_path.exists() {
        fs::write(examples_path, examples_text)?;
    }
    println!("Создано издание по пресету «{name}»: magazine.toml, docs/voice.md, docs/examples.md");
    println!("Дальше: настройте [roles.default] в magazine.toml и запустите `porf run`.");
    Ok(())
}

pub fn render(preset: &str) -> (String, &'static str, &'static str) {
    let toml = match preset {
        "ai" => TOML_AI,
        "finance" => TOML_FINANCE,
        "biotech" => TOML_BIOTECH,
        "geopolitics" => TOML_GEOPOLITICS,
        _ => TOML_GENERAL,
    };
    (toml.to_owned(), VOICE_MD, EXAMPLES_MD)
}

const VOICE_MD: &str = r#"# Голос редакции

- Пиши ясно, плотно и по делу: каждый абзац несёт новый факт, число, причину или контраргумент.
- Сразу входи в суть: без длинных предисловий про «современный мир» и «важность понимания».
- Различай факты, заявления сторон, оценки и открытые гипотезы. Сохраняй оговорки первоисточников.
- Не используй канцелярит и шаблонные связки. Короткий ритм предложений сильнее длинных периодов.
"#;

const EXAMPLES_MD: &str = r#"# Эталонные приёмы

- Вход через конкретную деталь, цифру или противоречие, а не через общую формулу.
- Один подзаголовок на 3–5 абзацев, без двоеточий и кликбейта.
- Врезки INFO / WARNING / TL;DR для механики, рисков и ключевых цифр.
- Таблицы для сравнения параметров, сроков, бюджетов или позиций сторон.
"#;

const TOML_GENERAL: &str = r#"# Универсальное издание — адаптируйте профиль, рубрики и источники под свою тему.
interests = "Ключевые события, расследования, первоисточники и системные сдвиги в выбранной области"
voice = "Ясная аналитическая журналистика без клише, с опорой на проверяемые первоисточники"
model = "default"
weekday = 7
hour = 9
articles = 4
sections = ["Главный разбор", "Контекст", "Практика", "Находки"]
feature_words = 1400
editorial_initiative = false
daily_calls = 48
backup_days = 7
feeds = []
pages = []
searches = []

[domain]
niche = "Специализированная аналитическая вертикаль (задайте нишу и контур)"
audience = "Практики и исследователи предметной области"
out_of_scope = ["кликбейт", "пересказы без первоисточников", "PR-пресс-релизы"]
tracked_entities = []
primary_sources = ["Первоисточники", "Официальная документация", "Научные препринты"]
signal_threshold = 6.5
deep_threshold = 8.0
breaking_threshold = 8.5

[publication]
name = "SIGNAL"
tagline = ["Independent", "Intelligence Edition"]
persona = "Редактор"
persona_of = "Редактора"
reader = "внимательный читатель, которому нужны факты, контекст и проверяемые источники"
style = "качественный аналитический журнал"
policy = "Каждый факт подтверждается первоисточником; мнения и оценки отделяются от проверенных данных."
voice_file = "docs/voice.md"
examples_file = "docs/examples.md"
lang = "ru"

[section_rules."Главный разбор"]
brief = "Глубокий аналитический разбор главного сюжета недели на нескольких первоисточниках."
plan = "Сюжет с наибольшим системным эффектом и минимум двумя независимыми источниками."
words = 1500
min_sources = 2

[section_rules."Контекст"]
brief = "Что стоит за новостью: предыстория, расстановка сил, цифры и ограничения."
plan = "Событие последних 7 дней, которому не хватает спокойного разбора."
fresh_days = 7
words = 900

[section_rules."Практика"]
brief = "Конкретные следствия, инструменты или разбор кейса."
words = 750

[section_rules."Находки"]
brief = "Короткая заметка о недооценённом документе, отчёте или явлении."
words = 450

[server]
bind = "127.0.0.1:47853"
token = ""

[roles.default]
driver = "acp"
command = "agy"
args = ["acp"]
model = "default"

[pulse]
interval_minutes = 30
brief_hours = 6
papers = false
repos = []
feeds = [
  "https://news.google.com/rss/search?q=world+economy+OR+science&hl=en-US&gl=US&ceid=US:en",
]

[pulse.topics]
"Главное" = ["report", "policy", "study", "market", "breakthrough"]
"#;

const TOML_AI: &str = r#"# Издание об ИИ, агентных системах и разработке ПО.
interests = "ИИ-агенты, LLM-архитектуры, инференс, оценка моделей, безопасность и инженерная практика"
voice = "Инженерная аналитика в духе сильного техножурнала: механизмы, цифры, исходники, без хайпа"
model = "default"
weekday = 7
hour = 8
articles = 4
sections = ["Главный разбор", "Архитектура", "Инженерия", "Находки"]
feature_words = 1500
editorial_initiative = true
daily_calls = 60
backup_days = 7
feeds = [
  "https://openai.com/news/rss.xml",
  "https://simonwillison.net/atom/everything/",
]
pages = []
searches = ["agentic LLM evaluation"]

[domain]
niche = "ИИ-инженерия, агентная инфраструктура и системная разработка"
audience = "ML-инженеры, архитекторы агентных систем и технические основатели"
out_of_scope = ["крипто-спекуляции", "общий лайфстайл", "PR без первоисточников и бенчмарков"]
tracked_entities = ["OpenAI", "Anthropic", "Google DeepMind", "vLLM", "MCP", "Rust", "NVIDIA"]
primary_sources = ["GitHub Releases", "arXiv cs.AI/cs.SE", "Vendor Changelogs", "Engineering Postmortems"]
signal_threshold = 6.5
deep_threshold = 8.0
breaking_threshold = 8.5

[publication]
name = "AI-DESK"
tagline = ["Applied AI", "& Systems Dispatch"]
persona = "Шеф-редактор"
persona_of = "Шеф-редактора"
reader = "инженер, проектирующий и эксплуатирующий ИИ-системы в продакшене"
style = "технический журнал для практиков"
policy = "В безопасности — только защитный аспект. Отделяй бенчмарки вендоров от независимых замеров."
voice_file = "docs/voice.md"
examples_file = "docs/examples.md"
lang = "ru"

[section_rules."Главный разбор"]
brief = "Глубокий технический разбор на основе статей, кода и независимых тестов."
words = 1600
min_sources = 2

[server]
bind = "127.0.0.1:47853"

[roles.default]
driver = "acp"
command = "agy"
args = ["acp"]
model = "default"

[pulse]
interval_minutes = 20
brief_hours = 6
papers = true
repos = ["ggml-org/llama.cpp", "vllm-project/vllm"]
feeds = [
  "https://hn.algolia.com/api/v1/search_by_date?tags=story&query=AI+OR+LLM&numericFilters=points>40",
  "https://simonwillison.net/atom/everything/",
]

[pulse.topics]
"Агенты" = ["agent", "mcp", "tool use", "harness", "sandbox"]
"Инференс" = ["vllm", "llama.cpp", "quantization", "kv cache", "cuda"]
"Модели" = ["reasoning", "benchmark", "weights", "open-weight"]
"#;

const TOML_FINANCE: &str = r#"# Издание о рынках, макроэкономике и корпоративных финансах.
interests = "Центральные банки, макроэкономика, отчётность компаний, сырьевые рынки, регулирование и капитал"
voice = "Деловая финансовая аналитика: баланс, денежные потоки, риски и первоисточники отчётов"
model = "default"
weekday = 6
hour = 10
articles = 4
sections = ["Макро", "Компании", "Рынки и ставки", "Сигналы"]
feature_words = 1300
daily_calls = 48
backup_days = 14
feeds = []
pages = []
searches = []

[domain]
niche = "Макроэкономика, рынки капитала и корпоративная аллокация"
audience = "Портфельные управляющие, финансовые аналитики и частные инвесторы"
out_of_scope = ["мемкоины", "сигналы для дейтрейдинга", "кликбейтные прогнозы"]
tracked_entities = ["Federal Reserve", "ECB", "SEC", "TSMC", "US Treasury"]
primary_sources = ["SEC Filings (10-K/8-K)", "Central Bank Releases", "Earnings Transcripts"]
signal_threshold = 6.5
deep_threshold = 8.0
breaking_threshold = 8.5

[publication]
name = "LEDGER"
tagline = ["Macro, Capital", "& Markets Weekly"]
persona = "Редактор рынков"
persona_of = "Редактора рынков"
reader = "инвестор и финансовый аналитик, читающий первоисточники отчётности и регуляторов"
style = "деловой еженедельник (FT / Economist)"
policy = "Не давай инвестиционных рекомендаций. Указывай периоды, валюты и методологию каждой цифры."
voice_file = "docs/voice.md"
examples_file = "docs/examples.md"
lang = "ru"

[section_rules."Макро"]
brief = "Системный разбор денежно-кредитной политики, инфляции и торговых потоков."
words = 1400
min_sources = 2

[server]
bind = "127.0.0.1:47853"

[roles.default]
driver = "acp"
command = "agy"
args = ["acp"]
model = "default"

[pulse]
interval_minutes = 15
brief_hours = 4
papers = false
repos = []
feeds = [
  "https://www.federalreserve.gov/feeds/press_all.xml",
  "https://www.ecb.europa.eu/rss/press.html",
  "https://news.google.com/rss/search?q=central+bank+OR+earnings+OR+treasury&hl=en-US&gl=US&ceid=US:en",
]

[pulse.topics]
"Ставки и ЦБ" = ["fed", "ecb", "rate", "inflation", "yield", "cpi"]
"Отчётность" = ["earnings", "revenue", "guidance", "ebitda", "sec"]
"Сырьё и энергия" = ["oil", "lng", "copper", "gold", "opec"]
"#;

const TOML_BIOTECH: &str = r#"# Издание о биотехнологиях, клинических исследованиях и медицине.
interests = "Клинические испытания, генная терапия, биоинформатика, регуляторы FDA/EMA и молекулярная биология"
voice = "Научная журналистика с жёсткой проверкой дизайна исследований, выборок и фаз испытаний"
model = "default"
weekday = 7
hour = 9
articles = 4
sections = ["Клиника", "Механизмы", "Регулирование", "Из лабораторий"]
feature_words = 1400
daily_calls = 48
backup_days = 7
feeds = []
pages = []
searches = ["phase 3 clinical trial gene therapy"]

[domain]
niche = "Биотехнологии, клинические испытания и вычислительная биология"
audience = "Исследователи, врачи, биоинформатики и венчурные инвесторы в Life Sciences"
out_of_scope = ["БАДы и wellness-советы", "неподтверждённые пресс-релизы без данных фаз I–III"]
tracked_entities = ["FDA", "EMA", "CRISPR", "GLP-1", "AlphaFold"]
primary_sources = ["ClinicalTrials.gov", "FDA Approvals", "NEJM / Nature / bioRxiv"]
signal_threshold = 6.5
deep_threshold = 8.0
breaking_threshold = 8.5

[publication]
name = "HELIX"
tagline = ["Biotech & Clinical", "Research Review"]
persona = "Научный редактор"
persona_of = "Научного редактора"
reader = "биолог, врач-исследователь или аналитик биотеха"
style = "научный обзор (Nature News / STAT)"
policy = "Никаких медицинских советов. Всегда указывай фазу испытания, размер выборки, контрольную группу и ограничения."
voice_file = "docs/voice.md"
examples_file = "docs/examples.md"
lang = "ru"

[section_rules."Клиника"]
brief = "Разбор клинических результатов: первичные конечные точки, безопасность, выборка и сравнение со стандартом."
words = 1500
min_sources = 2

[server]
bind = "127.0.0.1:47853"

[roles.default]
driver = "acp"
command = "agy"
args = ["acp"]
model = "default"

[pulse]
interval_minutes = 30
brief_hours = 6
papers = false
repos = []
feeds = [
  "https://www.fda.gov/about-fda/contact-fda/stay-informed/rss-feeds/press-releases/rss.xml",
  "https://www.nature.com/nbt.rss",
  "https://connect.biorxiv.org/biorxiv_xml.php?subject=all",
]

[pulse.topics]
"Клиника" = ["phase 1", "phase 2", "phase 3", "trial", "endpoint", "placebo"]
"Регуляторы" = ["fda", "ema", "approval", "crl", "breakthrough"]
"Платформы" = ["crispr", "mrna", "antibody", "adc", "cell therapy"]
"#;

const TOML_GEOPOLITICS: &str = r#"# Издание о геополитике, безопасности, энергетике и международной политике.
interests = "Международная безопасность, дипломатия, санкции, цепочки поставок, энергетика и региональные кризисы"
voice = "Сдержанный аналитический мониторинг: первоисточники, официальные коммюнике, факты и конкурирующие трактовки"
model = "default"
weekday = 7
hour = 9
articles = 4
sections = ["Главный фокус", "Регионы", "Экономика и ресурсы", "Карта рисков"]
feature_words = 1400
daily_calls = 48
backup_days = 14
feeds = []
pages = []
searches = []

[domain]
niche = "Геополитика, цепочки поставок, энергетика и стратегическая безопасность"
audience = "Аналитики рисков, руководители международных компаний и исследователи политики"
out_of_scope = ["партийные перепалки", "неподтверждённые слухи в соцсетях"]
tracked_entities = ["EU", "NATO", "OPEC+", "WTO", "TSMC", "Suez / Hormuz"]
primary_sources = ["Official Treaties & Sanctions", "Energy Grid & Trade Data", "Satellite & Maritime OSINT"]
signal_threshold = 6.5
deep_threshold = 8.0
breaking_threshold = 8.5

[publication]
name = "MERIDIAN"
tagline = ["Global Affairs", "& Risk Monitor"]
persona = "Дежурный аналитик"
persona_of = "Дежурного аналитика"
reader = "аналитик международных отношений и политических рисков"
style = "аналитический бюллетень с опорой на первоисточники"
policy = "Отделяй подтверждённые факты от заявлений сторон. Сверяй минимум по двум независимым источникам."
voice_file = "docs/voice.md"
examples_file = "docs/examples.md"
lang = "ru"

[section_rules."Главный фокус"]
brief = "Разбор ключевого сдвига недели: интересы сторон, ограничения и вероятные сценарии."
words = 1500
min_sources = 2

[server]
bind = "127.0.0.1:47853"

[roles.default]
driver = "acp"
command = "agy"
args = ["acp"]
model = "default"

[pulse]
interval_minutes = 15
brief_hours = 4
papers = false
repos = []
feeds = [
  "https://news.un.org/feed/subscribe/en/news/all/rss.xml",
  "https://news.google.com/rss/search?q=geopolitics+OR+sanctions+OR+energy+security&hl=en-US&gl=US&ceid=US:en",
]

[pulse.topics]
"Дипломатия" = ["summit", "treaty", "sanctions", "un", "nato", "eu"]
"Энергетика и логистика" = ["strait", "pipeline", "lng", "shipping", "semiconductor"]
"Кризисы" = ["ceasefire", "election", "escalation", "border"]
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_presets_parse_cleanly() {
        for name in PRESETS {
            let (toml, voice, examples) = render(name);
            assert!(
                crate::config::parse(&toml).is_ok(),
                "Пресет {name} не прошёл валидацию: {:?}",
                crate::config::parse(&toml).err()
            );
            assert!(!voice.trim().is_empty());
            assert!(!examples.trim().is_empty());
        }
    }
}
