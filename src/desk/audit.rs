//! Аудит выпуска, проверка дословности цитат, валидация структуры статьи и правила объёма.

use super::*;

pub fn audit(i: &Issue) -> Result<()> {
    ensure!(!i.articles.is_empty(), "Пустой выпуск");
    if !i.ideas.is_empty() {
        ensure!(
            i.ideas.iter().map(Vec::len).eq(ideas::QUOTAS),
            "Неверные доли планёрки"
        );
    }
    let mut ids = HashSet::new();
    for a in &i.articles {
        ensure!(ids.insert(&a.id), "Повтор статьи {}", a.id);
        validate(&a.story, a.evidence.len())?;
        check_quotes(&a.evidence, &a.sources)?;
    }
    Ok(())
}

pub(super) fn check_quotes(evidence: &[Evidence], docs: &[Source]) -> Result<()> {
    for e in evidence {
        let src = docs
            .iter()
            .find(|s| s.id == e.source)
            .context("Неизвестный источник")?;
        let quote = clean(&e.quote);
        ensure!(
            quote.chars().count() >= 16 && clean(&src.text).contains(&quote),
            "Цитата отсутствует в {}: {}. Скопируй короткий непрерывный фрагмент.",
            e.source,
            e.quote
        );
    }
    for s in docs {
        ensure!(
            evidence.iter().any(|e| e.source == s.id),
            "Нет свидетельства для {}",
            s.id
        )
    }
    Ok(())
}
pub(super) fn validate(s: &Story, n: usize) -> Result<()> {
    ensure!(
        !s.title.trim().is_empty() && !s.lead.is_empty() && s.blocks.len() >= 3,
        "Пустой текст"
    );
    for b in &s.blocks {
        let has_content = !b.text.trim().is_empty()
            || (matches!(b.kind.as_str(), "table" | "chart") && !b.rows.is_empty());
        ensure!(
            has_content && !b.refs.is_empty() && b.refs.iter().all(|i| (1..=n).contains(i)),
            "Каждый абзац должен иметь ссылки 1..{n}"
        )
    }
    Ok(())
}

pub(super) fn story_words(c: &Config, section: &str, index: usize) -> usize {
    if let Some(words) = c.section_rules.get(section).and_then(|r| r.words)
        && words >= 200
    {
        return words;
    }
    match index {
        _ if section == ideas::personal() => 1200,
        _ if section == ideas::discovery() => 850,
        _ if c.topics.iter().any(|t| t.name == section) => c.feature_words,
        0 => c.feature_words,
        1 => 800,
        3 => 400,
        _ => 600,
    }
}

pub(super) fn story_brief(c: &Config, section: &str) -> String {
    match section {
        s if s == ideas::personal() => format!(
            "Личный исследовательский очерк от первого лица, автор — {PERSONA}. Начни с зацепившей тебя конкретной странности, дай честную первоначальную догадку, испытай её возражением из второго источника. Покажи, где ты мог ошибиться. Не приписывай себе выполненных экспериментов. Заверши проверяемым вопросом."
        ),
        s if s == ideas::discovery() => format!(
            "Свободное эссе. В первой трети задержись в чужой области, дай ей собственную ценность и конкретную деталь. Затем покажи читателю ({READER}) один переносимый механизм. Назови место, где аналогия перестаёт работать. Не придумывай причинных связей или намерений автора."
        ),
        section => c
            .section_rules
            .get(section)
            .map(|r| r.brief.clone())
            .filter(|brief| !brief.is_empty())
            .unwrap_or_else(|| "Выбери жанр по материалу.".into()),
    }
}
