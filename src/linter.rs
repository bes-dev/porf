//! Deterministic Rust QA Linter: citations, Хакер anti-slop rules, and repetition checks.

use crate::{Evidence, Story};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LintIssue {
    pub block: Option<usize>,
    pub severity: String, // "blocking" | "warning"
    pub rule: String,
    pub detail: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LintReport {
    pub blocking: Vec<LintIssue>,
    pub warnings: Vec<LintIssue>,
}

const SLOP_PHRASES: &[&str] = &[
    "важно понимать",
    "в конечном счёте",
    "в конечном счете",
    "это не просто",
    "в современном мире",
    "подводя итог",
    "резюмируя вышесказанное",
    "для того чтобы",
    "интуитивно понятн",
    "недооценённ",
    "недооцененн",
    "является ключевым",
    "данный подход",
    "данная технология",
    "данное решение",
];

pub fn check(story: &Story, evidence: &[Evidence]) -> LintReport {
    let mut report = LintReport::default();

    if story.title.trim().is_empty() || story.lead.trim().is_empty() || story.blocks.len() < 3 {
        report.blocking.push(LintIssue {
            block: None,
            severity: "blocking".into(),
            rule: "structure".into(),
            detail: "Нужны заголовок, лид и минимум 3 блока".into(),
        });
    }

    if story.title.contains(':') {
        report.warnings.push(LintIssue {
            block: None,
            severity: "warning".into(),
            rule: "colon_title".into(),
            detail: format!("Заголовок содержит двоеточие: «{}»", story.title),
        });
    }

    let n = evidence.len();
    let mut prev_starts: Vec<String> = Vec::new();

    for (idx, b) in story.blocks.iter().enumerate() {
        let is_code = b.kind == "code";
        let is_table = b.kind == "table";

        if (!is_table && b.text.trim().is_empty()) || (is_table && b.rows.is_empty()) {
            report.blocking.push(LintIssue {
                block: Some(idx),
                severity: "blocking".into(),
                rule: "empty_block".into(),
                detail: "Пустой блок".into(),
            });
            continue;
        }

        if b.refs.is_empty() || !b.refs.iter().all(|r| (1..=n).contains(r)) {
            report.blocking.push(LintIssue {
                block: Some(idx),
                severity: "blocking".into(),
                rule: "citations".into(),
                detail: format!("Блок #{idx} должен иметь корректные ссылки 1..{n}"),
            });
        }

        if is_code {
            continue;
        }

        if b.text.contains(';') {
            report.blocking.push(LintIssue {
                block: Some(idx),
                severity: "blocking".into(),
                rule: "semicolon".into(),
                detail: "В прозе используется точка с запятой — разбей на два предложения".into(),
            });
        }

        let lower = b.text.to_lowercase();
        for phrase in SLOP_PHRASES {
            if lower.contains(phrase) {
                report.blocking.push(LintIssue {
                    block: Some(idx),
                    severity: "blocking".into(),
                    rule: "anti_slop".into(),
                    detail: format!("Найден ИИ-штамп/канцелярит «{phrase}» — перепиши живо"),
                });
            }
        }

        // Check monotonous consecutive openings (3 prose blocks in a row starting with same word).
        if (b.kind.is_empty() || b.kind == "prose")
            && let Some(first) = lower.split_whitespace().next()
        {
            let word = first.trim_matches(|c: char| !c.is_alphabetic());
            if !word.is_empty() {
                if prev_starts.len() >= 2
                    && prev_starts[prev_starts.len() - 1] == word
                    && prev_starts[prev_starts.len() - 2] == word
                {
                    report.warnings.push(LintIssue {
                        block: Some(idx),
                        severity: "warning".into(),
                        rule: "monotone_opening".into(),
                        detail: format!("Три абзаца подряд начинаются со слова «{word}»"),
                    });
                }
                prev_starts.push(word.to_owned());
            }
        }
    }

    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Block;

    #[test]
    fn linter_catches_slop_semicolons_and_bad_refs() {
        let ev = vec![Evidence {
            claim: "c".into(),
            source: "s".into(),
            quote: "long enough quote here".into(),
        }];
        let story = Story {
            title: "Заголовок".into(),
            lead: "Лид".into(),
            blocks: vec![
                Block::prose("", "Важно понимать; это тест.", vec![1]),
                Block::prose("", "Нормальный текст.", vec![1]),
                Block::prose("", "Третий абзац.", vec![2]),
            ],
        };
        let rep = check(&story, &ev);
        assert!(rep.blocking.iter().any(|i| i.rule == "anti_slop"));
        assert!(rep.blocking.iter().any(|i| i.rule == "semicolon"));
        assert!(rep.blocking.iter().any(|i| i.rule == "citations"));
    }
}
