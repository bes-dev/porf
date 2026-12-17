//! Deterministic Rust QA Linter: citations, configurable anti-slop rules, and repetition checks.

use crate::{Evidence, Story};
use serde::{Deserialize, Serialize};

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct LintConfig {
    /// Дополнительные или пользовательские стоп-фразы (канцелярит / ИИ-штампы).
    pub slop_phrases: Vec<String>,
    /// Отключить встроенный список стоп-фраз для языка издания.
    pub disable_default_slop: bool,
    /// Запрещать точку с запятой в прозе.
    #[serde(default = "default_true")]
    pub forbid_semicolon: bool,
    /// Предупреждать о двоеточии в заголовке.
    #[serde(default = "default_true")]
    pub warn_colon_title: bool,
    /// Максимальная длина заголовка в символах (0 — без ограничения).
    pub max_title_chars: usize,
}

impl Default for LintConfig {
    fn default() -> Self {
        Self {
            slop_phrases: Vec::new(),
            disable_default_slop: false,
            forbid_semicolon: true,
            warn_colon_title: true,
            max_title_chars: 0,
        }
    }
}

impl LintConfig {
    fn effective_slop(&self) -> Vec<String> {
        let mut out: Vec<String> = self
            .slop_phrases
            .iter()
            .map(|s| s.trim().to_lowercase())
            .filter(|s| !s.is_empty())
            .collect();
        if !self.disable_default_slop {
            let defaults = if crate::profile::get().lang.eq_ignore_ascii_case("ru") {
                DEFAULT_RU_SLOP
            } else {
                DEFAULT_EN_SLOP
            };
            for &p in defaults {
                if !out.iter().any(|x| x == p) {
                    out.push(p.to_owned());
                }
            }
        }
        out
    }
}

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

const DEFAULT_RU_SLOP: &[&str] = &[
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

const DEFAULT_EN_SLOP: &[&str] = &[
    "it is worth noting",
    "in today's fast-paced world",
    "delve into",
    "a testament to",
    "game-changer",
    "in conclusion",
    "at the end of the day",
    "paradigm shift",
    "not just",
];

pub fn check(story: &Story, evidence: &[Evidence], cfg: &LintConfig) -> LintReport {
    let mut report = LintReport::default();

    if story.title.trim().is_empty() || story.lead.trim().is_empty() || story.blocks.len() < 3 {
        report.blocking.push(LintIssue {
            block: None,
            severity: "blocking".into(),
            rule: "structure".into(),
            detail: "Нужны заголовок, лид и минимум 3 блока".into(),
        });
    }

    if cfg.warn_colon_title && story.title.contains(':') {
        report.warnings.push(LintIssue {
            block: None,
            severity: "warning".into(),
            rule: "colon_title".into(),
            detail: format!("Заголовок содержит двоеточие: «{}»", story.title),
        });
    }

    if cfg.max_title_chars > 0 && story.title.chars().count() > cfg.max_title_chars {
        report.warnings.push(LintIssue {
            block: None,
            severity: "warning".into(),
            rule: "title_length".into(),
            detail: format!(
                "Заголовок длиннее {} символов ({})",
                cfg.max_title_chars,
                story.title.chars().count()
            ),
        });
    }

    let slop = cfg.effective_slop();
    let n = evidence.len();
    let mut prev_starts: Vec<String> = Vec::new();

    for (idx, b) in story.blocks.iter().enumerate() {
        let is_code = b.kind == "code";
        let is_rows = matches!(b.kind.as_str(), "table" | "chart");

        if (!is_rows && b.text.trim().is_empty()) || (is_rows && b.rows.is_empty()) {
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

        if is_code || b.kind == "chart" {
            continue;
        }

        if cfg.forbid_semicolon && b.text.contains(';') {
            report.blocking.push(LintIssue {
                block: Some(idx),
                severity: "blocking".into(),
                rule: "semicolon".into(),
                detail: "В прозе используется точка с запятой — разбей на два предложения".into(),
            });
        }

        let lower = b.text.to_lowercase();
        for phrase in &slop {
            if lower.contains(phrase.as_str()) {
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
        let rep = check(&story, &ev, &LintConfig::default());
        assert!(rep.blocking.iter().any(|i| i.rule == "anti_slop"));
        assert!(rep.blocking.iter().any(|i| i.rule == "semicolon"));
        assert!(rep.blocking.iter().any(|i| i.rule == "citations"));

        let relaxed = LintConfig {
            slop_phrases: vec!["запрещённый штамп".into()],
            disable_default_slop: true,
            forbid_semicolon: false,
            warn_colon_title: false,
            max_title_chars: 5,
        };
        let rep2 = check(&story, &ev, &relaxed);
        assert!(!rep2.blocking.iter().any(|i| i.rule == "anti_slop"));
        assert!(!rep2.blocking.iter().any(|i| i.rule == "semicolon"));
        assert!(rep2.warnings.iter().any(|i| i.rule == "title_length"));
    }
}
