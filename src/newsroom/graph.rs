//! Декларативный граф расследования PORF (`porf-newsroom`), верифицируемый Kam–Ullman.

use super::*;

/// Строит верифицируемый граф редакции для расследования и написания статьи.
pub fn investigation_graph() -> FactoryGraph {
    FactoryGraph::new("porf-newsroom", "ingest")
        .version(2)
        .input("topic", true, "Тема расследования или вопрос")
        .input("section", false, "Рубрика публикации")
        .input("thread", false, "Сквозной сюжет в архиве")
        .input("brief", false, "Жанровое задание рубрики")
        .input("date", false, "Дата номера или публикации")
        .input("words", false, "Целевой объём статьи в словах")
        .input("min_sources", false, "Минимум разных источников в цитатах")
        .input("urls", false, "Список стартовых HTTPS URL через перенос строки")
        .input("require_approval", false, "Требовать ручное утверждение перед публикацией")
        .state(
            "ingest",
            StateKind::Code {
                handler: "ingest".into(),
                contract: "Загрузить стартовые ссылки, память архива и инициализировать Source Vault".into(),
                next: "field_report".into(),
                writes: vec!["seed_count".into()],
            },
        )
        .state(
            "field_report",
            StateKind::Agent {
                role: "reporter".into(),
                contract: "Провести агентную разведку по первоисточникам (встроенный поиск агента + MCP Source Vault) и собрать верифицированное Досье".into(),
                tools: vec![
                    "porf_search_web".into(),
                    "porf_fetch_source".into(),
                    "porf_read_source".into(),
                    "porf_search_archive".into(),
                    "porf_record_evidence".into(),
                    "porf_reject_pitch".into(),
                ],
                max_steps: 12,
                next: "verify_vault".into(),
            },
        )
        .state(
            "verify_vault",
            StateKind::Code {
                handler: "verify_vault".into(),
                contract: "Проверить жизнеспособность темы (Kill Switch) и дословность всех цитат в Source Vault".into(),
                next: "viable_check".into(),
                writes: vec![
                    "viable".into(),
                    "evidence_count".into(),
                    "source_count".into(),
                    "reject_reason".into(),
                ],
            },
        )
        .state(
            "viable_check",
            StateKind::Check {
                expr: "data.viable && data.evidence_count >= 2 && data.source_count >= config.min_sources".into(),
                on_true: "beat_sheet".into(),
                on_false: "rejected".into(),
            },
        )
        .state(
            "beat_sheet",
            StateKind::Agent {
                role: "editor".into(),
                contract: "Построить драматургическую карту (hook, 3–5 поворотов мысли, места под врезки INFO/таблицы/код, что выкинуть)".into(),
                tools: vec![],
                max_steps: 1,
                next: "draft".into(),
            },
        )
        .state(
            "draft",
            StateKind::Agent {
                role: "writer".into(),
                contract: "Написать цельный лонгрид в стиле издания с богатыми блоками (prose, info, warning, tldr, code, table) строго по Verified Dossier".into(),
                tools: vec![],
                max_steps: 1,
                next: "qa_loop".into(),
            },
        )
        .state(
            "qa_loop",
            StateKind::Loop {
                body_entry: "lint_check".into(),
                // Проверка, затем правка: правку последнего круга уже никто не сверит,
                // поэтому кругов четыре — три правки и итоговая проверка.
                max_iters: 4,
                exit_guard: Some("data.blocking == 0".into()),
                next: "final_route".into(),
            },
        )
        .state(
            "lint_check",
            StateKind::Code {
                handler: "lint_check".into(),
                contract: "Прогнать детерминированный анти-слоп и цитатный линтер Rust".into(),
                next: "factcheck".into(),
                writes: vec!["lint_blocking".into()],
            },
        )
        .state(
            "factcheck",
            StateKind::Agent {
                role: "factchecker".into(),
                contract: "Кросс-модельный фактчекинг причинности, субъектов, цифр и оговорок по Source Vault".into(),
                tools: vec![],
                max_steps: 1,
                next: "qa_gate".into(),
            },
        )
        .state(
            "qa_gate",
            StateKind::Code {
                handler: "qa_gate".into(),
                contract: "Свести замечания линтера и фактчекера в единый скаляр data.blocking".into(),
                next: "qa_route".into(),
                writes: vec!["blocking".into(), "reject_reason".into()],
            },
        )
        .state(
            "qa_route",
            StateKind::Check {
                expr: "data.blocking == 0".into(),
                on_true: "qa_iter_done".into(),
                on_false: "surgical_fix".into(),
            },
        )
        .state(
            "surgical_fix",
            StateKind::Agent {
                role: "writer".into(),
                contract: "Точечная правка только отмеченных блоков без переписывания удачных фрагментов".into(),
                tools: vec![],
                max_steps: 1,
                next: "qa_iter_done".into(),
            },
        )
        .state("qa_iter_done", StateKind::Final { success: true })
        .state(
            "final_route",
            StateKind::Switch {
                branches: vec![
                    SwitchBranch {
                        guard: Some("data.blocking == 0".into()),
                        target: "polish".into(),
                    },
                    SwitchBranch {
                        guard: None,
                        target: "rejected".into(),
                    },
                ],
            },
        )
        .state(
            "polish",
            StateKind::Agent {
                role: "editor".into(),
                contract: "Журналистский финал: заголовок, лид и концовка после прочтения всего текста".into(),
                tools: vec![],
                max_steps: 1,
                next: "approval_check".into(),
            },
        )
        .state(
            "approval_check",
            StateKind::Check {
                expr: "config.require_approval".into(),
                on_true: "human_review".into(),
                on_false: "publish".into(),
            },
        )
        .state(
            "human_review",
            StateKind::WaitHuman {
                prompt: "Проверьте готовый материал и нажмите «Утвердить» для публикации".into(),
                next: "publish".into(),
            },
        )
        .state(
            "publish",
            StateKind::Code {
                handler: "publish".into(),
                contract: "Проверить аудит цитат, записать статью в журнал SQLite, обновить FTS5 и Editorial Memory".into(),
                next: "done".into(),
                writes: vec!["published_id".into()],
            },
        )
        .state("done", StateKind::Final { success: true })
        .state("rejected", StateKind::Final { success: false })
        .policy(
            "ingest",
            NodePolicy {
                required_files: vec!["archive.json".into()],
                ..Default::default()
            },
        )
        .policy(
            "verify_vault",
            NodePolicy {
                required_files: vec!["verified.json".into()],
                ..Default::default()
            },
        )
        .policy(
            "beat_sheet",
            NodePolicy {
                required_files: vec!["beat_sheet.json".into()],
                ..Default::default()
            },
        )
        .policy(
            "draft",
            NodePolicy {
                required_json_keys: vec!["story.json:blocks".into()],
                ..Default::default()
            },
        )
        .policy(
            "polish",
            NodePolicy {
                required_json_keys: vec!["polish.json:title".into(), "polish.json:lead".into()],
                ..Default::default()
            },
        )
}
