//! Живой инспектор прогонов Тёмной Фабрики (/runs/{id}):
//! - Контекстный баннер действия (HITL-утверждение с превью, повтор при сбое, ссылка на статью);
//! - Визуальный прогресс-степпер стадий на русском языке;
//! - Читаемые сводки артефактов (Досье, Черновик, ОТК) + сворачиваемый сырой JSON;
//! - Живое автообновление через SSE (`/runs/{id}/fragment`).

use super::*;
use crate::factory::runtime::{self, RunDetail, StepLog};
use chrono::DateTime;
use std::collections::HashSet;

fn fmt_ts(secs: i64) -> String {
    DateTime::from_timestamp(secs, 0)
        .unwrap_or_default()
        .with_timezone(&Local)
        .format("%d.%m %T")
        .to_string()
}

fn fmt_dur(secs: i64) -> String {
    let s = secs.max(0);
    if s < 60 {
        format!("{s} с")
    } else if s < 3600 {
        format!("{} м {} с", s / 60, s % 60)
    } else {
        format!("{} ч {} м", s / 3600, (s % 3600) / 60)
    }
}

fn status_meta(st: &str) -> (&'static str, &'static str) {
    match st {
        "running" => ("В работе", "is-run"),
        "done" => ("Готово", "is-ok"),
        "waiting_human" => ("Ждёт проверки", "is-warn"),
        "approved" => ("Утверждено", "is-run"),
        "rejected" => ("Отклонено ОТК", "is-err"),
        "error" => ("Ошибка", "is-err"),
        "interrupted" => ("Прервано", "is-warn"),
        "cancelled" => ("Отменено", "is-muted"),
        _ => ("Неизвестно", "is-muted"),
    }
}

fn stage_label(state: &str) -> &'static str {
    match state {
        "ingest" => "Стартовые источники",
        "field_report" => "Полевая разведка",
        "verify_vault" => "Проверка цитат",
        "viable_check" => "Отбор (Kill Switch)",
        "beat_sheet" => "Драматургия",
        "draft" => "Черновик",
        "qa_loop" => "Цикл ОТК",
        "lint_check" => "Линтер стиля",
        "factcheck" => "Фактчекер",
        "qa_gate" => "Вердикт ОТК",
        "qa_route" => "Маршрут ОТК",
        "surgical_fix" => "Точечная правка",
        "final_route" => "Итог проверки",
        "polish" => "Заголовок и лид",
        "approval_check" => "Проверка HITL",
        "human_review" => "Ручное утверждение",
        "publish" => "Публикация",
        "gather" => "Сбор лент",
        "ideas" => "Планёрка (20 идей)",
        "plan" => "План номера",
        "write" => "Написание статей",
        "extras" => "Очерки и лайки",
        "cover" => "Обложка и вычитка",
        "audit" => "Аудит источников",
        "search" => "Поиск новых лент",
        "probe" => "Проверка кандидатов",
        "found" => "Отбор находок",
        "connect" => "Подключение",
        "done" => "Завершено",
        "rejected" => "Отклонено",
        "idle" => "Без изменений",
        _ => "Этап",
    }
}

fn graph_stages(graph_id: &str) -> Vec<&'static str> {
    match graph_id {
        "porf-edition" => vec![
            "gather", "ideas", "plan", "write", "extras", "cover", "publish", "done",
        ],
        "porf-scout" => vec!["audit", "search", "probe", "connect", "done"],
        _ => vec![
            "ingest",
            "field_report",
            "verify_vault",
            "beat_sheet",
            "draft",
            "qa_loop",
            "polish",
            "human_review",
            "publish",
            "done",
        ],
    }
}

fn render_stepper(detail: &RunDetail) -> String {
    let stages = graph_stages(&detail.summary.graph_id);
    let done_states: HashSet<&str> = detail
        .steps
        .iter()
        .filter(|s| s.status == "done")
        .map(|s| s.state.as_str())
        .collect();
    let cur = detail.summary.state.as_str();
    let st = detail.summary.status.as_str();

    let mut html = String::from(r#"<div class="run-stepper">"#);
    for (idx, name) in stages.iter().enumerate() {
        let is_cur = *name == cur
            || (*name == "qa_loop"
                && matches!(
                    cur,
                    "lint_check" | "factcheck" | "qa_gate" | "qa_route" | "surgical_fix"
                ));
        let is_done =
            !is_cur && (done_states.contains(name) || detail.produced.contains_key(*name));
        let cls = if is_cur {
            match st {
                "done" => "st-done",
                "waiting_human" => "st-warn",
                "error" | "rejected" | "cancelled" | "interrupted" => "st-err",
                _ => "st-active",
            }
        } else if is_done {
            "st-done"
        } else {
            "st-wait"
        };
        let icon = match cls {
            "st-done" => "✓",
            "st-active" => "●",
            "st-warn" => "⏸",
            "st-err" => "✕",
            _ => "",
        };
        let num = idx + 1;
        let _ = write!(
            html,
            r#"<div class="rs-node {cls}"><span class="rs-num">{icon}</span><b>{}</b><small>{num}. {name}</small></div>"#,
            stage_label(name)
        );
    }
    html.push_str("</div>");
    html
}

fn preview_summary_cards(run_id: &str) -> (Option<(String, String)>, String) {
    let root = std::path::Path::new("var/factory").join(run_id);
    if !root.is_dir() {
        return (None, String::new());
    }
    let mut cards = String::new();
    let mut preview: Option<(String, String)> = None;

    // 1. Source Vault summary
    if let Ok(raw) = fs::read_to_string(root.join("vault/dossier.json"))
        && let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw)
    {
        let srcs = v["sources"].as_array().map_or(0, Vec::len);
        let finds = v["findings"].as_array().map_or(0, Vec::len);
        let viable = v["viable"].as_bool().unwrap_or(true);
        let _ = write!(
            cards,
            r#"<div class="art-sum-card"><label>Досье (Source Vault)</label><b>{srcs} источников · {finds} цитат</b><small>{}</small></div>"#,
            if viable {
                "Проверено дословным поиском"
            } else {
                v["reject_reason"]
                    .as_str()
                    .unwrap_or("Отклонено Kill Switch")
            }
        );
    }

    // 2. Story draft / polish preview
    let mut title = String::new();
    let mut lead = String::new();
    let mut blocks = 0usize;
    if let Ok(raw) = fs::read_to_string(root.join("draft/story.json"))
        && let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw)
    {
        title = v["title"].as_str().unwrap_or_default().to_owned();
        lead = v["lead"].as_str().unwrap_or_default().to_owned();
        blocks = v["blocks"].as_array().map_or(0, Vec::len);
    }
    if let Ok(raw) = fs::read_to_string(root.join("polish/polish.json"))
        && let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw)
    {
        if let Some(t) = v["title"].as_str().filter(|s| !s.is_empty()) {
            title = t.to_owned();
        }
        if let Some(l) = v["lead"].as_str().filter(|s| !s.is_empty()) {
            lead = l.to_owned();
        }
    }
    if !title.is_empty() {
        preview = Some((title.clone(), lead.clone()));
        let _ = write!(
            cards,
            r#"<div class="art-sum-card"><label>Материал ({blocks} блоков)</label><b>{}</b><small>{}</small></div>"#,
            esc(&cut(&title, 90)),
            esc(&cut(&lead, 140))
        );
    }

    // 3. Latest QA gate verdict (find highest iteration dir)
    let mut latest_gate = None;
    for iter in (0..6).rev() {
        let p = root.join(format!("qa_gate/{iter}/gate.json"));
        if let Ok(raw) = fs::read_to_string(&p)
            && let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw)
        {
            latest_gate = Some((iter + 1, v));
            break;
        }
    }
    if let Some((iter, v)) = latest_gate {
        let blocking = v["blocking"].as_u64().unwrap_or(0);
        let fc_sum = v["factcheck"]["summary"].as_str().unwrap_or_default();
        let _ = write!(
            cards,
            r#"<div class="art-sum-card"><label>Вердикт ОТК (круг {iter})</label><b>{}</b><small>{}</small></div>"#,
            if blocking == 0 {
                "Принято · 0 ошибок".into()
            } else {
                format!("Блокирующих замечаний: {blocking}")
            },
            esc(&cut(fc_sum, 140))
        );
    }

    // 4. Scout verdicts summary (for porf-scout runs)
    if let Ok(raw) = fs::read_to_string(root.join("probe/verdicts.json"))
        && let Ok(arr) = serde_json::from_str::<Vec<serde_json::Value>>(&raw)
    {
        let accepted = arr
            .iter()
            .filter(|v| v["accepted"].as_bool() == Some(true))
            .count();
        let _ = write!(
            cards,
            r#"<div class="art-sum-card"><label>Итоги разведки</label><b>Принято {accepted} из {} кандидатов</b><small>Проверены свежесть и попадание в темы Пульса</small></div>"#,
            arr.len()
        );
    }

    (preview, cards)
}

fn raw_artifact_blocks(run_id: &str) -> String {
    let root = std::path::Path::new("var/factory").join(run_id);
    if !root.is_dir() {
        return String::new();
    }
    let candidates = [
        ("Source Vault (vault/dossier.json)", "vault/dossier.json"),
        ("Итоговая статья (article.json)", "article.json"),
        ("Beat Sheet", "beat_sheet/beat_sheet.json"),
        ("Черновик (draft/story.json)", "draft/story.json"),
        ("Линтер (lint_check/0/lint.json)", "lint_check/0/lint.json"),
        (
            "Фактчек (factcheck/0/factcheck.json)",
            "factcheck/0/factcheck.json",
        ),
        ("ОТК (qa_gate/0/gate.json)", "qa_gate/0/gate.json"),
        ("План/Статьи (write/articles.json)", "write/articles.json"),
        ("Выпуск (cover/issue.json)", "cover/issue.json"),
    ];
    let mut out = String::new();
    for (label, rel) in candidates {
        let path = root.join(rel);
        if let Ok(raw) = fs::read_to_string(&path) {
            let _ = write!(
                out,
                r#"<details class="cab-details"><summary><b>{label}</b> · {} Б</summary><pre class="live-log">{}</pre></details>"#,
                raw.len(),
                esc(&cut(&raw, 40_000))
            );
        }
    }
    out
}

pub(super) fn body_fragment(run_id: &str) -> Result<String> {
    let d = db()?;
    let Some(detail) = runtime::get_run(&d, run_id)? else {
        bail!("Прогон '{run_id}' не найден");
    };
    let s = &detail.summary;
    let now_ts = Local::now().timestamp();
    let dur = if s.status == "running" {
        now_ts - s.started_at
    } else {
        s.updated_at - s.started_at
    };
    let (status_txt, status_cls) = status_meta(&s.status);
    let (preview, summary_cards) = preview_summary_cards(&s.run_id);

    // Context-aware top action banner (LangGraph Studio / Temporal style)
    let banner = match s.status.as_str() {
        "waiting_human" => {
            let prev_html = preview
                .as_ref()
                .map(|(t, l)| format!(r#"<p class="hitl-prev"><b>{}</b> — {}</p>"#, esc(t), esc(l)))
                .unwrap_or_default();
            format!(
                r#"<section class="mc-banner is-warn"><div><label>Требуется решение редактора (HITL)</label><h3>{}</h3>{prev_html}</div><div class="cab-actions"><button type="button" class="btn-primary" data-run-act="approve" data-run-id="{}">✓ Утвердить и опубликовать</button><button type="button" class="btn-ghost" data-run-act="cancel" data-run-id="{}">Отменить</button></div></section>"#,
                esc(if s.note.is_empty() {
                    "Материал готов к публикации и ждёт вашего подтверждения"
                } else {
                    &s.note
                }),
                esc(&s.run_id),
                esc(&s.run_id)
            )
        }
        "running" => format!(
            r#"<section class="mc-banner is-run"><div><label>Выполняется прямо сейчас</label><h3>Этап: {} ({}) · идёт {}</h3><p id="run-live-msg" class="muted-sm">{}</p></div><div class="cab-actions"><button type="button" class="btn-ghost" data-run-act="cancel" data-run-id="{}">⏹ Остановить</button></div></section>"#,
            stage_label(&s.state),
            esc(&s.state),
            fmt_dur(dur),
            esc(if s.note.is_empty() {
                "Обновляется автоматически по SSE…"
            } else {
                &s.note
            }),
            esc(&s.run_id)
        ),
        "error" | "interrupted" | "cancelled" | "rejected" => {
            let can_retry = matches!(
                s.graph_id.as_str(),
                "porf-newsroom" | "porf-edition" | "porf-scout"
            );
            let retry_btn = if can_retry {
                format!(
                    r#"<button type="button" class="btn-primary" data-run-act="retry" data-run-id="{}">↻ Продолжить с места сбоя</button>"#,
                    esc(&s.run_id)
                )
            } else {
                String::new()
            };
            format!(
                r#"<section class="mc-banner is-err"><div><label>{status_txt} на этапе «{}»</label><h3>{}</h3></div><div class="cab-actions">{retry_btn}</div></section>"#,
                stage_label(&s.state),
                esc(if s.note.is_empty() {
                    "Выполнение остановлено"
                } else {
                    &s.note
                })
            )
        }
        "done" if !s.published_id.is_empty() => format!(
            r#"<section class="mc-banner is-ok"><div><label>Материал опубликован</label><h3>Прогон завершён за {} ({} запросов, {} токенов)</h3></div><div class="cab-actions"><a class="btn-primary btn-link" href="/read/{}">Читать статью ↗</a></div></section>"#,
            fmt_dur(dur),
            s.requests,
            s.tokens,
            esc(&s.published_id)
        ),
        _ => String::new(),
    };

    let mut step_rows = String::new();
    let mut prev_ts = s.started_at;
    let graph_opt = graph_for_id(&s.graph_id);
    let inner_loops = graph_opt
        .as_ref()
        .map(factory::check::loop_body_states)
        .unwrap_or_default();
    let can_replay_graph = graph_opt.is_some() && s.status != "running";
    let mut replay_seen = std::collections::HashSet::new();
    for StepLog {
        state,
        instance,
        status,
        note,
        stamp,
        duration_ms,
        attempt,
        artifact_hash,
        ..
    } in &detail.steps
    {
        let dt = (stamp - prev_ts).max(0);
        prev_ts = *stamp;
        let dur_txt = if *duration_ms >= 1000 {
            format!("{:.1} с", *duration_ms as f64 / 1000.0)
        } else if *duration_ms > 0 {
            format!("{duration_ms} мс")
        } else {
            format!("+{dt} с")
        };
        let (st_txt, _) = status_meta(status);
        let attempt_badge = if *attempt > 1 {
            format!(r#" <span class="mono-sm">поп. #{attempt}</span>"#)
        } else {
            String::new()
        };
        let hash_badge = if !artifact_hash.is_empty() {
            format!(
                r#" <code class="mono-sm" title="SHA-256 артефактов">#{}</code>"#,
                esc(artifact_hash)
            )
        } else {
            String::new()
        };
        let inst_clean = if instance == "[]" || instance.is_empty() {
            "—".to_owned()
        } else {
            format!(
                "#{}",
                instance
                    .trim_matches(|c| c == '[' || c == ']')
                    .parse::<usize>()
                    .map(|n| n + 1)
                    .unwrap_or(1)
            )
        };
        let note_clean = if note == state { "" } else { note.as_str() };
        let replayable = can_replay_graph
            && !inner_loops.contains_key(state)
            && replay_seen.insert(state.clone())
            && !matches!(
                state.as_str(),
                "done"
                    | "rejected"
                    | "qa_iter_done"
                    | "final_route"
                    | "qa_route"
                    | "viable_check"
                    | "approval_check"
                    | "found"
            );
        let replay_btn = if replayable {
            format!(
                r#"<button type="button" class="btn-sm" data-run-replay="{}" data-run-id="{}">↻ С этапа</button>"#,
                esc(state),
                esc(&s.run_id)
            )
        } else {
            String::new()
        };
        let _ = write!(
            step_rows,
            r#"<tr class="{}"><td>{}</td><td><b>{}</b> <code class="mono-sm">{}</code></td><td>{inst_clean}</td><td>{dur_txt}</td><td>{st_txt}{attempt_badge}</td><td>{}{hash_badge}</td><td class="jn-acts">{replay_btn}</td></tr>"#,
            esc(status),
            fmt_ts(*stamp),
            stage_label(state),
            esc(state),
            esc(note_clean)
        );
    }

    let mut children_html = String::new();
    if !detail.children.is_empty() {
        children_html.push_str(
            r#"<section class="cab-card"><h3>Статьи внутри выпуска</h3><table class="jn-table"><thead><tr><th>Сюжет</th><th>Этап</th><th>Статус</th><th>Запросы / токены</th><th></th></tr></thead><tbody>"#,
        );
        for ch in &detail.children {
            let (cst, ccls) = status_meta(&ch.status);
            let art_link = if !ch.published_id.is_empty() {
                format!(
                    r#"<a href="/read/{}">Статья ↗</a> · "#,
                    esc(&ch.published_id)
                )
            } else {
                String::new()
            };
            let _ = write!(
                children_html,
                r#"<tr class="{}"><td><a href="/runs/{}"><b>{}</b></a></td><td>{}</td><td><span class="mc-badge {ccls}">{cst}</span></td><td>{} / {} ({}+{})</td><td>{art_link}<a href="/runs/{}">Инспектор →</a></td></tr>"#,
                esc(&ch.status),
                esc(&ch.run_id),
                esc(&ch.title),
                stage_label(&ch.state),
                ch.requests,
                ch.tokens,
                ch.input_tokens,
                ch.output_tokens,
                esc(&ch.run_id)
            );
        }
        children_html.push_str("</tbody></table></section>");
    }

    let parent_link = if s.parent_run_id.is_empty() {
        String::new()
    } else {
        format!(
            r#" · <a href="/runs/{}">← К выпуску</a>"#,
            esc(&s.parent_run_id)
        )
    };
    let stepper = render_stepper(&detail);
    let bus_json = serde_json::to_string_pretty(&detail.bus).unwrap_or_default();
    let raw_artifacts = raw_artifact_blocks(&s.run_id);
    let summary_section = if summary_cards.is_empty() {
        String::new()
    } else {
        format!(r#"<section class="art-sum-grid">{summary_cards}</section>"#)
    };

    let tok_meta = if s.tokens > 0 {
        format!(
            " · токенов {} (in {} / out {})",
            s.tokens, s.input_tokens, s.output_tokens
        )
    } else {
        String::new()
    };

    let graph_diag_html = graph_opt
        .as_ref()
        .map(|g| {
            let mm = factory::check::export_mermaid(g);
            format!(
                r#"<details class="cab-card cab-details">
    <summary><b>Схема графа Millwright ({})</b> · <a href="/api/graphs/{}/mermaid" target="_blank">Mermaid ↗</a> · <a href="/api/graphs/{}/dot" target="_blank">DOT ↗</a></summary>
    <pre class="live-log">{}</pre>
  </details>"#,
                esc(&g.id),
                esc(&g.id),
                esc(&g.id),
                esc(&mm)
            )
        })
        .unwrap_or_default();

    Ok(format!(
        r#"<header class="mc-head">
    <div class="mc-head-left">
      <h1>{}</h1>
      <span class="mc-badge {status_cls}"><span class="mc-dot"></span>{status_txt}</span>
    </div>
    <div class="mc-head-actions">
      <a class="cab-jump" href="/desk">← Центр управления</a>
      <a class="cab-jump" href="/journal">Сырые логи ↗</a>
    </div>
  </header>
  <output id="run-act-out" class="mc-toast" role="status"></output>
  {banner}
  <section class="cab-card">
    <div class="cab-card-head">
      <h3>Ход выполнения{parent_link}</h3>
      <span class="mono-sm">старт {} · {} · запросов {}{tok_meta}</span>
    </div>
    {stepper}
  </section>
  {summary_section}
  {children_html}
  <section class="cab-card">
    <div class="cab-card-head"><h3>Хронология шагов</h3><small>всего записей: {}</small></div>
    <div class="jn-scroll"><table class="jn-table"><thead><tr><th>Время</th><th>Этап</th><th>Круг</th><th>Время</th><th>Статус</th><th>Результат</th><th></th></tr></thead><tbody>{step_rows}</tbody></table></div>
  </section>
  {graph_diag_html}
  <details class="cab-card cab-details">
    <summary><b>Технические артефакты и шина скаляров (для отладки)</b></summary>
    <details class="cab-details"><summary><b>ScalarBus (config / data / retries)</b></summary><pre class="live-log">{}</pre></details>
    {raw_artifacts}
  </details>"#,
        esc(&s.title),
        fmt_ts(s.started_at),
        fmt_dur(dur),
        s.requests,
        detail.steps.len(),
        esc(&bus_json)
    ))
}

pub(super) fn page(run_id: &str) -> Result<Html<String>> {
    let d = db()?;
    let Some(detail) = runtime::get_run(&d, run_id)? else {
        bail!("Прогон '{run_id}' не найден");
    };
    let frag = body_fragment(run_id)?;
    let body = format!(
        r#"<div class="cabinet run-inspector" data-inspect-run="{}" data-run-status="{}">{frag}</div>"#,
        esc(run_id),
        esc(&detail.summary.status)
    );
    Ok(shell(&format!("Прогон · {}", detail.summary.title), body))
}

pub(super) async fn cancel(Route(id): Route<String>) -> Response {
    runtime::cancel_run(&id);
    info!("factory", "Запрошена остановка прогона {id}");
    format!("Запрошена остановка прогона {id}").into_response()
}

pub(super) async fn approve(Route(id): Route<String>) -> Response {
    let Ok(d) = db() else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    let Ok(Some(detail)) = runtime::get_run(&d, &id) else {
        return (StatusCode::NOT_FOUND, "Прогон не найден").into_response();
    };
    match runtime::approve_run(&d, &id) {
        Ok(true) => {}
        Ok(false) => {
            return (StatusCode::CONFLICT, "Прогон не ждёт утверждения").into_response();
        }
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
    if !try_claim_task(&format!("approve:{id}")) {
        return (StatusCode::CONFLICT, "Утверждение уже обрабатывается").into_response();
    }
    let graph_id = detail.summary.graph_id.clone();
    let run_id = id.clone();
    tokio::spawn(async move {
        let res = match graph_id.as_str() {
            "porf-newsroom" => newsroom::resume(&run_id).await.map(|_| ()),
            "porf-edition" => desk::issue_resume(&run_id).await,
            "porf-scout" => scout::resume(&run_id).await,
            _ => Err(anyhow::anyhow!("Неизвестный граф {graph_id}")),
        };
        if let Err(e) = res {
            warn!("factory", "После утверждения {run_id}: {e:#}");
        }
        release_task(&format!("approve:{run_id}"));
    });
    (
        StatusCode::ACCEPTED,
        format!("Прогон {id} утверждён, продолжаем публикацию"),
    )
        .into_response()
}

pub(super) async fn retry(Route(id): Route<String>) -> Response {
    let Ok(d) = db() else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    let Ok(Some(detail)) = runtime::get_run(&d, &id) else {
        return (StatusCode::NOT_FOUND, "Прогон не найден").into_response();
    };
    if !try_claim_task(&format!("retry:{id}")) {
        return (StatusCode::CONFLICT, "Этот прогон уже перезапускается").into_response();
    }
    let graph_id = detail.summary.graph_id.clone();
    let run_id = id.clone();
    tokio::spawn(async move {
        let res = match graph_id.as_str() {
            "porf-newsroom" => newsroom::resume(&run_id).await.map(|_| ()),
            "porf-edition" => desk::issue_resume(&run_id).await,
            "porf-scout" => scout::resume(&run_id).await,
            _ => Err(anyhow::anyhow!("Неизвестный граф {graph_id}")),
        };
        if let Err(e) = res {
            warn!("factory", "Повторный прогон {run_id}: {e:#}");
        }
        release_task(&format!("retry:{run_id}"));
    });
    (
        StatusCode::ACCEPTED,
        format!("Запущено продолжение прогона {id}"),
    )
        .into_response()
}

pub(super) async fn replay(Route((id, state)): Route<(String, String)>) -> Response {
    let Ok(d) = db() else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    let Ok(Some(detail)) = runtime::get_run(&d, &id) else {
        return (StatusCode::NOT_FOUND, "Прогон не найден").into_response();
    };
    let Some(g) = graph_for_id(&detail.summary.graph_id) else {
        return (StatusCode::BAD_REQUEST, "Неизвестный граф").into_response();
    };
    if let Err(e) = runtime::rewind_run(&d, &g, &id, &state) {
        return (StatusCode::CONFLICT, e.to_string()).into_response();
    }
    if !try_claim_task(&format!("replay:{id}")) {
        return (StatusCode::CONFLICT, "Этот прогон уже перезапускается").into_response();
    }
    let graph_id = detail.summary.graph_id.clone();
    let run_id = id.clone();
    let st = state.clone();
    tokio::spawn(async move {
        let res = match graph_id.as_str() {
            "porf-newsroom" => newsroom::resume(&run_id).await.map(|_| ()),
            "porf-edition" => desk::issue_resume(&run_id).await,
            "porf-scout" => scout::resume(&run_id).await,
            _ => Err(anyhow::anyhow!("Неизвестный граф {graph_id}")),
        };
        if let Err(e) = res {
            warn!("factory", "Перезапуск {run_id} с этапа {st}: {e:#}");
        }
        release_task(&format!("replay:{run_id}"));
    });
    (
        StatusCode::ACCEPTED,
        format!("Запущен перезапуск {id} с этапа «{}»", stage_label(&state)),
    )
        .into_response()
}
