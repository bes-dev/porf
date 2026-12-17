//! Визуальный инспектор прогонов Тёмной Фабрики (/runs/{id}):
//! SVG-схема графа, дочерние прогоны, пошаговый журнал `factory_steps`,
//! инспектор `ScalarBus` и артефактов, кнопки отмены и перезапуска.

use super::*;
use crate::factory::runtime::{self, RunDetail, StepLog};
use chrono::DateTime;
use std::collections::{HashMap, HashSet};

fn fmt_ts(secs: i64) -> String {
    DateTime::from_timestamp(secs, 0)
        .unwrap_or_default()
        .with_timezone(&Local)
        .format("%d.%m %T")
        .to_string()
}

fn graph_nodes(graph_id: &str) -> Vec<&'static str> {
    match graph_id {
        "porf-edition" => vec![
            "gather", "ideas", "plan", "write", "extras", "cover", "publish", "done",
        ],
        "porf-scout" => vec!["audit", "search", "probe", "found", "connect", "done"],
        _ => vec![
            "ingest",
            "field_report",
            "verify_vault",
            "viable_check",
            "beat_sheet",
            "draft",
            "qa_loop",
            "final_route",
            "polish",
            "human_review",
            "publish",
            "done",
        ],
    }
}

fn render_dag_svg(detail: &RunDetail) -> String {
    let nodes = graph_nodes(&detail.summary.graph_id);
    let done_states: HashSet<&str> = detail
        .steps
        .iter()
        .filter(|s| s.status == "done")
        .map(|s| s.state.as_str())
        .collect();
    let cur = detail.summary.state.as_str();
    let st = detail.summary.status.as_str();

    let w = 114usize;
    let gap = 18usize;
    let total_w = nodes.len() * (w + gap) + 16;
    let mut svg = format!(
        r#"<div class="dag-wrap"><svg viewBox="0 0 {total_w} 68" class="dag-svg" role="img" aria-label="Граф {}">"#,
        esc(&detail.summary.graph_id)
    );
    for (idx, name) in nodes.iter().enumerate() {
        let x = 8 + idx * (w + gap);
        let fill = if *name == cur {
            match st {
                "done" => "#15803d",
                "error" | "rejected" | "cancelled" | "interrupted" => "#b91c1c",
                _ => "#5031bf",
            }
        } else if done_states.contains(name) || detail.produced.contains_key(*name) {
            "#15803d"
        } else {
            "#71717a"
        };
        if idx + 1 < nodes.len() {
            let x1 = x + w;
            let x2 = x1 + gap;
            let _ = write!(
                svg,
                r#"<line x1="{x1}" y1="34" x2="{x2}" y2="34" stroke="currentColor" stroke-opacity=".35" stroke-width="2"/>"#
            );
        }
        let cx = x + w / 2;
        let _ = write!(
            svg,
            r#"<rect x="{x}" y="14" width="{w}" height="40" rx="8" fill="{fill}" fill-opacity=".14" stroke="{fill}" stroke-width="1.8"/><text x="{cx}" y="38" text-anchor="middle" font-size="11" font-family="monospace" fill="{fill}">{}</text>"#,
            esc(name)
        );
    }
    svg.push_str("</svg></div>");
    svg
}

fn artifact_blocks(run_id: &str) -> String {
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

pub(super) fn page(run_id: &str) -> Result<Html<String>> {
    let d = db()?;
    let Some(detail) = runtime::get_run(&d, run_id)? else {
        bail!("Прогон '{run_id}' не найден");
    };
    let s = &detail.summary;
    let dur = (s.updated_at - s.started_at).max(0);
    let actions = {
        let mut a = String::new();
        if s.status == "waiting_human" {
            let _ = write!(
                a,
                r#"<button type="button" class="btn-primary" data-run-act="approve" data-run-id="{}">Утвердить и продолжить</button>"#,
                esc(&s.run_id)
            );
        }
        if s.status == "running" {
            let _ = write!(
                a,
                r#"<button type="button" class="btn-ghost" data-run-act="cancel" data-run-id="{}">Остановить</button>"#,
                esc(&s.run_id)
            );
        }
        if matches!(
            s.status.as_str(),
            "error" | "interrupted" | "cancelled" | "rejected"
        ) && matches!(
            s.graph_id.as_str(),
            "porf-newsroom" | "porf-edition" | "porf-scout"
        ) {
            let _ = write!(
                a,
                r#"<button type="button" class="btn-primary" data-run-act="retry" data-run-id="{}">Продолжить с места сбоя</button>"#,
                esc(&s.run_id)
            );
        }
        a
    };

    let mut step_rows = String::new();
    let mut prev_ts = s.started_at;
    let mut step_counts: HashMap<&str, usize> = HashMap::new();
    for StepLog {
        state,
        instance,
        status,
        note,
        stamp,
        ..
    } in &detail.steps
    {
        *step_counts.entry(state.as_str()).or_default() += 1;
        let dt = (stamp - prev_ts).max(0);
        prev_ts = *stamp;
        let _ = write!(
            step_rows,
            r#"<tr class="{}"><td>{}</td><td><code>{}</code></td><td>{}</td><td>+{dt} с</td><td>{}</td><td>{}</td></tr>"#,
            esc(status),
            fmt_ts(*stamp),
            esc(state),
            esc(instance),
            esc(status),
            esc(note)
        );
    }

    let mut children_html = String::new();
    if !detail.children.is_empty() {
        children_html.push_str(
            r#"<section class="cab-card"><h3>Дочерние прогоны статей</h3><table class="jn-table"><thead><tr><th>Прогон</th><th>Сюжет</th><th>Состояние</th><th>Статус</th><th>Запросы / токены</th></tr></thead><tbody>"#,
        );
        for ch in &detail.children {
            let _ = write!(
                children_html,
                r#"<tr class="{}"><td><a href="/runs/{}">{}</a></td><td>{}</td><td><code>{}</code></td><td>{}</td><td>{} / {} ({}+{})</td></tr>"#,
                esc(&ch.status),
                esc(&ch.run_id),
                esc(&ch.run_id),
                esc(&ch.title),
                esc(&ch.state),
                esc(&ch.status),
                ch.requests,
                ch.tokens,
                ch.input_tokens,
                ch.output_tokens
            );
        }
        children_html.push_str("</tbody></table></section>");
    }

    let parent_link = if s.parent_run_id.is_empty() {
        String::new()
    } else {
        format!(
            r#" · <a href="/runs/{}">Родительский прогон ↗</a>"#,
            esc(&s.parent_run_id)
        )
    };
    let dag = render_dag_svg(&detail);
    let bus_json = serde_json::to_string_pretty(&detail.bus).unwrap_or_default();
    let artifacts = artifact_blocks(&s.run_id);

    let body = format!(
        r#"<div class="cabinet">
  <div class="cab-top">
    <div class="cab-top-left">
      <h1>{}</h1>
      <span class="cab-state-pill {}">{}</span>
    </div>
    <div class="cab-actions">
      {actions}
      <a class="cab-jump" href="/desk">← Кабинет</a>
      <a class="cab-jump" href="/journal">Журнал ↗</a>
    </div>
  </div>
  <output id="run-act-out" class="cab-signal"></output>
  <section class="cab-card">
    <div class="cab-card-head">
      <h3>Граф <code>{}</code> · <code>{}</code>{parent_link}</h3>
      <span class="mono-sm">старт {} · длительность {dur} с · запросов {} · токенов {} (in {} / out {})</span>
    </div>
    {dag}
    <p class="muted-sm">{}</p>
  </section>
  {children_html}
  <section class="cab-card">
    <div class="cab-card-head"><h3>Шаги выполнения (factory_steps)</h3><small>всего записей: {}</small></div>
    <div class="jn-scroll"><table class="jn-table"><thead><tr><th>Время</th><th>Состояние</th><th>Экземпляр</th><th>Δ</th><th>Статус</th><th>Заметка</th></tr></thead><tbody>{step_rows}</tbody></table></div>
  </section>
  <section class="cab-card">
    <h3>Артефакты и шина скаляров</h3>
    <details class="cab-details"><summary><b>ScalarBus (config / data / retries)</b></summary><pre class="live-log">{}</pre></details>
    {artifacts}
  </section>
</div>"#,
        esc(&s.title),
        esc(&s.status),
        esc(&s.status),
        esc(&s.graph_id),
        esc(&s.run_id),
        fmt_ts(s.started_at),
        s.requests,
        s.tokens,
        s.input_tokens,
        s.output_tokens,
        esc(&s.note),
        detail.steps.len(),
        esc(&bus_json)
    );
    Ok(shell(&format!("Прогон {}", s.run_id), body))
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
            "porf-edition" => desk::issue().await,
            "porf-scout" => scout::run().await,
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
            "porf-edition" => desk::issue().await,
            "porf-scout" => scout::run().await,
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
