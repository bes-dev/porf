//! Интерактивные действия читателя/кабинета, SSE-поток журнала, управление Пульсом и шлюзы MCP/Seismograph.

use super::*;

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct Action {
    pub(super) op: String,
    pub(super) quote: String,
    pub(super) note: String,
    pub(super) value: i64,
}

pub(super) async fn change(id: String, a: Action) -> Result<String> {
    let (_, _, item) = find_article(&id)?.context("Статья не найдена")?;
    let d = db()?;
    match a.op.as_str() {
        "star" | "done" | "follow" | "progress" => {
            let field = a.op;
            let val = if field == "progress" {
                a.value.clamp(0, 100)
            } else {
                a.value.clamp(0, 1)
            };
            d.execute(
                &format!(
                    "INSERT INTO marks(id,{field}) VALUES(?1,?2) ON CONFLICT(id) DO UPDATE SET {field}=?2"
                ),
                params![id, val],
            )?;
        }
        "exemplar" => {
            let excerpt = if !a.quote.trim().is_empty() {
                a.quote
            } else {
                item.story
                    .blocks
                    .iter()
                    .filter(|b| b.kind.is_empty() || b.kind == "prose")
                    .take(2)
                    .map(|b| b.text.as_str())
                    .collect::<Vec<_>>()
                    .join("\n\n")
            };
            memory::save_feedback(&id, "exemplar", &excerpt, "Одобрено как эталон стиля")?;
        }
        "anti" => {
            ensure!(!a.note.trim().is_empty(), "Опишите замечание по стилю");
            memory::save_feedback(&id, "anti", &a.quote, &a.note)?;
        }
        "remove" => {
            d.execute("DELETE FROM notes WHERE n=? AND id=?", params![a.value, id])?;
        }
        "note" | "ask" => {
            ensure!(
                a.quote.chars().count() <= 4000
                    && a.note.chars().count() <= 2000
                    && !a.note.trim().is_empty(),
                "Проверьте длину заметки"
            );
            d.execute(
                "INSERT INTO notes(id,quote,note,answer) VALUES(?,?,?,'')",
                params![id, a.quote, a.note],
            )?;
            let note_id = d.last_insert_rowid();
            cms::fire_webhook_event(
                "article.commented",
                json!({
                    "article_id": id,
                    "note_id": note_id,
                    "kind": a.op,
                    "quote": a.quote,
                    "note": a.note,
                }),
            );
        }
        _ => bail!("Неизвестная команда"),
    }
    Ok("OK".into())
}

#[derive(Deserialize)]
pub(super) struct Search {
    pub(super) q: String,
}

pub(super) async fn update(Route(id): Route<String>, Form(a): Form<Action>) -> Response {
    match change(id, a).await {
        Ok(s) => s.into_response(),
        Err(e) => {
            warn!("web", "{e:#}");
            (
                StatusCode::BAD_REQUEST,
                "Не удалось сохранить. Проверьте журнал редакции.",
            )
                .into_response()
        }
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct StoryQuestionForm {
    question: String,
}

/// Публичный вопрос читателя по сюжету (`POST /a/{slug}/ask`):
/// сохраняет вопрос в `notes` и отправляет webhook `article.question` внешнему агенту `reader-qa`.
pub(super) async fn ask_story_question(
    Route(slug): Route<String>,
    Form(f): Form<StoryQuestionForm>,
) -> Response {
    let q = f.question.trim().to_owned();
    if q.is_empty() || q.chars().count() > 600 {
        return (
            StatusCode::BAD_REQUEST,
            "Задайте вопрос длиной от 1 до 600 символов",
        )
            .into_response();
    }
    let res = tokio::task::spawn_blocking(move || -> Result<(String, i64, String)> {
        let Some((_, _, art)) = find_article_by_slug(&slug)? else {
            bail!("Сюжет не найден");
        };
        ensure!(art.is_public(), "Сюжет не найден");
        let d = db()?;
        d.execute(
            "INSERT INTO notes(id,quote,note,answer) VALUES(?1,'',?2,'')",
            params![art.id, q],
        )?;
        let note_id = d.last_insert_rowid();
        Ok((art.id, note_id, q))
    })
    .await;
    match res {
        Ok(Ok((article_id, note_id, question))) => {
            cms::fire_webhook_event(
                "article.question",
                json!({
                    "article_id": article_id,
                    "note_id": note_id,
                    "question": question,
                }),
            );
            "Вопрос принят и отправлен агенту по первоисточникам — ответ появится здесь после проверки."
                .into_response()
        }
        Ok(Err(e)) => (StatusCode::NOT_FOUND, e.to_string()).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

/// Запрос сборки выпуска внешним оркестраторам (Millwright / агенты) через исходящий webhook `edition.requested`.
pub(super) async fn build() -> Response {
    let section = profile::get().special_section.clone();
    cms::fire_webhook_event(
        "edition.requested",
        json!({
            "requested_at": Local::now().timestamp(),
            "special_section": section,
        }),
    );
    info!("cms", "Отправлен webhook edition.requested");
    (
        StatusCode::ACCEPTED,
        "Запрос на выпуск отправлен подключённым агентам (webhook edition.requested)",
    )
        .into_response()
}

pub(super) async fn run_job(Route(job): Route<String>) -> Response {
    if !ops::MANUAL.contains(&job.as_str()) {
        return StatusCode::NOT_FOUND.into_response();
    }
    tokio::spawn(async move { ops::run_now(&job).await });
    StatusCode::ACCEPTED.into_response()
}

pub(super) async fn control(Route(action): Route<String>) -> Response {
    let result = match action.as_str() {
        "pause" => ops::toggle_pause(true),
        "resume" => ops::toggle_pause(false),
        "backup" => tokio::task::spawn_blocking(|| config().and_then(|c| ops::backup(&c)))
            .await
            .unwrap_or_else(|e| Err(e.into())),
        _ => return StatusCode::NOT_FOUND.into_response(),
    };
    match result {
        Ok(()) => StatusCode::OK.into_response(),
        Err(e) => (StatusCode::CONFLICT, e.to_string()).into_response(),
    }
}

pub(super) async fn sse_events()
-> Sse<impl futures_core::Stream<Item = Result<SseEvent, std::convert::Infallible>>> {
    let mut j_rx = journal::subscribe();
    let (tx, rx) = tokio::sync::mpsc::channel::<SseEvent>(64);
    tokio::spawn(async move {
        loop {
            tokio::select! {
                ev = j_rx.recv() => {
                    if let Ok(ev) = ev
                        && let Ok(data) = serde_json::to_string(&ev)
                        && tx.send(SseEvent::default().event("journal").data(data)).await.is_err()
                    {
                        break;
                    }
                }
                _ = tx.closed() => break,
            }
        }
    });
    let stream = SseChannelStream(rx);
    Sse::new(stream).keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
}

pub(super) struct SseChannelStream(tokio::sync::mpsc::Receiver<SseEvent>);

impl futures_core::Stream for SseChannelStream {
    type Item = Result<SseEvent, std::convert::Infallible>;
    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        self.0.poll_recv(cx).map(|opt| opt.map(Ok))
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct InvestigateForm {
    topic: String,
    urls: String,
}

fn emit_investigation_request(topic: &str, urls: &str, source: &str) {
    cms::fire_webhook_event(
        "investigation.requested",
        json!({
            "topic": topic,
            "urls": urls,
            "section": profile::get().special_section,
            "source": source,
            "requested_at": Local::now().timestamp(),
        }),
    );
    info!("cms", "Заявка investigation.requested ({source}): {topic}");
}

pub(super) async fn order_investigation(Form(f): Form<InvestigateForm>) -> Response {
    let topic = f.topic.trim().to_owned();
    let urls = f.urls.trim().to_owned();
    if topic.is_empty() || topic.chars().count() > 300 {
        return (
            StatusCode::BAD_REQUEST,
            "Укажите тему материала (до 300 символов)",
        )
            .into_response();
    }
    emit_investigation_request(&topic, &urls, "desk");
    format!("Заявка «{topic}» отправлена внешним агентам (webhook investigation.requested).")
        .into_response()
}

pub(super) async fn download_epub(Route(n): Route<i64>) -> Response {
    let Ok(Some(issue)) = get_issue(n) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let date = issue.date.clone();
    let Ok(bytes) = tokio::task::spawn_blocking(move || delivery::build_epub(n, &issue)).await
    else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    let slug = profile::slug();
    let disp = format!("attachment; filename=\"{slug}-{n:03}-{date}.epub\"");
    (
        [
            (
                axum::http::header::CONTENT_TYPE,
                "application/epub+zip".to_owned(),
            ),
            (axum::http::header::CONTENT_DISPOSITION, disp),
        ],
        bytes,
    )
        .into_response()
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct StreamPostForm {
    text: String,
    mode: String,
}

pub(super) async fn stream_post(Form(f): Form<StreamPostForm>) -> Response {
    let text = f.text.trim();
    if text.is_empty() || text.chars().count() > 2000 {
        return (StatusCode::BAD_REQUEST, "Напишите текст (до 2000 символов)").into_response();
    }
    let url = text
        .split_whitespace()
        .find(|w| w.starts_with("https://"))
        .unwrap_or_default()
        .trim_end_matches([',', '.', ')', ']'])
        .to_owned();
    let item = match pulse::post_note(text, &url) {
        Ok(i) => i,
        Err(e) => return (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    };
    match f.mode.as_str() {
        "like" => {
            let _ = pulse::like(&item.id, true);
            "Опубликовано в потоке и добавлено в заявки ♥".into_response()
        }
        "investigate" => {
            emit_investigation_request(&item.title, &item.url, "pulse_post");
            "Опубликовано и отправлено внешним агентам (webhook) ⚡".into_response()
        }
        _ => "Опубликовано в потоке".into_response(),
    }
}

pub(super) async fn stream_investigate(Route(id): Route<String>) -> Response {
    let Ok(Some(item)) = pulse::get_item(&id) else {
        return (StatusCode::NOT_FOUND, "Запись не найдена").into_response();
    };
    let preview = cut(&item.title, 70);
    emit_investigation_request(&item.title, &item.url, "pulse");
    format!("Отправлено агентам (webhook): «{preview}»").into_response()
}

pub(super) async fn stream_save(Route(id): Route<String>, Form(a): Form<Action>) -> Response {
    let Ok(d) = db() else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    let val = a.value.clamp(0, 1);
    match d.execute(
        "INSERT INTO marks(id,star) VALUES(?1,?2) ON CONFLICT(id) DO UPDATE SET star=?2",
        params![id, val],
    ) {
        Ok(_) => StatusCode::OK.into_response(),
        Err(_) => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}

pub(super) async fn stream_delete(Route(id): Route<String>) -> Response {
    match pulse::delete_note(&id) {
        Ok(()) => StatusCode::OK.into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct StreamCheckQuery {
    since: i64,
}

pub(super) async fn stream_check(Query(q): Query<StreamCheckQuery>) -> Response {
    match pulse::count_since(q.since) {
        Ok((count, latest)) => {
            axum::Json(json!({"count": count, "latest": latest})).into_response()
        }
        Err(_) => axum::Json(json!({"count": 0, "latest": q.since})).into_response(),
    }
}

/// HTTP-шлюз Publishing MCP (`POST /mcp/publish`) с пробросом роли токена (Multi-Producer RBAC).
pub(super) async fn api_mcp_publish(
    headers: axum::http::HeaderMap,
    axum::Json(msg): axum::Json<serde_json::Value>,
) -> Response {
    let role = caller_role(&headers);
    match crate::mcp::handle_publish_rpc_as(&msg, &role).await {
        Some(reply) => axum::Json(reply).into_response(),
        None => StatusCode::NO_CONTENT.into_response(),
    }
}

#[derive(Debug, Deserialize, Default)]
#[serde(default)]
pub(super) struct SeismographSignalPayload {
    id: String,
    kind: String,
    severity: String,
    title: String,
    detail: String,
    url: String,
    entity: String,
    magnitude: f64,
    z_score: f64,
    created_at: i64,
}

fn ingest_seismograph_signal_into(
    d: &rusqlite::Connection,
    p: &SeismographSignalPayload,
) -> Result<(bool, String)> {
    let title = net::clean(&p.title);
    ensure!(!title.is_empty(), "empty seismograph signal title");
    let raw_id = if p.id.trim().is_empty() {
        digest(&format!("{}:{}:{}", p.kind, title, p.url))
    } else {
        p.id.trim().to_owned()
    };
    let key = format!("seismo:{raw_id}");
    let at = if p.created_at > 0 {
        p.created_at
    } else {
        pulse::now()
    };
    let kind = if p.kind.trim().is_empty() {
        "seismo".to_owned()
    } else {
        format!("seismo:{}", p.kind.trim())
    };
    let severity = match p.severity.to_lowercase().as_str() {
        "critical" => "critical",
        "high" | "medium" => "high",
        _ => "info",
    };
    let detail = {
        let mut parts = Vec::new();
        if p.magnitude > 0.0 {
            parts.push(format!("M{:.1}", p.magnitude));
        }
        if p.z_score > 0.0 {
            parts.push(format!("Z={:.1}σ", p.z_score));
        }
        if !p.entity.trim().is_empty() {
            parts.push(p.entity.trim().to_owned());
        }
        if !p.detail.trim().is_empty() {
            parts.push(net::clean(&p.detail));
        }
        parts.join(" · ")
    };
    let changed = d.execute(
        "INSERT OR IGNORE INTO signals(key,at,kind,title,detail,url,severity,status) VALUES(?,?,?,?,?,?,?,?)",
        params![key, at, kind, title, detail, p.url.trim(), severity, "open"],
    )?;
    let item = pulse::Item {
        id: format!("seismo-{raw_id}"),
        url: p.url.trim().to_owned(),
        source: "Seismograph".into(),
        title: title.clone(),
        text: detail,
        at,
        kind: "seismo".into(),
    };
    let _ = d.execute(
        "INSERT OR IGNORE INTO wire VALUES(?,?,?)",
        params![item.id, item.at, serde_json::to_string(&item)?],
    );
    Ok((changed > 0, key))
}

/// Webhook-шлюз приёма сигналов из внешнего монитора **Seismograph** (`POST /api/seismograph/signal`).
pub(super) async fn api_seismograph_signal(
    axum::Json(payload): axum::Json<SeismographSignalPayload>,
) -> Response {
    let url = payload.url.clone();
    let magnitude = payload.magnitude;
    let res = tokio::task::spawn_blocking(move || -> Result<(bool, String, String, String)> {
        let d = db()?;
        let (inserted, key) = ingest_seismograph_signal_into(&d, &payload)?;
        Ok((inserted, key, payload.severity, payload.title))
    })
    .await;
    match res {
        Ok(Ok((inserted, key, sev, title))) => {
            if inserted {
                info!("seismo", "[{sev}] {title} ({key})");
                cms::fire_webhook_event(
                    "signal.received",
                    json!({
                        "key": key,
                        "severity": sev,
                        "title": title,
                        "url": url,
                        "magnitude": magnitude,
                    }),
                );
            }
            axum::Json(json!({ "ok": true, "inserted": inserted, "key": key })).into_response()
        }
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

#[cfg(test)]
mod seismo_bridge_tests {
    use super::*;

    #[test]
    fn seismograph_signal_ingest_is_idempotent() -> Result<()> {
        let conn = rusqlite::Connection::open_in_memory()?;
        conn.execute_batch(
            "CREATE TABLE signals(key TEXT PRIMARY KEY, at INTEGER, kind TEXT, title TEXT, detail TEXT, url TEXT, severity TEXT, status TEXT);
             CREATE TABLE wire(id TEXT PRIMARY KEY, at INTEGER, doc TEXT);",
        )?;
        let payload = SeismographSignalPayload {
            id: "sig-xdom-1".into(),
            kind: "cross_domain".into(),
            severity: "critical".into(),
            title: "Cross-domain convergence (M8.4): CVE-2026-4411".into(),
            detail: "Domains: cyber + tech".into(),
            url: "https://example.org/cve".into(),
            entity: "CVE-2026-4411".into(),
            magnitude: 8.4,
            z_score: 3.1,
            created_at: 1_700_000_000,
        };
        let (first, key) = ingest_seismograph_signal_into(&conn, &payload)?;
        assert!(first);
        assert_eq!(key, "seismo:sig-xdom-1");
        let (second, _) = ingest_seismograph_signal_into(&conn, &payload)?;
        assert!(!second);
        let wire_count: i64 = conn.query_row("SELECT count(*) FROM wire", [], |r| r.get(0))?;
        assert_eq!(wire_count, 1);
        Ok(())
    }
}
