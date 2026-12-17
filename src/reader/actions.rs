//! Интерактивные действия читателя/кабинета, SSE-поток событий, управление Пульсом и Millwright API (graph/fork/diff).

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
            d.execute(&format!("INSERT INTO marks(id,{field}) VALUES(?1,?2) ON CONFLICT(id) DO UPDATE SET {field}=?2"),params![id,val])?;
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
            let answer = if a.op == "ask" {
                let response=desk::model(&config()?,&format!(r#"Ответь на вопрос по статье {IN_LANGUAGE} только из переданных данных. Отметь недостаток данных. JSON {{"answer":"ответ"}}. {}"#,json!({"story":item.story,"evidence":item.evidence,"quote":a.quote,"question":a.note}))).await?;
                serde_json::from_str::<serde_json::Value>(&response)?["answer"]
                    .as_str()
                    .context("Нет ответа")?
                    .to_owned()
            } else {
                String::new()
            };
            d.execute(
                "INSERT INTO notes(id,quote,note,answer) VALUES(?,?,?,?)",
                params![id, a.quote, a.note, answer],
            )?;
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
pub(super) fn active_tasks() -> &'static Mutex<HashSet<String>> {
    static TASKS: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    TASKS.get_or_init(|| Mutex::new(HashSet::new()))
}

pub(super) fn try_claim_task(key: &str) -> bool {
    let mut g = active_tasks().lock().unwrap_or_else(|e| e.into_inner());
    g.len() < 8 && g.insert(key.to_owned())
}

pub(super) fn release_task(key: &str) {
    if let Ok(mut g) = active_tasks().lock() {
        g.remove(key);
    }
}

pub(super) async fn build() -> Response {
    if !try_claim_task("issue-build") {
        return (StatusCode::CONFLICT, "Сборка выпуска уже идёт").into_response();
    }
    tokio::spawn(async move {
        if let Err(e) = desk::issue().await {
            warn!("web", "Сборка выпуска завершилась ошибкой: {e:#}");
        }
        release_task("issue-build");
    });
    (
        StatusCode::ACCEPTED,
        "Сборка выпуска запущена — прогресс виден ниже и в Журнале",
    )
        .into_response()
}

pub(super) async fn translate_post(Route(id): Route<String>) -> Response {
    background(tokio::spawn(async move { essays::translate(&id).await })).await
}
pub(super) async fn refresh_posts() -> Response {
    background(tokio::spawn(
        async move { essays::refresh(&config()?).await },
    ))
    .await
}
pub(super) async fn background(job: tokio::task::JoinHandle<Result<()>>) -> Response {
    match job.await {
        Ok(Ok(())) => StatusCode::OK.into_response(),
        Ok(Err(e)) => {
            warn!("web", "{e:#}");
            (
                StatusCode::CONFLICT,
                "Операция уже идёт или недоступна. Обновите страницу через несколько минут.",
            )
                .into_response()
        }
        Err(_) => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}
#[derive(Deserialize)]
pub(super) struct ChannelForm {
    url: String,
    action: String,
}
pub(super) async fn channel_action(Form(f): Form<ChannelForm>) -> Response {
    let done = if f.action == "remove" {
        channels::remove(&f.url)
    } else {
        channels::put(&f.url, "", &f.action, "user", "вручную")
    };
    match done {
        Ok(()) => StatusCode::OK.into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    }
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

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct SinceQuery {
    since: u64,
}

pub(super) async fn channel_test(Form(f): Form<ChannelForm>) -> Response {
    let raw = f.url.trim();
    if raw.is_empty() {
        return (StatusCode::BAD_REQUEST, "Укажите URL источника").into_response();
    }
    let (url, _, _) = channels::classify(raw);
    let Ok(cl) = desk::client() else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    let started = std::time::Instant::now();
    match desk::load(&cl, &url).await {
        Ok(bytes) => {
            let ms = started.elapsed().as_millis();
            if let Ok(feed) = feed_rs::parser::parse(&bytes[..]) {
                let sample: Vec<String> = feed
                    .entries
                    .iter()
                    .take(3)
                    .filter_map(|e| e.title.as_ref().map(|t| cut(&t.content, 60)))
                    .collect();
                format!(
                    "OK · {ms} мс · {} записей{}",
                    feed.entries.len(),
                    if sample.is_empty() {
                        String::new()
                    } else {
                        format!(" · {}", sample.join(" | "))
                    }
                )
                .into_response()
            } else if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes) {
                let hits = v["hits"]
                    .as_array()
                    .or_else(|| v.as_array())
                    .map_or(0, Vec::len);
                format!(
                    "OK · {ms} мс · JSON ({hits} элементов, {} КБ)",
                    bytes.len() / 1024
                )
                .into_response()
            } else {
                let (title, body) = desk::extract(&bytes);
                format!(
                    "OK · {ms} мс · HTML «{}» ({} симв.)",
                    cut(&title, 60),
                    body.chars().count()
                )
                .into_response()
            }
        }
        Err(e) => (StatusCode::BAD_GATEWAY, format!("Ошибка: {e:#}")).into_response(),
    }
}

pub(super) async fn sse_events()
-> Sse<impl futures_core::Stream<Item = Result<SseEvent, std::convert::Infallible>>> {
    let mut f_rx = factory::runtime::hub().subscribe();
    let mut j_rx = journal::subscribe();
    let (tx, rx) = tokio::sync::mpsc::channel::<SseEvent>(64);
    tokio::spawn(async move {
        loop {
            tokio::select! {
                ev = f_rx.recv() => {
                    if let Ok(ev) = ev
                        && let Ok(data) = serde_json::to_string(&ev)
                        && tx.send(SseEvent::default().event("factory").data(data)).await.is_err()
                    {
                        break;
                    }
                }
                ev = j_rx.recv() => {
                    if let Ok(ev) = ev
                        && let Ok(data) = serde_json::to_string(&ev)
                        && tx.send(SseEvent::default().event("journal").data(data)).await.is_err()
                    {
                        break;
                    }
                }
                _ = tx.closed() => break,
                else => break,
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

pub(super) async fn live_events(Query(q): Query<SinceQuery>) -> Response {
    let existing = factory::runtime::hub().since(q.since);
    if !existing.is_empty() {
        return axum::Json(existing).into_response();
    }
    let mut rx = factory::runtime::hub().subscribe();
    let waited = tokio::time::timeout(Duration::from_secs(20), rx.recv()).await;
    let events = match waited {
        Ok(Ok(ev)) if ev.seq > q.since => vec![ev],
        _ => factory::runtime::hub().since(q.since),
    };
    axum::Json(events).into_response()
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct InvestigateForm {
    topic: String,
    urls: String,
}

pub(super) fn spawn_investigation(topic: String, urls: String) -> bool {
    let key = format!("inv:{}", digest(&format!("{topic}{urls}")));
    if !try_claim_task(&key) {
        return false;
    }
    tokio::spawn(async move {
        if let Err(e) =
            newsroom::run_investigation(&topic, &urls, &profile::get().special_section).await
        {
            warn!("web", "DarkFactory investigation error: {e:#}");
        }
        release_task(&key);
    });
    true
}

pub(super) async fn order_investigation(Form(f): Form<InvestigateForm>) -> Response {
    let topic = f.topic.trim().to_owned();
    let urls = f.urls.trim().to_owned();
    if topic.is_empty() || topic.chars().count() > 300 {
        return (
            StatusCode::BAD_REQUEST,
            "Укажите тему расследования (до 300 символов)",
        )
            .into_response();
    }
    let title_copy = topic.clone();
    if !spawn_investigation(topic, urls) {
        return (
            StatusCode::CONFLICT,
            "Такое расследование уже выполняется или очередь переполнена",
        )
            .into_response();
    }
    format!(
        "Запущен DarkFactory-разбор «{title_copy}». Прогресс отображается ниже в реальном времени."
    )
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
    // Auto-extract first https:// URL if present in the post text.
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
            if !spawn_investigation(item.title, item.url) {
                return (StatusCode::CONFLICT, "Расследование уже идёт").into_response();
            }
            "Опубликовано и отправлено в цех DarkFactory ⚡".into_response()
        }
        _ => "Опубликовано в потоке".into_response(),
    }
}

pub(super) async fn stream_investigate(Route(id): Route<String>) -> Response {
    let Ok(Some(item)) = pulse::get_item(&id) else {
        return (StatusCode::NOT_FOUND, "Запись не найдена").into_response();
    };
    let preview = cut(&item.title, 70);
    if !spawn_investigation(item.title, item.url) {
        return (StatusCode::CONFLICT, "Расследование уже идёт").into_response();
    }
    format!("Отправлено в DarkFactory: «{preview}»").into_response()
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

/// Экспорт DAG-графа Millwright в Graphviz DOT.
pub(super) async fn api_graph_dot(Route(id): Route<String>) -> Response {
    match graph_for_id(&id) {
        Some(g) => (StatusCode::OK, factory::check::export_dot(&g)).into_response(),
        None => (StatusCode::NOT_FOUND, "Граф не найден").into_response(),
    }
}

/// Экспорт DAG-графа Millwright в Mermaid flowchart.
pub(super) async fn api_graph_mermaid(Route(id): Route<String>) -> Response {
    match graph_for_id(&id) {
        Some(g) => (StatusCode::OK, factory::check::export_mermaid(&g)).into_response(),
        None => (StatusCode::NOT_FOUND, "Граф не найден").into_response(),
    }
}

#[derive(Deserialize)]
pub(super) struct ForkRunBody {
    new_run_id: String,
    from_state: String,
}

/// Time-travel форк существующего прогона фабрики с выбранного этапа.
pub(super) async fn api_fork_run(
    Route(id): Route<String>,
    axum::Json(body): axum::Json<ForkRunBody>,
) -> Response {
    let res = tokio::task::spawn_blocking(move || -> Result<serde_json::Value> {
        let d = db()?;
        let detail = factory::runtime::get_run(&d, &id)?
            .with_context(|| format!("Прогон '{id}' не найден"))?;
        let g = graph_for_id(&detail.summary.graph_id)
            .with_context(|| format!("Неизвестный граф '{}'", detail.summary.graph_id))?;
        factory::runtime::fork_run(
            &d,
            &g,
            &id,
            &body.new_run_id,
            &body.from_state,
            &Default::default(),
        )?;
        Ok(json!({
            "source_run_id": id,
            "new_run_id": body.new_run_id,
            "from_state": body.from_state
        }))
    })
    .await;
    match res {
        Ok(Ok(v)) => axum::Json(v).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

#[derive(Deserialize)]
pub(super) struct DiffRunsQuery {
    a: String,
    b: String,
}

/// Структурное сравнение двух прогонов фабрики (хеши артефактов, длительность, токены, скаляры).
pub(super) async fn api_diff_runs(Query(q): Query<DiffRunsQuery>) -> Response {
    let res = tokio::task::spawn_blocking(move || -> Result<serde_json::Value> {
        let d = db()?;
        let diff = factory::runtime::diff_runs(&d, &q.a, &q.b)?;
        Ok(serde_json::to_value(diff)?)
    })
    .await;
    match res {
        Ok(Ok(v)) => axum::Json(v).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

/// HTTP-шлюз Publishing MCP (`POST /mcp/publish`, защищён админ-авторизацией).
pub(super) async fn api_mcp_publish(axum::Json(msg): axum::Json<serde_json::Value>) -> Response {
    match crate::mcp::handle_publish_rpc(&msg).await {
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
    let title = desk::clean(&p.title);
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
            parts.push(desk::clean(&p.detail));
        }
        parts.join(" · ")
    };
    let changed = d.execute(
        "INSERT OR IGNORE INTO signals(key,at,kind,title,detail,url,severity,status) VALUES(?,?,?,?,?,?,?,?)",
        params![key, at, kind, title, detail, p.url.trim(), severity, "open"],
    )?;
    // Also surface high/critical Seismograph alerts directly inside Pulse wire.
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
/// Защищён админ-авторизацией (`Bearer <server.token>` или сессия).
pub(super) async fn api_seismograph_signal(
    axum::Json(payload): axum::Json<SeismographSignalPayload>,
) -> Response {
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
