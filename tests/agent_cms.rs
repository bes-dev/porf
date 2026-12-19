//! End-to-end integration tests for pure PorfCMS v0.2.0:
//! - Multi-Producer RBAC (`admin`, `api_agent`, `draft_agent`, `seismograph`)
//! - Publishing MCP (27 tools, JSON-RPC 2.0) + REST `/api/v1/*` + OpenAPI 3.1
//! - Idempotent draft creation, optimistic locking (`expected_version` -> 409), block patching
//! - Public Agent Web Surface (`/llms.txt`, `/a/{slug}.md`)
//! - Outgoing HMAC-SHA256 Webhook delivery (`X-Porf-Event`, `X-Porf-Signature`)
//! - Publisher ACP v1 (`porf acp` stdio)

use axum::{Router, http::HeaderMap, routing::post};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    net::TcpListener,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{Arc, Mutex},
    time::Duration,
};

struct TestDir(PathBuf);

impl TestDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "porf-cms-test-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn free_port() -> u16 {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    l.local_addr().unwrap().port()
}

fn hmac_sha256_hex(secret: &[u8], msg: &[u8]) -> String {
    let mut k = [0u8; 64];
    if secret.len() > 64 {
        k[..32].copy_from_slice(&Sha256::digest(secret));
    } else {
        k[..secret.len()].copy_from_slice(secret);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5Cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k[i];
        opad[i] ^= k[i];
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(msg);
    let inner_hash = inner.finalize();
    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_hash);
    let mac = outer.finalize();
    mac.iter().map(|b| format!("{b:02x}")).collect()
}

fn write_test_config(dir: &Path, port: u16, master_token: &str) {
    let toml = format!(
        r#"
weekday = 7
hour = 8
articles = 2
sections = ["Технологии", "Индустрия"]
interests = "Системы и агенты"
voice = "Ясный инженерный тон без клише."

[publication]
name = "TESTCMS"
tagline = ["Независимый тест"]
persona = "Редактор"
persona_of = "Редактора"
lang = "ru"

[server]
bind = "127.0.0.1:{port}"
token = "{master_token}"
public = true
public_url = "http://127.0.0.1:{port}"
"#
    );
    fs::write(dir.join("magazine.toml"), toml).unwrap();
}

async fn wait_healthz(cl: &reqwest::Client, base: &str) {
    for _ in 0..80 {
        if let Ok(r) = cl.get(format!("{base}/healthz")).send().await
            && r.status().is_success()
        {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("PorfCMS server did not become ready at {base}");
}

async fn create_scoped_token(
    cl: &reqwest::Client,
    base: &str,
    master: &str,
    label: &str,
    role: &str,
) -> String {
    let resp = cl
        .post(format!("{base}/desk/access/token/create"))
        .bearer_auth(master)
        .form(&[("label", label), ("role", role)])
        .send()
        .await
        .unwrap();
    assert!(
        resp.status().is_success(),
        "token create failed: {}",
        resp.status()
    );
    let html = resp.text().await.unwrap();
    let marker = "<code>porf_";
    let start = html.find(marker).expect("secret token missing in HTML") + 6;
    let rest = &html[start..];
    let end = rest.find("</code>").unwrap();
    rest[..end].to_owned()
}

#[tokio::test]
async fn agent_cms_rbac_lifecycle_and_hmac_webhooks() {
    let tmp = TestDir::new("e2e");
    let port = free_port();
    let base = format!("http://127.0.0.1:{port}");
    let master = "master-secret-token-e2e";
    write_test_config(&tmp.0, port, master);

    // Start local webhook receiver
    let wh_secret = "wh-hmac-secret-42";
    let received: Arc<Mutex<Vec<(String, String, String)>>> = Arc::new(Mutex::new(Vec::new()));
    let rx_store = received.clone();
    let wh_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let wh_addr = wh_listener.local_addr().unwrap();
    let wh_url = format!("http://{wh_addr}/hook");
    let wh_app = Router::new().route(
        "/hook",
        post(move |headers: HeaderMap, body: String| {
            let rx = rx_store.clone();
            async move {
                let ev = headers
                    .get("x-porf-event")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or_default()
                    .to_owned();
                let sig = headers
                    .get("x-porf-signature")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or_default()
                    .to_owned();
                rx.lock().unwrap().push((ev, sig, body));
                "ok"
            }
        }),
    );
    tokio::spawn(async move {
        let _ = axum::serve(wh_listener, wh_app).await;
    });

    // Launch real PorfCMS server binary
    let bin = env!("CARGO_BIN_EXE_porf");
    let child = Command::new(bin)
        .arg("--dir")
        .arg(&tmp.0)
        .arg("serve")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn porf serve");
    let _guard = ChildGuard(child);

    let cl = reqwest::Client::new();
    wait_healthz(&cl, &base).await;

    // 1. Register outgoing HMAC webhook via REST API as admin
    let wh_resp = cl
        .post(format!("{base}/api/v1/webhooks"))
        .bearer_auth(master)
        .json(&json!({
            "label": "Test Millwright Hook",
            "url": wh_url,
            "events": "article.published,signal.received",
            "secret": wh_secret
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(wh_resp.status(), 201);

    // 2. Mint 3 scoped tokens: draft_agent, api_agent, seismograph
    let draft_tok = create_scoped_token(&cl, &base, master, "Draft Writer", "draft_agent").await;
    let api_tok = create_scoped_token(&cl, &base, master, "Millwright Editor", "api_agent").await;
    let seismo_tok =
        create_scoped_token(&cl, &base, master, "Seismograph Bridge", "seismograph").await;

    // 3. Verify 31 Publishing MCP tools via JSON-RPC
    let tools_v: Value = cl
        .post(format!("{base}/mcp/publish"))
        .bearer_auth(&api_tok)
        .json(&json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let tools = tools_v["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 47, "expected 47 AI-Native CMS MCP tools");

    // 4. draft_agent CAN create idempotent Living Story draft with Semaform/TLDR/Entities, CANNOT publish
    let create_body = json!({
        "section": "Технологии",
        "format": "story",
        "significance": 8.4,
        "tldr": ["Чистая CMS без встроенных LLM", "Живые сюжеты обновляются на месте"],
        "perspectives": [{"side": "Сторонники", "view": "Нулевая связность ускоряет деплой", "source": "Blog", "url": "https://example.org/pro"}],
        "entities": ["PorfCMS", "Millwright"],
        "title": "Как устроена чисто агентная CMS",
        "lead": "Разбор контрактов MCP, RBAC и исходящих вебхуков без встроенных LLM.",
        "status": "draft",
        "blocks": [
            {"kind": "news", "text": "Вышла архитектура с разделением CMS и агентных фабрик."},
            {"kind": "doubt", "text": "Открытый вопрос — оркестрация сложных цепочек."}
        ]
    });
    let r1 = cl
        .post(format!("{base}/api/v1/articles"))
        .bearer_auth(&draft_tok)
        .header("Idempotency-Key", "idem-draft-001")
        .json(&create_body)
        .send()
        .await
        .unwrap();
    assert_eq!(r1.status(), 201);
    let d1: Value = r1.json().await.unwrap();
    let art_id = d1["article_id"].as_str().unwrap().to_owned();
    let slug = d1["slug"].as_str().unwrap().to_owned();

    // Retry with same Idempotency-Key -> 200 OK & same article_id
    let r2 = cl
        .post(format!("{base}/api/v1/articles"))
        .bearer_auth(&draft_tok)
        .header("Idempotency-Key", "idem-draft-001")
        .json(&create_body)
        .send()
        .await
        .unwrap();
    assert_eq!(r2.status(), 200);
    let d2: Value = r2.json().await.unwrap();
    assert_eq!(d2["article_id"], art_id);
    assert_eq!(d2["created"], false);

    // draft_agent BLOCKED from creating published article (403)
    let bad_pub = cl
        .post(format!("{base}/api/v1/articles"))
        .bearer_auth(&draft_tok)
        .json(&json!({
            "section": "Технологии",
            "title": "Попытка прямой публикации",
            "lead": "Должна быть отклонена",
            "status": "published",
            "blocks": [{"kind": "prose", "text": "Текст."}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_pub.status(), 403);

    // draft_agent BLOCKED from promoting draft to published via PATCH (403)
    let bad_patch = cl
        .patch(format!("{base}/api/v1/articles/{art_id}"))
        .bearer_auth(&draft_tok)
        .json(&json!({"status": "published", "expected_version": 1}))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_patch.status(), 403);

    // draft_agent BLOCKED from porf_publish_article & porf_set_frontpage via MCP (-32003)
    let bad_mcp: Value = cl
        .post(format!("{base}/mcp/publish"))
        .bearer_auth(&draft_tok)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {"name": "porf_set_frontpage", "arguments": {"breaking_text": "Hack"}}
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(bad_mcp["error"]["code"], -32003);

    // 5. seismograph CAN push signal & breaking banner, CANNOT call /mcp/publish
    let sig_r = cl
        .post(format!("{base}/api/seismograph/signal"))
        .bearer_auth(&seismo_tok)
        .json(&json!({
            "id": "quake-9",
            "kind": "cross_domain",
            "severity": "critical",
            "title": "M8.5 spike in agentic CMS adoption",
            "magnitude": 8.5,
            "z_score": 3.4
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(sig_r.status(), 200);

    let brk_r = cl
        .post(format!("{base}/api/v1/breaking"))
        .bearer_auth(&seismo_tok)
        .json(&json!({"text": "Срочно: аномалия M8.5", "url": "/pulse", "active": true}))
        .send()
        .await
        .unwrap();
    assert_eq!(brk_r.status(), 200);

    let seismo_mcp = cl
        .post(format!("{base}/mcp/publish"))
        .bearer_auth(&seismo_tok)
        .json(&json!({"jsonrpc":"2.0","id":2,"method":"tools/list"}))
        .send()
        .await
        .unwrap();
    assert_eq!(seismo_mcp.status(), 403);

    // 6. api_agent surgical block append + optimistic lock conflict (409) + publish
    let blk_r = cl
        .post(format!("{base}/api/v1/articles/{art_id}/blocks"))
        .bearer_auth(&api_tok)
        .json(&json!({
            "op": "append",
            "expected_version": 1,
            "block": {"kind": "prose", "text": "Второй абзац, добавленный хирургически."}
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(blk_r.status(), 200);
    let blk_v: Value = blk_r.json().await.unwrap();
    assert_eq!(blk_v["version"], 2);

    // Stale expected_version=1 must return 409 Conflict!
    let conflict = cl
        .patch(format!("{base}/api/v1/articles/{art_id}"))
        .bearer_auth(&api_tok)
        .json(&json!({"status": "published", "expected_version": 1}))
        .send()
        .await
        .unwrap();
    assert_eq!(conflict.status(), 409);

    // Deep dive publish via api_agent is held in `review` by Epistemic Autonomy Gatekeeper!
    let held_r = cl
        .patch(format!("{base}/api/v1/articles/{art_id}"))
        .bearer_auth(&api_tok)
        .json(&json!({"status": "published", "expected_version": 2}))
        .send()
        .await
        .unwrap();
    assert_eq!(held_r.status(), 200);
    let held_v: Value = held_r.json().await.unwrap();
    assert_eq!(held_v["status"], "review");
    assert_eq!(held_v["held_for_review"], true);

    // Human admin approval (`Bearer master`) publishes the held deep dive!
    let pub_r = cl
        .patch(format!("{base}/api/v1/articles/{art_id}"))
        .bearer_auth(master)
        .json(&json!({"status": "published", "expected_version": 3}))
        .send()
        .await
        .unwrap();
    assert_eq!(pub_r.status(), 200);
    let pub_v: Value = pub_r.json().await.unwrap();
    assert_eq!(pub_v["status"], "published");

    // 6b. Living Story in-place chronological update + Entity Page + Zero-LLM Auto-Digest!
    let upd_r = cl
        .post(format!("{base}/api/v1/articles/{art_id}/updates"))
        .bearer_auth(&api_tok)
        .json(&json!({
            "headline": "Добавлены Entity Pages и авто-дайджесты",
            "body": "Сюжет обновился на месте без создания дубля.",
            "source_url": "https://example.org/v03",
            "significance": 8.9,
            "expected_version": 4
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(upd_r.status(), 200);
    let upd_v: Value = upd_r.json().await.unwrap();
    assert_eq!(upd_v["version"], 5);

    let ent_page = cl
        .get(format!("{base}/entity/porfcms"))
        .send()
        .await
        .unwrap();
    assert_eq!(ent_page.status(), 200);
    assert!(
        ent_page
            .text()
            .await
            .unwrap()
            .contains("Как устроена чисто агентная CMS")
    );

    let dig_r = cl
        .post(format!("{base}/api/v1/digests"))
        .bearer_auth(&api_tok)
        .json(&json!({"kind": "daily", "hours": 48}))
        .send()
        .await
        .unwrap();
    assert_eq!(dig_r.status(), 201);
    let dig_v: Value = dig_r.json().await.unwrap();
    let dig_slug = dig_v["slug"].as_str().unwrap();
    let dig_html = cl
        .get(format!("{base}/digest/{dig_slug}"))
        .send()
        .await
        .unwrap();
    assert_eq!(dig_html.status(), 200);

    // Verify Liquid Content & Semaform rendered on HTML page!
    let page_html = cl
        .get(format!("{base}/a/{slug}"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(page_html.contains("data-depth-btn=\"brief\""));
    assert!(page_html.contains("sf-news"));
    assert!(page_html.contains("story-timeline"));
    assert!(page_html.contains("opposite-grid"));

    // 7. Public Agent Web Surface: /a/{slug}.md & /llms.txt
    let md_r = cl.get(format!("{base}/a/{slug}.md")).send().await.unwrap();
    assert_eq!(md_r.status(), 200);
    let md = md_r.text().await.unwrap();
    assert!(md.contains("Как устроена чисто агентная CMS"));
    assert!(md.contains("Второй абзац, добавленный хирургически."));

    let llms = cl
        .get(format!("{base}/llms.txt"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(llms.contains("TESTCMS"));
    assert!(llms.contains(&slug));

    // 8. Verify outgoing HMAC-SHA256 webhook delivery
    for _ in 0..40 {
        if received
            .lock()
            .unwrap()
            .iter()
            .any(|(ev, _, _)| ev == "article.published")
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let hooks = received.lock().unwrap().clone();
    let (_, sig, body) = hooks
        .iter()
        .find(|(ev, _, _)| ev == "article.published")
        .expect("expected article.published webhook delivery");
    let expected_sig = format!(
        "sha256={}",
        hmac_sha256_hex(wh_secret.as_bytes(), body.as_bytes())
    );
    assert_eq!(sig, &expected_sig, "HMAC-SHA256 webhook signature mismatch");
    assert!(hooks.iter().any(|(ev, _, _)| ev == "signal.received"));

    // 9. Knowledge Graph & Epistemic Gatekeeper (No Quote -> No Claim), Reader MCP, Charter & Sitemap
    let bad_claim = cl
        .post(format!("{base}/api/v1/claims"))
        .bearer_auth(&api_tok)
        .json(&json!({"statement": "Unverified claim without quotes", "quote_ids": []}))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_claim.status(), 400, "No Quote -> No Claim must reject");

    let src_v: Value = cl
        .post(format!("{base}/api/v1/sources"))
        .bearer_auth(&api_tok)
        .json(&json!({
            "url": "https://github.com/bes-dev/porf/releases/tag/v1.0.0",
            "title": "PorfCMS v1.0 Release",
            "source_type": "release",
            "tier": 1,
            "snapshot_excerpt": "PorfCMS introduces native Claim Graph and Epistemic Gatekeeper."
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let src_id = src_v["id"].as_str().unwrap();

    let qt_v: Value = cl
        .post(format!("{base}/api/v1/quotes"))
        .bearer_auth(&api_tok)
        .json(&json!({
            "source_id": src_id,
            "verbatim_text": "PorfCMS introduces native Claim Graph and Epistemic Gatekeeper."
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let qt_id = qt_v["id"].as_str().unwrap();

    let clm_v: Value = cl
        .post(format!("{base}/api/v1/claims"))
        .bearer_auth(&api_tok)
        .json(&json!({
            "statement": "PorfCMS v1.0 ships a native Claim Graph enforced by an Epistemic Gatekeeper.",
            "quote_ids": [qt_id],
            "entity_slugs": ["porfcms"]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(clm_v["epistemic_status"], "verified");

    // Public Read-Only Reader MCP works without bearer auth!
    let r_mcp: Value = cl
        .post(format!("{base}/mcp/read"))
        .json(&json!({"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"porf_read_claims","arguments":{"q":"Claim Graph"}}}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let r_txt = r_mcp["result"]["content"][0]["text"].as_str().unwrap();
    assert!(r_txt.contains("Claim Graph"));

    // Public AI-Native site surfaces: /claims, /sources, /s/{slug}, /api/v1/charter, /sitemap.xml
    for path in [
        "/claims".to_owned(),
        "/sources".to_owned(),
        format!("/s/{slug}"),
        "/api/v1/charter".to_owned(),
        "/sitemap.xml".to_owned(),
    ] {
        let resp = cl.get(format!("{base}{path}")).send().await.unwrap();
        assert_eq!(resp.status(), 200, "expected 200 on {path}");
        if path == "/sitemap.xml" {
            let xml = resp.text().await.unwrap();
            assert!(xml.contains("/claims") && xml.contains("/sources"));
        }
    }
}

#[test]
fn publisher_acp_v1_stdio_smoke() {
    let tmp = TestDir::new("acp");
    write_test_config(&tmp.0, free_port(), "");

    let bin = env!("CARGO_BIN_EXE_porf");
    let mut child = Command::new(bin)
        .arg("--dir")
        .arg(&tmp.0)
        .arg("acp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn porf acp");

    {
        use std::io::Write;
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(
            stdin,
            "{}",
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}})
        )
        .unwrap();
        writeln!(
            stdin,
            "{}",
            json!({"jsonrpc":"2.0","id":2,"method":"session/new","params":{}})
        )
        .unwrap();
        writeln!(
            stdin,
            "{}",
            json!({
                "jsonrpc":"2.0",
                "id":3,
                "method":"session/prompt",
                "params":{"sessionId":"s1","prompt":[{"type":"text","text":"context"}]}
            })
        )
        .unwrap();
    }

    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("\"protocolVersion\":1"));
    assert!(stdout.contains("TESTCMS"));
}
