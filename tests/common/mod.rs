use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

pub struct MockLlm {
    pub base_url: String,
    calls: Arc<AtomicUsize>,
}

impl MockLlm {
    pub fn start(handler: impl Fn(&str) -> Result<String, u16> + Send + Sync + 'static) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_bg = calls.clone();
        let handler = Arc::new(handler);

        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let calls = calls_bg.clone();
                let handler = handler.clone();
                std::thread::spawn(move || {
                    handle_conn(stream, &calls, &*handler);
                });
            }
        });

        Self {
            base_url: format!("http://{addr}/v1"),
            calls,
        }
    }

    pub fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    pub fn roles_toml(&self) -> String {
        format!(
            "\n[roles.default]\ndriver=\"openai\"\nbase_url=\"{}\"\nmodel=\"test\"\napi_key_env=\"PORF_TEST_KEY\"\n",
            self.base_url
        )
    }
}

fn handle_conn(
    mut stream: std::net::TcpStream,
    calls: &AtomicUsize,
    handler: &(dyn Fn(&str) -> Result<String, u16> + Send + Sync),
) {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut content_len = 0usize;
    let mut line = String::new();
    while reader.read_line(&mut line).unwrap_or(0) > 0 {
        if line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':')
            && k.eq_ignore_ascii_case("content-length")
        {
            content_len = v.trim().parse().unwrap_or(0);
        }
        line.clear();
    }
    let mut body = vec![0u8; content_len];
    if content_len > 0 && reader.read_exact(&mut body).is_err() {
        return;
    }
    calls.fetch_add(1, Ordering::SeqCst);
    let v: Value = serde_json::from_slice(&body).unwrap_or_default();
    let prompt = v["messages"]
        .as_array()
        .and_then(|arr| arr.iter().rev().find(|m| m["role"] == "user"))
        .and_then(|m| m["content"].as_str())
        .unwrap_or_default();

    let (status, payload) = match handler(prompt) {
        Ok(text) => (
            "200 OK",
            json!({
                "choices": [{"message": {"content": text}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10}
            })
            .to_string(),
        ),
        Err(code) => (
            if code == 500 {
                "500 Internal Server Error"
            } else {
                "400 Bad Request"
            },
            json!({"error": {"message": format!("mock error {code}")}}).to_string(),
        ),
    };
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}
