//! End-to-end offline tests for PORF DarkFactory CLI (`factory`, `mcp`, `epub`).
use serde_json::{Value, json};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

#[test]
fn mcp_server_verifies_verbatim_quotes_and_kill_switch() {
    let dir = std::env::temp_dir().join(format!("porf-mcp-{}", std::process::id()));
    let vault = dir.join("vault");
    fs::create_dir_all(&vault).unwrap();
    // Seed one source in Source Vault
    fs::write(
        vault.join("dossier.json"),
        json!({
            "sources": [{
                "id": "src1",
                "title": "Demo Paper",
                "url": "https://example.org/demo",
                "date": "2026-12-16",
                "text": "The deterministic state machine guarantees bounded execution across parallel branches."
            }],
            "findings": [],
            "viable": true,
            "reject_reason": ""
        })
        .to_string(),
    )
    .unwrap();

    let mut child = Command::new(env!("CARGO_BIN_EXE_porf"))
        .args(["mcp", dir.to_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();

    let mut stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());

    let mut send = |msg: Value| -> Value {
        writeln!(stdin, "{msg}").unwrap();
        stdin.flush().unwrap();
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        serde_json::from_str(&line).unwrap()
    };

    let init = send(json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}));
    assert_eq!(init["result"]["serverInfo"]["name"], "porf-newsroom");

    let list = send(json!({"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}));
    assert!(list["result"]["tools"].as_array().unwrap().len() >= 5);

    // Fabricated quote must be rejected by Rust Source Vault check!
    let bad = send(json!({
        "jsonrpc":"2.0","id":3,"method":"tools/call",
        "params":{"name":"porf_record_evidence","arguments":{
            "claim":"Выдумка","kind":"fact","source_id":"src1",
            "quote":"this quote does not exist anywhere in the paper"
        }}
    }));
    assert_eq!(bad["result"]["isError"], true);

    // Exact verbatim quote must succeed!
    let good = send(json!({
        "jsonrpc":"2.0","id":4,"method":"tools/call",
        "params":{"name":"porf_record_evidence","arguments":{
            "claim":"Машина гарантирует ограниченное выполнение","kind":"fact","source_id":"src1",
            "quote":"deterministic state machine guarantees bounded execution"
        }}
    }));
    assert_eq!(good["result"]["isError"], false);

    // Kill switch marks dossier non-viable.
    let kill = send(json!({
        "jsonrpc":"2.0","id":5,"method":"tools/call",
        "params":{"name":"porf_reject_pitch","arguments":{"reason":"Голый пресс-релиз"}}
    }));
    assert_eq!(kill["result"]["isError"], false);

    drop(stdin);
    assert!(child.wait().unwrap().success());

    let saved: Value =
        serde_json::from_str(&fs::read_to_string(vault.join("dossier.json")).unwrap()).unwrap();
    assert_eq!(saved["findings"].as_array().unwrap().len(), 1);
    assert_eq!(saved["viable"], false);
    assert_eq!(saved["reject_reason"], "Голый пресс-релиз");

    let _ = fs::remove_dir_all(dir);
}
