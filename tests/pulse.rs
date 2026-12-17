use rusqlite::Connection;
use serde_json::{Value, json};
use std::{fs, os::unix::fs::PermissionsExt, process::Command};
#[test]
fn liked_story_is_published_once_with_evidence() {
    let root = std::env::temp_dir().join(format!("porf-wire-{}", std::process::id()));
    fs::create_dir_all(&root).unwrap();
    let stub = root.join("stub");
    let run = |cmd: &str| {
        let r = Command::new(env!("CARGO_BIN_EXE_porf"))
            .current_dir(&root)
            .env("HOME", &root)
            .env("PORF_ELMEE", &stub)
            .arg(cmd)
            .output()
            .unwrap();
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    };
    fs::write(
        root.join("magazine.toml"),
        r#"
interests="память"
voice="очерк"
model="codex/test"
weekday=7
hour=7
articles=1
feature_words=500
feeds=[]
pages=[]
[pulse]
interval_minutes=15
brief_hours=6
repos=[]
feeds=[]
topics={}
papers=false
"#,
    )
    .unwrap();
    let story = r#"{"title":"Разбор","lead":"Лид","blocks":[{"text":"Первый","heading":"","refs":[1]},{"text":"Средний","heading":"","refs":[1]},{"text":"Конец","heading":"","refs":[1]}]}"#;
    let stub_body=r#"#!/bin/sh
data=$(cat)
case "$data" in
 *"читательских лайков"*) echo '{"topic":"Память","angle":"Границы","liked":["liked"],"support":["other"]}' ;;
 *"главный редактор"*) echo '{"title":"Номер","letter":"Редактор","stories":[{"section":"Наука","thread":"Тема","angle":"Угол","ids":["base"]}]}' ;;
 *"Исследуй задание"*'"liked"'*) echo '{"outline":"Ход","counterargument":"Вопрос","open_questions":[],"evidence":[{"line":0,"claim":"A"},{"line":1,"claim":"B"}]}' ;;
 *"Исследуй задание"*) echo '{"outline":"Ход","counterargument":"Вопрос","open_questions":[],"evidence":[{"line":0,"claim":"Тезис"}]}' ;;
 *"автор PORF"*) echo 'STORY' ;;
 *"фактчекер"*) echo '{"story":STORY,"critique":"Готово","approved":true}' ;;
 *) exit 2 ;;
esac
"#.replace("STORY",story);
    fs::write(&stub, stub_body).unwrap();
    fs::set_permissions(&stub, fs::Permissions::from_mode(0o700)).unwrap();
    run("brief");
    let d = Connection::open(root.join("var/porf.sqlite")).unwrap();
    let src = json!({"id":"base","title":"Test","url":"https://example.org","date":"","text":"A passage from the source. ".repeat(170)});
    d.execute("INSERT INTO sources VALUES('base',?)", [src.to_string()])
        .unwrap();
    let stamp = chrono::Local::now().timestamp();
    for id in ["liked", "other", "later"] {
        let x = json!({"kind":"paper","source":id,"id":id,"url":format!("https://{id}.example.org/"),"title":"Memory","at":stamp,"text":"Evidence from this paper ".repeat(18)});
        d.execute(
            "INSERT INTO wire VALUES(?,?,?)",
            rusqlite::params![id, stamp, x.to_string()],
        )
        .unwrap();
        if id != "other" {
            d.execute(
                "INSERT INTO likes VALUES(?,?,?,NULL)",
                rusqlite::params![id, stamp, x.to_string()],
            )
            .unwrap();
        }
    }
    run("issue");
    run("issue");
    let paper: Value = serde_json::from_str(
        &d.query_row("SELECT doc FROM issues", [], |r| r.get::<_, String>(0))
            .unwrap(),
    )
    .unwrap();
    let linked: String = d
        .query_row("SELECT article FROM likes WHERE id='liked'", [], |r| {
            r.get(0)
        })
        .unwrap();
    assert_eq!(paper["articles"][1]["section"], "По вашим лайкам");
    assert_eq!(paper["articles"][1]["id"], linked);
    assert_eq!(
        d.query_row(
            "SELECT count(*) FROM likes WHERE article IS NULL",
            [],
            |r| r.get::<_, usize>(0)
        )
        .unwrap(),
        1
    );
    drop(d);
    fs::remove_dir_all(&root).unwrap();
}
