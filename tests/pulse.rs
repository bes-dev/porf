mod common;

use common::MockLlm;
use rusqlite::Connection;
use serde_json::{Value, json};
use std::{fs, process::Command};

#[test]
fn liked_story_is_published_once_with_evidence() {
    let root = std::env::temp_dir().join(format!("porf-wire-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();
    let story = r#"{"title":"Разбор","lead":"Лид","blocks":[{"text":"Первый","heading":"","refs":[1]},{"text":"Средний","heading":"","refs":[1]},{"text":"Конец","heading":"","refs":[1]}]}"#.to_owned();
    let llm = MockLlm::start(move |prompt| {
        if prompt.contains("читательских лайков") {
            Ok(
                r#"{"topic":"Память","angle":"Границы","liked":["liked"],"support":["other"]}"#
                    .into(),
            )
        } else if prompt.contains("главный редактор") {
            Ok(r#"{"title":"Номер","letter":"Редактор","stories":[{"section":"Наука","thread":"Тема","angle":"Угол","ids":["base"]}]}"#.into())
        } else if prompt.contains("Исследуй задание") && prompt.contains("\"liked\"")
        {
            Ok(r#"{"outline":"Ход","counterargument":"Вопрос","open_questions":[],"evidence":[{"line":0,"claim":"A"},{"line":1,"claim":"B"}]}"#.into())
        } else if prompt.contains("Исследуй задание") {
            Ok(r#"{"outline":"Ход","counterargument":"Вопрос","open_questions":[],"evidence":[{"line":0,"claim":"Тезис"}]}"#.into())
        } else if prompt.contains("автор PORF") {
            Ok(story.clone())
        } else if prompt.contains("фактчекер") {
            Ok(format!(
                r#"{{"story":{story},"critique":"Готово","approved":true}}"#
            ))
        } else {
            Err(400)
        }
    });

    let run = |cmd: &str| {
        let r = Command::new(env!("CARGO_BIN_EXE_porf"))
            .current_dir(&root)
            .env("HOME", &root)
            .arg(cmd)
            .output()
            .unwrap();
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    };
    fs::write(
        root.join("magazine.toml"),
        format!(
            r#"
interests="память"
voice="очерк"
model="test"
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
topics={{}}
papers=false
{}"#,
            llm.roles_toml()
        ),
    )
    .unwrap();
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
    assert!(llm.calls() > 0);
    drop(d);
    fs::remove_dir_all(&root).unwrap();
}
