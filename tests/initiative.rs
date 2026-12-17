mod common;

use common::MockLlm;
use rusqlite::Connection;
use serde_json::{Value, json};
use std::{fs, process::Command};

#[test]
fn autonomous_edition_without_likes() {
    let temp = std::env::temp_dir().join(format!("porf-editor-{}", std::process::id()));
    let _ = fs::remove_dir_all(&temp);
    fs::create_dir_all(&temp).unwrap();
    let group = |name: &str, n: usize, refs: &[usize]| {
        (0..n)
            .map(|x| json!({"question":format!("{name}{x}"),"why":"Тест","refs":refs}))
            .collect::<Vec<_>>()
    };
    let ideas = json!({"regular":group("main",8,&[4]),"current":group("news",5,&[4]),"personal":group("hypothesis",4,&[0,1]),"discoveries":group("outside",3,&[2,3])}).to_string();
    let one = r#"{"title":"Очерк","lead":"Введение","blocks":[{"text":"А","heading":"","refs":[1]},{"text":"Б","heading":"","refs":[1]},{"text":"В","heading":"","refs":[1]}]}"#.to_owned();
    let two = one.replacen("[1]", "[2]", 1);
    let llm = MockLlm::start(move |prompt| {
        if prompt.contains("отбор 20") {
            Ok(ideas.clone())
        } else if prompt.contains("Сделай обложку") {
            Ok(r#"{"title":"Письмо","letter":"Редактор","headlines":[{"section":"Наука","title":"Один","lead":"Лид"},{"section":"Личный интерес редакции","title":"Два","lead":"Лид"},{"section":"Неожиданная находка","title":"Три","lead":"Лид"}]}"#.into())
        } else if prompt.contains("главный редактор") && prompt.contains("hypothesis0")
        {
            Ok(r#"{"title":"Номер","letter":"Лид","stories":[{"section":"Наука","thread":"Тема","angle":"Угол","ids":["base"]}]}"#.into())
        } else if prompt.contains("Исследуй задание") && prompt.contains("\"base\"")
        {
            Ok(r#"{"outline":"Ход","counterargument":"Вопрос","open_questions":[],"evidence":[{"line":0,"claim":"A"}]}"#.into())
        } else if prompt.contains("Исследуй задание") {
            Ok(r#"{"outline":"Ход","counterargument":"Вопрос","open_questions":[],"evidence":[{"line":0,"claim":"A"},{"line":1,"claim":"B"}]}"#.into())
        } else if prompt.contains("автор PORF") && prompt.contains("\"base\"") {
            Ok(one.clone())
        } else if prompt.contains("фактчекер") && prompt.contains("\"base\"") {
            Ok(format!(
                r#"{{"story":{one},"critique":"Готово","approved":true}}"#
            ))
        } else if prompt.contains("автор PORF") {
            Ok(two.clone())
        } else if prompt.contains("фактчекер") {
            Ok(format!(
                r#"{{"story":{two},"critique":"Готово","approved":true}}"#
            ))
        } else {
            Err(400)
        }
    });

    let run = |cmd: &str| {
        let r = Command::new(env!("CARGO_BIN_EXE_porf"))
            .current_dir(&temp)
            .env("HOME", &temp)
            .arg(cmd)
            .output()
            .unwrap();
        assert!(
            r.status.success(),
            "{cmd} {}",
            String::from_utf8_lossy(&r.stderr)
        )
    };
    fs::write(
        temp.join("magazine.toml"),
        format!(
            r#"
interests="память"
voice="очерк"
model="test"
weekday=7
hour=7
articles=1
sections=["Наука"]
feature_words=500
feeds=[]
pages=[]
editorial_initiative=true
{}"#,
            llm.roles_toml()
        ),
    )
    .unwrap();
    run("scout");
    let db = Connection::open(temp.join("var/porf.sqlite")).unwrap();
    let date = chrono::Local::now().date_naive().to_string();
    for id in ["base", "a", "b", "c", "d"] {
        let s = json!({"id":id,"title":id,"url":format!("https://doi.org/{id}"),"date":date,"text":"Evidence example without separators ".repeat(10)});
        db.execute(
            "INSERT INTO sources VALUES(?,?)",
            rusqlite::params![id, s.to_string()],
        )
        .unwrap();
    }
    run("issue");
    run("issue");
    run("audit");
    let doc: Value = serde_json::from_str(
        &db.query_row("SELECT doc FROM issues", [], |r| r.get::<_, String>(0))
            .unwrap(),
    )
    .unwrap();
    assert_eq!(doc["articles"][1]["thread"], "hypothesis0");
    assert_eq!(doc["articles"][2]["thread"], "outside0");
    assert_eq!(doc["ideas"][0].as_array().unwrap().len(), 8);
    assert_eq!(
        db.query_row("SELECT count(*) FROM search", [], |r| r.get::<_, usize>(0))
            .unwrap(),
        3
    );
    assert!(llm.calls() > 0);
    drop(db);
    fs::remove_dir_all(temp).unwrap();
}
