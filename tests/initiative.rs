use rusqlite::Connection;
use serde_json::{Value, json};
use std::{fs, os::unix::fs::PermissionsExt, process::Command};

#[test]
fn autonomous_edition_without_likes() {
    let temp = std::env::temp_dir().join(format!("porf-editor-{}", std::process::id()));
    fs::create_dir_all(&temp).unwrap();
    let elmee = temp.join("fake");
    let run = |cmd: &str| {
        let r = Command::new(env!("CARGO_BIN_EXE_porf"))
            .current_dir(&temp)
            .env("HOME", &temp)
            .env("PORF_ELMEE", &elmee)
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
        r#"
interests="память"
voice="очерк"
model="codex/test"
weekday=7
hour=7
articles=1
sections=["Наука"]
feature_words=500
feeds=[]
pages=[]
editorial_initiative=true
"#,
    )
    .unwrap();
    let group = |name: &str, n: usize, refs: &[usize]| {
        (0..n)
            .map(|x| json!({"question":format!("{name}{x}"),"why":"Тест","refs":refs}))
            .collect::<Vec<_>>()
    };
    let ideas = json!({"regular":group("main",8,&[4]),"current":group("news",5,&[4]),"personal":group("hypothesis",4,&[0,1]),"discoveries":group("outside",3,&[2,3])});
    fs::write(temp.join("slate"), ideas.to_string()).unwrap();
    let story = r#"{"title":"Очерк","lead":"Введение","blocks":[{"text":"А","heading":"","refs":[1]},{"text":"Б","heading":"","refs":[1]},{"text":"В","heading":"","refs":[1]}]}"#;
    let stub=r#"#!/bin/sh
data=$(cat)
case "$data" in
 *"отбор 20"*) cat ../../slate ;;
 *"Сделай обложку"*) echo '{"title":"Письмо","letter":"Редактор","headlines":[{"section":"Наука","title":"Один","lead":"Лид"},{"section":"Личный интерес редакции","title":"Два","lead":"Лид"},{"section":"Неожиданная находка","title":"Три","lead":"Лид"}]}' ;;
 *"главный редактор"*"hypothesis0"*) echo '{"title":"Номер","letter":"Лид","stories":[{"section":"Наука","thread":"Тема","angle":"Угол","ids":["base"]}]}' ;;
 *"Исследуй задание"*'"base"'*) echo '{"outline":"Ход","counterargument":"Вопрос","open_questions":[],"evidence":[{"line":0,"claim":"A"}]}' ;;
 *"Исследуй задание"*) echo '{"outline":"Ход","counterargument":"Вопрос","open_questions":[],"evidence":[{"line":0,"claim":"A"},{"line":1,"claim":"B"}]}' ;;
 *"автор PORF"*'"base"'*) echo 'ONE' ;;
 *"фактчекер"*'"base"'*) echo '{"story":ONE,"critique":"Готово","approved":true}' ;;
 *"автор PORF"*) echo 'TWO' ;;
 *"фактчекер"*) echo '{"story":TWO,"critique":"Готово","approved":true}' ;;
 *) exit 2 ;;
esac
"#.replace("ONE",story).replace("TWO",&story.replacen("[1]","[2]",1));
    fs::write(&elmee, stub).unwrap();
    fs::set_permissions(&elmee, fs::Permissions::from_mode(0o700)).unwrap();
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
    drop(db);
    fs::remove_dir_all(temp).unwrap();
}
