// Exercise the complete offline workflow through its CLI. No real account or feeds.
use rusqlite::Connection;
use std::{fs, os::unix::fs::PermissionsExt, process::Command};
#[test]
fn recover_then_publish_once() {
    let dir = std::env::temp_dir().join(format!("porf-test-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let elmee = dir.join("stub");
    let run = |cmd: &str| {
        Command::new(env!("CARGO_BIN_EXE_porf"))
            .current_dir(&dir)
            .env("HOME", &dir)
            .env("PORF_ELMEE", &elmee)
            .arg(cmd)
            .status()
            .unwrap()
            .success()
    };
    fs::write(
        dir.join("magazine.toml"),
        r#"
interests="письмо"
voice="очерк"
model="codex/test"
weekday=7
hour=7
articles=1
sections=["Наука"]
feature_words=500
feeds=[]
pages=[]
deep=true
"#,
    )
    .unwrap();
    let story = r#"{"title":"Статья <script>","lead":"Лид","blocks":[{"text":"Первый","heading":"","refs":[1]},{"text":"Второй","heading":"","refs":[1]},{"text":"Третий","heading":"","refs":[1]}]}"#;
    let stub=r#"#!/bin/sh
data=$(cat)
echo call >> ../../calls
case "$data" in
 *"Сделай обложку"*) echo '{"title":"Письмо","letter":"Заметка","headlines":[{"section":"Наука","title":"Обложка <script>","lead":"Наблюдение"}]}' ;;
 *"главный редактор"*) echo '{"title":"Номер","letter":"От редакции","stories":[{"section":"Наука","thread":"Тема","angle":"Угол","ids":["test"]}]}' ;;
 *"Исследуй задание"*) echo '{"outline":"Ход","counterargument":"Вопрос","open_questions":[],"evidence":[{"line":0,"claim":"Тезис"}]}' ;;
 *"Разбери выводы"*) echo '{"objection":"Оговорка","question":"Почему","refs":[1]}' ;;
 *"автор PORF"*) echo 'STORY' ;;
 *"фактчекер"*) test -f ../../ready || exit 1; echo '{"story":STORY,"critique":"Готово","approved":true}' ;;
 *) exit 2 ;;
esac
"#.replace("STORY",story);
    fs::write(&elmee, stub).unwrap();
    fs::set_permissions(&elmee, fs::Permissions::from_mode(0o700)).unwrap();
    assert!(run("scout"));
    let db = Connection::open(dir.join("var/porf.sqlite")).unwrap();
    let source = serde_json::json!({"id":"test","title":"Test","url":"https://example.org","date":"","text":"A passage from the source. ".repeat(80)});
    db.execute("INSERT INTO sources VALUES('test',?)", [source.to_string()])
        .unwrap();
    assert!(!run("issue"));
    assert!(!run("export"));
    fs::write(dir.join("ready"), "").unwrap();
    assert!(run("issue"));
    assert!(run("issue"));
    assert!(run("export"));
    assert_eq!(
        fs::read_to_string(dir.join("calls"))
            .unwrap()
            .lines()
            .count(),
        8
    );
    let file = fs::read_dir(dir.join("var"))
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|e| e == "html"))
        .unwrap();
    assert!(fs::read_to_string(file).unwrap().contains("&lt;script&gt;"));
    assert_eq!(
        db.query_row(
            "SELECT count(*) FROM search WHERE search MATCH 'первый'",
            [],
            |r| r.get::<_, usize>(0)
        )
        .unwrap(),
        1
    );
    assert!(run("proof"));
    assert!(run("audit"));
    let hits: i64 = db
        .query_row(
            "SELECT count(*) FROM search WHERE search MATCH 'обложка'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(hits, 1);
    assert!(run("pause"));
    assert!(run("tick"));
    assert_eq!(
        db.query_row("SELECT count(*) FROM runs", [], |r| r.get::<_, usize>(0))
            .unwrap(),
        0
    );
    assert!(run("resume"));
    assert!(run("tick"));
    assert!(run("tick"));
    assert_eq!(
        db.query_row("SELECT sum(tries) FROM runs", [], |r| r.get::<_, usize>(0))
            .unwrap(),
        3
    );
    let backup = fs::read_dir(dir.join("var/backups"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path()
        .join("porf.sqlite");
    let copy = Connection::open(backup).unwrap();
    assert_eq!(
        copy.query_row("SELECT count(*) FROM issues", [], |r| r.get::<_, usize>(0))
            .unwrap(),
        1
    );
    drop(copy);
    let cfg = fs::read_to_string(dir.join("magazine.toml")).unwrap();
    fs::write(dir.join("magazine.toml"), format!("daily_calls=1\n{cfg}")).unwrap();
    assert!(!run("check"));
    assert_eq!(
        fs::read_to_string(dir.join("calls"))
            .unwrap()
            .lines()
            .count(),
        9
    );
    fs::write(
        dir.join("magazine.toml"),
        fs::read_to_string(dir.join("magazine.toml"))
            .unwrap()
            .replace("articles=1", "articles=2"),
    )
    .unwrap();
    assert!(!run("scout"));
    drop(db);
    fs::remove_dir_all(dir).unwrap();
}
