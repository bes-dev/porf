// Exercise the complete offline workflow through its CLI. No real account or feeds.
mod common;

use common::MockLlm;
use rusqlite::Connection;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::{fs, process::Command};

#[test]
fn recover_then_publish_once() {
    let dir = std::env::temp_dir().join(format!("porf-test-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let ready = Arc::new(AtomicBool::new(false));
    let ready_bg = ready.clone();
    let story = r#"{"title":"Статья <script>","lead":"Лид","blocks":[{"text":"Первый","heading":"","refs":[1]},{"text":"Второй","heading":"","refs":[1]},{"text":"Третий","heading":"","refs":[1]}]}"#;
    let story_bg = story.to_owned();
    let llm = MockLlm::start(move |prompt| {
        if prompt.contains("Сделай обложку") {
            Ok(r#"{"title":"Письмо","letter":"Заметка","headlines":[{"section":"Наука","title":"Обложка <script>","lead":"Наблюдение"}]}"#.into())
        } else if prompt.contains("главный редактор") {
            Ok(r#"{"title":"Номер","letter":"От редакции","stories":[{"section":"Наука","thread":"Тема","angle":"Угол","ids":["test"]}]}"#.into())
        } else if prompt.contains("Исследуй задание") {
            Ok(r#"{"outline":"Ход","counterargument":"Вопрос","open_questions":[],"evidence":[{"line":0,"claim":"Тезис"}]}"#.into())
        } else if prompt.contains("Разбери выводы") {
            Ok(r#"{"objection":"Оговорка","question":"Почему","refs":[1]}"#.into())
        } else if prompt.contains("автор PORF") {
            Ok(story_bg.clone())
        } else if prompt.contains("фактчекер") {
            if !ready_bg.load(Ordering::SeqCst) {
                return Err(500);
            }
            Ok(format!(
                r#"{{"story":{},"critique":"Готово","approved":true}}"#,
                story_bg
            ))
        } else if prompt.contains("{\"ok\":true}") {
            Ok(r#"{"ok":true}"#.into())
        } else {
            Err(400)
        }
    });

    let run = |cmd: &str| {
        Command::new(env!("CARGO_BIN_EXE_porf"))
            .current_dir(&dir)
            .env("HOME", &dir)
            .arg(cmd)
            .status()
            .unwrap()
            .success()
    };
    let base_toml = format!(
        r#"
interests="письмо"
voice="очерк"
model="test"
weekday=7
hour=7
articles=1
sections=["Наука"]
feature_words=500
feeds=[]
pages=[]
deep=true
{}"#,
        llm.roles_toml()
    );
    fs::write(dir.join("magazine.toml"), &base_toml).unwrap();
    assert!(run("scout"));
    let db = Connection::open(dir.join("var/porf.sqlite")).unwrap();
    let source = serde_json::json!({"id":"test","title":"Test","url":"https://example.org","date":"","text":"A passage from the source. ".repeat(80)});
    db.execute("INSERT INTO sources VALUES('test',?)", [source.to_string()])
        .unwrap();
    assert!(!run("issue"));
    assert!(!run("export"));
    ready.store(true, Ordering::SeqCst);
    assert!(run("issue"));
    assert!(run("issue"));
    assert!(run("export"));
    assert_eq!(llm.calls(), 8);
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
    fs::write(
        dir.join("magazine.toml"),
        format!("daily_calls=1\n{base_toml}"),
    )
    .unwrap();
    assert!(!run("check"));
    assert_eq!(llm.calls(), 9);
    fs::write(
        dir.join("magazine.toml"),
        base_toml.replace("articles=1", "articles=2"),
    )
    .unwrap();
    assert!(!run("scout"));
    drop(db);
    fs::remove_dir_all(dir).unwrap();
}
