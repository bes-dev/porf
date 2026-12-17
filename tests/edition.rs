// Exercise the complete offline workflow through its CLI. No real account or feeds.
mod common;

use common::MockLlm;
use rusqlite::Connection;
use serde_json::Value;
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
    let story = r#"{"title":"Статья <script>","lead":"Лид","blocks":[{"text":"Первый","heading":"","refs":[1]},{"text":"Второй","heading":"","refs":[2]},{"text":"Третий","heading":"","refs":[1]}]}"#.to_owned();
    let llm = MockLlm::start(move |prompt| {
        if prompt.contains("Сделай обложку") {
            Ok(r#"{"title":"Письмо","letter":"Заметка","headlines":[{"section":"Наука","title":"Обложка <script>","lead":"Наблюдение"}]}"#.into())
        } else if prompt.contains("главный редактор") {
            Ok(r#"{"title":"Номер","letter":"От редакции","stories":[{"section":"Наука","thread":"Тема","angle":"Угол","ids":["test"]}]}"#.into())
        } else if prompt.contains("полевой корреспондент") {
            Ok(r#"{"viable":true,"reject_reason":"","findings":[{"claim":"Тезис 1","kind":"fact","source_id":"test","quote":"A passage from the source. A passage","caveat":""},{"claim":"Тезис 2","kind":"fact","source_id":"test","quote":"from the source. A passage from the","caveat":""}]}"#.into())
        } else if prompt.contains("драматург") {
            Ok(r#"{"hook":"Вход","conflict":"Конфликт","beats":[],"cut_list":[]}"#.into())
        } else if prompt.contains("автор PORF") {
            Ok(story.clone())
        } else if prompt.contains("фактчекер") {
            if !ready_bg.load(Ordering::SeqCst) {
                return Err(500);
            }
            Ok(r#"{"approved":true,"summary":"Готово","blocking_issues":[]}"#.into())
        } else if prompt.contains("выпускающий редактор издания") {
            Ok(r#"{"title":"Статья <script>","lead":"Лид"}"#.into())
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
    // plan + field_report + beat_sheet + draft + factcheck(fail) + factcheck(ok) + polish + cover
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

#[test]
fn rejected_story_is_excluded_from_issue() {
    let dir = std::env::temp_dir().join(format!("porf-reject-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let story = r#"{"title":"Годный материал","lead":"Лид","blocks":[{"text":"Первый абзац","heading":"","refs":[1]},{"text":"Второй абзац","heading":"","refs":[2]},{"text":"Третий абзац","heading":"","refs":[1]}]}"#.to_owned();
    let llm = MockLlm::start(move |prompt| {
        if prompt.contains("Сделай обложку") {
            Ok(r#"{"title":"Письмо","letter":"Заметка","headlines":[{"section":"Наука","title":"Только одна","lead":"Лид"}]}"#.into())
        } else if prompt.contains("главный редактор") {
            Ok(r#"{"title":"Номер","letter":"Редакция","stories":[{"section":"Наука","thread":"Годная","angle":"Хороший сюжет","ids":["good"]},{"section":"Практика","thread":"Пустая","angle":"Пустой пресс-релиз","ids":["bad"]}]}"#.into())
        } else if prompt.contains("полевой корреспондент") && prompt.contains("Пустой пресс-релиз")
        {
            Ok(r#"{"viable":false,"reject_reason":"Пустой PR без фактов","findings":[]}"#.into())
        } else if prompt.contains("полевой корреспондент") {
            Ok(r#"{"viable":true,"reject_reason":"","findings":[{"claim":"Тезис 1","kind":"fact","source_id":"good","quote":"Solid verifiable evidence from paper.","caveat":""},{"claim":"Тезис 2","kind":"fact","source_id":"good","quote":"verifiable evidence from paper. Solid","caveat":""}]}"#.into())
        } else if prompt.contains("драматург") {
            Ok(r#"{"hook":"Вход","conflict":"Конфликт","beats":[],"cut_list":[]}"#.into())
        } else if prompt.contains("автор PORF") {
            Ok(story.clone())
        } else if prompt.contains("фактчекер") {
            Ok(r#"{"approved":true,"summary":"Готово","blocking_issues":[]}"#.into())
        } else if prompt.contains("выпускающий редактор издания") {
            Ok(r#"{"title":"Годный материал","lead":"Лид"}"#.into())
        } else {
            Err(400)
        }
    });

    let run = |cmd: &str| {
        let r = Command::new(env!("CARGO_BIN_EXE_porf"))
            .current_dir(&dir)
            .env("HOME", &dir)
            .arg(cmd)
            .output()
            .unwrap();
        assert!(
            r.status.success(),
            "{cmd}: {}",
            String::from_utf8_lossy(&r.stderr)
        );
    };
    fs::write(
        dir.join("magazine.toml"),
        format!(
            r#"
interests="наука"
voice="очерк"
model="test"
weekday=7
hour=7
articles=2
sections=["Наука","Практика"]
feature_words=500
feeds=[]
pages=[]
{}"#,
            llm.roles_toml()
        ),
    )
    .unwrap();
    run("scout");
    let db = Connection::open(dir.join("var/porf.sqlite")).unwrap();
    for id in ["good", "bad"] {
        let s = serde_json::json!({"id":id,"title":id,"url":format!("https://doi.org/{id}"),"date":"","text":"Solid verifiable evidence from paper. ".repeat(20)});
        db.execute(
            "INSERT INTO sources VALUES(?,?)",
            rusqlite::params![id, s.to_string()],
        )
        .unwrap();
    }
    run("issue");
    run("audit");
    let doc: Value = serde_json::from_str(
        &db.query_row("SELECT doc FROM issues", [], |r| r.get::<_, String>(0))
            .unwrap(),
    )
    .unwrap();
    let articles = doc["articles"].as_array().unwrap();
    assert_eq!(articles.len(), 1);
    assert_eq!(articles[0]["section"], "Наука");
    assert!(llm.calls() > 0);
    drop(db);
    fs::remove_dir_all(dir).unwrap();
}
