//! Проверка целостности резервных копий SQLite (`PRAGMA quick_check`), очистка секретов конфига и ротация.

use super::event;
use crate::prelude::*;
use chrono::NaiveDate;
use std::path::Path;

pub fn export(i: &Issue) -> Result<()> {
    atomic::write_json(Path::new(&format!("var/{}.json", i.date)), i)?;
    reader::export(i)
}
/// Удаляет секрет `token` из резервной копии `magazine.toml`, чтобы токены не лежали в открытом виде в `var/backups/`.
pub fn redact_config_secrets(raw: &str) -> String {
    raw.lines()
        .map(|line| {
            let trimmed = line.trim_start();
            if let Some(rest) = trimmed.strip_prefix("token")
                && rest.trim_start().starts_with('=')
                && !trimmed.contains("<redacted>")
            {
                let indent_len = line.len() - trimmed.len();
                return format!("{}token = \"<redacted>\"", &line[..indent_len]);
            }
            if let Some(rest) = trimmed.strip_prefix("bot_token")
                && rest.trim_start().starts_with('=')
                && !trimmed.contains("<redacted>")
            {
                let indent_len = line.len() - trimmed.len();
                return format!("{}bot_token = \"<redacted>\"", &line[..indent_len]);
            }
            line.to_owned()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn backup(c: &Config) -> Result<()> {
    let _lock = lock("backup")?;
    fs::create_dir_all("var/backups")?;
    let day = Local::now().date_naive().to_string();
    let dir = format!("var/backups/{day}");
    fs::create_dir_all(&dir)?;
    let tmp = format!("{dir}/pending.sqlite");
    if Path::new(&tmp).exists() {
        fs::remove_file(&tmp)?
    }
    db()?.execute("VACUUM INTO ?", [&tmp])?;
    let copy = Connection::open_with_flags(&tmp, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    let check: String = copy.query_row("PRAGMA quick_check", [], |r| r.get(0))?;
    ensure!(check == "ok", "Повреждён снимок SQLite");
    drop(copy);
    if Path::new("magazine.toml").exists()
        && let Ok(raw) = fs::read_to_string("magazine.toml")
    {
        let sanitized = redact_config_secrets(&raw);
        let _ = atomic::write(
            &Path::new(&dir).join("magazine.toml"),
            sanitized.as_bytes(),
            atomic::Options {
                mode: Some(0o600),
                ..Default::default()
            },
        );
    }
    fs::rename(tmp, format!("{dir}/porf.sqlite"))?;
    if c.backup_days > 0 {
        let mut old: Vec<_> = fs::read_dir("var/backups")?
            .flatten()
            .filter(|f| {
                f.file_type().is_ok_and(|t| t.is_dir())
                    && NaiveDate::parse_from_str(&f.file_name().to_string_lossy(), "%F").is_ok()
                    && f.path().join("porf.sqlite").is_file()
            })
            .collect();
        old.sort_by_key(|e| std::cmp::Reverse(e.file_name()));
        for e in old.into_iter().skip(c.backup_days) {
            for file in ["porf.sqlite", "magazine.toml"] {
                let path = e.path().join(file);
                if path.is_file() {
                    fs::remove_file(path)?;
                }
            }
            if fs::read_dir(e.path())?.next().is_none() {
                fs::remove_dir(e.path())?;
            }
        }
    }
    cleanup();
    event("backup", "Резервная копия проверена")
}

/// Убирает устаревшие артефакты фабрики, кеши `var/jobs`, лишние копии конфига и висячие ссылки.
pub fn cleanup() {
    let now = std::time::SystemTime::now();
    let older_than = |path: &Path, days: u64| -> bool {
        fs::metadata(path)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| now.duration_since(t).ok())
            .is_some_and(|d| d > Duration::from_secs(days * 86400))
    };
    if let Ok(entries) = fs::read_dir("var/jobs") {
        for e in entries.flatten() {
            let p = e.path();
            if p.is_file() && older_than(&p, 14) {
                let _ = fs::remove_file(p);
            }
        }
    }
    if let Ok(entries) = fs::read_dir("var/factory") {
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() && older_than(&p, 30) {
                let _ = fs::remove_dir_all(p);
            }
        }
    }
    if let Ok(entries) = fs::read_dir("var/backups") {
        let mut tomls: Vec<_> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("magazine-") && n.ends_with(".toml"))
            })
            .collect();
        tomls.sort();
        if tomls.len() > 20 {
            for p in &tomls[..tomls.len() - 20] {
                let _ = fs::remove_file(p);
            }
        }
    }
    if let Ok(d) = db() {
        let cutoff = Local::now().timestamp() - 30 * 86400;
        let _ = d.execute(
            "DELETE FROM event_links WHERE item NOT IN (SELECT id FROM wire)",
            [],
        );
        let _ = d.execute("DELETE FROM factory_steps WHERE stamp < ?", [cutoff]);
        let _ = d.execute(
            "DELETE FROM factory_runs WHERE status IN ('done','rejected') AND updated_at < ?",
            [cutoff],
        );
    }
}
pub fn lock(name: &str) -> Result<fs::File> {
    let f = fs::File::create(format!("var/{name}.lock"))?;
    f.try_lock().context("Уже выполняется")?;
    Ok(f)
}
