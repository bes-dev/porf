//! Планировщик регулярных задач PorfCMS (Пульс/Seismograph, отложенная публикация, резервные копии SQLite + S3/R2).

use super::*;
use crate::prelude::*;
use chrono::Timelike;
use rusqlite::OptionalExtension;
use std::collections::HashSet;

fn last_published() -> Result<Option<String>> {
    Ok(db()?.query_row(
        "SELECT max(issue_day) FROM articles WHERE status='published'",
        [],
        |r| r.get(0),
    )?)
}

fn claim(job: &str, slot: &str) -> Result<bool> {
    let d = db()?;
    let old: Option<(String, u32, i64)> = d
        .query_row(
            "SELECT state,tries,unixepoch()-changed FROM runs WHERE job=? AND slot=?",
            params![job, slot],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )
        .optional()?;
    if let Some((state, attempts, age)) = old
        && (state == "done"
            || state == "error"
                && age
                    < match attempts {
                        1 => 300,
                        2 => 1800,
                        _ => 21600,
                    })
    {
        return Ok(false);
    }
    mark_running(&d, job, slot)?;
    Ok(true)
}

fn mark_running(d: &Connection, job: &str, slot: &str) -> Result<()> {
    d.execute(
        "INSERT INTO runs VALUES(?,?,'running',1,unixepoch(),'') ON CONFLICT(job,slot) DO UPDATE SET state='running',tries=tries+1,changed=unixepoch(),note=''",
        params![job, slot],
    )?;
    Ok(())
}

/// Работа с именем: видна в «Сейчас», её начало, итог и длительность — в журнале.
pub async fn traced(name: &str, work: impl Future<Output = Result<()>>) -> Result<()> {
    let _op = journal::begin("job", name);
    let started = std::time::Instant::now();
    info!("job", "{name}: старт");
    let result = journal::within(name, work).await;
    let secs = started.elapsed().as_secs_f64();
    match &result {
        Ok(()) => info!("job", "{name}: готово за {secs:.1} с"),
        Err(e) => error!("job", "{name}: ошибка через {secs:.1} с — {e:#}"),
    }
    result
}

async fn run(c: &Config, kind: &str, date: &str) -> Result<()> {
    if kind == "Брифинг" && cms::list_public_stream(1)?.is_empty() {
        let _ = db().and_then(|d| {
            d.execute("DELETE FROM runs WHERE job=? AND slot=?", params![kind, date])?;
            Ok(())
        });
        return Ok(());
    }
    let result = traced(kind, async {
        match kind {
            "Пульс" => pulse::sync_seismograph(c).await.map(|_| ()),
            "Планёрка" => {
                let oid = cms::trigger_editorial_desk("scheduled", "").await?;
                info!("cms", "Запущена плановая Редакционная планёрка: {oid}");
                Ok(())
            }
            "Разведка" => {
                let oid = cms::trigger_source_hunter("scheduled").await?;
                info!("cms", "Запущена плановая разведка источников радара: {oid}");
                Ok(())
            }
            "Отложенные" => {
                let n = cms::publish_due_scheduled()?;
                if n > 0 {
                    info!("cms", "Опубликовано отложенных материалов: {n}");
                }
                Ok(())
            }
            "Брифинг" => {
                let base = {
                    let u = c.server.public_url.trim().trim_end_matches('/');
                    if u.is_empty() {
                        format!("http://{}", c.server.bind)
                    } else {
                        u.to_owned()
                    }
                };
                let is_weekly = date.starts_with("weekly-");
                let kind_arg = if is_weekly { "weekly" } else { "daily" };
                let hours = if is_weekly { 24 * 7 } else { 24 };
                tokio::task::spawn_blocking(move || {
                    let d = cms::build_digest(kind_arg, hours, 0.0, "", "", &base)?;
                    info!(
                        "cms",
                        "Собран авто-дайджест: {} (/digest/{})", d.title, d.slug
                    );
                    Ok(())
                })
                .await
                .context("Сбой задачи дайджеста")?
            }
            "Копия" => {
                let c_clone = c.clone();
                tokio::task::spawn_blocking(move || backup(&c_clone))
                    .await
                    .context("Сбой задачи бэкапа")??;
                upload_latest_backup_s3(c).await
            }
            _ => bail!("Неизвестная CMS-задача: {kind}"),
        }
    })
    .await;
    let (state, note) = match result {
        Ok(()) => ("done", String::new()),
        Err(e) => {
            let msg = cut(&e.to_string(), 200);
            alert(
                c,
                &format!("job:{kind}"),
                &format!("Сбой задачи «{kind}»"),
                &msg,
            )
            .await;
            ("error", msg)
        }
    };
    db()?.execute(
        "UPDATE runs SET state=?,note=?,changed=unixepoch() WHERE job=? AND slot=?",
        params![state, note, kind, date],
    )?;
    Ok(())
}

/// Что расписание CMS считает нужным на этот момент: (задача, слот).
pub fn plan(c: &Config) -> Result<Vec<(&'static str, String)>> {
    let now = Local::now().naive_local();
    let today = now.date().to_string();
    let mut jobs = vec![];
    if cms::resolve_millwright_url().is_some() {
        let bucket = (now.hour() / 3) * 3;
        jobs.push(("Планёрка", format!("desk-{today}-{bucket:02}")));
        if now.hour() >= 11 {
            jobs.push(("Разведка", format!("hunt-{today}")));
        }
    }
    if now.hour() >= 10 {
        jobs.push(("Брифинг", format!("daily-{today}")));
    }
    if now.weekday() == chrono::Weekday::Sun && now.hour() >= 20 {
        jobs.push(("Брифинг", format!("weekly-{today}")));
    }
    if c.backup_days > 0 {
        jobs.push(("Копия", today));
    }
    Ok(jobs)
}

/// Пересобирает сегодняшний ежедневный дайджест (`daily-YYYY-MM-DD`) после публикации нового материала,
/// чтобы утренний брифинг никогда не устаревал при выходе новых колонок или эссе в течение дня.
pub fn refresh_today_briefing_if_needed() {
    if cms::list_public_stream(1).map(|v| v.is_empty()).unwrap_or(true) {
        return;
    }
    let base = config()
        .ok()
        .map(|c| {
            let u = c.server.public_url.trim().trim_end_matches('/');
            if u.is_empty() {
                format!("http://{}", c.server.bind)
            } else {
                u.to_owned()
            }
        })
        .unwrap_or_default();
    if let Ok(d) = cms::build_digest("daily", 24, 0.0, "", "", &base) {
        info!(
            "cms",
            "Автообновлён дневной брифинг после публикации: /digest/{}",
            d.slug
        );
    }
}

pub const MANUAL: [&str; 6] = [
    "Планёрка",
    "Разведка",
    "Пульс",
    "Брифинг",
    "Отложенные",
    "Копия",
];

/// Ручной запуск задачи CMS в обход паузы и отсрочки после ошибок.
pub async fn run_now(name: &str) -> Result<()> {
    let c = config()?;
    match name {
        "Пульс" => {
            traced(name, async {
                pulse::sync_seismograph(&c).await.map(|_| ())
            })
            .await
        }
        "Отложенные" => {
            traced(name, async {
                let _ = cms::publish_due_scheduled()?;
                Ok(())
            })
            .await
        }
        _ => {
            let slot = plan(&c)?
                .into_iter()
                .find(|(kind, _)| *kind == name)
                .map_or_else(|| Local::now().date_naive().to_string(), |(_, slot)| slot);
            mark_running(&*db()?, name, &slot)?;
            run(&c, name, &slot).await
        }
    }
}

pub async fn tick() -> Result<()> {
    if paused() {
        return Ok(());
    }
    let _ = cms::publish_due_scheduled();
    let c = config()?;
    for (kind, slot) in plan(&c)? {
        if !paused() && claim(kind, &slot)? {
            run(&c, kind, &slot).await?;
        }
    }
    Ok(())
}

pub async fn schedule() {
    let Ok(_lock) = lock("scheduler") else {
        info!("scheduler", "Планировщик уже запущен");
        return;
    };
    tokio::spawn(async {
        loop {
            if !paused()
                && let Ok(c) = config()
            {
                if c.telegram.is_some() {
                    let _ = delivery::telegram_poll(&c).await;
                }
                if c.pulse
                    .as_ref()
                    .is_some_and(|p| !p.seismograph_url.trim().is_empty())
                {
                    let _ = pulse::sync_seismograph(&c).await;
                    let mins = c
                        .pulse
                        .as_ref()
                        .map(|p| p.interval_minutes.max(1))
                        .unwrap_or(5);
                    tokio::time::sleep(Duration::from_secs(u64::from(mins) * 60)).await;
                    continue;
                }
            }
            tokio::time::sleep(Duration::from_secs(60)).await;
        }
    });
    loop {
        if let Err(e) = tick().await {
            warn!("scheduler", "Планировщик: {e:#}");
            let _ = event("error", &e.to_string());
        }
        tokio::time::sleep(Duration::from_secs(60)).await;
    }
}

pub fn status() -> Result<serde_json::Value> {
    let d = db()?;
    let c = config()?;
    let latest_issue = last_published()?;
    let issues_count: i64 = d
        .query_row("SELECT COUNT(DISTINCT issue_day) FROM articles", [], |r| r.get(0))
        .unwrap_or(0);
    let drafts_count: i64 = d
        .query_row(
            "SELECT COUNT(*) FROM articles WHERE status='draft'",
            [],
            |r| r.get(0),
        )
        .unwrap_or(0);
    let review_count: i64 = d
        .query_row(
            "SELECT COUNT(*) FROM articles WHERE status='review'",
            [],
            |r| r.get(0),
        )
        .unwrap_or(0);
    let scheduled_count: i64 = d
        .query_row(
            "SELECT COUNT(*) FROM articles WHERE status='scheduled'",
            [],
            |r| r.get(0),
        )
        .unwrap_or(0);
    let published_count: i64 = d
        .query_row(
            "SELECT COUNT(*) FROM articles WHERE status='published'",
            [],
            |r| r.get(0),
        )
        .unwrap_or(0);
    let webhooks_count: i64 = d
        .query_row("SELECT COUNT(*) FROM webhooks WHERE active=1", [], |r| {
            r.get(0)
        })
        .unwrap_or(0);
    let subscribers_count: i64 = d
        .query_row(
            "SELECT COUNT(*) FROM subscribers WHERE status='active'",
            [],
            |r| r.get(0),
        )
        .unwrap_or(0);

    let mut q = d.prepare(
        "SELECT job,slot,state,tries,note,changed FROM runs WHERE rowid IN (SELECT max(rowid) FROM runs GROUP BY job) ORDER BY changed DESC",
    )?;
    let raw_jobs: Vec<(String, String, String, u32, String, i64)> = q
        .query_map([], |r| {
            Ok((
                r.get(0)?,
                r.get(1)?,
                r.get(2)?,
                r.get(3)?,
                r.get(4)?,
                r.get(5)?,
            ))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;

    let mut jobs = Vec::new();
    let mut run_map = std::collections::HashMap::new();
    for (job, slot, state, attempts, note, changed) in raw_jobs {
        if MANUAL.contains(&job.as_str()) {
            jobs.push(json!({
                "job": job,
                "slot": slot,
                "state": state,
                "attempts": attempts,
                "note": note,
                "changed": changed,
            }));
            run_map.insert(job, (slot, state, note, changed));
        }
    }

    let active_list = journal::active();
    let active_names: HashSet<&str> = active_list.iter().map(|(_, _, w)| w.as_str()).collect();

    let mut services = Vec::new();
    for &name in &MANUAL {
        let is_running = active_names.contains(name);
        let jlast = journal::last("job", &format!("{name}:")).ok().flatten();
        let mut state = "idle".to_owned();
        let mut ts: i64 = 0;
        let mut detail = String::new();

        if let Some((slot, rstate, rnote, rchanged)) = run_map.get(name) {
            state = rstate.clone();
            ts = *rchanged;
            detail = if rstate == "error" && !rnote.is_empty() {
                rnote.clone()
            } else {
                slot.clone()
            };
        }
        if let Some((at_ms, level, msg)) = jlast {
            let at_s = at_ms / 1000;
            if at_s >= ts {
                ts = at_s;
                state = if level == "info" {
                    "done".into()
                } else {
                    "error".into()
                };
                detail = msg
                    .trim_start_matches(&format!("{name}:"))
                    .trim()
                    .to_owned();
            }
        }
        if is_running {
            state = "running".into();
        }
        services.push(json!({
            "name": name,
            "state": state,
            "at": ts,
            "detail": detail,
        }));
    }

    let active: Vec<_> = active_list
        .into_iter()
        .map(|(started, scope, what)| json!({"started": started, "scope": scope, "what": what}))
        .collect();
    let now_s = Local::now().timestamp();
    let open_signals = pulse::recent_signals(30, false)
        .map(|v| v.len())
        .unwrap_or(0);
    let seismograph_connected = c
        .pulse
        .as_ref()
        .is_some_and(|p| !p.seismograph_url.trim().is_empty());

    Ok(json!({
        "now": now_s,
        "issues_count": issues_count,
        "published_count": published_count,
        "drafts_count": drafts_count,
        "review_count": review_count,
        "scheduled_count": scheduled_count,
        "webhooks_count": webhooks_count,
        "subscribers_count": subscribers_count,
        "seismograph_connected": seismograph_connected,
        "pulse_interval": c.pulse.as_ref().map(|p| p.interval_minutes).unwrap_or(0),
        "pending_likes": pulse::likes()?.values().filter(|(_, a)| a.is_none()).count(),
        "open_signals": open_signals,
        "active": active,
        "jobs": jobs,
        "services": services,
        "paused": paused(),
        "latest": latest_issue
    }))
}

pub async fn once() -> Result<()> {
    let _ = cms::publish_due_scheduled();
    let _lock = lock("scheduler")?;
    tick().await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hmac_sha256_matches_rfc4231_test_vector() {
        let mac = hmac_sha256(b"Jefe", b"what do ya want for nothing?");
        assert_eq!(
            hex_lower(&mac),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
    }
}
