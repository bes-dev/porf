//! Планировщик регулярных задач (Пульс, выпуски, бэкапы, переводы, разведка источников) и статус-отчёт.

use super::*;
use crate::prelude::*;
use chrono::{Days, NaiveDate, NaiveDateTime};
use rusqlite::OptionalExtension;
use std::collections::HashSet;

pub fn slot(now: NaiveDateTime, weekday: u32, hour: u32) -> NaiveDate {
    let delta = (now.weekday().number_from_monday() + 7 - weekday) % 7;
    let days = if delta == 0 && now.hour() < hour {
        7
    } else {
        delta
    };
    now.date() - Days::new(days.into())
}
pub fn next_slot(c: &Config) -> NaiveDate {
    slot(Local::now().naive_local(), c.weekday, c.hour) + Days::new(7)
}
fn last_published() -> Result<Option<String>> {
    Ok(db()?.query_row("SELECT max(day) FROM issues", [], |r| r.get(0))?)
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
    d.execute("INSERT INTO runs VALUES(?,?,'running',1,unixepoch(),'') ON CONFLICT(job,slot) DO UPDATE SET state='running',tries=tries+1,changed=unixepoch(),note=''",params![job,slot])?;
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
    let result = traced(kind, async {
        match kind {
            "Номер" => desk::issue_for(date).await,
            "Источники" => desk::scout(c).await,
            "Эссеисты" => essays::daily(c).await,
            "Колонка" => voice::column().await,
            "Обзор недели" => weekly(c).await,
            "Копия" => {
                let c_clone = c.clone();
                tokio::task::spawn_blocking(move || backup(&c_clone))
                    .await
                    .context("Сбой задачи бэкапа")??;
                upload_latest_backup_s3(c).await
            }
            "Разведка" => scout::run().await,
            _ => bail!("Неизвестная задача"),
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
/// Что расписание считает нужным на этот момент: (задача, слот).
pub fn plan(c: &Config) -> Result<Vec<(&'static str, String)>> {
    let now = Local::now().naive_local();
    let today = now.date().to_string();
    let due = slot(now, c.weekday, c.hour).to_string();
    let published = last_published()?;
    let mut jobs = vec![];
    if published.as_ref().is_none_or(|date| *date < due) {
        jobs.push(("Номер", due));
    } else {
        jobs.push(("Источники", today.clone()));
    }
    if let Some(date) = published {
        if !c.authors.is_empty() {
            jobs.push(("Колонка", date.clone()));
        }
        if c.pulse.is_some() {
            jobs.push(("Обзор недели", date));
        }
    }
    jobs.push(("Эссеисты", today.clone()));
    if c.backup_days > 0 {
        jobs.push(("Копия", today));
    }
    if c.pulse.as_ref().is_some_and(|p| p.scout.enabled) {
        jobs.push(("Разведка", now.format("%G-W%V").to_string()));
    }
    Ok(jobs)
}
pub const MANUAL: [&str; 9] = [
    "Разведка",
    "Пульс",
    "Сводка",
    "Источники",
    "Эссеисты",
    "Номер",
    "Колонка",
    "Обзор недели",
    "Копия",
];
/// Ручной запуск в обход паузы и отсрочки после ошибок.
pub async fn run_now(name: &str) -> Result<()> {
    let c = config()?;
    match name {
        "Пульс" => traced(name, pulse::sweep(&c)).await,
        "Сводка" => traced(name, pulse::brief(&c)).await,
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
    tokio::spawn(pulse::monitor());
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
    let issues_count: i64 = d.query_row("SELECT COUNT(*) FROM issues", [], |r| r.get(0))?;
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
        let superseded = job == "Номер"
            && state == "error"
            && latest_issue
                .as_deref()
                .is_some_and(|day| day >= slot.as_str());
        if !superseded {
            jobs.push(json!({
                "job": job,
                "slot": slot,
                "state": state,
                "attempts": attempts,
                "note": note,
                "changed": changed,
            }));
        }
        run_map.insert(job, (slot, state, note, changed, superseded));
    }

    let scan = pulse::scan()?;
    let latest_brief = pulse::latest().ok().flatten();
    let active_list = journal::active();
    let active_names: HashSet<&str> = active_list.iter().map(|(_, _, w)| w.as_str()).collect();

    let mut services = Vec::new();
    for &name in &MANUAL {
        let is_running = active_names.contains(name);
        let jlast = journal::last("job", &format!("{name}:")).ok().flatten();
        let mut state = "idle".to_owned();
        let mut ts: i64 = 0;
        let mut detail = String::new();

        if let Some((slot, rstate, rnote, rchanged, superseded)) = run_map.get(name)
            && !superseded
        {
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
        if name == "Пульс"
            && let Some((st, ok, total, ref failed)) = scan
            && st >= ts
        {
            ts = st;
            state = if ok > 0 {
                "done".into()
            } else {
                "error".into()
            };
            detail = if failed.is_empty() {
                format!("{ok}/{total} источников")
            } else {
                format!("{ok}/{total} (ошибки: {failed})")
            };
        }
        if name == "Сводка"
            && let Some(ref b) = latest_brief
            && b.stamp >= ts
        {
            ts = b.stamp;
            state = "done".into();
            detail = b.digest.title.clone();
        }
        if name == "Номер"
            && state == "idle"
            && let Some(ref day) = latest_issue
        {
            state = "done".into();
            detail = format!("выпуск {day}");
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

    let used: u32 = d
        .query_row(
            "SELECT used FROM calls WHERE day=?",
            [Local::now().date_naive().to_string()],
            |r| r.get(0),
        )
        .optional()?
        .unwrap_or_default();
    let feeds: String = d
        .query_row(
            "SELECT note FROM events WHERE kind='feeds' ORDER BY seq DESC LIMIT 1",
            [],
            |r| r.get(0),
        )
        .optional()?
        .unwrap_or_default();
    let stage: String = d
        .query_row(
            "SELECT note FROM events WHERE kind='stage' ORDER BY seq DESC LIMIT 1",
            [],
            |r| r.get(0),
        )
        .optional()?
        .unwrap_or_default();
    let runs = factory::runtime::list_runs(&d, 20).unwrap_or_default();
    let pulse_scan = scan.as_ref().map(|(stamp, ok, total, failed)| {
        json!({"stamp": stamp, "ok": ok, "total": total, "failed": failed})
    });
    let active: Vec<_> = active_list
        .into_iter()
        .map(|(started, scope, what)| json!({"started": started, "scope": scope, "what": what}))
        .collect();
    let now_s = Local::now().timestamp();
    let day_ms = Local::now().timestamp_millis() - 86_400_000;
    let cost_24h: f64 = journal::models(day_ms)
        .unwrap_or_default()
        .iter()
        .map(|m| m.cost_usd)
        .sum();
    let eval = factory::runtime::eval_stats(&d, now_s - 30 * 86400).unwrap_or_default();
    let open_signals = signals::recent(30).map(|v| v.len()).unwrap_or(0);
    let candidate_channels = channels::all()
        .unwrap_or_default()
        .into_iter()
        .filter(|ch| ch.state == "candidate")
        .count();
    let failing_sources = {
        let mut known: HashSet<String> =
            c.feeds.iter().chain(&c.discovery_feeds).cloned().collect();
        known.extend(c.authors.values().cloned());
        if c.pulse.is_some()
            && let Ok(lines) = pulse::lineup(&c)
        {
            known.extend(lines.into_iter().map(|l| l.url));
        }
        journal::sources(day_ms)
            .unwrap_or_default()
            .into_iter()
            .filter(|s| known.contains(&s.url) && !s.last_ok)
            .count()
    };
    Ok(json!({
        "now": now_s,
        "issues_count": issues_count,
        "pulse_checked": scan.map(|s| s.0),
        "pulse_scan": pulse_scan,
        "pulse_interval": c.pulse.as_ref().map(|p| p.interval_minutes).unwrap_or(0),
        "pending_likes": pulse::likes()?.values().filter(|(_, a)| a.is_none()).count(),
        "open_signals": open_signals,
        "failing_sources": failing_sources,
        "candidate_channels": candidate_channels,
        "cost_24h": cost_24h,
        "eval": eval,
        "active": active,
        "feeds": feeds,
        "jobs": jobs,
        "services": services,
        "factory_runs": runs,
        "paused": paused(),
        "used": used,
        "limit": c.daily_calls,
        "latest": latest_issue,
        "next": next_slot(&c).to_string(),
        "stage": stage,
        "hour": c.hour
    }))
}
pub async fn once() -> Result<()> {
    let _ = cms::publish_due_scheduled();
    let _lock = lock("scheduler")?;
    tick().await
}

pub async fn weekly(c: &Config) -> Result<()> {
    let (n, i) = archive()?.into_iter().next().context("Нет номера")?;
    pulse::edition(c, n, &i).await?;
    export(&i)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn catches_up_across_year_and_before_hour() {
        for (time, expected) in [
            ("2026-01-01 03:00", "2025-12-28"),
            ("2026-12-13 07:59", "2026-12-06"),
            ("2026-12-13 08:00", "2026-12-13"),
            ("2026-12-15 09:00", "2026-12-13"),
        ] {
            assert_eq!(
                slot(NaiveDateTime::parse_from_str(time, "%F %R").unwrap(), 7, 8).to_string(),
                expected
            );
        }
    }

    #[test]
    fn hmac_sha256_matches_rfc4231_test_vector() {
        let mac = hmac_sha256(b"Jefe", b"what do ya want for nothing?");
        assert_eq!(
            hex_lower(&mac),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
    }
}
