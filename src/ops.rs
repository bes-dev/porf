use crate::prelude::*;
use chrono::{Days, NaiveDate, NaiveDateTime};
use rusqlite::OptionalExtension;
use std::collections::HashSet;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct S3BackupConfig {
    /// S3-совместимый endpoint, например `"https://<account>.r2.cloudflarestorage.com"` или `"https://s3.eu-central-1.amazonaws.com"`.
    #[serde(default)]
    pub endpoint: String,
    #[serde(default)]
    pub bucket: String,
    /// Регион (для Cloudflare R2 — `"auto"`, для AWS — например `"eu-central-1"`).
    #[serde(default)]
    pub region: String,
    #[serde(default)]
    pub prefix: String,
    #[serde(default)]
    pub access_key_env: String,
    #[serde(default)]
    pub secret_key_env: String,
}

impl S3BackupConfig {
    pub fn credentials(&self) -> Option<(String, String)> {
        if self.endpoint.trim().is_empty()
            || self.bucket.trim().is_empty()
            || self.access_key_env.is_empty()
            || self.secret_key_env.is_empty()
        {
            return None;
        }
        let ak = std::env::var(&self.access_key_env).ok()?.trim().to_owned();
        let sk = std::env::var(&self.secret_key_env).ok()?.trim().to_owned();
        if ak.is_empty() || sk.is_empty() {
            return None;
        }
        Some((ak, sk))
    }
}

pub(crate) fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut k = [0u8; 64];
    if key.len() > 64 {
        k[..32].copy_from_slice(&Sha256::digest(key));
    } else {
        k[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5Cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k[i];
        opad[i] ^= k[i];
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(msg);
    let inner_hash = inner.finalize();
    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_hash);
    outer.finalize().into()
}

pub(crate) fn hex_lower(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = std::fmt::Write::write_fmt(&mut s, format_args!("{b:02x}"));
    }
    s
}

/// Загружает последний проверенный снимок `porf.sqlite` в S3 / Cloudflare R2 по AWS SigV4.
pub async fn upload_latest_backup_s3(c: &Config) -> Result<()> {
    let Some(ref s3) = c.backup_s3 else {
        return Ok(());
    };
    let Some((access_key, secret_key)) = s3.credentials() else {
        return Ok(());
    };
    let day = Local::now().date_naive().to_string();
    let local_path = Path::new("var/backups").join(&day).join("porf.sqlite");
    if !local_path.is_file() {
        return Ok(());
    }
    let payload = fs::read(&local_path)?;
    let payload_hash = hex_lower(&Sha256::digest(&payload));

    let endpoint = s3.endpoint.trim().trim_end_matches('/');
    let host = endpoint
        .strip_prefix("https://")
        .or_else(|| endpoint.strip_prefix("http://"))
        .unwrap_or(endpoint)
        .split('/')
        .next()
        .unwrap_or(endpoint);
    let region = if s3.region.trim().is_empty() {
        "auto"
    } else {
        s3.region.trim()
    };
    let prefix = s3.prefix.trim().trim_matches('/');
    let key = if prefix.is_empty() {
        format!("{}-{day}.sqlite", profile::slug())
    } else {
        format!("{prefix}/{}-{day}.sqlite", profile::slug())
    };
    let canonical_uri = format!("/{}/{key}", s3.bucket.trim().trim_matches('/'));
    let url = format!("{endpoint}{canonical_uri}");

    let now = chrono::Utc::now();
    let amz_date = now.format("%Y%m%dT%H%M%SZ").to_string();
    let date_stamp = now.format("%Y%m%d").to_string();
    let canonical_headers =
        format!("host:{host}\nx-amz-content-sha256:{payload_hash}\nx-amz-date:{amz_date}\n");
    let signed_headers = "host;x-amz-content-sha256;x-amz-date";
    let canonical_req =
        format!("PUT\n{canonical_uri}\n\n{canonical_headers}\n{signed_headers}\n{payload_hash}");
    let scope = format!("{date_stamp}/{region}/s3/aws4_request");
    let string_to_sign = format!(
        "AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n{}",
        hex_lower(&Sha256::digest(canonical_req.as_bytes()))
    );
    let k_date = hmac_sha256(
        format!("AWS4{secret_key}").as_bytes(),
        date_stamp.as_bytes(),
    );
    let k_region = hmac_sha256(&k_date, region.as_bytes());
    let k_service = hmac_sha256(&k_region, b"s3");
    let k_signing = hmac_sha256(&k_service, b"aws4_request");
    let signature = hex_lower(&hmac_sha256(&k_signing, string_to_sign.as_bytes()));
    let auth = format!(
        "AWS4-HMAC-SHA256 Credential={access_key}/{scope}, SignedHeaders={signed_headers}, Signature={signature}"
    );

    let cl = reqwest::Client::builder()
        .timeout(Duration::from_secs(300))
        .build()?;
    let resp = cl
        .put(&url)
        .header("host", host)
        .header("x-amz-date", &amz_date)
        .header("x-amz-content-sha256", &payload_hash)
        .header("authorization", auth)
        .header("content-type", "application/vnd.sqlite3")
        .body(payload)
        .send()
        .await?;
    ensure!(
        resp.status().is_success(),
        "S3/R2 бэкап отклонён ({}): {}",
        resp.status(),
        resp.text().await.unwrap_or_default()
    );
    event(
        "backup",
        &format!("Внешняя копия загружена в s3://{}/{key}", s3.bucket),
    )
}

pub async fn notify_channels(c: &Config, title: &str, detail: &str, url: &str, priority: &str) {
    let text = if url.is_empty() {
        format!("{NAME} · {title}\n{detail}")
    } else {
        format!("{NAME} · {title}\n{detail}\n{url}")
    };
    let _ = delivery::telegram_send(c, &text).await;
    let webhook = c.alerts.webhook_url.trim();
    if !webhook.is_empty()
        && let Ok(cl) = desk::client()
    {
        let _ = cl
            .post(webhook)
            .json(&json!({
                "service": NAME.to_string(),
                "title": title,
                "detail": detail,
                "url": url,
                "priority": priority,
                "text": text,
                "stamp": Local::now().timestamp()
            }))
            .send()
            .await;
    }
    let ntfy = c.alerts.ntfy_url.trim();
    if !ntfy.is_empty()
        && let Ok(cl) = desk::client()
    {
        let ntfy_prio = match priority {
            "critical" => "urgent",
            "high" => "high",
            _ => "default",
        };
        let mut req = cl
            .post(ntfy)
            .header("Title", format!("{NAME}: {title}"))
            .header("Priority", ntfy_prio)
            .body(detail.to_owned());
        if !url.is_empty() {
            req = req.header("Click", url);
        }
        let _ = req.send().await;
    }
}

pub async fn alert(c: &Config, key: &str, title: &str, detail: &str) {
    static SENT: OnceLock<Mutex<std::collections::HashMap<String, i64>>> = OnceLock::new();
    let now = Local::now().timestamp();
    {
        let mut map = SENT
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if map.get(key).is_some_and(|&t| now - t < 3600) {
            return;
        }
        map.insert(key.to_owned(), now);
    }
    warn!("alert", "{title}: {detail}");
    notify_channels(c, &format!("⚠ {title}"), detail, "", "high").await;
}

pub fn check_quota(limit: usize, daily_budget_usd: f64) -> Result<()> {
    let d = db()?;
    let today = Local::now().date_naive().to_string();
    let used: usize = d
        .query_row("SELECT used FROM calls WHERE day=?", [&today], |r| r.get(0))
        .optional()?
        .unwrap_or_default();
    ensure!(
        limit > 0 && used < limit,
        "Исчерпан дневной лимит {NAME} ({limit} запросов)"
    );
    if daily_budget_usd > 0.0 {
        let day_ms = Local::now().timestamp_millis() - 86_400_000;
        let spent: f64 = journal::models(day_ms)
            .unwrap_or_default()
            .iter()
            .map(|m| m.cost_usd)
            .sum();
        ensure!(
            spent < daily_budget_usd,
            "Исчерпан дневной бюджет моделей (${spent:.4} / ${daily_budget_usd:.2})"
        );
    }
    Ok(())
}
pub fn commit_calls(limit: usize, count: u64) -> Result<()> {
    let n = count.max(1) as usize;
    let d = db()?;
    let today = Local::now().date_naive().to_string();
    let _ = d.execute(
        "INSERT INTO calls(day,used) VALUES(?1,?2) ON CONFLICT(day) DO UPDATE SET used=min(?3, used+?2)",
        params![today, n, limit.max(n)],
    )?;
    Ok(())
}
pub fn event(kind: &str, note: &str) -> Result<()> {
    info!(kind, "{note}");
    let d = db()?;
    d.execute(
        "INSERT INTO events(stamp,kind,note) VALUES(unixepoch(),?,?)",
        params![kind, cut(note, 300)],
    )?;
    d.execute(
        "DELETE FROM events WHERE seq<=(SELECT max(seq)-500 FROM events)",
        [],
    )?;
    Ok(())
}
pub fn paused() -> bool {
    Path::new("var/paused").exists()
}
pub fn toggle_pause(pause: bool) -> Result<()> {
    if pause {
        fs::write("var/paused", [])?;
    } else if paused() {
        fs::remove_file("var/paused")?;
    }
    event(
        "control",
        if pause {
            "Расписание приостановлено"
        } else {
            "Расписание включено"
        },
    )
}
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
            mark_running(&db()?, name, &slot)?;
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
