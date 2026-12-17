//! Сборщик Пульса: RSS/Atom (ETag/304), OpenAlex, HN, JSON API, Page-diff/CLI watchers, эмбеддинги и расписание.

use super::*;

pub(super) fn plain(s: &str) -> String {
    clean(
        &Html::parse_fragment(s)
            .root_element()
            .text()
            .collect::<Vec<_>>()
            .join(" "),
    )
}
pub(super) fn parse_feed(raw: &[u8], repo: &str) -> Result<Vec<Item>> {
    let feed = feed_rs::parser::parse(raw)?;
    let fallback_at = now();
    Ok(feed
        .entries
        .into_iter()
        .filter_map(|e| {
            let url = e.links.iter().find_map(|l| canonical(&l.href).ok())?;
            let at = e
                .published
                .or(e.updated)
                .map(|d| d.timestamp())
                .unwrap_or(fallback_at);
            let mut title = clean(&e.title?.content);
            let mut source = Url::parse(&url)
                .ok()?
                .host_str()?
                .trim_start_matches("www.")
                .to_owned();
            let kind = if !repo.is_empty() {
                title = format!("{repo} · {title}");
                source = repo.into();
                "release"
            } else {
                "news"
            };
            let desc = e
                .content
                .and_then(|c| c.body)
                .or_else(|| e.summary.map(|a| a.content))
                .unwrap_or_default();
            let text = cut(&plain(&desc), 1800);
            Some(Item {
                id: digest(&url),
                source,
                title: cut(&title, 250),
                url,
                text,
                kind: kind.into(),
                at,
            })
        })
        .collect())
}
pub(super) fn parse_papers(raw: &[u8]) -> Result<Vec<Item>> {
    let list: Vec<serde_json::Value> = serde_json::from_slice(raw)?;
    Ok(list
        .into_iter()
        .filter_map(|v| {
            let p = &v["paper"];
            let key = p["id"].as_str()?;
            if !key.chars().all(|c| c.is_ascii_digit() || c == '.') {
                return None;
            }
            let url = format!("https://arxiv.org/abs/{key}");
            let title = clean(p["title"].as_str()?);
            let text = cut(&clean(p["summary"].as_str()?), 1800);
            let at = DateTime::parse_from_rfc3339(p["publishedAt"].as_str()?)
                .ok()?
                .timestamp();
            Some(Item {
                id: digest(&url),
                url,
                source: "arXiv".into(),
                kind: "paper".into(),
                at,
                title,
                text,
            })
        })
        .collect())
}
pub(super) const HN: &str = "https://hn.algolia.com/api/v1/search_by_date?tags=story&numericFilters=points>60&hitsPerPage=30";
pub(super) fn lobsters_tags() -> String {
    "ai,security,programming".into()
}
pub(super) fn parse_hn(raw: &[u8]) -> Result<Vec<Item>> {
    let v: serde_json::Value = serde_json::from_slice(raw)?;
    Ok(v["hits"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|h| {
            let url = h["url"].as_str().and_then(|u| canonical(u).ok())?;
            let title = clean(h["title"].as_str()?);
            if title.is_empty() {
                return None;
            }
            Some(Item {
                // Своё id: обсуждение на HN — отдельный источник сюжета, а не дубль статьи.
                id: digest(&format!("hn:{url}")),
                source: "Hacker News".into(),
                title: cut(&title, 250),
                text: format!(
                    "Hacker News: {} баллов, {} комментариев. Обсуждение: https://news.ycombinator.com/item?id={}",
                    h["points"].as_i64().unwrap_or_default(),
                    h["num_comments"].as_i64().unwrap_or_default(),
                    h["objectID"].as_str().unwrap_or_default()
                ),
                kind: "news".into(),
                at: h["created_at_i"].as_i64()?,
                url,
            })
        })
        .collect())
}
/// Один источник Пульса: адрес, способ разбора (feed | release | hn | papers) и подпись.
#[derive(Clone)]
pub struct Line {
    pub url: String,
    pub kind: String,
    pub label: String,
}
pub fn release_feed(repo: &str) -> String {
    format!("https://github.com/{repo}/releases.atom")
}
pub async fn read(cl: &Client, l: &Line) -> Result<Vec<Item>> {
    let data = load(cl, &l.url).await?;
    parse_line(&data, l)
}
pub(super) async fn read_conditional(cl: &Client, l: &Line) -> Result<Vec<Item>> {
    let Some(data) = load_conditional(cl, &l.url).await? else {
        return Ok(vec![]);
    };
    parse_line(&data, l)
}
pub(super) fn parse_line(data: &[u8], l: &Line) -> Result<Vec<Item>> {
    match l.kind.as_str() {
        "papers" => parse_papers(data),
        "hn" => parse_hn(data),
        "release" => parse_feed(data, &l.label),
        _ => parse_feed(data, ""),
    }
}

pub(super) fn json_path<'a>(v: &'a serde_json::Value, path: &str) -> Option<&'a serde_json::Value> {
    if path.trim().is_empty() {
        return Some(v);
    }
    let mut cur = v;
    for part in path.split('.') {
        cur = if let Ok(idx) = part.parse::<usize>() {
            cur.get(idx)?
        } else {
            cur.get(part)?
        };
    }
    Some(cur)
}

pub(super) fn parse_json_api(raw: &[u8], w: &Watcher) -> Result<Vec<Item>> {
    let root: serde_json::Value = serde_json::from_slice(raw)?;
    let arr = json_path(&root, &w.items_path)
        .and_then(|v| v.as_array())
        .context("json_api: массив элементов не найден")?;
    let source = if w.name.trim().is_empty() {
        Url::parse(&w.url)
            .ok()
            .and_then(|u| u.host_str().map(str::to_owned))
            .unwrap_or_else(|| "api".into())
    } else {
        w.name.clone()
    };
    let kind = if w.item_kind.trim().is_empty() {
        "news"
    } else {
        w.item_kind.as_str()
    };
    let fallback_at = now();
    let title_p = if w.title_path.is_empty() {
        "title"
    } else {
        &w.title_path
    };
    let url_p = if w.url_path.is_empty() {
        "url"
    } else {
        &w.url_path
    };
    let text_p = if w.text_path.is_empty() {
        "summary"
    } else {
        &w.text_path
    };
    let mut out = Vec::new();
    for entry in arr.iter().take(40) {
        let Some(title) = json_path(entry, title_p)
            .and_then(|v| v.as_str())
            .map(clean)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let url = json_path(entry, url_p)
            .and_then(|v| v.as_str())
            .and_then(|u| canonical(u).ok())
            .unwrap_or_else(|| w.url.clone());
        let text = json_path(entry, text_p)
            .and_then(|v| v.as_str())
            .map(|s| cut(&plain(s), 1800))
            .unwrap_or_default();
        let at = if !w.date_path.is_empty() {
            json_path(entry, &w.date_path)
                .and_then(|v| {
                    v.as_i64().or_else(|| {
                        v.as_str()
                            .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
                            .map(|d| d.timestamp())
                    })
                })
                .unwrap_or(fallback_at)
        } else {
            fallback_at
        };
        out.push(Item {
            id: digest(&format!("api:{}:{}:{}", source, url, title)),
            url,
            source: source.clone(),
            title: cut(&title, 250),
            text,
            at,
            kind: kind.into(),
        });
    }
    Ok(out)
}

pub(super) fn page_diff_extract(raw: &[u8], selector: &str) -> String {
    let doc = Html::parse_document(&String::from_utf8_lossy(raw));
    let css = if selector.trim().is_empty() {
        "main, article, body"
    } else {
        selector.trim()
    };
    if let Ok(sel) = Selector::parse(css) {
        let joined = doc
            .select(&sel)
            .map(|e| clean(&e.text().collect::<Vec<_>>().join(" ")))
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join("\n");
        if !joined.is_empty() {
            return cut(&joined, 24000);
        }
    }
    cut(&plain(&String::from_utf8_lossy(raw)), 24000)
}

pub(super) async fn run_watcher(cl: &Client, w: &Watcher) -> Result<Vec<Item>> {
    match w.kind.as_str() {
        "json_api" => {
            let Some(raw) = load_conditional(cl, &w.url).await? else {
                return Ok(vec![]);
            };
            parse_json_api(&raw, w)
        }
        "page_diff" => {
            let raw = load(cl, &w.url).await?;
            let text = page_diff_extract(&raw, &w.selector);
            ensure!(!text.is_empty(), "page_diff: пустая страница {}", w.url);
            let hash = digest(&text);
            let wid = digest(&format!("watcher:{}:{}", w.name, w.url));
            let prev: Option<(String, String)> = db()?
                .query_row(
                    "SELECT hash, snippet FROM watcher_state WHERE id=?",
                    [&wid],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .optional()?;
            let snippet = cut(&text, 1200);
            db()?.execute(
                "INSERT INTO watcher_state(id,hash,snippet,checked_at) VALUES(?1,?2,?3,unixepoch())
                 ON CONFLICT(id) DO UPDATE SET hash=excluded.hash,snippet=excluded.snippet,checked_at=excluded.checked_at",
                params![wid, hash, snippet],
            )?;
            let Some((old_hash, old_snip)) = prev else {
                // Первый снимок фиксирует базовое состояние без ложного срабатывания.
                return Ok(vec![]);
            };
            if old_hash == hash {
                return Ok(vec![]);
            }
            let diff_note = if old_snip != snippet {
                format!(
                    "Обновлён текст страницы. Новый фрагмент: {}",
                    cut(&snippet, 400)
                )
            } else {
                "Обнаружено изменение содержимого отслеживаемой страницы.".into()
            };
            let source = if w.name.trim().is_empty() {
                "Watcher".into()
            } else {
                w.name.clone()
            };
            let kind = if w.item_kind.trim().is_empty() {
                "news"
            } else {
                w.item_kind.as_str()
            };
            Ok(vec![Item {
                id: digest(&format!("diff:{wid}:{hash}")),
                url: canonical(&w.url)?,
                source: source.clone(),
                title: cut(&format!("Обновление: {source}"), 250),
                text: diff_note,
                at: now(),
                kind: kind.into(),
            }])
        }
        "command" => {
            ensure!(
                !w.command.trim().is_empty(),
                "command watcher: пустая команда"
            );
            let mut cmd = tokio::process::Command::new(&w.command);
            cmd.args(&w.args)
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped());
            let out = tokio::time::timeout(Duration::from_secs(30), cmd.output())
                .await
                .context("command watcher: таймаут 30 с")??;
            ensure!(
                out.status.success(),
                "command watcher {} завершился с кодом {:?}",
                w.command,
                out.status.code()
            );
            ensure!(
                out.stdout.len() < 2_000_000,
                "command watcher: вывод > 2 МБ"
            );
            let stdout = String::from_utf8_lossy(&out.stdout);
            let mut items = Vec::new();
            let fallback_at = now();
            let def_source = if w.name.trim().is_empty() {
                w.command.clone()
            } else {
                w.name.clone()
            };
            let def_kind = if w.item_kind.trim().is_empty() {
                "news"
            } else {
                w.item_kind.as_str()
            };
            for line in stdout.lines().map(str::trim).filter(|l| !l.is_empty()) {
                let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else {
                    continue;
                };
                let Some(title) = v["title"].as_str().map(clean).filter(|s| !s.is_empty()) else {
                    continue;
                };
                let url = v["url"]
                    .as_str()
                    .and_then(|u| canonical(u).ok())
                    .unwrap_or_default();
                let source = v["source"]
                    .as_str()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or(&def_source)
                    .to_owned();
                let kind = v["kind"]
                    .as_str()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or(def_kind)
                    .to_owned();
                let text = cut(&clean(v["text"].as_str().unwrap_or_default()), 1800);
                let at = v["at"].as_i64().unwrap_or(fallback_at);
                items.push(Item {
                    id: digest(&format!("cmd:{source}:{url}:{title}")),
                    url,
                    source,
                    title: cut(&title, 250),
                    text,
                    at,
                    kind,
                });
            }
            Ok(items)
        }
        other => bail!("Неизвестный тип watcher: {other}"),
    }
}

pub(super) async fn embed_new_items(cfg: &EmbeddingsConfig, items: &[Item]) -> Result<()> {
    if cfg.base_url.trim().is_empty() || cfg.model.trim().is_empty() || items.is_empty() {
        return Ok(());
    }
    let batch: Vec<&Item> = items.iter().take(64).collect();
    let inputs: Vec<String> = batch
        .iter()
        .map(|i| format!("{} — {}", i.title, cut(&i.text, 300)))
        .collect();
    let url = format!("{}/embeddings", cfg.base_url.trim_end_matches('/'));
    let cl = Client::builder().timeout(Duration::from_secs(45)).build()?;
    let mut req = cl
        .post(&url)
        .json(&json!({ "model": cfg.model, "input": inputs }));
    let key = cfg.api_key_resolved();
    if !key.is_empty() {
        req = req.bearer_auth(key);
    }
    let resp: serde_json::Value = req.send().await?.error_for_status()?.json().await?;
    let Some(arr) = resp["data"].as_array() else {
        return Ok(());
    };
    let d = db()?;
    for (idx, item) in batch.iter().enumerate() {
        let Some(vec_vals) = arr
            .iter()
            .find(|e| e["index"].as_u64() == Some(idx as u64))
            .or_else(|| arr.get(idx))
            .and_then(|e| e["embedding"].as_array())
        else {
            continue;
        };
        let mut bytes = Vec::with_capacity(vec_vals.len() * 4);
        for v in vec_vals {
            if let Some(f) = v.as_f64() {
                bytes.extend_from_slice(&(f as f32).to_le_bytes());
            }
        }
        if !bytes.is_empty() {
            let _ = d.execute(
                "INSERT OR REPLACE INTO item_embeddings(id,model,vec) VALUES(?,?,?)",
                params![item.id, cfg.model, bytes],
            );
        }
    }
    Ok(())
}
/// Постоянные источники: из magazine.toml и из реестра, без заглушённых и повторов.
pub fn lineup(c: &Config) -> Result<Vec<Line>> {
    let Some(p) = &c.pulse else {
        return Ok(vec![]);
    };
    let line = |url: &str, kind: &str, label: &str| Line {
        url: url.into(),
        kind: kind.into(),
        label: label.into(),
    };
    let mut out: Vec<Line> = c
        .feeds
        .iter()
        .chain(&p.feeds)
        .map(|u| line(u, "feed", ""))
        .collect();
    out.extend(p.repos.iter().map(|r| line(&release_feed(r), "release", r)));
    if p.hn {
        let mut url = reqwest::Url::parse(HN)?;
        if !p.hn_query.is_empty() {
            url.query_pairs_mut().append_pair("query", &p.hn_query);
        }
        out.push(line(url.as_str(), "hn", ""))
    }
    if p.lobsters {
        out.push(line(
            &format!("https://lobste.rs/t/{}.rss", p.lobsters_tags),
            "feed",
            "",
        ))
    }
    let registry = channels::all()?;
    out.extend(
        registry
            .iter()
            .filter(|ch| ch.state == "active")
            .map(|ch| line(&ch.url, &ch.kind, &ch.title)),
    );
    let mut seen = HashSet::new();
    out.retain(|l| {
        seen.insert(l.url.clone())
            && !registry
                .iter()
                .any(|ch| ch.state == "muted" && ch.url == l.url)
    });
    Ok(out)
}
pub async fn sweep(c: &Config) -> Result<()> {
    collect(c).await?;
    signals::watch(c).await
}
pub async fn collect(c: &Config) -> Result<()> {
    let p = c.pulse.as_ref().context("Нет раздела pulse")?;
    let lock = fs::File::create("var/pulse.lock")?;
    lock.try_lock()?;
    let cl = client()?;
    let mut lines = lineup(c)?;
    let stamp = now();
    if p.papers {
        let (days, last) = {
            let d = store()?;
            let days = if d.query_row(
                "SELECT count(*) FROM wire WHERE json_extract(doc,'$.kind')='paper'",
                [],
                |r| r.get::<_, usize>(0),
            )? == 0
            {
                7
            } else {
                1
            };
            let last: i64 =
                d.query_row("SELECT coalesce(max(stamp),0) FROM scans", [], |r| r.get(0))?;
            (days, last)
        };
        if days > 1 || last / 3600 != stamp / 3600 {
            for offset in 0..days {
                let day = chrono::Utc::now().date_naive() - chrono::Days::new(offset);
                lines.push(Line {
                    url: format!("https://huggingface.co/api/daily_papers?date={day}"),
                    kind: "papers".into(),
                    label: format!("HF Papers {day}"),
                });
            }
        }
    }
    let total = lines.len() + p.watchers.len();
    let permits = Arc::new(tokio::sync::Semaphore::new(8));
    let mut jobs = tokio::task::JoinSet::new();
    for l in lines {
        let cl = cl.clone();
        let permits = permits.clone();
        jobs.spawn(journal::carry(async move {
            let _permit = permits.acquire().await;
            let found = read_conditional(&cl, &l).await;
            (if l.label.is_empty() { l.url } else { l.label }, found)
        }));
    }
    for w in p.watchers.clone() {
        let cl = cl.clone();
        let permits = permits.clone();
        jobs.spawn(journal::carry(async move {
            let _permit = permits.acquire().await;
            let name = if w.name.is_empty() {
                w.url.clone()
            } else {
                w.name.clone()
            };
            let found = run_watcher(&cl, &w).await;
            (name, found)
        }));
    }
    let mut errors = vec![];
    let mut rows = vec![];
    while let Some(done) = jobs.join_next().await {
        let (name, r) = done?;
        match r {
            Ok(items) => rows.extend(items),
            Err(e) => {
                warn!("pulse", "{name}: {e:#}");
                errors.push(name);
            }
        }
    }
    let ok = total.saturating_sub(errors.len());
    let (added, newly_added) = {
        let mut d = store()?;
        let tx = d.transaction()?;
        let mut added = 0;
        let mut newly_added = Vec::new();
        for i in rows {
            if i.at > stamp + 3600 || i.at < stamp - 60 * 86400 || i.title.is_empty() {
                continue;
            }
            let changed = tx.execute(
                "INSERT OR IGNORE INTO wire VALUES(?,?,?)",
                params![i.id, i.at.min(stamp), serde_json::to_string(&i)?],
            )?;
            if changed > 0 {
                added += changed;
                newly_added.push(i);
            }
        }
        tx.execute(
            "INSERT INTO scans(stamp,ok,total,added,failed) VALUES(?,?,?,?,?)",
            params![stamp, ok, total, added, errors.join(", ")],
        )?;
        tx.execute("DELETE FROM scans WHERE stamp<?", [stamp - 30 * 86400])?;
        tx.execute("DELETE FROM wire WHERE at<?", [stamp - 60 * 86400])?;
        tx.execute(
            "DELETE FROM story_entities WHERE item_id NOT IN (SELECT id FROM wire)",
            [],
        )?;
        tx.execute(
            "DELETE FROM item_embeddings WHERE id NOT IN (SELECT id FROM wire)",
            [],
        )?;
        tx.commit()?;
        (added, newly_added)
    };
    for item in &newly_added {
        let _ = entities::index_item(item, &p.entities);
    }
    if let Some(emb) = &p.embeddings
        && !newly_added.is_empty()
        && let Err(e) = embed_new_items(emb, &newly_added).await
    {
        warn!("pulse", "Эмбеддинги Пульса: {e:#}");
    }
    info!("pulse", "Обновлено {ok}/{total}, новых записей {added}");
    ensure!(total == 0 || ok > 0, "Нет доступных лент");
    Ok(())
}
pub fn scan() -> Result<Option<(i64, usize, usize, String)>> {
    Ok(store()?
        .query_row(
            "SELECT stamp,ok,total,failed FROM scans ORDER BY id DESC LIMIT 1",
            [],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
        )
        .optional()?)
}
pub async fn poll() -> Result<()> {
    let c = config()?;
    if let Err(e) = delivery::telegram_poll(&c).await {
        warn!("telegram", "{e:#}");
    }
    let Some(p) = &c.pulse else { return Ok(()) };
    if ops::paused() {
        return Ok(());
    }
    if scan()?.is_none_or(|(t, _, _, _)| now() - t >= i64::from(p.interval_minutes) * 60) {
        ops::traced("Пульс", sweep(&c)).await?;
        if !ops::paused() {
            ops::traced("Сводка", brief(&c)).await?;
        }
    }
    Ok(())
}
pub async fn monitor() {
    loop {
        if let Err(e) = poll().await {
            warn!("pulse", "Пульс: {e:#}");
            let _ = ops::event("pulse", &e.to_string());
        }
        tokio::time::sleep(Duration::from_secs(60)).await;
    }
}
