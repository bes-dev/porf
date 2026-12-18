//! Публичные и читательские списки: рубрика, поиск и личная полка.

use super::*;

pub(super) fn listing(mode: &str, q: &str) -> Result<Html<String>> {
    let d = db()?;
    let mut s = format!("<h1>{}</h1>", esc(mode));
    if mode == "Рубрика" {
        s = format!("<h1>{}</h1>", esc(q));
        let mut names = config()?.sections;
        for (_, i) in archive()? {
            for a in i.articles {
                if !names.contains(&a.section) {
                    names.push(a.section);
                }
            }
        }
        s.push_str(&sections(names));
    }
    if mode == "Моя полка" {
        s.push_str(r#"<div class="line"><a class="back" href="/saved/notes.md">Экспорт заметок (Markdown) ↓</a></div>"#);
    }
    let mut found = false;
    let mut fts_ranked: Vec<(String, String)> = Vec::new();
    let mut hits = HashSet::new();
    if mode == "Поиск" {
        write!(
            s,
            r#"<form class="search-page-form" action="/search"><input type="search" name="q" value="{}" placeholder="Поиск по сюжетам, фактам, сущностям и первоисточникам…" aria-label="Поиск" autofocus><button class="btn-primary">Найти</button></form>"#,
            esc(q)
        )?;
        let terms = q
            .split_whitespace()
            .take(12)
            .map(|w| format!("\"{}\"*", w.replace('"', "\"\"")))
            .collect::<Vec<_>>()
            .join(" ");
        if !terms.is_empty() {
            let mut stmt = d.prepare(
                "SELECT id, snippet(search, 1, '[[H]]', '[[/H]]', '…', 22) FROM search WHERE search MATCH ? ORDER BY bm25(search) LIMIT 40",
            )?;
            for row in stmt.query_map([terms], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })? {
                let (id, snip) = row?;
                hits.insert(id.clone());
                fts_ranked.push((id, snip));
            }
        }
    }
    let words = q
        .split_whitespace()
        .map(str::to_lowercase)
        .collect::<Vec<_>>();
    let issues = archive()?;
    if mode == "Поиск" && !fts_ranked.is_empty() {
        let mut by_id = std::collections::HashMap::new();
        for (_, i) in &issues {
            for (j, a) in i.articles.iter().enumerate() {
                if a.is_public() {
                    by_id.insert(a.id.as_str(), (j, a, i.date.as_str()));
                }
            }
        }
        for (id, raw_snip) in &fts_ranked {
            if let Some(&(j, a, date)) = by_id.get(id.as_str()) {
                let safe_snip = esc(raw_snip)
                    .replace("[[H]]", "<mark>")
                    .replace("[[/H]]", "</mark>");
                write!(
                    s,
                    r#"<a class="row" href="{}"><time>{}</time><div><span>{} · {} мин</span><h3>{}</h3><p>{safe_snip}</p></div><small>Читать ↗</small></a>"#,
                    esc(&a.canonical_path()),
                    day(date),
                    esc(&a.section),
                    minutes(a),
                    esc(&a.story.title),
                )?;
                let _ = j;
                found = true;
            }
        }
    }
    for (_, i) in issues {
        for (j, a) in i.articles.iter().enumerate() {
            if !a.is_public() && mode != "Моя полка" {
                continue;
            }
            let m = marks(&d, &a.id)?;
            let saved = m.star
                || m.follow
                || d.query_row(
                    "SELECT EXISTS(SELECT 1 FROM notes WHERE id=?)",
                    [&a.id],
                    |r| r.get::<_, bool>(0),
                )?;
            let matches = match mode {
                "Поиск" => {
                    !hits.contains(&a.id)
                        && !words.is_empty()
                        && words
                            .iter()
                            .all(|word| a.section.to_lowercase().contains(word))
                }
                "Рубрика" => a.section == q,
                _ => saved,
            };
            if matches {
                s.push_str(&card(&d, a, j, false)?);
                found = true;
            }
        }
    }
    if mode == "Поиск" && !q.trim().is_empty() {
        if let Ok(claims) = cms::list_claims("", "", q.trim(), 10)
            && !claims.is_empty()
        {
            s.push_str(r#"<h2 style="margin-top:22px">Проверенные факты</h2><div class="claims-ledger">"#);
            for c in claims {
                let st_lbl = cms::claim_status_label_ru(&c.epistemic_status);
                let _ = write!(
                    s,
                    r#"<div class="claim-row"><div class="claim-meta"><span class="fmt-pill claim-st-{}">{st_lbl}</span><a href="/claims">Все факты →</a></div><p><b>{}</b></p></div>"#,
                    esc(&c.epistemic_status),
                    esc(&c.statement)
                );
            }
            s.push_str("</div>");
            found = true;
        }
        found |= front::find_more(q, &mut s)?;
    }
    if mode == "Моя полка" {
        found |= front::saved_wire(&d, &mut s)?;
    }
    if !found {
        s.push_str(if mode == "Моя полка" {
            r#"<div class="ed-empty-lead"><p>Здесь появятся статьи с закладками, подписками и заметками.</p></div>"#
        } else if mode == "Поиск" && q.trim().is_empty() {
            r#"<div class="ed-empty-lead"><p>Введите запрос — поиск охватывает сюжеты, проверенные факты, сущности, дайджесты и ленту Пульса.</p></div>"#
        } else {
            r#"<div class="ed-empty-lead"><p>По вашему запросу ничего не найдено.</p></div>"#
        })
    }
    Ok(shell(mode, s))
}
