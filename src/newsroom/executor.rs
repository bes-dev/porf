//! Исполнитель узлов `Code` и `Agent` для графа `porf-newsroom`.

use super::*;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct FactcheckVerdict {
    approved: bool,
    #[serde(default)]
    blocking_issues: Vec<BlockIssue>,
    #[serde(default)]
    summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct BlockIssue {
    block: Option<usize>,
    issue: String,
    fix_hint: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct PolishResult {
    title: String,
    lead: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct ReporterFallbackOutput {
    #[serde(default = "default_true")]
    viable: bool,
    #[serde(default)]
    reject_reason: String,
    #[serde(default)]
    findings: Vec<VerifiedFinding>,
}

pub(super) fn default_true() -> bool {
    true
}

pub(super) struct NewsroomExecutor {
    pub(super) cfg: Config,
}

impl NewsroomExecutor {
    fn latest_story(&self, ctx: &NodeCtx) -> Result<Story> {
        if let Some(d) = ctx.dir("surgical_fix")
            && let Ok(s) = read_stage_json::<Story>(&d, "story.json")
        {
            return Ok(s);
        }
        let d = ctx.dir("draft").context("Нет черновика статьи")?;
        read_stage_json(&d, "story.json")
    }

    async fn call(
        &self,
        role: &str,
        system: &str,
        prompt: &str,
        timeout_secs: u64,
        mcp_servers: &[McpServerSpec],
        ctx: &NodeCtx,
    ) -> Result<router::Completion> {
        self.call_with_tools(role, system, prompt, timeout_secs, mcp_servers, None, ctx)
            .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn call_with_tools(
        &self,
        role: &str,
        system: &str,
        prompt: &str,
        timeout_secs: u64,
        mcp_servers: &[McpServerSpec],
        tool_work_dir: Option<&std::path::Path>,
        ctx: &NodeCtx,
    ) -> Result<router::Completion> {
        let cwd = PathBuf::from("var/jobs");
        let _ = std::fs::create_dir_all(&cwd);
        router::complete(
            &self.cfg,
            CallOptions {
                role,
                system,
                cwd: &cwd,
                mcp_servers,
                tool_work_dir,
                timeout: Duration::from_secs(timeout_secs),
                strip_markdown_json: true,
                cancel: Some(ctx.cancel.clone()),
            },
            prompt,
            |k, v| ctx.emit(k, v),
        )
        .await
    }

    async fn call_json<T: serde::de::DeserializeOwned>(
        &self,
        role: &str,
        system: &str,
        prompt: &str,
        timeout_secs: u64,
        ctx: &NodeCtx,
    ) -> Result<(T, router::Completion)> {
        let cwd = PathBuf::from("var/jobs");
        let _ = std::fs::create_dir_all(&cwd);
        router::complete_json(
            &self.cfg,
            CallOptions {
                role,
                system,
                cwd: &cwd,
                mcp_servers: &[],
                tool_work_dir: None,
                timeout: Duration::from_secs(timeout_secs),
                strip_markdown_json: true,
                cancel: Some(ctx.cancel.clone()),
            },
            prompt,
            |k, v| ctx.emit(k, v),
        )
        .await
    }

    fn outcome(summary: String, comp: &router::Completion) -> AgentOutcome {
        AgentOutcome {
            summary,
            input_tokens: comp.usage.input_tokens,
            output_tokens: comp.usage.output_tokens,
            requests: comp.usage.requests,
            cost_usd: comp.cost_usd,
        }
    }
}

impl FactoryExecutor for NewsroomExecutor {
    fn run_code<'a>(&'a self, handler: &'a str, ctx: &'a mut NodeCtx) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            match handler {
                "ingest" => {
                    let topic = ctx
                        .bus
                        .config
                        .get("topic")
                        .and_then(Scalar::as_str)
                        .unwrap_or_default()
                        .to_owned();
                    let raw_urls = ctx
                        .bus
                        .config
                        .get("urls")
                        .and_then(Scalar::as_str)
                        .unwrap_or_default()
                        .to_owned();
                    let mut seed_count = 0i64;
                    let seed_path = ctx.work_root.join("seed_docs.json");
                    if seed_path.is_file() {
                        let docs: Vec<Source> = read_stage_json(&ctx.work_root, "seed_docs.json")?;
                        let mut dossier = VaultDossier::load(&ctx.work_root);
                        for src in docs {
                            dossier.add_source(src);
                            seed_count += 1;
                        }
                        dossier.save(&ctx.work_root)?;
                    }
                    for line in raw_urls.lines().map(str::trim).filter(|l| !l.is_empty()) {
                        ctx.emit("fetch", format!("Загрузка стартового источника {line}"));
                        if tools::fetch_source(&ctx.work_root, line).await.is_ok() {
                            seed_count += 1;
                        }
                    }
                    // If no explicit URLs or pre-fetched docs, pre-seed top 3 web/HN/paper hits.
                    if seed_count == 0
                        && let Ok(found) = tools::search_web(&topic, "all", 5).await
                        && let Some(arr) = found["results"].as_array()
                    {
                        for item in arr.iter().take(4) {
                            if let Some(u) = item["url"].as_str() {
                                ctx.emit("fetch", format!("Предзагрузка {u}"));
                                if tools::fetch_source(&ctx.work_root, u).await.is_ok() {
                                    seed_count += 1;
                                    if seed_count >= 3 {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    let archive_hits = tools::search_archive(&topic, 5).unwrap_or(json!({}));
                    write_stage_json(&ctx.out_dir(), "archive.json", &archive_hits)?;
                    ctx.bus.set_data("seed_count", Scalar::Int(seed_count));
                    Ok(())
                }
                "verify_vault" => {
                    let dossier = VaultDossier::load(&ctx.work_root);
                    let min_sources = ctx
                        .bus
                        .config
                        .get("min_sources")
                        .and_then(|s| s.as_f64().ok())
                        .map(|x| x.max(1.0) as usize)
                        .unwrap_or(1);
                    let distinct_sources: HashSet<&str> = dossier
                        .findings
                        .iter()
                        .map(|f| f.source_id.as_str())
                        .collect();
                    ctx.bus.set_data("viable", Scalar::Bool(dossier.viable));
                    ctx.bus
                        .set_data("evidence_count", Scalar::Int(dossier.findings.len() as i64));
                    ctx.bus
                        .set_data("source_count", Scalar::Int(distinct_sources.len() as i64));
                    if !dossier.viable {
                        ctx.bus
                            .set_data("reject_reason", Scalar::Str(dossier.reject_reason.clone()));
                    } else if dossier.findings.len() < 2 {
                        ctx.bus.set_data(
                            "reject_reason",
                            Scalar::Str(
                                "Недостаточно подтверждённых цитат в Source Vault (нужно >= 2)"
                                    .into(),
                            ),
                        );
                    } else if distinct_sources.len() < min_sources {
                        ctx.bus.set_data(
                            "reject_reason",
                            Scalar::Str(format!(
                                "Нужны подтверждённые цитаты минимум из {min_sources} разных источников"
                            )),
                        );
                    }
                    write_stage_json(&ctx.out_dir(), "verified.json", &dossier)?;
                    Ok(())
                }
                "lint_check" => {
                    let dossier = VaultDossier::load(&ctx.work_root);
                    let story = self.latest_story(ctx)?;
                    let ev = dossier.to_evidence();
                    let mut report = linter::check(&story, &ev, &self.cfg.lint);
                    let min_sources = ctx
                        .bus
                        .config
                        .get("min_sources")
                        .and_then(|s| s.as_f64().ok())
                        .map(|x| x.max(1.0) as usize)
                        .unwrap_or(1);
                    if min_sources > 1 {
                        let cited: HashSet<&str> = story
                            .blocks
                            .iter()
                            .flat_map(|b| &b.refs)
                            .filter_map(|idx| ev.get(idx.wrapping_sub(1)))
                            .map(|e| e.source.as_str())
                            .collect();
                        if cited.len() < min_sources {
                            report.blocking.push(linter::LintIssue {
                                block: None,
                                severity: "blocking".into(),
                                rule: "min_sources".into(),
                                detail: format!(
                                    "Используй подтверждения хотя бы из {min_sources} разных источников"
                                ),
                            });
                        }
                    }
                    ctx.bus
                        .set_data("lint_blocking", Scalar::Int(report.blocking.len() as i64));
                    write_stage_json(&ctx.out_dir(), "lint.json", &report)?;
                    Ok(())
                }
                "qa_gate" => {
                    let lint: linter::LintReport = ctx
                        .dir("lint_check")
                        .and_then(|d| read_stage_json(&d, "lint.json").ok())
                        .unwrap_or_default();
                    let fc: FactcheckVerdict = ctx
                        .dir("factcheck")
                        .and_then(|d| read_stage_json(&d, "factcheck.json").ok())
                        .unwrap_or(FactcheckVerdict {
                            approved: true,
                            blocking_issues: vec![],
                            summary: String::new(),
                        });
                    let total_blocking = lint.blocking.len()
                        + if fc.approved {
                            0
                        } else {
                            fc.blocking_issues.len().max(1)
                        };
                    ctx.bus
                        .set_data("blocking", Scalar::Int(total_blocking as i64));
                    if total_blocking > 0 {
                        let summary = format!(
                            "ОТК: {} ошибок линтера, {} замечаний фактчекера ({})",
                            lint.blocking.len(),
                            fc.blocking_issues.len(),
                            fc.summary
                        );
                        ctx.bus
                            .set_data("reject_reason", Scalar::Str(summary.clone()));
                        ctx.emit("qa", summary);
                    } else {
                        ctx.emit("qa", "ОТК пройден: 0 блокирующих замечаний");
                    }
                    write_stage_json(
                        &ctx.out_dir(),
                        "gate.json",
                        &json!({ "lint": lint, "factcheck": fc, "blocking": total_blocking }),
                    )?;
                    Ok(())
                }
                "publish" => {
                    let topic = ctx
                        .bus
                        .config
                        .get("topic")
                        .and_then(Scalar::as_str)
                        .unwrap_or("Спецразбор")
                        .to_owned();
                    let section = ctx
                        .bus
                        .config
                        .get("section")
                        .and_then(Scalar::as_str)
                        .map_or_else(|| crate::profile::get().special_section, str::to_owned);
                    let dossier = VaultDossier::load(&ctx.work_root);
                    let mut story = self.latest_story(ctx)?;
                    if let Some(pd) = ctx.dir("polish")
                        && let Ok(pol) = read_stage_json::<PolishResult>(&pd, "polish.json")
                    {
                        if !pol.title.trim().is_empty() {
                            story.title = pol.title;
                        }
                        if !pol.lead.trim().is_empty() {
                            story.lead = pol.lead;
                        }
                    }
                    let date = ctx
                        .bus
                        .config
                        .get("date")
                        .and_then(Scalar::as_str)
                        .filter(|s| !s.is_empty())
                        .map_or_else(|| Local::now().date_naive().to_string(), str::to_owned);
                    let thread = ctx
                        .bus
                        .config
                        .get("thread")
                        .and_then(Scalar::as_str)
                        .filter(|s| !s.is_empty())
                        .unwrap_or(&topic)
                        .to_owned();
                    let article = Article {
                        id: digest(&format!("factory:{}:{date}:{topic}", ctx.run_id)),
                        slug: crate::cms::slugify(&story.title),
                        status: "published".into(),
                        publish_at: String::new(),
                        hero_media: String::new(),
                        seo_title: String::new(),
                        seo_description: String::new(),
                        section,
                        thread,
                        story,
                        // Источником статьи считается только тот, из которого взята цитата.
                        sources: dossier
                            .sources
                            .iter()
                            .filter(|s| dossier.findings.iter().any(|f| f.source_id == s.id))
                            .cloned()
                            .collect(),
                        evidence: dossier.to_evidence(),
                        updated_at: String::new(),
                        corrections: Vec::new(),
                    };
                    write_stage_json(&ctx.work_root, "article.json", &article)?;
                    // Статью для номера забирает сборка номера, отдельно она не выходит.
                    let article_id = if ctx.bus.config.contains_key("hold") {
                        article.id
                    } else {
                        publish_into_magazine(&date, article)?
                    };
                    ctx.bus
                        .set_data("published_id", Scalar::Str(article_id.clone()));
                    write_stage_json(
                        &ctx.out_dir(),
                        "published.json",
                        &json!({ "article_id": article_id }),
                    )?;
                    Ok(())
                }
                other => anyhow::bail!("Неизвестный code-обработчик newsroom: {other}"),
            }
        })
    }

    fn run_agent<'a>(
        &'a self,
        role: &'a str,
        _contract: &'a str,
        tools_list: &'a [String],
        _max_steps: u32,
        ctx: &'a NodeCtx,
    ) -> BoxFuture<'a, Result<AgentOutcome>> {
        Box::pin(async move {
            let topic = ctx
                .bus
                .config
                .get("topic")
                .and_then(Scalar::as_str)
                .unwrap_or_default()
                .to_owned();
            let words = ctx
                .bus
                .config
                .get("words")
                .and_then(|s| s.as_f64().ok())
                .map(|x| x as usize)
                .unwrap_or(self.cfg.feature_words);
            let brief = ctx
                .bus
                .config
                .get("brief")
                .and_then(Scalar::as_str)
                .unwrap_or_default()
                .to_owned();
            let date = ctx
                .bus
                .config
                .get("date")
                .and_then(Scalar::as_str)
                .filter(|s| !s.is_empty())
                .map_or_else(|| Local::now().date_naive().to_string(), str::to_owned);
            let brief_line = if brief.is_empty() {
                String::new()
            } else {
                format!("Жанр и подача: {brief}\n")
            };

            let mcp_servers = if !tools_list.is_empty()
                && self
                    .cfg
                    .roles
                    .for_role(role, &self.cfg.model)
                    .effective_driver()
                    == "acp"
            {
                let exe = std::env::current_exe()
                    .unwrap_or_else(|_| PathBuf::from("porf"))
                    .to_string_lossy()
                    .into_owned();
                vec![McpServerSpec {
                    name: "porf".into(),
                    command: exe,
                    args: vec![
                        "mcp".into(),
                        ctx.work_root.to_string_lossy().into_owned(),
                        std::env::current_dir()?.to_string_lossy().into_owned(),
                    ],
                    env: vec![],
                }]
            } else {
                vec![]
            };

            match ctx.state.as_str() {
                "field_report" => {
                    let dossier = VaultDossier::load(&ctx.work_root);
                    let archive = ctx
                        .dir("ingest")
                        .and_then(|d| read_stage_json::<serde_json::Value>(&d, "archive.json").ok())
                        .unwrap_or(json!({}));

                    if !mcp_servers.is_empty() {
                        let prompt = format!(
                            "Ты полевой корреспондент издания {NAME}. Тема расследования: «{topic}».\n\
                             У тебя есть MCP-инструменты Source Vault: `porf_fetch_source`, `porf_read_source`, `porf_search_archive`, `porf_record_evidence`, `porf_reject_pitch` (и `porf_search_web`). Если у тебя есть собственный встроенный веб-поиск, используй его свободно для нахождения сильных первоисточников, а затем загружай найденные URL в Source Vault через `porf_fetch_source`.\n\
                             Задача:\n\
                             1. Изучи уже загруженные источники (если есть) и при необходимости добери 1–3 сильных первоисточника по теме (официальные документы, исследования, отчёты, публичные данные, код или независимый разбор).\n\
                             2. Вызови `porf_record_evidence` минимум 5–8 раз с ТОЧНЫМИ дословными цитатами из Source Vault (укажи kind: fact/vendor_claim/contradiction/code/metric и caveat).\n\
                             3. Если за темой пустой PR без фактов и проверяемой глубины — вызови `porf_reject_pitch`.\n\
                             Уже в Source Vault: {}\n\
                             Память архива {NAME}: {}\n\
                             По завершении верни краткий JSON {{\"done\":true,\"summary\":\"...\"}}.",
                            json!(
                                dossier
                                    .sources
                                    .iter()
                                    .map(|s| json!({"id": s.id, "title": s.title, "url": s.url}))
                                    .collect::<Vec<_>>()
                            ),
                            archive
                        );
                        let comp = self
                            .call(
                                role,
                                "Ты полевой корреспондент издания. Используй MCP-инструменты для сбора проверяемого досье.",
                                &prompt,
                                420,
                                &mcp_servers,
                                ctx,
                            )
                            .await?;
                        return Ok(Self::outcome(
                            format!("ACP-разведка ({})", comp.backend),
                            &comp,
                        ));
                    }

                    // Non-ACP path: extract verbatim verified findings directly from pre-fetched Source Vault.
                    let sources_dump: Vec<_> = dossier
                        .sources
                        .iter()
                        .map(|s| json!({"source_id": s.id, "title": s.title, "url": s.url, "text": cut(&s.text, 10000)}))
                        .collect();
                    let prompt = format!(
                        "Ты полевой корреспондент {NAME}. Тема: «{topic}».\n\
                         Разбери источники ниже и верни строго JSON:\n\
                         {{\"viable\":true,\"reject_reason\":\"\",\"findings\":[{{\"claim\":\"конкретный тезис {}\",\"kind\":\"fact|vendor_claim|contradiction|code|metric\",\"source_id\":\"точный source_id\",\"quote\":\"точная дословная непрерывная цитата из text длиной >= 20 символов\",\"caveat\":\"условия/ограничения\"}}]}}\n\
                         Минимум 5–10 находок. Если за темой голый PR без фактов — поставь viable=false и укажи reject_reason.\n\
                         Память архива {NAME}: {archive}\n\
                         Источники: {}",
                        crate::profile::IN_LANGUAGE,
                        json!(sources_dump)
                    );
                    let comp = self
                        .call_with_tools(
                            role,
                            router::SYSTEM,
                            &prompt,
                            360,
                            &[],
                            Some(&ctx.work_root),
                            ctx,
                        )
                        .await?;
                    let mut updated = VaultDossier::load(&ctx.work_root);
                    if let Ok(parsed) = serde_json::from_str::<ReporterFallbackOutput>(&comp.text) {
                        updated.viable = parsed.viable;
                        updated.reject_reason = parsed.reject_reason;
                        for f in parsed.findings {
                            let _ = updated.record_finding(f);
                        }
                        updated.save(&ctx.work_root)?;
                    } else if updated.findings.is_empty() && updated.viable {
                        anyhow::bail!("Не удалось разобрать JSON досье от корреспондента");
                    }
                    Ok(Self::outcome(
                        format!("Собрано {} подтверждённых цитат", updated.findings.len()),
                        &comp,
                    ))
                }
                "beat_sheet" => {
                    let dossier = VaultDossier::load(&ctx.work_root);
                    let prompt = format!(
                        "Ты шеф-редактор и драматург издания «{NAME}», стилевой ориентир — {STYLE}. Тема: «{topic}». Дата номера: {date}. Объём: ~{words} слов.\n\
                         {brief_line}\
                         Построй не оглавление Википедии, а драматургическую карту (Beat Sheet) в JSON:\n\
                         {{\"hook\":\"конкретная сцена/аномалия для входа\",\"conflict\":\"главная ставка и противоречие\",\"beats\":[{{\"heading\":\"живой подзаголовок без двоеточия\",\"turn\":\"что читатель ожидает -> какой факт это ломает -> механика под капотом\",\"block_hint\":\"prose|info|warning|code|table\",\"refs\":[1,2]}}],\"cut_list\":[\"что из досье сознательно НЕ тащить в текст\"]}}\n\
                         Досье (номера evidence с 1): {}",
                        json!(dossier.to_evidence())
                    );
                    let (v, comp): (serde_json::Value, _) = self
                        .call_json(role, router::SYSTEM, &prompt, 300, ctx)
                        .await?;
                    write_stage_json(&ctx.out_dir(), "beat_sheet.json", &v)?;
                    Ok(Self::outcome(
                        format!("Beat Sheet готов ({})", comp.backend),
                        &comp,
                    ))
                }
                "draft" => {
                    let dossier = VaultDossier::load(&ctx.work_root);
                    let beats = ctx
                        .dir("beat_sheet")
                        .and_then(|d| {
                            read_stage_json::<serde_json::Value>(&d, "beat_sheet.json").ok()
                        })
                        .unwrap_or(json!({}));
                    let style = voice::guide(&self.cfg.voice);
                    let dates = json!(
                        dossier
                            .sources
                            .iter()
                            .map(|s| (&s.title, &s.date))
                            .collect::<Vec<_>>()
                    );
                    let prompt = format!(
                        "Ты автор {NAME}. Напиши цельный материал для читателя ({READER}), стилевой ориентир — {STYLE}, по Beat Sheet и Досье.\n\
                         {style}\n\
                         {brief_line}\
                         Тема: «{topic}». Дата номера: {date}. Даты источников: {dates}. Целевой объём: около {words} слов.\n\
                         Факты и цифры строго из Досье. Избегай одинаковых конструкций в начале абзацев. Один подзаголовок на 3–5 абзацев. Не пиши номера ссылок в тексте. Каждый блок обязан содержать refs (номера evidence с 1).\n\
                         Поддерживаются богатые типы блоков (поле kind):\n\
                         - \"prose\" (обычный абзац)\n\
                         - \"info\" или \"warning\" или \"tldr\" (фирменная врезка)\n\
                         - \"code\" (реальный фрагмент документа, формулы или кода из источника + поле lang)\n\
                         - \"table\" (сравнительная таблица: поле rows — массив строк, где первая строка — заголовки)\n\
                         - \"chart\" (диаграмма по точным числам из досье: поле rows — пары [\"Подпись\", \"123.4\"], text — короткая подпись единиц)\n\
                         Используй 1–2 врезки и при уместности таблицу, диаграмму или цитируемый фрагмент, чтобы материал читался как качественный журнал.\n\
                         Верни строго JSON:\n\
                         {{\"title\":\"временный заголовок\",\"lead\":\"одно предложение до 25 слов\",\"blocks\":[{{\"kind\":\"prose\",\"heading\":\"\",\"text\":\"...\",\"lang\":\"\",\"rows\":[],\"refs\":[1]}}]}}\n\
                         Beat Sheet: {beats}\n\
                         Досье (1..={}): {}",
                        dossier.findings.len(),
                        json!(dossier.to_evidence())
                    );
                    let (story, comp): (Story, _) = self
                        .call_json(role, router::SYSTEM, &prompt, 420, ctx)
                        .await
                        .context("Писатель вернул невалидный JSON Story")?;
                    write_stage_json(&ctx.out_dir(), "story.json", &story)?;
                    Ok(Self::outcome(
                        format!("Черновик: {} блоков ({})", story.blocks.len(), comp.backend),
                        &comp,
                    ))
                }
                "factcheck" => {
                    let dossier = VaultDossier::load(&ctx.work_root);
                    let story = self.latest_story(ctx)?;
                    let prompt = format!(
                        "Ты враждебный фактчекер и контролёр ОТК журнала {NAME}. Твоя задача — найти реальные искажения фактов, цифр, причинно-следственных связей, подмену субъектов или потерянные оговорки.\n\
                         НЕ придирайся к вкусовщине, но беспощадно блокируй любые фактические ошибки и домыслы.\n\
                         Верни строго JSON:\n\
                         {{\"approved\":true,\"summary\":\"краткий вердикт\",\"blocking_issues\":[{{\"block\":0,\"issue\":\"что искажено\",\"fix_hint\":\"как точно исправить по досье\"}}]}}\n\
                         approved=true только если blocking_issues пуст.\n\
                         Досье: {}\n\
                         Черновик (блоки пронумерованы с 0): {}",
                        json!(dossier.to_evidence()),
                        json!(story)
                    );
                    let comp = self
                        .call(role, router::SYSTEM, &prompt, 300, &[], ctx)
                        .await?;
                    let verdict: FactcheckVerdict =
                        serde_json::from_str(&comp.text).unwrap_or_else(|e| {
                            warn!("newsroom", "Фактчекер вернул невалидный JSON: {e}");
                            FactcheckVerdict {
                                approved: false,
                                blocking_issues: vec![BlockIssue {
                                    block: None,
                                    issue: format!(
                                        "Не удалось разобрать вердикт фактчекера ({e}); повторная проверка обязательна"
                                    ),
                                    fix_hint: "Проверь факты, цитаты и формат статьи по досье"
                                        .into(),
                                }],
                                summary: "Ошибка формата ответа фактчекера".into(),
                            }
                        });
                    write_stage_json(&ctx.out_dir(), "factcheck.json", &verdict)?;
                    Ok(Self::outcome(
                        format!(
                            "Фактчек: {} ({})",
                            if verdict.approved {
                                "OK"
                            } else {
                                "НУЖНА ПРАВКА"
                            },
                            comp.backend
                        ),
                        &comp,
                    ))
                }
                "surgical_fix" => {
                    let dossier = VaultDossier::load(&ctx.work_root);
                    let story = self.latest_story(ctx)?;
                    let gate = ctx
                        .dir("qa_gate")
                        .and_then(|d| read_stage_json::<serde_json::Value>(&d, "gate.json").ok())
                        .unwrap_or(json!({}));
                    let style = voice::guide(&self.cfg.voice);
                    let prompt = format!(
                        "Ты литредактор издания «{NAME}». Исправь ТОЛЬКО те блоки статьи, на которые указал ОТК (линтер и фактчекер). Удачные блоки НЕ переписывай — сохрани их живой язык и ритм.\n\
                         {style}\n\
                         {brief_line}\
                         Верни полную исправленную статью в том же JSON-формате Story.\n\
                         Замечания ОТК: {gate}\n\
                         Досье: {}\n\
                         Текущая статья: {}",
                        json!(dossier.to_evidence()),
                        json!(story)
                    );
                    let (fixed, comp): (Story, _) = self
                        .call_json(role, router::SYSTEM, &prompt, 360, ctx)
                        .await?;
                    write_stage_json(&ctx.out_dir(), "story.json", &fixed)?;
                    Ok(Self::outcome(
                        format!("Хирургическая правка ({})", comp.backend),
                        &comp,
                    ))
                }
                "polish" => {
                    let story = self.latest_story(ctx)?;
                    let style = voice::guide(&self.cfg.voice);
                    let prompt = format!(
                        "Ты выпускающий редактор издания «{NAME}». Прочитай готовую статью целиком и придумай сильный короткий заголовок (до 75 знаков, без двоеточия) и цепкий лид (одно предложение до 25 слов, объясняющее читателю ({READER}), зачем читать текст).\n\
                         {style}\n\
                         Верни строго JSON {{\"title\":\"...\",\"lead\":\"...\"}}.\n\
                         Статья: {}",
                        json!(story)
                    );
                    let (pol, comp): (PolishResult, _) = self
                        .call_json(role, router::SYSTEM, &prompt, 180, ctx)
                        .await?;
                    write_stage_json(&ctx.out_dir(), "polish.json", &pol)?;
                    Ok(Self::outcome(
                        format!("Обложка материала: {}", pol.title),
                        &comp,
                    ))
                }
                other => anyhow::bail!("Неизвестный agent-узел newsroom: {other}"),
            }
        })
    }
}
