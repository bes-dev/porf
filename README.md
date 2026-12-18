# PorfCMS — AI-Native Vertical Living Intelligence CMS

**PorfCMS** — легковесный zero-LLM Rust-движок специализированного ИИ-СМИ с графом знаний (`Source Vault → Quotes → Claims → Stories → Entities → Briefings`), жёстким **Epistemic Gatekeeper** («без дословной цитаты нет факта»), 39-инструментным **Publishing MCP**, публичным **Reader MCP** и петлёй обучения вкусу редакции (**Taste Diff Loop**).

## Архитектура экосистемы (Триада)

| Компонент | Роль | Репозиторий |
|---|---|---|
| **Seismograph** (`:7520`) | 24/7 радар первоисточников (GitHub Releases, arXiv, блоги, RSS), детекция всплесков и слепых зон | `bes-dev/seismograph` |
| **Millwright** (`:7420`) | Автономный оркестратор агентных редакций (графы `porf-fast-signal`, `porf-deep-semaform`, `porf-reader-qa`, `porf-taste-learner`, `porf-correction-audit`) | `bes-dev/millwright` |
| **PorfCMS** (`:47853`) | Zero-LLM издание, граф фактов, Epistemic Gatekeeper, веб-витрина, `/desk`, MCP/REST/Webhooks | `bes-dev/porf` |

## Основные разделы сайта

- `/` — Главная полоса (Living Stories, сигналы, разборы Semafor, утренний брифинг, сигналы отрасли, сущности домена)
- `/a/{slug}` и `/a/{slug}.md` — Страница сюжета (режимы глубины `30 сек / Разбор / Источники`, интерактивные цитаты `[1]`, Паспорт достоверности, Story Q&A, `NewsArticle` + `ClaimReview` JSON-LD)
- `/digests` и `/digest/{slug}` — Автоматические утренние и недельные брифинги (zero-LLM)
- `/entities` и `/entity/{slug}` — Досье ключевых сущностей домена
- `/claims` и `/sources` — Открытый реестр проверенных фактов и каталог первоисточников
- `/charter` — Публичная Хартия редакции и стандарты верификации
- `/pulse` — Лента первоисточников и сигналов отрасли
- `/desk` — Кабинет главреда (очередь ревью, живой монитор Millwright, визуальный редактор секций, политика автономии, таксономия, медиатека, рассылки, вебхуки, RBAC-токены)

## Интерфейсы для ИИ-агентов

- **Publishing MCP:** `porf mcp-publish [HOME] [--role editor|reporter|factchecker|draft_agent]` (stdio) и `POST /mcp/publish` (HTTP JSON-RPC 2.0, 39 инструментов, RBAC + Epistemic Gatekeeper)
- **Public Reader MCP:** `POST /mcp/read` (5 read-only инструментов для внешних ИИ-агентов)
- **REST & OpenAPI:** `/api/v1/openapi.json`, `/api/v1/charter`, `/api/v1/claims`, `/api/v1/sources`, `/api/v1/articles`, `/api/v1/digests`
- **AI-индексы и фиды:** `/llms.txt`, `/llms-full.txt`, `/feed.xml`, `/feed.json`, `/sitemap.xml`, `/news-sitemap.xml`

## Быстрый старт

```bash
cargo build --release
./target/release/porf run      # запуск веб-сервера + планировщика (брифинги, синхронизация Пульса, бэкапы)
./target/release/porf eval     # прогон встроенного scorecard (6 проверок)
```

## Документация

- [docs/voice.md](docs/voice.md) — голос и редакционные стандарты
- [docs/examples.md](docs/examples.md) — эталонные примеры стиля
- [docs/hosting.md](docs/hosting.md) — деплой, TLS, systemd/launchd и резервные копии
