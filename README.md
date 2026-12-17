# PorfCMS (`porf`)

**PorfCMS** — чистая, self-hosted **Agent-Native Publishing Platform** на Rust (zero-LLM coupling, 11 крейтов без внешних git-зависимостей, без Node и Python).

В архитектуре экосистемы каждый контур живёт своей жизнью и общается через строгие контракты:
- **[Seismograph](https://github.com/bes-dev/seismograph)** (`seismo`) — автономный 24/7 радар сигналов и аномалий интернета; пишет в свою зону PorfCMS (`role: seismograph` → `POST /api/seismograph/signal` и `POST /api/v1/breaking`).
- **[Millwright](https://github.com/bes-dev/millwright)** (`mill`) — автономный движок фабрик и оркестратор AI-агентов (запускается по расписанию, сигналам Seismograph или исходящим вебхукам PorfCMS); управляет контентом через 27-инструментный Publishing MCP / REST `/api/v1/*`.
- **PorfCMS** (`porf`) — нейтральная, сверхбыстрая CMS (SQLite WAL pool + FTS5 + Axum + pure-Rust OG PNG + EPUB3 + Email/Telegram), которой на равных управляют люди (`/desk`) и внешние AI-агенты (`MCP`, `ACP v1`, `REST /api/v1/*`).

```text
  [Seismograph 24/7] ──(Bearer role=seismograph)──▶ POST /api/seismograph/signal + /api/v1/breaking
          │                                                       │
     (Orders/Alerts)                                        [ PorfCMS ]
          ▼                                                       │  ▲
  [Millwright / Agents] ◀──(HMAC-SHA256 Webhooks)─────────────────┘  │
          └──────────────(27-tool MCP / REST / ACP v1, RBAC)─────────┘
```

[Эксплуатация и серверный деплой (Docker / Caddy / systemd)](deploy/DEPLOY.md) · [Хостинг и бэкапы](docs/hosting.md) · [Пульс и сигналы](docs/pulse.md) · [Голос редакции](docs/porfiry.md) · [Эталоны стиля](docs/xakep_examples.md)

## Возможности PorfCMS v0.2.0

### 1. Agent-Native Publishing Layer
- **27-инструментный Publishing MCP** (`porf mcp-publish` по stdio и `POST /mcp/publish` по JSON-RPC 2.0): контекст редакции (`porf_editorial_context` со стайлгайдом, правилами рубрик, уроками стиля и сюжетными линиями), идемпотентное создание черновиков (`idempotency_key`), оптимистичные блокировки (`expected_version` → `409 Conflict`), хирургическая правка блоков (`replace|insert|append|delete`), Quality Gate анти-слоп линтер как сервис (`porf_lint_draft`), таксономия (теги/серии/авторы), витрина главной и плашка срочных новостей, медиатека, статические страницы, редиректы, ответы на заметки читателей (`porf_list_notes` / `porf_reply_note`), кросспостинг (`porf_crosspost`), аналитика и управление вебхуками.
- **Publisher ACP v1** (`porf acp`) — стандартный Agent Client Protocol v1 over stdio поверх Publishing MCP.
- **Зеркальный REST JSON API (`/api/v1/*`) + OpenAPI 3.1** (`/api/v1/openapi.json`): `/api/v1/context`, `/api/v1/search`, `/api/v1/analytics`, `/api/v1/articles`, `/api/v1/articles/{id}`, `/api/v1/articles/{id}/blocks`, `/api/v1/lint`, `/api/v1/breaking`, `/api/v1/webhooks`.
- **AI-Readable Web Surface**: `/llms.txt`, `/llms-full.txt`, чистый Markdown с YAML frontmatter и первоисточниками по `/a/{slug}.md` (и content negotiation `Accept: text/markdown`).
- **Исходящие HMAC-SHA256 Webhooks (`/desk/webhooks`)**: подписанные заголовком `X-Porf-Signature: sha256=...` и `X-Porf-Event` события `article.created`, `article.updated`, `article.status_changed`, `article.published`, `article.commented`, `signal.received`, `signal.liked`, `investigation.requested`, `edition.requested`.

### 2. Multi-Producer RBAC и аудит (`/desk/access`)
Каждый человек, агент или внешний сервис получает собственный scoped Bearer-токен (в БД хранится только SHA-256) с жёсткой изоляцией прав:
- `admin` — полный доступ, выпуск/отзыв токенов, `magazine.toml`.
- `editor` — контент, очередь утверждения, витрина главной, таксономия, медиа, рассылки.
- `reviewer` — чтение и утверждение материалов (`/desk/approve/{id}`, заметки).
- `api_agent` — полный доступ к Publishing MCP (`/mcp/publish`) и REST `/api/v1/*`.
- `draft_agent` — **строгий барьер публикации**: может создавать и редактировать только `draft` и `review`, физически заблокирован (`403 Forbidden` / JSON-RPC `-32003`) от прямой публикации, отложенной публикации, витрины главной и кросспостинга.
- `seismograph` — выделенная зона приёма сигналов (`POST /api/seismograph/signal`) и обновления плашки срочных новостей (`POST /api/v1/breaking`).

### 3. Взрослое издание для читателей
- **Главная витрина (`/`) и конструктор (`/desk/frontpage`)**: настраиваемая сетка (Lead + Top picks + Breaking banner + Пиннинг), страницы тегов (`/tags`, `/tag/{slug}`), серий (`/series/{slug}`), авторов (`/authors`, `/author/{slug}`), статических страниц (`/p/{slug}`) и выпусков (`/archive`, `/issue/{n}`, EPUB3 `/issue/{n}/epub`).
- **Центр управления (`/desk`)**: очередь утверждения (`review` / `draft` / `scheduled`) с публикацией в 1 клик, кнопка заказа материала/выпуска внешним фабрикам через webhook, журнал аудита действий людей и агентов, живой SSE-поток событий (`/stream/events`), приватная аналитика читаемости без кук и трекеров.
- **Пульс (`/pulse`)**: витрина сигналов Seismograph и оперативной ленты с фильтрами, закладками и сердечком ♥ (отправляет webhook `signal.liked` внешним агентам).
- **SEO, фиды и доставка**: FTS5 BM25-поиск (`/search`), RSS (`/feed.xml`, `/feed/{section}`), JSON Feed 1.1 (`/feed.json`), OPML (`/opml.xml`), `sitemap.xml`, **Google News Sitemap** (`/news-sitemap.xml`), JSON-LD `NewsArticle`, авто-301 редиректы при смене слага, pure-Rust **1200×630 OG PNG** (`/og/{id}.png`), Email Double Opt-In + RFC 8058 `List-Unsubscribe-Post` (Resend / Postmark / Webhook, отправка выпуска в 1 клик из `/desk/newsletters`) и Telegram-бот.

## Быстрый старт

```sh
cargo build --release --locked
./target/release/porf --dir ./my-media init ai
./target/release/porf --dir ./my-media run
```

Глобальный флаг `--dir PATH` (`-C PATH`) позволяет запускать сколько угодно независимых изданий из одного бинарного файла.

## Команды CLI

| Команда | Результат |
| --- | --- |
| `porf [--dir PATH] init [PRESET]` | Создать стартовое издание (`general`, `ai`, `finance`, `biotech`, `geopolitics`) |
| `porf serve` / `porf run` | Запустить веб-сервер (`run` дополнительно включает планировщик CMS: Seismograph sync, отложенные публикации, бэкапы) |
| `porf mcp-publish [DIR]` | Запустить 27-инструментный Publishing MCP сервер over stdio |
| `porf acp [DIR]` | Запустить Publisher ACP v1 агент over stdio |
| `porf eval [--json]` | Проверить инварианты PorfCMS (WAL-пул, golden-линтер, OG PNG, RBAC-барьер `draft_agent`, 27 MCP-инструментов, аудит архива) |
| `porf audit` | Проверить структурную целостность всех опубликованных выпусков |
| `porf pulse` | Разово синхронизировать сигналы из внешнего [Seismograph](https://github.com/bes-dev/seismograph) |
| `porf backup` | Создать проверенную копию SQLite (`PRAGMA quick_check`) + выгрузка в S3/R2 (`[backup_s3]`) |
| `porf tick` / `porf pause` / `porf resume` | Разовый шаг и пауза планировщика CMS |
| `porf export` | Автономный экспорт свежего выпуска в HTML и JSON |

## Разработка и гигиена сборок

```sh
make check   # cargo fmt + node --check + clippy --all-targets -- -D warnings
make test    # юнит-тесты + интеграционные E2E-тесты (RBAC, MCP, REST, Webhooks, ACP)
make eval    # PorfCMS Eval Scorecard (6/6 checks)
make install # релизная сборка и перезапуск macOS launchd-службы + очистка target/
make prune   # быстрая очистка устаревших артефактов porf без пересборки зависимостей
```
