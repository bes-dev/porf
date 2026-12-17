# PORF

**Personal Observatory for Research & Features** — self-hosted движок AI-генеративных онлайн-СМИ и взрослая AI-CMS на Rust. В одном компактном исполняемом файле живут редакционный цех на базе [**Millwright**](https://github.com/bes-dev/millwright) (`millwright-core` + `millwright-drivers`, Kam–Ullman статический верификатор, Model Stylesheets, ACP v1 / OpenAI), тонкий шлюз входящих сигналов от внешнего монитора [**Seismograph**](https://github.com/bes-dev/seismograph) (`POST /api/seismograph/signal` + опциональный pull по `pulse.seismograph_url`), планировщик, SQLite (пул WAL-соединений + FTS5), PNG-генератор OpenGraph-карточек и модульное веб-приложение. Node и Python для запуска не нужны.

[Эксплуатация и серверный деплой (Docker / Caddy / systemd)](deploy/DEPLOY.md) · [Хостинг и бэкапы](docs/hosting.md) · [Пульс, сюжеты и сигналы](docs/pulse.md) · [Движок DarkFactory и ACP](docs/darkfactory.md)

[Голос редакции](docs/porfiry.md) · [Эталонные примеры стиля](docs/xakep_examples.md)

## Как читать

[Главная](http://127.0.0.1:47853/) объединяет обложку свежего номера, колонку редактора, новые эссе и живую ленту Пульса с кластеризацией сюжетов, Blindspot-индикаторами и сигналами. Каждый [выпуск](http://127.0.0.1:47853/archive) доступен отдельно с письмом редактора и выгрузкой в EPUB3 (`/issue/{n}/epub`, включая цитаты и SVG-диаграммы).

Поиск (`/search`) использует FTS5 BM25-ранжирование со сниппетами и охватывает статьи, рубрики, колонки, эссеистов, переводы и ленту Пульса. На странице [Полка](/saved) доступен экспорт заметок и цитат в Markdown (`/saved/notes.md`). Для подписчиков и соцсетей работают:
- полнотекстовый RSS (`/feed.xml` и `/feed/{section}.xml`), JSON Feed 1.1 (`/feed.json`), OPML (`/opml.xml` + импорт);
- SEO-разметка (`OpenGraph`, `JSON-LD NewsArticle` с `image`/`dateModified`/`publisher.logo`, ЧПУ-слаги `/a/{slug}` с автоматическими 301-редиректами, `/sitemap.xml`, **Google News Sitemap** `/news-sitemap.xml` за 48ч, `/robots.txt`, `/manifest.webmanifest`);
- полноценная AI-CMS 2.1: статусы публикаций (`draft` / `review` / `scheduled` / `published` / `archived`), подписанные ссылки предпросмотра (`/preview/{id}/{sig}`), история ревизий с построчным **визуальным diff** и откатом, теги (`/tags`, `/tag/{slug}`), серии/спецпроекты (`/series/{slug}`), профили авторов (`/authors`, `/author/{slug}` с `JSON-LD Person`), автоматический блок «Читайте также», курируемая главная с **Breaking Banner** и закреплёнными материалами (`/desk/frontpage`), встроенная **Медиатека** (`/desk/media` → `/media/{id}`, CLS-safe `width`/`height` + `loading="lazy"` + вставка прямо в редактор с live-предпросмотром), редактируемые статические страницы (`/p/about`, `/p/editorial-policy`, `/desk/pages`), движок 301/302-редиректов (`/desk/redirects`), ролевые API-токены (**RBAC**: `admin` / `editor` / `reviewer` / `api_agent` / `seismograph`) с журналом аудита (`/desk/access`), сегменты рассылок с предпросмотром дайджеста (`/desk/newsletters`) и идемпотентный кросспостинг в Telegram/Webhook с UTM-метками;
- встроенный pure-Rust генератор **1200×630 PNG-карточек** для Telegram/X/LinkedIn (`/og/{id}.png` и `/og/site.png`) с LRU-кэшем, `ETag` и кэшированием;
- подписки с Double Opt-In, безопасной `POST`-отпиской (RFC 8058 `List-Unsubscribe-Post`) и идемпотентным журналом доставки (`[email]` — Resend / Postmark / Webhook, `/subscribe`, `/subscribe/confirm/{token}`, `/unsubscribe/{token}`).

## Редакционная линия

[Записная книжка](http://127.0.0.1:47853/notebook) объединяет еженедельные авторские колонки, вопрос к следующему номеру, рекомендации эссеистов и тематические маршруты. Список `topics` в `magazine.toml` задаёт для каждого направления вопрос, запрос к научному каталогу и ключевые слова. В дополнение к постоянным рубрикам в номер попадает тема с наименьшим числом предыдущих публикаций.

В каждом номере постоянные рубрики идут в порядке из `sections`. Жанр, подсказки планёрке, целевой объём (`words`), свежесть (`fresh_days`) и минимум разных первоисточников (`min_sources`) задаются в `[section_rules."Рубрика"]`. Правила анти-слоп линтера настраиваются в `[lint]`.

[Памятка голоса](docs/porfiry.md) и [эталонные few-shot примеры](docs/xakep_examples.md) читаются с диска (или встраиваются как резерв) и редактируются прямо на вкладке «Стиль и редакция» в Кабинете. Любую опубликованную статью можно отредактировать в [Редакторе статей](/desk/edit/{id}) с атомарной переиндексацией поиска, прозрачным журналом исправлений (`corrections`) или снятием с публикации.

### Самостоятельный выбор редакции

При `editorial_initiative = true` редакция проводит планёрку (20 вопросов по четырём группам: 8 постоянных интересов, 5 трендов недели, 4 личной инициативы, 3 неожиданных открытия) даже при пустой очереди лайков. Из личной инициативы и неожиданных открытий в номер идут по одному самостоятельному очерку, для каждого проверяется опора минимум на два разных источника.

Ленты `discovery_feeds` дают материалы из других дисциплин для планёрки и не попадают в оперативную ленту. Выбор фиксируется на день сборки.

## Первый запуск и старт своего СМИ

Создать новое СМИ на произвольную тему можно одной командой (`general`, `ai`, `finance`, `biotech`, `geopolitics`):

```sh
cargo build --release --locked
./target/release/porf --dir ./my-media init finance
./target/release/porf --dir ./my-media check
./target/release/porf --dir ./my-media run
```

Глобальный флаг `--dir PATH` (или `-C PATH`) позволяет запускать сколько угодно независимых изданий из одного бинарного файла. Для серверного деплоя с автоматическим HTTPS, zstd/gzip и внешними бэкапами S3/R2 см. [deploy/DEPLOY.md](deploy/DEPLOY.md) (`Dockerfile`, `docker-compose.yml`, `Caddyfile`, `porf.service`).

Модели настраиваются в разделе `[roles]` файла `magazine.toml` — поддерживаются два драйвера, повторы с backoff (`retries`, `backoff_ms`), резервные бэкенды (`fallback`), `json_mode` и автопочинка битого JSON:
- **`acp`** — любой ACP v1 агент по stdio с подключением MCP-сервера Source Vault и захватом `stderr` (например `agy acp`, Claude Code / Codex через ACP-адаптеры). Поиск в вебе остаётся на стороне агента, а первоисточники фиксируются через `porf_fetch_source`.
- **`openai`** — любой OpenAI-совместимый HTTP API (`/v1/chat/completions`: LM Studio, MLX, Ollama, vLLM, облачные API) с нативным циклом tool calling к Source Vault. Локальные адреса (`127.0.0.1` / `localhost` без `api_key_env`) не расходуют дневной лимит `daily_calls`.

## Центр управления и мониторинг

- **[Центр управления (`/desk`)](http://127.0.0.1:47853/desk)** — единая панель в стиле Mission Control: индикаторы состояния, квоты моделей, здоровья Пульса и качества ОТК; лента конвейеров и расследований с фильтрами и быстрыми действиями; живой поток событий по SSE (`/stream/events`); запуск всех служб в один клик; вкладки «Источники и модели» (включая приватную аналитику читаемости за 7 дней без кук и трекеров), «Стиль и редакция» и «Конфигурация».
- **[Инспектор прогона (`/runs/{id}`)](http://127.0.0.1:47853/desk)** — визуальный степпер этапов, HITL-утверждение (`WaitHuman`), дерево дочерних статей выпуска, хронология шагов с длительностью, числом попыток и SHA-256 хешами артефактов, а также кнопка **«↻ С этапа»** (time-travel replay с сохранением собранного досье).
- **[Сырые логи (`/journal`)](http://127.0.0.1:47853/journal)** — поток событий в реальном времени с фильтрами и просмотром полных промптов/ответов моделей.

## Команды

| Команда | Результат |
| --- | --- |
| `porf [--dir PATH] init [PRESET]` | Создать стартовое издание (`general`, `ai`, `finance`, `biotech`, `geopolitics`) |
| `porf check` | Проверить настроенную модель коротким JSON-запросом |
| `porf eval [--json] [--live "Тема"]` | Прогнать eval-контур (графы, golden-линтер, Source Vault, OG PNG, аудит архива, опциональный live LLM-бенчмарк без публикации) |
| `porf scout` | Загрузить RSS/Atom (с ETag/304), страницы и аннотации OpenAlex |
| `porf search "query"` | Пополнить библиотеку научными работами по запросу |
| `porf issue` | Собрать номер за сегодня или продолжить прерванную сборку |
| `porf research "Тема"` | Запустить граф расследования и опубликовать разбор в последний выпуск |
| `porf retry RUN_ID` | Продолжить прерванное или утверждённое расследование с места остановки |
| `porf replay RUN_ID STATE` | Перезапустить прогон с выбранного этапа (`draft`, `qa_loop`, `polish` и др.), сохранив предыдущие артефакты |
| `porf fork SRC DST STATE` | Создать time-travel форк прогона `SRC` в `DST` начиная с этапа `STATE` (Millwright) |
| `porf diff RUN_A RUN_B` | Сравнить два прогона по SHA-256 хешам артефактов, длительности шагов, токенам и скалярам |
| `porf graph ID [dot\|mermaid]` | Экспортировать DAG-граф (`porf-newsroom`, `porf-edition`) в Mermaid или Graphviz DOT |
| `porf mcp-publish [DIR]` | Запустить Publishing MCP сервер (Headless AI-CMS — 14 инструментов, также доступен на `POST /mcp/publish`) для внешнего оркестратора [Millwright](https://github.com/bes-dev/millwright) (`packs/porf-editorial`) |
| `porf proof` / `porf audit` / `porf export` | Перевычитка обложки, аудит цитат и автономный HTML/JSON экспорт |
| `porf run` / `porf serve` | Сайт с планировщиком (`run`) или без (`serve`) |
| `porf pause` / `porf resume` / `porf tick` | Управление планировщиком |
| `porf pulse` | Синхронизировать входящие сигналы из внешнего [Seismograph](https://github.com/bes-dev/seismograph) (`pulse.seismograph_url`) |
| `porf essays` / `porf translate ID` / `porf column` | Эссеисты, переводы и еженедельная колонка |
| `porf backup` | Проверенная резервная копия SQLite (локально + выгрузка в S3/R2 при `[backup_s3]`) |

### Издание как профиль

Раздел `[publication]` в `magazine.toml` задаёт имя, расшифровку, персону редактора, читателя, стилевой ориентир, редакционное правило и файлы голоса. Весь `magazine.toml` — единственный источник настроек; его можно редактировать на вкладке «Конфигурация» в [Кабинете](http://127.0.0.1:47853/desk#config) с проверкой схемы и резервной копией в `var/backups`.

Язык текстов задаётся параметром `language`, язык интерфейса — `lang`. Для `lang = "en"` встроен полный английский словарь (`web/i18n/en.toml`), покрывающий страницы, Кабинет, журнал, скрипты, EPUB и сообщения Telegram. Свои подписи поверх словаря задаёт `[publication.labels]`.

### Движок Dark Factory 3.0

Все ключевые процессы идут как статически проверяемые версионируемые графы Dark Factory с сохранением состояния в SQLite, контрактами артефактов (`NodePolicy`), нативным `Parallel` fan-out, мгновенной отменой (`CancelSignal`) и time-travel replay:
- **Статья (`porf-newsroom@v2`)** — единственный конвейер написания статей (для номера, очерков инициативы, разбора по лайкам и ручных спецразборов): загрузка/добор источников в Source Vault → полевое расследование (`reporter` с MCP) → проверка дословности цитат и Kill Switch → Beat Sheet (`editor`) → черновик (`writer`) → цикл ОТК (Rust-линтер + кросс-модельный `factchecker` + точечная правка) → заголовок и лид (`polish`) → опциональное утверждение редактором (`WaitHuman`) → публикация.
- **Выпуск (`porf-edition@v2`)** — полный цикл номера (`gather → ideas → plan → write → extras → cover → publish → done`) с graceful degradation при частичных сбоях и автоматической email/Telegram-доставкой.

### Интеграция с Seismograph (сигналы и заявки)

Мониторинг источников, кросс-доменная кластеризация, Z-score/EWMA аномалии, NER и Blindspot-анализ полностью вынесены в отдельный сервис [**Seismograph**](https://github.com/bes-dev/seismograph). PORF принимает сигналы по push-webhook (`POST /api/seismograph/signal`) и/или подтягивает их по pull (`pulse.seismograph_url`), показывает их на `/pulse` с кнопкой мгновенного запуска расследования в Millwright (`⚡`), а отмеченные сердечком ♥ материалы превращает в рубрику «По вашим лайкам». Машинный JSON доступен на `/api/pulse`.

## Доступ, безопасность и эксплуатация

- По умолчанию сервер слушает `127.0.0.1:47853` с жёсткой проверкой `Host` и `Origin`.
- Для публикации в интернете задайте `server.bind`, `server.token`, `server.public_url` и `server.public = true`:
  - **Строгая изоляция публичного и приватного режимов:** анонимные читатели видят только опубликованные материалы (личные заметки, полка `/saved`, сторонние эссе `/essays` и админские действия полностью скрыты и никогда не попадают в публичный кэш).
  - **Сессии и защита от RCE:** веб-вход выдаёт подписанную HMAC-SHA256 cookie `porf_sess` с ограниченным сроком действия (7 дней) и `/logout`; при `public = true` автоматически включается `server.lock_exec_config`, блокирующий изменение OS-команд в `magazine.toml` через веб-интерфейс; резервные копии `magazine.toml` в `var/backups/` очищаются от токенов.
  - **HTTP-защита и наблюдаемость:** per-IP rate-limiting (по `X-Real-IP` / правому hop `X-Forwarded-For`), security-заголовки (`CSP`, `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`), `ETag`/`304 Not Modified`, неавторизованный liveness-эндпоинт `/healthz` и Prometheus/OpenMetrics `/metrics`.
  - **Высокая отзывчивость SQLite + Tokio:** нормализованная таблица `articles` для O(1)-поиска статей, буферизация просмотров в памяти, фоновый неблокирующий поток записи журнала (`porf-journal`), вынос тяжёлых чтений в `spawn_blocking` и корректное завершение активных прогонов по `SIGTERM`.
- Все внешние HTTP-загрузки проходят SSRF-валидацию с IP-пиннингом (защита от DNS rebinding, запрещены private/loopback/link-local/CGNAT/NAT64 диапазоны), а ACP-сессии фильтруют запросы разрешений и имеют таймауты на рукопожатие.
- Бюджет моделей контролируется как по реальному числу HTTP-запросов (`daily_calls`), так и по жёсткому денежному потолку (`daily_budget_usd`).
- Резервные копии проверяются `PRAGMA quick_check` и при настройке `[backup_s3]` автоматически выгружаются в AWS S3 / Cloudflare R2 / MinIO по AWS SigV4.

## Разработка и гигиена сборок

Профили в `Cargo.toml` настроены без раздувания каталога `target/` (`debug = "line-tables-only"`, `split-debuginfo = "off"`, `debug = 0` для зависимостей, `strip = "symbols"` + `lto = "thin"` для релиза), а `deploy/macos.sh install` и `Makefile` автоматически подчищают устаревшие хешированные артефакты `porf`, сохраняя кэш внешних крейтов:

```sh
make check   # cargo fmt + node --check + clippy -D warnings
make test    # все юнит- и интеграционные тесты + очистка временных бинарников porf
make eval    # встроенный eval-контур качества
make install # релизная сборка (macOS launchd) с очисткой релизных хвостов
make prune   # быстрая очистка устаревших артефактов porf без пересборки зависимостей
```
