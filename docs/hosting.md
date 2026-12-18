# Развёртывание и эксплуатация PorfCMS

## Сборка и запуск

```bash
cargo build --release
mkdir -p var/bin && cp target/release/porf var/bin/porf
./var/bin/porf run
```

## Конфигурация (`magazine.toml`)

- `[publication]` — название, слоган, язык (`ru`/`en`), ссылки на `docs/voice.md` и `docs/examples.md`.
- `[domain]` — ниша, аудитория, `tracked_entities`, `out_of_scope`, `primary_sources`, пороги значимости и дефолты `auto_publish_signals` / `auto_publish_deep_dives`.
- `[server]` — адрес `bind` (по умолчанию `127.0.0.1:47853`), `public = true`, `token` (мастер-токен администратора; скоуп-токены для агентов создаются в `/desk/access`).
- `[pulse]` — `seismograph_url = "http://127.0.0.1:7520"` для синхронизации с радаром **Seismograph**.
- `[email]` — провайдер рассылки брифингов (`resend`, `postmark`, `webhook`) с Double Opt-In и RFC 8058 отпиской.

## Планировщик (`porf run`)

Фоновый цикл выполняет только zero-LLM задачи CMS:
1. Синхронизация сигналов и ленты из **Seismograph** (`Пульс`).
2. Публикация отложенных материалов (`Отложенные`).
3. Сборка утреннего (08:00) и недельного брифингов (`Брифинг`) из уже опубликованных сюжетов.
4. Ежедневная горячая копия SQLite (`var/backups/`) + опциональная выгрузка в S3/R2 и ротация старых записей `wire` (>30 дней).

## Сервисы macOS (`launchd`)

Рекомендуемая триада локальных служб:
- `local.porf.newsroom` — `porf run` на `:47853`
- `local.millwright.editorial` — `mill serve --bind 127.0.0.1:7420 --pack packs/porf-editorial` (с `PATH`, содержащим `agy`, и `MILLWRIGHT_PORF_ROOT`)
- `local.seismograph.radar` — `seismo serve --bind 127.0.0.1:7520`

## Проверка здоровья и обслуживание

- `GET /healthz` — быстрый liveness-check (`ok`)
- `GET /metrics` — метрики Prometheus
- `porf eval` — встроенная проверка БД, линтера, OpenGraph PNG, RBAC и Publishing MCP
- `make prune` — очистка инкрементального кэша сборки в `target/`
