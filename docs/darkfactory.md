# PORF DarkFactory · Универсальный движок на Rust

Внутри `src/factory/` реализован универсальный, доменно-независимый движок построения агентных «тёмных фабрик» на Rust, вдохновлённый [Reasoning Compiler (`reharness`)](https://bes-dev.com/posts/reasoning-compiler/) и ACP-рантаймом `rehive`.

## Архитектурные принципы (`src/factory/`)

1. **Иерархический детерминированный Moore-action RTC-трансдьюсер (`ir.rs`)**:
   - Поток управления живёт в графе и скалярных guard-выражениях; модели отвечают только за суждение в листовых узлах `Agent`.
   - Поддерживаются узлы `Code`, `Agent`, `Switch`, `Check`, `Loop` (обязательный `max_iters >= 1`, бесконечные циклы запрещены конструкцией) и `Final`.
2. **Неполный по Тьюрингу язык guard-выражений (`guard.rs`)**:
   - Только скаляры `config.*`, `data.*`, `retries.*`, арифметика, сравнения и булева логика. Вызовы функций, мутации и обращение к ФС запрещены грамматикой.
3. **Топологическое хранение артефактов (`ir.rs`, `runtime.rs`)**:
   - Артефакты каждого шага и итерации раскладываются по каталогам `work/<run_id>/<stage>/<iter>/...`.
4. **Статический анализатор (`check.rs`)**:
   - До траты первого токена проверяет достижимость, наличие финалов, `max_iters >= 1`, объявленность всех `config.*` в `inputs` и согласованность `data.*` записей/чтений.
5. **Возобновляемый RTC-рантайм в SQLite + живой EventHub (`runtime.rs`)**:
   - Каждый завершённый шаг сохраняется в `factory_runs` и `factory_steps`; при обрыве запуск возобновляется с точного незавершённого состояния.
   - События транслируются в `/events` в реальном времени и пишутся в журнал.
6. **ACP v1 + маршрутизатор ролей (`acp.rs`, `router.rs`)**:
   - Два драйвера: `acp` (JSON-RPC 2.0 по stdio с подключением MCP-сервера `porf mcp <work_dir>`) и `openai` (OpenAI-совместимый HTTP API для LM Studio, MLX, Ollama, vLLM и облачных провайдеров).
   - Маршрутизация ролей (`default`, `scout`, `reporter`, `writer`, `factchecker`, `editor`, `fast`) задаётся в `[roles]` файла `magazine.toml`.

## Скомпилированный граф редакции (`src/newsroom.rs`)

```
ingest (Code) -> field_report (ACP+MCP / Vault Agent) -> verify_vault (Code)
  -> viable_check (Kill Switch) -> beat_sheet (Editor) -> draft (Writer + few-shot)
  -> qa_loop (max 4 iters: Rust Anti-Slop/Quote Linter -> Cross-Model Factchecker -> Surgical Fix)
  -> final_route -> polish (Headline & Lead written LAST) -> publish (SQLite + FTS5 + Memory)
```

Этот граф — единственный автор статей в PORF: через него проходят материалы еженедельного номера, очерки редакционной инициативы, разбор по лайкам и ручные расследования. Сюжет, не прошедший `viable_check` или `qa_loop`, завершается в состоянии `rejected` и в номер не попадает.

```sh
./target/release/porf research "Как устроен ACP v1 в кодинг-агентах"
./target/release/porf retry <run_id>
```
