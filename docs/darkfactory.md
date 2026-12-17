# PORF DarkFactory · Универсальный движок на Rust

Внутри `src/factory/` реализован универсальный, доменно-независимый движок построения агентных «тёмных фабрик» на Rust, вдохновлённый [Reasoning Compiler (`reharness`)](https://bes-dev.com/posts/reasoning-compiler/) и ACP-рантаймом `rehive`.

## Архитектурные принципы (`src/factory/`)

1. **Иерархический детерминированный Moore-action RTC-трансдьюсер (`ir.rs`)**:
   - Поток управления живёт в графе и скалярных guard-выражениях; модели отвечают только за суждение в листовых узлах `Agent`.
   - Поддерживаются узлы `Code`, `Agent`, `Switch`, `Check`, `Parallel` (fork/join с изолированными шинами и каталогами), `Loop` (обязательный `max_iters >= 1`, бесконечные циклы запрещены конструкцией) и `Final`.
2. **Неполный по Тьюрингу язык guard-выражений (`guard.rs`)**:
   - Только скаляры `config.*`, `data.*`, `retries.*`, арифметика, сравнения и булева логика. Вызовы функций, мутации и обращение к ФС запрещены грамматикой.
3. **Полиэдральный instance-wise dataflow (`ir.rs`)**:
   - Проводка артефактов выводится из топологии графа без ручного описания путей: `work/<run_id>/<stage>/<i0>/<i1>/...`.
   - Производитель `P` виден читателю `N` как коллекция (`dirs`) тогда и только тогда, когда цепочка объемлющих композитов `P` длиннее общего префикса `(P, N)`; иначе — как единственный актуальный экземпляр (`dir`).
4. **Статический анализатор (`check.rs`)**:
   - До траты первого токена проверяет достижимость, наличие финалов, `max_iters >= 1`, объявленность всех `config.*` в `inputs` и согласованность `data.*` записей/чтений.
5. **Возобновляемый RTC-рантайм в SQLite + живой EventHub (`runtime.rs`)**:
   - Каждый завершённый шаг сохраняется в `factory_runs` и `factory_steps`; при обрыве запуск возобновляется с точного завершённого состояния.
   - События транслируются в `/events` в реальном времени на страницу `/desk`.
6. **ACP v1 + Role Router (`acp.rs`, `router.rs`)**:
   - Тёплые сессии по stdio JSON-RPC 2.0 (`elmee --acp --no-session` и любой другой ACP v1 агент) с автоматическим подключением MCP-сервера `porf mcp <work_dir>`.
   - Маршрутизация ролей (`reporter`, `writer`, `factchecker`, `editor`, `fast`), локальный OpenAI-compatible (LM Studio / MLX / Ollama), автоматический cooldown при `usage_limit_reached` и переключение на fallback без выжигания дневного лимита.

## Скомпилированный граф редакции (`src/newsroom.rs`)

```
ingest (Code) -> field_report (ACP Agent + MCP tools) -> verify_vault (Code)
  -> viable_check (Kill Switch) -> beat_sheet (Editor) -> draft (Writer + Хакер few-shot)
  -> qa_loop (max 2 iters: Rust Anti-Slop/Quote Linter -> Cross-Model Factchecker -> Surgical Fix)
  -> final_route -> polish (Headline & Lead written LAST) -> publish (SQLite + FTS5 + Memory)
```

Проверить граф статически и посмотреть историю прогонов:

```sh
./target/release/porf factory
./target/release/porf research "Как устроен ACP v1 в кодинг-агентах"
./target/release/porf epub
```
