# PORF DarkFactory · Универсальный движок на Rust

Внутри `src/factory/` реализован универсальный, доменно-независимый движок построения агентных «тёмных фабрик» на Rust, вдохновлённый [Reasoning Compiler (`reharness`)](https://bes-dev.com/posts/reasoning-compiler/) и ACP-рантаймом `rehive`.

## Архитектурные принципы (`src/factory/`)

1. **Иерархический детерминированный Moore-action RTC-трансдьюсер (`ir.rs`)**:
   - Поток управления живёт в графе и скалярных guard-выражениях; модели отвечают только за суждение в листовых узлах `Agent`.
   - Поддерживаются узлы `Code`, `Agent`, `Switch`, `Check`, `Loop` (обязательный `max_iters >= 1`, возобновление с точной итерации), `WaitHuman` (HITL-пауза до утверждения редактором в `/runs/{id}`) и `Final`.
2. **Неполный по Тьюрингу язык guard-выражений (`guard.rs`)**:
   - Только скаляры `config.*`, `data.*`, `retries.*`, арифметика, сравнения и булева логика. Вызовы функций, мутации и обращение к ФС запрещены грамматикой.
3. **Топологическое хранение артефактов (`ir.rs`, `runtime.rs`)**:
   - Артефакты каждого шага и итерации раскладываются по каталогам `var/factory/<run_id>/<stage>/<iter>/...`.
4. **Статический анализатор (`check.rs`)**:
   - До траты первого токена проверяет достижимость, наличие финалов, `max_iters >= 1`, объявленность всех `config.*` в `inputs` и согласованность `data.*` записей/чтений.
5. **Возобновляемый RTC-рантайм в SQLite + SSE EventHub + Инспектор (`/runs/{id}`)**:
   - Каждый шаг, дочерняя связь (`parent_run_id`), входные/выходные токены и чекпоинты циклов сохраняются в `factory_runs` и `factory_steps`.
   - События транслируются в реальном времени по SSE (`/stream/events`), а `/runs/{id}` показывает SVG-граф, дерево дочерних прогонов, артефакты и кнопки «Остановить», «Продолжить» и «Утвердить и продолжить».
   - При перезапуске сервера незавершённые `running`-прогоны автоматически переводятся в `interrupted`.
6. **ACP v1 + OpenAI Tool Calling (`acp.rs`, `router.rs`)**:
   - **`acp`**: JSON-RPC 2.0 по stdio с подключением MCP-сервера `porf mcp <work_dir>` и захватом `stderr` агента в ring-buffer для диагностики.
   - **`openai`**: OpenAI-совместимый HTTP API (LM Studio, MLX, Ollama, vLLM, облака) с переиспользуемым пулом соединений и нативным циклом function-calling к инструментам Source Vault.
   - Учёт стоимости в USD через `input_cost_per_mtok` / `output_cost_per_mtok` и телеметрия качества ОТК на `/journal`.

## Скомпилированный граф редакции (`src/newsroom.rs`)

```
ingest (Code) -> field_report (ACP+MCP / OpenAI Tool-Calling Agent) -> verify_vault (Code)
  -> viable_check (Kill Switch) -> beat_sheet (Editor) -> draft (Writer + few-shot + SVG charts)
  -> qa_loop (max 4 iters: Configurable Rust Linter -> Fail-Closed Factchecker -> Surgical Fix)
  -> final_route -> polish (Headline & Lead written LAST)
  -> approval_check -> [human_review (WaitHuman if require_approval=true)]
  -> publish (SQLite + FTS5 + Memory) -> done
```

Этот граф — единственный автор статей в PORF. Сюжет, не прошедший `viable_check` или `qa_loop`, завершается в состоянии `rejected` и в номер не попадает.

```sh
./target/release/porf research "Ключевой сдвиг недели"
./target/release/porf retry <run_id>
```
