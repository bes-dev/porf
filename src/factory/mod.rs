//! Движок тёмных фабрик PORF:
//! - `ir`: иерархический детерминированный конечный автомат.
//! - `guard`: скалярные guard-выражения (`config.*`/`data.*`/`retries.*`).
//! - `check`: статический анализатор достижимости, циклов и шины скаляров.
//! - `runtime`: возобновляемый SQLite-исполнитель с потоком событий.
//! - `acp`: клиент ACP v1 (JSON-RPC 2.0 по stdio) с поддержкой MCP-серверов.
//! - `router`: маршрутизатор ролей по двум драйверам — ACP и OpenAI-совместимый HTTP.

pub mod acp;
pub mod check;
pub mod guard;
pub mod ir;
pub mod router;
pub mod runtime;
