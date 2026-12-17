//! Тонкий адаптер PORF поверх универсального движка `millwright-core` + `millwright-drivers`.
//!
//! - `ir`, `guard`, `check`: реэкспорт ядра Millwright (Moore-Action RTC, Kam–Ullman MUST/MAY).
//! - `acp`: реэкспорт клиента ACP v1 из `millwright-drivers`.
//! - `runtime`: реэкспорт SQLite-рантайма Millwright + мост событий в `crate::journal`.
//! - `router`: адаптер `RolesConfig` PORF, квот `crate::ops`, MCP-инструментов и локализации.

pub use millwright_core::{check, guard, ir};
pub use millwright_drivers::acp;

pub mod router;
pub mod runtime;
