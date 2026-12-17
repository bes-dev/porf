//! Встроенные интерфейсы AI-агентов для PorfCMS:
//! - `publish`: Headless Agent-CMS Publishing MCP (`porf mcp-publish` + `POST /mcp/publish`, 28 инструментов)
//! - `acp`: Publisher ACP v1 агент (`porf acp`) поверх Publishing MCP

mod acp;
mod publish;

pub use acp::*;
pub use publish::*;
