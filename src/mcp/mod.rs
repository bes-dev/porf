//! Встроенные MCP (Model Context Protocol, JSON-RPC 2.0) и ACP v1 серверы PORF:
//! - `vault`: Source Vault MCP для агентов-репортёров (`porf mcp <dir>`)
//! - `publish`: Headless AI-CMS Publishing MCP (`porf mcp-publish` + `POST /mcp/publish`, 23 инструмента)
//! - `acp`: Publisher ACP v1 агент (`porf acp`) поверх Publishing MCP

mod acp;
mod publish;
mod vault;

pub use acp::*;
pub use publish::*;
pub use vault::serve_stdio;
pub(crate) use vault::{dispatch_tool, tool_definitions};
