//! Встроенные MCP (Model Context Protocol, JSON-RPC 2.0) серверы PORF:
//! - `vault`: Source Vault MCP для агентов-репортёров (`porf mcp <dir>`)
//! - `pulse`: read-only Pulse MCP (`porf mcp-pulse`)
//! - `publish`: Headless AI-CMS Publishing MCP (`porf mcp-publish` + `POST /mcp/publish`)

mod publish;
mod pulse;
mod vault;

pub use publish::*;
pub use pulse::*;
pub use vault::serve_stdio;
pub(crate) use vault::{dispatch_tool, tool_definitions};
