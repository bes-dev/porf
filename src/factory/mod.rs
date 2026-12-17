#![allow(dead_code)]
//! Universal Rust DarkFactory Engine.
//!
//! Inspired by `reharness` (Reasoning Compiler) and `rehive` (ACP v1 swarm runtime):
//! - `ir`: Hierarchical deterministic Moore-action RTC finite-state machine & polyhedral dataflow.
//! - `guard`: Non-Turing-complete scalar guard expression language (`config.*`/`data.*`/`retries.*`).
//! - `check`: Static reachability, loop-bound, and scalar-bus analyzer.
//! - `runtime`: Resumable SQLite-backed executor with live event hub.
//! - `acp`: Agent Client Protocol (ACP v1) JSON-RPC 2.0 stdio client with MCP server support.
//! - `router`: Multi-provider role router (ACP, local OpenAI-compatible, Codex OAuth, Elmee CLI)
//!   with automatic rate-limit cooldown and fallback chains.

pub mod acp;
pub mod check;
pub mod guard;
pub mod ir;
pub mod router;
pub mod runtime;
