//! Universal DarkFactory Intermediate Representation (IR) & Polyhedral Instance-Wise Dataflow.
//!
//! Directly inspired by `reharness`:
//! - Hierarchical Deterministic Moore-Action Run-to-Completion (RTC) Transducer.
//! - Control flow lives in the graph + scalar guards; models only provide judgment at leaves.
//! - Dataflow wiring is derived from topology, never duplicated by hand:
//!   Producer `P` is visible to reader `N` as a `Collection` iff `P`'s enclosing composite chain
//!   is longer than the common prefix of `(P.chain, N.chain)`; otherwise as a `Single` instance.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InputDecl {
    pub name: String,
    #[serde(default)]
    pub required: bool,
    #[serde(default)]
    pub description: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwitchBranch {
    /// Scalar guard expression (`None` = unconditional fallback).
    pub guard: Option<String>,
    pub target: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StateKind {
    /// Deterministic Rust handler operating on artifacts & scalar bus.
    Code {
        handler: String,
        contract: String,
        next: String,
        #[serde(default)]
        writes: Vec<String>,
    },
    /// Stochastic LLM / ACP leaf node. Cannot write routing scalars directly.
    Agent {
        role: String,
        contract: String,
        #[serde(default)]
        tools: Vec<String>,
        #[serde(default)]
        max_steps: u32,
        next: String,
    },
    /// Ordered scalar-guard router: first true branch wins.
    Switch { branches: Vec<SwitchBranch> },
    /// Sugar over `Switch` for a single boolean guard.
    Check {
        expr: String,
        on_true: String,
        on_false: String,
    },
    /// Strictly bounded iteration (`max_iters >= 1` enforced by static analyzer).
    Loop {
        body_entry: String,
        max_iters: usize,
        /// Optional scalar guard evaluated after each body completion; if true, exit early.
        exit_guard: Option<String>,
        next: String,
    },
    /// Human-in-the-loop approval gate: pauses run in `waiting_human` until approved via UI/CLI.
    WaitHuman { prompt: String, next: String },
    /// Terminal state of either the whole graph or an inner `Loop`.
    Final { success: bool },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StateDef {
    pub name: String,
    #[serde(flatten)]
    pub kind: StateKind,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FactoryGraph {
    pub id: String,
    pub initial: String,
    #[serde(default)]
    pub inputs: Vec<InputDecl>,
    pub states: BTreeMap<String, StateDef>,
}

impl FactoryGraph {
    pub fn new(id: impl Into<String>, initial: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            initial: initial.into(),
            inputs: Vec::new(),
            states: BTreeMap::new(),
        }
    }

    pub fn input(
        mut self,
        name: impl Into<String>,
        required: bool,
        desc: impl Into<String>,
    ) -> Self {
        self.inputs.push(InputDecl {
            name: name.into(),
            required,
            description: desc.into(),
        });
        self
    }

    pub fn state(mut self, name: impl Into<String>, kind: StateKind) -> Self {
        let name = name.into();
        self.states.insert(name.clone(), StateDef { name, kind });
        self
    }

    pub fn get(&self, name: &str) -> Option<&StateDef> {
        self.states.get(name)
    }
}

/// Instance vector: one index per enclosing `Loop` iteration.
pub type InstanceVec = Vec<usize>;

/// Canonical directory path for `(stage, instance_vec)` under `work_root`.
pub fn stage_dir(work_root: &Path, stage: &str, vec: &[usize]) -> PathBuf {
    let mut p = work_root.join(stage);
    for idx in vec {
        p.push(idx.to_string());
    }
    p
}
