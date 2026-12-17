//! Universal DarkFactory Intermediate Representation (IR) & Polyhedral Instance-Wise Dataflow.
//!
//! Directly inspired by `reharness`:
//! - Hierarchical Deterministic Moore-Action Run-to-Completion (RTC) Transducer.
//! - Control flow lives in the graph + scalar guards; models only provide judgment at leaves.
//! - Dataflow wiring is derived from topology, never duplicated by hand:
//!   Producer `P` is visible to reader `N` as a `Collection` iff `P`'s enclosing composite chain
//!   is longer than the common prefix of `(P.chain, N.chain)`; otherwise as a `Single` instance.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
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
    /// Fork/join over a `config.*` or `data.*` list with isolated per-branch bus & dirs.
    Parallel {
        over: String,
        branch_entry: String,
        #[serde(default = "default_concurrency")]
        concurrency: usize,
        next: String,
    },
    /// Strictly bounded iteration (`max_iters >= 1` enforced by static analyzer).
    Loop {
        body_entry: String,
        max_iters: usize,
        /// Optional scalar guard evaluated after each body completion; if true, exit early.
        exit_guard: Option<String>,
        next: String,
    },
    /// Terminal state of either the whole graph or an inner composite (`Parallel`/`Loop`).
    Final { success: bool },
}

fn default_concurrency() -> usize {
    4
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

    /// Outgoing transitions in the same composite scope (excluding child composite bodies).
    pub fn outgoing(&self, name: &str) -> Vec<&str> {
        let Some(s) = self.states.get(name) else {
            return Vec::new();
        };
        match &s.kind {
            StateKind::Code { next, .. }
            | StateKind::Agent { next, .. }
            | StateKind::Parallel { next, .. }
            | StateKind::Loop { next, .. } => vec![next.as_str()],
            StateKind::Check {
                on_true, on_false, ..
            } => vec![on_true.as_str(), on_false.as_str()],
            StateKind::Switch { branches } => branches.iter().map(|b| b.target.as_str()).collect(),
            StateKind::Final { .. } => Vec::new(),
        }
    }

    /// Computes enclosing composite chain (outer → inner) for every reachable state.
    pub fn enclosing_chains(&self) -> BTreeMap<String, Vec<String>> {
        let mut chains: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut queue = std::collections::VecDeque::new();
        queue.push_back((self.initial.clone(), Vec::<String>::new()));
        while let Some((node, chain)) = queue.pop_front() {
            if chains.contains_key(&node) {
                continue;
            }
            chains.insert(node.clone(), chain.clone());
            if let Some(def) = self.states.get(&node) {
                match &def.kind {
                    StateKind::Parallel { branch_entry, .. } => {
                        let mut inner = chain.clone();
                        inner.push(node.clone());
                        queue.push_back((branch_entry.clone(), inner));
                    }
                    StateKind::Loop { body_entry, .. } => {
                        let mut inner = chain.clone();
                        inner.push(node.clone());
                        queue.push_back((body_entry.clone(), inner));
                    }
                    _ => {}
                }
                for next in self.outgoing(&node) {
                    queue.push_back((next.to_owned(), chain.clone()));
                }
            }
        }
        chains
    }

    /// Polyhedral cardinality rule:
    /// Producer `P` is visible to reader `N` as `Collection` iff `P.chain.len() > common_prefix(P.chain, N.chain)`.
    pub fn visibility(&self, producer: &str, reader: &str) -> Visibility {
        let chains = self.enclosing_chains();
        let p = chains.get(producer).map(Vec::as_slice).unwrap_or(&[]);
        let r = chains.get(reader).map(Vec::as_slice).unwrap_or(&[]);
        let prefix = p.iter().zip(r.iter()).take_while(|(a, b)| a == b).count();
        if p.len() > prefix {
            Visibility::Collection
        } else {
            Visibility::Single
        }
    }

    /// Computes ancestor producers reachable before `target` (topological visibility).
    pub fn visible_producers(&self, target: &str) -> BTreeSet<String> {
        let mut reachable = BTreeSet::new();
        let mut queue = std::collections::VecDeque::new();
        queue.push_back(self.initial.as_str());
        while let Some(cur) = queue.pop_front() {
            if cur == target || !reachable.insert(cur.to_owned()) {
                continue;
            }
            if let Some(def) = self.states.get(cur) {
                match &def.kind {
                    StateKind::Parallel { branch_entry, .. } => {
                        queue.push_back(branch_entry.as_str())
                    }
                    StateKind::Loop { body_entry, .. } => queue.push_back(body_entry.as_str()),
                    _ => {}
                }
                for next in self.outgoing(cur) {
                    queue.push_back(next);
                }
            }
        }
        reachable
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Visibility {
    Single,
    Collection,
}

/// Polyhedral instance vector: one index per enclosing composite (`Parallel` branch or `Loop` iter).
pub type InstanceVec = Vec<usize>;

/// Canonical directory path for `(stage, instance_vec)` under `work_root`.
pub fn stage_dir(work_root: &Path, stage: &str, vec: &[usize]) -> PathBuf {
    let mut p = work_root.join(stage);
    for idx in vec {
        p.push(idx.to_string());
    }
    p
}
