//! Static analyzer for `FactoryGraph` (reachability + scalar guard & loop safety).
//!
//! Catches broken topologies, unreachable nodes, unbounded loops, undeclared `config.*` reads,
//! and dangling targets before a single LLM token is spent.

use super::guard::{self, collect_vars};
use super::ir::{FactoryGraph, StateKind};
use anyhow::{Result, bail, ensure};
use std::collections::{BTreeSet, VecDeque};

#[derive(Debug, Clone)]
pub struct AnalysisReport {
    pub reachable: BTreeSet<String>,
    pub finals: BTreeSet<String>,
    pub declared_writes: BTreeSet<String>,
    pub guard_reads: BTreeSet<(String, String)>,
}

pub fn analyze(graph: &FactoryGraph) -> Result<AnalysisReport> {
    ensure!(
        graph.states.contains_key(&graph.initial),
        "Начальное состояние '{}' не найдено в графе '{}'",
        graph.initial,
        graph.id
    );

    let declared_inputs: BTreeSet<&str> = graph.inputs.iter().map(|i| i.name.as_str()).collect();
    let mut reachable = BTreeSet::new();
    let mut finals = BTreeSet::new();
    let mut declared_writes = BTreeSet::new();
    let mut guard_reads = BTreeSet::new();

    let mut queue = VecDeque::new();
    queue.push_back(graph.initial.clone());

    while let Some(name) = queue.pop_front() {
        if !reachable.insert(name.clone()) {
            continue;
        }
        let def = graph.states.get(&name).ok_or_else(|| {
            anyhow::anyhow!("Несуществующее состояние '{name}' в графе '{}'", graph.id)
        })?;

        match &def.kind {
            StateKind::Code { next, writes, .. } => {
                for w in writes {
                    declared_writes.insert(w.clone());
                }
                ensure!(
                    graph.states.contains_key(next),
                    "Состояние '{name}' ведёт в неизвестное '{next}'"
                );
                queue.push_back(next.clone());
            }
            StateKind::Agent { next, .. } => {
                ensure!(
                    graph.states.contains_key(next),
                    "Агент '{name}' ведёт в неизвестное '{next}'"
                );
                queue.push_back(next.clone());
            }
            StateKind::Check {
                expr,
                on_true,
                on_false,
            } => {
                let ast = guard::parse(expr)?;
                collect_vars(&ast, &mut guard_reads);
                ensure!(
                    graph.states.contains_key(on_true) && graph.states.contains_key(on_false),
                    "Check '{name}' ссылается на несуществующее состояние"
                );
                queue.push_back(on_true.clone());
                queue.push_back(on_false.clone());
            }
            StateKind::Switch { branches } => {
                ensure!(!branches.is_empty(), "Switch '{name}' не имеет веток");
                for br in branches {
                    if let Some(ref g) = br.guard {
                        let ast = guard::parse(g)?;
                        collect_vars(&ast, &mut guard_reads);
                    }
                    ensure!(
                        graph.states.contains_key(&br.target),
                        "Switch '{name}' ведёт в неизвестное '{}'",
                        br.target
                    );
                    queue.push_back(br.target.clone());
                }
            }
            StateKind::Parallel {
                over,
                branch_entry,
                concurrency,
                next,
            } => {
                ensure!(
                    *concurrency >= 1,
                    "Parallel '{name}' требует concurrency >= 1"
                );
                let ast = guard::parse(over)?;
                collect_vars(&ast, &mut guard_reads);
                ensure!(
                    graph.states.contains_key(branch_entry),
                    "Parallel '{name}' ссылается на неизвестную ветку '{branch_entry}'"
                );
                ensure!(
                    graph.states.contains_key(next),
                    "Parallel '{name}' ведёт в неизвестное '{next}'"
                );
                queue.push_back(branch_entry.clone());
                queue.push_back(next.clone());
            }
            StateKind::Loop {
                body_entry,
                max_iters,
                exit_guard,
                next,
            } => {
                ensure!(
                    *max_iters >= 1,
                    "Loop '{name}' обязан иметь max_iters >= 1 (бесконечные циклы запрещены)"
                );
                if let Some(g) = exit_guard {
                    let ast = guard::parse(g)?;
                    collect_vars(&ast, &mut guard_reads);
                }
                ensure!(
                    graph.states.contains_key(body_entry),
                    "Loop '{name}' ссылается на неизвестное тело '{body_entry}'"
                );
                ensure!(
                    graph.states.contains_key(next),
                    "Loop '{name}' ведёт в неизвестное '{next}'"
                );
                queue.push_back(body_entry.clone());
                queue.push_back(next.clone());
            }
            StateKind::Final { .. } => {
                finals.insert(name.clone());
            }
        }
    }

    ensure!(
        !finals.is_empty(),
        "Граф '{}' не имеет достижимых финальных состояний",
        graph.id
    );

    // Every config.* referenced in any guard must be explicitly declared in <inputs>.
    for (ns, key) in &guard_reads {
        if ns == "config" && !declared_inputs.contains(key.as_str()) {
            bail!(
                "Guard читает необъявленный аргумент config.{key} в графе '{}'",
                graph.id
            );
        }
        if ns == "data" && !declared_writes.is_empty() && !declared_writes.contains(key) {
            bail!(
                "Guard читает data.{key}, который ни один code-узел не объявил в writes (граф '{}')",
                graph.id
            );
        }
    }

    Ok(AnalysisReport {
        reachable,
        finals,
        declared_writes,
        guard_reads,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::factory::ir::SwitchBranch;

    #[test]
    fn static_analyzer_accepts_valid_graph_and_catches_bugs() {
        let g = FactoryGraph::new("demo", "ingest")
            .input("topic", true, "Тема")
            .state(
                "ingest",
                StateKind::Code {
                    handler: "ingest".into(),
                    contract: "load".into(),
                    next: "qa_loop".into(),
                    writes: vec!["blocking".into()],
                },
            )
            .state(
                "qa_loop",
                StateKind::Loop {
                    body_entry: "check".into(),
                    max_iters: 2,
                    exit_guard: Some("data.blocking == 0".into()),
                    next: "route".into(),
                },
            )
            .state("check", StateKind::Final { success: true })
            .state(
                "route",
                StateKind::Switch {
                    branches: vec![
                        SwitchBranch {
                            guard: Some("data.blocking > 0".into()),
                            target: "bad".into(),
                        },
                        SwitchBranch {
                            guard: None,
                            target: "ok".into(),
                        },
                    ],
                },
            )
            .state("ok", StateKind::Final { success: true })
            .state("bad", StateKind::Final { success: false });

        let report = analyze(&g).unwrap();
        assert_eq!(report.finals.len(), 3);
        assert_eq!(
            g.visibility("check", "route"),
            super::super::ir::Visibility::Collection
        );
        assert_eq!(
            g.visibility("ingest", "check"),
            super::super::ir::Visibility::Single
        );

        // Unbounded loop must fail static analysis.
        let bad_loop = FactoryGraph::new("bad", "l")
            .state(
                "l",
                StateKind::Loop {
                    body_entry: "ok".into(),
                    max_iters: 0,
                    exit_guard: None,
                    next: "ok".into(),
                },
            )
            .state("ok", StateKind::Final { success: true });
        assert!(analyze(&bad_loop).is_err());

        // Undeclared config.* must fail static analysis.
        let bad_cfg = FactoryGraph::new("bad_cfg", "c")
            .state(
                "c",
                StateKind::Check {
                    expr: "config.missing".into(),
                    on_true: "ok".into(),
                    on_false: "ok".into(),
                },
            )
            .state("ok", StateKind::Final { success: true });
        assert!(analyze(&bad_cfg).is_err());
    }
}
