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
}

pub fn analyze(graph: &FactoryGraph) -> Result<AnalysisReport> {
    ensure!(
        graph.version >= 1,
        "Версия графа '{}' должна быть >= 1",
        graph.id
    );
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

        for spec in &def.policy.required_json_keys {
            ensure!(
                spec.split_once(':')
                    .is_some_and(|(f, k)| !f.is_empty() && !k.is_empty()),
                "Некорректный контракт required_json_keys '{spec}' в состоянии '{name}' (ожидается 'file.json:key')"
            );
        }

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
            StateKind::Parallel {
                branches,
                min_success,
                next,
            } => {
                ensure!(
                    !branches.is_empty(),
                    "Parallel '{name}' обязан иметь хотя бы одну ветку"
                );
                ensure!(
                    *min_success <= branches.len(),
                    "Parallel '{name}': min_success ({min_success}) > числа веток ({})",
                    branches.len()
                );
                for br in branches {
                    ensure!(
                        graph.states.contains_key(br),
                        "Parallel '{name}' ссылается на неизвестную ветку '{br}'"
                    );
                    queue.push_back(br.clone());
                }
                ensure!(
                    graph.states.contains_key(next),
                    "Parallel '{name}' ведёт в неизвестное '{next}'"
                );
                queue.push_back(next.clone());
            }
            StateKind::WaitHuman { next, .. } => {
                ensure!(
                    graph.states.contains_key(next),
                    "WaitHuman '{name}' ведёт в неизвестное '{next}'"
                );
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

    let unreachable: Vec<&str> = graph
        .states
        .keys()
        .filter(|k| !reachable.contains(*k))
        .map(String::as_str)
        .collect();
    ensure!(
        unreachable.is_empty(),
        "Граф '{}' содержит недостижимые состояния: {}",
        graph.id,
        unreachable.join(", ")
    );

    // Reject unbounded cycles (cycles are only permitted via bounded StateKind::Loop).
    let mut color: std::collections::BTreeMap<&str, u8> = std::collections::BTreeMap::new();
    fn dfs_cycle<'a>(
        graph: &'a FactoryGraph,
        node: &'a str,
        color: &mut std::collections::BTreeMap<&'a str, u8>,
    ) -> Result<()> {
        color.insert(node, 1);
        let Some(def) = graph.states.get(node) else {
            return Ok(());
        };
        let mut nexts: Vec<&str> = Vec::new();
        match &def.kind {
            StateKind::Code { next, .. }
            | StateKind::Agent { next, .. }
            | StateKind::WaitHuman { next, .. } => nexts.push(next.as_str()),
            StateKind::Check {
                on_true, on_false, ..
            } => {
                nexts.push(on_true.as_str());
                nexts.push(on_false.as_str());
            }
            StateKind::Switch { branches } => {
                for br in branches {
                    nexts.push(br.target.as_str());
                }
            }
            StateKind::Loop {
                body_entry, next, ..
            } => {
                nexts.push(body_entry.as_str());
                nexts.push(next.as_str());
            }
            StateKind::Parallel { branches, next, .. } => {
                for br in branches {
                    nexts.push(br.as_str());
                }
                nexts.push(next.as_str());
            }
            StateKind::Final { .. } => {}
        }
        for nxt in nexts {
            match color.get(nxt).copied().unwrap_or(0) {
                1 => bail!(
                    "Обнаружен неограниченный цикл '{}' -> '{}' в графе '{}' (используйте StateKind::Loop)",
                    node,
                    nxt,
                    graph.id
                ),
                0 => dfs_cycle(graph, nxt, color)?,
                _ => {}
            }
        }
        color.insert(node, 2);
        Ok(())
    }
    dfs_cycle(graph, &graph.initial, &mut color)?;

    // Every config.* referenced in any guard must be explicitly declared in <inputs>.
    const RUNTIME_DATA_KEYS: &[&str] = &["loop_iter", "parallel_ok", "human_approved"];
    for (ns, key) in &guard_reads {
        if ns == "config" && !declared_inputs.contains(key.as_str()) {
            bail!(
                "Guard читает необъявленный аргумент config.{key} в графе '{}'",
                graph.id
            );
        }
        if ns == "data"
            && !declared_writes.is_empty()
            && !declared_writes.contains(key)
            && !RUNTIME_DATA_KEYS.contains(&key.as_str())
        {
            bail!(
                "Guard читает data.{key}, который ни один code-узел не объявил в writes (граф '{}')",
                graph.id
            );
        }
    }

    Ok(AnalysisReport { reachable, finals })
}

/// Returns all states reachable from `start` (inclusive) — used by time-travel replay
/// to prune downstream artifacts while preserving upstream verified stages.
pub fn downstream_states(graph: &FactoryGraph, start: &str) -> BTreeSet<String> {
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    if graph.states.contains_key(start) {
        queue.push_back(start.to_owned());
    }
    while let Some(name) = queue.pop_front() {
        if !visited.insert(name.clone()) {
            continue;
        }
        let Some(def) = graph.states.get(&name) else {
            continue;
        };
        match &def.kind {
            StateKind::Code { next, .. }
            | StateKind::Agent { next, .. }
            | StateKind::WaitHuman { next, .. } => queue.push_back(next.clone()),
            StateKind::Check {
                on_true, on_false, ..
            } => {
                queue.push_back(on_true.clone());
                queue.push_back(on_false.clone());
            }
            StateKind::Switch { branches } => {
                for br in branches {
                    queue.push_back(br.target.clone());
                }
            }
            StateKind::Loop {
                body_entry, next, ..
            } => {
                queue.push_back(body_entry.clone());
                queue.push_back(next.clone());
            }
            StateKind::Parallel { branches, next, .. } => {
                for br in branches {
                    queue.push_back(br.clone());
                }
                queue.push_back(next.clone());
            }
            StateKind::Final { .. } => {}
        }
    }
    visited
}

/// Returns all states belonging to the body of any `StateKind::Loop`, mapping each inner state
/// to its enclosing `Loop` state name. Prevents top-level time-travel replay from entering a
/// loop body without its loop scope.
pub fn loop_body_states(graph: &FactoryGraph) -> std::collections::BTreeMap<String, String> {
    let mut inner = std::collections::BTreeMap::new();
    for (loop_name, def) in &graph.states {
        if let StateKind::Loop { body_entry, .. } = &def.kind {
            let mut visited = BTreeSet::new();
            let mut queue = VecDeque::new();
            queue.push_back(body_entry.clone());
            while let Some(cur) = queue.pop_front() {
                if !visited.insert(cur.clone()) {
                    continue;
                }
                inner.insert(cur.clone(), loop_name.clone());
                let Some(sdef) = graph.states.get(&cur) else {
                    continue;
                };
                match &sdef.kind {
                    StateKind::Code { next, .. }
                    | StateKind::Agent { next, .. }
                    | StateKind::WaitHuman { next, .. } => queue.push_back(next.clone()),
                    StateKind::Check {
                        on_true, on_false, ..
                    } => {
                        queue.push_back(on_true.clone());
                        queue.push_back(on_false.clone());
                    }
                    StateKind::Switch { branches } => {
                        for br in branches {
                            queue.push_back(br.target.clone());
                        }
                    }
                    StateKind::Loop {
                        body_entry, next, ..
                    } => {
                        queue.push_back(body_entry.clone());
                        queue.push_back(next.clone());
                    }
                    StateKind::Parallel { branches, next, .. } => {
                        for br in branches {
                            queue.push_back(br.clone());
                        }
                        queue.push_back(next.clone());
                    }
                    StateKind::Final { .. } => {}
                }
            }
        }
    }
    inner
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

        // Unreachable state must fail static analysis.
        let unreachable = FactoryGraph::new("unreach", "ok")
            .state("ok", StateKind::Final { success: true })
            .state("orphan", StateKind::Final { success: false });
        assert!(analyze(&unreachable).is_err());

        // Unbounded cycle outside StateKind::Loop must fail static analysis.
        let cycle = FactoryGraph::new("cyc", "a")
            .state(
                "a",
                StateKind::Code {
                    handler: "a".into(),
                    contract: "".into(),
                    next: "b".into(),
                    writes: vec![],
                },
            )
            .state(
                "b",
                StateKind::Check {
                    expr: "1 == 1".into(),
                    on_true: "a".into(),
                    on_false: "ok".into(),
                },
            )
            .state("ok", StateKind::Final { success: true });
        assert!(analyze(&cycle).is_err());
    }
}
