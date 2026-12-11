//! Level 1 `NdTo4dPass`: Logical rank canonicalization & Reshape simplification on `Graph IR`.
//!
//! Runs as the first pass of `GraphPassManager` (before `CanonicalizePass`), ensuring:
//! 1. Consecutive `Reshape -> Reshape` chains collapse to a single `Reshape`.
//! 2. Identity / no-op `Reshape` (where `in_shape == out_shape`, or singleton-dim insert/remove
//!    preserving channel-first `NC1HWC2` atom ordering, e.g. `[1, C, 1, 1] <-> [1, C]`) is
//!    eliminated via RAUW (`replace_all_uses`).
//! 3. `LogicalLayout::Nlc` (`[1, L, C]`) tensors are tagged consistently across layout-preserving
//!    ops so downstream passes know logical vs physical axis semantics.

use crate::ir::graph::{Graph, GraphOp, LogicalLayout, TensorId};
use crate::target::TargetSpec;
use crate::transformation::passes::GraphPass;
use anyhow::Result;

/// Returns true iff reshaping `a` -> `b` is a pure singleton-dim view change that preserves
/// physical `NC1HWC2` memory layout (identical total elements and identical channel dim `dim[1]`).
fn is_layout_preserving_reshape(a: &[usize], b: &[usize]) -> bool {
    if a == b {
        return true;
    }
    let prod_a: usize = a.iter().product();
    let prod_b: usize = b.iter().product();
    if prod_a != prod_b || prod_a == 0 {
        return false;
    }
    // Same batch=1 and channel dim C, differing only in trailing singleton spatial dims
    // (e.g. [1, C] <-> [1, C, 1] <-> [1, C, 1, 1] or [1, C, L] <-> [1, C, 1, L] <-> [1, C, L, 1]).
    if a.len() >= 2 && b.len() >= 2 && a[0] == 1 && b[0] == 1 && a[1] == b[1] {
        let sa: Vec<usize> = a[2..].iter().copied().filter(|&d| d != 1).collect();
        let sb: Vec<usize> = b[2..].iter().copied().filter(|&d| d != 1).collect();
        if sa == sb {
            return true;
        }
    }
    false
}

pub struct NdTo4dPass;

impl GraphPass for NdTo4dPass {
    fn name(&self) -> &'static str {
        "NdTo4d"
    }

    fn run(&self, graph: &mut Graph, _target: &TargetSpec) -> Result<bool> {
        let mut any_changed = false;

        for _round in 0..8 {
            let mut changed = false;

            // 1. Collapse consecutive Reshape(Reshape(x, s1), s2) -> Reshape(x, s2)
            for nid in graph.live_node_ids() {
                if !matches!(graph.node(nid).op, GraphOp::Reshape { .. }) {
                    continue;
                }
                let out_tid = graph.node(nid).outputs[0];
                if graph.outputs.contains(&out_tid) {
                    continue;
                }
                let live_users: Vec<_> = graph.tensors[out_tid.0]
                    .users
                    .iter()
                    .copied()
                    .filter(|&u| !graph.node(u).dead)
                    .collect();
                if live_users.len() == 1 && matches!(graph.node(live_users[0]).op, GraphOp::Reshape { .. }) {
                    let x = graph.node(nid).inputs[0];
                    let u = live_users[0];
                    graph.node_mut(u).inputs[0] = x;
                    graph.erase_node(nid);
                    changed = true;
                }
            }

            if changed {
                graph.rebuild_use_def();
                any_changed = true;
            }

            // 2. Eliminate no-op / layout-preserving Reshape nodes when safe (same quant params
            //    and output is not a graph output with a different required external shape).
            let mut elim = false;
            for nid in graph.live_node_ids() {
                if !matches!(graph.node(nid).op, GraphOp::Reshape { .. }) {
                    continue;
                }
                let x = graph.node(nid).inputs[0];
                let y = graph.node(nid).outputs[0];
                let x_sh = graph.tensors[x.0].shape.clone();
                let y_sh = graph.tensors[y.0].shape.clone();
                if graph.tensors[x.0].quant == graph.tensors[y.0].quant
                    && is_layout_preserving_reshape(&x_sh, &y_sh)
                    && (!graph.outputs.contains(&y) || x_sh == y_sh)
                {
                    graph.replace_all_uses_with(y, x);
                    graph.erase_node(nid);
                    elim = true;
                }
            }
            if elim {
                graph.rebuild_use_def();
                any_changed = true;
                continue;
            }

            // 3. Propagate LogicalLayout::Nchw / Nlc across shape-preserving unary/elementwise ops.
            for nid in graph.live_node_ids() {
                let n = graph.node(nid);
                if n.inputs.is_empty() || n.outputs.is_empty() {
                    continue;
                }
                let in0: TensorId = n.inputs[0];
                let out0: TensorId = n.outputs[0];
                let in_ll = graph.tensors[in0.0].logical_layout;
                if in_ll == LogicalLayout::Nlc
                    && matches!(
                        n.op,
                        GraphOp::Relu
                            | GraphOp::Sigmoid
                            | GraphOp::Gelu
                            | GraphOp::HardSwish
                            | GraphOp::Tanh
                            | GraphOp::HardSigmoid { .. }
                            | GraphOp::Clip { .. }
                            | GraphOp::LeakyRelu { .. }
                            | GraphOp::Add
                            | GraphOp::Sub
                            | GraphOp::Mul
                    )
                    && graph.tensors[out0.0].logical_layout != LogicalLayout::Nlc
                {
                    graph.tensors[out0.0].logical_layout = LogicalLayout::Nlc;
                    changed = true;
                    any_changed = true;
                }
            }

            if !changed {
                break;
            }
        }

        Ok(any_changed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::graph::{DType, QuantParam, TensorRole};

    #[test]
    fn nd_to_4d_collapses_and_eliminates_layout_preserving_reshapes() {
        let mut g = Graph::default();
        let q = QuantParam::PerTensor { scale: 0.01, zp: 0 };
        let x = g.add_tensor("x".into(), vec![1, 64, 1, 1], DType::Int8, q.clone(), TensorRole::Input, None);
        let r1 = g.add_tensor("r1".into(), vec![1, 64, 1], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let r2 = g.add_tensor("r2".into(), vec![1, 64], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let y = g.add_tensor("y".into(), vec![1, 64], DType::Int8, q, TensorRole::Output, None);
        g.inputs.push(x);
        g.outputs.push(y);

        g.add_node("rs1".into(), GraphOp::Reshape { target_shape: vec![1, 64, 1] }, vec![x], vec![r1]);
        g.add_node("rs2".into(), GraphOp::Reshape { target_shape: vec![1, 64] }, vec![r1], vec![r2]);
        g.add_node("relu".into(), GraphOp::Relu, vec![r2], vec![y]);

        let target = TargetSpec::from_name("rv1126b").unwrap();
        let changed = NdTo4dPass.run(&mut g, &target).unwrap();
        assert!(changed);
        // Both singleton-dim Reshapes collapsed & eliminated; only Relu remains with input = x!
        let live = g.live_node_ids();
        assert_eq!(live.len(), 1);
        assert!(matches!(g.node(live[0]).op, GraphOp::Relu));
        assert_eq!(g.node(live[0]).inputs[0], x);
    }
}
