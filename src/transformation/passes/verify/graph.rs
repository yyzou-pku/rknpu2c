// SPDX-License-Identifier: AGPL-3.0-only
//! Separate early well-formedness from limits that apply after decomposition.
use crate::ir::graph::{Graph, GraphOp};
use crate::target::TargetSpec;
use crate::transformation::passes::GraphPass;
use anyhow::{ensure, Result};
pub struct VerifyGraphInputsPass;
impl GraphPass for VerifyGraphInputsPass {
    fn name(&self) -> &'static str {
        "VerifyGraphInputs"
    }
    fn run(&self, graph: &mut Graph, _target: &TargetSpec) -> Result<bool> {
        for tid in graph.inputs.iter().chain(&graph.outputs) {
            anyhow::ensure!(
                tid.0 < graph.tensors.len(),
                "Invalid graph boundary {tid:?}"
            );
        }
        for n in &graph.nodes {
            if n.dead {
                continue;
            }
            anyhow::ensure!(!n.outputs.is_empty(), "{}: missing graph output", n.name);
            match n.op {
                GraphOp::MaxPool { kernel, stride, .. }
                | GraphOp::AvgPool { kernel, stride, .. } => {
                    anyhow::ensure!(
                        !kernel.contains(&0) && !stride.contains(&0),
                        "{}: zero pooling kernel or stride",
                        n.name
                    );
                }
                GraphOp::Conv {
                    stride,
                    group,
                    dilation,
                    ..
                } => {
                    anyhow::ensure!(
                        group != 0 && !stride.contains(&0) && !dilation.contains(&0),
                        "{}: zero convolution group, stride or dilation",
                        n.name
                    );
                }
                _ => {}
            }
        }
        Ok(false)
    }
}
pub struct VerifyLowerableGraphPass;
impl GraphPass for VerifyLowerableGraphPass {
    fn name(&self) -> &'static str {
        "VerifyLowerableGraph"
    }
    fn run(&self, graph: &mut Graph, _target: &TargetSpec) -> Result<bool> {
        for node in graph.live_nodes() {
            if let GraphOp::Conv { .. } = node.op {
                ensure!(
                    node.inputs.len() >= 3,
                    "{}: missing canonical convolution operands",
                    node.name
                );
                let w = &graph.tensor(node.inputs[1]).shape;
                ensure!(
                    w.len() == 4 && !w.contains(&0),
                    "{}: invalid canonical OIHW shape {w:?}",
                    node.name
                );
            }
        }
        Ok(false)
    }
}
