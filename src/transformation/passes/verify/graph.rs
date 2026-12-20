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
            if let GraphOp::Conv { group, dilation, .. } = node.op {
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
                ensure!(
                    dilation == [1, 1],
                    "{}: unsupported convolution dilation {dilation:?}",
                    node.name
                );
                let in_c = graph.tensor(node.inputs[0]).shape.get(1).copied().unwrap_or(0);
                let is_dw = group > 1 && group as usize == w[0] && w[1] == 1 && in_c == w[0] && in_c > 1;
                ensure!(
                    group == 1 || is_dw,
                    "{}: unsupported grouped convolution (group={group}, in_c={in_c}, out_c={})",
                    node.name,
                    w[0]
                );
            }
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::graph::{ActKind, DType, Graph, QuantParam, TensorRole};

    fn make_conv_graph(in_c: usize, out_c: usize, group: u32, dilation: [u32; 2]) -> Graph {
        let mut g = Graph::default();
        let x = g.add_tensor("x".into(), vec![1, in_c, 8, 8], DType::Int8, QuantParam::None, TensorRole::Input, None);
        let w = g.add_tensor("w".into(), vec![out_c, in_c / group as usize, 3, 3], DType::Int8, QuantParam::None, TensorRole::Constant, Some(vec![0; out_c * (in_c / group as usize) * 9]));
        let b = g.add_tensor("b".into(), vec![out_c], DType::Int32, QuantParam::None, TensorRole::Constant, Some(vec![0; out_c * 4]));
        let y = g.add_tensor("y".into(), vec![1, out_c, 8, 8], DType::Int8, QuantParam::None, TensorRole::Output, None);
        g.inputs.push(x);
        g.outputs.push(y);
        g.add_node("conv".into(), GraphOp::Conv { stride: [1, 1], pads: [1, 1, 1, 1], group, dilation, act: ActKind::None }, vec![x, w, b], vec![y]);
        g
    }

    #[test]
    fn verify_lowerable_graph_rejects_dilation_and_general_grouped_conv() {
        let target = TargetSpec::from_name("rv1126b").unwrap();
        let mut g_ok = make_conv_graph(16, 16, 1, [1, 1]);
        assert!(VerifyLowerableGraphPass.run(&mut g_ok, &target).is_ok());

        let mut g_dw = make_conv_graph(16, 16, 16, [1, 1]);
        assert!(VerifyLowerableGraphPass.run(&mut g_dw, &target).is_ok());

        let mut g_dil = make_conv_graph(16, 16, 1, [2, 2]);
        assert!(VerifyLowerableGraphPass.run(&mut g_dil, &target).is_err());

        let mut g_grp = make_conv_graph(48, 12, 4, [1, 1]);
        assert!(VerifyLowerableGraphPass.run(&mut g_grp, &target).is_err());
    }
}

