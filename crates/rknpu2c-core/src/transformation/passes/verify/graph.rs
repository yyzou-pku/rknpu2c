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
            } else if let GraphOp::ResizeNearest { scale_h, scale_w } = node.op {
                ensure!(
                    scale_h == scale_w && matches!(scale_h, 2 | 4 | 8),
                    "{}: unsupported ResizeNearest scale [{scale_h}, {scale_w}] (expected uniform 2, 4, or 8)",
                    node.name
                );
                let xsh = &graph.tensor(node.inputs[0]).shape;
                let ysh = &graph.tensor(node.outputs[0]).shape;
                ensure!(
                    xsh.len() == 4
                        && ysh.len() == 4
                        && xsh[0] == ysh[0]
                        && xsh[1] == ysh[1]
                        && xsh[2] * scale_h as usize == ysh[2]
                        && xsh[3] * scale_w as usize == ysh[3],
                    "{}: mismatched ResizeNearest shapes {xsh:?} -> {ysh:?} for scale [{scale_h}, {scale_w}]",
                    node.name
                );
            } else if let GraphOp::ResizeBilinear { scale_h, scale_w, coord_mode } = node.op {
                anyhow::bail!(
                    "{}: unlowered ResizeBilinear (scale=[{scale_h}, {scale_w}], coord_mode={coord_mode:?})",
                    node.name
                );
            }
        }
        for &out_tid in &graph.outputs {
            let t = graph.tensor(out_tid);
            let is_boundary_or_const = graph.inputs.contains(&out_tid)
                || t.role == crate::ir::graph::TensorRole::Constant;
            let has_live_producer = graph
                .live_nodes()
                .any(|n| n.outputs.contains(&out_tid));
            ensure!(
                is_boundary_or_const || has_live_producer,
                "graph output %{} ({}) has no live producer node",
                out_tid.0,
                t.name
            );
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

    #[test]
    fn verify_lowerable_graph_rejects_unlowered_bilinear_and_invalid_nearest_resize() {
        use crate::ir::graph::ResizeCoordMode;
        let target = TargetSpec::from_name("rv1126b").unwrap();

        let make_rsz = |in_sh: Vec<usize>, out_sh: Vec<usize>, op: GraphOp| -> Graph {
            let mut g = Graph::default();
            let x = g.add_tensor("x".into(), in_sh, DType::Int8, QuantParam::None, TensorRole::Input, None);
            let y = g.add_tensor("y".into(), out_sh, DType::Int8, QuantParam::None, TensorRole::Output, None);
            g.inputs.push(x);
            g.outputs.push(y);
            g.add_node("rsz".into(), op, vec![x], vec![y]);
            g
        };

        let mut g_ok = make_rsz(vec![1, 8, 4, 4], vec![1, 8, 8, 8], GraphOp::ResizeNearest { scale_h: 2, scale_w: 2 });
        assert!(VerifyLowerableGraphPass.run(&mut g_ok, &target).is_ok());

        let mut g_bad_scale = make_rsz(vec![1, 8, 4, 4], vec![1, 8, 12, 12], GraphOp::ResizeNearest { scale_h: 3, scale_w: 3 });
        assert!(VerifyLowerableGraphPass.run(&mut g_bad_scale, &target).is_err());

        let mut g_aniso = make_rsz(vec![1, 8, 4, 4], vec![1, 8, 8, 16], GraphOp::ResizeNearest { scale_h: 2, scale_w: 4 });
        assert!(VerifyLowerableGraphPass.run(&mut g_aniso, &target).is_err());

        let mut g_unlowered_bilin = make_rsz(
            vec![1, 8, 4, 4],
            vec![1, 8, 8, 8],
            GraphOp::ResizeBilinear { scale_h: 2, scale_w: 2, coord_mode: ResizeCoordMode::HalfPixel },
        );
        assert!(VerifyLowerableGraphPass.run(&mut g_unlowered_bilin, &target).is_err());
    }
}

