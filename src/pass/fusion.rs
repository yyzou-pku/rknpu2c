//! Activation fusion pass:
//! - Conv + Relu / Gelu / HardSigmoid / Sigmoid -> Conv(act = ...)
//! - ConvTranspose + Relu / Sigmoid -> ConvTranspose(act = ...)

use crate::ir::graph::{ActKind, Graph, GraphOp};
use crate::pass::GraphPass;
use crate::target::TargetSpec;
use anyhow::Result;

pub struct ActivationFusionPass;

impl GraphPass for ActivationFusionPass {
    fn name(&self) -> &'static str {
        "ActivationFusion"
    }

    fn run(&self, graph: &mut Graph, _target: &TargetSpec) -> Result<bool> {
        let mut changed = false;
        let num_nodes = graph.nodes.len();

        for i in 0..num_nodes {
            if graph.nodes[i].dead {
                continue;
            }
            let is_conv_none = matches!(graph.nodes[i].op, GraphOp::Conv { act: ActKind::None, .. });
            let is_deconv_none =
                matches!(graph.nodes[i].op, GraphOp::ConvTranspose { act: ActKind::None, .. });
            if !is_conv_none && !is_deconv_none {
                continue;
            }

            let y = graph.nodes[i].outputs[0];
            // Check Conv(None) + Sigmoid + Mul(y, sig_out) -> Conv(Silu)
            if is_conv_none && graph.tensors[y.0].users.len() == 2 {
                let u0 = graph.tensors[y.0].users[0];
                let u1 = graph.tensors[y.0].users[1];
                let pair = if matches!(graph.nodes[u0.0].op, GraphOp::Sigmoid) && matches!(graph.nodes[u1.0].op, GraphOp::Mul) {
                    Some((u0, u1))
                } else if matches!(graph.nodes[u1.0].op, GraphOp::Sigmoid) && matches!(graph.nodes[u0.0].op, GraphOp::Mul) {
                    Some((u1, u0))
                } else {
                    None
                };
                if let Some((sig_id, mul_id)) = pair {
                    let sig_out = graph.nodes[sig_id.0].outputs[0];
                    if !graph.nodes[sig_id.0].dead
                        && !graph.nodes[mul_id.0].dead
                        && graph.tensors[sig_out.0].users == vec![mul_id]
                        && graph.nodes[mul_id.0].inputs.contains(&sig_out)
                    {
                        let mul_out = graph.nodes[mul_id.0].outputs[0];
                        if let GraphOp::Conv { ref mut act, .. } = graph.nodes[i].op {
                            *act = ActKind::Silu;
                        }
                        graph.nodes[i].outputs[0] = mul_out;
                        graph.nodes[sig_id.0].dead = true;
                        graph.nodes[mul_id.0].dead = true;
                        changed = true;
                        continue;
                    }
                }
            }
            if graph.tensors[y.0].users.len() != 1 {
                continue;
            }
            let u = graph.tensors[y.0].users[0];
            if graph.nodes[u.0].dead {
                continue;
            }

            let fused_act = match graph.nodes[u.0].op {
                GraphOp::Relu => Some(ActKind::Relu),
                GraphOp::Gelu if is_conv_none => Some(ActKind::Gelu),
                GraphOp::HardSigmoid { alpha, .. } if is_conv_none => {
                    if (alpha - 0.2).abs() < 0.01 {
                        Some(ActKind::HardSigmoid02)
                    } else {
                        Some(ActKind::HardSigmoid0167)
                    }
                }
                GraphOp::Sigmoid => {
                    // Do not fuse bare Sigmoid if followed by Mul(conv_out, sig_out) (that's SiLU!)
                    let sig_out = graph.nodes[u.0].outputs[0];
                    let is_silu = graph.tensors[y.0].users.len() == 2
                        && graph.tensors[sig_out.0].users.len() == 1
                        && {
                            let m_id = graph.tensors[sig_out.0].users[0];
                            !graph.nodes[m_id.0].dead
                                && matches!(graph.nodes[m_id.0].op, GraphOp::Mul)
                                && graph.nodes[m_id.0].inputs.contains(&y)
                        };
                    if is_silu {
                        None
                    } else {
                        Some(ActKind::Sigmoid)
                    }
                }
                _ => None,
            };

            if let Some(new_act) = fused_act {
                let act_out = graph.nodes[u.0].outputs[0];
                match &mut graph.nodes[i].op {
                    GraphOp::Conv { act, .. } | GraphOp::ConvTranspose { act, .. } => {
                        *act = new_act;
                    }
                    _ => {}
                }
                graph.nodes[i].outputs[0] = act_out;
                graph.nodes[u.0].dead = true;
                changed = true;
            }
        }
        Ok(changed)
    }
}
