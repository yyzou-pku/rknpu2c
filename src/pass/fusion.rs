//! Activation fusion pass:
//! - Conv + Sigmoid + Mul -> Conv(act = Silu)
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

        for nid in graph.live_node_ids() {
            if graph.node(nid).dead {
                continue;
            }
            let is_conv_none = matches!(graph.node(nid).op, GraphOp::Conv { act: ActKind::None, .. });
            let is_deconv_none =
                matches!(graph.node(nid).op, GraphOp::ConvTranspose { act: ActKind::None, .. });
            if !is_conv_none && !is_deconv_none {
                continue;
            }

            let y = graph.node(nid).outputs[0];

            // Pattern 1: Conv(None) + Sigmoid + Mul(y, sig_out) -> Conv(Silu)
            if is_conv_none {
                let users: Vec<_> = graph.users(y).collect();
                if users.len() == 2 {
                    let pair = match (&graph.node(users[0]).op, &graph.node(users[1]).op) {
                        (GraphOp::Sigmoid, GraphOp::Mul) => Some((users[0], users[1])),
                        (GraphOp::Mul, GraphOp::Sigmoid) => Some((users[1], users[0])),
                        _ => None,
                    };
                    if let Some((sig_id, mul_id)) = pair {
                        let sig_out = graph.node(sig_id).outputs[0];
                        if graph.single_user(sig_out) == Some(mul_id)
                            && graph.node(mul_id).inputs.contains(&sig_out)
                        {
                            let mul_out = graph.node(mul_id).outputs[0];
                            if let GraphOp::Conv { ref mut act, .. } = graph.node_mut(nid).op {
                                *act = ActKind::Silu;
                            }
                            graph.replace_op_output(nid, 0, mul_out);
                            graph.erase_node(sig_id);
                            graph.erase_node(mul_id);
                            changed = true;
                            continue;
                        }
                    }
                }
            }

            // Pattern 2: single-user elementwise activation fusion
            let Some(uid) = graph.single_user(y) else {
                continue;
            };
            let fused_act = match graph.node(uid).op {
                GraphOp::Relu => Some(ActKind::Relu),
                GraphOp::Gelu if is_conv_none => Some(ActKind::Gelu),
                GraphOp::HardSwish if is_conv_none => Some(ActKind::HardSwish),
                GraphOp::Tanh if is_conv_none => Some(ActKind::Tanh),
                GraphOp::UnaryAct { act } if is_conv_none => Some(act),
                GraphOp::HardSigmoid { alpha, beta } if is_conv_none => {
                    Some(ActKind::hard_sigmoid(alpha, beta))
                }
                GraphOp::Clip { min, max } if is_conv_none => {
                    if min == 0.0 && max >= 1e6 {
                        Some(ActKind::Relu)
                    } else {
                        Some(ActKind::clip(min, max))
                    }
                }
                GraphOp::LeakyRelu { alpha } if is_conv_none => Some(ActKind::leaky_relu(alpha)),
                GraphOp::Sigmoid => Some(ActKind::Sigmoid),
                _ => None,
            };

            if let Some(new_act) = fused_act {
                let act_out = graph.node(uid).outputs[0];
                match &mut graph.node_mut(nid).op {
                    GraphOp::Conv { act, .. } | GraphOp::ConvTranspose { act, .. } => {
                        *act = new_act;
                    }
                    _ => {}
                }
                graph.replace_op_output(nid, 0, act_out);
                graph.erase_node(uid);
                changed = true;
            }
        }
        Ok(changed)
    }
}
