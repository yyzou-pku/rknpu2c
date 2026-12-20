// SPDX-License-Identifier: AGPL-3.0-only
//! Elementwise, reduction, activation, LayerNorm, and Softmax ONNX -> `Graph IR` importers.
//! Pure 1-to-1 ingestion: all N-D layout/multi-head/constant lowering happens in `NdTo4dPass`.

use super::ctx::ImportCtx;
use super::proto;
use super::proto_util::*;
use crate::ir::graph::{ActKind, GraphOp};
use anyhow::{bail, Result};

impl<'a> ImportCtx<'a> {
    fn extract_reduce_axis(&self, n: &proto::NodeProto, rank: i32) -> i32 {
        let raw_axis = if let Some(ax_in) = n.input.get(1).filter(|s| !s.is_empty()) {
            self.inits
                .get(ax_in.as_str())
                .and_then(|tp| extract_ints(tp).first().copied())
                .unwrap_or(1)
        } else {
            *attr_ints(n, "axes", &[1]).first().unwrap_or(&1) as i32
        };
        if raw_axis < 0 { raw_axis + rank } else { raw_axis }
    }

    pub(super) fn emit_elemwise_op(&mut self, n: &proto::NodeProto, node_name: String) -> Result<bool> {
        let raw_ot = n.op_type();
        let ot = if n.domain() == crate::ir::onnx::LOCAL_FUNC_DOMAIN {
            raw_ot
                .rsplit_once('_')
                .filter(|(_, s)| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
                .map_or(raw_ot, |(base, _)| base)
        } else {
            raw_ot
        };
        match ot {
            "ReduceMean" => {
                let (x, y) = self.unary_io(n)?;
                let x_sh = self.graph.tensors[x.0].shape.clone();
                let rank = x_sh.len() as i32;
                let has_axes_attr = n.attribute.iter().any(|a| a.name() == "axes" && !a.ints.is_empty());
                let raw_axes: Vec<i32> = if let Some(ax_in) = n.input.get(1).filter(|s| !s.is_empty()) {
                    self.inits.get(ax_in.as_str()).map(|tp| extract_ints(tp)).unwrap_or_else(|| (0..rank).collect())
                } else if has_axes_attr {
                    attr_ints(n, "axes", &[]).into_iter().map(|v| v as i32).collect()
                } else {
                    (0..rank).collect()
                };
                let mut axes: Vec<i32> = raw_axes.into_iter().map(|a| if a < 0 { a + rank } else { a }).collect();
                axes.sort_unstable();
                if axes == [1] {
                    self.graph.add_node(node_name, GraphOp::ReduceMean { axis: 1 }, vec![x], vec![y]);
                } else if axes == [2, 3] && x_sh.len() == 4 {
                    self.graph.add_node(node_name, GraphOp::GlobalAvgPool, vec![x], vec![y]);
                } else if axes == [2] && x_sh.len() == 4 {
                    if self.graph.tensors[y.0].shape.len() == 3 {
                        self.graph.tensors[y.0].shape = vec![x_sh[0], x_sh[1], 1, x_sh[3]];
                    }
                    self.graph.add_node(
                        node_name,
                        GraphOp::AvgPool { kernel: [x_sh[2] as u32, 1], stride: [x_sh[2] as u32, 1], pads: [0, 0, 0, 0] },
                        vec![x],
                        vec![y],
                    );
                } else if axes == [3] && x_sh.len() == 4 {
                    if self.graph.tensors[y.0].shape.len() == 3 {
                        self.graph.tensors[y.0].shape = vec![x_sh[0], x_sh[1], x_sh[2], 1];
                    }
                    self.graph.add_node(
                        node_name,
                        GraphOp::AvgPool { kernel: [1, x_sh[3] as u32], stride: [1, x_sh[3] as u32], pads: [0, 0, 0, 0] },
                        vec![x],
                        vec![y],
                    );
                } else if x_sh.len() == 4 && (axes == [0, 1, 2, 3] || axes == [1, 2, 3]) {
                    let mid = self.graph.add_intermediate_like(format!("{node_name}_gap"), x, vec![x_sh[0], x_sh[1], 1, 1]);
                    self.graph.tensors[y.0].shape = vec![x_sh[0], 1, 1, 1];
                    self.graph.add_node(format!("{node_name}_gap"), GraphOp::GlobalAvgPool, vec![x], vec![mid]);
                    self.graph.add_node(node_name, GraphOp::ReduceMean { axis: 1 }, vec![mid], vec![y]);
                } else {
                    bail!("Unsupported ReduceMean axes={axes:?} on shape {x_sh:?} (node {node_name})");
                }
            }
            "Pow" => {
                let Some(ev) = self.resolve_const_f32(&n.input[1]) else {
                    bail!("Unsupported dynamic Pow exponent (node {node_name})");
                };
                if ev.len() == 1 && (ev[0] - 2.0).abs() < 1e-5 {
                    let (x, y) = self.unary_io(n)?;
                    self.graph.add_node(node_name, GraphOp::Mul, vec![x, x], vec![y]);
                } else {
                    bail!("Unsupported Pow exponent {:?} (node {node_name})", ev);
                }
            }
            "Div" => {
                if let Some((c_vals, c_dims)) = self.resolve_const_f32_with_shape(&n.input[1]) {
                    let (x, y) = self.unary_io(n)?;
                    let c_tid = self.add_const_f32_shaped(format!("{node_name}_div_c"), c_dims, &c_vals);
                    self.graph.add_node(node_name, GraphOp::Div, vec![x, c_tid], vec![y]);
                } else {
                    let (a, b, y) = self.binary_io(n)?;
                    self.graph.add_node(node_name, GraphOp::Div, vec![a, b], vec![y]);
                }
            }
            "ReduceMax" | "ReduceSum" | "ReduceL2" => {
                let (x, y) = self.unary_io(n)?;
                let axis = self.extract_reduce_axis(n, self.graph.tensors[x.0].shape.len() as i32);
                let op = match ot {
                    "ReduceMax" => GraphOp::ReduceMax { axis },
                    "ReduceSum" => GraphOp::ReduceSum { axis },
                    _ => GraphOp::ReduceL2 { axis },
                };
                self.graph.add_node(node_name, op, vec![x], vec![y]);
            }
            "Add" | "Sub" | "Mul" | "Max" => {
                let op = match ot {
                    "Mul" => GraphOp::Mul,
                    "Sub" => GraphOp::Sub,
                    "Max" => GraphOp::Max { a_ch_offset: 0, b_ch_offset: 0 },
                    _ => GraphOp::Add,
                };
                let a_const = self.resolve_const_f32_with_shape(&n.input[0]);
                let b_const = self.resolve_const_f32_with_shape(&n.input[1]);
                let (a, b, y) = if let (None, Some((cv, cd))) = (&a_const, &b_const) {
                    let a = self.act_in(&n.input[0])?;
                    let y = self.act_out_or(&n.output[0], a)?;
                    let b = self.add_const_f32_shaped(format!("{node_name}_c"), cd.clone(), cv);
                    (a, b, y)
                } else if let (Some((cv, cd)), None) = (&a_const, &b_const) {
                    let b = self.act_in(&n.input[1])?;
                    let y = self.act_out_or(&n.output[0], b)?;
                    let a = self.add_const_f32_shaped(format!("{node_name}_c"), cd.clone(), cv);
                    (a, b, y)
                } else {
                    self.binary_io(n)?
                };
                self.graph.add_node(node_name, op, vec![a, b], vec![y]);
            }
            "Sigmoid" => {
                let (x, y) = self.unary_io(n)?;
                self.graph.emit_sigmoid(node_name, x, y);
            }
            "Relu" => {
                let (x, y) = self.unary_io(n)?;
                self.graph.emit_relu(node_name, x, y);
            }
            "Tanh" => {
                let (x, y) = self.unary_io(n)?;
                self.graph.emit_tanh(node_name, x, y);
            }
            "Log" => {
                let (x, y) = self.unary_io(n)?;
                self.graph.emit_log(node_name, x, y);
            }
            "Sqrt" => {
                let (x, y) = self.unary_io(n)?;
                self.graph.emit_sqrt(node_name, x, y);
            }
            "Exp" => {
                let (x, y) = self.unary_io(n)?;
                self.graph.emit_unary_act(node_name, x, y, ActKind::Exp);
            }
            "LayerNormalization" => {
                let (x, y) = self.unary_io(n)?;
                let eps = attr_float(n, "epsilon", 1e-5);
                let x_sh = &self.graph.tensors[x.0].shape;
                let c_dim = x_sh.last().copied().unwrap_or(1);
                let gamma_f = n
                    .input
                    .get(1)
                    .and_then(|s| self.resolve_const_f32(s))
                    .unwrap_or_else(|| vec![1.0f32; c_dim]);
                let beta_f = n
                    .input
                    .get(2)
                    .and_then(|s| self.resolve_const_f32(s))
                    .unwrap_or_else(|| vec![0.0f32; c_dim]);
                let g_tid = self.graph.add_const_f32(format!("{node_name}_gamma"), &gamma_f);
                let b_tid = self.graph.add_const_f32(format!("{node_name}_beta"), &beta_f);
                self.graph.emit_layer_norm(node_name, x, g_tid, b_tid, y, eps, None);
            }
            "HardSigmoid" => {
                let (x, y) = self.unary_io(n)?;
                self.graph.emit_hard_sigmoid(
                    node_name,
                    x,
                    y,
                    attr_float(n, "alpha", 0.2),
                    attr_float(n, "beta", 0.5),
                );
            }
            "HardSwish" => {
                let (x, y) = self.unary_io(n)?;
                self.graph.emit_hard_swish(node_name, x, y);
            }
            "Gelu" => {
                let (x, y) = self.unary_io(n)?;
                self.graph.emit_gelu(node_name, x, y);
            }
            "QuickGelu" => {
                let (x, y) = self.unary_io(n)?;
                self.graph.emit_quick_gelu(node_name, x, y);
            }
            "LpNormalization" => {
                let (x, y) = self.unary_io(n)?;
                self.graph.emit_l2_norm(node_name, x, y);
            }
            "Clip" => {
                let (x, y) = self.unary_io(n)?;
                let mut min_v = attr_float(n, "min", f32::NEG_INFINITY);
                let mut max_v = attr_float(n, "max", f32::INFINITY);
                if let Some(v) = n.input.get(1).filter(|s| !s.is_empty()).and_then(|s| self.inits.get(s.as_str())).and_then(|tp| extract_floats(tp).first().copied()) {
                    min_v = v;
                }
                if let Some(v) = n.input.get(2).filter(|s| !s.is_empty()).and_then(|s| self.inits.get(s.as_str())).and_then(|tp| extract_floats(tp).first().copied()) {
                    max_v = v;
                }
                self.graph.emit_clip(node_name, x, y, min_v, max_v);
            }
            "LeakyRelu" => {
                let (x, y) = self.unary_io(n)?;
                self.graph.emit_leaky_relu(node_name, x, y, attr_float(n, "alpha", 0.01));
            }
            "Softmax" => {
                let (x, y) = self.unary_io(n)?;
                let raw_axis = attr_int(n, "axis", -1) as i32;
                self.graph.add_node(node_name, GraphOp::Softmax { axis: raw_axis }, vec![x], vec![y]);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}
