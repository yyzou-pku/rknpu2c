// SPDX-License-Identifier: AGPL-3.0-only
//! Shape, view, slice, gather, split, concat, transpose, pad, and resize ONNX -> `Graph IR` importers.
//! Pure 1-to-1 ingestion: all N-D view/layout/multi-head/window lowering happens in `NdTo4dPass`.

use super::ctx::ImportCtx;
use super::proto;
use super::proto_util::*;
use crate::ir::graph::{GraphOp, TensorId, TensorRole};
use anyhow::{bail, Result};

impl<'a> ImportCtx<'a> {
    pub(super) fn emit_shape_op(&mut self, n: &proto::NodeProto, node_name: String) -> Result<bool> {
        let ot = n.op_type();
        match ot {
            "Pad" => {
                let x_name = self.resolve_alias(&n.input[0]);
                let pads: Vec<i64> = if let Some(p_in) = n.input.get(1).filter(|s| !s.is_empty()) {
                    self.inits
                        .get(p_in.as_str())
                        .copied()
                        .map(|tp| extract_ints(tp).into_iter().map(|v| v as i64).collect())
                        .unwrap_or_default()
                } else {
                    attr_ints(n, "pads", &[])
                };
                if !pads.is_empty() && pads.iter().all(|&p| p == 0) {
                    self.alias_map.insert(self.canonical_act(&n.output[0]), x_name);
                } else {
                    let (x, y) = self.unary_io(n)?;
                    self.graph.emit_pad(node_name, x, y, pads);
                }
            }
            "Flatten" | "Reshape" | "Squeeze" | "Unsqueeze" => {
                let out_raw = &n.output[0];
                let out_cname = self.canonical_act(out_raw);
                let out_sh = self
                    .shapes
                    .get(out_cname.as_str())
                    .or_else(|| self.shapes.get(out_raw.as_str()))
                    .cloned()
                    .unwrap_or_default();
                let x = self.act_in(&n.input[0])?;
                let y = self.act_out_or(out_raw, x)?;
                if !out_sh.is_empty() {
                    self.graph.tensors[y.0].shape = out_sh.clone();
                }
                self.graph.emit_reshape(node_name, x, y, out_sh);
            }
            "Slice" => {
                let starts: Vec<i64> = n
                    .input
                    .get(1)
                    .and_then(|s| self.inits.get(s.as_str()))
                    .map(|tp| extract_ints(tp).into_iter().map(|v| v as i64).collect())
                    .unwrap_or_else(|| attr_ints(n, "starts", &[0]));
                let ends: Vec<i64> = n
                    .input
                    .get(2)
                    .and_then(|s| self.inits.get(s.as_str()))
                    .map(|tp| extract_ints(tp).into_iter().map(|v| v as i64).collect())
                    .unwrap_or_else(|| attr_ints(n, "ends", &[1]));
                let axes: Vec<i64> = n
                    .input
                    .get(3)
                    .and_then(|s| self.inits.get(s.as_str()))
                    .map(|tp| extract_ints(tp).into_iter().map(|v| v as i64).collect())
                    .unwrap_or_else(|| attr_ints(n, "axes", &[0]));
                let steps: Vec<i64> = n
                    .input
                    .get(4)
                    .and_then(|s| self.inits.get(s.as_str()))
                    .map(|tp| extract_ints(tp).into_iter().map(|v| v as i64).collect())
                    .unwrap_or_else(|| vec![1; starts.len()]);
                let (x, y) = self.unary_io(n)?;
                self.graph.emit_slice(node_name, x, y, starts, ends, axes, steps);
            }
            "Cast" | "Identity" => {
                let out_cname = self.canonical_act(&n.output[0]);
                let resolved = self.resolve_alias(&n.input[0]);
                self.alias_map.insert(out_cname, resolved);
            }
            "Constant" => {}
            "Expand" => {
                bail!("Unsupported dynamic Expand node {node_name} (constant Expand should be folded by const_fold)");
            }
            "Gather" => {
                let raw_axis = attr_int(n, "axis", 0) as i32;
                let (indices, idx_shape) = n
                    .input
                    .get(1)
                    .and_then(|s| self.inits.get(s.as_str()))
                    .map(|tp| {
                        (
                            extract_ints(tp).into_iter().map(|v| v as i64).collect::<Vec<_>>(),
                            tp.dims.iter().map(|&d| d as usize).collect::<Vec<_>>(),
                        )
                    })
                    .unwrap_or_default();
                let (x, y) = self.unary_io(n)?;
                self.graph.emit_gather(node_name, x, y, raw_axis, indices, idx_shape);
            }
            "Split" => {
                let x = self.act_in(&n.input[0])?;
                let raw_axis = attr_int(n, "axis", 0) as i32;
                let splits: Vec<usize> = if let Some(sp_in) = n.input.get(1).filter(|s| !s.is_empty()) {
                    self.inits
                        .get(sp_in.as_str())
                        .map(|tp| extract_ints(tp).into_iter().map(|v| v as usize).collect())
                        .unwrap_or_default()
                } else {
                    attr_ints(n, "split", &[]).into_iter().map(|v| v as usize).collect()
                };
                let mut outs = Vec::with_capacity(n.output.len());
                for out_raw in &n.output {
                    outs.push(self.act_out_or(out_raw, x)?);
                }
                self.graph.add_node(node_name, GraphOp::Split { axis: raw_axis, splits }, vec![x], outs);
            }
            "Transpose" => {
                let perm: Vec<usize> = attr_ints(n, "perm", &[])
                    .into_iter()
                    .map(|v| v as usize)
                    .collect();
                let (x, y) = self.unary_io(n)?;
                self.graph.add_node(node_name, GraphOp::Transpose { perm }, vec![x], vec![y]);
            }
            "Concat" => {
                let raw_axis = attr_int(n, "axis", 1) as i32;
                let mut ins: Vec<TensorId> = Vec::with_capacity(n.input.len());
                let mut first_act: Option<TensorId> = None;
                for (ii, inp) in n.input.iter().enumerate() {
                    if let Some((cv, cd)) = self.resolve_const_f32_with_shape(inp) {
                        ins.push(self.add_const_f32_shaped(format!("{node_name}_c{ii}"), cd, &cv));
                    } else {
                        let t = self.act_in(inp)?;
                        if first_act.is_none() {
                            first_act = Some(t);
                        }
                        ins.push(t);
                    }
                }
                let y = if let Some(fa) = first_act {
                    self.act_out_or(&n.output[0], fa)?
                } else {
                    self.act_out(&n.output[0])?
                };
                self.graph.add_node(node_name, GraphOp::Concat { axis: raw_axis }, ins, vec![y]);
            }
            "Resize" => {
                let x_name = self.resolve_alias(&n.input[0]);
                let x = self.get_act(&x_name, TensorRole::Intermediate)?;
                let out_cname = self.canonical_act(&n.output[0]);
                let xsh = self.graph.tensors[x.0].shape.clone();
                let ysh = self
                    .shapes
                    .get(out_cname.as_str())
                    .or_else(|| self.shapes.get(n.output[0].as_str()))
                    .cloned()
                    .unwrap_or_default();
                let sh = if xsh.len() == 4 && ysh.len() == 4 && xsh[2] > 0 {
                    (ysh[2] / xsh[2]).max(1) as u32
                } else {
                    2
                };
                let sw = if xsh.len() == 4 && ysh.len() == 4 && xsh[3] > 0 {
                    (ysh[3] / xsh[3]).max(1) as u32
                } else {
                    2
                };
                if sh == 1 && sw == 1 && xsh == ysh {
                    self.alias_map.insert(out_cname, x_name);
                    return Ok(true);
                }
                let y = self.act_out_or(&n.output[0], x)?;
                self.graph.add_node(
                    node_name,
                    GraphOp::ResizeNearest { scale_h: sh, scale_w: sw },
                    vec![x],
                    vec![y],
                );
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}
