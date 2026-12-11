//! Pure Rust QDQ ONNX loader using `prost`-generated protobuf types, modularized into:
//! - `proto_util`: protobuf decoding & attribute/tensor extraction helpers
//! - `ctx`: shared `ImportCtx` state & deduplicated graph-building helpers
//! - `prescan`: specialized subgraph pattern recognizers & emitters
//! - `ops_conv`: `Conv`, `ConvTranspose`, `Gemm`, `MatMul`, `Einsum`, pooling ops
//! - `ops_elemwise`: elementwise, reduction, activation, `LayerNormalization`, `Softmax`
//! - `ops_shape`: `Reshape`, `Slice`, `Split`, `Concat`, `Gather`, `Transpose`, `Pad`, `Resize`

mod ctx;
mod ops_conv;
mod ops_elemwise;
mod ops_shape;
mod prescan;
mod proto_util;

use crate::frontend::quantize::{quantize_float_onnx, CalibMethod, CalibResult};
use crate::ir::graph::{ActKind, DType, Graph, GraphOp, QuantParam, TensorId, TensorRole, ValueRange};
use anyhow::{anyhow, bail, Result};
use ctx::ImportCtx;
use proto_util::*;
use std::path::Path;

pub mod proto {
    include!(concat!(env!("OUT_DIR"), "/onnx.rs"));
}

pub fn load_onnx_to_graph(
    in_path: &Path,
    cal_npy: Option<&Path>,
    cal_method: CalibMethod,
    save_qdq: Option<&Path>,
    override_shape: Option<&[usize]>,
    diag_quant: bool,
    equalize: bool,
    ibc: bool,
) -> Result<Graph> {
    let mut model = decode_model(in_path)?;

    let mut calib_opt: Option<CalibResult> = None;
    if !is_qdq_model(&model) {
        let g = model.graph.as_ref().ok_or_else(|| anyhow!("ONNX model has no graph"))?;
        let in_vi = g.input.first().ok_or_else(|| anyhow!("ONNX graph has no inputs"))?;
        let in_shape = override_shape
            .map(|s| s.to_vec())
            .or_else(|| vi_shape(in_vi).filter(|s| !s.is_empty()))
            .unwrap_or_else(|| vec![1, 1, 128, 128]);
        let (qdq_model, calib) = quantize_float_onnx(
            model,
            cal_npy,
            cal_method,
            &in_shape,
            override_shape,
            save_qdq,
            diag_quant,
            equalize,
            ibc,
        )?;
        model = qdq_model;
        calib_opt = Some(calib);
    }

    let mut graph = load_qdq_proto_to_graph(&model)?;
    if let Some(calib) = calib_opt {
        for t in &mut graph.tensors {
            if let Some(&(lo, hi)) = calib.ranges.get(&t.name) {
                t.qmeta.calib_range = Some(ValueRange::new(lo, hi));
            }
            if let Some(&(lo, hi)) = calib.observed_ranges.get(&t.name) {
                t.qmeta.observed_range = Some(ValueRange::new(lo, hi));
            }
            if calib.symmetric_tensors.contains(&t.name) {
                t.qmeta.symmetric = true;
            }
            if calib.locked_tensors.contains(&t.name)
                || matches!(t.role, TensorRole::Input | TensorRole::Output)
            {
                t.qmeta.locked = true;
            }
        }
        // Propagate calibrated LayerNormalization per-token `var_max` into `GraphOp::LayerNorm`.
        if !calib.ln_var_max.is_empty() {
            for n in &mut graph.nodes {
                if let GraphOp::LayerNorm { var_max, .. } = &mut n.op {
                    if var_max.is_none() {
                        if let Some(&out_tid) = n.outputs.first() {
                            if let Some(&vm) = calib.ln_var_max.get(&graph.tensors[out_tid.0].name) {
                                *var_max = Some(vm);
                            }
                        }
                    }
                }
            }
        }
    } else {
        for t in &mut graph.tensors {
            if matches!(t.role, TensorRole::Input | TensorRole::Output) {
                t.qmeta.locked = true;
            }
        }
    }
    Ok(graph)
}


pub fn load_qdq_proto_to_graph(model: &proto::ModelProto) -> Result<Graph> {
    let og = model.graph.as_ref().ok_or_else(|| anyhow!("ONNX model has no graph"))?;
    let mut ctx = ImportCtx::new(og);

    let in_name = og.input[0].name();
    let out_name = og.output[0].name();
    let mut in_tids: Vec<(TensorId, String)> = Vec::with_capacity(og.input.len());
    for ivi in &og.input {
        let iname = ivi.name();
        if let Ok(tid) = ctx.get_act(iname, TensorRole::Input) {
            ctx.graph.tensors[tid.0].role = TensorRole::Input;
            ctx.graph.inputs.push(tid);
            in_tids.push((tid, iname.to_string()));
        }
    }
    if ctx.graph.inputs.is_empty() {
        let in_tid = ctx.get_act(in_name, TensorRole::Input)?;
        ctx.graph.inputs.push(in_tid);
        in_tids.push((in_tid, in_name.to_string()));
    }

    let ps = ctx.run_prescan();

    for (node_idx, n) in og.node.iter().enumerate() {
        if ps.skip_nodes.contains(&node_idx) {
            continue;
        }
        if ctx.emit_prescan_node(&ps, node_idx, n)? {
            continue;
        }
        let ot = n.op_type();
        if ot == "QuantizeLinear" || ot == "DequantizeLinear" {
            continue;
        }
        let node_name = if n.name().is_empty() {
            format!("{}_{}", ot, ctx.graph.nodes.len())
        } else {
            n.name().to_string()
        };
        if ctx.emit_conv_op(n, node_name.clone())?
            || ctx.emit_elemwise_op(n, node_name.clone())?
            || ctx.emit_shape_op(n, node_name)?
        {
            continue;
        }
        bail!("Unsupported ONNX operator: {}", ot);
    }

    ctx.finalize_outputs(out_name, in_tids)?;
    Ok(ctx.graph)
}

impl<'a> ImportCtx<'a> {
    fn finalize_outputs(&mut self, out_name: &str, in_tids: Vec<(TensorId, String)>) -> Result<()> {
    for ovi in &self.og.output {
        let oname = ovi.name();
        let out_cname = self.canonical_act(oname);
        if let Some((heads, is_t)) = self.layout.multi_head.get(&out_cname).cloned() {
            let orig_sh = self.shapes.get(oname).cloned().unwrap_or_default();
            if is_t && orig_sh.len() == 4 && orig_sh[0] == 1 && orig_sh[1] == heads.len() {
                let (h_cnt, t_len, d_dim) = (orig_sh[1], orig_sh[2], orig_sh[3]);
                let mut rem = d_dim;
                let mut factors = Vec::new();
                for f in [4usize, 3, 2] {
                    while rem % f == 0 {
                        factors.push(f);
                        rem /= f;
                    }
                }
                if rem == 1 && !factors.is_empty() {
                    let h0_dtype = self.graph.tensors[heads[0].0].dtype;
                    let h0_quant = self.graph.tensors[heads[0].0].quant.clone();
                    let out_quant = self.qparams_of(oname)
                        .ok()
                        .map(|(scale, zp)| QuantParam::PerTensor { scale, zp })
                        .unwrap_or_else(|| h0_quant.clone());
                    let ws = 1.0f32 / 127.0f32;
                    let mut exp_heads = Vec::with_capacity(h_cnt);
                    for (hi, htid) in heads.into_iter().enumerate() {
                        // Ensure 4D `[1, D, T, 1]` shape for ConvTranspose width unfolding.
                        let mut cur = htid;
                        if self.graph.tensors[cur.0].shape.len() == 3 {
                            self.graph.tensors[cur.0].shape = vec![1, d_dim, t_len, 1];
                        }
                        let mut cur_c = d_dim;
                        let mut cur_w = 1usize;
                        for (si, &f) in factors.iter().rev().enumerate() {
                            let next_c = cur_c / f;
                            let next_w = cur_w * f;
                            let cur_sc = match &self.graph.tensors[cur.0].quant {
                                QuantParam::PerTensor { scale, .. } => *scale,
                                _ => 1.0,
                            };
                            // ONNX ConvTranspose weight shape `[IC, OC, kh, kw]`:
                            // `ic = kx * next_c + oc` maps channel `ic` to `(oc, kx)`.
                            let mut w_data = vec![0u8; cur_c * next_c * f];
                            for kx in 0..f {
                                for oc in 0..next_c {
                                    let ic = kx * next_c + oc;
                                    w_data[(ic * next_c + oc) * f + kx] = 127i8 as u8;
                                }
                            }
                            let w_tid = self.graph.add_tensor(
                                format!("{oname}_kv_h{hi}_u{si}_w"),
                                vec![cur_c, next_c, 1, f],
                                DType::Int8,
                                QuantParam::PerChannel {
                                    axis: 0,
                                    scales: vec![ws; next_c],
                                    zps: vec![0; next_c],
                                },
                                TensorRole::Constant,
                                Some(w_data),
                            );
                            let b_tid = self.graph.add_tensor(
                                format!("{oname}_kv_h{hi}_u{si}_b"),
                                vec![next_c],
                                DType::Int32,
                                QuantParam::PerChannel {
                                    axis: 0,
                                    scales: vec![cur_sc * ws; next_c],
                                    zps: vec![0; next_c],
                                },
                                TensorRole::Constant,
                                Some(vec![0u8; next_c * 4]),
                            );
                            let nxt = self.graph.add_tensor(
                                format!("{oname}_kv_h{hi}_u{si}"),
                                vec![1, next_c, t_len, next_w],
                                h0_dtype,
                                out_quant.clone(),
                                TensorRole::Intermediate,
                                None,
                            );
                            self.graph.add_node(
                                format!("{oname}_kv_h{hi}_u{si}"),
                                GraphOp::ConvTranspose {
                                    stride: [1, f as u32],
                                    pads: [0, 0, 0, 0],
                                    group: 1,
                                    dilation: [1, 1],
                                    act: ActKind::None,
                                },
                                vec![cur, w_tid, b_tid],
                                vec![nxt],
                            );
                            cur = nxt;
                            cur_c = next_c;
                            cur_w = next_w;
                        }
                        exp_heads.push(cur);
                    }
                    let final_out = self.graph.add_tensor(
                        oname.to_string(),
                        vec![1, h_cnt, t_len, d_dim],
                        h0_dtype,
                        out_quant,
                        TensorRole::Output,
                        None,
                    );
                    self.graph.add_node(
                        format!("{oname}_kv_cat"),
                        GraphOp::Concat { axis: 1 },
                        exp_heads,
                        vec![final_out],
                    );
                    if !self.graph.outputs.contains(&final_out) {
                        self.graph.outputs.push(final_out);
                    }
                    continue;
                }
            }
        }
        if let Some(batch_outs) = self.layout.batched_tensors.get(&out_cname).cloned() {
            let b_cnt = batch_outs.len();
            let b0_sh = self.graph.tensors[batch_outs[0].0].shape.clone();
            let c_dim = b0_sh[1];
            let b0_dtype = self.graph.tensors[batch_outs[0].0].dtype;
            let b0_quant = self.graph.tensors[batch_outs[0].0].quant.clone();
            let cat_tid = self.graph.add_tensor(
                format!("{oname}_bcat"),
                vec![1, c_dim, b_cnt],
                b0_dtype,
                b0_quant.clone(),
                TensorRole::Intermediate,
                None,
            );
            self.graph.add_node(
                format!("{oname}_bcat"),
                GraphOp::Concat { axis: 2 },
                batch_outs,
                vec![cat_tid],
            );
            let final_out = self.graph.add_tensor(
                oname.to_string(),
                vec![1, b_cnt, c_dim],
                b0_dtype,
                b0_quant,
                TensorRole::Output,
                None,
            );
            self.graph.add_node(
                format!("{oname}_btr"),
                GraphOp::Transpose { perm: vec![0, 2, 1] },
                vec![cat_tid],
                vec![final_out],
            );
            if !self.graph.outputs.contains(&final_out) {
                self.graph.outputs.push(final_out);
            }
            continue;
        }
        let resolved = self.resolve_alias(oname);
        let mut out_tid = self.get_act(&resolved, TensorRole::Output)?;
        if self.layout.transposed_3d.contains(&out_cname)
            || self.layout.transposed_3d.contains(&self.canonical_act(&resolved))
        {
            let orig_sh = self.shapes.get(oname).cloned().unwrap_or_default();
            let cur_sh = self.graph.tensors[out_tid.0].shape.clone();
            let (k_dim, n_dim) = if cur_sh.len() == 3 {
                (cur_sh[1], cur_sh[2])
            } else if cur_sh.len() == 4 && (cur_sh[2] == 1 || cur_sh[3] == 1) {
                (cur_sh[1], cur_sh[2] * cur_sh[3])
            } else {
                (0, 0)
            };
            if k_dim > 0
                && n_dim > 1
                && (cur_sh.len() == 3 || orig_sh == [1, n_dim, k_dim] || orig_sh == [n_dim, k_dim])
            {
                let final_out = self.graph.add_tensor(
                    format!("{oname}_tr_out"),
                    vec![1, n_dim, k_dim],
                    self.graph.tensors[out_tid.0].dtype,
                    self.graph.tensors[out_tid.0].quant.clone(),
                    TensorRole::Output,
                    None,
                );
                self.graph.tensors[out_tid.0].role = TensorRole::Intermediate;
                self.graph.add_node(
                    format!("{oname}_out_transpose"),
                    GraphOp::Transpose { perm: vec![0, 2, 1] },
                    vec![out_tid],
                    vec![final_out],
                );
                out_tid = final_out;
            }
        }
        self.graph.tensors[out_tid.0].role = TensorRole::Output;
        if !self.graph.outputs.contains(&out_tid) {
            self.graph.outputs.push(out_tid);
        }
        if oname == out_name {
            self.graph.tensors[out_tid.0].name = out_name.to_string();
        }
    }
    for (tid, iname) in in_tids {
        self.graph.tensors[tid.0].name = iname;
    }
        Ok(())
    }
}
