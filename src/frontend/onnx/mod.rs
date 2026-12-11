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
use crate::ir::graph::{Graph, GraphOp, TensorId, TensorRole, ValueRange};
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
            let resolved = self.resolve_alias(oname);
            let out_tid = self.get_act(&resolved, TensorRole::Output)?;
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
