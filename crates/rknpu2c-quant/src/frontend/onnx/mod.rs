// SPDX-License-Identifier: AGPL-3.0-only
//! QDQ ONNX loader using `prost`-generated protobuf types, modularized into:
//! - `proto_util`: protobuf decoding & attribute/tensor extraction helpers
//! - `ctx`: shared `ImportCtx` state & deduplicated graph-building helpers
//! - `ops_conv`: `Conv`, `ConvTranspose`, `Gemm`, `MatMul`, `Einsum`, pooling ops
//! - `ops_elemwise`: elementwise, reduction, activation, `LayerNormalization`, `Softmax`
//! - `ops_shape`: `Reshape`, `Slice`, `Split`, `Concat`, `Gather`, `Transpose`, `Pad`, `Resize`

mod ctx;
mod ops_conv;
mod ops_elemwise;
mod ops_shape;
mod proto_util;

use crate::frontend::quantize::{quantize_float_onnx_with_diag, CalibMethod, CalibResult};
use crate::ir::graph::{Graph, GraphOp, TensorId, TensorRole, ValueRange};
use anyhow::{anyhow, bail, Result};
use ctx::ImportCtx;
use proto_util::*;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

pub mod proto {
    include!(concat!(env!("OUT_DIR"), "/onnx.rs"));
}

/// Options for loading and optionally quantizing an ONNX model into `Graph IR`.
#[derive(Clone, Debug)]
pub struct LoadOptions {
    pub cal: Option<PathBuf>,
    pub cal_method: CalibMethod,
    pub save_qdq: Option<PathBuf>,
    pub input_shape: Option<Vec<usize>>,
    pub diag_quant: bool,
    pub diag_out: Option<PathBuf>,
    pub dump_taps: Option<PathBuf>,
    pub equalize: bool,
    pub ibc: bool,
    pub input_norm: Option<([f32; 3], [f32; 3])>,
    pub rgb2bgr: bool,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            cal: None,
            cal_method: CalibMethod::Percentile,
            save_qdq: None,
            input_shape: None,
            diag_quant: false,
            diag_out: None,
            dump_taps: None,
            equalize: false,
            ibc: false,
            input_norm: None,
            rgb2bgr: false,
        }
    }
}

pub fn load_onnx(in_path: &Path, opts: &LoadOptions) -> Result<Graph> {
    let mut model = decode_model(in_path)?;

    let mut calib_opt: Option<CalibResult> = None;
    if !is_qdq_model(&model) {
        let g = model.graph.as_ref().ok_or_else(|| anyhow!("ONNX model has no graph"))?;
        let in_vi = g.input.first().ok_or_else(|| anyhow!("ONNX graph has no inputs"))?;
        let override_shape = opts.input_shape.as_deref();
        let in_shape = override_shape
            .map(|s| s.to_vec())
            .or_else(|| vi_shape(in_vi).filter(|s| !s.is_empty()))
            .unwrap_or_else(|| vec![1, 1, 128, 128]);
        let (qdq_model, calib) = quantize_float_onnx_with_diag(
            model,
            opts.cal.as_deref(),
            opts.cal_method,
            &in_shape,
            override_shape,
            opts.save_qdq.as_deref(),
            opts.diag_quant,
            opts.diag_out.as_deref(),
            opts.dump_taps.as_deref(),
            opts.equalize,
            opts.ibc,
            opts.input_norm,
            opts.rgb2bgr,
        )?;
        model = qdq_model;
        calib_opt = Some(calib);
    }

    let fp32_ref = calib_opt.as_ref().map(|c| &c.orig_fp32_consts);
    let mut graph = load_qdq_proto_to_graph_with_fp32(&model, fp32_ref)?;
    graph.input_norm = opts.input_norm;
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
            if let Some(&(cc, sc, ed)) = calib.layer_sensitivity.get(&t.name) {
                t.qmeta.cum_cos = Some(cc);
                t.qmeta.self_cos = Some(sc);
                t.qmeta.euc_dist = Some(ed);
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
    load_qdq_proto_to_graph_with_fp32(model, None)
}

fn load_qdq_proto_to_graph_with_fp32(
    model: &proto::ModelProto,
    orig_fp32_consts: Option<&std::collections::HashMap<String, Vec<f32>>>,
) -> Result<Graph> {
    let og = model.graph.as_ref().ok_or_else(|| anyhow!("ONNX model has no graph"))?;
    let mut ctx = ImportCtx::new_with_fp32(og, orig_fp32_consts);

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

    // Reverse-reachability DCE: trace backwards from `og.output` following only data inputs
    // (skipping auxiliary shape/index/pad/split/clip inputs) so dead shape-computation subgraphs
    // (`Shape -> Gather -> Concat -> Reshape.shape / Resize.sizes`) are never imported.
    let live_nodes = ctx.compute_live_data_nodes();

    for (node_idx, n) in og.node.iter().enumerate() {
        if !live_nodes.contains(&node_idx) {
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
    fn compute_live_data_nodes(&self) -> HashSet<usize> {
        let mut prod_idx: HashMap<String, usize> = HashMap::new();
        for (idx, n) in self.og.node.iter().enumerate() {
            if matches!(n.op_type(), "QuantizeLinear" | "DequantizeLinear") {
                continue;
            }
            for o in &n.output {
                if !o.is_empty() {
                    prod_idx.insert(self.canonical_act(o), idx);
                }
            }
        }
        let mut live = HashSet::new();
        let mut stack: Vec<usize> = Vec::new();
        for ovi in &self.og.output {
            if let Some(&idx) = prod_idx.get(&self.canonical_act(ovi.name())) {
                if live.insert(idx) {
                    stack.push(idx);
                }
            }
        }
        while let Some(idx) = stack.pop() {
            let n = &self.og.node[idx];
            // Only trace data inputs (skip auxiliary shape/axes/indices/pads/split/clip-bound inputs).
            let data_in_limit = match n.op_type() {
                "Reshape" | "Resize" | "Slice" | "Split" | "Pad" | "Clip" | "Gather"
                | "ReduceMean" | "ReduceMax" | "ReduceSum" | "ReduceL2" | "Squeeze"
                | "Unsqueeze" | "Expand" => 1,
                _ => n.input.len(),
            };
            for inp in n.input.iter().take(data_in_limit) {
                if inp.is_empty() {
                    continue;
                }
                if let Some(&pidx) = prod_idx.get(&self.canonical_act(inp)) {
                    if live.insert(pidx) {
                        stack.push(pidx);
                    }
                }
            }
        }
        live
    }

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
