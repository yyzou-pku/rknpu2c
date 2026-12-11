//! Pre-scan subgraph pattern recognition & emission (legacy QDQ GELU/LayerNorm, dead shape
//! subgraphs, LPRNet MaxPool3d, RetinaFace, Multi-Head Attention, YOLO-World, CLIP L2Norm, STFT).

use super::ctx::{ImportCtx, PrescanTables, StftMelDesc};
use super::proto;
use super::proto_util::*;
use crate::ir::graph::{ActKind, DType, Graph, GraphOp, QuantParam, TensorId, TensorRole, ValueRange};
use anyhow::{bail, Result};
use std::collections::{HashMap, HashSet};

impl<'a> ImportCtx<'a> {
    pub(super) fn run_prescan(&mut self) -> PrescanTables {
    // Pre-scan standard 5-node ONNX GELU subgraphs:
    //   Div(x, sqrt2) -> Erf -> Add(_, 1.0) -> Mul(x, _) -> Mul(_, 0.5)
    let mut gelu_skip_nodes: HashSet<usize> = HashSet::new();
    let mut gelu_emit_at: HashMap<usize, String> = HashMap::new();
    let mut hswish_emit_at: HashMap<usize, String> = HashMap::new();
    {
        let mut prod_idx: HashMap<String, usize> = HashMap::new();
        for (idx, n) in self.og.node.iter().enumerate() {
            if matches!(n.op_type(), "QuantizeLinear" | "DequantizeLinear") {
                continue;
            }
            if let Some(out) = n.output.first() {
                prod_idx.insert(self.canonical_act(out), idx);
            }
        }
        let is_const_input = |raw: &str| -> bool {
            self.inits.contains_key(raw)
                || self.dq_by_out
                    .get(raw)
                    .map_or(false, |dq| self.inits.contains_key(dq.input[0].as_str()))
        };
        for (mul2_idx, n) in self.og.node.iter().enumerate() {
            if n.op_type() != "Mul" || n.input.len() != 2 {
                continue;
            }
            let m1_raw = if is_const_input(&n.input[1]) && !is_const_input(&n.input[0]) {
                &n.input[0]
            } else if is_const_input(&n.input[0]) && !is_const_input(&n.input[1]) {
                &n.input[1]
            } else {
                continue;
            };
            let Some(&mul1_idx) = prod_idx.get(&self.canonical_act(m1_raw)) else { continue };
            let mul1 = &self.og.node[mul1_idx];
            if mul1.op_type() != "Mul" || mul1.input.len() != 2 {
                continue;
            }
            let mut matched = None;
            for (xi, ai) in [(0, 1), (1, 0)] {
                let x_raw = &mul1.input[xi];
                let a_raw = &mul1.input[ai];
                let Some(&add_idx) = prod_idx.get(&self.canonical_act(a_raw)) else { continue };
                let add_n = &self.og.node[add_idx];
                if add_n.op_type() != "Add" || add_n.input.len() != 2 {
                    continue;
                }
                let erf_raw = if is_const_input(&add_n.input[1]) {
                    &add_n.input[0]
                } else if is_const_input(&add_n.input[0]) {
                    &add_n.input[1]
                } else {
                    continue;
                };
                let Some(&erf_idx) = prod_idx.get(&self.canonical_act(erf_raw)) else { continue };
                let erf_n = &self.og.node[erf_idx];
                if erf_n.op_type() != "Erf" {
                    continue;
                }
                let Some(&div_idx) = prod_idx.get(&self.canonical_act(&erf_n.input[0])) else { continue };
                let div_n = &self.og.node[div_idx];
                if div_n.op_type() != "Div" {
                    continue;
                }
                if self.canonical_act(&div_n.input[0]) == self.canonical_act(x_raw) {
                    matched = Some((div_idx, erf_idx, add_idx, mul1_idx, x_raw.clone()));
                    break;
                }
            }
            if let Some((div_idx, erf_idx, add_idx, mul1_idx, x_raw)) = matched {
                gelu_skip_nodes.insert(div_idx);
                gelu_skip_nodes.insert(erf_idx);
                gelu_skip_nodes.insert(add_idx);
                gelu_skip_nodes.insert(mul1_idx);
                gelu_emit_at.insert(mul2_idx, x_raw);
            }
        }

        // Pre-scan 4-node Paddle/ONNX HardSwish subgraphs:
        //   Add(x, 3.0) -> Clip(_, 0.0, 6.0) -> Mul(x, _) -> Div(_, 6.0)
        // Fusing avoids 4 separate INT8 ops (including the 6x-inflated Mul(x, Clip(x+3)))
        // and lowers cleanly into Conv+HardSwish LUT.
        let scalar_const_val = |raw: &str| -> Option<f32> {
            let tp = self.inits.get(raw).copied().or_else(|| {
                self.dq_by_out
                    .get(raw)
                    .and_then(|dq| self.inits.get(dq.input[0].as_str()).copied())
            })?;
            let vals = extract_floats(tp);
            (vals.len() == 1).then(|| vals[0])
        };
        for (div_idx, div_n) in self.og.node.iter().enumerate() {
            if div_n.op_type() != "Div" || div_n.input.len() != 2 {
                continue;
            }
            if !scalar_const_val(&div_n.input[1]).is_some_and(|v| (v - 6.0).abs() < 1e-3) {
                continue;
            }
            let Some(&mul_idx) = prod_idx.get(&self.canonical_act(&div_n.input[0])) else { continue };
            let mul_n = &self.og.node[mul_idx];
            if mul_n.op_type() != "Mul" || mul_n.input.len() != 2 {
                continue;
            }
            for (xi, ci) in [(0, 1), (1, 0)] {
                let x_raw = &mul_n.input[xi];
                let c_raw = &mul_n.input[ci];
                let Some(&clip_idx) = prod_idx.get(&self.canonical_act(c_raw)) else { continue };
                let clip_n = &self.og.node[clip_idx];
                if clip_n.op_type() != "Clip" || clip_n.input.is_empty() {
                    continue;
                }
                let Some(&add_idx) = prod_idx.get(&self.canonical_act(&clip_n.input[0])) else { continue };
                let add_n = &self.og.node[add_idx];
                if add_n.op_type() != "Add" || add_n.input.len() != 2 {
                    continue;
                }
                let add_matches = (self.canonical_act(&add_n.input[0]) == self.canonical_act(x_raw)
                    && scalar_const_val(&add_n.input[1]).is_some_and(|v| (v - 3.0).abs() < 1e-3))
                    || (self.canonical_act(&add_n.input[1]) == self.canonical_act(x_raw)
                        && scalar_const_val(&add_n.input[0])
                            .is_some_and(|v| (v - 3.0).abs() < 1e-3));
                if add_matches {
                    gelu_skip_nodes.insert(add_idx);
                    gelu_skip_nodes.insert(clip_idx);
                    gelu_skip_nodes.insert(mul_idx);
                    hswish_emit_at.insert(div_idx, x_raw.clone());
                    break;
                }
            }
        }
    }

    // Pre-scan standard 9-node ONNX LayerNorm subgraphs:
    //   ReduceMean(x) -> Sub(x, mu) -> Pow(_, 2) -> ReduceMean(_) -> Add(_, eps)
    //   -> Sqrt(_) -> Div(sub, _) -> Mul(_, gamma) -> Add(_, beta)
    let mut ln_skip_nodes: HashSet<usize> = HashSet::new();
    let mut ln_emit_at: HashMap<usize, (String, String, String, f32, Option<f32>)> = HashMap::new();
        {
        let mut prod_idx: HashMap<String, usize> = HashMap::new();
        for (idx, n) in self.og.node.iter().enumerate() {
            if matches!(n.op_type(), "QuantizeLinear" | "DequantizeLinear") {
                continue;
            }
            if let Some(out) = n.output.first() {
                prod_idx.insert(self.canonical_act(out), idx);
            }
            for inp in &n.input {
                if !inp.is_empty() {
                    *self.use_count.entry(self.canonical_act(inp)).or_insert(0) += 1;
                }
            }
        }
        let const_name_of = |raw: &str| -> Option<String> {
            if self.inits.contains_key(raw) {
                return Some(raw.to_string());
            }
            self.dq_by_out
                .get(raw)
                .and_then(|dq| self.inits.contains_key(dq.input[0].as_str()).then(|| dq.input[0].clone()))
        };
        for (add_b_idx, add_b) in self.og.node.iter().enumerate() {
            if add_b.op_type() != "Add" || add_b.input.len() != 2 {
                continue;
            }
            let (mul_g_raw, beta_name) =
                if let Some(bn) = const_name_of(&add_b.input[1]) {
                    (&add_b.input[0], bn)
                } else if let Some(bn) = const_name_of(&add_b.input[0]) {
                    (&add_b.input[1], bn)
                } else {
                    continue;
                };
            let Some(&mul_g_idx) = prod_idx.get(&self.canonical_act(mul_g_raw)) else { continue };
            let mul_g = &self.og.node[mul_g_idx];
            if mul_g.op_type() != "Mul" || mul_g.input.len() != 2 {
                continue;
            }
            let (div_raw, gamma_name) =
                if let Some(gn) = const_name_of(&mul_g.input[1]) {
                    (&mul_g.input[0], gn)
                } else if let Some(gn) = const_name_of(&mul_g.input[0]) {
                    (&mul_g.input[1], gn)
                } else {
                    continue;
                };
            let Some(&div_idx) = prod_idx.get(&self.canonical_act(div_raw)) else { continue };
            let div_n = &self.og.node[div_idx];
            if div_n.op_type() != "Div" || div_n.input.len() != 2 {
                continue;
            }
            let Some(&sqrt_idx) = prod_idx.get(&self.canonical_act(&div_n.input[1])) else { continue };
            let sqrt_n = &self.og.node[sqrt_idx];
            if sqrt_n.op_type() != "Sqrt" {
                continue;
            }
            let Some(&add_e_idx) = prod_idx.get(&self.canonical_act(&sqrt_n.input[0])) else { continue };
            let add_e = &self.og.node[add_e_idx];
            if add_e.op_type() != "Add" || add_e.input.len() != 2 {
                continue;
            }
            let (rm2_raw, eps_name) =
                if let Some(en) = const_name_of(&add_e.input[1]) {
                    (&add_e.input[0], en)
                } else if let Some(en) = const_name_of(&add_e.input[0]) {
                    (&add_e.input[1], en)
                } else {
                    continue;
                };
            let eps = self.inits
                .get(eps_name.as_str())
                .and_then(|tp| extract_floats(tp).first().copied())
                .unwrap_or(1e-5);
            let Some(&rm2_idx) = prod_idx.get(&self.canonical_act(rm2_raw)) else { continue };
            let rm2 = &self.og.node[rm2_idx];
            if rm2.op_type() != "ReduceMean" {
                continue;
            }
            let Some(&pow_idx) = prod_idx.get(&self.canonical_act(&rm2.input[0])) else { continue };
            let pow_n = &self.og.node[pow_idx];
            if pow_n.op_type() != "Pow" {
                continue;
            }
            let Some(&sub_idx) = prod_idx.get(&self.canonical_act(&pow_n.input[0])) else { continue };
            let sub_n = &self.og.node[sub_idx];
            if sub_n.op_type() != "Sub" || sub_n.input.len() != 2 {
                continue;
            }
            if self.canonical_act(&div_n.input[0]) != self.canonical_act(&sub_n.output[0]) {
                continue;
            }
            let Some(&rm1_idx) = prod_idx.get(&self.canonical_act(&sub_n.input[1])) else { continue };
            let rm1 = &self.og.node[rm1_idx];
            if rm1.op_type() != "ReduceMean" {
                continue;
            }
            if self.canonical_act(&rm1.input[0]) != self.canonical_act(&sub_n.input[0]) {
                continue;
            }
            for &si in &[rm1_idx, sub_idx, pow_idx, rm2_idx, add_e_idx, sqrt_idx, div_idx, mul_g_idx] {
                ln_skip_nodes.insert(si);
            }
            let cal_var_max = self.qparams_of(&self.canonical_act(&self.og.node[rm2_idx].output[0]))
                .or_else(|_| self.qparams_of(&self.og.node[rm2_idx].output[0]))
                .ok()
                .map(|(sc, zp)| ((127 - zp).max(1) as f32) * sc * 1.25)
                .filter(|v| v.is_finite() && *v > 0.0);
            ln_emit_at.insert(
                add_b_idx,
                (sub_n.input[0].clone(), gamma_name, beta_name, eps, cal_var_max),
            );
        }
    }

    // Pre-scan dead shape-computation subgraphs (Shape -> Gather/Unsqueeze/Concat/Cast/ConstantOfShape/Equal/Where -> Reshape.shape / Resize.sizes)
    // since all tensor shapes are already statically resolved.
    let mut shape_only_tensors: HashSet<String> = HashSet::new();
    let mut shape_only_nodes: HashSet<usize> = HashSet::new();
    let out_name_set: HashSet<&str> = self.og.output.iter().map(|o| o.name()).collect();
    let const_node_outs: HashSet<String> = self.og
        .node
        .iter()
        .filter(|n| n.op_type() == "Constant")
        .flat_map(|n| n.output.iter().map(|o| self.canonical_act(o)))
        .collect();
    for (idx, n) in self.og.node.iter().enumerate() {
        let op = n.op_type();
        if matches!(op, "QuantizeLinear" | "DequantizeLinear" | "Constant") {
            continue;
        }
        let all_non_float_out = !n.output.is_empty()
            && !n.input.iter().any(|i| {
                let c = self.canonical_act(i);
                self.shapes.contains_key(c.as_str())
                    || self.shapes.contains_key(i.as_str())
                    || self.dq_by_out.contains_key(i.as_str())
                    || self.q_by_in.contains_key(i.as_str())
            })
            && n.output.iter().all(|o| {
                let c = self.canonical_act(o);
                !self.shapes.contains_key(c.as_str())
                    && !self.shapes.contains_key(o.as_str())
                    && !out_name_set.contains(o.as_str())
                    && !self.dq_by_out.contains_key(o.as_str())
                    && !self.q_by_in.contains_key(o.as_str())
            });
        if op == "Shape"
            || (all_non_float_out
                && matches!(
                    op,
                    "Gather"
                        | "Unsqueeze"
                        | "Squeeze"
                        | "Slice"
                        | "Concat"
                        | "Reshape"
                        | "Cast"
                        | "Floor"
                        | "Add"
                        | "Sub"
                        | "Mul"
                        | "Div"
                        | "Equal"
                        | "Where"
                        | "ConstantOfShape"
                ))
        {
            shape_only_nodes.insert(idx);
            for o in &n.output {
                shape_only_tensors.insert(self.canonical_act(o));
            }
        } else if matches!(
            op,
            "Gather"
                | "Unsqueeze"
                | "Squeeze"
                | "Slice"
                | "Concat"
                | "Reshape"
                | "Cast"
                | "Floor"
                | "Add"
                | "Sub"
                | "Mul"
                | "Div"
                | "Equal"
                | "Where"
                | "ConstantOfShape"
        ) && !n.input.is_empty()
            && n.input
                .iter()
                .any(|i| shape_only_tensors.contains(&self.canonical_act(i)))
            && n.input.iter().all(|i| {
                let c = self.canonical_act(i);
                i.is_empty()
                    || shape_only_tensors.contains(&c)
                    || self.inits.contains_key(i.as_str())
                    || const_node_outs.contains(&c)
            })
        {
            shape_only_nodes.insert(idx);
            for o in &n.output {
                shape_only_tensors.insert(self.canonical_act(o));
            }
        }
    }

    // Pre-scan PyTorch MaxPool3d channel-stride export pattern (LPRNet):
    //   t1: Transpose([0,3,2,1]) -> mp: MaxPool(1x1, pads=0, strides=[1, s]) -> t2: Transpose([0,3,2,1])
    let mut ch_subsample_skip: HashSet<usize> = HashSet::new();
    let mut ch_subsample_emit: HashMap<usize, (String, usize)> = HashMap::new();
    // Pre-scan channels-last detection-head pattern (RetinaFace):
    //   t: Transpose([0,2,3,1]) ([1, A*K, H, W]) -> r: Reshape ([1, H*W*A, K])
    let mut nhwc_reshape_skip: HashSet<usize> = HashSet::new();
    let mut nhwc_reshape_emit: HashMap<usize, (String, usize, usize, usize, usize)> = HashMap::new();
    // Pre-scan Transformer multi-head split & merge patterns (Whisper, Lite-Transformer):
    let mut mha_split_skip: HashSet<usize> = HashSet::new();
    let mut mha_split_emit: HashMap<usize, (String, usize, usize, usize, bool)> = HashMap::new();
    let mut mha_merge_skip: HashSet<usize> = HashSet::new();
    let mut mha_merge_emit: HashMap<usize, (String, usize, usize)> = HashMap::new();
    // Pre-scan YOLO-World patterns (MaxSigmoidAttn, 5D broadcast gate Mul, DFL head):
    let mut yw_skip: HashSet<usize> = HashSet::new();
    let mut yw_attn_emit: HashMap<usize, (String, String, usize, usize, usize, usize, usize)> = HashMap::new();
    let mut yw_gate_emit: HashMap<usize, (String, String, usize, usize)> = HashMap::new();
    let mut yw_dfl_emit: HashMap<usize, (String, usize, usize, Vec<f32>, usize, usize)> = HashMap::new();
    {
        let mut prod_idx: HashMap<String, usize> = HashMap::new();
        let mut real_uses: HashMap<String, usize> = HashMap::new();
        for (idx, n) in self.og.node.iter().enumerate() {
            if matches!(n.op_type(), "QuantizeLinear" | "DequantizeLinear")
                || shape_only_nodes.contains(&idx)
            {
                continue;
            }
            for o in &n.output {
                prod_idx.insert(self.canonical_act(o), idx);
            }
            for i in &n.input {
                if !i.is_empty() {
                    *real_uses.entry(self.canonical_act(i)).or_insert(0) += 1;
                }
            }
        }
        // 1) Channel subsample
        for (t2_idx, t2) in self.og.node.iter().enumerate() {
            if t2.op_type() != "Transpose" || attr_ints(t2, "perm", &[]) != [0, 3, 2, 1] {
                continue;
            }
            let mp_key = self.canonical_act(&t2.input[0]);
            if real_uses.get(&mp_key).copied().unwrap_or(0) != 1 { continue; }
            let Some(&mp_idx) = prod_idx.get(&mp_key) else { continue };
            let mp = &self.og.node[mp_idx];
            if mp.op_type() != "MaxPool" { continue; }
            let ks = attr_ints(mp, "kernel_shape", &[]);
            let pads = attr_ints(mp, "pads", &[0, 0, 0, 0]);
            let strides = attr_ints(mp, "strides", &[1, 1]);
            if ks != [1, 1] || pads.iter().any(|&p| p != 0) || strides.len() != 2 || strides[0] != 1 {
                continue;
            }
            let t1_key = self.canonical_act(&mp.input[0]);
            if real_uses.get(&t1_key).copied().unwrap_or(0) != 1 { continue; }
            let Some(&t1_idx) = prod_idx.get(&t1_key) else { continue };
            let t1 = &self.og.node[t1_idx];
            if t1.op_type() != "Transpose" || attr_ints(t1, "perm", &[]) != [0, 3, 2, 1] {
                continue;
            }
            ch_subsample_skip.insert(t1_idx);
            ch_subsample_skip.insert(mp_idx);
            ch_subsample_emit.insert(t2_idx, (t1.input[0].clone(), strides[1].max(1) as usize));
        }
        // 2) NHWC Reshape detection head
        for (r_idx, r) in self.og.node.iter().enumerate() {
            if r.op_type() != "Reshape" || r.input.is_empty() { continue; }
            let t_key = self.canonical_act(&r.input[0]);
            if real_uses.get(&t_key).copied().unwrap_or(0) != 1 { continue; }
            let Some(&t_idx) = prod_idx.get(&t_key) else { continue };
            let t = &self.og.node[t_idx];
            if t.op_type() != "Transpose" || attr_ints(t, "perm", &[]) != [0, 2, 3, 1] { continue; }
            let in_key = self.canonical_act(&t.input[0]);
            let out_key = self.canonical_act(&r.output[0]);
            let Some(x_sh) = self.shapes.get(in_key.as_str()).or_else(|| self.shapes.get(t.input[0].as_str())) else { continue };
            let Some(y_sh) = self.shapes.get(out_key.as_str()).or_else(|| self.shapes.get(r.output[0].as_str())) else { continue };
            if x_sh.len() == 4 && y_sh.len() == 3 && x_sh[0] == 1 && y_sh[0] == 1 {
                let (c_in, h, w) = (x_sh[1], x_sh[2], x_sh[3]);
                let (n_out, k_out) = (y_sh[1], y_sh[2]);
                if k_out > 0 && c_in % k_out == 0 {
                    let a_cnt = c_in / k_out;
                    if a_cnt * h * w == n_out && (a_cnt == 1 || k_out <= 16) {
                        nhwc_reshape_skip.insert(t_idx);
                        nhwc_reshape_emit.insert(r_idx, (t.input[0].clone(), h, w, a_cnt, k_out));
                    }
                }
            }
        }
        // 3) MHA split & merge
        for (tr_idx, tr) in self.og.node.iter().enumerate() {
            if tr.op_type() != "Transpose" || tr.input.is_empty() { continue; }
            let perm: Vec<i64> = attr_ints(tr, "perm", &[]);
            let r_key = self.canonical_act(&tr.input[0]);
            if real_uses.get(&r_key).copied().unwrap_or(0) != 1 { continue; }
            let Some(&r_idx) = prod_idx.get(&r_key) else { continue };
            let r = &self.og.node[r_idx];
            if r.op_type() != "Reshape" { continue; }
            let in_sh = self.shapes.get(self.canonical_act(&r.input[0]).as_str()).or_else(|| self.shapes.get(r.input[0].as_str()));
            let mid_sh = self.shapes.get(r_key.as_str()).or_else(|| self.shapes.get(tr.input[0].as_str()));
            let (Some(xsh), Some(msh)) = (in_sh, mid_sh) else { continue };
            if xsh.len() == 3 && msh.len() == 4 && xsh[0] == 1 && msh[0] == 1
                && xsh[1] == msh[1] && xsh[2] == msh[2] * msh[3]
                && (perm == [0, 2, 1, 3] || perm == [0, 2, 3, 1])
            {
                mha_split_skip.insert(r_idx);
                mha_split_emit.insert(tr_idx, (r.input[0].clone(), msh[2], msh[3], msh[1], perm == [0, 2, 1, 3]));
            } else if xsh.len() == 3 && msh.len() == 3 && xsh[1] == 1
                && xsh[0] == msh[0] && xsh[2] == msh[1] * msh[2]
                && (perm == [1, 0, 2] || perm == [1, 2, 0])
            {
                mha_split_skip.insert(r_idx);
                mha_split_emit.insert(tr_idx, (r.input[0].clone(), msh[1], msh[2], msh[0], perm == [1, 0, 2]));
            }
        }
        for (r_idx, r) in self.og.node.iter().enumerate() {
            if r.op_type() != "Reshape" || r.input.is_empty() || mha_split_skip.contains(&r_idx) { continue; }
            let t_key = self.canonical_act(&r.input[0]);
            if real_uses.get(&t_key).copied().unwrap_or(0) != 1 { continue; }
            let Some(&t_idx) = prod_idx.get(&t_key) else { continue };
            let t = &self.og.node[t_idx];
            if t.op_type() != "Transpose" || mha_split_emit.contains_key(&t_idx) { continue; }
            let perm: Vec<i64> = attr_ints(t, "perm", &[]);
            let in_sh = self.shapes.get(self.canonical_act(&t.input[0]).as_str()).or_else(|| self.shapes.get(t.input[0].as_str()));
            let out_sh = self.shapes.get(self.canonical_act(&r.output[0]).as_str()).or_else(|| self.shapes.get(r.output[0].as_str()));
            let (Some(ish), Some(osh)) = (in_sh, out_sh) else { continue };
            if ish.len() == 4 && osh.len() == 3 && perm == [0, 2, 1, 3]
                && ish[0] == 1 && osh[0] == 1 && ish[2] == osh[1] && ish[1] * ish[3] == osh[2]
                && osh[1] > 64
            {
                // Keep 3D physical `[1, C, T]` for long sequences (Whisper T=1000) so CBUF tiles along H;
                // short sequences (PP-OCRv6 T=40) use upstream's `[1, C, 1, T]` path.
                mha_merge_skip.insert(t_idx);
                mha_merge_emit.insert(r_idx, (t.input[0].clone(), osh[1], osh[2]));
            } else if ish.len() == 3 && osh.len() == 3 && perm == [1, 0, 2]
                && osh[1] == 1 && ish[1] == osh[0] && ish[0] * ish[2] == osh[2]
            {
                mha_merge_skip.insert(t_idx);
                mha_merge_emit.insert(r_idx, (t.input[0].clone(), osh[0], osh[2]));
            }
        }
        // 4) YOLO-World MaxSigmoidAttn, 5D gate Mul, DFL head
        for (rm_idx, rm) in self.og.node.iter().enumerate() {
            if rm.op_type() != "ReduceMax" || rm.input.is_empty() { continue; }
            let Some(&es_idx) = prod_idx.get(&self.canonical_act(&rm.input[0])) else { continue };
            let es = &self.og.node[es_idx];
            if es.op_type() != "Einsum" || es.input.len() != 2 || attr_str(es, "equation") != Some("bmchw,bnmc->bmhwn") { continue; }
            let (Some(&rf_idx), Some(&rg_idx)) = (prod_idx.get(&self.canonical_act(&es.input[0])), prod_idx.get(&self.canonical_act(&es.input[1]))) else { continue };
            let (rf, rg) = (&self.og.node[rf_idx], &self.og.node[rg_idx]);
            if rf.op_type() != "Reshape" || rg.op_type() != "Reshape" { continue; }
            let fsh = self.shapes.get(self.canonical_act(&es.input[0]).as_str()).or_else(|| self.shapes.get(es.input[0].as_str()));
            let gsh = self.shapes.get(self.canonical_act(&es.input[1]).as_str()).or_else(|| self.shapes.get(es.input[1].as_str()));
            if let (Some(fs), Some(gs)) = (fsh, gsh) {
                if fs.len() == 5 && gs.len() == 4 && fs[1] == gs[2] && fs[2] == gs[3] {
                    yw_skip.insert(rf_idx);
                    yw_skip.insert(rg_idx);
                    yw_skip.insert(es_idx);
                    yw_attn_emit.insert(rm_idx, (rf.input[0].clone(), rg.input[0].clone(), fs[1], fs[2], gs[1], fs[3], fs[4]));
                }
            }
        }
        for (ro_idx, ro) in self.og.node.iter().enumerate() {
            if ro.op_type() != "Reshape" || ro.input.is_empty() { continue; }
            let Some(&mul_idx) = prod_idx.get(&self.canonical_act(&ro.input[0])) else { continue };
            let mul = &self.og.node[mul_idx];
            if mul.op_type() != "Mul" || mul.input.len() != 2 { continue; }
            let (Some(&ri_idx), Some(&us_idx)) = (prod_idx.get(&self.canonical_act(&mul.input[0])), prod_idx.get(&self.canonical_act(&mul.input[1]))) else { continue };
            let (ri, us) = (&self.og.node[ri_idx], &self.og.node[us_idx]);
            if ri.op_type() == "Reshape" && us.op_type() == "Unsqueeze" {
                let rsh = self.shapes.get(self.canonical_act(&mul.input[0]).as_str()).or_else(|| self.shapes.get(mul.input[0].as_str()));
                let ush = self.shapes.get(self.canonical_act(&mul.input[1]).as_str()).or_else(|| self.shapes.get(mul.input[1].as_str()));
                if let (Some(rs), Some(us_s)) = (rsh, ush) {
                    if rs.len() == 5 && us_s.len() == 5 && rs[1] == us_s[1] && us_s[2] == 1 {
                        yw_skip.insert(ri_idx);
                        yw_skip.insert(us_idx);
                        yw_skip.insert(mul_idx);
                        yw_gate_emit.insert(ro_idx, (ri.input[0].clone(), us.input[0].clone(), rs[1], rs[2]));
                    }
                }
            }
        }
        for (ro_idx, ro) in self.og.node.iter().enumerate() {
            if ro.op_type() != "Reshape" || ro.input.is_empty() { continue; }
            let Some(&t2_idx) = prod_idx.get(&self.canonical_act(&ro.input[0])) else { continue };
            let t2 = &self.og.node[t2_idx];
            if t2.op_type() != "Transpose" || attr_ints(t2, "perm", &[]) != [0, 2, 1] { continue; }
            let Some(&sq_idx) = prod_idx.get(&self.canonical_act(&t2.input[0])) else { continue };
            let sq = &self.og.node[sq_idx];
            if sq.op_type() != "Squeeze" { continue; }
            let Some(&mm_idx) = prod_idx.get(&self.canonical_act(&sq.input[0])) else { continue };
            let mm = &self.og.node[mm_idx];
            if mm.op_type() != "MatMul" || mm.input.len() != 2 { continue; }
            let Some(w_tp) = self.inits.get(mm.input[1].as_str()) else { continue };
            let w_vals = extract_floats(w_tp);
            let Some(&sm_idx) = prod_idx.get(&self.canonical_act(&mm.input[0])) else { continue };
            let sm = &self.og.node[sm_idx];
            if sm.op_type() != "Softmax" || attr_int(sm, "axis", -1) != 3 { continue; }
            let Some(&t1_idx) = prod_idx.get(&self.canonical_act(&sm.input[0])) else { continue };
            let t1 = &self.og.node[t1_idx];
            if t1.op_type() != "Transpose" || attr_ints(t1, "perm", &[]) != [0, 3, 1, 2] { continue; }
            let Some(&r1_idx) = prod_idx.get(&self.canonical_act(&t1.input[0])) else { continue };
            let r1 = &self.og.node[r1_idx];
            if r1.op_type() != "Reshape" { continue; }
            let xsh = self.shapes.get(self.canonical_act(&r1.input[0]).as_str()).or_else(|| self.shapes.get(r1.input[0].as_str()));
            let r1sh = self.shapes.get(self.canonical_act(&r1.output[0]).as_str()).or_else(|| self.shapes.get(r1.output[0].as_str()));
            if let (Some(xs), Some(r1s)) = (xsh, r1sh) {
                if xs.len() == 4 && r1s.len() == 4 && r1s[1] * r1s[2] == xs[1] && w_vals.len() == r1s[2] {
                    for s in [r1_idx, t1_idx, sm_idx, mm_idx, sq_idx, t2_idx] { yw_skip.insert(s); }
                    yw_dfl_emit.insert(ro_idx, (r1.input[0].clone(), r1s[1], r1s[2], w_vals, xs[2], xs[3]));
                }
            }
        }
    }

    // Track zero-cost layout aliases (e.g. Flatten / Reshape [1, C, 1, 1] <-> [1, C]),
    // channel-packed 4D views `[1, K, M, S]` stored physically as `[1, K*M, S]`,
    // and split multi-head 4D tensors `[1, H, M, S]` represented as H separate 3D/4D head tensors
    // plus a lazy-transpose flag (`is_transposed = true` => physical `[1, S, M]` represents logical `[1, M, S]`).

    // Pre-scan `ReduceL2(x, axes=[-1]) -> Div(x, norm)` (L2 normalization, e.g. CLIP image_embeds).
    let mut l2norm_skip: HashSet<usize> = HashSet::new();
    let mut l2norm_emit: HashMap<usize, String> = HashMap::new();
    for (div_idx, n) in self.og.node.iter().enumerate() {
        if n.op_type() != "Div" || n.input.len() != 2 {
            continue;
        }
        let x_key = self.canonical_act(&n.input[0]);
        let d_key = self.canonical_act(&n.input[1]);
        if let Some((rl2_idx, rl2)) = self.og.node.iter().enumerate().find(|(_, m)| {
            m.op_type() == "ReduceL2"
                && !m.output.is_empty()
                && self.canonical_act(&m.output[0]) == d_key
                && !m.input.is_empty()
                && self.canonical_act(&m.input[0]) == x_key
        }) {
            let axes = attr_ints(rl2, "axes", &[-1]);
            if axes == [-1] || axes == [1] {
                l2norm_skip.insert(rl2_idx);
                l2norm_emit.insert(div_idx, n.input[0].clone());
            }
        }
    }


    // Pre-scan 1D audio STFT -> ComplexAbs -> Mel -> Log subgraph (e.g. YamNet):
    //   Reshape([1,L]) -> Pad -> Slice -> Reshape([R,F]) -> Gather([T,K]) -> Reshape([T,K*F])
    //   -> Mul(hann) -> Pad(fft) -> Transpose -> MatMul(rfft[2,B,fft]) -> Transpose
    //   -> {Gather(0)->Pow(2) + Gather(1)->Pow(2)} -> Squeeze -> Sqrt -> Gemm(mel) -> Log
    let mut stft_skip: HashSet<usize> = HashSet::new();
    let mut stft_emit: HashMap<usize, StftMelDesc> = HashMap::new();
    {
        let mut prod_idx: HashMap<String, usize> = HashMap::new();
        for (idx, n) in self.og.node.iter().enumerate() {
            if matches!(n.op_type(), "QuantizeLinear" | "DequantizeLinear") {
                continue;
            }
            if let Some(out) = n.output.first() {
                prod_idx.insert(self.canonical_act(out), idx);
            }
        }
        for (log_idx, log_n) in self.og.node.iter().enumerate() {
            if log_n.op_type() != "Log" || log_n.input.is_empty() {
                continue;
            }
            let Some(&gemm_idx) = prod_idx.get(&self.canonical_act(&log_n.input[0])) else { continue };
            let gemm_n = &self.og.node[gemm_idx];
            if gemm_n.op_type() != "Gemm" || gemm_n.input.len() < 2 {
                continue;
            }
            let Some(&sqrt_idx) = prod_idx.get(&self.canonical_act(&gemm_n.input[0])) else { continue };
            let sqrt_n = &self.og.node[sqrt_idx];
            if sqrt_n.op_type() != "Sqrt" {
                continue;
            }
            let Some(&sqz_idx) = prod_idx.get(&self.canonical_act(&sqrt_n.input[0])) else { continue };
            let sqz_n = &self.og.node[sqz_idx];
            if sqz_n.op_type() != "Squeeze" {
                continue;
            }
            let Some(&add_idx) = prod_idx.get(&self.canonical_act(&sqz_n.input[0])) else { continue };
            let add_n = &self.og.node[add_idx];
            if add_n.op_type() != "Add" || add_n.input.len() != 2 {
                continue;
            }
            let Some(&pow0_idx) = prod_idx.get(&self.canonical_act(&add_n.input[0])) else { continue };
            let Some(&pow1_idx) = prod_idx.get(&self.canonical_act(&add_n.input[1])) else { continue };
            let (pow0, pow1) = (&self.og.node[pow0_idx], &self.og.node[pow1_idx]);
            if pow0.op_type() != "Pow" || pow1.op_type() != "Pow" {
                continue;
            }
            let Some(&g0_idx) = prod_idx.get(&self.canonical_act(&pow0.input[0])) else { continue };
            let Some(&g1_idx) = prod_idx.get(&self.canonical_act(&pow1.input[0])) else { continue };
            let (g0, g1) = (&self.og.node[g0_idx], &self.og.node[g1_idx]);
            if g0.op_type() != "Gather" || g1.op_type() != "Gather" {
                continue;
            }
            if self.canonical_act(&g0.input[0]) != self.canonical_act(&g1.input[0]) {
                continue;
            }
            let Some(&tr2_idx) = prod_idx.get(&self.canonical_act(&g0.input[0])) else { continue };
            let tr2 = &self.og.node[tr2_idx];
            if tr2.op_type() != "Transpose" {
                continue;
            }
            let Some(&mm_idx) = prod_idx.get(&self.canonical_act(&tr2.input[0])) else { continue };
            let mm = &self.og.node[mm_idx];
            if mm.op_type() != "MatMul" || mm.input.len() != 2 || !self.inits.contains_key(mm.input[0].as_str()) {
                continue;
            }
            let Some(&tr1_idx) = prod_idx.get(&self.canonical_act(&mm.input[1])) else { continue };
            let tr1 = &self.og.node[tr1_idx];
            if tr1.op_type() != "Transpose" {
                continue;
            }
            let Some(&pad2_idx) = prod_idx.get(&self.canonical_act(&tr1.input[0])) else { continue };
            let pad2 = &self.og.node[pad2_idx];
            if pad2.op_type() != "Pad" {
                continue;
            }
            let Some(&mul_idx) = prod_idx.get(&self.canonical_act(&pad2.input[0])) else { continue };
            let mul_n = &self.og.node[mul_idx];
            if mul_n.op_type() != "Mul" || mul_n.input.len() != 2 {
                continue;
            }
            let (rs3_raw, hann_raw) = if self.inits.contains_key(mul_n.input[1].as_str()) {
                (&mul_n.input[0], mul_n.input[1].clone())
            } else if self.inits.contains_key(mul_n.input[0].as_str()) {
                (&mul_n.input[1], mul_n.input[0].clone())
            } else {
                continue;
            };
            let Some(&rs3_idx) = prod_idx.get(&self.canonical_act(rs3_raw)) else { continue };
            let rs3 = &self.og.node[rs3_idx];
            if rs3.op_type() != "Reshape" {
                continue;
            }
            let Some(&gfr_idx) = prod_idx.get(&self.canonical_act(&rs3.input[0])) else { continue };
            let gfr = &self.og.node[gfr_idx];
            if gfr.op_type() != "Gather" || gfr.input.len() < 2 {
                continue;
            }
            let Some(idx_tp) = self.inits.get(gfr.input[1].as_str()) else { continue };
            let idx_dims: Vec<usize> = idx_tp.dims.iter().map(|&d| d as usize).collect();
            let idx_vals = extract_ints(idx_tp);
            if idx_dims.len() != 2 || idx_dims[0] < 2 || idx_dims[1] < 2 {
                continue;
            }
            let (n_frames, win_steps) = (idx_dims[0], idx_dims[1]);
            let hop_steps = (idx_vals[win_steps] - idx_vals[0]).max(1) as usize;
            let Some(&rs1_idx) = prod_idx.get(&self.canonical_act(&gfr.input[0])) else { continue };
            let rs1 = &self.og.node[rs1_idx];
            if rs1.op_type() != "Reshape" {
                continue;
            }
            let rs1_sh = self.shapes
                .get(self.canonical_act(&rs1.output[0]).as_str())
                .cloned()
                .unwrap_or_default();
            if rs1_sh.len() != 2 || rs1_sh[1] % 16 != 0 {
                continue;
            }
            let frame_len = rs1_sh[1];
            let Some(&sl_idx) = prod_idx.get(&self.canonical_act(&rs1.input[0])) else { continue };
            let sl = &self.og.node[sl_idx];
            if sl.op_type() != "Slice" {
                continue;
            }
            let Some(&pad1_idx) = prod_idx.get(&self.canonical_act(&sl.input[0])) else { continue };
            let pad1 = &self.og.node[pad1_idx];
            if pad1.op_type() != "Pad" {
                continue;
            }
            let Some(&rs0_idx) = prod_idx.get(&self.canonical_act(&pad1.input[0])) else { continue };
            let rs0 = &self.og.node[rs0_idx];
            if rs0.op_type() != "Reshape" {
                continue;
            }
            for &si in &[
                rs0_idx, pad1_idx, sl_idx, rs1_idx, gfr_idx, rs3_idx, mul_idx, pad2_idx, tr1_idx,
                mm_idx, tr2_idx, g0_idx, pow0_idx, g1_idx, pow1_idx, add_idx, sqz_idx, sqrt_idx,
                gemm_idx,
            ] {
                stft_skip.insert(si);
            }
            stft_emit.insert(
                log_idx,
                StftMelDesc {
                    x_raw: rs0.input[0].clone(),
                    rfft_raw: mm.input[0].clone(),
                    hann_raw,
                    sqrt_out: sqrt_n.output[0].clone(),
                    gemm_idx,
                    frame_len,
                    win_steps,
                    hop_steps,
                    n_frames,
                },
            );
        }
    }

        let mut skip_nodes = HashSet::new();
        for s in [
            &gelu_skip_nodes, &ln_skip_nodes, &shape_only_nodes, &ch_subsample_skip,
            &nhwc_reshape_skip, &mha_split_skip, &mha_merge_skip, &yw_skip,
            &l2norm_skip, &stft_skip,
        ] {
            skip_nodes.extend(s.iter().copied());
        }
        PrescanTables {
            skip_nodes,
            gelu_emit_at,
            hswish_emit_at,
            ln_emit_at,
            ch_subsample_emit,
            nhwc_reshape_emit,
            mha_split_emit,
            mha_merge_emit,
            yw_attn_emit,
            yw_gate_emit,
            yw_dfl_emit,
            l2norm_emit,
            stft_emit,
        }
    }

    pub(super) fn emit_prescan_node(
        &mut self,
        ps: &PrescanTables,
        node_idx: usize,
        n: &proto::NodeProto,
    ) -> Result<bool> {
        if let Some(stft) = ps.stft_emit.get(&node_idx) {
            let x_name = self.resolve_alias(&stft.x_raw);
            let x = self.get_act(&x_name, TensorRole::Intermediate)?;
            let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
            let out_cname = self.canonical_act(&n.output[0]);
            let x_sh = self.graph.tensors[x.0].shape.clone();
            let total_samples: usize = x_sh.iter().product();
            let kw = stft.frame_len / 16;
            let kh = stft.win_steps;
            let in_rows = total_samples / stft.frame_len;
            // Exact number of frames whose window overlaps [0, in_rows), using CNA bottom pad <= 7.
            let n_valid = in_rows.div_ceil(stft.hop_steps).min(stft.n_frames);
            let need_rows = (n_valid - 1) * stft.hop_steps + kh;
            let pad_b = need_rows.saturating_sub(in_rows);
            let rfft_tp = self.inits[stft.rfft_raw.as_str()];
            let rfft_dims: Vec<usize> = rfft_tp.dims.iter().map(|&d| d as usize).collect();
            let rfft_f = extract_floats(rfft_tp);
            let hann_f = extract_floats(self.inits[stft.hann_raw.as_str()]);
            let n_bins = rfft_dims[1];
            let fft_len = rfft_dims[2];
            let x_dtype = self.graph.tensors[x.0].dtype;
            let x_sc = match self.graph.tensors[x.0].quant {
                QuantParam::PerTensor { scale, .. } => scale,
                _ => 1.0 / 127.0,
            };
            let (mag_sc, mag_zp) = self.qparams_of(self.canonical_act(&stft.sqrt_out).as_str())
                .unwrap_or((25.0 / 255.0, -128));
            let mag_q = QuantParam::PerTensor { scale: mag_sc, zp: mag_zp };
            let make_stft_relu = |graph: &mut Graph, part: usize, sign: f32, tag: &str| -> Result<TensorId> {
                let mut w_q = vec![0u8; n_bins * 16 * kh * kw];
                let mut w_sc = vec![0.0f32; n_bins];
                for oc in 0..n_bins {
                    let mut ma = 0.0f32;
                    for ky in 0..kh {
                        for kx in 0..kw {
                            for ic in 0..16 {
                                let t_idx = ky * stft.frame_len + kx * 16 + ic;
                                let v = sign * rfft_f[(part * n_bins + oc) * fft_len + t_idx] * hann_f[t_idx];
                                ma = ma.max(v.abs());
                            }
                        }
                    }
                    let sc = (ma / 127.0).max(1e-7);
                    w_sc[oc] = sc;
                    for ky in 0..kh {
                        for kx in 0..kw {
                            for ic in 0..16 {
                                let t_idx = ky * stft.frame_len + kx * 16 + ic;
                                let v = sign * rfft_f[(part * n_bins + oc) * fft_len + t_idx] * hann_f[t_idx];
                                let dst = ((oc * 16 + ic) * kh + ky) * kw + kx;
                                w_q[dst] = (v / sc).round().clamp(-127.0, 127.0) as i8 as u8;
                            }
                        }
                    }
                }
                let w_tid = graph.add_tensor(
                    format!("stft_{tag}_w"),
                    vec![n_bins, 16, kh, kw],
                    DType::Int8,
                    QuantParam::PerChannel {
                        axis: 0,
                        scales: w_sc.clone(),
                        zps: vec![0; n_bins],
                    },
                    TensorRole::Constant,
                    Some(w_q),
                );
                let b_tid = graph.add_tensor(
                    format!("stft_{tag}_b"),
                    vec![n_bins],
                    DType::Int32,
                    QuantParam::PerChannel {
                        axis: 0,
                        scales: w_sc.iter().map(|&s| s * x_sc).collect(),
                        zps: vec![0; n_bins],
                    },
                    TensorRole::Constant,
                    Some(vec![0u8; n_bins * 4]),
                );
                let out_tid = graph.add_tensor(
                    format!("stft_{tag}_out"),
                    vec![1, n_bins, n_valid, 1],
                    x_dtype,
                    mag_q.clone(),
                    TensorRole::Intermediate,
                    None,
                );
                graph.add_node(
                    format!("stft_{tag}"),
                    GraphOp::Conv {
                        stride: [stft.hop_steps as u32, 1],
                        pads: [0, 0, pad_b as u32, 0],
                        group: 1,
                        dilation: [1, 1],
                        act: ActKind::Relu,
                    },
                    vec![x, w_tid, b_tid],
                    vec![out_tid],
                );
                Ok(out_tid)
            };
            // Linear ComplexAbs: |re| = Relu(+re) + Relu(-re), |im| = Relu(+im) + Relu(-im),
            // M = max(|re|, |im|), m = |re| + |im| - M,
            // |z| = 1.0043 * max(M, cos15*M + sin15*m, cos30*M + sin30*m, cos45*(M + m)) (±0.43% max err,
            // zero squaring quantization collapse on low-energy spectral bins!).
            let re_pos = make_stft_relu(&mut self.graph, 0, 1.0, "re_pos")?;
            let re_neg = make_stft_relu(&mut self.graph, 0, -1.0, "re_neg")?;
            let im_pos = make_stft_relu(&mut self.graph, 1, 1.0, "im_pos")?;
            let im_neg = make_stft_relu(&mut self.graph, 1, -1.0, "im_neg")?;
            let bin_sh = vec![1, n_bins, n_valid, 1];
            let abs_re = self.graph.add_tensor("stft_abs_re".to_string(), bin_sh.clone(), x_dtype, mag_q.clone(), TensorRole::Intermediate, None);
            let abs_im = self.graph.add_tensor("stft_abs_im".to_string(), bin_sh.clone(), x_dtype, mag_q.clone(), TensorRole::Intermediate, None);
            self.graph.add_node("stft_abs_re".to_string(), GraphOp::Add, vec![re_pos, re_neg], vec![abs_re]);
            self.graph.add_node("stft_abs_im".to_string(), GraphOp::Add, vec![im_pos, im_neg], vec![abs_im]);
            let big_m = self.graph.add_tensor("stft_big_m".to_string(), bin_sh.clone(), x_dtype, mag_q.clone(), TensorRole::Intermediate, None);
            let sum_ab = self.graph.add_tensor(
                "stft_sum_ab".to_string(),
                bin_sh.clone(),
                x_dtype,
                QuantParam::PerTensor { scale: mag_sc * 1.5, zp: mag_zp },
                TensorRole::Intermediate,
                None,
            );
            let small_m = self.graph.add_tensor("stft_small_m".to_string(), bin_sh.clone(), x_dtype, mag_q.clone(), TensorRole::Intermediate, None);
            self.graph.add_node("stft_big_m".to_string(), GraphOp::Max { a_ch_offset: 0, b_ch_offset: 0 }, vec![abs_re, abs_im], vec![big_m]);
            self.graph.add_node("stft_sum_ab".to_string(), GraphOp::Add, vec![abs_re, abs_im], vec![sum_ab]);
            self.graph.add_node("stft_small_m".to_string(), GraphOp::Sub, vec![sum_ab, big_m], vec![small_m]);

            let make_scale_dw = |graph: &mut Graph, inp: TensorId, coeff: f32, tag: &str| -> TensorId {
                let in_sc = match graph.tensors[inp.0].quant {
                    QuantParam::PerTensor { scale, .. } => scale,
                    _ => mag_sc,
                };
                let ws = (coeff.abs() / 127.0).max(1e-7);
                let wq = (coeff / ws).round().clamp(-127.0, 127.0) as i8 as u8;
                let wt = graph.add_tensor(
                    format!("stft_{tag}_w"),
                    vec![n_bins, 1, 1, 1],
                    DType::Int8,
                    QuantParam::PerChannel { axis: 0, scales: vec![ws; n_bins], zps: vec![0; n_bins] },
                    TensorRole::Constant,
                    Some(vec![wq; n_bins]),
                );
                let bt = graph.add_tensor(
                    format!("stft_{tag}_b"),
                    vec![n_bins],
                    DType::Int32,
                    QuantParam::PerChannel { axis: 0, scales: vec![in_sc * ws; n_bins], zps: vec![0; n_bins] },
                    TensorRole::Constant,
                    Some(vec![0u8; n_bins * 4]),
                );
                let out = graph.add_tensor(format!("stft_{tag}"), bin_sh.clone(), x_dtype, mag_q.clone(), TensorRole::Intermediate, None);
                graph.add_node(
                    format!("stft_{tag}"),
                    GraphOp::Conv { stride: [1, 1], pads: [0, 0, 0, 0], group: n_bins as u32, dilation: [1, 1], act: ActKind::None },
                    vec![inp, wt, bt],
                    vec![out],
                );
                out
            };
            let k_corr = 1.0043f32;
            let t0 = make_scale_dw(&mut self.graph, big_m, k_corr, "t0");
            let t1a = make_scale_dw(&mut self.graph, big_m, k_corr * 0.9659258, "t1a");
            let t1b = make_scale_dw(&mut self.graph, small_m, k_corr * 0.2588190, "t1b");
            let t1 = self.graph.add_tensor("stft_t1".to_string(), bin_sh.clone(), x_dtype, mag_q.clone(), TensorRole::Intermediate, None);
            self.graph.add_node("stft_t1".to_string(), GraphOp::Add, vec![t1a, t1b], vec![t1]);
            let t2a = make_scale_dw(&mut self.graph, big_m, k_corr * 0.8660254, "t2a");
            let t2b = make_scale_dw(&mut self.graph, small_m, k_corr * 0.5000000, "t2b");
            let t2 = self.graph.add_tensor("stft_t2".to_string(), bin_sh.clone(), x_dtype, mag_q.clone(), TensorRole::Intermediate, None);
            self.graph.add_node("stft_t2".to_string(), GraphOp::Add, vec![t2a, t2b], vec![t2]);
            let t3 = make_scale_dw(&mut self.graph, sum_ab, k_corr * 0.7071068, "t3");
            let m01 = self.graph.add_tensor("stft_m01".to_string(), bin_sh.clone(), x_dtype, mag_q.clone(), TensorRole::Intermediate, None);
            let m23 = self.graph.add_tensor("stft_m23".to_string(), bin_sh.clone(), x_dtype, mag_q.clone(), TensorRole::Intermediate, None);
            let mag_tid = self.graph.add_tensor("stft_mag".to_string(), bin_sh, x_dtype, mag_q, TensorRole::Intermediate, None);
            self.graph.add_node("stft_m01".to_string(), GraphOp::Max { a_ch_offset: 0, b_ch_offset: 0 }, vec![t0, t1], vec![m01]);
            self.graph.add_node("stft_m23".to_string(), GraphOp::Max { a_ch_offset: 0, b_ch_offset: 0 }, vec![t2, t3], vec![m23]);
            self.graph.add_node("stft_mag".to_string(), GraphOp::Max { a_ch_offset: 0, b_ch_offset: 0 }, vec![m01, m23], vec![mag_tid]);

            // Fused Mel filterbank 1x1 Conv + Log LUT on valid frames [1, 64, n_valid, 1].
            let gemm_n = &self.og.node[stft.gemm_idx];
            let mel_w = self.get_quant_const(&gemm_n.input[1], true)?;
            let mel_b = self.get_quant_const(&gemm_n.input[2], false)?;
            let mw_sh = self.graph.tensors[mel_w.0].shape.clone();
            let n_mel = mw_sh[0];
            if mw_sh.len() == 2 {
                self.graph.tensors[mel_w.0].shape = vec![mw_sh[0], mw_sh[1], 1, 1];
            }
            let (mel_sc, _mel_zp) = self.qparams_of(self.canonical_act(&gemm_n.output[0]).as_str())
                .unwrap_or((120.0 / 255.0, -128));
            let mel_max = (255.0 * mel_sc).max(1.0);
            let log_y_max = 8.0f32;
            let mel_bias_val: f32 = {
                let b_raw = self.graph.tensors[mel_b.0].const_data.as_deref().unwrap_or(&[]);
                let b0 = b_raw
                    .get(0..4)
                    .map(|s| i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
                    .unwrap_or(0);
                let bs0 = match &self.graph.tensors[mel_b.0].quant {
                    QuantParam::PerChannel { scales, .. } => scales.first().copied().unwrap_or(1e-3),
                    _ => 1e-3,
                };
                ((b0 as f32) * bs0).max(1e-4)
            };
            let y_quant = self.graph.tensors[y.0].quant.clone();
            let y_sc = match y_quant {
                QuantParam::PerTensor { scale, .. } => scale,
                _ => 12.0 / 255.0,
            };
            self.graph.tensors[y.0].shape = vec![1, n_mel, stft.n_frames, 1];
            let valid_out = if n_valid == stft.n_frames {
                y
            } else {
                self.graph.add_tensor(
                    "stft_log_mel_valid".to_string(),
                    vec![1, n_mel, n_valid, 1],
                    x_dtype,
                    y_quant.clone(),
                    TensorRole::Intermediate,
                    None,
                )
            };
            self.graph.tensors[valid_out.0].qmeta.pre_act_range =
                Some(ValueRange::new(0.0, mel_max));
            self.graph.tensors[valid_out.0].qmeta.calib_range =
                Some(ValueRange::new(-log_y_max, log_y_max));
            self.graph.add_node(
                "stft_mel_log".to_string(),
                GraphOp::Conv {
                    stride: [1, 1],
                    pads: [0, 0, 0, 0],
                    group: 1,
                    dilation: [1, 1],
                    act: ActKind::Log,
                },
                vec![mag_tid, mel_w, mel_b],
                vec![valid_out],
            );
            if n_valid < stft.n_frames {
                let tail_n = stft.n_frames - n_valid;
                let tail_src = self.graph.add_tensor(
                    "stft_tail_src".to_string(),
                    vec![1, n_mel, tail_n, 1],
                    x_dtype,
                    y_quant.clone(),
                    TensorRole::Intermediate,
                    None,
                );
                self.graph.add_node(
                    "stft_tail_crop".to_string(),
                    GraphOp::SpatialCrop2D {
                        y0: 0,
                        x0: 0,
                        h: tail_n as u32,
                        w: 1,
                    },
                    vec![valid_out],
                    vec![tail_src],
                );
                let ws = 1.0f32 / 127.0f32;
                let bs = (y_sc * ws).max(1e-12);
                let fill_val = mel_bias_val.ln();
                let bq = ((fill_val as f64) / (bs as f64)).round() as i32;
                let mut b_bytes = Vec::with_capacity(n_mel * 4);
                for _ in 0..n_mel {
                    b_bytes.extend_from_slice(&bq.to_le_bytes());
                }
                let tw = self.graph.add_tensor(
                    "stft_tail_w".to_string(),
                    vec![n_mel, 1, 1, 1],
                    DType::Int8,
                    QuantParam::PerChannel {
                        axis: 0,
                        scales: vec![ws; n_mel],
                        zps: vec![0; n_mel],
                    },
                    TensorRole::Constant,
                    Some(vec![0u8; n_mel]),
                );
                let tb = self.graph.add_tensor(
                    "stft_tail_b".to_string(),
                    vec![n_mel],
                    DType::Int32,
                    QuantParam::PerChannel {
                        axis: 0,
                        scales: vec![bs; n_mel],
                        zps: vec![0; n_mel],
                    },
                    TensorRole::Constant,
                    Some(b_bytes),
                );
                let tail_const = self.graph.add_tensor(
                    "stft_tail_const".to_string(),
                    vec![1, n_mel, tail_n, 1],
                    x_dtype,
                    y_quant,
                    TensorRole::Intermediate,
                    None,
                );
                self.graph.add_node(
                    "stft_tail_fill".to_string(),
                    GraphOp::Conv {
                        stride: [1, 1],
                        pads: [0, 0, 0, 0],
                        group: n_mel as u32,
                        dilation: [1, 1],
                        act: ActKind::None,
                    },
                    vec![tail_src, tw, tb],
                    vec![tail_const],
                );
                self.graph.add_node(
                    "stft_log_mel_cat".to_string(),
                    GraphOp::Concat { axis: 2 },
                    vec![valid_out, tail_const],
                    vec![y],
                );
            }
            self.layout.transposed_3d.insert(out_cname);
            return Ok(true);
        }
        if let Some(x_raw) = ps.l2norm_emit.get(&node_idx).cloned() {
            let x_cname = self.canonical_act(&x_raw);
            let x_name = self.resolve_alias(&x_raw);
            let x = self.get_act(&x_name, TensorRole::Intermediate)?;
            let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
            let out_cname = self.canonical_act(&n.output[0]);
            if self.layout.transposed_3d.contains(&x_cname) || self.layout.transposed_3d.contains(&self.canonical_act(&x_name)) {
                self.graph.tensors[y.0].shape = self.graph.tensors[x.0].shape.clone();
                self.layout.transposed_3d.insert(out_cname);
            }
            let x_sh = self.graph.tensors[x.0].shape.clone();
            let c_in = x_sh[1];
            let x_dtype = self.graph.tensors[x.0].dtype;
            let x_sc = match &self.graph.tensors[x.0].quant {
                QuantParam::PerTensor { scale, .. } => *scale,
                _ => 1.0 / 127.0,
            };
            let x_max = (127.0 * x_sc).max(1e-3);
            let sq_max = (x_max * x_max).max(1e-4);
            let sq_sc = sq_max / 255.0;
            let sq_q = QuantParam::PerTensor { scale: sq_sc, zp: -128 };
            let node_name = if n.name().is_empty() {
                format!("L2Norm_{}", self.graph.nodes.len())
            } else {
                format!("L2Norm_{}", n.name())
            };
            let sq_tid = self.graph.add_tensor(
                format!("{node_name}_sq"),
                x_sh.clone(),
                x_dtype,
                sq_q,
                TensorRole::Intermediate,
                None,
            );
            self.graph.add_node(format!("{node_name}_sq"), GraphOp::Mul, vec![x, x], vec![sq_tid]);
            let sum_max = (sq_max * (c_in as f32) * 0.25).max(1.0);
            let inv_max = 4.0f32;
            let ws = 1.0f32 / 127.0f32;
            let w_tid = self.graph.add_tensor(
                format!("{node_name}_sum_w"),
                vec![1, c_in, 1, 1],
                DType::Int8,
                QuantParam::PerChannel { axis: 0, scales: vec![ws], zps: vec![0] },
                TensorRole::Constant,
                Some(vec![127i8 as u8; c_in]),
            );
            let b_tid = self.graph.add_tensor(
                format!("{node_name}_sum_b"),
                vec![1],
                DType::Int32,
                QuantParam::PerChannel { axis: 0, scales: vec![sq_sc * ws], zps: vec![0] },
                TensorRole::Constant,
                Some(vec![0u8; 4]),
            );
            let mut inv_sh = x_sh.clone();
            inv_sh[1] = 1;
            let inv_tid = self.graph.add_tensor(
                format!("{node_name}_inv"),
                inv_sh,
                x_dtype,
                QuantParam::PerTensor { scale: inv_max / 255.0, zp: -128 },
                TensorRole::Intermediate,
                None,
            );
            self.graph.tensors[inv_tid.0].qmeta.pre_act_range =
                Some(ValueRange::new(0.0, sum_max));
            self.graph.tensors[inv_tid.0].qmeta.calib_range =
                Some(ValueRange::new(0.0, inv_max));
            self.graph.add_node(
                format!("{node_name}_rsqrt"),
                GraphOp::Conv {
                    stride: [1, 1],
                    pads: [0, 0, 0, 0],
                    group: 1,
                    dilation: [1, 1],
                    act: ActKind::rsqrt(1e-12),
                },
                vec![sq_tid, w_tid, b_tid],
                vec![inv_tid],
            );
            self.graph.add_node(node_name, GraphOp::Mul, vec![x, inv_tid], vec![y]);
            return Ok(true);
        }
        if let Some((x_raw, stride_c)) = ps.ch_subsample_emit.get(&node_idx) {
            let x_name = self.resolve_alias(x_raw);
            let out_key = self.canonical_act(&n.output[0]);
            if *stride_c == 1 {
                self.alias_map.insert(out_key, x_name);
            } else {
                let x = self.get_act(&x_name, TensorRole::Intermediate)?;
                let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                let ic = self.graph.tensors[x.0].shape[1];
                let oc = self.graph.tensors[y.0].shape[1];
                let in_scale = match &self.graph.tensors[x.0].quant {
                    QuantParam::PerTensor { scale, .. } => *scale,
                    _ => 1.0,
                };
                let ws = 1.0f32 / 127.0f32;
                let mut w_data = vec![0u8; oc * ic];
                for o in 0..oc {
                    let src_c = o * *stride_c;
                    if src_c < ic { w_data[o * ic + src_c] = 127i8 as u8; }
                }
                let node_name = if n.name().is_empty() { format!("ChSubsample_{}", self.graph.nodes.len()) } else { n.name().to_string() };
                let w = self.graph.add_tensor(format!("{node_name}_w"), vec![oc, ic, 1, 1], DType::Int8, QuantParam::PerChannel { axis: 0, scales: vec![ws; oc], zps: vec![0; oc] }, TensorRole::Constant, Some(w_data));
                let b = self.graph.add_tensor(format!("{node_name}_b"), vec![oc], DType::Int32, QuantParam::PerChannel { axis: 0, scales: vec![in_scale * ws; oc], zps: vec![0; oc] }, TensorRole::Constant, Some(vec![0u8; oc * 4]));
                self.graph.add_node(node_name, GraphOp::Conv { stride: [1, 1], pads: [0, 0, 0, 0], group: 1, dilation: [1, 1], act: ActKind::None }, vec![x, w, b], vec![y]);
            }
            return Ok(true);
        }
        if let Some((x_raw, h, w, a_cnt, k_out)) = ps.nhwc_reshape_emit.get(&node_idx).cloned() {
            let x_name = self.resolve_alias(&x_raw);
            let out_cname = self.canonical_act(&n.output[0]);
            let x = self.get_act(&x_name, TensorRole::Intermediate)?;
            let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
            let n_out = h * w * a_cnt;
            self.graph.tensors[y.0].shape = vec![1, k_out, n_out];
            self.layout.transposed_3d.insert(out_cname.clone());
            let node_name = if n.name().is_empty() { format!("NhwcReshape_{}", self.graph.nodes.len()) } else { n.name().to_string() };
            if a_cnt == 1 {
                self.alias_map.insert(out_cname, x_name);
            } else {
                let x_dtype = self.graph.tensors[x.0].dtype;
                let x_quant = self.graph.tensors[x.0].quant.clone();
                let mut anchor_tids = Vec::with_capacity(a_cnt);
                for ai in 0..a_cnt {
                    anchor_tids.push(self.graph.add_tensor(format!("{node_name}_a{ai}"), vec![1, k_out, h, w], x_dtype, x_quant.clone(), TensorRole::Intermediate, None));
                }
                self.graph.add_node(format!("{node_name}_split"), GraphOp::Split { axis: 1, splits: vec![k_out; a_cnt] }, vec![x], anchor_tids.clone());
                self.graph.add_node(format!("{node_name}_interleave"), GraphOp::AtomTranspose { s_in: vec![1; a_cnt], p_in: (h * w) as u32, dst_surf_atoms: a_cnt as u32, dst_pix_offs: (0..a_cnt as u32).collect(), src_surf_atoms: Vec::new(), src_pix_offs: Vec::new() }, anchor_tids, vec![y]);
            }
            return Ok(true);
        }
        if let Some((x_raw, h_dim, d_dim, t_dim, is_t)) = ps.mha_split_emit.get(&node_idx).cloned() {
            let x_cname = self.canonical_act(&x_raw);
            let x_name = self.resolve_alias(&x_raw);
            let x = self.get_act(&x_name, TensorRole::Intermediate)?;
            let out_cname = self.canonical_act(&n.output[0]);
            let x_dtype = self.graph.tensors[x.0].dtype;
            let x_quant = self.graph.tensors[x.0].quant.clone();
            let out_q = self.qparams_of(out_cname.as_str()).ok().map(|(scale, zp)| QuantParam::PerTensor { scale, zp }).unwrap_or(x_quant);
            let mut heads = Vec::with_capacity(h_dim);
            for hi in 0..h_dim {
                heads.push(self.graph.add_tensor(format!("{out_cname}_h{hi}"), vec![1, d_dim, t_dim], x_dtype, out_q.clone(), TensorRole::Intermediate, None));
            }
            if !self.layout.transposed_3d.contains(&x_cname) && !self.layout.transposed_3d.contains(&self.canonical_act(&x_name)) {
                bail!("MHA split expects transposed_3d input for {x_raw}");
            }
            let node_name = if n.name().is_empty() { format!("MhaSplit_{}", self.graph.nodes.len()) } else { n.name().to_string() };
            self.graph.add_node(node_name, GraphOp::Split { axis: 1, splits: vec![d_dim; h_dim] }, vec![x], heads.clone());
            self.layout.multi_head.insert(out_cname, (heads, is_t));
            return Ok(true);
        }
        if let Some((tr_in_raw, t_dim, c_out)) = ps.mha_merge_emit.get(&node_idx).cloned() {
            let in_cname = self.canonical_act(&tr_in_raw);
            let out_cname = self.canonical_act(&n.output[0]);
            if let Some((heads, is_t)) = self.layout.multi_head.get(&in_cname).cloned() {
                if !is_t { bail!("MHA merge expects lazily-transposed heads for {tr_in_raw}"); }
                let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                self.graph.tensors[y.0].shape = vec![1, c_out, t_dim];
                self.layout.transposed_3d.insert(out_cname);
                let node_name = if n.name().is_empty() { format!("MhaMerge_{}", self.graph.nodes.len()) } else { n.name().to_string() };
                self.graph.add_node(node_name, GraphOp::Concat { axis: 1 }, heads, vec![y]);
                return Ok(true);
            }
        }
        if let Some((feat_raw, guide_raw, m_heads, c_head, n_text, h, w)) = ps.yw_attn_emit.get(&node_idx).cloned() {
            let feat_name = self.resolve_alias(&feat_raw);
            let guide_name = self.resolve_alias(&guide_raw);
            let feat = self.get_act(&feat_name, TensorRole::Intermediate)?;
            let guide = self.get_act(&guide_name, TensorRole::Intermediate)?;
            let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
            let node_name = if n.name().is_empty() { format!("YwAttn_{}", self.graph.nodes.len()) } else { n.name().to_string() };
            let f_dtype = self.graph.tensors[feat.0].dtype;
            let f_quant = self.graph.tensors[feat.0].quant.clone();
            let g_quant = self.graph.tensors[guide.0].quant.clone();
            let y_quant = self.graph.tensors[y.0].quant.clone();
            let mut f_heads = Vec::with_capacity(m_heads);
            let mut g_heads = Vec::with_capacity(m_heads);
            for mi in 0..m_heads {
                f_heads.push(self.graph.add_tensor(format!("{node_name}_fh{mi}"), vec![1, c_head, h, w], f_dtype, f_quant.clone(), TensorRole::Intermediate, None));
                g_heads.push(self.graph.add_tensor(format!("{node_name}_gh{mi}"), vec![1, c_head, n_text], f_dtype, g_quant.clone(), TensorRole::Intermediate, None));
            }
            self.graph.add_node(format!("{node_name}_fsplit"), GraphOp::Split { axis: 1, splits: vec![c_head; m_heads] }, vec![feat], f_heads.clone());
            self.graph.add_node(format!("{node_name}_gsplit"), GraphOp::Split { axis: 1, splits: vec![c_head; m_heads] }, vec![guide], g_heads.clone());
            let mut max_outs = Vec::with_capacity(m_heads);
            for mi in 0..m_heads {
                let mm_out = self.graph.add_tensor(format!("{node_name}_mm{mi}"), vec![1, n_text, h, w], f_dtype, y_quant.clone(), TensorRole::Intermediate, None);
                self.graph.add_node(format!("{node_name}_mm{mi}"), GraphOp::MatMul { trans_a: true, trans_b: false, scale_mul: 1.0 }, vec![g_heads[mi], f_heads[mi]], vec![mm_out]);
                let mx_out = self.graph.add_tensor(format!("{node_name}_mx{mi}"), vec![1, 1, h, w], f_dtype, y_quant.clone(), TensorRole::Intermediate, None);
                self.graph.add_node(format!("{node_name}_mx{mi}"), GraphOp::ReduceMax { axis: 1 }, vec![mm_out], vec![mx_out]);
                max_outs.push(mx_out);
            }
            self.graph.add_node(node_name, GraphOp::Concat { axis: 1 }, max_outs, vec![y]);
            return Ok(true);
        }
        if let Some((x_raw, gate_raw, m_heads, c_head)) = ps.yw_gate_emit.get(&node_idx).cloned() {
            let x_name = self.resolve_alias(&x_raw);
            let gate_name = self.resolve_alias(&gate_raw);
            let x = self.get_act(&x_name, TensorRole::Intermediate)?;
            let gate = self.get_act(&gate_name, TensorRole::Intermediate)?;
            let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
            let node_name = if n.name().is_empty() { format!("YwGate_{}", self.graph.nodes.len()) } else { n.name().to_string() };
            let c_tot = m_heads * c_head;
            let in_sc = match self.graph.tensors[gate.0].quant { QuantParam::PerTensor { scale, .. } => scale, _ => 1.0 };
            let ws = 1.0f32 / 127.0f32;
            let mut w_data = vec![0u8; c_tot * m_heads];
            for mi in 0..m_heads { for ci in 0..c_head { w_data[(mi * c_head + ci) * m_heads + mi] = 127i8 as u8; } }
            let w_tid = self.graph.add_tensor(format!("{node_name}_bw"), vec![c_tot, m_heads, 1, 1], DType::Int8, QuantParam::PerChannel { axis: 0, scales: vec![ws; c_tot], zps: vec![0; c_tot] }, TensorRole::Constant, Some(w_data));
            let b_tid = self.graph.add_tensor(format!("{node_name}_bb"), vec![c_tot], DType::Int32, QuantParam::PerChannel { axis: 0, scales: vec![in_sc * ws; c_tot], zps: vec![0; c_tot] }, TensorRole::Constant, Some(vec![0u8; c_tot * 4]));
            let mut bcast_sh = self.graph.tensors[gate.0].shape.clone();
            bcast_sh[1] = c_tot;
            let g_exp = self.graph.add_tensor(format!("{node_name}_gexp"), bcast_sh, self.graph.tensors[gate.0].dtype, self.graph.tensors[gate.0].quant.clone(), TensorRole::Intermediate, None);
            self.graph.add_node(format!("{node_name}_bcast"), GraphOp::Conv { stride: [1, 1], pads: [0, 0, 0, 0], group: 1, dilation: [1, 1], act: ActKind::None }, vec![gate, w_tid, b_tid], vec![g_exp]);
            self.graph.add_node(node_name, GraphOp::Mul, vec![x, g_exp], vec![y]);
            return Ok(true);
        }
        if let Some((x_raw, n_groups, n_bins, w_vals, h, w)) = ps.yw_dfl_emit.get(&node_idx).cloned() {
            let x_name = self.resolve_alias(&x_raw);
            let x = self.get_act(&x_name, TensorRole::Intermediate)?;
            let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
            let node_name = if n.name().is_empty() { format!("Dfl_{}", self.graph.nodes.len()) } else { n.name().to_string() };
            let dtype = self.graph.tensors[x.0].dtype;
            let x_quant = self.graph.tensors[x.0].quant.clone();
            let y_quant = self.graph.tensors[y.0].quant.clone();
            let sm_quant = QuantParam::PerTensor { scale: 1.0 / 255.0, zp: -128 };
            let mut g_ins = Vec::with_capacity(n_groups);
            for gi in 0..n_groups {
                g_ins.push(self.graph.add_tensor(format!("{node_name}_g{gi}"), vec![1, n_bins, h, w], dtype, x_quant.clone(), TensorRole::Intermediate, None));
            }
            self.graph.add_node(format!("{node_name}_split"), GraphOp::Split { axis: 1, splits: vec![n_bins; n_groups] }, vec![x], g_ins.clone());
            let w_max = w_vals.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
            let ws = w_max / 127.0;
            let w_q: Vec<u8> = w_vals.iter().map(|&v| (v / ws).round().clamp(-127.0, 127.0) as i8 as u8).collect();
            let mut g_outs = Vec::with_capacity(n_groups);
            for gi in 0..n_groups {
                let sm_out = self.graph.add_tensor(format!("{node_name}_sm{gi}"), vec![1, n_bins, h, w], dtype, sm_quant.clone(), TensorRole::Intermediate, None);
                self.graph.add_node(format!("{node_name}_sm{gi}"), GraphOp::Softmax { axis: 1 }, vec![g_ins[gi]], vec![sm_out]);
                let w_tid = self.graph.add_tensor(format!("{node_name}_w{gi}"), vec![1, n_bins, 1, 1], DType::Int8, QuantParam::PerChannel { axis: 0, scales: vec![ws], zps: vec![0] }, TensorRole::Constant, Some(w_q.clone()));
                let b_tid = self.graph.add_tensor(format!("{node_name}_b{gi}"), vec![1], DType::Int32, QuantParam::PerChannel { axis: 0, scales: vec![(1.0 / 255.0) * ws], zps: vec![0] }, TensorRole::Constant, Some(vec![0u8; 4]));
                let go = self.graph.add_tensor(format!("{node_name}_o{gi}"), vec![1, 1, h, w], dtype, y_quant.clone(), TensorRole::Intermediate, None);
                self.graph.add_node(format!("{node_name}_proj{gi}"), GraphOp::Conv { stride: [1, 1], pads: [0, 0, 0, 0], group: 1, dilation: [1, 1], act: ActKind::None }, vec![sm_out, w_tid, b_tid], vec![go]);
                g_outs.push(go);
            }
            self.graph.add_node(node_name, GraphOp::Concat { axis: 1 }, g_outs, vec![y]);
            return Ok(true);
        }
        if let Some((x_raw, gamma_name, beta_name, eps, cal_var_max)) = ps.ln_emit_at.get(&node_idx) {
            let x_cname = self.canonical_act(x_raw);
            let x_name = self.resolve_alias(x_raw);
            let mut x = self.get_act(&x_name, TensorRole::Intermediate)?;
            let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
            let out_cname = self.canonical_act(&n.output[0]);
            if self.layout.transposed_3d.contains(&x_cname) || self.layout.transposed_3d.contains(&self.canonical_act(&x_name)) {
                self.graph.tensors[y.0].shape = self.graph.tensors[x.0].shape.clone();
                self.layout.transposed_3d.insert(out_cname);
            } else {
                let xsh = self.graph.tensors[x.0].shape.clone();
                if xsh.len() == 3 && (xsh[0] == 1 || xsh[1] == 1) {
                    let (t_len, c_dim) = if xsh[0] == 1 { (xsh[1], xsh[2]) } else { (xsh[0], xsh[2]) };
                    if let Some(&cached) = self.layout.transposed_3d_cache.get(&x) {
                        x = cached;
                    } else {
                        let xt = self.graph.add_tensor(format!("{}_t3d", self.graph.tensors[x.0].name), vec![1, c_dim, t_len], self.graph.tensors[x.0].dtype, self.graph.tensors[x.0].quant.clone(), TensorRole::Intermediate, None);
                        if xsh[0] != 1 { self.graph.tensors[x.0].shape = vec![1, t_len, c_dim]; }
                        self.graph.add_node(format!("Transpose_t3d_{}", self.graph.nodes.len()), GraphOp::Transpose { perm: vec![0, 2, 1] }, vec![x], vec![xt]);
                        self.layout.transposed_3d_cache.insert(x, xt);
                        x = xt;
                    }
                    self.graph.tensors[y.0].shape = self.graph.tensors[x.0].shape.clone();
                    self.layout.transposed_3d.insert(out_cname);
                }
            }
            let gamma_f = extract_floats(self.inits[gamma_name.as_str()]);
            let beta_f = extract_floats(self.inits[beta_name.as_str()]);
            let mut g_bytes = Vec::with_capacity(gamma_f.len() * 4);
            for &v in &gamma_f {
                g_bytes.extend_from_slice(&v.to_le_bytes());
            }
            let mut b_bytes = Vec::with_capacity(beta_f.len() * 4);
            for &v in &beta_f {
                b_bytes.extend_from_slice(&v.to_le_bytes());
            }
            let node_name = if n.name().is_empty() {
                format!("LayerNorm_{}", self.graph.nodes.len())
            } else {
                format!("LayerNorm_{}", n.name())
            };
            let g_tid = self.graph.add_tensor(
                format!("{node_name}_gamma"),
                vec![gamma_f.len()],
                DType::Fp32,
                QuantParam::None,
                TensorRole::Constant,
                Some(g_bytes),
            );
            let b_tid = self.graph.add_tensor(
                format!("{node_name}_beta"),
                vec![beta_f.len()],
                DType::Fp32,
                QuantParam::None,
                TensorRole::Constant,
                Some(b_bytes),
            );
            self.graph.add_node(
                node_name,
                GraphOp::LayerNorm {
                    eps: *eps,
                    var_max: *cal_var_max,
                },
                vec![x, g_tid, b_tid],
                vec![y],
            );
            return Ok(true);
        }
        if let Some(x_raw) = ps.gelu_emit_at.get(&node_idx) {
            let x_cname = self.canonical_act(x_raw);
            let x_name = self.resolve_alias(x_raw);
            let x = self.get_act(&x_name, TensorRole::Intermediate)?;
            let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
            if self.layout.transposed_3d.contains(&x_cname) || self.layout.transposed_3d.contains(&self.canonical_act(&x_name)) {
                self.graph.tensors[y.0].shape = self.graph.tensors[x.0].shape.clone();
                self.layout.transposed_3d.insert(self.canonical_act(&n.output[0]));
            } else if self.graph.tensors[x.0].shape.len() == 4
                && self.graph.tensors[x.0].shape[3] == 1
                && self.graph.tensors[y.0].shape.len() == 3
            {
                self.graph.tensors[y.0].shape = self.graph.tensors[x.0].shape.clone();
            }
            let node_name = if n.name().is_empty() {
                format!("Gelu_{}", self.graph.nodes.len())
            } else {
                n.name().to_string()
            };
            self.graph.add_node(node_name, GraphOp::Gelu, vec![x], vec![y]);
            return Ok(true);
        }
        if let Some(x_raw) = ps.hswish_emit_at.get(&node_idx) {
            let x_name = self.resolve_alias(x_raw);
            let x = self.get_act(&x_name, TensorRole::Intermediate)?;
            let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
            let node_name = if n.name().is_empty() {
                format!("HardSwish_{}", self.graph.nodes.len())
            } else {
                n.name().to_string()
            };
            self.graph.add_node(node_name, GraphOp::HardSwish, vec![x], vec![y]);
            return Ok(true);
        }
        Ok(false)
    }
}
