//! Pure Rust end-to-end RV1126B / RK3576 (RKNPU F2/F3) backend orchestrator.
//!
//! Lowers canonicalized `Graph` IR into hardware tasks, packs weights & bias/requant
//! tables (`coefs`), splits CBUF row-window tasks (`task_split`), lays out the 4
//! contiguous DDR arenas (RegCmd, Misc, Weights, Scratch) with zero-copy Concat
//! aliasing, emits 64-bit RegCmd streams (`regcmd`) with PC task chaining, and writes
//! the final RKNN v1004 binary container (`rknn_export`).

use crate::backend::coefs::{
    align_up, coef_table_bytes, pack_biases_f3, pack_weights_f3, scale_table_bytes, ConvCoefParams,
};
use crate::backend::regcmd::{emit_regcmd_f3, lut_x_max_and_y_max, RegCmdAddrs, RegCmdOp};
use crate::backend::rknn_export::{write_rknn_v1004, RknnIoFfi};
use crate::backend::task_split::{split_tasks_f3, OpKind, SplitOpInfo, SplitTask, FEATURE_ATOMIC_SIZE};
use crate::ir::graph::{ActKind, Graph, GraphNode, GraphOp, QuantParam, TensorRole};
use crate::target::TargetSpec;
use anyhow::{bail, Context, Result};
use std::path::Path;

const ALIGN_ARENA: usize = 64;

fn nhwc_dims(shape: &[usize]) -> [u32; 4] {
    match shape.len() {
        4 => [shape[0] as u32, shape[2] as u32, shape[3] as u32, shape[1] as u32],
        2 => [shape[0] as u32, 1, 1, shape[1] as u32],
        1 => [shape[0] as u32, 1, 1, 1],
        _ => [1, 1, 1, 1],
    }
}

fn oihw_dims(shape: &[usize]) -> [u32; 4] {
    match shape.len() {
        4 => [shape[0] as u32, shape[1] as u32, shape[2] as u32, shape[3] as u32],
        2 => [shape[0] as u32, shape[1] as u32, 1, 1],
        1 => [shape[0] as u32, 1, 1, 1],
        _ => [1, 1, 1, 1],
    }
}

fn tensor_scale_zp(q: &QuantParam) -> (f32, i32) {
    match q {
        QuantParam::None => (0.0, 0),
        QuantParam::PerTensor { scale, zp } => (*scale, *zp),
        QuantParam::PerChannel { scales, zps, .. } => (
            if scales.len() == 1 { scales[0] } else { 0.0 },
            if zps.len() == 1 { zps[0] } else { 0 },
        ),
    }
}

fn fc_width(w: u32) -> u32 {
    if w == 224 {
        232
    } else {
        w
    }
}

struct CompiledOp {
    op_kind: OpKind,
    act: ActKind,
    depthwise: bool,
    padding_same: bool,
    stride_y: u32,
    stride_x: u32,
    input_index: usize,
    output_index: usize,
    add_tensor: Option<usize>,
    input_width: u32,
    input_height: u32,
    input_channels: u32,
    output_width: u32,
    output_height: u32,
    output_channels: u32,
    weights_width: u32,
    weights_height: u32,
    input_signed: bool,
    output_signed: bool,
    input_scale: f32,
    input_zp: i32,
    weights_scale: f32,
    output_scale: f32,
    output_zp: i32,
    add_b_scale: f32,
    add_b_zp: i32,
    bn_offset: u32,
    pool_kw: u32,
    pool_kh: u32,
    pool_stride: u32,
    pool_pad_top: u32,
    pool_pad_bottom: u32,
    pool_pad_left: u32,
    pool_pad_right: u32,
    pool_pad_val: i32,
    concat_inputs: Vec<usize>,
    concat_channels: Vec<u32>,
    concat_scales: Vec<f32>,
    concat_zps: Vec<i32>,
    concat_aliased: bool,
    weights: Option<Vec<u8>>,
    biases: Option<Vec<u8>>,
    weight_arena_off: u32,
    bias_arena_off: u32,
    tasks: Vec<SplitTask>,
}

impl Default for CompiledOp {
    fn default() -> Self {
        Self {
            op_kind: OpKind::Conv2d,
            act: ActKind::None,
            depthwise: false,
            padding_same: false,
            stride_y: 1,
            stride_x: 1,
            input_index: 0,
            output_index: 0,
            add_tensor: None,
            input_width: 0,
            input_height: 0,
            input_channels: 0,
            output_width: 0,
            output_height: 0,
            output_channels: 0,
            weights_width: 0,
            weights_height: 0,
            input_signed: true,
            output_signed: true,
            input_scale: 0.0,
            input_zp: 0,
            weights_scale: 0.0,
            output_scale: 0.0,
            output_zp: 0,
            add_b_scale: 0.0,
            add_b_zp: 0,
            bn_offset: 0,
            pool_kw: 0,
            pool_kh: 0,
            pool_stride: 1,
            pool_pad_top: 0,
            pool_pad_bottom: 0,
            pool_pad_left: 0,
            pool_pad_right: 0,
            pool_pad_val: 0,
            concat_inputs: Vec::new(),
            concat_channels: Vec::new(),
            concat_scales: Vec::new(),
            concat_zps: Vec::new(),
            concat_aliased: false,
            weights: None,
            biases: None,
            weight_arena_off: 0,
            bias_arena_off: 0,
            tasks: Vec::new(),
        }
    }
}

fn find_producer(ops: &[CompiledOp], tensor_idx: usize) -> Option<usize> {
    ops.iter().position(|op| op.output_index == tensor_idx)
}

fn calc_raw_output_size(op: &CompiledOp) -> usize {
    let c1 = (op.output_channels as usize).div_ceil(FEATURE_ATOMIC_SIZE as usize) * 2;
    (op.output_width as usize) * (op.output_height as usize) * c1 * (FEATURE_ATOMIC_SIZE as usize)
}

fn bytes_to_i32_vec(bytes: &[u8]) -> Vec<i32> {
    bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn write_lut_bn_record(op: &mut CompiledOp) {
    let tb = coef_table_bytes(op.depthwise, op.output_channels as usize);
    let sb = scale_table_bytes(op.output_channels as usize);
    let bn_off = align_up(tb + sb + 64, 64);
    op.bn_offset = bn_off as u32;

    let (x_max, _) = lut_x_max_and_y_max(op.act).unwrap_or((5.80, 5.80));
    let bn_ratio = (op.input_scale as f64) * (op.weights_scale as f64) * (16384.0 / x_max);
    let mut bn_shift: i32 = 0;
    while bn_shift < 14 && bn_ratio * ((1u64 << bn_shift) as f64) < 16384.0 {
        bn_shift += 1;
    }
    while bn_shift > 0 && bn_ratio * ((1u64 << bn_shift) as f64) >= 32768.0 {
        bn_shift -= 1;
    }
    let mut bn_mul = (bn_ratio * ((1u64 << bn_shift) as f64)).round() as i64;
    if bn_mul > 0x7fff {
        bn_mul = 0x7fff;
    }
    let bn_mul_u16 = bn_mul as u16;
    let sh_w = (((bn_shift & 0xff) << 8) | (bn_shift & 0xff)) as u16;

    // Fill 64B BN record for every 8-channel group, replicating bn_mul & sh_w across all 8 lanes
    let n_groups = (op.output_channels as usize).div_ceil(8).max(1);
    let total_bn_bytes = n_groups * 64;
    if let Some(bm) = op.biases.as_mut() {
        if bm.len() < bn_off + total_bn_bytes {
            bm.resize(bn_off + total_bn_bytes, 0);
        }
        bm[bn_off..bn_off + total_bn_bytes].fill(0);
        for g in 0..n_groups {
            let base = bn_off + g * 64;
            for lane in 0..8 {
                bm[base + 0x20 + lane * 2..base + 0x20 + lane * 2 + 2]
                    .copy_from_slice(&bn_mul_u16.to_le_bytes());
                bm[base + 0x30 + lane * 2..base + 0x30 + lane * 2 + 2]
                    .copy_from_slice(&sh_w.to_le_bytes());
            }
        }
    }
}

pub fn compile_graph_pure_rust(
    graph: &Graph,
    target: &TargetSpec,
    out_rknn: &Path,
    fp16_io: bool,
    pytorch_pad: bool,
) -> Result<()> {
    if !matches!(target.soc, crate::target::SocKind::Rv1126b | crate::target::SocKind::Rk3576) {
        bail!("Pure Rust backend currently targets RKNPU F2/F3 (rv1126b, rk3576); got {}", target.name);
    }

    let active: Vec<&GraphNode> = graph.nodes.iter().filter(|n| !n.dead).collect();
    let mut num_tensors = graph.tensors.len();
    let mut ops: Vec<CompiledOp> = Vec::new();

    // 1. Lower Graph IR nodes into hardware operations
    let mut i = 0usize;
    while i < active.len() {
        let node = active[i];
        match &node.op {
            GraphOp::Conv {
                stride,
                pads,
                group,
                act,
                ..
            } => {
                let in_t = &graph.tensors[node.inputs[0].0];
                let w_t = &graph.tensors[node.inputs[1].0];
                let b_t = &graph.tensors[node.inputs[2].0];
                let out_t = &graph.tensors[node.outputs[0].0];

                let in_dims = nhwc_dims(&in_t.shape);
                let out_dims = nhwc_dims(&out_t.shape);
                let w_dims = oihw_dims(&w_t.shape);

                let is_dw = *group > 1
                    && *group == w_dims[0]
                    && w_dims[1] == 1
                    && in_dims[3] > 1
                    && out_dims[3] > 1;
                let (in_scale, in_zp) = tensor_scale_zp(&in_t.quant);
                let (out_scale, out_zp) = tensor_scale_zp(&out_t.quant);
                let (wt_scale_scalar, wt_zp) = tensor_scale_zp(&w_t.quant);
                let (wt_scales_slice, wt_scale_max): (&[f32], f32) = match &w_t.quant {
                    QuantParam::PerChannel { scales, .. } if !scales.is_empty() => {
                        let mx = scales.iter().copied().fold(scales[0], f32::max);
                        (scales.as_slice(), mx)
                    }
                    _ => (&[], wt_scale_scalar),
                };

                let mut op = CompiledOp {
                    op_kind: OpKind::Conv2d,
                    act: *act,
                    depthwise: is_dw,
                    padding_same: pads.iter().any(|&p| p != 0),
                    stride_y: stride[0],
                    stride_x: stride[1],
                    input_index: node.inputs[0].0,
                    output_index: node.outputs[0].0,
                    input_height: in_dims[1],
                    input_width: in_dims[2],
                    input_channels: in_dims[3],
                    output_height: out_dims[1],
                    output_width: out_dims[2],
                    output_channels: out_dims[3],
                    weights_height: w_dims[2],
                    weights_width: w_dims[3],
                    input_signed: in_t.dtype.is_signed(),
                    output_signed: out_t.dtype.is_signed(),
                    input_scale: in_scale,
                    input_zp: in_zp,
                    weights_scale: wt_scale_max,
                    output_scale: out_scale,
                    output_zp: out_zp,
                    ..CompiledOp::default()
                };

                // If fed directly by a Concat into a 1x1 conv, widen input_channels to padded Concat total
                if let Some(prod_idx) = find_producer(&ops, op.input_index) {
                    if ops[prod_idx].op_kind == OpKind::Concat
                        && op.weights_width == 1
                        && op.weights_height == 1
                    {
                        op.input_channels = ops[prod_idx].output_channels;
                    }
                }

                let w_bytes = w_t.const_data.as_deref().context("Conv weight missing const_data")?;
                let b_bytes = b_t.const_data.as_deref().context("Conv bias missing const_data")?;
                let biases_i32 = bytes_to_i32_vec(b_bytes);

                let coef_p = ConvCoefParams {
                    in_w: in_dims[2] as usize,
                    in_h: in_dims[1] as usize,
                    in_ch: in_dims[3] as usize,
                    out_ch: out_dims[3] as usize,
                    kh: w_dims[2] as usize,
                    kw: w_dims[3] as usize,
                    stride_x: stride[1] as usize,
                    depthwise: is_dw,
                    fp16_io,
                    in_scale,
                    in_zp,
                    in_signed: in_t.dtype.is_signed(),
                    out_scale,
                    wt_scale: wt_scale_scalar,
                    wt_scales: wt_scales_slice,
                    wt_zp,
                    wt_signed: w_t.dtype.is_signed(),
                    wt_ic_g: w_dims[1] as usize,
                    weights_oihw: w_bytes,
                    biases_i32: &biases_i32,
                };
                op.weights = Some(pack_weights_f3(&coef_p));
                op.biases = Some(pack_biases_f3(&coef_p));

                // Fuse Conv2D(act=None) -> Sigmoid -> Mul(conv, sigmoid) into hardware DPU LUT SiLU
                if op.act == ActKind::None && i + 2 < active.len() {
                    if matches!(active[i + 1].op, GraphOp::Sigmoid)
                        && matches!(active[i + 2].op, GraphOp::Mul)
                        && active[i + 1].inputs[0].0 == op.output_index
                    {
                        let c_idx = op.output_index;
                        let s_idx = active[i + 1].outputs[0].0;
                        let m0 = active[i + 2].inputs[0].0;
                        let m1 = active[i + 2].inputs[1].0;
                        if (m0 == c_idx && m1 == s_idx) || (m0 == s_idx && m1 == c_idx) {
                            let mout = &graph.tensors[active[i + 2].outputs[0].0];
                            let (ms, mzp) = tensor_scale_zp(&mout.quant);
                            op.act = ActKind::Silu;
                            op.output_index = mout.id.0;
                            op.output_scale = ms;
                            op.output_zp = mzp;
                            op.output_signed = mout.dtype.is_signed();
                            write_lut_bn_record(&mut op);
                            i += 2;
                        }
                    }
                } else if lut_x_max_and_y_max(op.act).is_some() {
                    write_lut_bn_record(&mut op);
                }

                // FP16 1-ch firstconv -> insert FP16-to-INT8 conversion op
                if fp16_io
                    && !op.depthwise
                    && op.input_channels == 1
                    && op.weights_width == 3
                    && op.weights_height == 3
                    && op.stride_x == 2 && op.stride_y == 2
                {
                    let orig_out = op.output_index;
                    let fp16_tid = num_tensors;
                    num_tensors += 1;
                    op.output_index = fp16_tid;

                    let cvt = CompiledOp {
                        op_kind: OpKind::Fp16ToI8,
                        input_index: fp16_tid,
                        output_index: orig_out,
                        input_height: op.output_height,
                        input_width: op.output_width,
                        input_channels: op.output_channels,
                        output_height: op.output_height,
                        output_width: op.output_width,
                        output_channels: op.output_channels,
                        output_zp: op.output_zp,
                        output_scale: op.output_scale,
                        output_signed: op.output_signed,
                        ..CompiledOp::default()
                    };
                    ops.push(op);
                    ops.push(cvt);
                } else {
                    ops.push(op);
                }
            }
            GraphOp::MaxPool {
                kernel,
                stride,
                pads,
            } => {
                let in_t = &graph.tensors[node.inputs[0].0];
                let out_t = &graph.tensors[node.outputs[0].0];
                let in_dims = nhwc_dims(&in_t.shape);
                let out_dims = nhwc_dims(&out_t.shape);
                let (in_scale, in_zp) = tensor_scale_zp(&in_t.quant);
                let (out_scale, out_zp) = tensor_scale_zp(&out_t.quant);
                let padding_same = pads.iter().any(|&p| p != 0);
                let pool_kh = kernel[0];
                let pool_kw = kernel[1];
                let pool_stride = stride[1];
                let (pad_l, pad_r, pad_t, pad_b) = if padding_same {
                    let pw = (((out_dims[2] - 1) * pool_stride + pool_kw) as i32 - in_dims[2] as i32).max(0) as u32;
                    let ph = (((out_dims[1] - 1) * pool_stride + pool_kh) as i32 - in_dims[1] as i32).max(0) as u32;
                    let pl = pw / 2;
                    let pt = ph / 2;
                    (pl, pw - pl, pt, ph - pt)
                } else {
                    (0, 0, 0, 0)
                };
                ops.push(CompiledOp {
                    op_kind: OpKind::MaxPool,
                    input_index: node.inputs[0].0,
                    output_index: node.outputs[0].0,
                    input_height: in_dims[1],
                    input_width: in_dims[2],
                    input_channels: in_dims[3],
                    output_height: out_dims[1],
                    output_width: out_dims[2],
                    output_channels: out_dims[3],
                    input_signed: in_t.dtype.is_signed(),
                    output_signed: out_t.dtype.is_signed(),
                    input_scale: in_scale,
                    input_zp: in_zp,
                    output_scale: out_scale,
                    output_zp: out_zp,
                    pool_kw,
                    pool_kh,
                    pool_stride,
                    pool_pad_left: pad_l,
                    pool_pad_right: pad_r,
                    pool_pad_top: pad_t,
                    pool_pad_bottom: pad_b,
                    pool_pad_val: 0x7ff80,
                    ..CompiledOp::default()
                });
            }
            GraphOp::Concat { .. } => {
                let in0 = &graph.tensors[node.inputs[0].0];
                let out_t = &graph.tensors[node.outputs[0].0];
                let in_dims = nhwc_dims(&in0.shape);
                let out_dims = nhwc_dims(&out_t.shape);
                let (in_scale, in_zp) = tensor_scale_zp(&in0.quant);
                let (out_scale, out_zp) = tensor_scale_zp(&out_t.quant);

                let mut concat_inputs = Vec::with_capacity(node.inputs.len());
                let mut concat_channels = Vec::with_capacity(node.inputs.len());
                let mut concat_scales = Vec::with_capacity(node.inputs.len());
                let mut concat_zps = Vec::with_capacity(node.inputs.len());
                let mut total_phys_ch = 0u32;
                for &inp in &node.inputs {
                    let d = nhwc_dims(&graph.tensors[inp.0].shape);
                    let (cs, cz) = tensor_scale_zp(&graph.tensors[inp.0].quant);
                    concat_inputs.push(inp.0);
                    concat_channels.push(d[3]);
                    concat_scales.push(cs);
                    concat_zps.push(cz);
                    total_phys_ch += align_up(d[3] as usize, FEATURE_ATOMIC_SIZE as usize) as u32;
                }
                let need_concat_req = concat_scales
                    .iter()
                    .zip(concat_zps.iter())
                    .any(|(&cs, &cz)| (cs - out_scale).abs() > 1e-6 || cz != out_zp);
                let concat_bm = if need_concat_req {
                    let mut bm = vec![0u8; concat_zps.len() * 64];
                    for (bk, &cz) in concat_zps.iter().enumerate() {
                        let alu: i32 = -cz;
                        bm[bk * 64..bk * 64 + 4].copy_from_slice(&alu.to_le_bytes());
                        bm[bk * 64 + 0x10..bk * 64 + 0x14].copy_from_slice(&alu.to_le_bytes());
                        bm[bk * 64 + 0x20..bk * 64 + 0x22].copy_from_slice(&1u16.to_le_bytes());
                        bm[bk * 64 + 0x30..bk * 64 + 0x32].copy_from_slice(&0u16.to_le_bytes());
                    }
                    Some(bm)
                } else {
                    None
                };
                ops.push(CompiledOp {
                    op_kind: OpKind::Concat,
                    biases: concat_bm,
                    input_index: node.inputs[0].0,
                    output_index: node.outputs[0].0,
                    input_height: in_dims[1],
                    input_width: in_dims[2],
                    input_channels: in_dims[3],
                    output_height: out_dims[1],
                    output_width: out_dims[2],
                    output_channels: total_phys_ch,
                    input_signed: in0.dtype.is_signed(),
                    output_signed: out_t.dtype.is_signed(),
                    input_scale: in_scale,
                    input_zp: in_zp,
                    output_scale: out_scale,
                    output_zp: out_zp,
                    concat_inputs,
                    concat_channels,
                    concat_scales,
                    concat_zps,
                    ..CompiledOp::default()
                });
            }
            GraphOp::ResizeNearest { .. } => {
                let in_t = &graph.tensors[node.inputs[0].0];
                let out_t = &graph.tensors[node.outputs[0].0];
                let in_dims = nhwc_dims(&in_t.shape);
                let out_dims = nhwc_dims(&out_t.shape);
                let (in_scale, in_zp) = tensor_scale_zp(&in_t.quant);
                let (out_scale, out_zp) = tensor_scale_zp(&out_t.quant);
                ops.push(CompiledOp {
                    op_kind: OpKind::Resize,
                    input_index: node.inputs[0].0,
                    output_index: node.outputs[0].0,
                    input_height: in_dims[1],
                    input_width: in_dims[2],
                    input_channels: in_dims[3],
                    output_height: out_dims[1],
                    output_width: out_dims[2],
                    output_channels: out_dims[3],
                    input_signed: in_t.dtype.is_signed(),
                    output_signed: out_t.dtype.is_signed(),
                    input_scale: in_scale,
                    input_zp: in_zp,
                    output_scale: out_scale,
                    output_zp: out_zp,
                    ..CompiledOp::default()
                });
            }
            GraphOp::Add => {
                let t0 = &graph.tensors[node.inputs[0].0];
                let t1 = &graph.tensors[node.inputs[1].0];
                let tout = &graph.tensors[node.outputs[0].0];
                let (s0, z0) = tensor_scale_zp(&t0.quant);
                let (s1, z1) = tensor_scale_zp(&t1.quant);
                let (ta, sa, za, tb, sb, zb) = if s0 > s1 {
                    (t1, s1, z1, t0, s0, z0)
                } else {
                    (t0, s0, z0, t1, s1, z1)
                };
                let (sout, zout) = tensor_scale_zp(&tout.quant);
                let ta_dims = nhwc_dims(&ta.shape);
                let out_dims = nhwc_dims(&tout.shape);

                let mut bm = vec![0u8; 64];
                let alu_a: i32 = -za;
                let ratio_a = 16384.0 * ((sa as f64) / (sb as f64));
                let mut sh_a: i32 = 0;
                while sh_a < 15 && ratio_a * ((1u64 << sh_a) as f64) < 16384.0 {
                    sh_a += 1;
                }
                while sh_a > 0 && ratio_a * ((1u64 << sh_a) as f64) >= 32768.0 {
                    sh_a -= 1;
                }
                let mut mul_a = (ratio_a * ((1u64 << sh_a) as f64)).round() as i64;
                if mul_a > 0x7fff {
                    mul_a = 0x7fff;
                }
                let mul_a_u16 = mul_a as u16;
                let sh_w = (((sh_a & 0xff) << 8) | (sh_a & 0xff)) as u16;
                bm[0x00..0x04].copy_from_slice(&alu_a.to_le_bytes());
                bm[0x10..0x14].copy_from_slice(&alu_a.to_le_bytes());
                bm[0x20..0x22].copy_from_slice(&mul_a_u16.to_le_bytes());
                bm[0x30..0x32].copy_from_slice(&sh_w.to_le_bytes());

                ops.push(CompiledOp {
                    op_kind: OpKind::Add,
                    input_index: ta.id.0,
                    add_tensor: Some(tb.id.0),
                    output_index: tout.id.0,
                    input_height: ta_dims[1],
                    input_width: ta_dims[2],
                    input_channels: ta_dims[3],
                    output_height: out_dims[1],
                    output_width: out_dims[2],
                    output_channels: out_dims[3],
                    input_signed: ta.dtype.is_signed(),
                    output_signed: tout.dtype.is_signed(),
                    input_scale: sa,
                    input_zp: za,
                    output_scale: sout,
                    output_zp: zout,
                    add_b_scale: sb,
                    add_b_zp: zb,
                    biases: Some(bm),
                    ..CompiledOp::default()
                });
            }
            GraphOp::ConvTranspose {
                stride,
                pads,
                act,
                ..
            } => {
                let in_t = &graph.tensors[node.inputs[0].0];
                let w_t = &graph.tensors[node.inputs[1].0];
                let b_t = &graph.tensors[node.inputs[2].0];
                let out_t = &graph.tensors[node.outputs[0].0];

                let in_dims = nhwc_dims(&in_t.shape);
                let out_dims = nhwc_dims(&out_t.shape);
                // ONNX ConvTranspose weight is [IC, OC, KH, KW]
                let w_ic = w_t.shape[0];
                let w_oc = w_t.shape[1];
                let w_kh = w_t.shape[2];
                let w_kw = w_t.shape[3];

                let (in_scale, in_zp) = tensor_scale_zp(&in_t.quant);
                let (out_scale, out_zp) = tensor_scale_zp(&out_t.quant);
                let (wt_scale_scalar, wt_zp) = tensor_scale_zp(&w_t.quant);
                let (wt_scales_slice, wt_scale_max): (&[f32], f32) = match &w_t.quant {
                    QuantParam::PerChannel { scales, .. } if !scales.is_empty() => {
                        let mx = scales.iter().copied().fold(scales[0], f32::max);
                        (scales.as_slice(), mx)
                    }
                    _ => (&[], wt_scale_scalar),
                };

                // Transpose [IC, OC, KH, KW] -> [OC, IC, KH, KW] with 180-deg spatial flip
                let w_raw = w_t.const_data.as_deref().context("ConvTranspose weight missing const_data")?;
                let mut w_oihw = vec![0u8; w_oc * w_ic * w_kh * w_kw];
                for ic in 0..w_ic {
                    for oc in 0..w_oc {
                        for ky in 0..w_kh {
                            for kx in 0..w_kw {
                                let src = ((ic * w_oc + oc) * w_kh + ky) * w_kw + kx;
                                let dst = ((oc * w_ic + ic) * w_kh + (w_kh - 1 - ky)) * w_kw
                                    + (w_kw - 1 - kx);
                                w_oihw[dst] = w_raw[src];
                            }
                        }
                    }
                }
                let b_bytes = b_t.const_data.as_deref().context("ConvTranspose bias missing const_data")?;
                let biases_i32 = bytes_to_i32_vec(b_bytes);

                let mut op = CompiledOp {
                    op_kind: OpKind::ConvTranspose,
                    act: *act,
                    depthwise: false,
                    padding_same: pads.iter().any(|&p| p != 0),
                    stride_y: stride[0],
                    stride_x: stride[1],
                    input_index: node.inputs[0].0,
                    output_index: node.outputs[0].0,
                    input_height: in_dims[1],
                    input_width: in_dims[2],
                    input_channels: in_dims[3],
                    output_height: out_dims[1],
                    output_width: out_dims[2],
                    output_channels: out_dims[3],
                    weights_height: w_kh as u32,
                    weights_width: w_kw as u32,
                    input_signed: in_t.dtype.is_signed(),
                    output_signed: out_t.dtype.is_signed(),
                    input_scale: in_scale,
                    input_zp: in_zp,
                    weights_scale: wt_scale_max,
                    output_scale: out_scale,
                    output_zp: out_zp,
                    ..CompiledOp::default()
                };

                let coef_p = ConvCoefParams {
                    in_w: in_dims[2] as usize,
                    in_h: in_dims[1] as usize,
                    in_ch: in_dims[3] as usize,
                    out_ch: out_dims[3] as usize,
                    kh: w_kh,
                    kw: w_kw,
                    stride_x: stride[1] as usize,
                    depthwise: false,
                    fp16_io: false,
                    in_scale,
                    in_zp,
                    in_signed: in_t.dtype.is_signed(),
                    out_scale,
                    wt_scale: wt_scale_scalar,
                    wt_scales: wt_scales_slice,
                    wt_zp,
                    wt_signed: w_t.dtype.is_signed(),
                    wt_ic_g: w_ic,
                    weights_oihw: &w_oihw,
                    biases_i32: &biases_i32,
                };
                op.weights = Some(pack_weights_f3(&coef_p));
                op.biases = Some(pack_biases_f3(&coef_p));
                if lut_x_max_and_y_max(op.act).is_some() {
                    write_lut_bn_record(&mut op);
                }
                ops.push(op);
            }
            GraphOp::Mul => {
                let t0 = &graph.tensors[node.inputs[0].0];
                let t1 = &graph.tensors[node.inputs[1].0];
                let tout = &graph.tensors[node.outputs[0].0];
                let d0 = nhwc_dims(&t0.shape);
                let d1 = nhwc_dims(&t1.shape);
                // Put spatial [1, C, H, W] as input A and broadcast [1, C, 1, 1] as input B
                let (ta, tb) = if d0[1] * d0[2] >= d1[1] * d1[2] {
                    (t0, t1)
                } else {
                    (t1, t0)
                };
                let (sa, za) = tensor_scale_zp(&ta.quant);
                let (sb, zb) = tensor_scale_zp(&tb.quant);
                let (sout, zout) = tensor_scale_zp(&tout.quant);
                let ta_dims = nhwc_dims(&ta.shape);
                let out_dims = nhwc_dims(&tout.shape);

                let mut bm = vec![0u8; 64];
                let alu_a: i32 = -za;
                bm[0x00..0x04].copy_from_slice(&alu_a.to_le_bytes());
                bm[0x10..0x14].copy_from_slice(&alu_a.to_le_bytes());
                bm[0x20..0x22].copy_from_slice(&1u16.to_le_bytes());
                bm[0x30..0x32].copy_from_slice(&0u16.to_le_bytes());

                ops.push(CompiledOp {
                    op_kind: OpKind::Mul,
                    input_index: ta.id.0,
                    add_tensor: Some(tb.id.0),
                    output_index: tout.id.0,
                    input_height: ta_dims[1],
                    input_width: ta_dims[2],
                    input_channels: ta_dims[3],
                    output_height: out_dims[1],
                    output_width: out_dims[2],
                    output_channels: out_dims[3],
                    input_signed: ta.dtype.is_signed(),
                    output_signed: tout.dtype.is_signed(),
                    input_scale: sa,
                    input_zp: za,
                    output_scale: sout,
                    output_zp: zout,
                    add_b_scale: sb,
                    add_b_zp: zb,
                    biases: Some(bm),
                    ..CompiledOp::default()
                });
            }
            other => bail!("Operator {:?} was not canonicalized before backend lowering", other),
        }
        i += 1;
    }

    // 2. Insert on-demand DPU EW LUT upload tasks whenever the active LUT kind changes
    {
        let mut with_luts: Vec<CompiledOp> = Vec::with_capacity(ops.len() + 8);
        let mut active_lut: Option<ActKind> = None;
        for op in ops {
            if lut_x_max_and_y_max(op.act).is_some() && active_lut != Some(op.act) {
                let scratch_idx = op.output_index;
                with_luts.push(CompiledOp {
                    op_kind: OpKind::LutInit,
                    act: op.act,
                    input_index: scratch_idx,
                    output_index: scratch_idx,
                    input_width: 1,
                    input_height: 1,
                    input_channels: 16,
                    output_width: 1,
                    output_height: 1,
                    output_channels: 16,
                    ..CompiledOp::default()
                });
                active_lut = Some(op.act);
            }
            with_luts.push(op);
        }
        ops = with_luts;
    }

    // 3. Allocate scratch tensor buffers & perform zero-copy Concat aliasing
    struct ScratchBuf {
        size: usize,
        arena_off: Option<u32>,
    }
    let mut scratch_bufs: Vec<ScratchBuf> = Vec::new();
    let mut tensor_buf: Vec<Option<usize>> = vec![None; num_tensors];
    let mut tensor_offsets: Vec<u32> = vec![0; num_tensors];

    let mut create_tensor = |idx: usize, size: usize| {
        if tensor_buf[idx].is_none() {
            let id = scratch_bufs.len();
            scratch_bufs.push(ScratchBuf {
                size,
                arena_off: None,
            });
            tensor_buf[idx] = Some(id);
        }
    };

    // Input tensors
    for op in &ops {
        if op.op_kind == OpKind::LutInit {
            continue;
        }
        if op.op_kind == OpKind::Concat {
            for k in 0..op.concat_inputs.len() {
                let c1 = (op.concat_channels[k] as usize).div_ceil(FEATURE_ATOMIC_SIZE as usize) * 2;
                let sz = (op.input_width as usize)
                    * (op.input_height as usize)
                    * c1
                    * (FEATURE_ATOMIC_SIZE as usize);
                create_tensor(op.concat_inputs[k], sz);
            }
        } else {
            let input_size = if !op.depthwise
                && op.input_channels == 3
                && op.weights_width == 4
                && op.weights_height == 4
                && op.stride_x == 4 && op.stride_y == 4
                && (op.input_width % 16 == 0)
                && (op.input_height % 4 == 0)
            {
                (op.input_width as usize) * (op.input_height as usize) * 3
            } else if !op.depthwise
                && op.input_channels <= 4
                && op.weights_width == 3
                && op.weights_height == 3
                && op.stride_x == 2 && op.stride_y == 2
                && op.input_width == 224
                && op.input_height == 224
            {
                (fc_width(op.input_width) as usize)
                    * (op.input_height as usize)
                    * (op.input_channels as usize)
            } else {
                let c1 = (op.input_channels as usize).div_ceil(FEATURE_ATOMIC_SIZE as usize) * 2;
                (op.input_width as usize)
                    * (op.input_height as usize)
                    * c1
                    * (FEATURE_ATOMIC_SIZE as usize)
            };
            create_tensor(op.input_index, input_size);
        }
    }

    // Output tensors
    for op in &ops {
        if op.op_kind == OpKind::LutInit {
            continue;
        }
        create_tensor(op.output_index, calc_raw_output_size(op));
    }

    // Zero-copy Concat buffer aliasing
    for idx in 0..ops.len() {
        if ops[idx].op_kind != OpKind::Concat {
            continue;
        }
        let mut ok = true;
        let n_in = ops[idx].concat_inputs.len();
        for k in 0..n_in {
            let in_idx = ops[idx].concat_inputs[k];
            let same_q = (ops[idx].concat_scales[k] - ops[idx].output_scale).abs() <= 1e-6
                && ops[idx].concat_zps[k] == ops[idx].output_zp;
            if !same_q || find_producer(&ops, in_idx).is_none() || tensor_offsets[in_idx] != 0 {
                ok = false;
                break;
            }
            for j in 0..k {
                if ops[idx].concat_inputs[j] == in_idx {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }
        }
        if !ok {
            continue;
        }
        let out_buf = tensor_buf[ops[idx].output_index];
        let oh = ops[idx].output_height;
        let ow = ops[idx].output_width;
        let mut ch_off = 0u32;
        for k in 0..n_in {
            let in_idx = ops[idx].concat_inputs[k];
            tensor_buf[in_idx] = out_buf;
            tensor_offsets[in_idx] = ch_off * oh * ow;
            ch_off += align_up(ops[idx].concat_channels[k] as usize, FEATURE_ATOMIC_SIZE as usize) as u32;
        }
        ops[idx].concat_aliased = true;
    }

    // 4. Split CBUF tasks for every non-aliased op
    for op in &mut ops {
        if op.concat_aliased {
            continue;
        }
        let info = SplitOpInfo {
            op_kind: op.op_kind,
            input_width: op.input_width,
            input_height: op.input_height,
            input_channels: op.input_channels,
            output_width: op.output_width,
            output_height: op.output_height,
            output_channels: op.output_channels,
            weights_width: op.weights_width,
            weights_height: op.weights_height,
            stride_y: op.stride_y,
            stride_x: op.stride_x,
            padding_same: op.padding_same,
            depthwise: op.depthwise,
            pytorch_pad,
            pool_kw: op.pool_kw,
            pool_stride: op.pool_stride,
            pool_pad_top: op.pool_pad_top,
            pool_pad_bottom: op.pool_pad_bottom,
            pool_pad_left: op.pool_pad_left,
            pool_pad_right: op.pool_pad_right,
            concat_channels: op.concat_channels.clone(),
        };
        op.tasks = split_tasks_f3(&info, target);
    }

    let num_ops = ops.len();
    let make_regcmd_op = |op: &CompiledOp, op_i: usize| RegCmdOp {
        op_kind: op.op_kind,
        act: op.act,
        depthwise: op.depthwise,
        input_width: op.input_width,
        input_height: op.input_height,
        input_channels: op.input_channels,
        output_width: op.output_width,
        output_height: op.output_height,
        output_channels: op.output_channels,
        weights_width: op.weights_width,
        weights_height: op.weights_height,
        stride_y: op.stride_y,
            stride_x: op.stride_x,
        input_signed: op.input_signed,
        output_signed: op.output_signed,
        input_scale: op.input_scale,
        input_zp: op.input_zp,
        weights_scale: op.weights_scale,
        output_scale: op.output_scale,
        output_zp: op.output_zp,
        add_b_scale: op.add_b_scale,
        add_b_zp: op.add_b_zp,
        bn_offset: op.bn_offset,
        pool_kw: op.pool_kw,
        pool_kh: op.pool_kh,
        pool_stride: op.pool_stride,
        pool_pad_val: op.pool_pad_val,
        concat_channels: op.concat_channels.clone(),
        concat_scales: op.concat_scales.clone(),
        concat_zps: op.concat_zps.clone(),
        fp16_io,
        is_last_op: op_i + 1 == num_ops,
    };

    // 5. Pass A: measure per-task packed RegCmd lengths & offsets
    let mut task_packed: Vec<u32> = Vec::new();
    let mut task_offs: Vec<u32> = Vec::new();
    let mut total_u64: u32 = 0;
    let dummy_addrs = RegCmdAddrs {
        input_addr: 0,
        input_b_addr: 0,
        output_addr: 0,
        weight_addr: 0,
        bias_addr: 0,
    };
    for (op_i, op) in ops.iter().enumerate() {
        if op.tasks.is_empty() {
            continue;
        }
        let rop = make_regcmd_op(op, op_i);
        for task in &op.tasks {
            let raw_u64 = emit_regcmd_f3(&rop, task, &dummy_addrs).len() as u32;
            let need = if matches!(op.op_kind, OpKind::Conv2d | OpKind::ConvTranspose) {
                raw_u64
            } else {
                raw_u64 + 3
            };
            let packed = ((need + 1) / 2) * 2;
            task_offs.push(total_u64 * 8);
            task_packed.push(packed);
            total_u64 += packed;
        }
    }
    let total_tasks = task_packed.len();
    let regcmd_size = align_up((total_u64 as usize) * 8, ALIGN_ARENA) as u32;

    // 6. Pass B: lay out Misc (biases / scalar BRDMA records) arena
    let mut misc_cursor: u32 = 0;
    let mut misc_slices: Vec<(u32, usize)> = Vec::new(); // (arena_off, msz)
    for op in &mut ops {
        if let Some(bm) = &op.biases {
            let msz = if op.bn_offset > 0 {
                bm.len()
            } else {
                let used_misc = align_up(
                    coef_table_bytes(op.depthwise, op.output_channels as usize)
                        + scale_table_bytes(op.output_channels as usize)
                        + 64,
                    64,
                ) + 64;
                used_misc.min(bm.len())
            };
            op.bias_arena_off = regcmd_size + misc_cursor;
            misc_slices.push((op.bias_arena_off, msz));
            misc_cursor += align_up(msz, ALIGN_ARENA) as u32;
        }
    }
    let misc_size = align_up(misc_cursor as usize, ALIGN_ARENA) as u32;

    // 7. Pass C: lay out Weights arena
    let mut wt_cursor: u32 = 0;
    for op in &mut ops {
        if let Some(wm) = &op.weights {
            op.weight_arena_off = regcmd_size + misc_size + wt_cursor;
            wt_cursor += align_up(wm.len(), ALIGN_ARENA) as u32;
        }
    }
    let weight_size = align_up(wt_cursor as usize, ALIGN_ARENA) as u32;
    let scratch_offset = regcmd_size + misc_size + weight_size;

    // 8. Pass D: lay out Scratch arena (use linear-scan best-fit liveness reuse when raw > 16 MB)
    let mut raw_scr_total: usize = 0;
    {
        let mut seen = vec![false; scratch_bufs.len()];
        for idx in 0..num_tensors {
            if let Some(buf_id) = tensor_buf[idx] {
                if !seen[buf_id] {
                    seen[buf_id] = true;
                    raw_scr_total += align_up(scratch_bufs[buf_id].size, ALIGN_ARENA);
                }
            }
        }
    }
    let internal_size: u32 = if raw_scr_total <= 16 * 1024 * 1024 {
        let mut scr_cursor: u32 = 0;
        for idx in 0..num_tensors {
            if let Some(buf_id) = tensor_buf[idx] {
                if scratch_bufs[buf_id].arena_off.is_none() {
                    scratch_bufs[buf_id].arena_off = Some(scratch_offset + scr_cursor);
                    scr_cursor += align_up(scratch_bufs[buf_id].size, ALIGN_ARENA) as u32;
                }
            }
        }
        align_up(scr_cursor as usize, ALIGN_ARENA) as u32
    } else {
        // Compute [first_op, last_op] live intervals for each unique ScratchBuf
        let n_bufs = scratch_bufs.len();
        let mut first_use = vec![usize::MAX; n_bufs];
        let mut last_use = vec![0usize; n_bufs];
        let mut mark = |tidx: usize, step: usize| {
            if let Some(bid) = tensor_buf[tidx] {
                first_use[bid] = first_use[bid].min(step);
                last_use[bid] = last_use[bid].max(step);
            }
        };
        for &inp in &graph.inputs {
            mark(inp.0, 0);
        }
        for (op_i, op) in ops.iter().enumerate() {
            if op.op_kind == OpKind::LutInit {
                continue;
            }
            if op.op_kind == OpKind::Concat {
                for &ci in &op.concat_inputs {
                    mark(ci, op_i);
                }
            } else {
                mark(op.input_index, op_i);
                if let Some(bi) = op.add_tensor {
                    mark(bi, op_i);
                }
            }
            mark(op.output_index, op_i);
        }
        let end_step = ops.len() + 1;
        for &out in &graph.outputs {
            mark(out.0, end_step);
        }

        let mut order: Vec<usize> = (0..n_bufs)
            .filter(|&bid| first_use[bid] != usize::MAX)
            .collect();
        order.sort_by(|&a, &b| {
            first_use[a]
                .cmp(&first_use[b])
                .then_with(|| scratch_bufs[b].size.cmp(&scratch_bufs[a].size))
        });

        // Active allocations: (start_off, aligned_size, last_use)
        let mut active_allocs: Vec<(u32, u32, usize)> = Vec::new();
        let mut peak: u32 = 0;
        for bid in order {
            let start_t = first_use[bid];
            let end_t = last_use[bid];
            let sz = align_up(scratch_bufs[bid].size, ALIGN_ARENA) as u32;
            // Keep only intervals overlapping [start_t, end_t]
            let mut busy: Vec<(u32, u32)> = active_allocs
                .iter()
                .filter(|&&(_, _, lu)| lu >= start_t)
                .map(|&(off, s, _)| (off, off + s))
                .collect();
            busy.sort_by_key(|&(s, _)| s);
            // Find lowest gap >= sz (best-fit / first-fit)
            let mut cand: u32 = 0;
            for (bs, be) in busy {
                if cand + sz <= bs {
                    break;
                }
                if be > cand {
                    cand = be;
                }
            }
            scratch_bufs[bid].arena_off = Some(scratch_offset + cand);
            active_allocs.push((cand, sz, end_t));
            peak = peak.max(cand + sz);
        }
        align_up(peak as usize, ALIGN_ARENA) as u32
    };

    let tensor_addr = |idx: usize| -> u32 {
        let buf_id = tensor_buf[idx].expect("tensor must have allocated scratch buffer");
        scratch_bufs[buf_id].arena_off.expect("scratch buffer must have arena_off")
            + tensor_offsets[idx]
    };

    // 9. Emit final RegCmd buffer with Arena-relative addresses + PC task chaining + 40B task descriptors
    let mut regcmd_buf = vec![0u8; regcmd_size as usize];
    let task_size = align_up(total_tasks * 40, ALIGN_ARENA);
    let mut tasks_buf = vec![0u8; task_size];

    let mut g = 0usize;
    for (op_i, op) in ops.iter().enumerate() {
        if op.tasks.is_empty() {
            continue;
        }
        let rop = make_regcmd_op(op, op_i);
        let addrs = RegCmdAddrs {
            input_addr: tensor_addr(op.input_index),
            input_b_addr: op.add_tensor.map(&tensor_addr).unwrap_or(0),
            output_addr: tensor_addr(op.output_index),
            weight_addr: op.weight_arena_off,
            bias_addr: op.bias_arena_off,
        };
        let en_mask: u32 = match op.op_kind {
            OpKind::MaxPool => 0x60,
            OpKind::Concat | OpKind::Resize | OpKind::LutInit | OpKind::Add | OpKind::Mul | OpKind::Fp16ToI8 => {
                0x18
            }
            OpKind::Conv2d | OpKind::ConvTranspose => 0x1d,
        };
        let imask: u32 = if op.op_kind == OpKind::MaxPool {
            0xC00
        } else {
            0x300
        };

        for task in &op.tasks {
            let task_addrs = if op.op_kind == OpKind::Concat {
                RegCmdAddrs {
                    input_addr: tensor_addr(op.concat_inputs[task.num as usize]),
                    ..addrs
                }
            } else {
                addrs
            };
            let mut regs = emit_regcmd_f3(&rop, task, &task_addrs);
            let raw_u64 = regs.len();
            let packed = task_packed[g] as usize;
            regs.resize(packed, 0);

            let next_addr: u32 = if g + 1 < total_tasks {
                task_offs[g + 1]
            } else {
                0
            };
            let next_amt: u32 = if g + 1 < total_tasks {
                task_packed[g + 1] / 2 - 1
            } else {
                0
            };

            for e in 0..raw_u64 {
                let etgt = ((regs[e] >> 48) & 0xffff) as u16;
                let ereg = (regs[e] & 0xffff) as u16;
                let is_open = (etgt == 0x81 && ereg == 0x08)
                    || ereg == 0x1008
                    || ereg == 0x3008
                    || ereg == 0x4008
                    || ereg == 0x5008;
                if !is_open {
                    continue;
                }
                if e + 3 < packed {
                    regs[e] = (0x0101u64 << 48) | ((next_addr as u64) << 16) | 0x0010;
                    regs[e + 1] = (0x0101u64 << 48) | ((next_amt as u64) << 16) | 0x0014;
                    regs[e + 2] = 0x0041u64 << 48;
                    regs[e + 3] = (0x0081u64 << 48) | ((en_mask as u64) << 16) | 0x0008;
                }
                break;
            }

            let dst_off = task_offs[g] as usize;
            for (k, &w) in regs.iter().enumerate() {
                regcmd_buf[dst_off + k * 8..dst_off + k * 8 + 8].copy_from_slice(&w.to_le_bytes());
            }

            // 40-byte rknn_task_desc
            let td = &mut tasks_buf[g * 40..(g + 1) * 40];
            let regcfg_amount = if packed > 4 { (packed - 4) as u32 } else { packed as u32 };
            td[0..4].copy_from_slice(&0u32.to_le_bytes()); // flags
            td[4..8].copy_from_slice(&((op_i + 1) as u32).to_le_bytes()); // op_idx (1-based)
            td[8..12].copy_from_slice(&en_mask.to_le_bytes()); // enable_mask
            td[12..16].copy_from_slice(&imask.to_le_bytes()); // int_mask
            td[16..20].copy_from_slice(&0x1FFFFu32.to_le_bytes()); // int_clear
            td[20..24].copy_from_slice(&0u32.to_le_bytes()); // int_status
            td[24..28].copy_from_slice(&regcfg_amount.to_le_bytes()); // regcfg_amount
            td[28..32].copy_from_slice(&0u32.to_le_bytes()); // regcfg_offset
            td[32..40].copy_from_slice(&(task_offs[g] as u64).to_le_bytes()); // regcmd_addr

            g += 1;
        }
    }

    // 10. Assemble contiguous Misc and Weights buffers
    let mut misc_buf = vec![0u8; (misc_size as usize).max(64)];
    let mut m_idx = 0usize;
    for op in &ops {
        if let Some(bm) = &op.biases {
            let (arena_off, msz) = misc_slices[m_idx];
            let dst_off = (arena_off - regcmd_size) as usize;
            misc_buf[dst_off..dst_off + msz].copy_from_slice(&bm[..msz]);
            m_idx += 1;
        }
    }
    let misc_slice = &misc_buf[..misc_size as usize];

    let mut wt_buf = vec![0u8; (weight_size as usize).max(64)];
    for op in &ops {
        if let Some(wm) = &op.weights {
            let dst_off = (op.weight_arena_off - regcmd_size - misc_size) as usize;
            wt_buf[dst_off..dst_off + wm.len()].copy_from_slice(wm);
        }
    }
    let wt_slice = &wt_buf[..weight_size as usize];

    // 11. Build I/O metadata list (external inputs and outputs in tensor index order)
    let mut is_produced = vec![false; num_tensors];
    let mut is_consumed = vec![false; num_tensors];
    for node in &active {
        for &inp in &node.inputs {
            if graph.tensors[inp.0].role != TensorRole::Constant {
                is_consumed[inp.0] = true;
            }
        }
        if matches!(node.op, GraphOp::Conv { .. }) {
            is_consumed[node.inputs[0].0] = true;
        }
        is_produced[node.outputs[0].0] = true;
    }

    let mut io_list: Vec<RknnIoFfi> = Vec::new();
    for idx in 0..graph.tensors.len() {
        let is_in = is_consumed[idx] && !is_produced[idx];
        let is_out = is_produced[idx] && !is_consumed[idx];
        if !is_in && !is_out {
            continue;
        }
        let t = &graph.tensors[idx];
        let dims = nhwc_dims(&t.shape);
        let (scale, zp) = tensor_scale_zp(&t.quant);
        let is_tight_rgb = is_in
            && ops.iter().any(|op| {
                op.op_kind == OpKind::Conv2d
                    && !op.depthwise
                    && op.input_channels == 3
                    && op.weights_width == 4
                    && op.weights_height == 4
                    && op.stride_x == 4 && op.stride_y == 4
                    && op.input_index == idx
            });
        let abs_off = tensor_addr(idx);
        let scratch_off = abs_off - scratch_offset;
        let byte_size = if is_tight_rgb {
            dims[1] * dims[2] * 3
        } else {
            let c1 = dims[3].div_ceil(FEATURE_ATOMIC_SIZE);
            c1 * dims[1] * dims[2] * FEATURE_ATOMIC_SIZE
        };
        io_list.push(RknnIoFfi {
            dims,
            scale,
            zero_point: zp,
            is_signed: i32::from(t.dtype.is_signed()),
            is_input: i32::from(is_in),
            is_tight_rgb: i32::from(is_tight_rgb),
            scratch_off,
            byte_size,
        });
    }

    let in_name = graph.tensors[graph.inputs[0].0].name.as_str();
    let out_name = graph.tensors[graph.outputs[0].0].name.as_str();

    write_rknn_v1004(
        out_rknn,
        &tasks_buf,
        total_tasks as u32,
        &regcmd_buf,
        misc_slice,
        wt_slice,
        internal_size,
        &io_list,
        fp16_io,
        in_name,
        out_name,
    )?;

    Ok(())
}
