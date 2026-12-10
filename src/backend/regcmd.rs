//! Pure Rust RV1126B / RK3576 (RKNPU F2/F3) 64-bit RegCmd hardware emitter.

use crate::backend::coefs::{align_up, coef_table_bytes, scale_table_bytes};
use crate::backend::task_split::{OpKind, SplitTask, FEATURE_ATOMIC_SIZE};

#[inline]
fn cna_entries_per_slice(in_w: u32, in_c: u32) -> u32 {
    const ATOMICS_PER_UNIT: u32 = 4;
    let total = in_c.div_ceil(FEATURE_ATOMIC_SIZE);
    let last = total % ATOMICS_PER_UNIT;
    (total / ATOMICS_PER_UNIT) * in_w
        + if last == 3 { in_w } else { (last * in_w).div_ceil(ATOMICS_PER_UNIT) }
}
use crate::ir::graph::ActKind;

#[inline]
fn emit_raw(regs: &mut Vec<u64>, target: u32, reg: u32, val: u32) {
    regs.push(((target as u64) << 48) | ((val as u64) << 16) | (reg as u64));
}

#[inline]
fn r_cna(regs: &mut Vec<u64>, reg: u32, val: u32) {
    emit_raw(regs, 0x201, reg, val);
}
#[inline]
fn r_core(regs: &mut Vec<u64>, reg: u32, val: u32) {
    emit_raw(regs, 0x801, reg, val);
}
#[inline]
fn r_dpu(regs: &mut Vec<u64>, reg: u32, val: u32) {
    emit_raw(regs, 0x1001, reg, val);
}
#[inline]
fn r_rdma(regs: &mut Vec<u64>, reg: u32, val: u32) {
    emit_raw(regs, 0x2001, reg, val);
}

#[inline]
fn cvt_round(scale_bits: u32) -> u32 {
    (scale_bits >> 8) & 1
}

pub struct RegCmdOp {
    pub op_kind: OpKind,
    pub act: ActKind,
    pub depthwise: bool,
    pub input_width: u32,
    pub input_height: u32,
    pub input_channels: u32,
    pub output_width: u32,
    pub output_height: u32,
    pub output_channels: u32,
    pub weights_width: u32,
    pub weights_height: u32,
    pub stride_y: u32,
    pub stride_x: u32,
    pub input_signed: bool,
    pub output_signed: bool,
    pub input_scale: f32,
    pub input_zp: i32,
    pub weights_scale: f32,
    pub output_scale: f32,
    pub output_zp: i32,
    pub add_b_scale: f32,
    pub add_b_zp: i32,
    pub bn_offset: u32,
    pub pool_kw: u32,
    pub pool_kh: u32,
    pub pool_stride: u32,
    pub pool_pad_val: i32,
    pub concat_channels: Vec<u32>,
    pub concat_scales: Vec<f32>,
    pub concat_zps: Vec<i32>,
    pub fp16_io: bool,
    pub is_last_op: bool,
}

#[derive(Clone, Copy)]
pub struct RegCmdAddrs {
    pub input_addr: u32,
    pub input_b_addr: u32,
    pub output_addr: u32,
    pub weight_addr: u32,
    pub bias_addr: u32,
}

pub fn lut_x_max_and_y_max(act: ActKind) -> Option<(f64, f64)> {
    match act {
        ActKind::Silu => Some((5.80, 5.80 / (1.0 + (-5.80f64).exp()))),
        ActKind::Gelu => Some((12.0, 12.0)),
        ActKind::HardSigmoid02 | ActKind::HardSigmoid0167 => Some((5.80, 1.0)),
        ActKind::HardSwish => Some((5.80, 5.80)),
        ActKind::Sigmoid => Some((8.00, 1.0)),
        _ => None,
    }
}

fn erf_approx(x: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26 (max error < 1.5e-7)
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-ax * ax).exp();
    sign * y
}

fn eval_lut_fn(act: ActKind, x: f64) -> f64 {
    match act {
        ActKind::Silu => x / (1.0 + (-x).exp()),
        ActKind::Gelu => 0.5 * x * (1.0 + erf_approx(x / std::f64::consts::SQRT_2)),
        ActKind::HardSigmoid02 => (0.2 * x + 0.5).clamp(0.0, 1.0),
        ActKind::HardSigmoid0167 => (x / 6.0 + 0.5).clamp(0.0, 1.0),
        ActKind::HardSwish => x * (x / 6.0 + 0.5).clamp(0.0, 1.0),
        ActKind::Sigmoid => 1.0 / (1.0 + (-x).exp()),
        _ => x,
    }
}

fn emit_dpu_lut_f2(act: ActKind, regs: &mut Vec<u64>) {
    r_dpu(regs, 0x4100, 0x0000_0000);
    r_dpu(regs, 0x4104, 0x0000_0000);
    r_dpu(regs, 0x4108, 0x0200_0006);
    r_dpu(regs, 0x410c, 0x0005_0500);
    r_dpu(regs, 0x4110, 0xffff_c000);
    r_dpu(regs, 0x4114, 0xffff_c000);
    r_dpu(regs, 0x4118, 0xffff_c000);
    r_dpu(regs, 0x411c, 0xffff_c000);
    r_dpu(regs, 0x4120, 0x0000_0000);
    r_dpu(regs, 0x4130, 0x0000_0000);
    r_dpu(regs, 0x4140, 0x0000_4000);
    r_dpu(regs, 0x4144, 0x0000_4000);
    r_dpu(regs, 0x4148, 0x0000_4000);
    r_dpu(regs, 0x414c, 0x0000_4000);
    r_dpu(regs, 0x4150, 0x0000_0000);
    r_dpu(regs, 0x4154, 0x0000_0000);
    r_dpu(regs, 0x4160, 0x0000_0000);
    if act == ActKind::Silu {
        r_dpu(regs, 0x4170, 0x4032_4032);
        r_dpu(regs, 0x4174, 0x4032_4032);
        r_dpu(regs, 0x4184, 0x0d0d_0d0d);
        r_dpu(regs, 0x4188, 0xff9d_0000);
        r_dpu(regs, 0x418c, 0xff9d_ff9d);
    } else {
        r_dpu(regs, 0x4170, 0x0000_0000);
        r_dpu(regs, 0x4174, 0x0000_0000);
        r_dpu(regs, 0x4184, 0x0000_0000);
        r_dpu(regs, 0x4188, 0x0000_0000);
        r_dpu(regs, 0x418c, 0x0000_0000);
    }
    r_dpu(regs, 0x4190, 0x7fff_0000);
    r_dpu(regs, 0x4194, 0x7fff_7fff);
}

fn emit_lut_init(op: &RegCmdOp, addrs: &RegCmdAddrs, regs: &mut Vec<u64>) {
    let scratch_addr = addrs.output_addr;
    r_dpu(regs, 0x4004, 0x0000_000e);
    r_rdma(regs, 0x5004, 0x0000_000e);
    r_dpu(regs, 0x400c, 0x0000_0005);
    r_dpu(regs, 0x4010, 0x0000_0000);
    r_dpu(regs, 0x4014, 0x0000_0000);
    r_dpu(regs, 0x4018, scratch_addr);
    r_dpu(regs, 0x401c, 0x0000_0001);
    r_dpu(regs, 0x4020, 0x0000_0000);
    r_dpu(regs, 0x4024, 0x0000_0000);
    r_dpu(regs, 0x4028, 0x0000_0000);
    r_dpu(regs, 0x402c, 0x0000_000f);
    r_dpu(regs, 0x4030, 0x000f_0f00);
    r_dpu(regs, 0x4034, 0x0000_0000);
    r_dpu(regs, 0x4038, 0x0000_0053);
    r_dpu(regs, 0x403c, 0x0000_0000);
    r_dpu(regs, 0x4044, 0x0000_0002);
    r_dpu(regs, 0x4048, 0x8000_0000);
    r_dpu(regs, 0x404c, 0x7fff_ffff);
    r_dpu(regs, 0x4050, 0x0002_0000);
    r_dpu(regs, 0x4058, 0x8000_0000);
    r_dpu(regs, 0x405c, 0x7fff_ffff);
    r_dpu(regs, 0x4060, 0x0000_0903);
    r_dpu(regs, 0x406c, 0x8000_0000);
    r_dpu(regs, 0x4070, 0x7fff_ffff);
    r_dpu(regs, 0x4074, 0x8000_0000);
    r_dpu(regs, 0x4078, 0x7fff_ffff);
    r_dpu(regs, 0x407c, 0x0100_41c1);
    r_dpu(regs, 0x4080, 0x0000_0000);
    r_dpu(regs, 0x4084, 0x0000_0001);
    r_dpu(regs, 0x4088, 0x8000_0000);
    r_dpu(regs, 0x408c, 0x7fff_ffff);
    r_dpu(regs, 0x4090, 0x0000_0000);
    r_dpu(regs, 0x4094, 0x0000_0000);
    r_dpu(regs, 0x409c, 0x0000_0000);
    r_dpu(regs, 0x40a4, 0x8000_0000);
    r_dpu(regs, 0x40a8, 0x7fff_ffff);
    r_dpu(regs, 0x40ac, 0x0000_0000);
    r_dpu(regs, 0x40b0, 0x0001_0001);
    r_dpu(regs, 0x40b4, 0x0000_0000);
    r_dpu(regs, 0x40b8, 0x0000_0000);
    r_dpu(regs, 0x40bc, 0x0000_0000);
    r_dpu(regs, 0x40c0, 0x0444_0000);
    r_dpu(regs, 0x40c8, 0x0000_0000);
    r_dpu(regs, 0x40cc, 0x0000_0000);
    r_dpu(regs, 0x40d0, 0x0040_ffff);
    r_dpu(regs, 0x4100, 0x0000_0000);
    r_dpu(regs, 0x4104, 0x0000_0000);
    r_dpu(regs, 0x4108, 0x00ff_0000);
    for r in (0x410c..=0x4120).step_by(4) { r_dpu(regs, r, 0); }
    r_dpu(regs, 0x4130, 0);
    for r in (0x4140..=0x4154).step_by(4) { r_dpu(regs, r, 0); }
    for r in [0x4160, 0x4170, 0x4174, 0x4184, 0x4188, 0x418c, 0x4190, 0x4194] {
        r_dpu(regs, r, 0);
    }
    r_rdma(regs, 0x500c, 0);
    r_rdma(regs, 0x5010, 0);
    r_rdma(regs, 0x5014, 0x0000_000f);
    r_rdma(regs, 0x5018, scratch_addr);
    for r in [0x501c, 0x5020, 0x5024, 0x5028, 0x502c, 0x5030] { r_rdma(regs, r, 0); }
    r_rdma(regs, 0x5034, 0x0000_0001);
    r_rdma(regs, 0x5038, 0);
    r_rdma(regs, 0x5040, 0);
    r_rdma(regs, 0x5044, 0x0000_0009);
    for r in [0x5048, 0x504c, 0x5064, 0x506c, 0x5078, 0x507c] { r_rdma(regs, r, 0); }

    let (x_max, y_max) = lut_x_max_and_y_max(op.act).unwrap_or((5.80, 5.80 / (1.0 + (-5.80f64).exp())));
    let s_in = 16384.0f64 / x_max;
    let s_out = 32767.0f64 / y_max;
    emit_raw(regs, 0x0041, 0x0000, 0x0000);
    r_dpu(regs, 0x4100, 0x0002_0000);
    for i in 0..=512 {
        let xr = (-16384.0 + (i as f64) * 32.0) / s_in;
        let v = (s_out * eval_lut_fn(op.act, xr)).round() as i32;
        r_dpu(regs, 0x4104, (v.clamp(-32768, 32767)) as u32);
    }
    r_dpu(regs, 0x4100, 0x0003_0000);
    for i in 0..=512 {
        let xr = ((i as f64) * 32.0) / s_in;
        let v = (s_out * eval_lut_fn(op.act, xr)).round() as i32;
        r_dpu(regs, 0x4104, (v.clamp(-32768, 32767)) as u32);
    }
    emit_raw(regs, 0x0081, 0x0008, 0x18);
}

fn emit_fp16_to_i8(op: &RegCmdOp, addrs: &RegCmdAddrs, regs: &mut Vec<u64>) {
    let (ow, oh, oc) = (op.output_width, op.output_height, op.output_channels);
    let surf = ow * oh;
    r_dpu(regs, 0x4004, 0x0000_000e);
    r_rdma(regs, 0x5004, 0x0000_000e);
    r_dpu(regs, 0x400c, 0x0000_0005);
    r_dpu(regs, 0x4010, 0x0000_0002);
    r_dpu(regs, 0x4014, 0x0000_0000);
    r_dpu(regs, 0x4018, addrs.output_addr);
    r_dpu(regs, 0x401c, surf);
    r_dpu(regs, 0x4020, ow - 1);
    r_dpu(regs, 0x4024, oh - 1);
    r_dpu(regs, 0x4028, 0x0000_0000);
    r_dpu(regs, 0x402c, oc - 1);
    r_dpu(regs, 0x4030, ((oc - 1) << 16) | 0x0f00);
    r_dpu(regs, 0x4034, ((oh - 1) << 16) | (ow - 1));
    r_dpu(regs, 0x4038, 0x0000_0053);
    r_dpu(regs, 0x403c, 0x0000_0000);
    r_dpu(regs, 0x4044, 0x0000_0002);
    r_dpu(regs, 0x4048, 0x8000_0000);
    r_dpu(regs, 0x404c, 0x7fff_ffff);
    r_dpu(regs, 0x4050, 0x0000_0000);
    r_dpu(regs, 0x4058, 0x8000_0000);
    r_dpu(regs, 0x405c, 0x7fff_ffff);
    r_dpu(regs, 0x4060, 0x0000_0903);
    r_dpu(regs, 0x406c, 0x8000_0000);
    r_dpu(regs, 0x4070, 0x7fff_ffff);
    r_dpu(regs, 0x4074, 0x8000_0000);
    r_dpu(regs, 0x4078, 0x7fff_ffff);
    r_dpu(regs, 0x407c, 0x0100_41c1);
    r_dpu(regs, 0x4080, 0x0000_0000);
    r_dpu(regs, 0x4084, 0x0000_0001);
    r_dpu(regs, 0x4088, 0x8000_0000);
    r_dpu(regs, 0x408c, 0x7fff_ffff);
    r_dpu(regs, 0x40a4, 0x8000_0000);
    r_dpu(regs, 0x40a8, 0x7fff_ffff);
    r_dpu(regs, 0x40ac, op.output_zp as u32);
    r_dpu(regs, 0x40b0, 0x0001_0001);
    r_dpu(regs, 0x40b4, 0x0000_0000);
    r_dpu(regs, 0x40b8, 0x0000_0000);
    r_dpu(regs, 0x40c0, 0x0444_0000);
    r_dpu(regs, 0x40d0, 0x0040_ffff);
    r_rdma(regs, 0x500c, ow - 1);
    r_rdma(regs, 0x5010, oh - 1);
    r_rdma(regs, 0x5014, oc - 1);
    r_rdma(regs, 0x5018, addrs.input_addr);
    for r in [0x501c, 0x5020, 0x5024, 0x5028, 0x502c, 0x5030] { r_rdma(regs, r, 0); }
    r_rdma(regs, 0x5034, 0x4000_0048);
    r_rdma(regs, 0x5038, addrs.input_addr + surf * 16);
    r_rdma(regs, 0x5040, surf * 2);
    r_rdma(regs, 0x5044, 0x0001_0149);
    r_rdma(regs, 0x5048, 0);
    r_rdma(regs, 0x504c, surf);
    r_rdma(regs, 0x5064, 0);
    r_rdma(regs, 0x506c, surf);
    r_rdma(regs, 0x5078, 0);
    r_rdma(regs, 0x507c, 0);
    emit_raw(regs, 0x0081, 0x0008, 0x18);
}

fn emit_add(op: &RegCmdOp, task: &SplitTask, addrs: &RegCmdAddrs, regs: &mut Vec<u64>) {
    let (ow, oh, oc) = (op.output_width, op.output_height, op.output_channels);
    let surf_stride = oh * ow;
    let out_ratio = ((op.add_b_scale as f64) / 16384.0) / (op.output_scale as f64);
    let mut out_shift: i32 = 0;
    while out_shift < 31 && out_ratio * ((1u64 << out_shift) as f64) < 16384.0 {
        out_shift += 1;
    }
    while out_shift > 0 && out_ratio * ((1u64 << out_shift) as f64) >= 32768.0 {
        out_shift -= 1;
    }
    let out_mul = ((out_ratio * ((1u64 << out_shift) as f64)).round() as u32).min(0x7fff);

    r_dpu(regs, 0x4004, 0x0000_000e);
    r_rdma(regs, 0x5004, 0x0000_000e);
    r_dpu(regs, 0x400c, 0x0000_0005);
    r_dpu(regs, 0x4010, 0x0000_0000);
    r_dpu(regs, 0x4014, 0x0000_0000);
    r_dpu(regs, 0x4018, addrs.output_addr + task.output_offset);
    r_dpu(regs, 0x401c, surf_stride);
    r_dpu(regs, 0x4020, ow - 1);
    r_dpu(regs, 0x4024, oh - 1);
    r_dpu(regs, 0x4028, 0x0000_0000);
    r_dpu(regs, 0x402c, oc - 1);
    r_dpu(regs, 0x4030, ((oc - 1) << 16) | 0x0f00);
    r_dpu(regs, 0x4034, ((oh - 1) << 16) | (ow - 1));
    r_dpu(regs, 0x4038, 0x0010_0012);
    r_dpu(regs, 0x403c, 0x0000_0000);
    r_dpu(regs, 0x4044, 0x0000_0000);
    r_dpu(regs, 0x4048, 0x8000_0000);
    r_dpu(regs, 0x404c, 0x7fff_ffff);
    r_dpu(regs, 0x4050, 0x0000_0000);
    r_dpu(regs, 0x4058, 0x8000_0000);
    r_dpu(regs, 0x405c, 0x7fff_ffff);
    r_dpu(regs, 0x4060, 0x0000_0903);
    r_dpu(regs, 0x406c, 0x8000_0000);
    r_dpu(regs, 0x4070, 0x7fff_ffff);
    r_dpu(regs, 0x4074, 0x8000_0000);
    r_dpu(regs, 0x4078, 0x7fff_ffff);
    r_dpu(regs, 0x407c, 0x8002_c0c0);
    r_dpu(regs, 0x4080, (-op.add_b_zp) as u32);
    r_dpu(regs, 0x4084, 0x0000_4000);
    r_dpu(regs, 0x4088, 0x8000_0000);
    r_dpu(regs, 0x408c, 0x7fff_ffff);
    r_dpu(regs, 0x40a4, 0x8000_0000);
    r_dpu(regs, 0x40a8, 0x7fff_ffff);
    r_dpu(regs, 0x40ac, op.output_zp as u32);
    r_dpu(regs, 0x40b0, 0x0001_0000 | out_mul);
    r_dpu(regs, 0x40b4, out_shift as u32);
    r_dpu(regs, 0x40b8, 0x0000_0000);
    r_dpu(regs, 0x40c0, 0x0444_0000);
    r_dpu(regs, 0x40d0, 0x0040_ffff);
    r_rdma(regs, 0x500c, ow - 1);
    r_rdma(regs, 0x5010, oh - 1);
    r_rdma(regs, 0x5014, oc - 1);
    r_rdma(regs, 0x5018, addrs.input_addr + task.input_offset);
    r_rdma(regs, 0x501c, 0x0000_001a);
    r_rdma(regs, 0x5020, 0x0000_0000);
    r_rdma(regs, 0x5024, addrs.bias_addr);
    r_rdma(regs, 0x5028, 0x0000_0000);
    r_rdma(regs, 0x502c, 0x0000_0000);
    r_rdma(regs, 0x5030, 0x0000_0000);
    r_rdma(regs, 0x5034, 0x4000_0044);
    r_rdma(regs, 0x5038, addrs.input_b_addr + task.input_offset);
    r_rdma(regs, 0x5040, surf_stride);
    r_rdma(regs, 0x5044, 0x0000_0009);
    r_rdma(regs, 0x5048, 0x0000_0000);
    r_rdma(regs, 0x504c, 0x0000_0000);
    r_rdma(regs, 0x5078, 0x0000_0000);
    r_rdma(regs, 0x507c, 0x0000_0000);
    emit_raw(regs, 0x0081, 0x0008, 0x18);
}

fn emit_mul(op: &RegCmdOp, task: &SplitTask, addrs: &RegCmdAddrs, regs: &mut Vec<u64>) {
    // Channel-wise broadcast Mul: A[1, C, H, W] * B[1, C, 1, 1] -> Y[1, C, H, W]
    let (ow, oh, oc) = (op.output_width, op.output_height, op.output_channels);
    let surf_stride = oh * ow;
    let out_ratio = ((op.input_scale as f64) * (op.add_b_scale as f64)) / (op.output_scale as f64);
    let mut out_shift: i32 = 0;
    while out_shift < 31 && out_ratio * ((1u64 << out_shift) as f64) < 16384.0 {
        out_shift += 1;
    }
    while out_shift > 0 && out_ratio * ((1u64 << out_shift) as f64) >= 32768.0 {
        out_shift -= 1;
    }
    let out_mul = ((out_ratio * ((1u64 << out_shift) as f64)).round() as u32).min(0x7fff);

    r_dpu(regs, 0x4004, 0x0000_000e);
    r_rdma(regs, 0x5004, 0x0000_000e);
    r_dpu(regs, 0x400c, 0x0000_0005);
    r_dpu(regs, 0x4010, 0x0000_0000);
    r_dpu(regs, 0x4014, 0x0000_0000);
    r_dpu(regs, 0x4018, addrs.output_addr + task.output_offset);
    r_dpu(regs, 0x401c, surf_stride);
    r_dpu(regs, 0x4020, ow - 1);
    r_dpu(regs, 0x4024, oh - 1);
    r_dpu(regs, 0x4028, 0x0000_0000);
    r_dpu(regs, 0x402c, oc - 1);
    r_dpu(regs, 0x4030, ((oc - 1) << 16) | 0x0f00);
    r_dpu(regs, 0x4034, ((oh - 1) << 16) | (ow - 1));
    r_dpu(regs, 0x4038, 0x0010_0012);
    r_dpu(regs, 0x403c, 0x0000_0000);
    r_dpu(regs, 0x4044, 0x0000_0000);
    r_dpu(regs, 0x4048, 0x8000_0000);
    r_dpu(regs, 0x404c, 0x7fff_ffff);
    r_dpu(regs, 0x4050, 0x0000_0000);
    r_dpu(regs, 0x4058, 0x8000_0000);
    r_dpu(regs, 0x405c, 0x7fff_ffff);
    r_dpu(regs, 0x4060, 0x0000_0903);
    r_dpu(regs, 0x406c, 0x8000_0000);
    r_dpu(regs, 0x4070, 0x7fff_ffff);
    r_dpu(regs, 0x4074, 0x8000_0000);
    r_dpu(regs, 0x4078, 0x7fff_ffff);
    r_dpu(regs, 0x407c, 0x810f_4094);
    r_dpu(regs, 0x4080, (-op.add_b_zp) as u32);
    r_dpu(regs, 0x4084, 0x0000_0001);
    r_dpu(regs, 0x4088, 0x8000_0000);
    r_dpu(regs, 0x408c, 0x7fff_ffff);
    r_dpu(regs, 0x4090, 0x0000_0000);
    r_dpu(regs, 0x4094, 0x0000_0000);
    r_dpu(regs, 0x409c, 0x0000_0000);
    r_dpu(regs, 0x40a4, 0x8000_0000);
    r_dpu(regs, 0x40a8, 0x7fff_ffff);
    r_dpu(regs, 0x40ac, op.output_zp as u32);
    r_dpu(regs, 0x40b0, 0x0001_0000 | out_mul);
    r_dpu(regs, 0x40b4, out_shift as u32);
    r_dpu(regs, 0x40b8, 0x0000_0000);
    r_dpu(regs, 0x40bc, 0x0000_0000);
    r_dpu(regs, 0x40c0, 0x0444_0000);
    r_dpu(regs, 0x40d0, 0x0040_ffff);
    r_rdma(regs, 0x500c, ow - 1);
    r_rdma(regs, 0x5010, oh - 1);
    r_rdma(regs, 0x5014, oc - 1);
    r_rdma(regs, 0x5018, addrs.input_addr + task.input_offset);
    r_rdma(regs, 0x501c, 0x0000_001a);
    r_rdma(regs, 0x5020, 0x0000_0000);
    r_rdma(regs, 0x5024, addrs.bias_addr);
    r_rdma(regs, 0x5028, 0x0000_0000);
    r_rdma(regs, 0x502c, 0x0000_0000);
    r_rdma(regs, 0x5030, 0x0000_0000);
    r_rdma(regs, 0x5034, 0x0000_0044);
    r_rdma(regs, 0x5038, addrs.input_b_addr);
    r_rdma(regs, 0x5040, 0x0000_0001);
    r_rdma(regs, 0x5044, 0x0000_0009);
    r_rdma(regs, 0x5048, 0x0000_0000);
    r_rdma(regs, 0x504c, 0x0000_0000);
    r_rdma(regs, 0x5064, 0x0000_0000);
    r_rdma(regs, 0x506c, 0x0000_0000);
    r_rdma(regs, 0x5078, 0x0000_0000);
    r_rdma(regs, 0x507c, 0x0000_0000);
    emit_raw(regs, 0x0081, 0x0008, 0x18);
}

fn emit_maxpool(op: &RegCmdOp, task: &SplitTask, addrs: &RegCmdAddrs, regs: &mut Vec<u64>) {
    let iw = if task.input_banks > 0 { task.input_banks } else { op.input_width };
    let ow = if task.weights_banks > 0 { task.weights_banks } else { op.output_width };
    let (ih, oh, ic, oc) = (op.input_height, op.output_height, op.input_channels, op.output_channels);
    let kw = if op.pool_kw > 0 { op.pool_kw } else { 5 };
    let kh = if op.pool_kh > 0 { op.pool_kh } else { 5 };
    let st = if op.pool_stride > 0 { op.pool_stride } else { 1 };
    let pv = (op.pool_pad_val as u32) & 0x7ffff;
    let out_plane = oh * op.output_width * 16;
    let in_line = op.input_width * 16;
    let in_plane = ih * op.input_width * 16;
    emit_raw(regs, 0x4001, 0x6004, 0x0000_000e);
    emit_raw(regs, 0x8001, 0x7004, 0x0000_000e);
    emit_raw(regs, 0x4001, 0x600c, iw - 1);
    emit_raw(regs, 0x4001, 0x6010, ih - 1);
    emit_raw(regs, 0x4001, 0x6014, ic - 1);
    emit_raw(regs, 0x4001, 0x6018, ow - 1);
    emit_raw(regs, 0x4001, 0x601c, oh - 1);
    emit_raw(regs, 0x4001, 0x6020, oc - 1);
    emit_raw(regs, 0x4001, 0x6024, ((op.output_width - ow) << 16) | 0x0011);
    emit_raw(
        regs,
        0x4001,
        0x6034,
        (((st - 1) & 0xf) << 20) | (((st - 1) & 0xf) << 16) | (((kh - 1) & 0x7) << 8) | ((kw - 1) & 0x7),
    );
    emit_raw(regs, 0x4001, 0x6038, 0);
    emit_raw(regs, 0x4001, 0x603c, 0);
    emit_raw(
        regs,
        0x4001,
        0x6040,
        ((task.pad_bottom & 7) << 12) | ((task.pad_right & 7) << 8) | ((task.pad_top & 7) << 4) | (task.pad_left & 7),
    );
    for r in [0x6044, 0x6048, 0x604c, 0x6050] { emit_raw(regs, 0x4001, r, pv); }
    for r in [0x6054, 0x6058, 0x605c] { emit_raw(regs, 0x4001, r, 0); }
    emit_raw(regs, 0x4001, 0x6070, addrs.output_addr + task.output_offset);
    emit_raw(regs, 0x4001, 0x607c, out_plane);
    emit_raw(regs, 0x4001, 0x6084, out_plane);
    emit_raw(regs, 0x4001, 0x60dc, 0);
    emit_raw(regs, 0x8001, 0x700c, iw - 1);
    emit_raw(regs, 0x8001, 0x7010, ih - 1);
    emit_raw(regs, 0x8001, 0x7014, ic - 1);
    emit_raw(regs, 0x8001, 0x701c, addrs.input_addr + task.input_offset);
    emit_raw(regs, 0x8001, 0x7024, in_line);
    emit_raw(regs, 0x8001, 0x7028, in_plane);
    emit_raw(regs, 0x8001, 0x7030, 0x0000_0040);
    emit_raw(regs, 0x0081, 0x0008, 0x60);
}

fn emit_concat(op: &RegCmdOp, task: &SplitTask, addrs: &RegCmdAddrs, regs: &mut Vec<u64>) {
    let (ow, oh) = (op.output_width, op.output_height);
    let k = task.num as usize;
    let c = op.concat_channels[k];
    let in_sc = *op.concat_scales.get(k).unwrap_or(&op.output_scale);
    let in_zp = *op.concat_zps.get(k).unwrap_or(&op.output_zp);
    let need_requant = (in_sc - op.output_scale).abs() > 1e-6 || in_zp != op.output_zp;
    let surf = oh * ow;

    let (out_zp_reg, out_mul_reg, out_sh_reg, bs_cfg, brdma_cfg, brdma_addr) = if need_requant {
        let ratio = (in_sc as f64) / (op.output_scale as f64);
        let mut sh: i32 = 0;
        while sh < 31 && ratio * ((1u64 << sh) as f64) < 16384.0 {
            sh += 1;
        }
        while sh > 0 && ratio * ((1u64 << sh) as f64) >= 32768.0 {
            sh -= 1;
        }
        let mul = ((ratio * ((1u64 << sh) as f64)).round() as u32).min(0x7fff);
        (op.output_zp as u32, 0x0001_0000 | mul, sh as u32, 0x0010_0012u32, 0x0000_001au32, addrs.bias_addr + (k as u32) * 64)
    } else {
        (0u32, 0x0001_0001u32, 0u32, 0x0000_0053u32, 0u32, 0u32)
    };

    r_dpu(regs, 0x4004, 0x0000_000e);
    r_rdma(regs, 0x5004, 0x0000_000e);
    r_dpu(regs, 0x400c, 0x0000_0005);
    r_dpu(regs, 0x4010, 0);
    r_dpu(regs, 0x4014, 0);
    r_dpu(regs, 0x4018, addrs.output_addr + task.output_offset);
    r_dpu(regs, 0x401c, surf);
    r_dpu(regs, 0x4020, ow - 1);
    r_dpu(regs, 0x4024, oh - 1);
    r_dpu(regs, 0x4028, 0);
    r_dpu(regs, 0x402c, c - 1);
    r_dpu(regs, 0x4030, ((c - 1) << 16) | 0x0f00);
    r_dpu(regs, 0x4034, ((oh - 1) << 16) | (ow - 1));
    r_dpu(regs, 0x4038, bs_cfg);
    r_dpu(regs, 0x403c, 0);
    r_dpu(regs, 0x4044, if need_requant { 0 } else { 0x0000_0002 });
    r_dpu(regs, 0x4048, 0x8000_0000);
    r_dpu(regs, 0x404c, 0x7fff_ffff);
    r_dpu(regs, 0x4050, if need_requant { 0 } else { 0x0002_0000 });
    r_dpu(regs, 0x4058, 0x8000_0000);
    r_dpu(regs, 0x405c, 0x7fff_ffff);
    r_dpu(regs, 0x4060, 0x0000_0903);
    r_dpu(regs, 0x406c, 0x8000_0000);
    r_dpu(regs, 0x4070, 0x7fff_ffff);
    r_dpu(regs, 0x4074, 0x8000_0000);
    r_dpu(regs, 0x4078, 0x7fff_ffff);
    r_dpu(regs, 0x407c, 0x0100_41c1);
    r_dpu(regs, 0x4080, 0);
    r_dpu(regs, 0x4084, 1);
    r_dpu(regs, 0x4088, 0x8000_0000);
    r_dpu(regs, 0x408c, 0x7fff_ffff);
    r_dpu(regs, 0x40a4, 0x8000_0000);
    r_dpu(regs, 0x40a8, 0x7fff_ffff);
    r_dpu(regs, 0x40ac, out_zp_reg);
    r_dpu(regs, 0x40b0, out_mul_reg);
    r_dpu(regs, 0x40b4, out_sh_reg);
    r_dpu(regs, 0x40b8, 0);
    r_dpu(regs, 0x40bc, 0);
    r_dpu(regs, 0x40c0, 0x0444_0000);
    r_dpu(regs, 0x40c8, 0);
    r_dpu(regs, 0x40cc, 0);
    r_dpu(regs, 0x40d0, 0x0040_ffff);
    r_rdma(regs, 0x500c, ow - 1);
    r_rdma(regs, 0x5010, oh - 1);
    r_rdma(regs, 0x5014, c - 1);
    r_rdma(regs, 0x5018, addrs.input_addr);
    r_rdma(regs, 0x501c, brdma_cfg);
    r_rdma(regs, 0x5020, 0);
    r_rdma(regs, 0x5024, brdma_addr);
    for r in [0x5028, 0x502c, 0x5030] { r_rdma(regs, r, 0); }
    r_rdma(regs, 0x5034, 1);
    r_rdma(regs, 0x5038, 0);
    r_rdma(regs, 0x5040, 0);
    r_rdma(regs, 0x5044, 0x0000_0009);
    for r in [0x5048, 0x504c, 0x5064, 0x506c, 0x5078, 0x507c] { r_rdma(regs, r, 0); }
    emit_raw(regs, 0x0081, 0x0008, 0x18);
}

fn emit_resize(op: &RegCmdOp, task: &SplitTask, addrs: &RegCmdAddrs, regs: &mut Vec<u64>) {
    let (iw, ih, ow) = (op.input_width, op.input_height, op.output_width);
    r_dpu(regs, 0x4004, 0x0000_000e);
    r_rdma(regs, 0x5004, 0x0000_000e);
    r_dpu(regs, 0x400c, 0x0000_0005);
    r_dpu(regs, 0x4010, 0);
    r_dpu(regs, 0x4014, 0);
    r_dpu(regs, 0x4018, addrs.output_addr + task.output_offset);
    r_dpu(regs, 0x401c, ow);
    r_dpu(regs, 0x4020, ow - 1);
    r_dpu(regs, 0x4024, ih - 1);
    r_dpu(regs, 0x4028, (ow << 16) | ow);
    r_dpu(regs, 0x402c, 0x0000_000f);
    r_dpu(regs, 0x4030, 0x000f_0700);
    r_dpu(regs, 0x4034, ((ih - 1) << 16) | (ow - 1));
    r_dpu(regs, 0x4038, 0x0000_0053);
    r_dpu(regs, 0x403c, 0);
    r_dpu(regs, 0x4044, 0x0000_0002);
    r_dpu(regs, 0x4048, 0x8000_0000);
    r_dpu(regs, 0x404c, 0x7fff_ffff);
    r_dpu(regs, 0x4050, 0x0002_0111);
    r_dpu(regs, 0x4058, 0x8000_0000);
    r_dpu(regs, 0x405c, 0x7fff_ffff);
    r_dpu(regs, 0x4060, 0x0000_0903);
    r_dpu(regs, 0x406c, 0x8000_0000);
    r_dpu(regs, 0x4070, 0x7fff_ffff);
    r_dpu(regs, 0x4074, 0x8000_0000);
    r_dpu(regs, 0x4078, 0x7fff_ffff);
    r_dpu(regs, 0x407c, 0x0100_41c1);
    r_dpu(regs, 0x4080, 0);
    r_dpu(regs, 0x4084, 1);
    r_dpu(regs, 0x4088, 0x8000_0000);
    r_dpu(regs, 0x408c, 0x7fff_ffff);
    r_dpu(regs, 0x40a4, 0x8000_0000);
    r_dpu(regs, 0x40a8, 0x7fff_ffff);
    r_dpu(regs, 0x40ac, 0);
    r_dpu(regs, 0x40b0, 0x0001_0001);
    r_dpu(regs, 0x40b4, 0);
    r_dpu(regs, 0x40b8, ow);
    r_dpu(regs, 0x40bc, 0);
    r_dpu(regs, 0x40c0, 0x0444_0000);
    r_dpu(regs, 0x40c8, 0);
    r_dpu(regs, 0x40cc, 0);
    r_dpu(regs, 0x40d0, 0x0040_ffff);
    r_rdma(regs, 0x500c, iw - 1);
    r_rdma(regs, 0x5010, ih - 1);
    r_rdma(regs, 0x5014, 0x0000_0003);
    r_rdma(regs, 0x5018, addrs.input_addr + task.input_offset);
    for r in [0x501c, 0x5020, 0x5024, 0x5028, 0x502c, 0x5030] { r_rdma(regs, r, 0); }
    r_rdma(regs, 0x5034, 1);
    r_rdma(regs, 0x5038, 0);
    r_rdma(regs, 0x5040, 0);
    r_rdma(regs, 0x5044, 0x0002_0009);
    r_rdma(regs, 0x5048, 0x0000_1249);
    for r in [0x504c, 0x5064, 0x506c, 0x5078, 0x507c] { r_rdma(regs, r, 0); }
    emit_raw(regs, 0x0081, 0x0008, 0x18);
}

fn emit_conv_normal(op: &RegCmdOp, task: &SplitTask, addrs: &RegCmdAddrs, regs: &mut Vec<u64>) {
    let inw = task.input_width;
    let ow = task.output_width;
    let kw = op.weights_width;
    let kh = op.weights_height;
    let sx = op.stride_x;
    let sy = op.stride_y;
    let is_deconv = op.op_kind == OpKind::ConvTranspose;
    let ic = align_up(op.input_channels as usize, FEATURE_ATOMIC_SIZE as usize) as u32;
    let oc = op.output_channels;
    let dw = op.depthwise;
    let full_inh = op.input_height;
    let full_oh = op.output_height;
    let win_orows = task.output_height;
    let win_irows = task.input_height;
    let stg_irows = if task.staged_rows > 0 { task.staged_rows } else { win_irows };
    let capped = win_orows < full_oh;
    let wnum = task.num;
    let surf = cna_entries_per_slice(inw, ic);
    let wbpk = if dw { kh * kw * ic / 8 } else { ic * kh * kw * 2 };
    let k_word = ((kw - 1) << 8) | (kh - 1);
    let reuse = if wnum > 0 { task.cbuf_reuse_row * surf } else { 0 };
    let dpu_lines = win_orows - 1;
    let feature_addr = addrs.input_addr + task.input_offset;
    let output_addr = addrs.output_addr + task.output_offset;
    let weight_addr = addrs.weight_addr;
    let bias_addr = addrs.bias_addr;

    let conv_scale = (op.input_scale * op.weights_scale) / op.output_scale;
    let scale_bits = conv_scale.to_bits();
    let mut shift = 127u32 + 31 - 32 - (scale_bits >> 23) + 16;
    let mut cvt_scale = ((scale_bits >> 9) & 0x7fff) + cvt_round(scale_bits);
    if cvt_scale > 0x7fff {
        cvt_scale = 1 << 14;
        shift -= 1;
    }
    if cvt_scale < (1 << 14) {
        cvt_scale |= 1 << 14;
    }
    let out_offset = if op.output_signed { op.output_zp } else { op.output_zp - 0x80 };

    let sptr = 0x0000_000eu32;
    r_cna(regs, 0x1004, sptr);
    r_core(regs, 0x3004, sptr);
    r_cna(regs, 0x1038, 0x0000_0007);
    r_dpu(regs, 0x4004, sptr);
    r_rdma(regs, 0x5004, sptr);

    let fc_fp16_1ch = op.fp16_io && !is_deconv && !dw && op.input_channels == 1 && kw == 3 && kh == 3 && sx == 2 && sy == 2;
    if fc_fp16_1ch {
        let oc_pad = align_up(oc as usize, 16) as u32;
        let wt_bytes = 9 * oc_pad * 8;
        let wt_entries = wt_bytes / 16;
        let in_units = inw / 8;
        let surf_atoms = in_units * win_irows;
        let do_relu = op.act == ActKind::Relu;

        r_cna(regs, 0x100c, 0x2020_8122);
        r_cna(regs, 0x1010, 0x0000_3fff);
        r_cna(regs, 0x1014, if is_deconv { 0x0000_0909 } else { (sy << 3) | sx });
        r_cna(regs, 0x1018, 0x4000_0404);
        r_cna(regs, 0x101c, wt_bytes);
        r_cna(regs, 0x1020, wt_entries);
        r_cna(regs, 0x1024, (0x0202 << 16) | (oc_pad - 1));
        r_cna(regs, 0x1028, surf_atoms << 16);
        r_cna(regs, 0x102c, ((inw - 1) << 16) | (win_irows - 1));
        r_cna(regs, 0x1030, (wt_entries << 16) | (ow - 1));
        r_cna(regs, 0x1034, ow * win_orows - 1);
        r_cna(regs, 0x1038, 0x0000_0007);
        r_cna(regs, 0x103c, in_units << 16);
        r_cna(regs, 0x1040, 0x1000_0000);
        r_cna(regs, 0x1044, (inw << 16) | inw);
        r_cna(regs, 0x1048, 0x0000_0169);
        r_cna(regs, 0x104c, 0x0001_4040);
        r_cna(regs, 0x1050, 0x0001_0001);
        for r in (0x1054..=0x1074).step_by(4) { r_cna(regs, r, 0); }
        r_cna(regs, 0x1078, ((in_units - 1) << 16) | (win_irows - 1));
        r_cna(regs, 0x107c, 0);
        r_cna(regs, 0x1080, 0x0000_0101);
        r_cna(regs, 0x1084, 0);
        r_cna(regs, 0x1088, feature_addr);
        r_cna(regs, 0x108c, 0x000f_000f);
        r_cna(regs, 0x1090, in_units);
        r_cna(regs, 0x1094, surf_atoms);
        r_cna(regs, 0x1098, surf_atoms);
        r_cna(regs, 0x109c, 0);
        r_cna(regs, 0x1100, 0);
        r_cna(regs, 0x1104, 0);
        r_cna(regs, 0x1110, weight_addr);
        r_cna(regs, 0x1140, 0);
        r_cna(regs, 0x1144, 0);
        r_cna(regs, 0x118c, ((in_units - 1) << 16) | (in_units - 1));
        r_core(regs, 0x3018, 0x1000_0280);
        r_core(regs, 0x301c, ((win_orows - 1) << 16) | (ow - 1));
        r_core(regs, 0x3020, oc - 1);
        r_core(regs, 0x3024, 0);
        r_dpu(regs, 0x400c, 0x4000_0004);
        r_dpu(regs, 0x4010, 0x4000_0002);
        r_dpu(regs, 0x4014, 0);
        r_dpu(regs, 0x4018, output_addr);
        r_dpu(regs, 0x401c, ow * full_oh);
        r_dpu(regs, 0x4020, ow - 1);
        r_dpu(regs, 0x4024, win_orows - 1);
        r_dpu(regs, 0x4028, 0);
        r_dpu(regs, 0x402c, oc - 1);
        r_dpu(regs, 0x4030, ((oc - 1) << 16) | 0x0710);
        r_dpu(regs, 0x4034, ((win_orows - 1) << 16) | (ow - 1));
        r_dpu(regs, 0x4038, 0x0010_0092);
        r_dpu(regs, 0x403c, 0);
        r_dpu(regs, 0x4044, 0x0000_0002);
        r_dpu(regs, 0x4048, 0x8000_0000);
        r_dpu(regs, 0x404c, 0x7fff_ffff);
        r_dpu(regs, 0x4050, 0x0002_1111);
        r_dpu(regs, 0x4058, 0x8000_0000);
        r_dpu(regs, 0x405c, 0x7fff_ffff);
        r_dpu(regs, 0x4060, if do_relu { 0x0000_0902 } else { 0x0000_0903 });
        r_dpu(regs, 0x406c, if do_relu { 0 } else { 0x8000_0000 });
        r_dpu(regs, 0x4070, 0x7fff_ffff);
        r_dpu(regs, 0x4074, if do_relu { 0 } else { 0x8000_0000 });
        r_dpu(regs, 0x4078, 0x7fff_ffff);
        r_dpu(regs, 0x407c, 0x0100_41c1);
        r_dpu(regs, 0x4080, 0);
        r_dpu(regs, 0x4084, 1);
        r_dpu(regs, 0x4088, 0x8000_0000);
        r_dpu(regs, 0x408c, 0x7fff_ffff);
        r_dpu(regs, 0x4090, 0);
        r_dpu(regs, 0x4094, 0);
        r_dpu(regs, 0x409c, 0);
        r_dpu(regs, 0x40a4, 0x8000_0000);
        r_dpu(regs, 0x40a8, 0x7fff_ffff);
        r_dpu(regs, 0x40ac, 0);
        r_dpu(regs, 0x40b0, 0x0001_0001);
        r_dpu(regs, 0x40b4, 0);
        r_dpu(regs, 0x40b8, ow * full_oh);
        r_dpu(regs, 0x40bc, 0);
        r_dpu(regs, 0x40c0, 0x0444_0100);
        r_dpu(regs, 0x40c8, 0);
        r_dpu(regs, 0x40cc, 0);
        r_dpu(regs, 0x40d0, 0x0040_ffff);
        r_rdma(regs, 0x500c, ow - 1);
        r_rdma(regs, 0x5010, win_orows - 1);
        r_rdma(regs, 0x5014, oc - 1);
        r_rdma(regs, 0x5018, 0);
        r_rdma(regs, 0x501c, 0x0000_0100);
        r_rdma(regs, 0x5020, bias_addr);
        for r in [0x5024, 0x5028, 0x502c, 0x5030] { r_rdma(regs, r, 0); }
        r_rdma(regs, 0x5034, 1);
        r_rdma(regs, 0x5038, 0);
        r_rdma(regs, 0x5040, 0);
        r_rdma(regs, 0x5044, 0x4001_0050);
        for r in [0x5048, 0x504c, 0x5064, 0x506c, 0x5078, 0x507c] { r_rdma(regs, r, 0); }
    } else {
        let fc_4x4 = !is_deconv && !dw && op.input_channels == 3 && kw == 4 && kh == 4 && sx == 4 && sy == 4
            && inw % 16 == 0 && full_inh % 4 == 0;
        if fc_4x4 {
            let oc_pad = align_up(oc as usize, 2) as u32;
            let fc_units = (inw * 3) / FEATURE_ATOMIC_SIZE;
            let fc_surf_atoms = fc_units * win_irows;
            let fc_entries = ow * win_orows;
            r_cna(regs, 0x100c, 0x2000_a002);
            r_cna(regs, 0x1010, 0x0000_3fff);
            r_cna(regs, 0x1014, (4 << 3) | 4);
            r_cna(regs, 0x1018, 0x4000_0505);
            r_cna(regs, 0x101c, 4 * oc_pad * 16);
            r_cna(regs, 0x1020, (4 * oc_pad * 16) / 32);
            r_cna(regs, 0x1024, (0x0303 << 16) | (oc_pad - 1));
            r_cna(regs, 0x1028, (fc_entries << 16) | 2);
            r_cna(regs, 0x102c, ((inw - 1) << 16) | (win_irows - 1));
            r_cna(regs, 0x1030, (0x0080 << 16) | (ow - 1));
            r_cna(regs, 0x1034, fc_entries - 1);
            r_cna(regs, 0x1038, 0x0000_0007 | if wnum > 0 { 0x8000_0000 } else { 0 });
            r_cna(regs, 0x103c, (inw / 16) << 16);
            r_cna(regs, 0x1040, 0x1400_0000);
            r_cna(regs, 0x1044, (inw << 16) | inw);
            r_cna(regs, 0x1048, 0x000e_38e0);
            r_cna(regs, 0x104c, 0x4000_4000);
            r_cna(regs, 0x1050, 0x0001_4000);
            for r in (0x1054..=0x1074).step_by(4) { r_cna(regs, r, 0); }
            r_cna(regs, 0x1078, ((fc_units - 1) << 16) | (win_irows - 1));
            r_cna(regs, 0x107c, 2);
            r_cna(regs, 0x1080, 0);
            r_cna(regs, 0x1084, (if op.input_signed { op.input_zp } else { op.input_zp - 0x80 }) as u32);
            r_cna(regs, 0x1088, feature_addr);
            r_cna(regs, 0x108c, 0x000f_000f);
            r_cna(regs, 0x1090, fc_units);
            r_cna(regs, 0x1094, fc_surf_atoms);
            r_cna(regs, 0x1098, fc_surf_atoms);
            r_cna(regs, 0x109c, 0);
            r_cna(regs, 0x1100, 0);
            r_cna(regs, 0x1104, 0);
            r_cna(regs, 0x1110, weight_addr);
            r_cna(regs, 0x1140, 0);
            r_cna(regs, 0x1144, 0);
            r_cna(regs, 0x118c, (((inw / 16) - 1) << 16) | ((inw / 16) - 1));
        } else {
            let dw_split = capped || dw || is_deconv;
            let oc_pad = align_up(oc as usize, 2) as u32;
            r_cna(regs, 0x100c, if dw { 1 } else { 0 });
            r_cna(regs, 0x1010, 0x0000_0fff);
            r_cna(regs, 0x1014, if is_deconv { 0x0000_0909 } else { (sy << 3) | sx });
            r_cna(
                regs,
                0x1018,
                (if dw_split { 0x4000_0505 } else { 0x4000_0404 })
                    | if task.cbuf_input_row_start > 0 { 0x8000_0000 } else { 0 },
            );
            r_cna(regs, 0x101c, if dw { ic * kh * kw * 2 } else { ic * oc_pad * kh * kw });
            r_cna(regs, 0x1020, ic * kh * kw);
            r_cna(regs, 0x1024, (k_word << 16) | if dw { 1 } else { oc_pad - 1 });
            r_cna(regs, 0x1028, ((surf * stg_irows) << 16) | (ic - 1));
            r_cna(regs, 0x102c, ((inw - 1) << 16) | (win_irows - 1));
            r_cna(regs, 0x1030, (wbpk << 16) | (ow - 1));
            r_cna(regs, 0x1034, ow * win_orows - 1);
            r_cna(regs, 0x1038, 0x07 | if wnum > 0 { 0x8000_0000 } else { 0 });
            r_cna(regs, 0x103c, (surf << 16) | reuse);
            r_cna(
                regs,
                0x1040,
                (if dw_split { 0x1400_0000 } else { 0x1000_0000 })
                    | if wnum > 0 { task.cbuf_input_row_start * surf } else { 0 },
            );
            r_cna(regs, 0x1044, (inw << 16) | surf);
            r_cna(regs, 0x1048, 0x0000_000b);
            r_cna(regs, 0x104c, 0x0001_0001);
            r_cna(regs, 0x1050, 0x0001_0001);
            for r in (0x1054..=0x1074).step_by(4) { r_cna(regs, r, 0); }
            r_cna(regs, 0x1078, ((inw - 1) << 16) | (stg_irows - 1));
            r_cna(regs, 0x107c, ic - 1);
            let pad_reg = (task.pad_right << 24)
                | (task.pad_bottom << 16)
                | (task.pad_left << 8)
                | task.pad_top;
            r_cna(regs, 0x1080, pad_reg);
            r_cna(regs, 0x1084, (if op.input_signed { op.input_zp } else { op.input_zp - 0x80 }) as u32);
            r_cna(regs, 0x1088, feature_addr);
            r_cna(regs, 0x108c, 0x000f_000f);
            r_cna(regs, 0x1090, inw * 4);
            r_cna(regs, 0x1094, inw * full_inh);
            r_cna(regs, 0x1098, (inw * stg_irows + 3) & !3);
            r_cna(regs, 0x109c, 0);
            r_cna(regs, 0x1100, 0);
            r_cna(regs, 0x1104, 0);
            r_cna(regs, 0x1110, weight_addr);
            r_cna(regs, 0x1140, 0);
            r_cna(regs, 0x1144, 0);
            r_cna(regs, 0x118c, ((inw - 1) << 16) | (full_inh - 1));
        }

        r_core(regs, 0x3018, 0x1000_0000 | if fc_4x4 { 0x81 } else if dw { 0x0a } else { 0x01 });
        r_core(regs, 0x301c, (dpu_lines << 16) | (ow - 1));
        r_core(regs, 0x3020, oc - 1);
        r_core(regs, 0x3024, 0);

        let out_fp16 = op.fp16_io && op.is_last_op;
        r_dpu(regs, 0x400c, 0x4000_0004 | if dw { 0x08 } else { 0 });
        r_dpu(regs, 0x4010, if out_fp16 { 0x4000_0000 } else { 0 });
        r_dpu(regs, 0x4014, 0);
        r_dpu(regs, 0x4018, output_addr);
        r_dpu(regs, 0x401c, ow * full_oh);
        r_dpu(regs, 0x4020, ow - 1);
        r_dpu(regs, 0x4024, dpu_lines);
        r_dpu(regs, 0x4028, 0);
        r_dpu(regs, 0x402c, oc - 1);
        r_dpu(regs, 0x4030, ((oc - 1) << 16) | if dw { 0x0310 } else { 0x0710 });
        r_dpu(regs, 0x4034, (dpu_lines << 16) | (ow - 1));
        r_dpu(regs, 0x4038, if dw { 0x0010_0092 } else { 0x0012_0080 });
        r_dpu(regs, 0x403c, 0);
        r_dpu(regs, 0x4044, if dw { 0 } else { 1 });
        r_dpu(regs, 0x4048, 0x8000_0000);
        r_dpu(regs, 0x404c, 0x7fff_ffff);
        let dw_ow = 0x0001_3033 | (((oc.div_ceil(16) - 1) & 3) << 8);
        let dpu4050 = if dw {
            dw_ow
        } else if (align_up(oc as usize, 16) % 32) == 0 {
            0x8001_1111
        } else {
            0x8001_1011
        };
        r_dpu(regs, 0x4050, dpu4050);
        r_dpu(regs, 0x4058, 0x8000_0000);
        r_dpu(regs, 0x405c, 0x7fff_ffff);

        let do_relu = op.act == ActKind::Relu;
        let do_silu = lut_x_max_and_y_max(op.act).is_some();
        let bn_cfg = if do_silu { 0x0000_0020 } else if do_relu { 0x0000_0902 } else { 0x0000_0903 };
        r_dpu(regs, 0x4060, bn_cfg);
        r_dpu(regs, 0x406c, if do_relu { 0 } else { 0x8000_0000 });
        r_dpu(regs, 0x4070, 0x7fff_ffff);
        r_dpu(regs, 0x4074, if do_relu { 0 } else { 0x8000_0000 });
        r_dpu(regs, 0x4078, 0x7fff_ffff);

        let ew_cfg = if do_silu { 0x0100_4140 } else { 0x0100_41c1 };
        r_dpu(regs, 0x407c, ew_cfg);
        r_dpu(regs, 0x4080, 0);
        r_dpu(regs, 0x4084, 1);
        r_dpu(regs, 0x4088, 0x8000_0000);
        r_dpu(regs, 0x408c, 0x7fff_ffff);
        r_dpu(regs, 0x4090, 0);
        r_dpu(regs, 0x4094, 0);
        r_dpu(regs, 0x409c, 0);
        r_dpu(regs, 0x40a4, 0x8000_0000);
        r_dpu(regs, 0x40a8, 0x7fff_ffff);

        if do_silu {
            let (_, y_max) = lut_x_max_and_y_max(op.act).unwrap();
            let s_out = 32767.0f64 / y_max;
            let out_ratio = 1.0 / (s_out * (op.output_scale as f64));
            let mut osh: i32 = 0;
            while osh < 31 && out_ratio * ((1u64 << osh) as f64) < 16384.0 { osh += 1; }
            while osh > 0 && out_ratio * ((1u64 << osh) as f64) >= 32768.0 { osh -= 1; }
            let omul = ((out_ratio * ((1u64 << osh) as f64)).round() as u32).min(0x7fff);
            r_dpu(regs, 0x40ac, op.output_zp as u32);
            r_dpu(regs, 0x40b0, omul);
            r_dpu(regs, 0x40b4, osh as u32);
        } else if out_fp16 {
            let int_sh_base = shift - 1;
            let fp_ratio = ((cvt_scale as f64) / ((1u64 << int_sh_base) as f64)) * (op.output_scale as f64);
            let mut tot_sh: i32 = 0;
            while tot_sh < 40 && fp_ratio * ((1u64 << tot_sh) as f64) < 16384.0 { tot_sh += 1; }
            while tot_sh > 0 && fp_ratio * ((1u64 << tot_sh) as f64) >= 32768.0 { tot_sh -= 1; }
            let fmul = ((fp_ratio * ((1u64 << tot_sh) as f64)).round() as u32).min(0x7fff);
            let fp_sh = tot_sh.min(14);
            let int_sh = tot_sh - fp_sh;
            r_dpu(regs, 0x40ac, 0);
            r_dpu(regs, 0x40b0, 0x0001_0000 | fmul);
            r_dpu(regs, 0x40b4, (((fp_sh as u32) & 0xff) << 12) | ((int_sh as u32) & 0xfff));
        } else {
            r_dpu(regs, 0x40ac, out_offset as u32);
            r_dpu(regs, 0x40b0, cvt_scale);
            r_dpu(regs, 0x40b4, shift - 1);
        }

        r_dpu(regs, 0x40b8, ow * ((if dw { 4 } else { 2 }) * full_oh - win_orows));
        r_dpu(regs, 0x40bc, 0);
        r_dpu(regs, 0x40c0, 0x0444_0100);
        r_dpu(regs, 0x40c8, 0);
        r_dpu(regs, 0x40cc, 0);
        r_dpu(regs, 0x40d0, 0x0040_ffff);
        if do_silu {
            emit_dpu_lut_f2(op.act, regs);
        }

        r_rdma(regs, 0x500c, ow - 1);
        r_rdma(regs, 0x5010, dpu_lines);
        r_rdma(regs, 0x5014, oc - 1);
        r_rdma(regs, 0x5018, 0);
        r_rdma(regs, 0x501c, if dw { 0x0510 } else { 0x0710 });
        r_rdma(regs, 0x5020, bias_addr);
        let coef_sz = coef_table_bytes(dw, oc as usize) as u32;
        let sc_sz = scale_table_bytes(oc as usize) as u32;
        r_rdma(regs, 0x5024, bias_addr + coef_sz + sc_sz);
        if do_silu {
            r_rdma(regs, 0x5028, 0x0000_001a);
            r_rdma(regs, 0x502c, 0);
            r_rdma(regs, 0x5030, bias_addr + op.bn_offset);
        } else {
            r_rdma(regs, 0x5028, 0);
            r_rdma(regs, 0x502c, 0);
            r_rdma(regs, 0x5030, 0);
        }
        r_rdma(regs, 0x5034, 0x0000_0041);
        r_rdma(regs, 0x5038, 0);
        r_rdma(regs, 0x5040, 0);
        r_rdma(regs, 0x5044, if dw { 0x4000_0012 } else { 0x4000_0010 });
        for r in [0x5048, 0x504c, 0x5064, 0x506c, 0x5078, 0x507c] { r_rdma(regs, r, 0); }
    }

    r_cna(regs, 0x1008, 0x1d);
    r_core(regs, 0x3008, 0x1d);
    r_dpu(regs, 0x4008, 0x1d);
    r_rdma(regs, 0x5008, 0x1d);
}

pub fn emit_regcmd_f3(op: &RegCmdOp, task: &SplitTask, addrs: &RegCmdAddrs) -> Vec<u64> {
    let mut regs = Vec::with_capacity(140);
    match op.op_kind {
        OpKind::LutInit => emit_lut_init(op, addrs, &mut regs),
        OpKind::Fp16ToI8 => emit_fp16_to_i8(op, addrs, &mut regs),
        OpKind::Add => emit_add(op, task, addrs, &mut regs),
        OpKind::Mul => emit_mul(op, task, addrs, &mut regs),
        OpKind::MaxPool => emit_maxpool(op, task, addrs, &mut regs),
        OpKind::Concat => emit_concat(op, task, addrs, &mut regs),
        OpKind::Resize => emit_resize(op, task, addrs, &mut regs),
        OpKind::Conv2d | OpKind::ConvTranspose => emit_conv_normal(op, task, addrs, &mut regs),
    }
    regs
}
