// SPDX-License-Identifier: AGPL-3.0-only
//! RV1126B F3 resource model. Compute is measured in slots, memory service in picoseconds.
//! The engine entry point plans into temporary storage, without packing or emitting.
use crate::backend::task_split::{split_with_data_banks, SplitTask};
use crate::ir::engine::{EngineGraph, EwBroadcast};
use crate::ir::graph::{DType, Graph};
use crate::transformation::analysis::cna::{is_fc_3x3_rgb, is_tight_rgb_conv};
use crate::ir::schedule::{
    ScheduledOp, ScheduledOpKind, ScheduledProgram,
};
use crate::target::TargetSpec;
use crate::transformation::passes::{ScheduleAnalysisManager, SchedulePass};
use crate::transformation::passes::{
    cna_views::ResolveCnaViewsPass, verify::VerifyTasksPass,
    buffer_alloc::BufferAliasPass, nbuf_wrb::NbufWrbPass, task_split::TaskSplitPass,
};
use anyhow::{ensure, Result};
use serde::Serialize;

#[derive(Default, Clone, Copy)]
pub struct Plan {
    pub fp16_io: bool,
    /// Run the compiler's WRB and independent PPU pairing pass.
    pub nbuf: bool,
    /// Optional (engine node index, data banks) before the WRB pass.
    pub partition: Option<(usize, u32)>,
}

pub fn estimate_engine(
    eng: &EngineGraph,
    graph: &Graph,
    target: &TargetSpec,
    plan: Plan,
) -> Result<Estimate> {
    let mut p = ScheduledProgram::from_engine(eng, graph)?;
    let mut analyses = ScheduleAnalysisManager::default();
    ResolveCnaViewsPass.run(&mut p, target, &mut analyses)?;
    // Estimation bypasses emission. Query the emitter for supported types.
    for op in &p.ops {
        super::regcmd::validate_op_dtypes_f3(&op.io, &op.kind)?;
    }
    BufferAliasPass {
        fp16_io: plan.fp16_io,
    }
    .run(&mut p, target, &mut analyses)?;
    TaskSplitPass.run(&mut p, target, &mut analyses)?;
    if let Some((index, banks)) = plan.partition {
        ensure!(
            index < p.ops.len() && (4..=6).contains(&banks),
            "invalid F3 partition"
        );
        let op = &mut p.ops[index];
        ensure!(
            matches!(&op.kind, ScheduledOpKind::Conv(c) if !c.is_deconv && !is_tight_rgb_conv(&op.io,c)),
            "expected ordinary CNA node"
        );
        op.tasks = split_with_data_banks(&op.io, &op.kind, target, Some(banks));
        ensure!(
            !op.tasks.is_empty() && op.tasks.iter().all(|t| t.input_banks == banks),
            "infeasible F3 partition"
        );
    }
    VerifyTasksPass.run(&mut p, target, &mut analyses)?;
    if plan.nbuf {
        NbufWrbPass.run(&mut p, target, &mut analyses)?;
        VerifyTasksPass.run(&mut p, target, &mut analyses)?;
    }
    Ok(estimate_schedule_for_target(&p, target))
}

#[derive(Debug, Default, Clone, Copy, Serialize)]
pub struct Work {
    pub extrapolated: bool,
    pub rgb: bool,
    #[serde(skip)]
    pub folded_rgb: bool,
    #[serde(skip)]
    pub resize: bool,
    #[serde(skip)]
    pub copy: bool,
    pub lut_writes: u64,
    #[serde(rename = "read_bytes")]
    pub read: u64,
    #[serde(rename = "write_bytes")]
    pub write: u64,
    #[serde(rename = "weight_bytes")]
    pub weights: u64,
    pub core_quanta: u64,
    pub c_groups: u64,
    pub k_groups: u64,
    pub output_groups: u64,
    pub lut: bool,
    pub output_pixels: u64,
    pub dw: bool,
    pub aligned: bool,
    pub near_wrap: bool,
    pub wrb_bytes: u64,
    pub ppu_tail_bytes: u64,
    pub split_ppu: bool,
    pub wide: bool,
    pub ppu: bool,
    pub data_banks: u32,
    pub weight_banks: u32,
    pub weight_reuse: bool,
    /// Unpacked CBUF footprint of one hardware output group.
    pub group_bytes: u64,
    /// Byte offset within a 256-byte transfer. Unknown before arena layout.
    pub weight_phase: Option<u32>,
    pub residual_bytes: u64,
    pub pointwise: bool,
    pub staged_pixels: u64,
    pub odd_surfaces: u64,
    pub channel_slice: bool,
    pub wrb_in: bool,
    pub wrb_out: bool,
}

fn atom_bytes(ch: u32, dtype: DType) -> u64 {
    (ch as u64 * dtype.byte_width() as u64).div_ceil(16) * 16
}

fn work(op: &ScheduledOp, t: &SplitTask) -> Option<Work> {
    let io = &op.io;
    let a = atom_bytes(io.input_channels, io.input_dtype);
    let b = atom_bytes(io.output_channels, io.output_dtype);
    let mut w = Work::default();
    let pixels = u64::from(io.output_width) * u64::from(io.output_height);
    match &op.kind {
        ScheduledOpKind::Conv(c) => {
            let rgb = is_tight_rgb_conv(io, c);
            w.rgb = rgb;
            w.folded_rgb = is_fc_3x3_rgb(io, c);
            w.extrapolated =
                (rgb && io.output_dtype == DType::Fp16) || c.is_deconv || op.packed.dcomp.is_some();
            w.lut = c.lut_id.is_some();
            w.output_groups = u64::from(io.output_channels).div_ceil(16);
            let fp = io.input_dtype == DType::Fp16;
            let taps = u64::from(c.weights_height) * u64::from(c.weights_width);
            let px = u64::from(t.output_width) * u64::from(t.output_height);
            let staged = if t.staged_rows == 0 {
                t.input_height
            } else {
                t.staged_rows
            };
            w.wrb_in = c.wrb_in.is_some();
            w.wrb_out = c.wrb_out.is_some();
            if w.wrb_in {
                w.wrb_bytes = u64::from(t.input_height) * u64::from(t.input_width) * a;
            }
            if w.wrb_out {
                w.wrb_bytes = w.wrb_bytes.max(px * b);
            }
            if !w.wrb_in {
                w.read = u64::from(staged) * u64::from(t.input_width) * if rgb { 3 } else { a };
            }
            if !w.wrb_out {
                w.write = px * b;
            }
            if c.ew_add.is_some() {
                w.read += px * b;
                // The split read/write grant below needs a DDR sink.
                if w.wrb_out {
                    w.extrapolated = true;
                } else {
                    w.residual_bytes = px * b;
                }
            }
            w.data_banks = c.wrb_in.map_or(t.input_banks.clamp(4, 6), |v| v.bank_num);
            let start = c
                .wrb_in
                .map(|v| v.wt_start_bank)
                .or_else(|| c.wrb_out.map(|v| v.wt_start_bank))
                .unwrap_or(w.data_banks);
            w.weight_banks = 8u32.saturating_sub(start);
            // CNA WEIGHT_SIZE0 and CBUF_CON0 use the unpacked ring occupancy.
            let ic = u64::from(io.input_channels).div_ceil(16) * 16;
            let oc = u64::from(io.output_channels).div_ceil(2) * 2;
            let size = if rgb && !is_fc_3x3_rgb(io, c) {
                w.data_banks = 5;
                w.weight_banks = 3;
                64 * oc
            } else if rgb {
                // FirstConvRgbF3 packs three blocks of 16 bytes per output lane.
                w.data_banks = if t.output_height < io.output_height {
                    5
                } else {
                    4
                };
                w.weight_banks = 8 - w.data_banks;
                48 * oc.div_ceil(32) * 32
            } else {
                ic * taps
                    * if c.depthwise {
                        2
                    } else {
                        oc * if fp { 2 } else { 1 }
                    }
            };
            if !rgb && !c.depthwise && !c.is_deconv {
                // 16 FP16 or 32 INT8 output lanes per K group. Matches the
                // unpacked group footprint used by the F3 splitter.
                w.group_bytes = ic * taps * 32;
                w.pointwise = taps == 1;
                if op.packed.weights.is_some() && c.dynamic_weight.is_none() {
                    w.weight_phase = Some(op.packed.weight_arena_off % BURST as u32);
                }
                w.staged_pixels = u64::from(staged) * u64::from(t.input_width);
            }
            w.weight_reuse =
                t.num > 0 && size <= u64::from(w.weight_banks.saturating_sub(1)) * BANK;
            if !w.weight_reuse {
                w.weights = if op.packed.dcomp.is_some() {
                    op.packed.weights.as_ref()?.len() as u64
                } else {
                    size
                };
            }
            // Crossing C=32 or K=16 independently distinguishes the two
            // 512-MAC FP16 organizations. See the 396 MHz lane sweep.
            w.c_groups = if c.depthwise {
                a.div_ceil(64)
            } else {
                u64::from(io.input_channels).div_ceil(32)
            };
            w.k_groups = if c.depthwise {
                1
            } else {
                oc.div_ceil(if fp { 16 } else { 32 })
            };
            let positions = if c.is_deconv {
                u64::from(t.input_height) * u64::from(t.input_width)
            } else {
                px
            };
            // FirstConvRgbF3 folds a row of three RGB taps into one group.
            let steps = if rgb && taps == 9 { 3 } else { taps };
            w.core_quanta = positions * steps * w.c_groups * w.k_groups;
            w.output_pixels = px;
            w.dw = c.depthwise;
            if fp
                && w.dw
                && io.input_height == io.output_height
                && io.input_width == io.output_width
                && pixels % 2 == 1
            {
                w.odd_surfaces = (a + b) / BEAT;
            }
            w.wide = a >= 64;
            let pixels = u64::from(io.input_width) * u64::from(io.input_height);
            // Each surface atom occupies 16 bytes. Probe sweeps show a smaller
            // penalty immediately past a 32 KiB surface-stride boundary.
            w.aligned = !rgb && pixels % 2048 == 0;
            w.near_wrap = !rgb && pixels > 2048 && (1..=128).contains(&(pixels % 2048));
        }
        ScheduledOpKind::LutInit { .. } => {
            w.lut_writes = 2 * 513;
            w.read = 16;
            w.write = 16;
        }
        ScheduledOpKind::I8ToFp16 | ScheduledOpKind::Fp16ToI8 { .. } => {
            w.extrapolated = t.staged_rows > 0;
            let channels = if t.staged_rows > 0 {
                t.staged_rows
            } else {
                io.output_channels
            };
            w.read = pixels * atom_bytes(channels, io.input_dtype);
            w.write = pixels * atom_bytes(channels, io.output_dtype);
        }
        ScheduledOpKind::Elementwise(e) => {
            w.extrapolated = !matches!(e.broadcast, EwBroadcast::PerPixel);
            w.channel_slice = !w.extrapolated
                && io.input_index == e.input_b_index
                && io.input_channels > io.output_channels
                && e.a_ch_offset == e.b_ch_offset;
            if !w.extrapolated && pixels % 2 == 1 && io.input_dtype == DType::Fp16 {
                w.odd_surfaces = 3 * b / BEAT;
            }
            // RDMA uses the output cube. Channel-sliced Max can address
            // only a suffix of a much larger input allocation.
            let src = atom_bytes(io.output_channels, io.input_dtype);
            w.read = pixels * src
                + match e.broadcast {
                    EwBroadcast::PerPixel => pixels * src,
                    EwBroadcast::PerChannel => a,
                    EwBroadcast::PerChannelByPixel => pixels * 16,
                };
            w.write = pixels * b;
        }
        ScheduledOpKind::Resize => {
            w.extrapolated = io.output_width != io.input_width * 2;
            w.resize = true;
            w.read = u64::from(io.input_width) * u64::from(io.input_height) * 16;
            w.write = pixels * 16;
        }
        ScheduledOpKind::SpatialCrop2D(_) | ScheduledOpKind::SpatialScatter2D(_) => {
            let rows = match &op.kind {
                ScheduledOpKind::SpatialCrop2D(c) => c.h,
                ScheduledOpKind::SpatialScatter2D(s) => s.tile_h,
                _ => unreachable!(),
            };
            w.ppu = true;
            w.extrapolated = true;
            w.read = u64::from(t.input_banks) * u64::from(rows) * a;
            w.write = w.read;
        }
        ScheduledOpKind::Concat(_)
        | ScheduledOpKind::SpatialConcat(_)
        | ScheduledOpKind::SpatialSlice(_)
        | ScheduledOpKind::AtomTranspose(_) => {
            w.copy = true;
            w.extrapolated = !matches!(op.kind, ScheduledOpKind::Concat(_));
            w.read = match &op.kind {
                ScheduledOpKind::Concat(_) => pixels * atom_bytes(t.input_banks, io.output_dtype),
                ScheduledOpKind::SpatialConcat(_) => {
                    u64::from(t.input_height)
                        * u64::from(t.input_width)
                        * atom_bytes(t.input_banks, io.output_dtype)
                }
                ScheduledOpKind::SpatialSlice(s) => u64::from(s.len) * a,
                ScheduledOpKind::AtomTranspose(at) => {
                    u64::from(t.input_banks) * u64::from(at.s_in[t.num as usize]) * 16
                }
                _ => unreachable!(),
            };
            w.write = w.read;
        }
        ScheduledOpKind::MaxPool(pool) => {
            // The horizontal splitter stores tile widths in the two bank fields.
            w.ppu = true;
            let ih = u64::from(if t.input_height == 0 {
                io.input_height
            } else {
                t.input_height
            });
            let oh = u64::from(if t.output_height == 0 {
                io.output_height
            } else {
                t.output_height
            });
            w.read = u64::from(t.input_banks) * ih * a;
            w.write = u64::from(t.weights_banks) * oh * b;
            // Narrow split tails have a minimum service cost. These are
            // equivalent bytes, not extra AXI transactions.
            if io.output_width > t.weights_banks {
                w.split_ppu = true;
                let idle = u64::from(4u32.saturating_sub(t.weights_banks));
                w.ppu_tail_bytes = idle * (u64::from(pool.stride_x) * ih * a + oh * b);
            }
        }
    }
    Some(w)
}

#[derive(Debug, Default, Serialize)]
pub struct Issue {
    pub primary: Work,
    pub parallel: Option<Work>,
    pub load: u64,
    pub streamed_bytes: u64,
    pub stream: u64,
    pub burst_cycles: u64,
    pub weight_burst_ps: u64,
    #[serde(skip)]
    clock: Clock,
    pub group_refill: bool,
    pub refill_credit_bytes: u64,
    pub core: u64,
    #[serde(skip)]
    issue_gaps: u64,
    pub cna: u64,
    pub axi: u64,
    pub dpu: u64,
    pub wrb: u64,
    pub ppu: u64,
    pub startup: u64,
    pub write_start: u64,
    pub write_service: u64,
    pub cycles: u64,
}

// CBUF capacity and AXI payload geometry are independent of frequency.
const BANK: u64 = TargetSpec::rv1126b().cbuf_bank_bytes as u64;
const BEAT: u64 = 16;
const BURST: u64 = 16 * BEAT;

// The clock sweeps separate wall time from synchronous issue slots.
// Service times include contention at the calibration board's memory settings.
const SUBMIT_NS: u64 = 3_875;
const FEATURE_PS: u64 = 41_250;
const WEIGHT_PS: u64 = 52_500;
const PS_PER_US: u128 = 1_000_000;

#[derive(Debug, Clone, Copy)]
struct Clock(std::num::NonZeroU16);

impl Default for Clock {
    fn default() -> Self {
        Self(TargetSpec::rv1126b().npu_mhz)
    }
}

impl Clock {
    // The 396/510/600 MHz lane sweeps sustain one slot per cycle.
    // At 700/800 MHz a 16-slot packet takes about 17 cycles. This is
    // effective duty, not evidence for a specific hardware stall.
    fn issue_slots(self, slots: u64) -> u64 {
        let ramp = u64::from(self.0.get().saturating_sub(600).min(100));
        slots + (slots * ramp).div_ceil(16 * 100)
    }

    fn ps(self, ps: u64) -> u64 {
        (u128::from(ps) * u128::from(self.0.get())).div_ceil(PS_PER_US) as u64
    }

    fn ns(self, ns: u64) -> u64 {
        self.ps(ns * 1000)
    }

    // Round once per transfer, never once per beat or per burst.
    fn transfer(self, bytes: u64, burst_ps: u64) -> u64 {
        let beats = u128::from(bytes.div_ceil(BEAT));
        let demand = beats * u128::from(burst_ps) * u128::from(self.0.get());
        demand.div_ceil((BURST / BEAT) as u128 * PS_PER_US) as u64
    }
}

/// Model the two halves of the weight ring as alternating refill and
/// execution buffers. The ring sweep estimates the available overlap
/// from the free bytes in one half, capped at one bank. This is an
/// effective credit model, not a claim about physical FIFO depth.
fn group_pipeline(i: &Issue, mut record: impl FnMut(&'static str, u64, u64, u64)) -> u64 {
    let w = i.primary;
    let mut bus = i.cna;
    let mut core = 0u64;
    let mut dpu = 0u64;
    let mut ahead = 0;
    let mut pending = None;
    for k in 0..w.k_groups {
        let part = |total: u64| total * (k + 1) / w.k_groups - total * k / w.k_groups;
        if k * w.group_bytes < i.streamed_bytes {
            let refill = (core - ahead).max(bus);
            bus = refill + i.clock.transfer(w.group_bytes, i.weight_burst_ps);
            record("Weight read", refill, bus, w.group_bytes);
        }
        let start = core.max(bus);
        core = start + part(i.core);
        record("CORE", start, core, 0);
        ahead = i
            .clock
            .transfer(i.refill_credit_bytes, i.weight_burst_ps)
            .min(part(i.core) * i.refill_credit_bytes / BANK);
        // A nonempty prefetch queue continues to refill during
        // the inter-stripe issue gaps of compute-bound groups.
        if ahead > 0 && w.group_bytes > BANK {
            ahead = (ahead + part(i.issue_gaps))
                .min(part(i.core))
                .min(i.clock.transfer(w.group_bytes, i.weight_burst_ps));
        }
        // If prefetch gets the bus first the previous output waits.
        if let Some((duration, bytes)) = pending.take() {
            let a = bus.max(dpu.saturating_sub(duration));
            bus = a + duration;
            record("Feature write", a, bus, bytes);
        }
        let drain = dpu.max(core.saturating_sub(part(i.dpu))).max(start);
        dpu = drain + part(i.dpu);
        record("DPU", drain, dpu, 0);
        if w.write > 0 {
            let duration = part(i.write_service);
            let a = bus.max(drain).max(dpu.saturating_sub(duration));
            if k + 1 == w.k_groups || a + duration <= core - ahead {
                bus = a + duration;
                record("Feature write", a, bus, part(w.write));
            } else {
                pending = Some((duration, part(w.write)));
            }
        }
    }
    bus.max(core).max(dpu)
}

/// Schedule one 16-position packet at a time. Service is debited from
/// cumulative integer demands, so a short tail never pays for a full packet.
/// A downstream stage may consume the first pixel before the packet retires.
/// The return value is also used by estimate_engine without recording events.
pub(super) fn pipeline(i: &Issue, mut emit: impl FnMut(&'static str, u64, u64, u64)) -> u64 {
    let w = i.primary;
    let mut record = |name: &'static str, a: u64, b: u64, bytes: u64| {
        if name == "Feature write" && w.residual_bytes > 0 {
            // Both surfaces have the same layout and payload. A
            // sub-burst atom can share a clock with the write port.
            let mid = a + (b - a) / 2;
            emit("Feature read", a, mid.max(a + 1), bytes);
            emit(name, mid, b, bytes);
        } else {
            emit(name, a, b, bytes);
        }
    };
    if i.group_refill {
        return group_pipeline(i, record);
    }
    let n = w.output_pixels;
    let mut core = i.cna;
    let mut dpu = 0;
    let mut out = i.cna;
    let mut port = 0;
    let mut credit = 0;
    let mut sink_credit = 0;
    let mut pos = 0;
    while pos < n {
        let next = (pos + 16).min(n);
        let part = |total: u64| {
            let upto = |p: u64| (u128::from(total) * u128::from(p) / u128::from(n)) as u64;
            upto(next) - upto(pos)
        };
        // One queued packet at each link. A slot can be reused as soon
        // as its consumer starts. AXI arbitration can stall the output.
        let start = core.max(credit);
        core = start + part(i.core);
        record("CORE", start, core, 0);
        let lag = |demand: u64| part(demand).saturating_sub(demand.div_ceil(n));
        let drain = dpu
            .max(start + i.core.div_ceil(n))
            .max(sink_credit)
            .max(core.saturating_sub(lag(i.dpu)));
        credit = drain;
        dpu = drain + part(i.dpu);
        record("DPU", drain, dpu, 0);
        if i.wrb > 0 {
            let first = if w.wrb_out {
                drain.max(dpu.saturating_sub(lag(i.wrb)))
            } else {
                start
            };
            let begin = port.max(first);
            sink_credit = begin;
            port = begin + part(i.wrb);
            record("NBUF_WRB", begin, port, 0);
        }
        if i.stream > 0 {
            // Refill the weight ring on the same bus as result bursts.
            let begin = out;
            out += part(i.stream);
            // Accumulate sub-cycle fragments until a service slot exists.
            let sent = |slots: u64| {
                (u128::from(i.streamed_bytes) * u128::from(slots) / u128::from(i.stream)) as u64
            };
            let slots = (u128::from(i.stream) * u128::from(next) / u128::from(n)) as u64;
            record(
                "Weight read",
                begin,
                out,
                sent(slots) - sent(slots - part(i.stream)),
            );
        }
        if w.write > 0 {
            let ready = drain + i.dpu.div_ceil(n);
            let begin = out.max(ready).max(dpu.saturating_sub(lag(i.write_service)));
            sink_credit = begin;
            out = begin + part(i.write_service);
            record("Feature write", begin, out, part(w.write));
        }
        pos = next;
    }
    core.max(dpu).max(out).max(port)
}

fn issue_at(w: Work, parallel: Option<Work>, clock: Clock) -> Issue {
    let mut i = Issue {
        clock,
        primary: w,
        parallel,
        // The LUT program has two 513-entry command streams, eight
        // bytes per register write. Include command fetch in setup.
        startup: 400
            + w.lut_writes
                .max(clock.transfer(w.lut_writes * 8, WEIGHT_PS)),
        ..Default::default()
    };
    let pool = if w.ppu {
        w
    } else {
        parallel.unwrap_or_default()
    };
    let pool_bytes = pool.read + pool.write;
    // PPU line-store service includes unfilled slots on narrow tail strips.
    // The line store sustains about 52 clocks per 256 bytes at
    // the lower OPPs. At high clocks the external port is slower.
    let pool_volume = pool_bytes + pool.ppu_tail_bytes;
    let line_slots = (pool_volume.div_ceil(BEAT) * 52).div_ceil(BURST / BEAT);
    i.ppu =
        line_slots.max(clock.transfer(pool_volume, if pool.split_ppu { 72_500 } else { 71_250 }));
    if w.output_pixels != 0 {
        // The final bank is the wrap slot. A large K sweep refills
        // the ring while CORE consumes the resident prefix.
        let resident = u64::from(w.weight_banks.saturating_sub(1)) * BANK;
        // The wrap bank counts toward physical capacity, but cannot
        // extend the resident prefix. The ring sweep separates these limits.
        i.group_refill = w.k_groups > 1
            && w.weights > resident
            && w.group_bytes > BANK / 4
            && !(w.pointwise && w.weights <= 2 * resident && w.output_pixels >= 128)
            && w.wrb_bytes == 0
            && w.weights == w.group_bytes * w.k_groups;
        if i.group_refill {
            i.refill_credit_bytes = (u64::from(w.weight_banks) * BANK / 2)
                .saturating_sub(w.group_bytes)
                .min(BANK);
        }
        i.streamed_bytes = if i.group_refill {
            // A 256-position sweep exposes additional resident groups
            // before steady state. Keep room for the first refill. Only
            // apply this prefill when a full group fits in one bank.
            let prefix = if w.group_bytes <= BANK && w.staged_pixels >= 128 {
                w.staged_pixels
                    .div_ceil(256)
                    .min((resident / w.group_bytes).saturating_sub(1))
            } else {
                0
            };
            w.weights - prefix * w.group_bytes
        } else {
            w.weights.saturating_sub(resident)
        };
        // Phase sweeps hold scratch and tensor shapes fixed. A complete
        // aligned weight burst costs about 8 fewer clocks than a split one.
        let aligned = w.weight_phase == Some(0);
        let mut load_ps = 50_000;
        i.weight_burst_ps = WEIGHT_PS;
        if w.pointwise && w.weights >= BANK && w.weight_phase.is_some() {
            load_ps = if aligned { 40_000 } else { WEIGHT_PS };
            i.weight_burst_ps = if aligned { 45_000 } else { 55_000 };
        }
        // On short spatial sweeps the last group can overlap the
        // preceding group's execution even when the ring is resident.
        if w.pointwise
            && w.staged_pixels < 128
            && w.k_groups > 1
            && w.weights >= BANK
            && w.weights <= resident
            && w.weights == w.k_groups * w.group_bytes
        {
            i.streamed_bytes = w.group_bytes;
        }
        if w.pointwise && aligned && w.weights > resident && !i.group_refill {
            // Refill bursts interleave with output traffic.
            load_ps = 45_000;
            i.weight_burst_ps = 50_000;
        }
        i.burst_cycles = clock.transfer(BURST, i.weight_burst_ps);
        i.load = clock.transfer(w.weights - i.streamed_bytes, load_ps);
        i.stream = clock.transfer(i.streamed_bytes, i.weight_burst_ps);
        // Single-output DW reductions do not advance a row window.
        i.startup += if w.dw && w.output_pixels == 1 {
            clock.ns(200)
        } else {
            clock.ns(700)
        };
        i.startup += i.load;
        // The DPU reads the skip surface during drain. It does not pass
        // through the CNA input buffer. Charge its bytes to shared AXI.
        i.cna = clock.transfer(w.read - w.residual_bytes, FEATURE_PS);
        // Keep useful MAC slots separate from elapsed time.
        let px = w.output_pixels;
        // DW executes whole spatial stripes. A one-position reduction
        // still occupies all 16 slots. No extra output bytes are emitted.
        let issued = if w.dw || (w.weights > resident && w.group_bytes > 0) {
            w.core_quanta / px * px.next_multiple_of(16)
        } else {
            w.core_quanta
        };
        i.core = clock.issue_slots(issued);
        i.issue_gaps = i.core - issued;
        // DPU LUT consumes four channels per issue. Normal output packs
        // eight, with a half group drain for odd 16-channel tails.
        let groups = w.output_groups;
        let drain = if w.lut {
            4 * groups * px
        } else {
            2 * groups * px + (groups % 2) * px.div_ceil(2)
        };
        i.dpu = clock.issue_slots(drain);
        // Tight RGB has no padded surface stride. Non-LUT 3x3 stems
        // expose a distinct output cadence at 16/32/64 channels.
        if w.folded_rgb && !w.lut {
            let slots = px * (38 * groups).max(56);
            i.dpu = clock.issue_slots(slots).div_ceil(17);
        }
        // A paired 1x1 chain adds one DPU drain per output, not an
        // independent DDR transfer. Reserve the on-chip port concurrently.
        i.wrb = w.wrb_bytes.div_ceil(8);
        // Surface-stride sweeps show extra bus occupancy at 32 KiB
        // boundaries. Charge only the bus, never additional payload.
        let burst_ps = if w.residual_bytes > 0 && i.streamed_bytes == 0 {
            if w.residual_bytes > w.read - w.residual_bytes {
                46_250
            } else {
                42_500
            }
        } else if w.aligned {
            47_500
        } else if w.near_wrap || w.weight_reuse {
            43_750
        } else {
            FEATURE_PS
        };
        i.axi = clock.transfer(w.read + w.write + pool_bytes, burst_ps);
        if w.aligned && w.dw && w.wide {
            i.axi += clock.transfer(w.write, 13_750);
        }
        // At low clocks the output port saturates before external
        // memory. FP16 1x1 sweeps expose ~22 clocks per 16 beats.
        let drain_slots = (w.write.div_ceil(BEAT) * 22).div_ceil(BURST / BEAT);
        i.write_service = i
            .axi
            .saturating_sub(i.cna + clock.transfer(pool_bytes, burst_ps))
            .max(drain_slots);
    } else if !w.ppu {
        // DPU RDMA and WDMA interleave. A single-source copy has fewer
        // direction changes than the dual-read elementwise path.
        // Same-source channel extraction reads the two identical
        // ranges and writes one. The odd-stride sweep measures 48.75 ns
        // per 256 B including misalignment. Setup spans three bursts.
        let service_ps = if w.channel_slice && w.odd_surfaces > 0 {
            i.startup = clock.transfer(3 * BURST, 48_750);
            48_750
        } else if w.copy || w.resize {
            43_750
        } else {
            45_000
        };
        i.axi =
            clock.transfer(w.read + w.write, service_ps) + clock.transfer(pool_bytes, FEATURE_PS);
        i.dpu = (w.read.max(w.write)).div_ceil(BEAT);
        i.write_service = clock.transfer(w.write, service_ps);
        i.write_start = clock.transfer(w.read.min(BURST), service_ps);
    } else {
        i.axi = clock.transfer(pool_bytes, FEATURE_PS);
    }
    // Odd 16-byte surface strides alternate alignment at 32-byte
    // boundaries. Charge the observed excess occupancy, not extra bytes.
    if !w.channel_slice {
        i.axi += clock.ps(12_500 * w.odd_surfaces);
    }
    let write_done = if w.write == 0 {
        0
    } else {
        i.write_start + i.write_service
    };
    let finish = if w.output_pixels > 0 {
        pipeline(&i, |_, _, _, _| {})
    } else {
        write_done.max(i.dpu)
    }
    .max(i.axi)
    .max(i.ppu);
    i.cycles = i.startup + finish;
    i
}

pub struct Estimate {
    pub mhz: u16,
    pub submit_cycles: u64,
    pub cycles: Option<u64>,
    pub issues: Vec<Option<Issue>>,
}

pub fn estimate_schedule(p: &ScheduledProgram<'_>) -> Estimate {
    estimate_schedule_for_target(p, &TargetSpec::rv1126b())
}

pub fn estimate_schedule_for_target(p: &ScheduledProgram<'_>, target: &TargetSpec) -> Estimate {
    let clock = Clock(target.npu_mhz);
    let task = |(i, k): (usize, usize)| work(&p.ops[i], &p.ops[i].tasks[k]);
    let issues: Vec<_> = p
        .emit_task_schedule()
        .into_iter()
        .map(|(main, co)| {
            Some(issue_at(
                task(main)?,
                match co {
                    Some(c) => Some(task(c)?),
                    None => None,
                },
                clock,
            ))
        })
        .collect();
    let submit_cycles = if issues.is_empty() {
        0
    } else {
        clock.ns(SUBMIT_NS)
    };
    let cycles = issues
        .iter()
        .try_fold(submit_cycles, |sum, x| sum.checked_add(x.as_ref()?.cycles));
    Estimate {
        mhz: clock.0.get(),
        submit_cycles,
        cycles,
        issues,
    }
}

#[derive(Serialize)]
pub(super) struct F3Profile {
    version: u8,
    mhz: u16,
    cycles: Option<u64>,
    uncompressed_serial_cycles: Option<u64>,
    submit_cycles: u64,
    issues: Vec<Option<ProfileIssue>>,
}

#[derive(Serialize)]
struct ProfileIssue {
    #[serde(flatten)]
    issue: Issue,
    events: Vec<(&'static str, u64, u64, u64)>,
}

impl From<Issue> for ProfileIssue {
    fn from(issue: Issue) -> Self {
        let mut events = Vec::new();
        pipeline(&issue, |engine, start, end, bytes| {
            if end > start {
                events.push((engine, start, end, bytes));
            }
        });
        Self { issue, events }
    }
}

pub(super) fn profile(
    p: &ScheduledProgram<'_>,
    fp16_io: bool,
    target: &TargetSpec,
) -> F3Profile {
    let model = estimate_schedule_for_target(p, target);
    let base = estimate_engine(
        p.eng,
        p.graph,
        target,
        Plan {
            fp16_io,
            ..Plan::default()
        },
    )
    .ok()
    .and_then(|e| e.cycles);
    F3Profile {
        version: 2,
        mhz: model.mhz,
        cycles: model.cycles,
        uncompressed_serial_cycles: base,
        submit_cycles: model.submit_cycles,
        issues: model.issues.into_iter().map(|i| i.map(ProfileIssue::from)).collect(),
    }
}

#[cfg(test)]
mod tests {
    fn issue(w: Work, parallel: Option<Work>) -> Issue {
        issue_at(w, parallel, Clock::default())
    }
    use super::*;
    use crate::ir::graph::{ActKind, GraphOp, QuantParam, TensorRole};
    use crate::transformation::lowering::graph_to_engine::lower_graph_to_engine;

    #[test]
    fn candidate_banks_change_tiling_without_mutating_engine() {
        let mut graph = Graph::default();
        let q = QuantParam::PerTensor { scale: 0.01, zp: 0 };
        let mut add = |name: &str, shape, role| {
            graph.add_tensor(name.into(), shape, DType::Int8, q.clone(), role, None)
        };
        let x = add("x", vec![1, 64, 80, 64], TensorRole::Input);
        let w = add("w", vec![64, 64, 1, 1], TensorRole::Constant);
        let y = add("y", vec![1, 64, 80, 64], TensorRole::Output);
        let bias = graph.add_tensor(
            "bias".into(),
            vec![64],
            DType::Int32,
            q,
            TensorRole::Constant,
            None,
        );
        graph.inputs.push(x);
        graph.outputs.push(y);
        graph.add_node(
            "test".into(),
            GraphOp::Conv {
                stride: [1; 2],
                pads: [0; 4],
                dilation: [1; 2],
                group: 1,
                act: ActKind::None,
            },
            vec![x, w, bias],
            vec![y],
        );
        let target = TargetSpec::rv1126b();
        let eng = lower_graph_to_engine(&graph, &target, false).unwrap();
        let cost = |banks| {
            estimate_engine(
                &eng,
                &graph,
                &target,
                Plan {
                    partition: Some((0, banks)),
                    ..Plan::default()
                },
            )
        };
        let small = cost(4).unwrap();
        let large = cost(6).unwrap();
        assert_eq!(small.issues.len(), 2);
        assert_eq!(large.issues.len(), 1);
        assert!(small.issues[1].as_ref().unwrap().primary.weight_reuse);
        assert_eq!(small.issues[1].as_ref().unwrap().primary.weights, 0);
        assert!(small.cycles.unwrap() > large.cycles.unwrap());
        assert_eq!(cost(4).unwrap().cycles, small.cycles);
        assert!(cost(7).is_err());
    }

    #[test]
    fn frequency_separates_submission_compute_and_memory() {
        let at = |mhz| Clock(std::num::NonZeroU16::new(mhz).unwrap());
        let slow = at(396);
        let mid = at(600);
        let fast = at(800);
        assert_eq!(fast.ns(SUBMIT_NS), 3100);
        assert_eq!(mid.ns(SUBMIT_NS), 2325);
        assert_eq!(slow.ns(SUBMIT_NS), 1535);
        // 1000 bursts at 41.25 ns. Per-burst rounding would give 17000.
        assert_eq!(slow.transfer(1000 * BURST, FEATURE_PS), 16335);
        assert_eq!(fast.transfer(1000 * BURST, FEATURE_PS), 33000);
        assert_eq!(slow.issue_slots(1600), mid.issue_slots(1600));
        assert_eq!(at(650).issue_slots(1600), 1650);
        assert_eq!(fast.issue_slots(1600), 1700);
        let w = Work {
            read: BANK,
            write: BANK,
            output_pixels: 1024,
            core_quanta: 100_000,
            output_groups: 4,
            ..Default::default()
        };
        let a = issue_at(w, None, slow);
        let b = issue_at(w, None, fast);
        assert_eq!(a.core, 100_000);
        assert_eq!(b.core, 106_250);
        assert!(a.cna < b.cna);
        assert!(a.cycles * 800 > b.cycles * 396);
        assert_eq!(pipeline(&a, |_, _, _, _| {}) + a.startup, a.cycles);
        let pool = Work {
            read: BURST,
            ppu: true,
            ..Default::default()
        };
        assert_eq!(issue_at(pool, None, slow).ppu, 52);
        assert_eq!(issue_at(pool, None, fast).ppu, 57);
    }

    #[test]
    fn weight_phase_changes_service_without_changing_traffic() {
        let work = Work {
            read: 576 * 49 * 2,
            write: 160 * 49 * 2,
            weights: 576 * 160 * 2,
            pointwise: true,
            staged_pixels: 49,
            output_pixels: 49,
            output_groups: 10,
            weight_banks: 4,
            group_bytes: 576 * 32,
            k_groups: 10,
            core_quanta: 18 * 10 * 49,
            ..Default::default()
        };
        let at = |phase| {
            issue(
                Work {
                    weight_phase: Some(phase),
                    ..work
                },
                None,
            )
        };
        let aligned = at(0);
        assert!(aligned.cycles < at(64).cycles);
        assert_eq!(aligned.streamed_bytes, work.group_bytes);
        for phase in [0, 64, 128, 192] {
            let i = at(phase);
            let mut bytes = work.weights - i.streamed_bytes;
            pipeline(&i, |name, _, _, size| {
                if name == "Weight read" {
                    bytes += size;
                }
            });
            assert_eq!(bytes, work.weights);
        }
    }

    #[test]
    fn fused_skip_uses_drain_port_without_double_counting() {
        for weights in [32768, 307200] {
            let work = Work {
                read: 49152 + 16384,
                write: 16384,
                residual_bytes: 16384,
                weights,
                pointwise: true,
                weight_banks: 4,
                group_bytes: weights / 8,
                k_groups: 8,
                output_pixels: 64,
                output_groups: 8,
                core_quanta: 64 * 8 * 12,
                ..Default::default()
            };
            let i = issue(work, None);
            assert_eq!(i.cna, Clock::default().transfer(49152, FEATURE_PS));
            let mut ports = std::collections::HashMap::new();
            pipeline(&i, |name, a, b, bytes| {
                if bytes != 0 {
                    assert!(a >= i.cna && a < b && b <= i.cycles - i.startup);
                    *ports.entry(name.to_string()).or_insert(0) += bytes;
                }
            });
            assert_eq!(ports["Feature read"], work.residual_bytes);
            assert_eq!(ports["Feature write"], work.write);
        }
    }

    #[test]
    fn resident_prefix_and_refills_partition_the_weights() {
        let group = 128 * 9 * 32;
        for (staged_pixels, prefix) in [(49, 0), (256, 1), (257, 2), (1280, 4)] {
            let w = Work {
                read: staged_pixels * 256,
                write: 196 * 256,
                output_pixels: 196,
                staged_pixels,
                weights: group * 8,
                group_bytes: group,
                k_groups: 8,
                weight_banks: 4,
                core_quanta: 196 * 4 * 9 * 8,
                output_groups: 8,
                ..Default::default()
            };
            let i = issue(w, None);
            let mut bytes = 0;
            pipeline(&i, |name, _, _, payload| {
                if name == "Weight read" {
                    bytes += payload;
                }
            });
            assert_eq!(bytes, i.streamed_bytes);
            assert_eq!(bytes + group * prefix, w.weights);
            assert_eq!(i.load, Clock::default().transfer(group * prefix, 50_000));
        }
    }

    #[test]
    fn refill_respects_bank_capacity_and_payload() {
        for group_bytes in [90 * 1024, 144 * 1024] {
            let w = Work {
                read: 49 * 1024,
                write: 49 * 128,
                weights: group_bytes * 4,
                group_bytes,
                weight_banks: 4,
                k_groups: 4,
                output_groups: 4,
                output_pixels: 49,
                core_quanta: 49 * 144 * 4,
                ..Default::default()
            };
            let i = issue(w, None);
            assert!(i.group_refill);
            let mut last_core = 0;
            let mut bus = 0;
            let mut payload = 0;
            let mut groups = 0;
            let latency = pipeline(&i, |name, a, b, bytes| {
                if bytes > 0 {
                    assert!(a >= bus && b > a);
                    bus = b;
                    payload += bytes;
                }
                if name == "CORE" {
                    last_core = b;
                } else if name == "Weight read" {
                    if groups > 0 {
                        assert_eq!(a < last_core, group_bytes < 2 * BANK);
                    }
                    groups += 1;
                }
            });
            assert_eq!(groups, 4);
            assert_eq!(payload, w.weights + w.write);
            assert_eq!(latency + i.startup, i.cycles);
        }
    }

    #[test]
    fn packet_schedule_preserves_port_order_and_payload() {
        let w = Work {
            read: 49 * 640,
            write: 49 * 1920,
            weights: 614400,
            weight_banks: 4,
            output_pixels: 49,
            output_groups: 60,
            core_quanta: 49 * 10 * 60,
            ..Default::default()
        };
        let i = issue(w, None);
        assert_eq!(i.streamed_bytes, w.weights - 3 * BANK);
        let mut end = std::collections::HashMap::new();
        let mut payload = 0;
        let mut first_core = None;
        let mut last_weight = 0;
        let latency = pipeline(&i, |name, a, b, bytes| {
            assert!(a >= end.insert(name.to_owned(), b).unwrap_or(0));
            assert!(a < b && b + i.startup <= i.cycles);
            if name == "CORE" {
                first_core.get_or_insert(a);
            }
            if name == "Weight read" {
                last_weight = b;
            }
            payload += bytes;
        });
        assert_eq!(payload, w.write + i.streamed_bytes);
        assert!(first_core.unwrap() < last_weight);
        assert_eq!(latency + i.startup, i.cycles);
    }

    #[test]
    fn shared_bus_limits_coissue() {
        let a = Work {
            read: 65536,
            write: 65536,
            output_pixels: 512,
            ..Work::default()
        };
        let b = Work {
            read: 65536,
            write: 16384,
            ppu: true,
            ..Work::default()
        };
        let paired = issue(a, Some(b));
        assert!(paired.axi > paired.ppu);
        assert!(paired.cycles > issue(a, None).cycles);
        assert!(paired.cycles < issue(a, None).cycles + issue(b, None).cycles);
    }
}
