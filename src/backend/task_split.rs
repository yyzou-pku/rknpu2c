//! Pure Rust RV1126B / RK3576 (F2/F3) CBUF banking and row-window task splitter.

use crate::backend::coefs::align_up;
use crate::target::{SocKind, TargetSpec};

pub const FEATURE_ATOMIC_SIZE: u32 = 16;
pub const CBUF_ENTRY_SIZE: u32 = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpKind {
    Conv2d,
    ConvTranspose,
    Add,
    Mul,
    MaxPool,
    Concat,
    Resize,
    LutInit,
    Fp16ToI8,
}

#[derive(Debug, Clone, Default)]
pub struct SplitTask {
    pub num: u32,
    pub input_width: u32,
    pub input_height: u32,
    pub output_width: u32,
    pub output_height: u32,
    pub staged_rows: u32,
    pub input_offset: u32,
    pub output_offset: u32,
    pub cbuf_input_row_start: u32,
    pub cbuf_reuse_row: u32,
    pub input_banks: u32,
    pub weights_banks: u32,
    pub pad_top: u32,
    pub pad_bottom: u32,
    pub pad_left: u32,
    pub pad_right: u32,
}

pub struct SplitOpInfo {
    pub op_kind: OpKind,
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
    pub padding_same: bool,
    pub depthwise: bool,
    pub pytorch_pad: bool,
    pub pool_kw: u32,
    pub pool_stride: u32,
    pub pool_pad_top: u32,
    pub pool_pad_bottom: u32,
    pub pool_pad_left: u32,
    pub pool_pad_right: u32,
    pub concat_channels: Vec<u32>,
}

pub fn entries_per_slice(in_w: u32, in_c: u32) -> u32 {
    let atomics_per_entry = CBUF_ENTRY_SIZE / FEATURE_ATOMIC_SIZE;
    let total_c_atomics = in_c.div_ceil(FEATURE_ATOMIC_SIZE);
    let last_c_atomics = total_c_atomics % atomics_per_entry;
    let int_c_entries = (total_c_atomics / atomics_per_entry) * in_w;
    let frac_c_entries = if last_c_atomics == 3 {
        in_w
    } else {
        (last_c_atomics * in_w).div_ceil(atomics_per_entry)
    };
    int_c_entries + frac_c_entries
}

fn calc_explicit_padding(op: &SplitOpInfo) -> (u32, u32, u32, u32) {
    if op.padding_same && op.weights_width > 1 {
        let pad_w = ((op.output_width - 1) * op.stride_x + op.weights_width)
            .saturating_sub(op.input_width);
        let pad_h = ((op.output_height - 1) * op.stride_y + op.weights_height)
            .saturating_sub(op.input_height);
        if op.pytorch_pad {
            let pl = (pad_w + 1) / 2;
            let pr = pad_w - pl;
            let pt = (pad_h + 1) / 2;
            let pb = pad_h - pt;
            (pt, pb, pl, pr)
        } else {
            let pl = pad_w / 2;
            let pr = pad_w - pl;
            let pt = pad_h / 2;
            let pb = pad_h - pt;
            (pt, pb, pl, pr)
        }
    } else {
        (0, 0, 0, 0)
    }
}

pub fn split_tasks_f3(op: &SplitOpInfo, target: &TargetSpec) -> Vec<SplitTask> {
    match op.op_kind {
        OpKind::Concat => {
            let mut tasks = Vec::new();
            let mut ch_off = 0u32;
            for (k, &ch) in op.concat_channels.iter().enumerate() {
                tasks.push(SplitTask {
                    num: k as u32,
                    input_offset: 0,
                    output_offset: ch_off * op.output_height * op.output_width,
                    input_banks: ch,
                    ..Default::default()
                });
                ch_off += align_up(ch as usize, FEATURE_ATOMIC_SIZE as usize) as u32;
            }
            return tasks;
        }
        OpKind::Resize => {
            let planes = op.input_channels.div_ceil(FEATURE_ATOMIC_SIZE);
            let in_plane = op.input_height * op.input_width * FEATURE_ATOMIC_SIZE;
            let out_plane = op.output_height * op.output_width * FEATURE_ATOMIC_SIZE;
            return (0..planes)
                .map(|p| SplitTask {
                    num: p,
                    input_offset: p * in_plane,
                    output_offset: p * out_plane,
                    ..Default::default()
                })
                .collect();
        }
        OpKind::LutInit | OpKind::Add | OpKind::Mul | OpKind::Fp16ToI8 => {
            return vec![SplitTask::default()];
        }
        OpKind::MaxPool => {
            let full_iw = op.input_width;
            let full_ow = op.output_width;
            let kw = if op.pool_kw > 0 { op.pool_kw } else { 5 };
            let st = if op.pool_stride > 0 { op.pool_stride } else { 1 };
            let max_ow = if 18 >= kw { (18 - kw) / st + 1 } else { 1 };
            let mut tasks = Vec::new();
            let mut x0 = 0u32;
            while x0 < full_ow {
                let ow = max_ow.min(full_ow - x0);
                let pad_l = if x0 == 0 { op.pool_pad_left } else { 0 };
                let pad_r = if x0 + ow >= full_ow { op.pool_pad_right } else { 0 };
                let raw_x0 = (x0 * st) as i32 - op.pool_pad_left as i32;
                let in_x0 = raw_x0.max(0) as u32;
                let raw_x1 = ((x0 + ow - 1) * st + kw) as i32 - op.pool_pad_left as i32;
                let in_x1 = full_iw.min(raw_x1.max(1) as u32);
                let iw = in_x1 - in_x0;
                tasks.push(SplitTask {
                    num: tasks.len() as u32,
                    input_offset: in_x0 * FEATURE_ATOMIC_SIZE,
                    output_offset: x0 * FEATURE_ATOMIC_SIZE,
                    input_banks: iw,
                    weights_banks: ow,
                    pad_left: pad_l,
                    pad_right: pad_r,
                    pad_top: op.pool_pad_top,
                    pad_bottom: op.pool_pad_bottom,
                    ..Default::default()
                });
                x0 += ow;
            }
            return tasks;
        }
        OpKind::ConvTranspose => {
            // Native CNA 2x2 stride-2 deconvolution, row-window tiled by CBUF budget
            let cbuf_entries_per_bank = 512u32;
            let eps = entries_per_slice(op.input_width, op.input_channels);
            let usable_entries = (if target.soc == SocKind::Rv1126b { 3 } else { 5 }) * cbuf_entries_per_bank;
            let max_iwin = (usable_entries / eps.max(1)).max(1).min(op.input_height);
            let line_in = op.input_width * FEATURE_ATOMIC_SIZE;
            let line_out = op.output_width * FEATURE_ATOMIC_SIZE;
            let mut tasks = Vec::new();
            let mut in_start = 0u32;
            while in_start < op.input_height {
                let win_irows = max_iwin.min(op.input_height - in_start);
                let win_orows = win_irows * op.stride_y;
                tasks.push(SplitTask {
                    num: tasks.len() as u32,
                    input_width: op.input_width,
                    input_height: win_irows,
                    output_width: op.output_width,
                    output_height: win_orows,
                    staged_rows: win_irows,
                    input_offset: in_start * line_in,
                    output_offset: (in_start * op.stride_y) * line_out,
                    cbuf_input_row_start: 0,
                    cbuf_reuse_row: 0,
                    input_banks: 4,
                    weights_banks: 4,
                    pad_top: 1,
                    pad_bottom: 1,
                    pad_left: 1,
                    pad_right: 1,
                });
                in_start += win_irows;
            }
            return tasks;
        }
        OpKind::Conv2d => {}
    }

    let cbuf_entries_per_bank = 512u32;
    let cbuf_banks = target.cbuf_banks as u32;
    let eps = entries_per_slice(op.input_width, op.input_channels);
    let in_banks_req = (eps * op.input_height).div_ceil(cbuf_entries_per_bank);
    let mut wt_bytes = op.weights_width * op.weights_height * op.input_channels;
    if !op.depthwise {
        wt_bytes *= op.output_channels;
    }
    let wt_entries = wt_bytes.div_ceil(CBUF_ENTRY_SIZE);
    let wt_banks_req = wt_entries.div_ceil(cbuf_entries_per_bank) + 1;

    let (avail_in_banks, avail_wt_banks) = if wt_banks_req + 1 < cbuf_banks {
        (cbuf_banks - wt_banks_req, wt_banks_req)
    } else {
        (7, cbuf_banks.saturating_sub(7))
    };

    let (pad_top, pad_bottom, pad_left, pad_right) = calc_explicit_padding(op);

    let is_fc_4x4 = !op.depthwise
        && op.input_channels == 3
        && op.weights_width == 4
        && op.weights_height == 4
        && op.stride_x == 4 && op.stride_y == 4
        && op.input_width % 16 == 0
        && op.input_height % 4 == 0;
    if is_fc_4x4 {
        let full_oh = op.output_height;
        let max_orows = (5040u32 / op.output_width.max(1)).max(1);
        let mut tasks = Vec::new();
        let mut out_start = 0u32;
        while out_start < full_oh {
            let orows = max_orows.min(full_oh - out_start);
            let irows = orows * 4;
            tasks.push(SplitTask {
                num: tasks.len() as u32,
                input_width: op.input_width,
                input_height: irows,
                output_width: op.output_width,
                output_height: orows,
                staged_rows: irows,
                input_offset: (out_start * 4) * op.input_width * 3,
                output_offset: out_start * op.output_width * FEATURE_ATOMIC_SIZE,
                ..Default::default()
            });
            out_start += orows;
        }
        return tasks;
    }

    let usable_entries = (if target.soc == SocKind::Rv1126b { 3 } else { 5 }) * cbuf_entries_per_bank;
    let over_budget = eps * op.input_height > usable_entries;
    let is_mbnet_fc = op.input_channels <= 4
        && !op.depthwise
        && op.weights_width == 3
        && op.weights_height == 3
        && op.stride_x == 2 && op.stride_y == 2
        && op.input_width == 224
        && op.input_height == 224;

    if !is_mbnet_fc && (op.input_width >= 112 || over_budget) {
        let full_oh = op.output_height;
        let in_h = op.input_height;
        let max_iwin = (usable_entries / eps).max(1);
        let stride = op.stride_y;
        let kh = op.weights_height;
        let line_in = op.input_width * FEATURE_ATOMIC_SIZE;
        let line_out = op.output_width * FEATURE_ATOMIC_SIZE;
        let total_entries = (if target.soc == SocKind::Rv1126b { 6 } else { 10 }) * cbuf_entries_per_bank;

        let mut tasks = Vec::new();
        let mut out_start = 0u32;
        let mut cbuf_rows = 0u32;
        let mut staged_end = 0u32;
        let mut cbuf_base = 0u32;

        while out_start < full_oh {
            let base = out_start * stride;
            let in_lo = base.saturating_sub(pad_top);
            let max_hi = in_lo + max_iwin - 1;
            let span = max_hi + pad_top + 1;
            let mut out_end = if span >= kh {
                (span - kh) / stride + 1
            } else {
                out_start + 1
            };
            out_end = full_oh.min(out_end.max(out_start + 1));
            let win_orows = out_end - out_start;
            let hi = (out_end - 1) * stride + kh - 1;
            let in_hi = (in_h - 1).min(hi.saturating_sub(pad_top));
            let win_irows = in_hi - in_lo + 1;
            let last = out_end >= full_oh;

            let mut new_lo = in_lo.max(staged_end);
            let mut staged = if in_hi >= new_lo { in_hi - new_lo + 1 } else { 0 };
            if (cbuf_rows + staged) * eps > total_entries {
                cbuf_base = in_lo;
                cbuf_rows = 0;
                new_lo = in_lo;
                staged = win_irows;
            }

            tasks.push(SplitTask {
                num: tasks.len() as u32,
                input_width: op.input_width,
                input_height: win_irows,
                output_width: op.output_width,
                output_height: win_orows,
                staged_rows: staged,
                input_offset: new_lo * line_in,
                output_offset: out_start * line_out,
                cbuf_input_row_start: cbuf_rows,
                cbuf_reuse_row: in_lo - cbuf_base,
                input_banks: avail_in_banks,
                weights_banks: avail_wt_banks,
                pad_top: if out_start == 0 { pad_top } else { 0 },
                pad_bottom: if last { pad_bottom } else { 0 },
                pad_left,
                pad_right,
            });
            cbuf_rows += staged;
            staged_end = in_hi + 1;
            out_start = out_end;
        }
        return tasks;
    }

    // Single-task full input + full weights
    vec![SplitTask {
        num: 0,
        input_width: op.input_width,
        input_height: op.input_height,
        output_width: op.output_width,
        output_height: op.output_height,
        staged_rows: 0,
        input_offset: 0,
        output_offset: 0,
        cbuf_input_row_start: 0,
        cbuf_reuse_row: 0,
        input_banks: in_banks_req,
        weights_banks: cbuf_banks.saturating_sub(in_banks_req),
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
    }]
}
