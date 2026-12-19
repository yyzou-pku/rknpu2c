// SPDX-License-Identifier: AGPL-3.0-only
//! Compiler-side RV1126B hardware-timestamp marker instrumentation and sidecar
//! metadata (`*.profile.json`) serialization.

use anyhow::Result;
use rknpu_pac::f3 as pac;
use std::fmt::Write as _;
use std::path::Path;

/// Instrumentation granularity for `--profile`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum ProfileMode {
    /// No profiling markers emitted (default).
    #[default]
    None,
    /// Insert a timestamp marker after every emitted NPU task.
    Full,
    /// Insert markers only at statically low-perturbation task boundaries
    /// (skips NBUF weight/data reuse boundaries, LutInit, and non-RAW DPU-only boundaries).
    Safe,
}

impl ProfileMode {
    pub fn as_str(self) -> &'static str {
        match self {
            ProfileMode::None => "none",
            ProfileMode::Full => "full",
            ProfileMode::Safe => "safe",
        }
    }
}

/// Number of 64-bit RegCmd words per marker task (62 DPU/RDMA + 4 PC/global tail).
pub const MARKER_PACKED_WORDS: u32 = 66;
/// Byte size of one marker task's RegCmd payload (`66 * 8`).
pub const MARKER_REGCMD_BYTES: u32 = MARKER_PACKED_WORDS * 8;
/// `PC_DATA_AMOUNT` value for chaining into a marker task (`66 / 2 - 1`).
pub const MARKER_PC_AMT: u32 = MARKER_PACKED_WORDS / 2 - 1;
/// Stride in bytes between consecutive marker timestamp output slots in DDR.
pub const SLOT_DST_STRIDE: u32 = 128;

/// Base 62-word DPU+DPU_RDMA 64B (1x1x16) copy template for RV1126B F3.
/// Words `[5]` (`0x4018` DPU.DST_BASE_ADDR) and `[45]` (`0x5018` DPU_RDMA.SRC_BASE_ADDR)
/// are patched with the model-relative `dst_off` and `src_off`.
const MARKER_DPU_TEMPLATE: [u64; 62] = [
    0x1001_0000_000e_4004,
    0x2001_0000_000e_5004,
    0x1001_0000_0005_400c,
    0x1001_0000_0000_4010,
    0x1001_0000_0000_4014,
    0x1001_0000_0000_4018, // [5] DPU.DST_BASE_ADDR
    0x1001_0000_0004_401c,
    0x1001_0000_0003_4020,
    0x1001_0000_0000_4024,
    0x1001_0000_0000_4028,
    0x1001_0000_000f_402c,
    0x1001_000f_0f00_4030,
    0x1001_0000_0003_4034,
    0x1001_0000_0053_4038,
    0x1001_0000_0000_403c,
    0x1001_0000_0002_4044,
    0x1001_8000_0000_4048,
    0x1001_7fff_ffff_404c,
    0x1001_0002_0000_4050,
    0x1001_8000_0000_4058,
    0x1001_7fff_ffff_405c,
    0x1001_0000_0903_4060,
    0x1001_8000_0000_406c,
    0x1001_7fff_ffff_4070,
    0x1001_8000_0000_4074,
    0x1001_7fff_ffff_4078,
    0x1001_0100_41c1_407c,
    0x1001_0000_0000_4080,
    0x1001_0000_0001_4084,
    0x1001_8000_0000_4088,
    0x1001_7fff_ffff_408c,
    0x1001_8000_0000_40a4,
    0x1001_7fff_ffff_40a8,
    0x1001_0000_0000_40ac,
    0x1001_0001_0001_40b0,
    0x1001_0000_0000_40b4,
    0x1001_0000_0000_40b8,
    0x1001_0000_0000_40bc,
    0x1001_0444_0000_40c0,
    0x1001_0000_0000_40c8,
    0x1001_0000_0000_40cc,
    0x1001_0040_ffff_40d0,
    0x2001_0000_0003_500c,
    0x2001_0000_0000_5010,
    0x2001_0000_000f_5014,
    0x2001_0000_0000_5018, // [45] DPU_RDMA.SRC_BASE_ADDR
    0x2001_0000_0000_501c,
    0x2001_0000_0000_5020,
    0x2001_0000_0000_5024,
    0x2001_0000_0000_5028,
    0x2001_0000_0000_502c,
    0x2001_0000_0000_5030,
    0x2001_0000_0001_5034,
    0x2001_0000_0000_5038,
    0x2001_0000_0000_5040,
    0x2001_0000_0009_5044,
    0x2001_0000_0000_5048,
    0x2001_0000_0000_504c,
    0x2001_0000_0000_5064,
    0x2001_0000_0000_506c,
    0x2001_0000_0000_5078,
    0x2001_0000_0000_507c,
];

/// Emit a 66-word RV1126B DPU marker RegCmd that copies 64 bytes from `src_off`
/// (the hardware-timer-updated DDR slot) to `dst_off` (marker output slot) and
/// chains to `(next_addr, next_amt)`.
pub fn emit_marker_regcmd_f3(
    src_off: u32,
    dst_off: u32,
    next_addr: u32,
    next_amt: u32,
) -> [u64; MARKER_PACKED_WORDS as usize] {
    let mut out = [0u64; MARKER_PACKED_WORDS as usize];
    out[..62].copy_from_slice(&MARKER_DPU_TEMPLATE);
    out[5] = pac::pack_word(pac::TARGET_DPU, 0x4018, dst_off);
    out[45] = pac::pack_word(pac::TARGET_DPU_RDMA, 0x5018, src_off);
    out[62] = pac::pack_word(pac::TARGET_PC, pac::pc::base_address::ADDR, next_addr);
    out[63] = pac::pack_word(pac::TARGET_PC, pac::pc::register_amounts::ADDR, next_amt);
    out[64] = pac::pack_word(pac::TARGET_PC_SYNC, 0, 0);
    out[65] = pac::pack_word(pac::TARGET_GLOBAL, pac::global::operation_enable::ADDR, 0x18);
    out
}

/// Per-original-task static properties used for `safe` boundary selection and
/// sidecar metadata generation.
#[derive(Clone, Debug)]
pub struct TaskProfileInfo {
    pub orig_task_idx: u32,
    pub op_idx: u32,
    pub op_type: String,
    pub op_name: String,
    pub en_mask: u32,
    pub is_lut_init: bool,
    pub wt_reuse: bool,
    pub data_reuse: bool,
    pub dst_addrs: [u32; 2],
    pub src_addrs: [u32; 4],
    pub macs: u64,
    pub weight_bytes: u64,
    pub act_bytes: u64,
}

impl TaskProfileInfo {
    pub fn has_raw_dep_to(&self, next: &Self) -> bool {
        for &o in &self.dst_addrs {
            if o == 0 {
                continue;
            }
            for &i in &next.src_addrs {
                if i != 0 && o == i {
                    return true;
                }
            }
        }
        false
    }
}

/// Plan which original task indices receive a trailing marker task.
/// Returns `(marker_after_tasks, skipped_reuse, skipped_dpu_noraw)`.
pub fn plan_markers(mode: ProfileMode, tasks: &[TaskProfileInfo]) -> (Vec<usize>, usize, usize) {
    if mode == ProfileMode::None || tasks.is_empty() {
        return (Vec::new(), 0, 0);
    }
    let n = tasks.len();
    let mut after = Vec::with_capacity(n);
    let mut skipped_reuse = 0usize;
    let mut skipped_dpu_noraw = 0usize;
    for i in 0..n {
        if mode == ProfileMode::Full || i + 1 == n {
            after.push(i);
            continue;
        }
        let cur = &tasks[i];
        let nxt = &tasks[i + 1];
        if nxt.wt_reuse || nxt.data_reuse {
            skipped_reuse += 1;
        } else if cur.is_lut_init || (cur.en_mask == 0x18 && !cur.has_raw_dep_to(nxt)) {
            skipped_dpu_noraw += 1;
        } else {
            after.push(i);
        }
    }
    (after, skipped_reuse, skipped_dpu_noraw)
}

#[derive(Clone, Debug)]
pub struct SpanOpEntry {
    pub op_idx: u32,
    pub op_type: String,
    pub op_name: String,
    pub tasks: u32,
    pub macs: u64,
    pub weight_bytes: u64,
    pub act_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct ProfileSpanMeta {
    pub span_idx: usize,
    pub marker_idx: usize,
    pub task_start: usize,
    pub task_end: usize,
    pub task_count: usize,
    pub macs: u64,
    pub weight_bytes: u64,
    pub act_bytes: u64,
    pub ops: Vec<SpanOpEntry>,
}

#[derive(Clone, Debug)]
pub struct ProfileMeta {
    pub mode: ProfileMode,
    pub model_name: String,
    pub total_orig_tasks: usize,
    pub total_emitted_tasks: usize,
    pub marker_count: usize,
    pub skipped_reuse: usize,
    pub skipped_dpu_noraw: usize,
    pub slot_src_offset: u32,
    pub slot_dst_offset: u32,
    pub slot_dst_stride: u32,
    pub spans: Vec<ProfileSpanMeta>,
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Serialize `ProfileMeta` to a clean, self-contained JSON sidecar file.
pub fn write_profile_json(path: &Path, meta: &ProfileMeta) -> Result<()> {
    let mut s = String::with_capacity(meta.spans.len() * 256 + 512);
    writeln!(s, "{{").unwrap();
    writeln!(s, "  \"schema_version\": 1,").unwrap();
    writeln!(s, "  \"mode\": {},", json_escape(meta.mode.as_str())).unwrap();
    writeln!(s, "  \"model\": {},", json_escape(&meta.model_name)).unwrap();
    writeln!(s, "  \"total_orig_tasks\": {},", meta.total_orig_tasks).unwrap();
    writeln!(s, "  \"total_emitted_tasks\": {},", meta.total_emitted_tasks).unwrap();
    writeln!(s, "  \"marker_count\": {},", meta.marker_count).unwrap();
    writeln!(s, "  \"skipped_reuse\": {},", meta.skipped_reuse).unwrap();
    writeln!(s, "  \"skipped_dpu_noraw\": {},", meta.skipped_dpu_noraw).unwrap();
    writeln!(s, "  \"slot_src_offset\": {},", meta.slot_src_offset).unwrap();
    writeln!(s, "  \"slot_dst_offset\": {},", meta.slot_dst_offset).unwrap();
    writeln!(s, "  \"slot_dst_stride\": {},", meta.slot_dst_stride).unwrap();
    writeln!(s, "  \"spans\": [").unwrap();
    for (si, sp) in meta.spans.iter().enumerate() {
        writeln!(s, "    {{").unwrap();
        writeln!(s, "      \"span_idx\": {},", sp.span_idx).unwrap();
        writeln!(s, "      \"marker_idx\": {},", sp.marker_idx).unwrap();
        writeln!(s, "      \"task_start\": {},", sp.task_start).unwrap();
        writeln!(s, "      \"task_end\": {},", sp.task_end).unwrap();
        writeln!(s, "      \"task_count\": {},", sp.task_count).unwrap();
        writeln!(s, "      \"macs\": {},", sp.macs).unwrap();
        writeln!(s, "      \"weight_bytes\": {},", sp.weight_bytes).unwrap();
        writeln!(s, "      \"act_bytes\": {},", sp.act_bytes).unwrap();
        write!(s, "      \"ops\": [").unwrap();
        for (oi, op) in sp.ops.iter().enumerate() {
            if oi > 0 {
                write!(s, ", ").unwrap();
            }
            write!(
                s,
                "{{\"op_idx\": {}, \"op_type\": {}, \"name\": {}, \"tasks\": {}, \"macs\": {}, \"weight_bytes\": {}, \"act_bytes\": {}}}",
                op.op_idx,
                json_escape(&op.op_type),
                json_escape(&op.op_name),
                op.tasks,
                op.macs,
                op.weight_bytes,
                op.act_bytes
            )
            .unwrap();
        }
        writeln!(s, "]").unwrap();
        if si + 1 < meta.spans.len() {
            writeln!(s, "    }},").unwrap();
        } else {
            writeln!(s, "    }}").unwrap();
        }
    }
    writeln!(s, "  ]").unwrap();
    writeln!(s, "}}").unwrap();
    std::fs::write(path, s)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marker_regcmd_patches_src_dst_and_chain() {
        let w = emit_marker_regcmd_f3(0x009c_5000, 0x009c_6080, 0x0001_2340, 70);
        assert_eq!(pac::unpack_word(w[5]), (pac::TARGET_DPU, 0x4018, 0x009c_6080));
        assert_eq!(
            pac::unpack_word(w[45]),
            (pac::TARGET_DPU_RDMA, 0x5018, 0x009c_5000)
        );
        assert_eq!(
            pac::unpack_word(w[62]),
            (pac::TARGET_PC, pac::pc::base_address::ADDR, 0x0001_2340)
        );
        assert_eq!(
            pac::unpack_word(w[63]),
            (pac::TARGET_PC, pac::pc::register_amounts::ADDR, 70)
        );
        assert_eq!(
            pac::unpack_word(w[65]),
            (pac::TARGET_GLOBAL, pac::global::operation_enable::ADDR, 0x18)
        );
    }

    #[test]
    fn safe_mode_skips_reuse_and_non_raw_dpu() {
        let mk = |idx, en, wtr, dtr, dst, src| TaskProfileInfo {
            orig_task_idx: idx,
            op_idx: idx,
            op_type: "Conv".into(),
            op_name: format!("t{idx}"),
            en_mask: en,
            is_lut_init: false,
            wt_reuse: wtr,
            data_reuse: dtr,
            dst_addrs: [dst, 0],
            src_addrs: [src, 0, 0, 0],
            macs: 0,
            weight_bytes: 0,
            act_bytes: 0,
        };
        let tasks = vec![
            mk(0, 0x1d, false, false, 0x1000, 0x0100),
            mk(1, 0x1d, true, false, 0x2000, 0x1000),  // wt_reuse -> skip after 0
            mk(2, 0x18, false, false, 0x3000, 0x2000), // raw from 1 -> mark after 1
            mk(3, 0x1d, false, false, 0x4000, 0x9999), // non-RAW after DPU-only 2 -> skip after 2
        ];
        let (full, sr_f, sd_f) = plan_markers(ProfileMode::Full, &tasks);
        assert_eq!(full, vec![0, 1, 2, 3]);
        assert_eq!((sr_f, sd_f), (0, 0));

        let (safe, sr_s, sd_s) = plan_markers(ProfileMode::Safe, &tasks);
        assert_eq!(safe, vec![1, 3]);
        assert_eq!((sr_s, sd_s), (1, 1));
    }
}
