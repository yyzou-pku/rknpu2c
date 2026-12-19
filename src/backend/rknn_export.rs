// SPDX-License-Identifier: AGPL-3.0-only
//! RKNN v0x1004 binary container and FlatBuffer config exporter.

use std::fs::File;
use std::io::Write;
use std::path::Path;

const FEATURE_ATOMIC_SIZE: u32 = 16;

#[inline]
fn align_up(x: u32, a: u32) -> u32 {
    (x + (a - 1)) & !(a - 1)
}

/// Minimal backward-growing FlatBuffer builder producing byte-exact RKNN v1004 configs.
struct FbBuilder {
    buf: Vec<u8>,
    head: usize,
}

enum FbFieldVal {
    U8(u8),
    U32(u32),
    Ref(u32),
}

struct FbField {
    slot: u16,
    val: FbFieldVal,
}

impl FbBuilder {
    fn new(cap: usize) -> Self {
        Self {
            buf: vec![0u8; cap],
            head: cap,
        }
    }

    fn off(&self) -> u32 {
        (self.buf.len() - self.head) as u32
    }

    fn pad(&mut self, align: usize) {
        let cur = self.buf.len() - self.head;
        let pad = (align - (cur % align)) % align;
        self.head -= pad;
        self.buf[self.head..self.head + pad].fill(0);
    }

    fn push_bytes(&mut self, data: &[u8]) {
        self.head -= data.len();
        self.buf[self.head..self.head + data.len()].copy_from_slice(data);
    }

    fn push_u8(&mut self, v: u8) {
        self.head -= 1;
        self.buf[self.head] = v;
    }

    fn push_u16(&mut self, v: u16) {
        self.push_bytes(&v.to_le_bytes());
    }

    fn push_u32(&mut self, v: u32) {
        self.push_bytes(&v.to_le_bytes());
    }

    fn push_i32(&mut self, v: i32) {
        self.push_bytes(&v.to_le_bytes());
    }

    fn push_ref(&mut self, target_off: u32) {
        let cur = self.off() + 4;
        let rel = cur - target_off;
        self.push_u32(rel);
    }

    fn string(&mut self, s: &str) -> u32 {
        let bytes = s.as_bytes();
        let padded = align_up((bytes.len() + 1) as u32, 4) as usize;
        self.pad(4);
        self.head -= padded;
        self.buf[self.head..self.head + padded].fill(0);
        self.buf[self.head..self.head + bytes.len()].copy_from_slice(bytes);
        self.push_u32(bytes.len() as u32);
        self.off()
    }

    fn u32_vec(&mut self, vals: &[u32]) -> u32 {
        self.pad(4);
        for &v in vals.iter().rev() {
            self.push_u32(v);
        }
        self.push_u32(vals.len() as u32);
        self.off()
    }

    fn i32_vec(&mut self, vals: &[i32]) -> u32 {
        self.pad(4);
        for &v in vals.iter().rev() {
            self.push_i32(v);
        }
        self.push_u32(vals.len() as u32);
        self.off()
    }

    fn f32_vec(&mut self, vals: &[f32]) -> u32 {
        self.pad(4);
        for &v in vals.iter().rev() {
            self.push_bytes(&v.to_le_bytes());
        }
        self.push_u32(vals.len() as u32);
        self.off()
    }

    fn ref_vec(&mut self, refs: &[u32]) -> u32 {
        self.pad(4);
        for &r in refs.iter().rev() {
            self.push_ref(r);
        }
        self.push_u32(refs.len() as u32);
        self.off()
    }

    fn table(&mut self, fields: &[FbField], max_slot: usize) -> u32 {
        self.pad(4);
        let obj_end = self.off();
        let mut vtable_offs = vec![0u32; max_slot + 1];

        for f in fields.iter().rev() {
            match f.val {
                FbFieldVal::U8(v) => {
                    self.pad(4);
                    self.head -= 3;
                    self.buf[self.head..self.head + 3].fill(0);
                    self.push_u8(v);
                }
                FbFieldVal::U32(v) => {
                    self.pad(4);
                    self.push_u32(v);
                }
                FbFieldVal::Ref(r) => {
                    self.pad(4);
                    self.push_ref(r);
                }
            }
            vtable_offs[f.slot as usize] = self.off();
        }

        self.pad(4);
        self.push_i32(0); // placeholder for soffset to vtable
        let obj_start = self.off();
        let obj_size = (obj_start - obj_end) as u16;

        for slot in &mut vtable_offs {
            if *slot != 0 {
                *slot = obj_start - *slot;
            }
        }

        let vtable_size = (4 + (max_slot + 1) * 2) as u16;
        for &slot_off in vtable_offs.iter().rev() {
            self.push_u16(slot_off as u16);
        }
        self.push_u16(obj_size);
        self.push_u16(vtable_size);
        let vtable_start = self.off();

        let soff = (vtable_start as i32) - (obj_start as i32);
        let pos = self.buf.len() - obj_start as usize;
        self.buf[pos..pos + 4].copy_from_slice(&soff.to_le_bytes());
        obj_start
    }

    fn finish(&mut self, root_off: u32, id: &[u8; 4]) {
        self.pad(4);
        self.push_bytes(id);
        let root_pos = self.off() + 4 - root_off;
        self.push_u32(root_pos);
    }

    fn finished_bytes(&self) -> &[u8] {
        &self.buf[self.head..]
    }
}

/// FFI-compatible I/O tensor descriptor passed from the C++ collector during Phase 1-3.
#[repr(C)]
pub struct RknnIoFfi {
    pub dims: [u32; 4], // NHWC
    pub scale: f32,
    pub zero_point: i32,
    pub is_signed: i32,
    pub is_input: i32,
    pub is_tight_rgb: i32,
    pub is_fp16: i32,
    pub scratch_off: u32,
    pub byte_size: u32,
}

/// Per-operator metadata recorded in the RKNN v1004 FlatBuffer `operators` table.
pub struct RknnOpMeta {
    pub op_type: String,
    pub name: String,
    pub task_count: u32,
    /// Optional output tensor descriptor (in scratch arena) so `npu-verify --dump-ops` /
    /// `--compare-ops` can read and dequantize every intermediate op's live NPU feature map.
    pub out_tensor: Option<RknnIoFfi>,
}

pub fn write_rknn_v1004(
    out_path: &Path,
    tasks_bytes: &[u8],
    total_tasks: u32,
    regcmd_bytes: &[u8],
    misc_bytes: &[u8],
    weight_bytes: &[u8],
    internal_size: u32,
    io_list: &[RknnIoFfi],
    io_names: &[String],
    ops: &[RknnOpMeta],
    _fp16_io: bool,
) -> std::io::Result<()> {
    let mut fb = FbBuilder::new(65536 + ops.len() * 512);

    let mut in_io_indices = Vec::new();
    let mut out_io_indices = Vec::new();
    for (k, io) in io_list.iter().enumerate() {
        if io.is_input != 0 {
            in_io_indices.push(k as u32);
        } else {
            out_io_indices.push(k as u32);
        }
    }
    let n_in = in_io_indices.len();

    let mut tensor_refs = Vec::with_capacity(io_list.len());
    for (k, io) in io_list.iter().enumerate() {
        let explicit = io_names.get(k).map(|s| s.as_str()).unwrap_or("");
        let tname = if !explicit.is_empty() {
            explicit.to_string()
        } else if io.is_input != 0 {
            if n_in == 1 {
                "images".to_string()
            } else {
                format!("input{k}")
            }
        } else {
            format!("output{}", k - n_in)
        };

        let s_name = fb.string(&tname);
        let is_t_fp16 = io.is_fp16 != 0;
        let (dtype, fmt, v_phys, v_log, v_sc, v_zp, byte_size) = if is_t_fp16 {
            let v_sc = fb.f32_vec(&[]);
            let v_zp = fb.i32_vec(&[]);
            if io.is_input != 0 {
                let c1 = if io.dims[3] == 1 { 1 } else { io.dims[3].div_ceil(8) };
                let c2 = if io.dims[3] == 1 { 1 } else { 8 };
                let phys = [1u32, c1, io.dims[1], io.dims[2], c2];
                let log = [1u32, io.dims[3], io.dims[1], io.dims[2]];
                let vp = fb.u32_vec(&phys);
                let vl = fb.u32_vec(&log);
                let bsz = c1 * io.dims[1] * io.dims[2] * c2 * 2;
                (10u8, 64u8, vp, vl, v_sc, v_zp, bsz)
            } else if io.dims[1] > 1 || io.dims[2] > 1 {
                let c1 = io.dims[3].div_ceil(8);
                let phys = [1u32, c1, io.dims[1], io.dims[2], 8];
                let log = [1u32, io.dims[3], io.dims[1], io.dims[2]];
                let vp = fb.u32_vec(&phys);
                let vl = fb.u32_vec(&log);
                let bsz = c1 * io.dims[1] * io.dims[2] * 8 * 2;
                (10u8, 64u8, vp, vl, v_sc, v_zp, bsz)
            } else {
                let phys = [1u32, io.dims[3]];
                let log = [1u32, io.dims[3]];
                let vp = fb.u32_vec(&phys);
                let vl = fb.u32_vec(&log);
                let bsz = align_up(io.dims[3] * 2, 64);
                (10u8, 0u8, vp, vl, v_sc, v_zp, bsz)
            }
        } else {
            let log = [1u32, io.dims[3], io.dims[1], io.dims[2]];
            let (phys, fmt) = if io.is_tight_rgb != 0 {
                ([1u32, 1, io.dims[1], io.dims[2], 3], 1u8)
            } else {
                (
                    [
                        1u32,
                        io.dims[3].div_ceil(FEATURE_ATOMIC_SIZE),
                        io.dims[1],
                        io.dims[2],
                        FEATURE_ATOMIC_SIZE,
                    ],
                    64u8,
                )
            };
            let dtype = if io.is_signed != 0 { 3u8 } else { 2u8 };
            let vp = fb.u32_vec(&phys);
            let vl = fb.u32_vec(&log);
            let v_sc = fb.f32_vec(&[io.scale]);
            let v_zp = fb.i32_vec(&[io.zero_point]);
            (dtype, fmt, vp, vl, v_sc, v_zp, io.byte_size)
        };

        let tf = [
            FbField { slot: 0, val: FbFieldVal::U8(dtype) },
            FbField { slot: 1, val: FbFieldVal::U8(fmt) },
            FbField { slot: 2, val: FbFieldVal::U8(if io.is_input != 0 { 1 } else { 2 }) },
            FbField { slot: 3, val: FbFieldVal::Ref(v_phys) },
            FbField { slot: 4, val: FbFieldVal::Ref(v_log) },
            FbField { slot: 5, val: FbFieldVal::Ref(s_name) },
            FbField { slot: 6, val: FbFieldVal::Ref(v_sc) },
            FbField { slot: 7, val: FbFieldVal::Ref(v_zp) },
            FbField { slot: 8, val: FbFieldVal::U32(byte_size) },
            FbField { slot: 9, val: FbFieldVal::U32(io.scratch_off) },
            FbField { slot: 12, val: FbFieldVal::U32(1) },
        ];
        tensor_refs.push(fb.table(&tf, 12));
    }

    // Emit intermediate per-op output tensors (role = 0) so `npu-verify --dump-ops` /
    // `--compare-ops` can inspect every operator's scratch buffer immediately after execution.
    let mut op_out_tensor_idx: Vec<Option<u32>> = vec![None; ops.len()];
    for (idx, op) in ops.iter().enumerate() {
        let Some(ref io) = op.out_tensor else {
            continue;
        };
        if io.byte_size == 0 || io.dims[1] == 0 || io.dims[2] == 0 || io.dims[3] == 0 {
            continue;
        }
        let tidx = tensor_refs.len() as u32;
        let s_name = fb.string(&op.name);
        let log = [1u32, io.dims[3], io.dims[1], io.dims[2]];
        let phys = [
            1u32,
            io.dims[3].div_ceil(FEATURE_ATOMIC_SIZE),
            io.dims[1],
            io.dims[2],
            FEATURE_ATOMIC_SIZE,
        ];
        let dtype = if io.is_signed != 0 { 3u8 } else { 2u8 };
        let vp = fb.u32_vec(&phys);
        let vl = fb.u32_vec(&log);
        let v_sc = fb.f32_vec(&[io.scale]);
        let v_zp = fb.i32_vec(&[io.zero_point]);
        let tf = [
            FbField { slot: 0, val: FbFieldVal::U8(dtype) },
            FbField { slot: 1, val: FbFieldVal::U8(64u8) }, // Nc1hwc2
            FbField { slot: 2, val: FbFieldVal::U8(0u8) },  // Intermediate
            FbField { slot: 3, val: FbFieldVal::Ref(vp) },
            FbField { slot: 4, val: FbFieldVal::Ref(vl) },
            FbField { slot: 5, val: FbFieldVal::Ref(s_name) },
            FbField { slot: 6, val: FbFieldVal::Ref(v_sc) },
            FbField { slot: 7, val: FbFieldVal::Ref(v_zp) },
            FbField { slot: 8, val: FbFieldVal::U32(io.byte_size) },
            FbField { slot: 9, val: FbFieldVal::U32(io.scratch_off) },
            FbField { slot: 12, val: FbFieldVal::U32(1) },
        ];
        tensor_refs.push(fb.table(&tf, 12));
        op_out_tensor_idx[idx] = Some(tidx);
    }

    let mut op_refs = Vec::with_capacity(ops.len().max(1));
    if ops.is_empty() {
        let s_optype = fb.string("RocketGraph");
        let s_opname = fb.string("subgraph_0");
        let v_op_in = fb.u32_vec(&in_io_indices);
        let v_op_out = fb.u32_vec(&out_io_indices);
        let v_tc = fb.u32_vec(&[total_tasks]);
        let v_tf = fb.u32_vec(&[0]);
        let opf = [
            FbField { slot: 1, val: FbFieldVal::Ref(s_optype) },
            FbField { slot: 2, val: FbFieldVal::Ref(s_opname) },
            FbField { slot: 3, val: FbFieldVal::U8(0) },
            FbField { slot: 4, val: FbFieldVal::Ref(v_op_in) },
            FbField { slot: 5, val: FbFieldVal::Ref(v_op_out) },
            FbField { slot: 9, val: FbFieldVal::Ref(v_tc) },
            FbField { slot: 10, val: FbFieldVal::Ref(v_tf) },
        ];
        op_refs.push(fb.table(&opf, 10));
    } else {
        for (idx, op) in ops.iter().enumerate() {
            let s_optype = fb.string(&op.op_type);
            let s_opname = fb.string(&op.name);
            let v_op_in = if idx == 0 {
                fb.u32_vec(&in_io_indices)
            } else {
                fb.u32_vec(&[])
            };
            let v_op_out = if let Some(tidx) = op_out_tensor_idx[idx] {
                fb.u32_vec(&[tidx])
            } else if idx + 1 == ops.len() {
                fb.u32_vec(&out_io_indices)
            } else {
                fb.u32_vec(&[])
            };
            let v_tc = fb.u32_vec(&[op.task_count]);
            let v_tf = fb.u32_vec(&[0]);
            let opf = [
                FbField { slot: 1, val: FbFieldVal::Ref(s_optype) },
                FbField { slot: 2, val: FbFieldVal::Ref(s_opname) },
                FbField { slot: 3, val: FbFieldVal::U8(0) },
                FbField { slot: 4, val: FbFieldVal::Ref(v_op_in) },
                FbField { slot: 5, val: FbFieldVal::Ref(v_op_out) },
                FbField { slot: 9, val: FbFieldVal::Ref(v_tc) },
                FbField { slot: 10, val: FbFieldVal::Ref(v_tf) },
            ];
            op_refs.push(fb.table(&opf, 10));
        }
    }

    let v_tensors = fb.ref_vec(&tensor_refs);
    let v_ops = fb.ref_vec(&op_refs);
    let v_sg_in = fb.u32_vec(&in_io_indices);
    let v_sg_out = fb.u32_vec(&out_io_indices);
    let sgf = [
        FbField { slot: 0, val: FbFieldVal::Ref(v_tensors) },
        FbField { slot: 1, val: FbFieldVal::Ref(v_ops) },
        FbField { slot: 2, val: FbFieldVal::Ref(v_sg_in) },
        FbField { slot: 3, val: FbFieldVal::Ref(v_sg_out) },
    ];
    let sg_ref = fb.table(&sgf, 3);

    let s_target = fb.string("rv1126b");
    let s_comp = fb.string("mesa-rocket-teflon");
    let s_plat = fb.string("rv1126b");
    let s_src = fb.string("tflite");
    let v_sgs = fb.ref_vec(&[sg_ref]);
    let rf = [
        FbField { slot: 0, val: FbFieldVal::U32(1) },
        FbField { slot: 1, val: FbFieldVal::Ref(s_target) },
        FbField { slot: 2, val: FbFieldVal::Ref(v_sgs) },
        FbField { slot: 5, val: FbFieldVal::Ref(s_comp) },
        FbField { slot: 6, val: FbFieldVal::Ref(s_plat) },
        FbField { slot: 7, val: FbFieldVal::Ref(s_src) },
    ];
    let root_ref = fb.table(&rf, 7);
    fb.finish(root_ref, b"RKNN");

    let config_bytes = fb.finished_bytes();
    let config_size = config_bytes.len() as u32;
    let task_size = tasks_bytes.len() as u32;
    let regcmd_size = regcmd_bytes.len() as u32;
    let misc_size = misc_bytes.len() as u32;
    let weight_size = weight_bytes.len() as u32;

    let mut header = [0u8; 128];
    header[0..4].copy_from_slice(b"RKNN");
    let version: u64 = 0x1004;
    let declared_size: u64 =
        64 + task_size as u64 + regcmd_size as u64 + misc_size as u64 + weight_size as u64 + config_size as u64;
    header[8..16].copy_from_slice(&version.to_le_bytes());
    header[16..24].copy_from_slice(&declared_size.to_le_bytes());

    let mh: [u32; 7] = [
        config_size,
        task_size,
        total_tasks,
        regcmd_size,
        internal_size,
        weight_size,
        misc_size,
    ];
    for (i, &w) in mh.iter().enumerate() {
        header[64 + i * 4..68 + i * 4].copy_from_slice(&w.to_le_bytes());
    }

    let mut fp = File::create(out_path)?;
    fp.write_all(&header)?;
    fp.write_all(tasks_bytes)?;
    fp.write_all(regcmd_bytes)?;
    fp.write_all(misc_bytes)?;
    fp.write_all(weight_bytes)?;
    fp.write_all(config_bytes)?;

    eprintln!(
        "[rknpu2c] Exported {}: tasks={} regcmd={}B misc={}B weights={}B scratch={}B config={}B (total={}B)",
        out_path.display(),
        total_tasks,
        regcmd_size,
        misc_size,
        weight_size,
        internal_size,
        config_size,
        64 + declared_size
    );
    Ok(())
}
