//! Dynamic `MatMul` and `Transpose` lowering patterns:
//! - `LowerMatMulPattern` (`Ops(&["MatMul"])`): optional `Transpose` + 16-ch `DynamicConv1x1` + balanced `Add` tree.
//! - `LowerTransposePattern` (`Ops(&["Transpose"])`): 4x4 stride-4 `BlockTranspose4x4` + DPU `AtomTranspose`.

use crate::ir::graph::{GraphOp, NodeId, QuantParam};
use crate::target::TargetSpec;
use crate::transformation::passes::pattern::{MatchScope, PatternRewriter, RewritePattern};
use anyhow::Result;

pub struct LowerMatMulPattern;

impl RewritePattern for LowerMatMulPattern {
    fn name(&self) -> &'static str {
        "LowerMatMul"
    }

    fn scope(&self) -> MatchScope {
        MatchScope::Ops(&["MatMul"])
    }

    fn match_and_rewrite_op(
        &self,
        node_id: NodeId,
        rewriter: &mut PatternRewriter<'_>,
        _target: &TargetSpec,
    ) -> Result<bool> {
        let n = rewriter.graph.node(node_id).clone();
        let GraphOp::MatMul { trans_a, trans_b, scale_mul } = n.op else {
            return Ok(false);
        };
        let (a_tid, b_tid, y_tid) = (n.inputs[0], n.inputs[1], n.outputs[0]);
        let a_sh = rewriter.graph.tensors[a_tid.0].shape.clone();
        let b_sh = rewriter.graph.tensors[b_tid.0].shape.clone();
        let y_sh = rewriter.graph.tensors[y_tid.0].shape.clone();
        let y_dtype = rewriter.graph.tensors[y_tid.0].dtype;
        let y_quant = rewriter.graph.tensors[y_tid.0].quant.clone();

        let mat_dims = |sh: &[usize]| -> (usize, usize) {
            match sh.len() {
                4 => (sh[1], sh[2] * sh[3]),
                3 => (sh[1], sh[2]),
                _ => (sh[0], *sh.last().unwrap_or(&1)),
            }
        };
        let (a0, a1) = mat_dims(&a_sh);
        let (b0, b1) = mat_dims(&b_sh);

        // DynamicConv1x1(X, W) computes W^T @ X where W is [1, K, M] and X is [1, K, N].
        let (w_tid, k_dim, m_dim) = if trans_a {
            (a_tid, a0, a1)
        } else {
            let wt = rewriter.graph.add_intermediate_like(format!("{}_ta", n.name), a_tid, vec![1, a1, a0]);
            rewriter.emit(format!("{}_ta", n.name), GraphOp::Transpose { perm: vec![0, 2, 1] }, vec![a_tid], vec![wt]);
            (wt, a1, a0)
        };
        let x_tid = if !trans_b {
            b_tid
        } else {
            let xt = rewriter.graph.add_intermediate_like(format!("{}_tb", n.name), b_tid, vec![1, b1, b0]);
            rewriter.emit(format!("{}_tb", n.name), GraphOp::Transpose { perm: vec![0, 2, 1] }, vec![b_tid], vec![xt]);
            xt
        };

        let groups = k_dim.div_ceil(16).max(1);
        let (y_sc, y_zp) = rewriter.graph.tensor_scale_zp(y_tid);
        let leaf_div = if groups >= 4 { (groups as f32).sqrt().min(4.0) } else { 1.0 };
        let leaf_quant = if groups == 1 {
            y_quant
        } else {
            QuantParam::PerTensor {
                scale: (y_sc / leaf_div).max(1e-7),
                zp: if leaf_div > 1.0 { 0 } else { y_zp },
            }
        };

        let mut level = Vec::with_capacity(groups);
        for g in 0..groups {
            let conv_out = if groups == 1 {
                y_tid
            } else {
                rewriter.graph.add_intermediate(
                    format!("{}_mm_g{g}", n.name),
                    y_sh.clone(),
                    y_dtype,
                    leaf_quant.clone(),
                )
            };
            rewriter.emit(
                format!("{}_mm_g{g}", n.name),
                GraphOp::DynamicConv1x1 {
                    in_ch_offset: (g * 16) as u32,
                    wt_ch_offset: (g * 16) as u32,
                    oc: m_dim,
                    scale_mul,
                },
                vec![x_tid, w_tid],
                vec![conv_out],
            );
            level.push((conv_out, 1usize));
        }

        let mut add_idx = 0usize;
        while level.len() > 1 {
            let mut next_level = Vec::with_capacity(level.len().div_ceil(2));
            let mut i = 0;
            while i < level.len() {
                if i + 1 < level.len() {
                    let (a_t, a_w) = level[i];
                    let (b_t, b_w) = level[i + 1];
                    let comb_w = a_w + b_w;
                    let sum_out = if level.len() == 2 {
                        y_tid
                    } else {
                        let div = ((groups as f32) / (comb_w as f32)).sqrt().clamp(1.0, 4.0);
                        rewriter.graph.add_intermediate(
                            format!("{}_mm_acc{add_idx}", n.name),
                            y_sh.clone(),
                            y_dtype,
                            QuantParam::PerTensor {
                                scale: (y_sc / div).max(1e-7),
                                zp: if div > 1.0 { 0 } else { y_zp },
                            },
                        )
                    };
                    rewriter.emit(format!("{}_mm_acc{add_idx}", n.name), GraphOp::Add, vec![a_t, b_t], vec![sum_out]);
                    add_idx += 1;
                    next_level.push((sum_out, comb_w));
                    i += 2;
                } else {
                    next_level.push(level[i]);
                    i += 1;
                }
            }
            level = next_level;
        }
        Ok(true)
    }
}

pub struct LowerTransposePattern;

impl RewritePattern for LowerTransposePattern {
    fn name(&self) -> &'static str {
        "LowerTranspose"
    }

    fn scope(&self) -> MatchScope {
        MatchScope::Ops(&["Transpose"])
    }

    fn match_and_rewrite_op(
        &self,
        node_id: NodeId,
        rewriter: &mut PatternRewriter<'_>,
        _target: &TargetSpec,
    ) -> Result<bool> {
        let n = rewriter.graph.node(node_id).clone();
        let GraphOp::Transpose { ref perm } = n.op else {
            return Ok(false);
        };
        let (x_tid, y_tid) = (n.inputs[0], n.outputs[0]);
        let x_sh = rewriter.graph.tensors[x_tid.0].shape.clone();
        let in_scale = rewriter.graph.tensor_scale(x_tid);

        let is_ch_sp_swap = ((x_sh.len() == 3 || x_sh.len() == 4) && perm.as_slice() == [0, 2, 1])
            || (x_sh.len() == 4 && perm.as_slice() == [0, 2, 3, 1]);
        if is_ch_sp_swap {
            let c_dim = x_sh[1];
            let s_dim = if x_sh.len() == 3 { x_sh[2] } else { x_sh[2] * x_sh[3] };
            if s_dim == 0 {
                return Ok(false);
            }
            let b_blocks = s_dim.div_ceil(16) as u32;
            let n_c1 = c_dim.div_ceil(16);
            let req_align = if n_c1 >= 2 { 16usize } else { 4usize };
            let (src_tid, single_h_rows) = if s_dim % req_align == 0 {
                (x_tid, (s_dim / 4) as u32)
            } else {
                let padded_s = s_dim.div_ceil(req_align) * req_align;
                let padded_tid = rewriter.graph.add_intermediate_like(
                    format!("{}_tr_padded", n.name),
                    x_tid,
                    vec![1, c_dim, padded_s],
                );
                rewriter.emit(format!("{}_tr_sppad", n.name), GraphOp::Concat { axis: 2 }, vec![x_tid], vec![padded_tid]);
                (padded_tid, (padded_s / 4) as u32)
            };

            let ws = 1.0f32 / 127.0f32;
            let mut w_data = vec![0u8; 256 * 16 * 16];
            for c2 in 0..16 {
                for p in 0..16 {
                    let oc = c2 * 16 + p;
                    let (ky, kx) = (p / 4, p % 4);
                    w_data[((oc * 16 + c2) * 4 + ky) * 4 + kx] = 127i8 as u8;
                }
            }
            let w_scales = vec![ws; 256];
            let w_tid = rewriter.graph.add_weight_i8(format!("{}_tr4x4_w", n.name), vec![256, 16, 4, 4], w_scales.clone(), w_data);
            let b_tid = rewriter.graph.add_zero_bias(format!("{}_tr4x4_b", n.name), in_scale, &w_scales);

            let mut blk_outs = Vec::with_capacity(n_c1);
            let mut s_ins = Vec::with_capacity(n_c1);
            let mut dst_offs = Vec::with_capacity(n_c1);
            let mut src_surfs = Vec::with_capacity(n_c1);
            let mut src_poffs = Vec::with_capacity(n_c1);

            let max_grp = if n_c1 >= 2 { (768 / (b_blocks as usize).max(1)).max(1) } else { 1 };
            let surf_bytes = 16 * b_blocks * 16;
            let mut c1_start = 0usize;
            while c1_start < n_c1 {
                let n_grp = (n_c1 - c1_start).min(max_grp);
                let grp_blocks = (n_grp as u32) * b_blocks;
                let grp_h_rows = if n_grp == 1 { single_h_rows } else { 4 * grp_blocks };
                let tmp = rewriter.graph.add_intermediate_like(
                    format!("{}_tr4x4_c{c1_start}", n.name),
                    x_tid,
                    vec![1, 256, grp_blocks as usize, 1],
                );
                rewriter.emit(
                    format!("{}_tr4x4_c{c1_start}", n.name),
                    GraphOp::BlockTranspose4x4 {
                        in_byte_offset: (c1_start as u32) * surf_bytes,
                        b_blocks: grp_blocks,
                        in_h_rows: grp_h_rows,
                    },
                    vec![src_tid, w_tid, b_tid],
                    vec![tmp],
                );
                for g in 0..n_grp {
                    let c1 = c1_start + g;
                    blk_outs.push(tmp);
                    s_ins.push((c_dim - c1 * 16).min(16) as u32);
                    dst_offs.push((c1 * 16) as u32);
                    src_surfs.push(grp_blocks);
                    src_poffs.push((g as u32) * b_blocks);
                }
                c1_start += n_grp;
            }
            rewriter.emit(
                format!("{}_tr_atom", n.name),
                GraphOp::AtomTranspose {
                    s_in: s_ins,
                    p_in: b_blocks,
                    dst_surf_atoms: c_dim as u32,
                    dst_pix_offs: dst_offs,
                    src_surf_atoms: src_surfs,
                    src_pix_offs: src_poffs,
                },
                blk_outs,
                vec![y_tid],
            );
            return Ok(true);
        }

        if x_sh.len() == 4 && perm.as_slice() == [0, 1, 3, 2] && x_sh[1] <= 16 {
            let (h_dim, w_dim) = (x_sh[2] as u32, x_sh[3] as u32);
            rewriter.emit(
                n.name,
                GraphOp::AtomTranspose {
                    s_in: vec![h_dim],
                    p_in: w_dim,
                    dst_surf_atoms: h_dim,
                    dst_pix_offs: vec![0],
                    src_surf_atoms: Vec::new(),
                    src_pix_offs: Vec::new(),
                },
                vec![x_tid],
                vec![y_tid],
            );
            return Ok(true);
        }
        Ok(false)
    }
}
