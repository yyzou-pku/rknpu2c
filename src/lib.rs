#![forbid(unsafe_code)]
//! rknpu2c-open library: 3-tier MLIR-style ONNX-to-RKNN compiler for Rockchip RKNPU.

pub mod backend;
pub mod frontend;
pub mod ir;
pub mod target;
pub mod transformation;

use anyhow::Result;
use std::path::Path;

use crate::backend::emit::emit_rknn_v1004;
use crate::ir::graph::Graph;
use crate::ir::schedule::ScheduledProgram;
use crate::transformation::passes::arena_layout::ArenaLayoutPass;
use crate::transformation::passes::buffer_alloc::BufferAliasPass;
use crate::transformation::passes::canonicalize::{
    register_canonicalize_passes, register_post_fusion_passes,
};
use crate::transformation::passes::fusion::ActivationFusionPass;
use crate::transformation::passes::layout::LayoutPropagationPass;
use crate::transformation::lowering::graph_to_engine::lower_graph_to_engine;
use crate::transformation::passes::lut_canonicalize::LutCanonicalizePass;
use crate::transformation::passes::mixed_precision::MixedPrecisionPass;
use crate::transformation::passes::nbuf_wrb::NbufWrbPass;
use crate::transformation::passes::nd_to_4d::NdTo4dPass;
use crate::transformation::passes::pack_coefs::PackCoefsPass;
use crate::transformation::passes::task_split::TaskSplitPass;
use crate::transformation::passes::{EnginePassManager, GraphPassManager, SchedulePassManager};
use crate::target::TargetSpec;

/// Run the full 3-tier pass pipeline (`Graph IR` -> `Engine IR` -> `Schedule IR` -> `emit_rknn_v1004`).
pub fn compile_graph_to_rknn(
    graph: &mut Graph,
    target: &TargetSpec,
    out_rknn: &Path,
    fp16_io: bool,
    dump_ir: bool,
) -> Result<()> {
    compile_graph_to_rknn_mixed(graph, target, out_rknn, fp16_io, dump_ir, &[], false, 0.25)
}

/// Run the full 3-tier pass pipeline with optional FP16 mixed-precision layer promotion.
#[allow(clippy::too_many_arguments)]
pub fn compile_graph_to_rknn_mixed(
    graph: &mut Graph,
    target: &TargetSpec,
    out_rknn: &Path,
    fp16_io: bool,
    dump_ir: bool,
    fp16_layers: &[String],
    auto_hybrid: bool,
    hybrid_ratio: f32,
) -> Result<()> {
    // Level 1: Graph IR passes
    let mut gpm = GraphPassManager::new();
    gpm.add(NdTo4dPass);
    register_canonicalize_passes(&mut gpm);
    gpm.add(ActivationFusionPass);
    register_post_fusion_passes(&mut gpm);
    if !fp16_layers.is_empty() || auto_hybrid {
        gpm.add(MixedPrecisionPass::new(
            fp16_layers.iter().cloned(),
            auto_hybrid,
            hybrid_ratio,
            fp16_io,
        ));
    }
    gpm.run(graph, target, dump_ir)?;

    // Level 2: Engine IR passes
    let mut eng = lower_graph_to_engine(graph, target, fp16_io)?;
    let mut epm = EnginePassManager::new();
    epm.add(LayoutPropagationPass { fp16_io });
    epm.add(LutCanonicalizePass);
    epm.run(&mut eng, target, dump_ir)?;

    // Level 3: Schedule IR passes
    let mut sched = ScheduledProgram::from_engine(&eng, graph)?;
    let mut spm = SchedulePassManager::new();
    spm.add(PackCoefsPass { fp16_io });
    spm.add(BufferAliasPass { fp16_io });
    spm.add(TaskSplitPass);
    spm.add(NbufWrbPass);
    spm.add(ArenaLayoutPass { fp16_io });
    spm.run(&mut sched, target, dump_ir)?;

    // Pure Backend Emit
    emit_rknn_v1004(&sched, target, out_rknn, fp16_io)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::graph::{DType, GraphOp, QuantParam, TensorRole};

    #[test]
    #[ignore]
    fn emit_spatial_slice_silicon_test() {
        let mut g = Graph::default();
        let q = QuantParam::PerTensor {
            scale: 1.0 / 127.0,
            zp: 0,
        };
        let x = g.add_tensor("x".to_string(), vec![1, 48, 1, 320], DType::Int8, q.clone(), TensorRole::Input, None);
        let y = g.add_tensor("y".to_string(), vec![1, 48, 1, 40], DType::Int8, q, TensorRole::Output, None);
        g.inputs.push(x);
        g.outputs.push(y);
        g.add_node(
            "slice_h3".to_string(),
            GraphOp::SpatialSlice { start: 120, len: 40 },
            vec![x],
            vec![y],
        );
        let target = TargetSpec::from_name("rv1126b").unwrap();
        compile_graph_to_rknn(&mut g, &target, Path::new("/tmp/test_slice.rknn"), false, false).unwrap();
    }

    #[test]
    #[ignore]
    fn emit_i8_fp16_roundtrip_silicon_test() {
        let c: usize = std::env::var("M1_C").ok().and_then(|s| s.parse().ok()).unwrap_or(16);
        let h: usize = std::env::var("M1_H").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
        let w: usize = std::env::var("M1_W").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
        let mut g = Graph::default();
        let q_in = QuantParam::PerTensor {
            scale: 0.00658898,
            zp: 62,
        };
        let q_out = QuantParam::PerTensor {
            scale: 0.0283294,
            zp: 87,
        };
        let x = g.add_tensor("x".to_string(), vec![1, c, h, w], DType::Int8, q_in, TensorRole::Input, None);
        let mid = g.add_tensor("x_fp16".to_string(), vec![1, c, h, w], DType::Fp16, QuantParam::None, TensorRole::Intermediate, None);
        let y = g.add_tensor("y".to_string(), vec![1, c, h, w], DType::Int8, q_out, TensorRole::Output, None);
        g.inputs.push(x);
        g.outputs.push(y);
        g.emit_data_convert("i8_to_fp16", x, mid, DType::Fp16);
        g.emit_data_convert("fp16_to_i8", mid, y, DType::Int8);
        let target = TargetSpec::from_name("rv1126b").unwrap();
        let out_path = std::env::var("M1_OUT_RKNN")
            .expect("set M1_OUT_RKNN to output .rknn path");
        compile_graph_to_rknn(&mut g, &target, Path::new(&out_path), false, false).unwrap();
    }
}
