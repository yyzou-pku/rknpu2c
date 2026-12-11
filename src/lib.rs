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
    // Level 1: Graph IR passes
    let mut gpm = GraphPassManager::new();
    gpm.add(NdTo4dPass);
    register_canonicalize_passes(&mut gpm);
    gpm.add(ActivationFusionPass);
    register_post_fusion_passes(&mut gpm);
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
    spm.add(BufferAliasPass);
    spm.add(TaskSplitPass);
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
}
