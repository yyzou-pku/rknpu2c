// SPDX-License-Identifier: AGPL-3.0-only
//! Pre-quantization FP32 ONNX graph optimization pipeline (`OnnxPassManager` over `OnnxGraph`).
//!
//! Each pass lives in its own module under `frontend/passes/` and implements `OnnxPass`:
//! - `cleanup`: Identity/Dropout removal, Constant->Initializer, +/-inf clamping, opset-9 upgrade.
//! - `const_fold`: General compile-time constant folding (`Shape`, `ConstantOfShape`, `Equal`, `Where`, ...).
//! - `conv_affine`: Conv+BN, Conv/ConvTranspose+Add, Conv/MatMul+Mul/Div, and standalone BN lowering.
//! - `elemwise`: Algebraic identities, Relu/Clip collapse, scalar Mul/Add, Concat flatten, parallel Conv merge.
//! - `pad_fusion`: Absorb constant-zero 4D `Pad` into `Conv` / `-inf Pad` into `MaxPool`.
//! - `layout`: `TransposeMeshPass`, `LayoutSimplifyPass` (`Transpose`/`Reshape`), and DCE.

pub mod cleanup;
pub mod const_fold;
pub mod conv_affine;
pub mod elemwise;
pub mod fuse_ops;
pub mod layout;
pub mod pad_fusion;

use crate::frontend::onnx::proto;
use crate::ir::onnx::OnnxGraph;
use anyhow::{anyhow, Result};

pub use cleanup::CleanupPass;
pub use const_fold::ConstantFoldPass;
pub use conv_affine::{ConvAffineFoldPass, StandaloneBnLowerPass, StridedConvSpaceToDepthPass};
pub use elemwise::ElemwiseSimplifyPass;
pub use fuse_ops::MacroOpFusePass;
pub use layout::{LayoutSimplifyPass, TransposeMeshPass};
pub use pad_fusion::PadFusionPass;

pub trait OnnxPass {
    fn name(&self) -> &'static str;
    fn run(&self, graph: &mut OnnxGraph) -> bool;
}

pub struct OnnxPassManager {
    passes: Vec<Box<dyn OnnxPass>>,
    max_rounds: usize,
}

impl OnnxPassManager {
    pub fn new() -> Self {
        Self {
            passes: Vec::new(),
            max_rounds: 6,
        }
    }

    pub fn add<P: OnnxPass + 'static>(&mut self, pass: P) {
        self.passes.push(Box::new(pass));
    }

    pub fn run(&self, graph: &mut OnnxGraph) -> bool {
        let mut any_changed = false;
        for _ in 0..self.max_rounds {
            let mut round_changed = false;
            for p in &self.passes {
                if p.run(graph) {
                    graph.rebuild_use_def();
                    round_changed = true;
                    any_changed = true;
                }
            }
            if !round_changed {
                break;
            }
        }
        any_changed
    }
}


/// Top-level pre-quantization ONNX optimization pipeline over `ModelProto`.
pub fn optimize_float_model(
    model: &mut proto::ModelProto,
    override_shape: Option<&[usize]>,
) -> Result<()> {
    let has_upsample = model
        .graph
        .as_ref()
        .map(|g| g.node.iter().any(|n| n.op_type() == "Upsample"))
        .unwrap_or(false);
    if has_upsample {
        for op in &mut model.opset_import {
            let dom = op.domain();
            if (dom.is_empty() || dom == "ai.onnx") && op.version() < 11 {
                op.version = Some(11);
            }
        }
    }

    let gp = model
        .graph
        .as_mut()
        .ok_or_else(|| anyhow!("ONNX model has no graph"))?;

    let mut og = OnnxGraph::from_graph_proto(gp);

    if let Some(shape) = override_shape {
        if let Some(&in0) = og.inputs.first() {
            let name = og.val(in0).name.clone();
            og.values[in0.0].value_info =
                Some(crate::frontend::quantize::make_value_info(name, shape, 1));
        }
        // Clear stale dynamic shapes so static shape inference runs cleanly.
        for v in og.values.iter_mut().skip(1) {
            if !og.inputs.contains(&v.id) {
                v.value_info = None;
            }
        }
    }

    let mut pm = OnnxPassManager::new();
    pm.add(CleanupPass {
        upgrade_opset9_slice: has_upsample,
    });
    pm.add(ConstantFoldPass);
    pm.add(ConvAffineFoldPass);
    pm.add(ElemwiseSimplifyPass);
    pm.add(MacroOpFusePass);
    pm.add(PadFusionPass);
    pm.add(TransposeMeshPass);
    pm.add(LayoutSimplifyPass);
    pm.run(&mut og);

    // Rewrite narrow-input strided overlapping Convs via SpaceToDepth before lowering standalone BN.
    if StridedConvSpaceToDepthPass.run(&mut og) {
        og.rebuild_use_def();
    }

    // Lower any remaining standalone BatchNormalization after Conv+BN folding has converged.
    if StandaloneBnLowerPass.run(&mut og) {
        og.rebuild_use_def();
    }

    *gp = og.to_graph_proto();
    if !og.functions.is_empty() {
        let default_opset = model
            .opset_import
            .iter()
            .find(|op| op.domain().is_empty() || op.domain() == "ai.onnx")
            .map(|op| op.version())
            .filter(|&v| v > 0)
            .unwrap_or(13);
        for mut func in og.functions {
            if func.opset_import.is_empty() {
                func.opset_import.push(proto::OperatorSetIdProto {
                    domain: Some(String::new()),
                    version: Some(default_opset),
                });
            }
            let dup = model
                .functions
                .iter()
                .any(|f| f.domain() == func.domain() && f.name() == func.name());
            if !dup {
                model.functions.push(func);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pad_fusion_and_transpose_cancellation() {
        let mut gp = proto::GraphProto {
            name: Some("opt_test".to_string()),
            ..Default::default()
        };
        gp.input.push(proto::ValueInfoProto {
            name: Some("x".to_string()),
            ..Default::default()
        });
        gp.output.push(proto::ValueInfoProto {
            name: Some("y".to_string()),
            ..Default::default()
        });
        gp.initializer.push(proto::TensorProto {
            name: Some("pads".to_string()),
            dims: vec![8],
            data_type: Some(7),
            int64_data: vec![0, 0, 1, 2, 0, 0, 1, 2],
            ..Default::default()
        });
        gp.initializer.push(proto::TensorProto {
            name: Some("w".to_string()),
            dims: vec![4, 3, 3, 3],
            data_type: Some(1),
            float_data: vec![1.0; 4 * 3 * 3 * 3],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            name: Some("pad0".to_string()),
            op_type: Some("Pad".to_string()),
            input: vec!["x".to_string(), "pads".to_string()],
            output: vec!["x_pad".to_string()],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            name: Some("conv0".to_string()),
            op_type: Some("Conv".to_string()),
            input: vec!["x_pad".to_string(), "w".to_string()],
            output: vec!["c0".to_string()],
            attribute: vec![proto::AttributeProto {
                name: Some("pads".to_string()),
                r#type: Some(7),
                ints: vec![1, 1, 1, 1],
                ..Default::default()
            }],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            name: Some("tp1".to_string()),
            op_type: Some("Transpose".to_string()),
            input: vec!["c0".to_string()],
            output: vec!["t1".to_string()],
            attribute: vec![proto::AttributeProto {
                name: Some("perm".to_string()),
                r#type: Some(7),
                ints: vec![0, 2, 3, 1],
                ..Default::default()
            }],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            name: Some("tp2".to_string()),
            op_type: Some("Transpose".to_string()),
            input: vec!["t1".to_string()],
            output: vec!["y".to_string()],
            attribute: vec![proto::AttributeProto {
                name: Some("perm".to_string()),
                r#type: Some(7),
                ints: vec![0, 3, 1, 2],
                ..Default::default()
            }],
            ..Default::default()
        });

        let mut model = proto::ModelProto {
            graph: Some(gp),
            ..Default::default()
        };
        optimize_float_model(&mut model, None).unwrap();
        let g = model.graph.unwrap();
        assert_eq!(g.node.len(), 1);
        assert_eq!(g.node[0].op_type(), "Conv");
        assert_eq!(g.node[0].input[0], "x");
        let pads = g.node[0]
            .attribute
            .iter()
            .find(|a| a.name() == "pads")
            .unwrap()
            .ints
            .clone();
        assert_eq!(pads, vec![2, 3, 2, 3]);
    }

    #[test]
    fn constant_fold_shape_chain_and_arithmetic() {
        let mut gp = proto::GraphProto {
            name: Some("cf_test".to_string()),
            ..Default::default()
        };
        gp.input.push(crate::frontend::quantize::make_value_info(
            "x".to_string(),
            &[1, 8, 4, 4],
            1,
        ));
        gp.output.push(proto::ValueInfoProto {
            name: Some("y".to_string()),
            ..Default::default()
        });
        // Shape(x) -> Gather(idx=0) -> Unsqueeze(0) -> Concat([batch, -1]) -> Reshape(x, shape)
        gp.initializer.push(proto::TensorProto {
            name: Some("idx0".to_string()),
            dims: vec![],
            data_type: Some(7),
            int64_data: vec![0],
            ..Default::default()
        });
        gp.initializer.push(proto::TensorProto {
            name: Some("neg1".to_string()),
            dims: vec![1],
            data_type: Some(7),
            int64_data: vec![-1],
            ..Default::default()
        });
        gp.initializer.push(proto::TensorProto {
            name: Some("ax0".to_string()),
            dims: vec![1],
            data_type: Some(7),
            int64_data: vec![0],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Shape".to_string()),
            input: vec!["x".to_string()],
            output: vec!["sh".to_string()],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Gather".to_string()),
            input: vec!["sh".to_string(), "idx0".to_string()],
            output: vec!["b0".to_string()],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Unsqueeze".to_string()),
            input: vec!["b0".to_string(), "ax0".to_string()],
            output: vec!["b1".to_string()],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Concat".to_string()),
            input: vec!["b1".to_string(), "neg1".to_string()],
            output: vec!["new_shape".to_string()],
            attribute: vec![proto::AttributeProto {
                name: Some("axis".to_string()),
                r#type: Some(2),
                i: Some(0),
                ..Default::default()
            }],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Reshape".to_string()),
            input: vec!["x".to_string(), "new_shape".to_string()],
            output: vec!["y".to_string()],
            ..Default::default()
        });

        let mut model = proto::ModelProto {
            graph: Some(gp),
            ..Default::default()
        };
        optimize_float_model(&mut model, None).unwrap();
        let g = model.graph.unwrap();
        // Entire Shape -> Gather -> Unsqueeze -> Concat folded into a single constant!
        assert_eq!(g.node.len(), 1);
        assert_eq!(g.node[0].op_type(), "Reshape");
        let sh_init = g
            .initializer
            .iter()
            .find(|t| t.name() == "new_shape")
            .expect("new_shape should be folded into initializer");
        assert_eq!(sh_init.int64_data, vec![1, -1]);
    }

    #[test]
    fn elemwise_simplify_and_parallel_conv_merge() {
        let mut gp = proto::GraphProto {
            name: Some("par_conv_test".to_string()),
            ..Default::default()
        };
        gp.input.push(proto::ValueInfoProto {
            name: Some("x".to_string()),
            ..Default::default()
        });
        gp.output.push(proto::ValueInfoProto {
            name: Some("y".to_string()),
            ..Default::default()
        });
        gp.initializer.push(proto::TensorProto {
            name: Some("w1".to_string()),
            dims: vec![2, 3, 1, 1],
            data_type: Some(1),
            float_data: vec![1.0; 6],
            ..Default::default()
        });
        gp.initializer.push(proto::TensorProto {
            name: Some("w2".to_string()),
            dims: vec![4, 3, 1, 1],
            data_type: Some(1),
            float_data: vec![2.0; 12],
            ..Default::default()
        });
        gp.initializer.push(proto::TensorProto {
            name: Some("zero".to_string()),
            dims: vec![],
            data_type: Some(1),
            float_data: vec![0.0],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Add".to_string()),
            input: vec!["x".to_string(), "zero".to_string()],
            output: vec!["x0".to_string()],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Conv".to_string()),
            input: vec!["x0".to_string(), "w1".to_string()],
            output: vec!["c1".to_string()],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Conv".to_string()),
            input: vec!["x0".to_string(), "w2".to_string()],
            output: vec!["c2".to_string()],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Concat".to_string()),
            input: vec!["c1".to_string(), "c2".to_string()],
            output: vec!["cat".to_string()],
            attribute: vec![proto::AttributeProto {
                name: Some("axis".to_string()),
                r#type: Some(2),
                i: Some(1),
                ..Default::default()
            }],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Relu".to_string()),
            input: vec!["cat".to_string()],
            output: vec!["r1".to_string()],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Relu".to_string()),
            input: vec!["r1".to_string()],
            output: vec!["y".to_string()],
            ..Default::default()
        });

        let mut model = proto::ModelProto {
            graph: Some(gp),
            ..Default::default()
        };
        optimize_float_model(&mut model, None).unwrap();
        let g = model.graph.unwrap();
        // Add(0), second Conv, Concat, and second Relu all eliminated -> Conv(oc=6) -> Relu!
        assert_eq!(g.node.len(), 2);
        assert_eq!(g.node[0].op_type(), "Conv");
        assert_eq!(g.node[0].input[0], "x");
        assert_eq!(g.node[1].op_type(), "Relu");
        let w_name = &g.node[0].input[1];
        let w_init = g.initializer.iter().find(|t| t.name() == w_name).unwrap();
        assert_eq!(w_init.dims, vec![6, 3, 1, 1]);
    }

    #[test]
    fn transpose_mesh_cancels_across_activation_and_concat() {
        let mut gp = proto::GraphProto {
            name: Some("tp_mesh_test".to_string()),
            ..Default::default()
        };
        gp.input.push(proto::ValueInfoProto {
            name: Some("a".to_string()),
            ..Default::default()
        });
        gp.input.push(proto::ValueInfoProto {
            name: Some("b".to_string()),
            ..Default::default()
        });
        gp.output.push(proto::ValueInfoProto {
            name: Some("y".to_string()),
            ..Default::default()
        });
        gp.initializer.push(proto::TensorProto {
            name: Some("sc".to_string()),
            dims: vec![],
            data_type: Some(1),
            float_data: vec![0.5],
            ..Default::default()
        });
        // Transpose(a, [0,2,3,1]) + Transpose(b, [0,2,3,1]) -> Concat(axis=3) -> Relu -> Mul(0.5) -> Transpose([0,3,1,2])
        gp.node.push(proto::NodeProto {
            op_type: Some("Transpose".to_string()),
            input: vec!["a".to_string()],
            output: vec!["at".to_string()],
            attribute: vec![proto::AttributeProto {
                name: Some("perm".to_string()),
                r#type: Some(7),
                ints: vec![0, 2, 3, 1],
                ..Default::default()
            }],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Transpose".to_string()),
            input: vec!["b".to_string()],
            output: vec!["bt".to_string()],
            attribute: vec![proto::AttributeProto {
                name: Some("perm".to_string()),
                r#type: Some(7),
                ints: vec![0, 2, 3, 1],
                ..Default::default()
            }],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Concat".to_string()),
            input: vec!["at".to_string(), "bt".to_string()],
            output: vec!["cat".to_string()],
            attribute: vec![proto::AttributeProto {
                name: Some("axis".to_string()),
                r#type: Some(2),
                i: Some(3),
                ..Default::default()
            }],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Relu".to_string()),
            input: vec!["cat".to_string()],
            output: vec!["r".to_string()],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Mul".to_string()),
            input: vec!["r".to_string(), "sc".to_string()],
            output: vec!["m".to_string()],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Transpose".to_string()),
            input: vec!["m".to_string()],
            output: vec!["y".to_string()],
            attribute: vec![proto::AttributeProto {
                name: Some("perm".to_string()),
                r#type: Some(7),
                ints: vec![0, 3, 1, 2],
                ..Default::default()
            }],
            ..Default::default()
        });

        let mut model = proto::ModelProto {
            graph: Some(gp),
            ..Default::default()
        };
        optimize_float_model(&mut model, None).unwrap();
        let g = model.graph.unwrap();
        // All 3 Transposes completely cancelled -> Concat(axis=1) -> Relu -> Mul(0.5)!
        assert_eq!(g.node.len(), 3);
        assert_eq!(g.node[0].op_type(), "Concat");
        assert_eq!(
            g.node[0].attribute.iter().find(|a| a.name() == "axis").unwrap().i(),
            1
        );
        assert_eq!(g.node[1].op_type(), "Relu");
        assert_eq!(g.node[2].op_type(), "Mul");
    }

    #[test]
    fn macro_op_fuse_hardswish_gelu_and_layernorm() {
        let mut gp = proto::GraphProto {
            name: Some("macro_fuse_test".to_string()),
            ..Default::default()
        };
        gp.input.push(proto::ValueInfoProto { name: Some("x".into()), ..Default::default() });
        gp.output.push(proto::ValueInfoProto { name: Some("y".into()), ..Default::default() });
        gp.initializer.push(proto::TensorProto { name: Some("s2".into()), dims: vec![], data_type: Some(1), float_data: vec![std::f32::consts::SQRT_2], ..Default::default() });
        gp.initializer.push(proto::TensorProto { name: Some("one".into()), dims: vec![], data_type: Some(1), float_data: vec![1.0], ..Default::default() });
        gp.initializer.push(proto::TensorProto { name: Some("half".into()), dims: vec![], data_type: Some(1), float_data: vec![0.5], ..Default::default() });
        gp.initializer.push(proto::TensorProto { name: Some("two".into()), dims: vec![], data_type: Some(1), float_data: vec![2.0], ..Default::default() });
        gp.initializer.push(proto::TensorProto { name: Some("eps".into()), dims: vec![], data_type: Some(1), float_data: vec![1e-5], ..Default::default() });
        gp.initializer.push(proto::TensorProto { name: Some("gamma".into()), dims: vec![4], data_type: Some(1), float_data: vec![1.0; 4], ..Default::default() });
        gp.initializer.push(proto::TensorProto { name: Some("beta".into()), dims: vec![4], data_type: Some(1), float_data: vec![0.0; 4], ..Default::default() });

        // HardSwish: Mul(x, HardSigmoid(x, 1/6, 0.5)) -> h
        gp.node.push(proto::NodeProto {
            op_type: Some("HardSigmoid".into()),
            input: vec!["x".into()],
            output: vec!["hs".into()],
            attribute: vec![
                proto::AttributeProto { name: Some("alpha".into()), r#type: Some(1), f: Some(1.0 / 6.0), ..Default::default() },
                proto::AttributeProto { name: Some("beta".into()), r#type: Some(1), f: Some(0.5), ..Default::default() },
            ],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto { op_type: Some("Mul".into()), input: vec!["x".into(), "hs".into()], output: vec!["h".into()], ..Default::default() });

        // GELU: Mul(Mul(h, 0.5), Add(Erf(Div(h, sqrt2)), 1.0)) -> g
        gp.node.push(proto::NodeProto { op_type: Some("Div".into()), input: vec!["h".into(), "s2".into()], output: vec!["gd".into()], ..Default::default() });
        gp.node.push(proto::NodeProto { op_type: Some("Erf".into()), input: vec!["gd".into()], output: vec!["ge".into()], ..Default::default() });
        gp.node.push(proto::NodeProto { op_type: Some("Add".into()), input: vec!["ge".into(), "one".into()], output: vec!["ga".into()], ..Default::default() });
        gp.node.push(proto::NodeProto { op_type: Some("Mul".into()), input: vec!["h".into(), "half".into()], output: vec!["gh".into()], ..Default::default() });
        gp.node.push(proto::NodeProto { op_type: Some("Mul".into()), input: vec!["gh".into(), "ga".into()], output: vec!["g".into()], ..Default::default() });

        // LayerNorm(g, gamma, beta, axis=-1, eps=1e-5) -> y
        let rm_attr = vec![proto::AttributeProto { name: Some("axes".into()), r#type: Some(7), ints: vec![-1], ..Default::default() }];
        gp.node.push(proto::NodeProto { op_type: Some("ReduceMean".into()), input: vec!["g".into()], output: vec!["m".into()], attribute: rm_attr.clone(), ..Default::default() });
        gp.node.push(proto::NodeProto { op_type: Some("Sub".into()), input: vec!["g".into(), "m".into()], output: vec!["xc".into()], ..Default::default() });
        gp.node.push(proto::NodeProto { op_type: Some("Pow".into()), input: vec!["xc".into(), "two".into()], output: vec!["sq".into()], ..Default::default() });
        gp.node.push(proto::NodeProto { op_type: Some("ReduceMean".into()), input: vec!["sq".into()], output: vec!["var".into()], attribute: rm_attr, ..Default::default() });
        gp.node.push(proto::NodeProto { op_type: Some("Add".into()), input: vec!["var".into(), "eps".into()], output: vec!["ve".into()], ..Default::default() });
        gp.node.push(proto::NodeProto { op_type: Some("Sqrt".into()), input: vec!["ve".into()], output: vec!["std".into()], ..Default::default() });
        gp.node.push(proto::NodeProto { op_type: Some("Div".into()), input: vec!["xc".into(), "std".into()], output: vec!["norm".into()], ..Default::default() });
        gp.node.push(proto::NodeProto { op_type: Some("Mul".into()), input: vec!["norm".into(), "gamma".into()], output: vec!["sc".into()], ..Default::default() });
        gp.node.push(proto::NodeProto { op_type: Some("Add".into()), input: vec!["sc".into(), "beta".into()], output: vec!["y".into()], ..Default::default() });

        let mut model = proto::ModelProto { graph: Some(gp), ..Default::default() };
        optimize_float_model(&mut model, None).unwrap();
        let g = model.graph.unwrap();
        let ops: Vec<&str> = g.node.iter().map(|n| n.op_type()).collect();
        assert_eq!(ops, vec!["HardSwish", "Gelu", "LayerNormalization"]);
        let fnames: Vec<&str> = model.functions.iter().map(|f| f.name()).collect();
        assert_eq!(fnames, vec!["HardSwish", "Gelu", "LayerNormalization"]);
        assert!(model
            .functions
            .iter()
            .all(|f| f.domain() == crate::ir::onnx::LOCAL_FUNC_DOMAIN));
        let ln_fn = &model.functions[2];
        assert!(ln_fn.node.iter().any(|n| {
            n.op_type() == "Constant"
                && n.attribute
                    .iter()
                    .any(|a| a.name() == "value_float" && a.ref_attr_name() == "epsilon")
        }));
    }

    #[test]
    fn strided_conv_space_to_depth_matches_direct_conv_exact() {
        fn run_conv2d(
            x: &[f32],
            ic: usize,
            ih: usize,
            iw: usize,
            w: &[f32],
            oc: usize,
            kh: usize,
            kw: usize,
            sy: usize,
            sx: usize,
            pads: [usize; 4],
        ) -> (Vec<f32>, usize, usize) {
            let [pt, pl, pb, pr] = pads;
            let oh = (ih + pt + pb - kh) / sy + 1;
            let ow = (iw + pl + pr - kw) / sx + 1;
            let mut out = vec![0.0f32; oc * oh * ow];
            for o in 0..oc {
                for oy in 0..oh {
                    for ox in 0..ow {
                        let mut acc = 0.0f32;
                        for c in 0..ic {
                            for ky in 0..kh {
                                let iy = (oy * sy + ky) as isize - pt as isize;
                                if iy < 0 || iy >= ih as isize {
                                    continue;
                                }
                                for kx in 0..kw {
                                    let ix = (ox * sx + kx) as isize - pl as isize;
                                    if ix < 0 || ix >= iw as isize {
                                        continue;
                                    }
                                    acc += x[(c * ih + iy as usize) * iw + ix as usize]
                                        * w[((o * ic + c) * kh + ky) * kw + kx];
                                }
                            }
                        }
                        out[(o * oh + oy) * ow + ox] = acc;
                    }
                }
            }
            (out, oh, ow)
        }

        // Verify exact equivalence for 2x2 (7x7 s2), asymmetric 1x2 (1x7 s1x2), and 3x3 (7x7 s3).
        let cases = [
            (3usize, 4usize, 16usize, 16usize, 7usize, 7usize, 2usize, 2usize, [3usize, 3, 3, 3]),
            (4usize, 6usize, 8usize, 16usize, 1usize, 7usize, 1usize, 2usize, [0usize, 3, 0, 3]),
            (2usize, 4usize, 18usize, 18usize, 7usize, 7usize, 3usize, 3usize, [2usize, 2, 2, 2]),
        ];
        for (ic, oc, ih, iw, kh, kw, sy, sx, pads) in cases {
            let x: Vec<f32> = (0..ic * ih * iw).map(|i| ((i as f32) * 0.13).sin()).collect();
            let w: Vec<f32> = (0..oc * ic * kh * kw)
                .map(|i| ((i as f32) * 0.37).cos() * 0.5)
                .collect();
            let (ref_out, oh, ow) = run_conv2d(&x, ic, ih, iw, &w, oc, kh, kw, sy, sx, pads);

            let mut gp = proto::GraphProto {
                name: Some("s2d_raw_test".into()),
                ..Default::default()
            };
            gp.input.push(crate::frontend::quantize::make_value_info("x".into(), &[1, ic, ih, iw], 1));
            gp.output.push(crate::frontend::quantize::make_value_info("y".into(), &[1, oc, oh, ow], 1));
            let mut w_raw = Vec::with_capacity(w.len() * 4);
            for &v in &w {
                w_raw.extend_from_slice(&v.to_le_bytes());
            }
            gp.initializer.push(proto::TensorProto {
                name: Some("w".into()),
                dims: vec![oc as i64, ic as i64, kh as i64, kw as i64],
                data_type: Some(1),
                raw_data: Some(w_raw),
                ..Default::default()
            });
            gp.node.push(proto::NodeProto {
                op_type: Some("Conv".into()),
                input: vec!["x".into(), "w".into()],
                output: vec!["y".into()],
                attribute: vec![
                    proto::AttributeProto { name: Some("kernel_shape".into()), r#type: Some(7), ints: vec![kh as i64, kw as i64], ..Default::default() },
                    proto::AttributeProto { name: Some("strides".into()), r#type: Some(7), ints: vec![sy as i64, sx as i64], ..Default::default() },
                    proto::AttributeProto { name: Some("pads".into()), r#type: Some(7), ints: pads.iter().map(|&p| p as i64).collect(), ..Default::default() },
                ],
                ..Default::default()
            });

            let mut model = proto::ModelProto { graph: Some(gp), ..Default::default() };
            optimize_float_model(&mut model, None).unwrap();
            let g = model.graph.unwrap();
            assert_eq!(g.node.len(), 2, "expected SpaceToDepth({sy}x{sx}) + compact Conv");

            let init_map: std::collections::HashMap<&str, &proto::TensorProto> =
                g.initializer.iter().map(|t| (t.name(), t)).collect();
            let read_w = |name: &str| -> (Vec<usize>, Vec<f32>) {
                let t = init_map[name];
                let dims = t.dims.iter().map(|&d| d as usize).collect();
                let vals = t.raw_data.as_ref().unwrap().chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                    .collect();
                (dims, vals)
            };
            let (d0, w0) = read_w(&g.node[0].input[1]);
            let (d1, w1) = read_w(&g.node[1].input[1]);
            assert_eq!(d0, vec![ic * sy * sx, ic, sy, sx]);
            let p1: Vec<usize> = g.node[1].attribute.iter().find(|a| a.name() == "pads").unwrap().ints.iter().map(|&v| v as usize).collect();

            let (mid, mh, mw) = run_conv2d(&x, ic, ih, iw, &w0, d0[0], sy, sx, sy, sx, [0, 0, 0, 0]);
            let (got, goh, gow) = run_conv2d(&mid, d0[0], mh, mw, &w1, oc, d1[2], d1[3], 1, 1, [p1[0], p1[1], p1[2], p1[3]]);
            assert_eq!((goh, gow), (oh, ow));
            let max_err = ref_out.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err < 1e-5, "SpaceToDepth({sy}x{sx}) rewrite max_err={max_err}");
        }
    }

    #[test]
    fn conv_affine_fold_skips_spatial_width_broadcast() {
        let mut gp = proto::GraphProto {
            name: Some("spatial_bcast_test".into()),
            ..Default::default()
        };
        gp.input.push(crate::frontend::quantize::make_value_info(
            "x".into(),
            &[1, 4, 4, 4],
            1,
        ));
        gp.output.push(proto::ValueInfoProto {
            name: Some("y".into()),
            ..Default::default()
        });
        gp.initializer.push(proto::TensorProto {
            name: Some("w".into()),
            dims: vec![4, 4, 1, 1],
            data_type: Some(1),
            float_data: vec![0.25; 16],
            ..Default::default()
        });
        // Shape [1, 1, 1, 4] broadcasts along W (axis 3), NOT channel C (axis 1), even though len == oc.
        gp.initializer.push(proto::TensorProto {
            name: Some("w_scale".into()),
            dims: vec![1, 1, 1, 4],
            data_type: Some(1),
            float_data: vec![1.0, 2.0, 3.0, 4.0],
            ..Default::default()
        });
        gp.initializer.push(proto::TensorProto {
            name: Some("w_bias".into()),
            dims: vec![1, 1, 1, 4],
            data_type: Some(1),
            float_data: vec![0.1, 0.2, 0.3, 0.4],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Conv".into()),
            input: vec!["x".into(), "w".into()],
            output: vec!["c0".into()],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Mul".into()),
            input: vec!["c0".into(), "w_scale".into()],
            output: vec!["m0".into()],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Add".into()),
            input: vec!["m0".into(), "w_bias".into()],
            output: vec!["y".into()],
            ..Default::default()
        });

        let mut model = proto::ModelProto {
            graph: Some(gp),
            ..Default::default()
        };
        optimize_float_model(&mut model, None).unwrap();
        let g = model.graph.unwrap();
        let ops: Vec<&str> = g.node.iter().map(|n| n.op_type()).collect();
        assert_eq!(ops, vec!["Conv", "Mul", "Add"]);
    }

    #[test]
    fn relu_clip_with_negative_max_preserves_valid_bounds() {
        let mut gp = proto::GraphProto {
            name: Some("relu_neg_clip_test".into()),
            ..Default::default()
        };
        gp.input.push(proto::ValueInfoProto {
            name: Some("x".into()),
            ..Default::default()
        });
        gp.output.push(proto::ValueInfoProto {
            name: Some("y".into()),
            ..Default::default()
        });
        gp.initializer.push(proto::TensorProto {
            name: Some("mn".into()),
            dims: vec![],
            data_type: Some(1),
            float_data: vec![-2.0],
            ..Default::default()
        });
        gp.initializer.push(proto::TensorProto {
            name: Some("mx".into()),
            dims: vec![],
            data_type: Some(1),
            float_data: vec![-0.5],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Relu".into()),
            input: vec!["x".into()],
            output: vec!["r".into()],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Clip".into()),
            input: vec!["r".into(), "mn".into(), "mx".into()],
            output: vec!["y".into()],
            ..Default::default()
        });

        let mut model = proto::ModelProto {
            graph: Some(gp),
            ..Default::default()
        };
        optimize_float_model(&mut model, None).unwrap();
        let g = model.graph.unwrap();
        // Must NOT fold into Clip(min=0.0, max=-0.5) which has min > max!
        let ops: Vec<&str> = g.node.iter().map(|n| n.op_type()).collect();
        assert_eq!(ops, vec!["Relu", "Clip"]);
    }
}
