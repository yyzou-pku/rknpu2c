//! Level 1 `MixedPrecisionPass`: promotes selected Graph nodes to FP16 and inserts
//! deduplicated `GraphOp::DataConvert` (`Int8 <-> Fp16`) ops at precision boundaries.

use std::collections::{HashMap, HashSet};

use anyhow::Result;

use crate::ir::graph::{DType, Graph, GraphNode, GraphOp, NodeId, QuantParam, TensorId, TensorRole};
use crate::target::TargetSpec;
use crate::transformation::passes::GraphPass;

pub struct MixedPrecisionPass {
    /// Node names or output tensor names to promote to FP16.
    pub fp16_layers: HashSet<String>,
    /// If true, keep promoted graph outputs in FP16 rather than converting back to INT8.
    pub fp16_io: bool,
}

impl MixedPrecisionPass {
    pub fn new(fp16_layers: impl IntoIterator<Item = String>, fp16_io: bool) -> Self {
        Self {
            fp16_layers: fp16_layers.into_iter().collect(),
            fp16_io,
        }
    }

    fn op_supports_fp16(op: &GraphOp) -> bool {
        matches!(
            op,
            GraphOp::Add | GraphOp::Sub | GraphOp::Mul | GraphOp::Max { .. }
        )
    }
}

impl GraphPass for MixedPrecisionPass {
    fn name(&self) -> &'static str {
        "MixedPrecision"
    }

    fn run(&self, graph: &mut Graph, _target: &TargetSpec) -> Result<bool> {
        if self.fp16_layers.is_empty() {
            return Ok(false);
        }

        // 1. Identify nodes to promote to FP16 (skipping any whose output may overflow FP16).
        let mut fp16_nodes: HashSet<NodeId> = HashSet::new();
        let mut orig_quant: HashMap<TensorId, (DType, QuantParam)> = HashMap::new();

        for node in &graph.nodes {
            if node.dead || !Self::op_supports_fp16(&node.op) {
                continue;
            }
            let out_tid = match node.outputs.first() {
                Some(&t) => t,
                None => continue,
            };
            let out_name = &graph.tensors[out_tid.0].name;
            let selected =
                self.fp16_layers.contains(&node.name) || self.fp16_layers.contains(out_name);
            if !selected {
                continue;
            }
            if graph.tensors[out_tid.0].may_overflow_fp16() {
                eprintln!(
                    "[mixed_precision] Skipping '{}' (output '{}' may overflow FP16)",
                    node.name, out_name
                );
                continue;
            }
            fp16_nodes.insert(node.id);
            let t = &mut graph.tensors[out_tid.0];
            if t.dtype != DType::Fp16 {
                orig_quant.insert(out_tid, (t.dtype, t.quant.clone()));
                t.dtype = DType::Fp16;
                t.quant = QuantParam::None;
            }
        }

        if fp16_nodes.is_empty() {
            return Ok(false);
        }

        // 2. Rebuild node list in topological order, inserting deduplicated DataConvert nodes
        //    at every Int8 -> Fp16 and Fp16 -> Int8 boundary.
        let mut i8_to_fp16_cache: HashMap<TensorId, TensorId> = HashMap::new();
        let mut fp16_to_i8_cache: HashMap<TensorId, TensorId> = HashMap::new();
        let old_nodes = std::mem::take(&mut graph.nodes);
        let mut new_nodes: Vec<GraphNode> = Vec::with_capacity(old_nodes.len() + fp16_nodes.len() * 2);

        for mut node in old_nodes {
            if node.dead {
                continue;
            }
            let node_is_fp16 = fp16_nodes.contains(&node.id);
            let is_cvt = matches!(node.op, GraphOp::DataConvert { .. });

            if !is_cvt {
                for slot in 0..node.inputs.len() {
                    let in_tid = node.inputs[slot];
                    let in_t = &graph.tensors[in_tid.0];
                    if matches!(in_t.role, TensorRole::Constant) {
                        continue;
                    }
                    if node_is_fp16 && in_t.dtype == DType::Int8 {
                        let fp16_tid = if let Some(&cached) = i8_to_fp16_cache.get(&in_tid) {
                            cached
                        } else {
                            let shape = in_t.shape.clone();
                            let layout = in_t.logical_layout;
                            let name = format!("{}__fp16", in_t.name);
                            let dst_tid = graph.add_tensor(
                                name.clone(),
                                shape,
                                DType::Fp16,
                                QuantParam::None,
                                TensorRole::Intermediate,
                                None,
                            );
                            graph.tensors[dst_tid.0].logical_layout = layout;
                            let cvt_nid = NodeId(new_nodes.len());
                            new_nodes.push(GraphNode {
                                id: cvt_nid,
                                name: format!("cvt_i8_to_fp16_{}", in_tid.0),
                                op: GraphOp::DataConvert {
                                    dst_dtype: DType::Fp16,
                                },
                                inputs: vec![in_tid],
                                outputs: vec![dst_tid],
                                dead: false,
                            });
                            i8_to_fp16_cache.insert(in_tid, dst_tid);
                            dst_tid
                        };
                        node.inputs[slot] = fp16_tid;
                    } else if !node_is_fp16 && in_t.dtype == DType::Fp16 {
                        let i8_tid = if let Some(&cached) = fp16_to_i8_cache.get(&in_tid) {
                            cached
                        } else {
                            let (orig_dt, orig_q) = orig_quant
                                .get(&in_tid)
                                .cloned()
                                .unwrap_or((DType::Int8, QuantParam::PerTensor { scale: 1.0 / 127.0, zp: 0 }));
                            let shape = in_t.shape.clone();
                            let layout = in_t.logical_layout;
                            let name = format!("{}__int8", in_t.name);
                            let dst_tid = graph.add_tensor(
                                name,
                                shape,
                                orig_dt,
                                orig_q,
                                TensorRole::Intermediate,
                                None,
                            );
                            graph.tensors[dst_tid.0].logical_layout = layout;
                            let cvt_nid = NodeId(new_nodes.len());
                            new_nodes.push(GraphNode {
                                id: cvt_nid,
                                name: format!("cvt_fp16_to_i8_{}", in_tid.0),
                                op: GraphOp::DataConvert { dst_dtype: orig_dt },
                                inputs: vec![in_tid],
                                outputs: vec![dst_tid],
                                dead: false,
                            });
                            fp16_to_i8_cache.insert(in_tid, dst_tid);
                            dst_tid
                        };
                        node.inputs[slot] = i8_tid;
                    }
                }
            }

            node.id = NodeId(new_nodes.len());
            new_nodes.push(node);
        }

        // 3. Convert any promoted graph outputs back to INT8 unless fp16_io is enabled.
        if !self.fp16_io {
            for out_slot in 0..graph.outputs.len() {
                let out_tid = graph.outputs[out_slot];
                if graph.tensors[out_tid.0].dtype == DType::Fp16 {
                    let (orig_dt, orig_q) = orig_quant
                        .get(&out_tid)
                        .cloned()
                        .unwrap_or((DType::Int8, QuantParam::PerTensor { scale: 1.0 / 127.0, zp: 0 }));
                    let orig_name = graph.tensors[out_tid.0].name.clone();
                    let shape = graph.tensors[out_tid.0].shape.clone();
                    let layout = graph.tensors[out_tid.0].logical_layout;
                    graph.tensors[out_tid.0].name = format!("{orig_name}__fp16");
                    graph.tensors[out_tid.0].role = TensorRole::Intermediate;
                    let dst_tid = graph.add_tensor(
                        orig_name,
                        shape,
                        orig_dt,
                        orig_q,
                        TensorRole::Output,
                        None,
                    );
                    graph.tensors[dst_tid.0].logical_layout = layout;
                    let cvt_nid = NodeId(new_nodes.len());
                    new_nodes.push(GraphNode {
                        id: cvt_nid,
                        name: format!("cvt_out_fp16_to_i8_{}", out_tid.0),
                        op: GraphOp::DataConvert { dst_dtype: orig_dt },
                        inputs: vec![out_tid],
                        outputs: vec![dst_tid],
                        dead: false,
                    });
                    graph.outputs[out_slot] = dst_tid;
                }
            }
        }

        graph.nodes = new_nodes;
        eprintln!(
            "[mixed_precision] Promoted {} node(s) to FP16, inserted {} I8->FP16 and {} FP16->I8 DataConvert(s)",
            fp16_nodes.len(),
            i8_to_fp16_cache.len(),
            fp16_to_i8_cache.len()
        );
        Ok(true)
    }
}
