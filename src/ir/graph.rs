#![allow(dead_code)]
//! Level 1 IR: Hardware-agnostic logical computation graph with arena-indexed use-def chains.

use anyhow::{bail, Result};
use std::fmt::Write;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TensorId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NodeId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    Int8,
    UInt8,
    Int16,
    Int32,
    Fp16,
    Fp32,
}

impl DType {
    pub fn byte_width(self) -> usize {
        match self {
            DType::Int8 | DType::UInt8 => 1,
            DType::Int16 | DType::Fp16 => 2,
            DType::Int32 | DType::Fp32 => 4,
        }
    }

    pub fn is_signed(self) -> bool {
        !matches!(self, DType::UInt8)
    }
}

#[derive(Debug, Clone)]
pub enum QuantParam {
    None,
    PerTensor {
        scale: f32,
        zp: i32,
    },
    PerChannel {
        axis: usize,
        scales: Vec<f32>,
        zps: Vec<i32>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorRole {
    Input,
    Output,
    Intermediate,
    Constant,
    PersistentState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActKind {
    None,
    Relu,
    Silu,
    Gelu,
    HardSigmoid02,
    HardSigmoid0167,
    HardSwish,
    Sigmoid,
}

#[derive(Debug, Clone)]
pub struct GraphTensor {
    pub id: TensorId,
    pub name: String,
    /// Logical NCHW shape (or [M, K] for 2D, [C] for 1D bias).
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub quant: QuantParam,
    pub role: TensorRole,
    pub const_data: Option<Vec<u8>>,
    pub producer: Option<NodeId>,
    pub users: Vec<NodeId>,
}

#[derive(Debug, Clone)]
pub enum GraphOp {
    Conv {
        stride: [u32; 2],
        pads: [u32; 4],
        group: u32,
        dilation: [u32; 2],
        act: ActKind,
    },
    Gemm {
        trans_b: bool,
    },
    Add,
    Mul,
    Sigmoid,
    Relu,
    Gelu,
    HardSigmoid {
        alpha: f32,
        beta: f32,
    },
    ConvTranspose {
        stride: [u32; 2],
        pads: [u32; 4],
        group: u32,
        dilation: [u32; 2],
        act: ActKind,
    },
    AvgPool {
        kernel: [u32; 2],
        stride: [u32; 2],
        pads: [u32; 4],
    },
    MaxPool {
        kernel: [u32; 2],
        stride: [u32; 2],
        pads: [u32; 4],
    },
    GlobalAvgPool,
    Concat {
        axis: i32,
    },
    ResizeNearest {
        scale_h: u32,
        scale_w: u32,
    },
    Cast {
        to: DType,
    },
}

#[derive(Debug, Clone)]
pub struct GraphNode {
    pub id: NodeId,
    pub name: String,
    pub op: GraphOp,
    pub inputs: Vec<TensorId>,
    pub outputs: Vec<TensorId>,
    pub dead: bool,
}

#[derive(Debug, Default, Clone)]
pub struct Graph {
    pub tensors: Vec<GraphTensor>,
    pub nodes: Vec<GraphNode>,
    pub inputs: Vec<TensorId>,
    pub outputs: Vec<TensorId>,
}

impl Graph {
    pub fn add_tensor(
        &mut self,
        name: String,
        shape: Vec<usize>,
        dtype: DType,
        quant: QuantParam,
        role: TensorRole,
        const_data: Option<Vec<u8>>,
    ) -> TensorId {
        let id = TensorId(self.tensors.len());
        self.tensors.push(GraphTensor {
            id,
            name,
            shape,
            dtype,
            quant,
            role,
            const_data,
            producer: None,
            users: Vec::new(),
        });
        id
    }

    pub fn add_node(
        &mut self,
        name: String,
        op: GraphOp,
        inputs: Vec<TensorId>,
        outputs: Vec<TensorId>,
    ) -> NodeId {
        let id = NodeId(self.nodes.len());
        for &inp in &inputs {
            self.tensors[inp.0].users.push(id);
        }
        for &out in &outputs {
            self.tensors[out.0].producer = Some(id);
        }
        self.nodes.push(GraphNode {
            id,
            name,
            op,
            inputs,
            outputs,
            dead: false,
        });
        id
    }

    pub fn rebuild_use_def(&mut self) {
        for t in &mut self.tensors {
            t.producer = None;
            t.users.clear();
        }
        for n in &self.nodes {
            if n.dead {
                continue;
            }
            for &inp in &n.inputs {
                self.tensors[inp.0].users.push(n.id);
            }
            for &out in &n.outputs {
                self.tensors[out.0].producer = Some(n.id);
            }
        }
    }

    pub fn verify(&self) -> Result<()> {
        if self.inputs.is_empty() {
            bail!("Graph has no inputs");
        }
        if self.outputs.is_empty() {
            bail!("Graph has no outputs");
        }
        for n in &self.nodes {
            if n.dead {
                continue;
            }
            for &tid in &n.inputs {
                if tid.0 >= self.tensors.len() {
                    bail!("Node {} references out-of-range input TensorId({})", n.name, tid.0);
                }
            }
            for &tid in &n.outputs {
                if tid.0 >= self.tensors.len() {
                    bail!("Node {} references out-of-range output TensorId({})", n.name, tid.0);
                }
            }
        }
        Ok(())
    }

    pub fn dump(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(
            s,
            "=== Graph IR (tensors={}, live_nodes={}) ===",
            self.tensors.len(),
            self.nodes.iter().filter(|n| !n.dead).count()
        );
        for &inp in &self.inputs {
            let t = &self.tensors[inp.0];
            let _ = writeln!(s, "  input  %{} ({}) {:?} {:?}", t.id.0, t.name, t.dtype, t.shape);
        }
        for n in &self.nodes {
            if n.dead {
                continue;
            }
            let ins: Vec<String> = n.inputs.iter().map(|i| format!("%{}", i.0)).collect();
            let outs: Vec<String> = n
                .outputs
                .iter()
                .map(|o| {
                    let t = &self.tensors[o.0];
                    format!("%{}:{:?}{:?}", o.0, t.dtype, t.shape)
                })
                .collect();
            let _ = writeln!(s, "  [n{:03}] {} = {:?}({})", n.id.0, outs.join(", "), n.op, ins.join(", "));
        }
        for &out in &self.outputs {
            let t = &self.tensors[out.0];
            let _ = writeln!(s, "  output %{} ({}) {:?} {:?}", t.id.0, t.name, t.dtype, t.shape);
        }
        s
    }
}
