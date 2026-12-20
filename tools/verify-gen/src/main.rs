// SPDX-License-Identifier: AGPL-3.0-only
#![forbid(unsafe_code)]
//! Host-side RV1126B NPU verification suite generator.
//!
//! Synthesizes comprehensive unit-op micro-tests covering every RKNPU F3 hardware
//! path AND optionally slices any real ONNX model into layer-by-layer prefix
//! subgraphs, compiling each to `.rknn` alongside both FP32 and QDQ golden f32
//! reference outputs (computed via pure-Rust `tract-onnx`).
//!
//! Output directory layout (copy to RV1126B and run with `npu-verify`):
//!   <out_dir>/manifest.json
//!   <out_dir>/<case>.rknn
//!   <out_dir>/<case>.in.f32      (flat NCHW f32 test input)
//!   <out_dir>/<case>.fp32.f32    (flat NCHW f32 golden from float ONNX)
//!   <out_dir>/<case>.qdq.f32     (flat NCHW f32 golden from QDQ ONNX)

use anyhow::{anyhow, Context, Result};
use clap::Parser;
use prost::Message;
use std::collections::HashSet;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use tract_onnx::prelude::*;

use rknpu2c_core::pipeline::{compile_graph, CompileOptions};
use rknpu2c_core::target::TargetSpec;
use rknpu2c_quant::onnx::{load_qdq_proto_to_graph, proto};
use rknpu2c_quant::quantize::{
    make_f32_tensor, make_value_info, prepare_static_onnx, quantize_float_onnx, CalibMethod,
};

#[derive(Parser, Debug)]
#[command(name = "verify-gen", about = "Generate RV1126B on-board NPU verification suite")]
struct Cli {
    /// Output bundle directory (copy this directory to RV1126B)
    #[arg(long, default_value = "verify_suite")]
    out_dir: PathBuf,

    /// Target SoC (currently supported: rv1126b)
    #[arg(long, default_value = "rv1126b")]
    soc: String,

    /// Calibration method for float models (percentile, kl, minmax)
    #[arg(long, value_enum, default_value_t = CalibMethod::Percentile)]
    cal_method: CalibMethod,

    /// Skip built-in unit-op micro-tests
    #[arg(long)]
    skip_unit_ops: bool,

    /// Real ONNX models to slice layer-by-layer: PATH:N,C,H,W:STEP (repeatable)
    /// Example: --model models/ppocrv6/PP-OCRv6_small_det.onnx:1,3,640,640:12
    #[arg(long = "model")]
    models: Vec<String>,
    /// Optional cap on number of prefix checkpoints generated per --model (0 = all)
    #[arg(long, default_value_t = 0)]
    max_prefixes: usize,

    /// Optional flat NCHW f32 input file for --model cases (uses deterministic random if omitted)
    #[arg(long)]
    input_f32: Option<PathBuf>,
    /// Optional .npy calibration dataset for --model cases
    #[arg(long)]
    cal_npy: Option<PathBuf>,
}

struct CaseEntry {
    name: String,
    category: String,
    in_shape: Vec<usize>,
    out_shape: Vec<usize>,
    fp16_io: bool,
    min_cos_qdq: f32,
    min_cos_fp32: f32,
}

// ---------------------------------------------------------------------------
// Deterministic PRNG & ONNX protobuf builder helpers
// ---------------------------------------------------------------------------
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }

    fn next_f32(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32) / ((1u32 << 24) as f32)
    }

    fn rand_vec(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n).map(|_| lo + (hi - lo) * self.next_f32()).collect()
    }
}

fn attr_ints(name: &str, vals: &[i64]) -> proto::AttributeProto {
    proto::AttributeProto {
        name: Some(name.into()),
        ints: vals.to_vec(),
        r#type: Some(7), // INTS
        ..Default::default()
    }
}

fn attr_int(name: &str, v: i64) -> proto::AttributeProto {
    proto::AttributeProto {
        name: Some(name.into()),
        i: Some(v),
        r#type: Some(2), // INT
        ..Default::default()
    }
}

fn attr_float(name: &str, v: f32) -> proto::AttributeProto {
    proto::AttributeProto {
        name: Some(name.into()),
        f: Some(v),
        r#type: Some(1), // FLOAT
        ..Default::default()
    }
}

fn attr_str(name: &str, v: &str) -> proto::AttributeProto {
    proto::AttributeProto {
        name: Some(name.into()),
        s: Some(v.as_bytes().to_vec()),
        r#type: Some(3), // STRING
        ..Default::default()
    }
}

fn make_model(g: proto::GraphProto) -> proto::ModelProto {
    proto::ModelProto {
        ir_version: Some(8),
        opset_import: vec![proto::OperatorSetIdProto {
            domain: Some(String::new()),
            version: Some(13),
        }],
        graph: Some(g),
        ..Default::default()
    }
}

fn add_conv(
    g: &mut proto::GraphProto,
    rng: &mut Rng,
    name: &str,
    inp: &str,
    out: &str,
    ic: usize,
    oc: usize,
    k: usize,
    stride: usize,
    pad: usize,
    group: usize,
) {
    let w_name = format!("{name}_w");
    let b_name = format!("{name}_b");
    let ic_g = ic / group;
    let scale = (2.0f32 / ((ic_g * k * k) as f32)).sqrt();
    let w = rng.rand_vec(oc * ic_g * k * k, -scale, scale);
    let b = rng.rand_vec(oc, -0.1, 0.1);
    g.initializer.push(make_f32_tensor(
        w_name.clone(),
        vec![oc as i64, ic_g as i64, k as i64, k as i64],
        &w,
    ));
    g.initializer
        .push(make_f32_tensor(b_name.clone(), vec![oc as i64], &b));
    g.node.push(proto::NodeProto {
        name: Some(name.into()),
        op_type: Some("Conv".into()),
        input: vec![inp.into(), w_name, b_name],
        output: vec![out.into()],
        attribute: vec![
            attr_ints("kernel_shape", &[k as i64, k as i64]),
            attr_ints("strides", &[stride as i64, stride as i64]),
            attr_ints("pads", &[pad as i64, pad as i64, pad as i64, pad as i64]),
            attr_int("group", group as i64),
        ],
        ..Default::default()
    });
}

fn add_gelu(g: &mut proto::GraphProto, name: &str, inp: &str, out: &str) {
    let sqrt2 = format!("{name}_sqrt2");
    let one = format!("{name}_one");
    let half = format!("{name}_half");
    g.initializer
        .push(make_f32_tensor(sqrt2.clone(), vec![], &[std::f32::consts::SQRT_2]));
    g.initializer
        .push(make_f32_tensor(one.clone(), vec![], &[1.0]));
    g.initializer
        .push(make_f32_tensor(half.clone(), vec![], &[0.5]));
    let d_out = format!("{name}_div");
    let e_out = format!("{name}_erf");
    let a_out = format!("{name}_add");
    let m1_out = format!("{name}_m1");
    g.node.push(proto::NodeProto {
        name: Some(format!("{name}_div")),
        op_type: Some("Div".into()),
        input: vec![inp.into(), sqrt2],
        output: vec![d_out.clone()],
        ..Default::default()
    });
    g.node.push(proto::NodeProto {
        name: Some(format!("{name}_erf")),
        op_type: Some("Erf".into()),
        input: vec![d_out],
        output: vec![e_out.clone()],
        ..Default::default()
    });
    g.node.push(proto::NodeProto {
        name: Some(format!("{name}_add")),
        op_type: Some("Add".into()),
        input: vec![e_out, one],
        output: vec![a_out.clone()],
        ..Default::default()
    });
    g.node.push(proto::NodeProto {
        name: Some(format!("{name}_mul1")),
        op_type: Some("Mul".into()),
        input: vec![inp.into(), a_out],
        output: vec![m1_out.clone()],
        ..Default::default()
    });
    g.node.push(proto::NodeProto {
        name: Some(format!("{name}_mul2")),
        op_type: Some("Mul".into()),
        input: vec![m1_out, half],
        output: vec![out.into()],
        ..Default::default()
    });
}

fn add_silu(g: &mut proto::GraphProto, name: &str, inp: &str, out: &str) {
    let s_out = format!("{name}_sig");
    g.node.push(proto::NodeProto {
        name: Some(format!("{name}_sig")),
        op_type: Some("Sigmoid".into()),
        input: vec![inp.into()],
        output: vec![s_out.clone()],
        ..Default::default()
    });
    g.node.push(proto::NodeProto {
        name: Some(format!("{name}_mul")),
        op_type: Some("Mul".into()),
        input: vec![inp.into(), s_out],
        output: vec![out.into()],
        ..Default::default()
    });
}

// ---------------------------------------------------------------------------
// tract-onnx evaluation helper (FP32 or QDQ)
// ---------------------------------------------------------------------------
fn eval_model_tract(
    model_proto: &proto::ModelProto,
    in_shape: &[usize],
    input_f32: &[f32],
) -> Result<(Vec<usize>, Vec<f32>)> {
    let bytes = model_proto.encode_to_vec();
    let mut inf = tract_onnx::onnx()
        .model_for_read(&mut Cursor::new(&bytes))
        .context("tract-onnx failed to parse model for golden eval")?;
    inf.set_input_fact(0, InferenceFact::dt_shape(f32::datum_type(), in_shape))?;
    let runnable = inf.into_typed()?.into_runnable()?;
    let t = Tensor::from_shape(in_shape, input_f32)?;
    let outs = runnable.run(tvec!(t.into()))?;
    let out_tv = &outs[0];
    let shape = out_tv.shape().to_vec();
    let view = out_tv.to_plain_array_view::<f32>()?;
    let data: Vec<f32> = view.iter().copied().collect();
    Ok((shape, data))
}

fn write_f32_bin(path: &Path, data: &[f32]) -> Result<()> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, bytes).with_context(|| format!("write {}", path.display()))
}

// ---------------------------------------------------------------------------
// Compile & emit one test case (float ONNX -> QDQ -> RKNN + FP32/QDQ goldens)
// ---------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)]
fn emit_case(
    name: &str,
    category: &str,
    float_model: proto::ModelProto,
    in_shape: &[usize],
    fp16_io: bool,
    cal_method: CalibMethod,
    target: &TargetSpec,
    out_dir: &Path,
    min_cos_qdq: f32,
    min_cos_fp32: f32,
    custom_input: Option<&[f32]>,
    cal_npy: Option<&Path>,
) -> Result<CaseEntry> {
    let mut rng = Rng::new(0x5a5a_1234 ^ (name.len() as u64));
    let n_in: usize = in_shape.iter().product();
    let test_in: Vec<f32> = match custom_input {
        Some(v) if v.len() == n_in => v.to_vec(),
        _ => rng.rand_vec(n_in, 0.0, 1.0),
    };

    // 1. Evaluate FP32 golden
    let (out_shape, fp32_out) = eval_model_tract(&float_model, in_shape, &test_in)
        .with_context(|| format!("[{name}] FP32 golden eval failed"))?;

    // 2. Quantize float ONNX -> QDQ ModelProto
    let (qdq_model, _calib) =
        quantize_float_onnx(float_model, cal_npy, cal_method, in_shape, None, None, false, false, false)
            .with_context(|| format!("[{name}] PTQ failed"))?;

    // 3. Evaluate QDQ golden
    let (_, qdq_out) = eval_model_tract(&qdq_model, in_shape, &test_in)
        .with_context(|| format!("[{name}] QDQ golden eval failed"))?;

    // 4. Compile QDQ -> RKNN
    let mut graph = load_qdq_proto_to_graph(&qdq_model)
        .with_context(|| format!("[{name}] QDQ -> Graph failed"))?;
    let rknn_path = out_dir.join(format!("{name}.rknn"));
    compile_graph(
        &mut graph,
        target,
        &rknn_path,
        &CompileOptions { fp16_io, ..Default::default() },
    )
    .with_context(|| format!("[{name}] RKNN compile failed"))?;

    write_f32_bin(&out_dir.join(format!("{name}.in.f32")), &test_in)?;
    write_f32_bin(&out_dir.join(format!("{name}.fp32.f32")), &fp32_out)?;
    write_f32_bin(&out_dir.join(format!("{name}.qdq.f32")), &qdq_out)?;

    println!(
        "[gen] {:<34} in={:?} out={:?} fp16_io={}",
        name, in_shape, out_shape, fp16_io
    );
    Ok(CaseEntry {
        name: name.to_string(),
        category: category.to_string(),
        in_shape: in_shape.to_vec(),
        out_shape,
        fp16_io,
        min_cos_qdq,
        min_cos_fp32,
    })
}

// ---------------------------------------------------------------------------
// Synthesize unit-op micro-tests covering every RV1126B F3 hardware path
// ---------------------------------------------------------------------------
fn build_unit_op_cases() -> Vec<(String, proto::ModelProto, Vec<usize>, bool)> {
    let mut rng = Rng::new(0x1126_b001);
    let mut cases = Vec::new();

    // 1. Conv 3x3 s1
    {
        let mut g = proto::GraphProto::default();
        g.input.push(make_value_info("x".into(), &[1, 16, 16, 16], 1));
        g.output.push(make_value_info("y".into(), &[1, 32, 16, 16], 1));
        add_conv(&mut g, &mut rng, "c0", "x", "y", 16, 32, 3, 1, 1, 1);
        cases.push(("op_conv_3x3_s1".into(), make_model(g), vec![1, 16, 16, 16], false));
    }

    // 2. Conv 1x1 pointwise
    {
        let mut g = proto::GraphProto::default();
        g.input.push(make_value_info("x".into(), &[1, 32, 16, 16], 1));
        g.output.push(make_value_info("y".into(), &[1, 64, 16, 16], 1));
        add_conv(&mut g, &mut rng, "c0", "x", "y", 32, 64, 1, 1, 0, 1);
        cases.push(("op_conv_1x1_pw".into(), make_model(g), vec![1, 32, 16, 16], false));
    }

    // 3. Depthwise Conv 3x3 s1 & s2
    for (tag, h, w, st) in [("op_conv_dw_3x3_s1", 16, 16, 1), ("op_conv_dw_3x3_s2", 32, 32, 2)] {
        let mut g = proto::GraphProto::default();
        g.input.push(make_value_info("x".into(), &[1, 32, h, w], 1));
        g.output.push(make_value_info("y".into(), &[1, 32, h / st, w / st], 1));
        add_conv(&mut g, &mut rng, "dw0", "x", "y", 32, 32, 3, st, 1, 32);
        cases.push((tag.into(), make_model(g), vec![1, 32, h, w], false));
    }

    // 4. Tight 3-channel RGB 3x3 s2 (single-task 48x320 AND row-split 640x640)
    for (tag, h, w) in [
        ("op_conv_3x3_s2_tight_rgb_48x320", 48, 320),
        ("op_conv_3x3_s2_tight_rgb_640x640", 640, 640),
    ] {
        let mut g = proto::GraphProto::default();
        g.input.push(make_value_info("x".into(), &[1, 3, h, w], 1));
        g.output.push(make_value_info("y".into(), &[1, 24, h / 2, w / 2], 1));
        add_conv(&mut g, &mut rng, "fc0", "x", "y", 3, 24, 3, 2, 1, 1);
        cases.push((tag.into(), make_model(g), vec![1, 3, h, w], false));
    }

    // 5. Activations: ReLU, SiLU, GELU, HardSigmoid, Sigmoid
    {
        let mut g = proto::GraphProto::default();
        g.input.push(make_value_info("x".into(), &[1, 16, 16, 16], 1));
        g.output.push(make_value_info("y".into(), &[1, 32, 16, 16], 1));
        add_conv(&mut g, &mut rng, "c0", "x", "h0", 16, 32, 3, 1, 1, 1);
        g.node.push(proto::NodeProto {
            name: Some("relu0".into()),
            op_type: Some("Relu".into()),
            input: vec!["h0".into()],
            output: vec!["y".into()],
            ..Default::default()
        });
        cases.push(("op_conv_relu".into(), make_model(g), vec![1, 16, 16, 16], false));
    }
    {
        let mut g = proto::GraphProto::default();
        g.input.push(make_value_info("x".into(), &[1, 16, 16, 16], 1));
        g.output.push(make_value_info("y".into(), &[1, 32, 16, 16], 1));
        add_conv(&mut g, &mut rng, "c0", "x", "h0", 16, 32, 3, 1, 1, 1);
        add_silu(&mut g, "silu0", "h0", "y");
        cases.push(("op_conv_silu".into(), make_model(g), vec![1, 16, 16, 16], false));
    }
    {
        let mut g = proto::GraphProto::default();
        g.input.push(make_value_info("x".into(), &[1, 16, 16, 16], 1));
        g.output.push(make_value_info("y".into(), &[1, 32, 16, 16], 1));
        add_conv(&mut g, &mut rng, "c0", "x", "h0", 16, 32, 3, 1, 1, 1);
        add_gelu(&mut g, "gelu0", "h0", "y");
        cases.push(("op_conv_gelu".into(), make_model(g), vec![1, 16, 16, 16], false));
    }
    {
        let mut g = proto::GraphProto::default();
        g.input.push(make_value_info("x".into(), &[1, 16, 16, 16], 1));
        g.output.push(make_value_info("y".into(), &[1, 32, 16, 16], 1));
        add_conv(&mut g, &mut rng, "c0", "x", "h0", 16, 32, 3, 1, 1, 1);
        g.node.push(proto::NodeProto {
            name: Some("hsig0".into()),
            op_type: Some("HardSigmoid".into()),
            input: vec!["h0".into()],
            output: vec!["y".into()],
            attribute: vec![attr_float("alpha", 0.2), attr_float("beta", 0.5)],
            ..Default::default()
        });
        cases.push(("op_conv_hardsigmoid".into(), make_model(g), vec![1, 16, 16, 16], false));
    }
    {
        let mut g = proto::GraphProto::default();
        g.input.push(make_value_info("x".into(), &[1, 16, 16, 16], 1));
        g.output.push(make_value_info("y".into(), &[1, 32, 16, 16], 1));
        add_conv(&mut g, &mut rng, "c0", "x", "h0", 16, 32, 3, 1, 1, 1);
        g.node.push(proto::NodeProto {
            name: Some("sig0".into()),
            op_type: Some("Sigmoid".into()),
            input: vec!["h0".into()],
            output: vec!["y".into()],
            ..Default::default()
        });
        cases.push(("op_conv_sigmoid".into(), make_model(g), vec![1, 16, 16, 16], false));
    }

    // 6. Multi-LUT switch (SiLU -> GELU -> HardSigmoid): exercises mid-graph LutInit + PC_SYNC
    {
        let mut g = proto::GraphProto::default();
        g.input.push(make_value_info("x".into(), &[1, 16, 16, 16], 1));
        g.output.push(make_value_info("y".into(), &[1, 16, 16, 16], 1));
        add_conv(&mut g, &mut rng, "c0", "x", "h0", 16, 16, 1, 1, 0, 1);
        add_silu(&mut g, "s0", "h0", "h1");
        add_conv(&mut g, &mut rng, "c1", "h1", "h2", 16, 16, 1, 1, 0, 1);
        add_gelu(&mut g, "g0", "h2", "h3");
        add_conv(&mut g, &mut rng, "c2", "h3", "h4", 16, 16, 1, 1, 0, 1);
        g.node.push(proto::NodeProto {
            name: Some("hs0".into()),
            op_type: Some("HardSigmoid".into()),
            input: vec!["h4".into()],
            output: vec!["y".into()],
            attribute: vec![attr_float("alpha", 0.2), attr_float("beta", 0.5)],
            ..Default::default()
        });
        cases.push(("op_conv_multi_lut_switch".into(), make_model(g), vec![1, 16, 16, 16], false));
    }

    // 7. ConvTranspose 2x2 stride 2
    {
        let mut g = proto::GraphProto::default();
        g.input.push(make_value_info("x".into(), &[1, 32, 16, 16], 1));
        g.output.push(make_value_info("y".into(), &[1, 32, 32, 32], 1));
        let w = rng.rand_vec(32 * 32 * 2 * 2, -0.15, 0.15);
        let b = rng.rand_vec(32, -0.05, 0.05);
        g.initializer
            .push(make_f32_tensor("deconv_w".into(), vec![32, 32, 2, 2], &w));
        g.initializer
            .push(make_f32_tensor("deconv_b".into(), vec![32], &b));
        g.node.push(proto::NodeProto {
            name: Some("deconv0".into()),
            op_type: Some("ConvTranspose".into()),
            input: vec!["x".into(), "deconv_w".into(), "deconv_b".into()],
            output: vec!["y".into()],
            attribute: vec![
                attr_ints("kernel_shape", &[2, 2]),
                attr_ints("strides", &[2, 2]),
                attr_ints("pads", &[0, 0, 0, 0]),
            ],
            ..Default::default()
        });
        cases.push(("op_conv_transpose_2x2_s2".into(), make_model(g), vec![1, 32, 16, 16], false));
    }

    // 7b. ConvTranspose 2x2 stride 2 tiled (multi-task, 24ch 160x160 -> 320x320)
    {
        let mut g = proto::GraphProto::default();
        g.input.push(make_value_info("x".into(), &[1, 24, 160, 160], 1));
        g.output.push(make_value_info("y".into(), &[1, 24, 320, 320], 1));
        let w = rng.rand_vec(24 * 24 * 2 * 2, -0.15, 0.15);
        let b = rng.rand_vec(24, -0.05, 0.05);
        g.initializer
            .push(make_f32_tensor("deconv_w".into(), vec![24, 24, 2, 2], &w));
        g.initializer
            .push(make_f32_tensor("deconv_b".into(), vec![24], &b));
        g.node.push(proto::NodeProto {
            name: Some("deconv0".into()),
            op_type: Some("ConvTranspose".into()),
            input: vec!["x".into(), "deconv_w".into(), "deconv_b".into()],
            output: vec!["y".into()],
            attribute: vec![
                attr_ints("kernel_shape", &[2, 2]),
                attr_ints("strides", &[2, 2]),
                attr_ints("pads", &[0, 0, 0, 0]),
            ],
            ..Default::default()
        });
        cases.push((
            "op_conv_transpose_2x2_s2_tiled".into(),
            make_model(g),
            vec![1, 24, 160, 160],
            false,
        ));
    }

    // 7c. ConvTranspose 2x2 s2 (24ch -> 1ch, 320x320 -> 640x640) + Sigmoid
    {
        let mut g = proto::GraphProto::default();
        g.input.push(make_value_info("x".into(), &[1, 24, 320, 320], 1));
        g.output.push(make_value_info("y".into(), &[1, 1, 640, 640], 1));
        let w = rng.rand_vec(24 * 1 * 2 * 2, -0.2, 0.2);
        let b = rng.rand_vec(1, -0.05, 0.05);
        g.initializer
            .push(make_f32_tensor("deconv_w".into(), vec![24, 1, 2, 2], &w));
        g.initializer
            .push(make_f32_tensor("deconv_b".into(), vec![1], &b));
        g.node.push(proto::NodeProto {
            name: Some("deconv0".into()),
            op_type: Some("ConvTranspose".into()),
            input: vec!["x".into(), "deconv_w".into(), "deconv_b".into()],
            output: vec!["h0".into()],
            attribute: vec![
                attr_ints("kernel_shape", &[2, 2]),
                attr_ints("strides", &[2, 2]),
                attr_ints("pads", &[0, 0, 0, 0]),
            ],
            ..Default::default()
        });
        g.node.push(proto::NodeProto {
            name: Some("sig0".into()),
            op_type: Some("Sigmoid".into()),
            input: vec!["h0".into()],
            output: vec!["y".into()],
            ..Default::default()
        });
        cases.push((
            "op_conv_transpose_1ch_sigmoid".into(),
            make_model(g),
            vec![1, 24, 320, 320],
            false,
        ));
    }

    // 7d. Tiled Conv 3x3 s1 (160x160, exercises CBUF row reuse across tasks)
    {
        let mut g = proto::GraphProto::default();
        g.input.push(make_value_info("x".into(), &[1, 48, 160, 160], 1));
        g.output.push(make_value_info("y".into(), &[1, 24, 160, 160], 1));
        add_conv(&mut g, &mut rng, "c0", "x", "y", 48, 24, 3, 1, 1, 1);
        cases.push((
            "op_conv_3x3_s1_tiled".into(),
            make_model(g),
            vec![1, 48, 160, 160],
            false,
        ));
    }

    // 7e. Tiled DWConv 5x5 s1 (160x160, exercises DWConv CBUF tiling)
    {
        let mut g = proto::GraphProto::default();
        g.input.push(make_value_info("x".into(), &[1, 24, 160, 160], 1));
        g.output.push(make_value_info("y".into(), &[1, 24, 160, 160], 1));
        add_conv(&mut g, &mut rng, "dw0", "x", "y", 24, 24, 5, 1, 2, 24);
        cases.push((
            "op_conv_dw_5x5_s1_tiled".into(),
            make_model(g),
            vec![1, 24, 160, 160],
            false,
        ));
    }

    // 8. Residual Add (exercises DPU EW Add + 0x4080 signed offset)
    {
        let mut g = proto::GraphProto::default();
        g.input.push(make_value_info("x".into(), &[1, 32, 16, 16], 1));
        g.output.push(make_value_info("y".into(), &[1, 32, 16, 16], 1));
        add_conv(&mut g, &mut rng, "c0", "x", "h0", 32, 32, 3, 1, 1, 1);
        g.node.push(proto::NodeProto {
            name: Some("add0".into()),
            op_type: Some("Add".into()),
            input: vec!["x".into(), "h0".into()],
            output: vec!["y".into()],
            ..Default::default()
        });
        cases.push(("op_ew_add_residual".into(), make_model(g), vec![1, 32, 16, 16], false));
    }

    // 9. SE-block Mul broadcast (GlobalAvgPool -> Conv1x1+HardSigmoid -> Mul)
    {
        let mut g = proto::GraphProto::default();
        g.input.push(make_value_info("x".into(), &[1, 32, 16, 16], 1));
        g.output.push(make_value_info("y".into(), &[1, 32, 16, 16], 1));
        add_conv(&mut g, &mut rng, "c0", "x", "h0", 32, 32, 3, 1, 1, 1);
        g.node.push(proto::NodeProto {
            name: Some("gap0".into()),
            op_type: Some("GlobalAveragePool".into()),
            input: vec!["h0".into()],
            output: vec!["g0".into()],
            ..Default::default()
        });
        add_conv(&mut g, &mut rng, "se0", "g0", "s0", 32, 32, 1, 1, 0, 1);
        g.node.push(proto::NodeProto {
            name: Some("hs0".into()),
            op_type: Some("HardSigmoid".into()),
            input: vec!["s0".into()],
            output: vec!["w0".into()],
            attribute: vec![attr_float("alpha", 0.2), attr_float("beta", 0.5)],
            ..Default::default()
        });
        g.node.push(proto::NodeProto {
            name: Some("mul0".into()),
            op_type: Some("Mul".into()),
            input: vec!["h0".into(), "w0".into()],
            output: vec!["y".into()],
            ..Default::default()
        });
        cases.push(("op_ew_mul_se_broadcast".into(), make_model(g), vec![1, 32, 16, 16], false));
    }

    // 10. MaxPool 3x3 s2
    {
        let mut g = proto::GraphProto::default();
        g.input.push(make_value_info("x".into(), &[1, 32, 32, 32], 1));
        g.output.push(make_value_info("y".into(), &[1, 32, 16, 16], 1));
        g.node.push(proto::NodeProto {
            name: Some("mp0".into()),
            op_type: Some("MaxPool".into()),
            input: vec!["x".into()],
            output: vec!["y".into()],
            attribute: vec![
                attr_ints("kernel_shape", &[3, 3]),
                attr_ints("strides", &[2, 2]),
                attr_ints("pads", &[1, 1, 1, 1]),
            ],
            ..Default::default()
        });
        cases.push(("op_maxpool_3x3_s2".into(), make_model(g), vec![1, 32, 32, 32], false));
    }

    // 11. Concat aligned (32+32) & unaligned (24+24 -> 1x1 scatter + Add)
    for (tag, c_branch) in [("op_concat_aligned_32_32", 32usize), ("op_concat_unaligned_24_24", 24usize)] {
        let mut g = proto::GraphProto::default();
        g.input.push(make_value_info("x".into(), &[1, 16, 16, 16], 1));
        g.output.push(make_value_info("y".into(), &[1, c_branch * 2, 16, 16], 1));
        add_conv(&mut g, &mut rng, "b0", "x", "h0", 16, c_branch, 1, 1, 0, 1);
        add_conv(&mut g, &mut rng, "b1", "x", "h1", 16, c_branch, 1, 1, 0, 1);
        g.node.push(proto::NodeProto {
            name: Some("cat0".into()),
            op_type: Some("Concat".into()),
            input: vec!["h0".into(), "h1".into()],
            output: vec!["y".into()],
            attribute: vec![attr_int("axis", 1)],
            ..Default::default()
        });
        cases.push((tag.into(), make_model(g), vec![1, 16, 16, 16], false));
    }

    // 12. Resize nearest 2x
    {
        let mut g = proto::GraphProto::default();
        g.input.push(make_value_info("x".into(), &[1, 16, 16, 16], 1));
        g.output.push(make_value_info("y".into(), &[1, 16, 32, 32], 1));
        g.initializer
            .push(make_f32_tensor("scales".into(), vec![4], &[1.0, 1.0, 2.0, 2.0]));
        g.node.push(proto::NodeProto {
            name: Some("rs0".into()),
            op_type: Some("Resize".into()),
            input: vec!["x".into(), String::new(), "scales".into()],
            output: vec!["y".into()],
            attribute: vec![attr_str("mode", "nearest")],
            ..Default::default()
        });
        cases.push(("op_resize_nearest_2x".into(), make_model(g), vec![1, 16, 16, 16], false));
    }

    // 13. FP16 1-ch I/O firstconv + ReLU + Fp16ToI8 + FP16 output
    {
        let mut g = proto::GraphProto::default();
        g.input.push(make_value_info("x".into(), &[1, 1, 64, 64], 1));
        g.output.push(make_value_info("y".into(), &[1, 16, 32, 32], 1));
        add_conv(&mut g, &mut rng, "fc0", "x", "h0_pre", 1, 16, 3, 2, 1, 1);
        g.node.push(proto::NodeProto {
            name: Some("relu0".into()),
            op_type: Some("Relu".into()),
            input: vec!["h0_pre".into()],
            output: vec!["h0".into()],
            ..Default::default()
        });
        add_conv(&mut g, &mut rng, "c1", "h0", "y", 16, 16, 3, 1, 1, 1);
        cases.push(("op_fp16_io_1ch".into(), make_model(g), vec![1, 1, 64, 64], true));
    }

    // Shared input is read-only in both engines. The subsequent Add must
    // wait for both writes, including the final PPU strip.
    {
        let mut g = proto::GraphProto::default();
        let shape = vec![1, 16, 16, 16];
        g.input.push(make_value_info("x".into(), &shape, 1));
        g.output.push(make_value_info("y".into(), &shape, 1));
        add_conv(&mut g, &mut rng, "branch", "x", "left", 16, 16, 1, 1, 0, 1);
        g.node.push(proto::NodeProto {
            name: Some("pool".into()),
            op_type: Some("MaxPool".into()),
            input: vec!["x".into()],
            output: vec!["right".into()],
            attribute: vec![
                attr_ints("kernel_shape", &[3, 3]),
                attr_ints("strides", &[1, 1]),
                attr_ints("pads", &[1, 1, 1, 1]),
            ],
            ..Default::default()
        });
        g.node.push(proto::NodeProto {
            name: Some("join".into()),
            op_type: Some("Add".into()),
            input: vec!["left".into(), "right".into()],
            output: vec!["y".into()],
            ..Default::default()
        });
        cases.push(("op_parallel_read_join".into(), make_model(g), shape, false));
    }

    // Force scratch recycling across a DPU -> PPU -> DPU chain. At 144x144,
    // the four surfaces exceed the allocator's 1 MiB reuse threshold.
    {
        let mut g = proto::GraphProto::default();
        let shape = vec![1, 16, 144, 144];
        g.input.push(make_value_info("x".into(), &shape, 1));
        g.output.push(make_value_info("y".into(), &shape, 1));
        add_conv(&mut g, &mut rng, "producer", "x", "tmp", 16, 16, 1, 1, 0, 1);
        g.node.push(proto::NodeProto {
            name: Some("reader".into()),
            op_type: Some("MaxPool".into()),
            input: vec!["tmp".into()],
            output: vec!["pooled".into()],
            attribute: vec![
                attr_ints("kernel_shape", &[3, 3]),
                attr_ints("strides", &[1, 1]),
                attr_ints("pads", &[1, 1, 1, 1]),
            ],
            ..Default::default()
        });
        add_conv(&mut g, &mut rng, "reuse", "pooled", "y", 16, 16, 1, 1, 0, 1);
        cases.push(("op_cross_engine_reuse".into(), make_model(g), shape, false));
    }

    cases
}

// ---------------------------------------------------------------------------
// Layer-by-layer prefix bisector for real ONNX models
// ---------------------------------------------------------------------------
fn slice_prefix_proto(full: &proto::ModelProto, stop_node_idx: usize) -> proto::ModelProto {
    let mut m = full.clone();
    let g = m.graph.as_mut().unwrap();
    let out_name = g.node[stop_node_idx].output[0].clone();
    g.node.truncate(stop_node_idx + 1);

    // Backward liveness pass: keep only nodes that contribute to `out_name` so
    // dead side-branches don't lack calibration stats during QDQ export.
    let mut needed: HashSet<String> = HashSet::new();
    needed.insert(out_name.clone());
    let mut keep = vec![false; g.node.len()];
    for i in (0..g.node.len()).rev() {
        if g.node[i].output.iter().any(|o| needed.contains(o)) {
            keep[i] = true;
            for inp in &g.node[i].input {
                if !inp.is_empty() {
                    needed.insert(inp.clone());
                }
            }
        }
    }
    let mut idx = 0usize;
    g.node.retain(|_| {
        let k = keep[idx];
        idx += 1;
        k
    });

    let used: HashSet<String> = g.node.iter().flat_map(|n| n.input.iter().cloned()).collect();
    g.initializer.retain(|t| used.contains(t.name()));
    g.output = vec![proto::ValueInfoProto {
        name: Some(out_name),
        ..Default::default()
    }];
    m
}

fn emit_model_layer_prefixes(
    spec_str: &str,
    cal_method: CalibMethod,
    target: &TargetSpec,
    out_dir: &Path,
    max_prefixes: usize,
    custom_input: Option<&[f32]>,
    cal_npy: Option<&Path>,
) -> Result<Vec<CaseEntry>> {
    // Format: PATH:N,C,H,W:STEP[:MIN_NODE]
    let parts: Vec<&str> = spec_str.split(':').collect();
    if parts.len() != 3 && parts.len() != 4 {
        return Err(anyhow!(
            "Invalid --model '{}'; expected PATH:N,C,H,W:STEP[:MIN_NODE]",
            spec_str
        ));
    }
    let model_path = Path::new(parts[0]);
    let in_shape: Vec<usize> = parts[1]
        .split(',')
        .map(|d| d.parse::<usize>().context("Invalid shape dim"))
        .collect::<Result<Vec<_>>>()?;
    let step: usize = parts[2].parse().context("Invalid layer step")?;
    let min_node: usize = if parts.len() == 4 {
        parts[3].parse().context("Invalid min_node")?
    } else {
        0
    };

    let stem = model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .replace(|c: char| !c.is_ascii_alphanumeric(), "_");

    let raw = std::fs::read(model_path)?;
    let mut float_model = proto::ModelProto::decode(raw.as_slice())?;
    prepare_static_onnx(&mut float_model, Some(&in_shape))?;

    let g = float_model.graph.as_ref().unwrap();
    let mut checkpoints: Vec<usize> = Vec::new();
    let mut compute_cnt = 0usize;
    for (idx, n) in g.node.iter().enumerate() {
        // Avoid cutting in the middle of a 5-node GELU (Div->Erf->Add->Mul->Mul) or HardSwish.
        let prev_is_erf = idx > 0 && g.node[idx - 1].op_type() == "Erf";
        let next_is_erf = idx + 1 < g.node.len() && g.node[idx + 1].op_type() == "Erf";
        let is_gelu_out = n.op_type() == "Mul"
            && idx >= 4
            && g.node[idx - 3].op_type() == "Erf";
        if (!prev_is_erf
            && !next_is_erf
            && matches!(
                n.op_type(),
                "Conv" | "ConvTranspose" | "Concat" | "MaxPool" | "Relu"
            ))
            || is_gelu_out
        {
            compute_cnt += 1;
            if idx >= min_node && compute_cnt % step == 0 {
                checkpoints.push(idx);
            }
        }
    }
    let last_idx = g.node.len() - 1;
    if checkpoints.last().copied() != Some(last_idx) {
        checkpoints.push(last_idx);
    }

    if max_prefixes > 0 && checkpoints.len() > max_prefixes {
        checkpoints.truncate(max_prefixes);
    }
    let mut entries = Vec::new();
    for (ci, &stop_idx) in checkpoints.iter().enumerate() {
        let is_full = stop_idx == last_idx;
        let case_name = if is_full {
            format!("layer_{stem}_full")
        } else {
            format!("layer_{stem}_p{:02}_n{:03}", ci + 1, stop_idx)
        };
        let sub = slice_prefix_proto(&float_model, stop_idx);
        match emit_case(
            &case_name,
            "layer_prefix",
            sub,
            &in_shape,
            false,
            cal_method,
            target,
            out_dir,
            0.985,
            0.90,
            custom_input,
            cal_npy,
        ) {
            Ok(e) => entries.push(e),
            Err(err) => {
                eprintln!("[gen] WARN skipping prefix {case_name}: {err:#}");
            }
        }
    }
    Ok(entries)
}

fn write_manifest(out_dir: &Path, cases: &[CaseEntry]) -> Result<()> {
    let entries: Vec<_> = cases.iter().map(|c| {
        serde_json::json!({
            "name": c.name,
            "category": c.category,
            "rknn": format!("{}.rknn", c.name),
            "input": format!("{}.in.f32", c.name),
            "fp32_golden": format!("{}.fp32.f32", c.name),
            "qdq_golden": format!("{}.qdq.f32", c.name),
            "in_shape": c.in_shape,
            "out_shape": c.out_shape,
            "fp16_io": c.fp16_io,
            "min_cos_qdq": (f64::from(c.min_cos_qdq) * 1e4).round_ties_even() / 1e4,
            "min_cos_fp32": (f64::from(c.min_cos_fp32) * 1e4).round_ties_even() / 1e4,
        })
    }).collect();
    let manifest = serde_json::json!({ "cases": entries });
    std::fs::write(out_dir.join("manifest.json"), serde_json::to_vec_pretty(&manifest)?)?;
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let target = TargetSpec::from_name(&cli.soc)?;
    std::fs::create_dir_all(&cli.out_dir)?;

    let custom_in: Option<Vec<f32>> = match &cli.input_f32 {
        Some(p) => {
            let bytes = std::fs::read(p)?;
            Some(
                bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect(),
            )
        }
        None => None,
    };

    let mut all_cases = Vec::new();
    if !cli.skip_unit_ops {
        for (name, model, in_shape, fp16_io) in build_unit_op_cases() {
            let entry = emit_case(
                &name,
                "unit_op",
                model,
                &in_shape,
                fp16_io,
                cli.cal_method,
                &target,
                &cli.out_dir,
                0.990,
                0.950,
                None,
                None,
            )?;
            all_cases.push(entry);
        }
    }

    for mspec in &cli.models {
        let mut prefix_cases = emit_model_layer_prefixes(
            mspec,
            cli.cal_method,
            &target,
            &cli.out_dir,
            cli.max_prefixes,
            custom_in.as_deref(),
            cli.cal_npy.as_deref(),
        )?;
        all_cases.append(&mut prefix_cases);
    }

    write_manifest(&cli.out_dir, &all_cases)?;
    println!(
        "[gen_verify_suite] Generated {} test cases in {}",
        all_cases.len(),
        cli.out_dir.display()
    );
    Ok(())
}
