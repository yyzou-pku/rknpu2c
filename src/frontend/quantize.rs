//! In-process CPython bridge via `pyo3` to official `onnxruntime.quantization`.
//! Only invoked when the input ONNX model is unquantized float.

use anyhow::{Context, Result};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyModule};
use std::path::Path;

pub fn quantize_float_onnx_inprocess(
    in_path: &Path,
    out_qdq_path: &Path,
    cal_npy: Option<&Path>,
    in_name: &str,
    in_shape: &[usize],
    override_shape: Option<&[usize]>,
) -> Result<()> {
    Python::with_gil(|py| -> PyResult<()> {
        let quant = PyModule::import_bound(py, "onnxruntime.quantization")?;
        let onnx_mod = PyModule::import_bound(py, "onnx")?;
        let np = PyModule::import_bound(py, "numpy")?;

        let ns = PyDict::new_bound(py);
        ns.set_item("CalibrationDataReader", quant.getattr("CalibrationDataReader")?)?;
        ns.set_item("onnx", &onnx_mod)?;
        ns.set_item("np", np)?;

        py.run_bound(
            r#"
def _prepare_static_onnx(in_path, out_static_path, override_shape):
    m = onnx.load(in_path)
    g = m.graph
    has_dyn = any(
        d.dim_value <= 0 for d in g.input[0].type.tensor_type.shape.dim
    )
    has_cleanable = any(
        n.op_type in ("Identity", "BatchNormalization", "ConvTranspose")
        for n in g.node
    )
    if override_shape is None and not has_dyn and not has_cleanable:
        return in_path

    for op in m.opset_import:
        if (op.domain == "" or op.domain == "ai.onnx") and op.version < 13:
            op.version = 13
    if override_shape is not None:
        for i, d in enumerate(override_shape):
            dim = g.input[0].type.tensor_type.shape.dim[i]
            dim.ClearField("dim_param")
            dim.dim_value = int(d)

    # 1. Strip Identity nodes
    alias = {}
    new_nodes = []
    for n in g.node:
        for idx, inp in enumerate(n.input):
            if inp in alias:
                n.input[idx] = alias[inp]
        if n.op_type == "Identity":
            alias[n.output[0]] = n.input[0]
            continue
        new_nodes.append(n)
    del g.node[:]
    g.node.extend(new_nodes)
    for out in g.output:
        if out.name in alias:
            out.name = alias[out.name]

    # 2. Fold Conv + BatchNormalization and ConvTranspose + Add(const [1,C,1,1])
    inits = {t.name: t for t in g.initializer}
    users = {}
    for n in g.node:
        for inp in n.input:
            users.setdefault(inp, []).append(n)

    dead = set()
    for n in list(g.node):
        if id(n) in dead:
            continue
        if n.op_type == "Conv" and len(users.get(n.output[0], [])) == 1:
            u = users[n.output[0]][0]
            if u.op_type == "BatchNormalization" and all(x in inits for x in u.input[1:]):
                w = onnx.numpy_helper.to_array(inits[n.input[1]]).astype(np.float32)
                oc = w.shape[0]
                b = (
                    onnx.numpy_helper.to_array(inits[n.input[2]]).astype(np.float32)
                    if len(n.input) > 2 and n.input[2] in inits
                    else np.zeros(oc, dtype=np.float32)
                )
                gamma = onnx.numpy_helper.to_array(inits[u.input[1]]).astype(np.float32)
                beta = onnx.numpy_helper.to_array(inits[u.input[2]]).astype(np.float32)
                mean = onnx.numpy_helper.to_array(inits[u.input[3]]).astype(np.float32)
                var = onnx.numpy_helper.to_array(inits[u.input[4]]).astype(np.float32)
                eps = 1e-5
                for a in u.attribute:
                    if a.name == "epsilon":
                        eps = a.f
                scale = gamma / np.sqrt(var + eps)
                w_new = w * scale.reshape(oc, 1, 1, 1)
                b_new = (b - mean) * scale + beta
                w_name = n.input[1] + "_bnf"
                b_name = n.name + "_bnf_b"
                g.initializer.append(onnx.numpy_helper.from_array(w_new.astype(np.float32), w_name))
                g.initializer.append(onnx.numpy_helper.from_array(b_new.astype(np.float32), b_name))
                n.input[1] = w_name
                if len(n.input) > 2:
                    n.input[2] = b_name
                else:
                    n.input.append(b_name)
                n.output[0] = u.output[0]
                dead.add(id(u))
        elif n.op_type in ("Conv", "ConvTranspose") and len(n.input) == 2 and len(users.get(n.output[0], [])) == 1:
            u = users[n.output[0]][0]
            if u.op_type == "Add":
                other = u.input[1] if u.input[0] == n.output[0] else u.input[0]
                if other in inits:
                    b_arr = onnx.numpy_helper.to_array(inits[other]).astype(np.float32).reshape(-1)
                    b_name = n.name + "_folded_b"
                    g.initializer.append(onnx.numpy_helper.from_array(b_arr, b_name))
                    n.input.append(b_name)
                    n.output[0] = u.output[0]
                    dead.add(id(u))

    if dead:
        kept = [n for n in g.node if id(n) not in dead]
        del g.node[:]
        g.node.extend(kept)

    m = onnx.shape_inference.infer_shapes(m)
    onnx.save(m, out_static_path)
    return out_static_path

class _InProcCalReader(CalibrationDataReader):
    def __init__(self, in_name, shape, cal_npy):
        if cal_npy:
            arr = np.load(cal_npy).astype(np.float32)
            samples = [arr[i:i+1] for i in range(arr.shape[0])] if arr.ndim == 4 else [arr]
        else:
            n, c, h, w = [int(d) if d > 0 else 1 for d in shape]
            rng = np.random.RandomState(42)
            n_rand = 4 if (h * w >= 200000) else 16
            n_pat = 2 if (h * w >= 200000) else 8
            n_norm = 2 if (h * w >= 200000) else 8
            samples = [rng.uniform(0.0, 1.0, (n, c, h, w)).astype(np.float32) for _ in range(n_rand)]
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) / max(h - 1, 1)
            for k in range(n_pat):
                pat = (0.5 + 0.5 * np.sin((k + 1) * 3.14 * xx) * np.cos((k + 1) * 3.14 * yy)).astype(np.float32)
                samples.append(np.broadcast_to(pat[None, None, :, :], (n, c, h, w)).copy())
            for _ in range(n_norm):
                samples.append(np.clip(rng.normal(0.5, 0.25, (n, c, h, w)), 0.0, 1.0).astype(np.float32))
        self._iter = iter([{in_name: s} for s in samples])
    def get_next(self):
        return next(self._iter, None)
"#,
            Some(&ns),
            None,
        )?;

        let static_path = format!("{}.static.onnx", out_qdq_path.display());
        let ov_arg: Option<Vec<usize>> = override_shape.map(|s| s.to_vec());
        let effective_in: String = ns
            .get_item("_prepare_static_onnx")?
            .unwrap()
            .call1((in_path.to_string_lossy().as_ref(), static_path.as_str(), ov_arg))?
            .extract()?;

        let prep_path = format!("{}.prep.onnx", out_qdq_path.display());
        let prep_kwargs = PyDict::new_bound(py);
        prep_kwargs.set_item("skip_symbolic_shape", true)?;
        quant.getattr("quant_pre_process")?.call(
            (effective_in.as_str(), prep_path.as_str()),
            Some(&prep_kwargs),
        )?;

        let cal_arg = cal_npy
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();
        let reader = ns
            .get_item("_InProcCalReader")?
            .unwrap()
            .call1((in_name, in_shape.to_vec(), cal_arg))?;

        let extra = PyDict::new_bound(py);
        extra.set_item("ActivationSymmetric", false)?;
        extra.set_item("WeightSymmetric", true)?;
        extra.set_item("CalibMovingAverage", false)?;

        let q_kwargs = PyDict::new_bound(py);
        q_kwargs.set_item("quant_format", quant.getattr("QuantFormat")?.getattr("QDQ")?)?;
        q_kwargs.set_item("per_channel", true)?;
        q_kwargs.set_item("activation_type", quant.getattr("QuantType")?.getattr("QInt8")?)?;
        q_kwargs.set_item("weight_type", quant.getattr("QuantType")?.getattr("QInt8")?)?;
        q_kwargs.set_item(
            "calibrate_method",
            quant.getattr("CalibrationMethod")?.getattr("Percentile")?,
        )?;
        q_kwargs.set_item("extra_options", extra)?;

        quant.getattr("quantize_static")?.call(
            (prep_path.as_str(), out_qdq_path.to_string_lossy().as_ref(), reader),
            Some(&q_kwargs),
        )?;

        // Run official ONNX shape inference so the saved QDQ file contains full value_info shapes.
        let m = onnx_mod.call_method1("load", (out_qdq_path.to_string_lossy().as_ref(),))?;
        let inferred = onnx_mod
            .getattr("shape_inference")?
            .call_method1("infer_shapes", (m,))?;
        onnx_mod.call_method1("save", (inferred, out_qdq_path.to_string_lossy().as_ref()))?;

        let _ = std::fs::remove_file(&prep_path);
        if effective_in == static_path {
            let _ = std::fs::remove_file(&static_path);
        }
        Ok(())
    })
    .context("In-process onnxruntime.quantization failed")
}
