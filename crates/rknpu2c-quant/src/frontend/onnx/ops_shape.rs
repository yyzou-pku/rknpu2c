// SPDX-License-Identifier: AGPL-3.0-only
//! Shape, view, slice, gather, split, concat, transpose, pad, and resize ONNX -> `Graph IR` importers.
//! Pure 1-to-1 ingestion: all N-D view/layout/multi-head/window lowering happens in `NdTo4dPass`.

use super::ctx::ImportCtx;
use super::proto;
use super::proto_util::*;
use crate::ir::graph::{GraphOp, ResizeCoordMode, TensorId, TensorRole};
use anyhow::{bail, Result};

impl<'a> ImportCtx<'a> {
    pub(super) fn emit_shape_op(&mut self, n: &proto::NodeProto, node_name: String) -> Result<bool> {
        let ot = n.op_type();
        match ot {
            "Pad" => {
                let x_name = self.resolve_alias(&n.input[0]);
                let pads: Vec<i64> = if let Some(p_in) = n.input.get(1).filter(|s| !s.is_empty()) {
                    self.inits
                        .get(p_in.as_str())
                        .copied()
                        .map(|tp| extract_ints(tp).into_iter().map(|v| v as i64).collect())
                        .unwrap_or_default()
                } else {
                    attr_ints(n, "pads", &[])
                };
                if !pads.is_empty() && pads.iter().all(|&p| p == 0) {
                    self.alias_map.insert(self.canonical_act(&n.output[0]), x_name);
                } else {
                    let (x, y) = self.unary_io(n)?;
                    self.graph.emit_pad(node_name, x, y, pads);
                }
            }
            "Flatten" | "Reshape" | "Squeeze" | "Unsqueeze" => {
                let out_raw = &n.output[0];
                let out_cname = self.canonical_act(out_raw);
                let out_sh = self
                    .shapes
                    .get(out_cname.as_str())
                    .or_else(|| self.shapes.get(out_raw.as_str()))
                    .cloned()
                    .unwrap_or_default();
                let x = self.act_in(&n.input[0])?;
                let y = self.act_out_or(out_raw, x)?;
                if !out_sh.is_empty() {
                    self.graph.tensors[y.0].shape = out_sh.clone();
                }
                self.graph.emit_reshape(node_name, x, y, out_sh);
            }
            "Slice" => {
                let starts: Vec<i64> = n
                    .input
                    .get(1)
                    .and_then(|s| self.inits.get(s.as_str()))
                    .map(|tp| extract_ints(tp).into_iter().map(|v| v as i64).collect())
                    .unwrap_or_else(|| attr_ints(n, "starts", &[0]));
                let ends: Vec<i64> = n
                    .input
                    .get(2)
                    .and_then(|s| self.inits.get(s.as_str()))
                    .map(|tp| extract_ints(tp).into_iter().map(|v| v as i64).collect())
                    .unwrap_or_else(|| attr_ints(n, "ends", &[1]));
                let axes: Vec<i64> = n
                    .input
                    .get(3)
                    .and_then(|s| self.inits.get(s.as_str()))
                    .map(|tp| extract_ints(tp).into_iter().map(|v| v as i64).collect())
                    .unwrap_or_else(|| attr_ints(n, "axes", &[0]));
                let steps: Vec<i64> = n
                    .input
                    .get(4)
                    .and_then(|s| self.inits.get(s.as_str()))
                    .map(|tp| extract_ints(tp).into_iter().map(|v| v as i64).collect())
                    .unwrap_or_else(|| vec![1; starts.len()]);
                let (x, y) = self.unary_io(n)?;
                self.graph.emit_slice(node_name, x, y, starts, ends, axes, steps);
            }
            "Cast" | "Identity" => {
                let out_cname = self.canonical_act(&n.output[0]);
                let resolved = self.resolve_alias(&n.input[0]);
                self.alias_map.insert(out_cname, resolved);
            }
            "Constant" => {}
            "Expand" => {
                bail!("Unsupported dynamic Expand node {node_name} (constant Expand should be folded by const_fold)");
            }
            "Gather" => {
                let raw_axis = attr_int(n, "axis", 0) as i32;
                let (indices, idx_shape) = n
                    .input
                    .get(1)
                    .and_then(|s| self.inits.get(s.as_str()))
                    .map(|tp| {
                        (
                            extract_ints(tp).into_iter().map(|v| v as i64).collect::<Vec<_>>(),
                            tp.dims.iter().map(|&d| d as usize).collect::<Vec<_>>(),
                        )
                    })
                    .unwrap_or_default();
                let (x, y) = self.unary_io(n)?;
                self.graph.emit_gather(node_name, x, y, raw_axis, indices, idx_shape);
            }
            "Split" => {
                let x = self.act_in(&n.input[0])?;
                let raw_axis = attr_int(n, "axis", 0) as i32;
                let splits: Vec<usize> = if let Some(sp_in) = n.input.get(1).filter(|s| !s.is_empty()) {
                    self.inits
                        .get(sp_in.as_str())
                        .map(|tp| extract_ints(tp).into_iter().map(|v| v as usize).collect())
                        .unwrap_or_default()
                } else {
                    attr_ints(n, "split", &[]).into_iter().map(|v| v as usize).collect()
                };
                let mut outs = Vec::with_capacity(n.output.len());
                for out_raw in &n.output {
                    outs.push(self.act_out_or(out_raw, x)?);
                }
                self.graph.add_node(node_name, GraphOp::Split { axis: raw_axis, splits }, vec![x], outs);
            }
            "Transpose" => {
                let perm: Vec<usize> = attr_ints(n, "perm", &[])
                    .into_iter()
                    .map(|v| v as usize)
                    .collect();
                let (x, y) = self.unary_io(n)?;
                self.graph.add_node(node_name, GraphOp::Transpose { perm }, vec![x], vec![y]);
            }
            "Concat" => {
                let raw_axis = attr_int(n, "axis", 1) as i32;
                let mut ins: Vec<TensorId> = Vec::with_capacity(n.input.len());
                let mut first_act: Option<TensorId> = None;
                for (ii, inp) in n.input.iter().enumerate() {
                    if let Some((cv, cd)) = self.resolve_const_f32_with_shape(inp) {
                        ins.push(self.add_const_f32_shaped(format!("{node_name}_c{ii}"), cd, &cv));
                    } else {
                        let t = self.act_in(inp)?;
                        if first_act.is_none() {
                            first_act = Some(t);
                        }
                        ins.push(t);
                    }
                }
                let y = if let Some(fa) = first_act {
                    self.act_out_or(&n.output[0], fa)?
                } else {
                    self.act_out(&n.output[0])?
                };
                self.graph.add_node(node_name, GraphOp::Concat { axis: raw_axis }, ins, vec![y]);
            }
            "Resize" => {
                let x_name = self.resolve_alias(&n.input[0]);
                let x = self.get_act(&x_name, TensorRole::Intermediate)?;
                let out_cname = self.canonical_act(&n.output[0]);
                let xsh = self.graph.tensors[x.0].shape.clone();
                let mut ysh = self
                    .shapes
                    .get(out_cname.as_str())
                    .or_else(|| self.shapes.get(n.output[0].as_str()))
                    .cloned()
                    .unwrap_or_default();
                if ysh.is_empty() && xsh.len() == 4 {
                    if let Some(sizes_tp) =
                        n.input.get(3).filter(|s| !s.is_empty()).and_then(|s| self.inits.get(s.as_str()))
                    {
                        let sz = extract_ints(sizes_tp);
                        if sz.len() == 4 && sz.iter().all(|&d| d > 0) {
                            ysh = sz.into_iter().map(|d| d as usize).collect();
                        }
                    } else if let Some(scales_tp) =
                        n.input.get(2).filter(|s| !s.is_empty()).and_then(|s| self.inits.get(s.as_str()))
                    {
                        let sc = extract_floats(scales_tp);
                        if sc.len() == 4 && sc.iter().all(|&s| s.is_finite() && s > 0.0) {
                            ysh = xsh
                                .iter()
                                .zip(sc.iter())
                                .map(|(&d, &s)| ((d as f32) * s).floor() as usize)
                                .collect();
                        }
                    }
                }
                if !xsh.is_empty() && xsh == ysh {
                    self.alias_map.insert(out_cname, x_name);
                    return Ok(true);
                }
                if xsh.len() != 4 || ysh.len() != 4 {
                    bail!("Unsupported Resize tensor rank in {node_name}: in={xsh:?}, out={ysh:?}");
                }
                if xsh[0] != ysh[0] || xsh[1] != ysh[1] {
                    bail!("Unsupported non-spatial Resize in {node_name}: in={xsh:?}, out={ysh:?}");
                }
                if xsh[2] == 0
                    || xsh[3] == 0
                    || ysh[2] < xsh[2]
                    || ysh[3] < xsh[3]
                    || ysh[2] % xsh[2] != 0
                    || ysh[3] % xsh[3] != 0
                {
                    bail!(
                        "Unsupported non-integral or downsampling Resize in {node_name}: in={xsh:?}, out={ysh:?}"
                    );
                }
                let sh = (ysh[2] / xsh[2]) as u32;
                let sw = (ysh[3] / xsh[3]) as u32;
                let antialias = attr_int(n, "antialias", 0);
                let exclude_outside = attr_int(n, "exclude_outside", 0);
                if antialias != 0 || exclude_outside != 0 {
                    bail!(
                        "Unsupported Resize attributes in {node_name}: antialias={antialias}, exclude_outside={exclude_outside}"
                    );
                }
                let axes = attr_ints(n, "axes", &[]);
                if !axes.is_empty() && axes != [2, 3] && axes != [-2, -1] {
                    bail!("Unsupported Resize axes={axes:?} in {node_name}");
                }
                let mode = attr_str(n, "mode").unwrap_or("nearest");
                let coord_mode = attr_str(n, "coordinate_transformation_mode").unwrap_or("half_pixel");
                let nearest_mode = attr_str(n, "nearest_mode").unwrap_or("round_prefer_floor");

                let is_factorable_scale = |mut s: u32| -> bool {
                    if s == 0 {
                        return false;
                    }
                    for f in [8u32, 7, 6, 5, 4, 3, 2] {
                        while s % f == 0 {
                            s /= f;
                        }
                    }
                    s == 1
                };
                let is_1x1_broadcast = xsh[2] == 1 && xsh[3] == 1;
                let op = match mode {
                    "nearest" => {
                        let scale_ok = (sh > 1 || sw > 1)
                            && is_factorable_scale(sh)
                            && is_factorable_scale(sw);
                        // Pixel duplication `y[i] = x[floor(i / s)]` matches:
                        // - any mode when input spatial shape is 1x1 (constant spatial broadcast)
                        // - `asymmetric` + `floor` for any integer scale `s >= 1`
                        // - `asymmetric` + `round_prefer_floor` for `s in {1, 2}` (`round_prefer_floor(0.5) == 0`)
                        // - `half_pixel` / `pytorch_half_pixel` + `round_prefer_floor` / `round_prefer_ceil`
                        //   for any integer scale `s >= 1` (since `|(2r + 1 - s) / (2s)| < 0.5` strictly)
                        let mode_ok = is_1x1_broadcast
                            || match (coord_mode, nearest_mode) {
                                ("asymmetric", "floor") => true,
                                ("asymmetric", "round_prefer_floor") => sh <= 2 && sw <= 2,
                                (
                                    "half_pixel" | "pytorch_half_pixel",
                                    "round_prefer_floor" | "round_prefer_ceil",
                                ) => true,
                                _ => false,
                            };
                        if !scale_ok || !mode_ok {
                            bail!(
                                "Unsupported Resize nearest configuration in {node_name}: scale=[{sh},{sw}], coord_mode={coord_mode}, nearest_mode={nearest_mode}"
                            );
                        }
                        GraphOp::ResizeNearest { scale_h: sh, scale_w: sw }
                    }
                    "linear" => {
                        // Bilinear interpolation of a 1x1 spatial map is exact constant replication.
                        if is_1x1_broadcast
                            && (sh > 1 || sw > 1)
                            && is_factorable_scale(sh)
                            && is_factorable_scale(sw)
                        {
                            GraphOp::ResizeNearest { scale_h: sh, scale_w: sw }
                        } else {
                            let bilinear_coord = match (coord_mode, sh, sw) {
                                ("half_pixel" | "pytorch_half_pixel", 2, 2)
                                | ("half_pixel" | "pytorch_half_pixel", 4, 4)
                                | ("half_pixel" | "pytorch_half_pixel", 8, 8) => {
                                    Some(ResizeCoordMode::HalfPixel)
                                }
                                ("asymmetric", 2, 2) => Some(ResizeCoordMode::Asymmetric),
                                _ => None,
                            };
                            let Some(cm) = bilinear_coord else {
                                bail!(
                                    "Unsupported Resize linear configuration in {node_name}: scale=[{sh},{sw}], coord_mode={coord_mode}"
                                );
                            };
                            GraphOp::ResizeBilinear { scale_h: sh, scale_w: sw, coord_mode: cm }
                        }
                    }
                    other => {
                        bail!("Unsupported Resize mode '{other}' in {node_name}");
                    }
                };
                let y = self.act_out_or(&n.output[0], x)?;
                if self.graph.tensors[y.0].shape.is_empty() {
                    self.graph.tensors[y.0].shape = ysh;
                }
                self.graph.add_node(node_name, op, vec![x], vec![y]);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{load_onnx, proto, LoadOptions};
    use crate::ir::graph::{GraphOp, ResizeCoordMode};
    use prost::Message;

    fn make_str_attr(name: &str, val: &str) -> proto::AttributeProto {
        proto::AttributeProto {
            name: Some(name.into()),
            r#type: Some(3), // STRING
            s: Some(val.as_bytes().to_vec()),
            ..Default::default()
        }
    }

    fn make_vi(name: &str, dims: &[i64]) -> proto::ValueInfoProto {
        proto::ValueInfoProto {
            name: Some(name.into()),
            r#type: Some(proto::TypeProto {
                value: Some(proto::type_proto::Value::TensorType(
                    proto::type_proto::Tensor {
                        elem_type: Some(1), // FLOAT
                        shape: Some(proto::TensorShapeProto {
                            dim: dims
                                .iter()
                                .map(|&d| proto::tensor_shape_proto::Dimension {
                                    value: Some(
                                        proto::tensor_shape_proto::dimension::Value::DimValue(d),
                                    ),
                                    ..Default::default()
                                })
                                .collect(),
                        }),
                    },
                )),
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    fn import_resize(
        in_shape: &[i64],
        out_shape: &[i64],
        mode: &str,
        coord_mode: Option<&str>,
        nearest_mode: Option<&str>,
    ) -> anyhow::Result<crate::ir::graph::Graph> {
        let scales = vec![
            out_shape[0] as f32 / in_shape[0] as f32,
            out_shape[1] as f32 / in_shape[1] as f32,
            out_shape[2] as f32 / in_shape[2] as f32,
            out_shape[3] as f32 / in_shape[3] as f32,
        ];
        let scales_tp = proto::TensorProto {
            name: Some("scales".into()),
            dims: vec![4],
            data_type: Some(1),
            float_data: scales,
            ..Default::default()
        };
        let mut attrs = vec![make_str_attr("mode", mode)];
        if let Some(cm) = coord_mode {
            attrs.push(make_str_attr("coordinate_transformation_mode", cm));
        }
        if let Some(nm) = nearest_mode {
            attrs.push(make_str_attr("nearest_mode", nm));
        }
        let node = proto::NodeProto {
            name: Some("resize_0".into()),
            op_type: Some("Resize".into()),
            input: vec!["x".into(), String::new(), "scales".into()],
            output: vec!["y".into()],
            attribute: attrs,
            ..Default::default()
        };
        let model = proto::ModelProto {
            ir_version: Some(7),
            opset_import: vec![proto::OperatorSetIdProto {
                domain: Some(String::new()),
                version: Some(13),
            }],
            graph: Some(proto::GraphProto {
                name: Some("resize_test".into()),
                node: vec![node],
                initializer: vec![scales_tp],
                input: vec![make_vi("x", in_shape)],
                output: vec![make_vi("y", out_shape)],
                ..Default::default()
            }),
            ..Default::default()
        };
        let path = std::env::temp_dir().join(format!(
            "rknpu2c_resize_test_{}_{:?}_{:?}_{:?}.onnx",
            mode, coord_mode, nearest_mode, out_shape
        ));
        std::fs::write(&path, model.encode_to_vec())?;
        let res = load_onnx(&path, &LoadOptions::default());
        let _ = std::fs::remove_file(&path);
        res
    }

    #[test]
    fn resize_import_accepts_exact_modes_and_rejects_unsupported() {
        // Supported nearest modes
        let g = import_resize(&[1, 8, 4, 4], &[1, 8, 8, 8], "nearest", Some("half_pixel"), Some("round_prefer_floor")).unwrap();
        assert!(matches!(g.node(g.live_node_ids()[0]).op, GraphOp::ResizeNearest { scale_h: 2, scale_w: 2 }));

        let g = import_resize(&[1, 8, 4, 4], &[1, 8, 16, 16], "nearest", Some("asymmetric"), Some("floor")).unwrap();
        assert!(matches!(g.node(g.live_node_ids()[0]).op, GraphOp::ResizeNearest { scale_h: 4, scale_w: 4 }));

        let g = import_resize(&[1, 8, 4, 4], &[1, 8, 8, 8], "nearest", Some("asymmetric"), Some("round_prefer_floor")).unwrap();
        assert!(matches!(g.node(g.live_node_ids()[0]).op, GraphOp::ResizeNearest { scale_h: 2, scale_w: 2 }));

        // Supported linear modes -> ResizeBilinear
        let g = import_resize(&[1, 8, 4, 4], &[1, 8, 8, 8], "linear", Some("half_pixel"), None).unwrap();
        assert!(matches!(
            g.node(g.live_node_ids()[0]).op,
            GraphOp::ResizeBilinear { scale_h: 2, scale_w: 2, coord_mode: ResizeCoordMode::HalfPixel }
        ));

        let g = import_resize(&[1, 8, 4, 4], &[1, 8, 16, 16], "linear", Some("pytorch_half_pixel"), None).unwrap();
        assert!(matches!(
            g.node(g.live_node_ids()[0]).op,
            GraphOp::ResizeBilinear { scale_h: 4, scale_w: 4, coord_mode: ResizeCoordMode::HalfPixel }
        ));

        let g = import_resize(&[1, 8, 4, 4], &[1, 8, 8, 8], "linear", Some("asymmetric"), None).unwrap();
        assert!(matches!(
            g.node(g.live_node_ids()[0]).op,
            GraphOp::ResizeBilinear { scale_h: 2, scale_w: 2, coord_mode: ResizeCoordMode::Asymmetric }
        ));

        // Anisotropic nearest & 1x1 linear broadcast & 8x half_pixel linear
        let g = import_resize(&[1, 8, 4, 4], &[1, 8, 8, 16], "nearest", Some("asymmetric"), Some("floor")).unwrap();
        assert!(matches!(g.node(g.live_node_ids()[0]).op, GraphOp::ResizeNearest { scale_h: 2, scale_w: 4 }));

        let g = import_resize(&[1, 16, 1, 1], &[1, 16, 16, 32], "linear", Some("half_pixel"), None).unwrap();
        assert!(matches!(g.node(g.live_node_ids()[0]).op, GraphOp::ResizeNearest { scale_h: 16, scale_w: 32 }));

        let g = import_resize(&[1, 8, 2, 4], &[1, 8, 16, 32], "linear", Some("half_pixel"), None).unwrap();
        assert!(matches!(
            g.node(g.live_node_ids()[0]).op,
            GraphOp::ResizeBilinear { scale_h: 8, scale_w: 8, coord_mode: ResizeCoordMode::HalfPixel }
        ));

        // Unsupported nearest / linear / cubic modes must error loudly
        assert!(import_resize(&[1, 8, 4, 4], &[1, 8, 8, 8], "nearest", Some("half_pixel"), Some("floor")).is_err());
        assert!(import_resize(&[1, 8, 4, 4], &[1, 8, 8, 8], "nearest", Some("asymmetric"), Some("ceil")).is_err());
        assert!(import_resize(&[1, 8, 4, 4], &[1, 8, 16, 16], "nearest", Some("asymmetric"), Some("round_prefer_floor")).is_err());
        assert!(import_resize(&[1, 8, 4, 4], &[1, 8, 8, 8], "nearest", Some("align_corners"), Some("round_prefer_floor")).is_err());
        assert!(import_resize(&[1, 8, 4, 4], &[1, 8, 44, 44], "nearest", Some("asymmetric"), Some("floor")).is_err());
        assert!(import_resize(&[1, 8, 4, 4], &[1, 8, 8, 8], "linear", Some("align_corners"), None).is_err());
        assert!(import_resize(&[1, 8, 4, 4], &[1, 8, 12, 12], "linear", Some("half_pixel"), None).is_err());
        assert!(import_resize(&[1, 8, 4, 4], &[1, 8, 16, 16], "linear", Some("asymmetric"), None).is_err());
        assert!(import_resize(&[1, 8, 4, 4], &[1, 8, 8, 8], "cubic", Some("half_pixel"), None).is_err());
    }
}
