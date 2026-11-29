#include "onnx_frontend.hpp"
#include "rkt_device.h"
#include "rkt_ml.h"

#include <onnx/onnx_pb.h>
#include <onnx/shape_inference/implementation.h>
#include <pybind11/embed.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace py = pybind11;
namespace fs = std::filesystem;

/* ---- Global backend allocator (replaces DRM BOs with plain heap buffers) ---- */
int rocket_debug = 0;

static uint64_t g_next_phys = 0x10000000ULL;
static uint32_t g_next_handle = 1;

struct pipe_resource *
rkt_offline_buf_create(struct pipe_screen *screen, unsigned size)
{
   auto *r = (struct rkt_resource *)calloc(1, sizeof(struct rkt_resource));
   if (!r) return nullptr;
   unsigned alloc_sz = (size + 63u) & ~63u;
   if (alloc_sz == 0) alloc_sz = 64;
   r->base.screen = screen;
   r->base.width0 = size;
   r->base.refcount = 1;
   r->base.data = (uint8_t *)calloc(1, alloc_sz);
   r->handle = g_next_handle++;
   r->bo_size = alloc_sz;
   r->phys_addr = g_next_phys;
   g_next_phys += ((uint64_t)alloc_sz + 0xfffULL) & ~0xfffULL;
   return &r->base;
}

void
rkt_offline_buf_unref(struct pipe_resource **ptr)
{
   if (!ptr || !*ptr) return;
   struct pipe_resource *r = *ptr;
   *ptr = nullptr;
   if (--r->refcount == 0) {
      free(r->data);
      free(r);
   }
}

namespace rknpu2c {
namespace {

bool load_model_proto(const std::string &path, onnx::ModelProto &model) {
   std::ifstream ifs(path, std::ios::binary);
   return ifs && model.ParseFromIstream(&ifs);
}

bool is_qdq_model(const onnx::ModelProto &model) {
   for (const auto &n : model.graph().node()) {
      if (n.op_type() == "QuantizeLinear" || n.op_type() == "DequantizeLinear")
         return true;
   }
   return false;
}

/* In-process embedded CPython call to official onnxruntime.quantization (no subprocess). */
void quantize_float_onnx_inprocess(const std::string &in_path,
                                   const std::string &out_qdq_path,
                                   const std::string &cal_npy,
                                   const std::string &in_name,
                                   const std::vector<int64_t> &in_shape) {
   using namespace py::literals;
   py::scoped_interpreter guard{};

   auto quant = py::module_::import("onnxruntime.quantization");
   auto np = py::module_::import("numpy");

   /* Build CalibrationDataReader subclass in-process via Python API */
   py::dict ns;
   ns["CalibrationDataReader"] = quant.attr("CalibrationDataReader");
   ns["np"] = np;
   py::exec(R"(
class _InProcCalReader(CalibrationDataReader):
    def __init__(self, in_name, shape, cal_npy):
        if cal_npy:
            arr = np.load(cal_npy).astype(np.float32)
            samples = [arr[i:i+1] for i in range(arr.shape[0])] if arr.ndim == 4 else [arr]
        else:
            n, c, h, w = [int(d) if d > 0 else 1 for d in shape]
            rng = np.random.RandomState(42)
            samples = [rng.uniform(0.0, 1.0, (n, c, h, w)).astype(np.float32) for _ in range(16)]
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) / max(h - 1, 1)
            for k in range(8):
                pat = (0.5 + 0.5 * np.sin((k + 1) * 3.14 * xx) * np.cos((k + 1) * 3.14 * yy)).astype(np.float32)
                samples.append(np.broadcast_to(pat[None, None, :, :], (n, c, h, w)).copy())
            for _ in range(8):
                samples.append(np.clip(rng.normal(0.5, 0.25, (n, c, h, w)), 0.0, 1.0).astype(np.float32))
        self._iter = iter([{in_name: s} for s in samples])
    def get_next(self):
        return next(self._iter, None)
)", ns);

   std::string prep_path = out_qdq_path + ".prep.onnx";
   quant.attr("quant_pre_process")(in_path, prep_path, "skip_symbolic_shape"_a = true);

   py::object reader = ns["_InProcCalReader"](in_name, in_shape, cal_npy);
   py::dict extra;
   extra["ActivationSymmetric"] = false;
   extra["WeightSymmetric"] = true;
   extra["CalibMovingAverage"] = false;

   quant.attr("quantize_static")(
      prep_path,
      out_qdq_path,
      reader,
      "quant_format"_a = quant.attr("QuantFormat").attr("QDQ"),
      "per_channel"_a = true,
      "activation_type"_a = quant.attr("QuantType").attr("QInt8"),
      "weight_type"_a = quant.attr("QuantType").attr("QInt8"),
      "calibrate_method"_a = quant.attr("CalibrationMethod").attr("Percentile"),
      "extra_options"_a = extra
   );

   std::error_code ec;
   fs::remove(prep_path, ec);
}

std::vector<float> extract_floats(const onnx::TensorProto &t) {
   if (t.float_data_size() > 0)
      return std::vector<float>(t.float_data().begin(), t.float_data().end());
   if (!t.raw_data().empty()) {
      size_t n = t.raw_data().size() / sizeof(float);
      std::vector<float> v(n);
      memcpy(v.data(), t.raw_data().data(), n * sizeof(float));
      return v;
   }
   return {};
}

std::vector<int32_t> extract_ints(const onnx::TensorProto &t) {
   if (t.int32_data_size() > 0)
      return std::vector<int32_t>(t.int32_data().begin(), t.int32_data().end());
   if (t.int64_data_size() > 0) {
      std::vector<int32_t> v(t.int64_data_size());
      for (int i = 0; i < t.int64_data_size(); i++) v[i] = (int32_t)t.int64_data(i);
      return v;
   }
   if (!t.raw_data().empty()) {
      if (t.data_type() == onnx::TensorProto::INT8) {
         size_t n = t.raw_data().size();
         std::vector<int32_t> v(n);
         const auto *p = reinterpret_cast<const int8_t *>(t.raw_data().data());
         for (size_t i = 0; i < n; i++) v[i] = p[i];
         return v;
      }
      if (t.data_type() == onnx::TensorProto::UINT8) {
         size_t n = t.raw_data().size();
         std::vector<int32_t> v(n);
         const auto *p = reinterpret_cast<const uint8_t *>(t.raw_data().data());
         for (size_t i = 0; i < n; i++) v[i] = p[i];
         return v;
      }
      if (t.data_type() == onnx::TensorProto::INT32) {
         size_t n = t.raw_data().size() / sizeof(int32_t);
         std::vector<int32_t> v(n);
         memcpy(v.data(), t.raw_data().data(), n * sizeof(int32_t));
         return v;
      }
      if (t.data_type() == onnx::TensorProto::INT64) {
         size_t n = t.raw_data().size() / sizeof(int64_t);
         std::vector<int32_t> v(n);
         const auto *p = reinterpret_cast<const int64_t *>(t.raw_data().data());
         for (size_t i = 0; i < n; i++) v[i] = (int32_t)p[i];
         return v;
      }
   }
   return {};
}

std::vector<uint8_t> extract_raw_bytes(const onnx::TensorProto &t) {
   if (!t.raw_data().empty())
      return std::vector<uint8_t>(t.raw_data().begin(), t.raw_data().end());
   if (t.int32_data_size() > 0) {
      if (t.data_type() == onnx::TensorProto::INT8 || t.data_type() == onnx::TensorProto::UINT8) {
         std::vector<uint8_t> v(t.int32_data_size());
         for (int i = 0; i < t.int32_data_size(); i++) v[i] = (uint8_t)(t.int32_data(i) & 0xff);
         return v;
      }
      std::vector<uint8_t> v(t.int32_data_size() * sizeof(int32_t));
      memcpy(v.data(), t.int32_data().data(), v.size());
      return v;
   }
   return {};
}

int64_t get_attr_int(const onnx::NodeProto &n, const char *name, int64_t def) {
   for (const auto &a : n.attribute())
      if (a.name() == name) return a.i();
   return def;
}

std::vector<int64_t> get_attr_ints(const onnx::NodeProto &n, const char *name, std::vector<int64_t> def) {
   for (const auto &a : n.attribute())
      if (a.name() == name) return std::vector<int64_t>(a.ints().begin(), a.ints().end());
   return def;
}

void set_nhwc_dims(unsigned dst[4], const std::vector<int64_t> &sh) {
   dst[0] = dst[1] = dst[2] = dst[3] = 1;
   if (sh.size() == 4) {
      dst[0] = (unsigned)sh[0]; dst[1] = (unsigned)sh[2];
      dst[2] = (unsigned)sh[3]; dst[3] = (unsigned)sh[1];
   } else if (sh.size() == 2) {
      dst[0] = (unsigned)sh[0]; dst[3] = (unsigned)sh[1];
   } else {
      for (size_t i = 0; i < std::min<size_t>(sh.size(), 4); i++) dst[i] = (unsigned)sh[i];
   }
}

} // namespace

int compile_onnx_to_rknn(const CompileOptions &opts) {
   onnx::ModelProto model;
   if (!load_model_proto(opts.input_onnx, model)) {
      fprintf(stderr, "Failed to load ONNX model: %s\n", opts.input_onnx.c_str());
      return -1;
   }

   if (!is_qdq_model(model)) {
      const auto &in_vi = model.graph().input(0);
      std::vector<int64_t> in_shape;
      for (const auto &d : in_vi.type().tensor_type().shape().dim())
         in_shape.push_back(d.dim_value() > 0 ? d.dim_value() : 1);

      std::string qdq_path = opts.save_qdq.empty()
         ? (fs::temp_directory_path() / ("rknpu2c_qdq_" + std::to_string(getpid()) + ".onnx")).string()
         : opts.save_qdq;

      quantize_float_onnx_inprocess(opts.input_onnx, qdq_path, opts.cal_npy, in_vi.name(), in_shape);

      model.Clear();
      bool ok = load_model_proto(qdq_path, model);
      if (opts.save_qdq.empty()) {
         std::error_code ec;
         fs::remove(qdq_path, ec);
      }
      if (!ok) {
         fprintf(stderr, "Failed to load quantized QDQ ONNX: %s\n", qdq_path.c_str());
         return -1;
      }
   }

   onnx::shape_inference::InferShapes(model);

   /* Setup rkt screen & context */
   struct rkt_screen screen = {};
   if (opts.soc.find("3588") != std::string::npos) {
      screen.soc = RKT_SOC_RK3588;
      screen.cbuf_banks = 12; screen.cbuf_entries_per_bank = 256; screen.cbuf_bank_size = 32768;
   } else if (opts.soc.find("3576") != std::string::npos) {
      screen.soc = RKT_SOC_RK3576;
      screen.cbuf_banks = 16; screen.cbuf_entries_per_bank = 512; screen.cbuf_bank_size = 65536;
   } else {
      screen.soc = RKT_SOC_RV1126B;
      screen.cbuf_banks = 8; screen.cbuf_entries_per_bank = 512; screen.cbuf_bank_size = 65536;
   }
   struct rkt_context ctx = {};
   ctx.base.screen = &screen.pscreen;
   g_next_phys = 0x10000000ULL;
   g_next_handle = 1;

   /* Index initializers, inferred shapes, and Q/DQ nodes */
   std::unordered_map<std::string, const onnx::TensorProto *> inits;
   std::unordered_map<std::string, std::vector<int64_t>> shapes;
   for (const auto &init : model.graph().initializer()) {
      inits[init.name()] = &init;
      shapes[init.name()] = std::vector<int64_t>(init.dims().begin(), init.dims().end());
   }
   auto record_vi = [&](const onnx::ValueInfoProto &vi) {
      if (!vi.type().has_tensor_type() || !vi.type().tensor_type().has_shape()) return;
      std::vector<int64_t> sh;
      for (const auto &d : vi.type().tensor_type().shape().dim())
         sh.push_back(d.dim_value() > 0 ? d.dim_value() : 1);
      if (!sh.empty()) shapes[vi.name()] = std::move(sh);
   };
   for (const auto &vi : model.graph().input()) record_vi(vi);
   for (const auto &vi : model.graph().value_info()) record_vi(vi);
   for (const auto &vi : model.graph().output()) record_vi(vi);

   std::unordered_map<std::string, const onnx::NodeProto *> q_by_in;
   std::unordered_map<std::string, std::string> q_in_by_out;
   std::unordered_map<std::string, const onnx::NodeProto *> dq_by_out;
   for (const auto &n : model.graph().node()) {
      if (n.op_type() == "QuantizeLinear") {
         q_by_in[n.input(0)] = &n;
         q_in_by_out[n.output(0)] = n.input(0);
      } else if (n.op_type() == "DequantizeLinear") {
         dq_by_out[n.output(0)] = &n;
      }
   }

   auto canonical_act = [&](const std::string &name) -> std::string {
      auto it = dq_by_out.find(name);
      if (it != dq_by_out.end()) {
         auto qi = q_in_by_out.find(it->second->input(0));
         if (qi != q_in_by_out.end()) return qi->second;
      }
      return name;
   };

   auto qparams_of = [&](const std::string &name) -> std::pair<float, int> {
      auto qi = q_by_in.find(name);
      if (qi != q_by_in.end()) {
         float sc = extract_floats(*inits.at(qi->second->input(1))).at(0);
         int zp = extract_ints(*inits.at(qi->second->input(2))).at(0);
         return {sc, zp};
      }
      auto di = dq_by_out.find(name);
      if (di != dq_by_out.end()) {
         float sc = extract_floats(*inits.at(di->second->input(1))).at(0);
         int zp = extract_ints(*inits.at(di->second->input(2))).at(0);
         return {sc, zp};
      }
      throw std::runtime_error("Missing Q/DQ params for tensor: " + name);
   };

   /* Build native pipe_tensor storage (backed by vector of pointers for stable addresses) */
   std::vector<struct pipe_tensor *> tensors;
   std::unordered_map<std::string, unsigned> act_idx;

   auto alloc_tensor = [&]() -> struct pipe_tensor * {
      auto *t = (struct pipe_tensor *)calloc(1, sizeof(struct pipe_tensor));
      t->index = (unsigned)tensors.size();
      t->is_signed = true;
      tensors.push_back(t);
      return t;
   };

   auto get_act = [&](const std::string &raw_name) -> struct pipe_tensor * {
      std::string cname = canonical_act(raw_name);
      auto it = act_idx.find(cname);
      if (it != act_idx.end()) return tensors[it->second];
      auto [sc, zp] = qparams_of(q_by_in.count(cname) ? cname : raw_name);
      const auto &sh = shapes.count(cname) ? shapes.at(cname) : shapes.at(raw_name);
      auto *t = alloc_tensor();
      set_nhwc_dims(t->dims, sh);
      t->scale = sc;
      t->zero_point = zp;
      act_idx[cname] = t->index;
      return t;
   };

   auto get_quant_const = [&](const std::string &dq_out_name, bool is_weight) -> struct pipe_tensor * {
      const auto *dq = dq_by_out.at(dq_out_name);
      const auto *arr = inits.at(dq->input(0));
      auto sc = extract_floats(*inits.at(dq->input(1)));
      auto zp = extract_ints(*inits.at(dq->input(2)));
      auto raw = extract_raw_bytes(*arr);

      auto *t = alloc_tensor();
      unsigned oc = (unsigned)arr->dims(0);
      if (is_weight) {
         /* Native ONNX [OC, IC, KH, KW] layout — ZERO transpose! */
         if (arr->dims_size() == 2) {
            t->dims[0] = (unsigned)arr->dims(0);
            t->dims[1] = (unsigned)arr->dims(1);
            t->dims[2] = 1;
            t->dims[3] = 1;
         } else {
            for (int d = 0; d < 4; d++) t->dims[d] = (unsigned)arr->dims(d);
         }
      } else {
         t->dims[0] = oc; t->dims[1] = 1; t->dims[2] = 1; t->dims[3] = 1;
      }
      if (sc.size() == 1) sc.assign(oc, sc[0]);
      if (zp.size() == 1) zp.assign(oc, zp[0]);
      t->scales = (float *)malloc(sizeof(float) * sc.size());
      memcpy(t->scales, sc.data(), sizeof(float) * sc.size());
      t->zero_points = (int *)malloc(sizeof(int) * zp.size());
      memcpy(t->zero_points, zp.data(), sizeof(int) * zp.size());
      t->scale = sc.size() == 1 ? sc[0] : 0.0f;
      t->zero_point = zp.size() == 1 ? zp[0] : 0;
      t->resource = pipe_buffer_create_with_data(&ctx.base, 0, PIPE_USAGE_DEFAULT, (unsigned)raw.size(), raw.data());
      return t;
   };

   std::string in_name = model.graph().input(0).name();
   std::string out_name = model.graph().output(0).name();
   get_act(in_name);

   std::vector<struct pipe_ml_operation> ops;
   std::vector<std::vector<struct pipe_tensor *>> op_ins, op_outs;
   op_ins.reserve(model.graph().node_size());
   op_outs.reserve(model.graph().node_size());

   auto push_op = [&](struct pipe_ml_operation op, std::vector<struct pipe_tensor *> ins, std::vector<struct pipe_tensor *> outs) {
      op_ins.push_back(std::move(ins));
      op_outs.push_back(std::move(outs));
      op.input_tensors = op_ins.back().data();
      op.input_count = (unsigned)op_ins.back().size();
      op.output_tensors = op_outs.back().data();
      op.output_count = (unsigned)op_outs.back().size();
      ops.push_back(op);
   };

   for (const auto &n : model.graph().node()) {
      const std::string &ot = n.op_type();
      if (ot == "QuantizeLinear" || ot == "DequantizeLinear") continue;

      struct pipe_ml_operation op = {};
      if (ot == "Conv") {
         auto *x = get_act(n.input(0));
         auto *y = get_act(n.output(0));
         auto *w = get_quant_const(n.input(1), true);
         struct pipe_tensor *b = nullptr;
         if (n.input_size() > 2 && dq_by_out.count(n.input(2))) {
            b = get_quant_const(n.input(2), false);
         } else {
            unsigned oc = w->dims[0];
            b = alloc_tensor();
            b->dims[0] = oc; b->dims[1] = b->dims[2] = b->dims[3] = 1;
            b->scales = (float *)malloc(sizeof(float) * oc);
            b->zero_points = (int *)calloc(oc, sizeof(int));
            for (unsigned c = 0; c < oc; c++) b->scales[c] = x->scale * w->scales[c];
            std::vector<int32_t> zb(oc, 0);
            b->resource = pipe_buffer_create_with_data(&ctx.base, 0, PIPE_USAGE_DEFAULT, oc * 4, zb.data());
         }
         int64_t grp = get_attr_int(n, "group", 1);
         bool is_dw = (grp > 1 && (unsigned)grp == w->dims[0] && w->dims[1] == 1);
         auto pads = get_attr_ints(n, "pads", {0, 0, 0, 0});
         auto strides = get_attr_ints(n, "strides", {1, 1});
         bool pad_same = std::any_of(pads.begin(), pads.end(), [](int64_t p) { return p != 0; });
         op.type = PIPE_ML_OPERATION_TYPE_CONVOLUTION;
         op.conv.weight_tensor = w;
         op.conv.bias_tensor = b;
         op.conv.stride_y = (unsigned)strides[0];
         op.conv.stride_x = (unsigned)strides[1];
         op.conv.padding_same = pad_same;
         op.conv.depthwise = is_dw;
         op.conv.pointwise = (!is_dw && w->dims[2] == 1 && w->dims[3] == 1);
         op.conv.relu = false;
         op.conv.dilation_width_factor = 1;
         op.conv.dilation_height_factor = 1;
         push_op(op, {x}, {y});
      } else if (ot == "Gemm") {
         auto *x = get_act(n.input(0));
         auto *y = get_act(n.output(0));
         auto *w = get_quant_const(n.input(1), true);
         auto *b = get_quant_const(n.input(2), false);
         op.type = PIPE_ML_OPERATION_TYPE_CONVOLUTION;
         op.conv.weight_tensor = w;
         op.conv.bias_tensor = b;
         op.conv.stride_x = 1; op.conv.stride_y = 1;
         op.conv.padding_same = false;
         op.conv.pointwise = true; op.conv.depthwise = false; op.conv.relu = false;
         op.conv.dilation_width_factor = 1; op.conv.dilation_height_factor = 1;
         push_op(op, {x}, {y});
      } else if (ot == "ReduceMean" || ot == "GlobalAveragePool") {
         auto *x = get_act(n.input(0));
         auto *y = get_act(n.output(0));
         unsigned h = x->dims[1], w_dim = x->dims[2], c = x->dims[3];
         float ws = (1.0f / (float)(h * w_dim)) / 127.0f;
         auto *wt = alloc_tensor();
         wt->dims[0] = c; wt->dims[1] = 1; wt->dims[2] = h; wt->dims[3] = w_dim;
         wt->scales = (float *)malloc(sizeof(float) * c);
         wt->zero_points = (int *)calloc(c, sizeof(int));
         for (unsigned i = 0; i < c; i++) wt->scales[i] = ws;
         std::vector<int8_t> wdata(c * h * w_dim, 127);
         wt->resource = pipe_buffer_create_with_data(&ctx.base, 0, PIPE_USAGE_DEFAULT, (unsigned)wdata.size(), wdata.data());

         auto *bt = alloc_tensor();
         bt->dims[0] = c; bt->dims[1] = bt->dims[2] = bt->dims[3] = 1;
         bt->scales = (float *)malloc(sizeof(float) * c);
         bt->zero_points = (int *)calloc(c, sizeof(int));
         for (unsigned i = 0; i < c; i++) bt->scales[i] = ws * x->scale;
         std::vector<int32_t> bdata(c, 0);
         bt->resource = pipe_buffer_create_with_data(&ctx.base, 0, PIPE_USAGE_DEFAULT, c * 4, bdata.data());

         op.type = PIPE_ML_OPERATION_TYPE_CONVOLUTION;
         op.conv.weight_tensor = wt; op.conv.bias_tensor = bt;
         op.conv.stride_x = 1; op.conv.stride_y = 1;
         op.conv.padding_same = false; op.conv.depthwise = true; op.conv.pointwise = false;
         op.conv.dilation_width_factor = 1; op.conv.dilation_height_factor = 1;
         push_op(op, {x}, {y});
      } else if (ot == "Add") {
         op.type = PIPE_ML_OPERATION_TYPE_ADD;
         push_op(op, {get_act(n.input(0)), get_act(n.input(1))}, {get_act(n.output(0))});
      } else if (ot == "Mul") {
         op.type = PIPE_ML_OPERATION_TYPE_MUL;
         push_op(op, {get_act(n.input(0)), get_act(n.input(1))}, {get_act(n.output(0))});
      } else if (ot == "Sigmoid") {
         op.type = PIPE_ML_OPERATION_TYPE_LOGISTIC;
         push_op(op, {get_act(n.input(0))}, {get_act(n.output(0))});
      } else if (ot == "MaxPool") {
         auto k = get_attr_ints(n, "kernel_shape", {1, 1});
         auto s = get_attr_ints(n, "strides", {1, 1});
         auto p = get_attr_ints(n, "pads", {0, 0, 0, 0});
         op.type = PIPE_ML_OPERATION_TYPE_POOLING;
         op.pooling.type = PIPE_ML_POOLING_TYPE_MAX;
         op.pooling.filter_height = (unsigned)k[0]; op.pooling.filter_width = (unsigned)k[1];
         op.pooling.stride_y = (unsigned)s[0]; op.pooling.stride_x = (unsigned)s[1];
         op.pooling.padding_same = std::any_of(p.begin(), p.end(), [](int64_t v) { return v != 0; });
         push_op(op, {get_act(n.input(0))}, {get_act(n.output(0))});
      } else if (ot == "Concat") {
         op.type = PIPE_ML_OPERATION_TYPE_CONCATENATION;
         op.conc.axis = 3;
         std::vector<struct pipe_tensor *> ins;
         for (int k = 0; k < n.input_size(); k++) ins.push_back(get_act(n.input(k)));
         push_op(op, std::move(ins), {get_act(n.output(0))});
      } else if (ot == "Resize") {
         op.type = PIPE_ML_OPERATION_TYPE_RESIZE;
         push_op(op, {get_act(n.input(0))}, {get_act(n.output(0))});
      } else {
         fprintf(stderr, "Unsupported ONNX op: %s\n", ot.c_str());
         return -1;
      }
   }

   if (opts.fp16_io) setenv("ROCKET_FP16_IO", "1", 1);
   if (opts.pytorch_pad) setenv("ROCKET_PAD_PYTORCH", "1", 0);
   setenv("ROCKET_IN_NAME", in_name.c_str(), 0);
   setenv("ROCKET_OUT_NAME", out_name.c_str(), 0);
   setenv("ROCKET_EXPORT_RKNN", opts.output_rknn.c_str(), 1);

   struct pipe_ml_subgraph *sg = rkt_ml_subgraph_create(&ctx.base, ops.data(), (unsigned)ops.size());
   int rc = sg ? 0 : -1;
   if (sg) rkt_ml_subgraph_destroy(&ctx.base, sg);

   for (auto *t : tensors) {
      free(t->scales);
      free(t->zero_points);
      pipe_resource_reference(&t->resource, nullptr);
      free(t);
   }
   return rc;
}

} // namespace rknpu2c
