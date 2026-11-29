#pragma once
#include <string>

namespace rknpu2c {

struct CompileOptions {
   std::string input_onnx;
   std::string output_rknn;
   std::string soc = "rv1126b";
   std::string cal_npy;
   std::string save_qdq;
   bool fp16_io = false;
   bool pytorch_pad = true;
};

int compile_onnx_to_rknn(const CompileOptions &opts);

} // namespace rknpu2c
