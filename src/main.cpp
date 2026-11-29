#include "onnx_frontend.hpp"
#include <cstdio>
#include <cstring>

static void print_usage(const char *prog) {
   fprintf(stderr,
      "Usage: %s <input.onnx> <output.rknn> [options]\n"
      "Options:\n"
      "  --soc <rv1126b|rk3576|rk3588>  Target SoC (default: rv1126b)\n"
      "  --fp16-io                      Emit exact FP16 I/O\n"
      "  --cal <data.npy>               Optional calibration NCHW float32 .npy\n"
      "  --save-qdq <out.qdq.onnx>      Save intermediate QDQ ONNX model\n",
      prog);
}

int main(int argc, char **argv) {
   if (argc < 3) {
      print_usage(argv[0]);
      return 1;
   }
   rknpu2c::CompileOptions opts;
   opts.input_onnx = argv[1];
   opts.output_rknn = argv[2];
   for (int i = 3; i < argc; i++) {
      if (strcmp(argv[i], "--soc") == 0 && i + 1 < argc) {
         opts.soc = argv[++i];
      } else if (strcmp(argv[i], "--fp16-io") == 0) {
         opts.fp16_io = true;
      } else if (strcmp(argv[i], "--cal") == 0 && i + 1 < argc) {
         opts.cal_npy = argv[++i];
      } else if (strcmp(argv[i], "--save-qdq") == 0 && i + 1 < argc) {
         opts.save_qdq = argv[++i];
      } else {
         fprintf(stderr, "Unknown option: %s\n", argv[i]);
         print_usage(argv[0]);
         return 1;
      }
   }
   return rknpu2c::compile_onnx_to_rknn(opts);
}
