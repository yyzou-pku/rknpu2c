# rknpu2c-open

Offline ONNX-to-RKNN (v1004) compiler targeting Rockchip RKNPU (`rv1126b` F3 primary, `rk3576` F2, `rk3588` V2).

## Build & Run
- All toolchain dependencies are prebuilt via `pixi` (`conda-forge`); do not build third-party C/C++ deps (Mesa, TensorFlow, Protobuf, ONNX) from source.
- Build: `pixi run build`
- Compile: `pixi run compile <in.onnx> <out.rknn> [--soc rv1126b] [--fp16-io] [--cal cal.npy]`
- Float `.onnx` quantization invokes official `onnxruntime.quantization` in-process (never via shell/subprocess); pre-quantized QDQ `.onnx` compiles without initializing Python.

## Architecture & Docs
- Keep `src/` free of Mesa/DRM/TFLite compatibility layers and fake device shims.
- Write all repository documentation, design plans, and code comments in English.

## Hardware & Verification Rules
- Target board: `root@<rv1126b-board>.local` (`/userdata/teflon/rknn_bench inspect <model.rknn>`).
- Keep the board NPU governor at default `rknpu_ondemand`; never overclock, modify the kernel, or rebuild Buildroot.
- Always wrap board commands with `timeout`. If pausing `mouse-detect-demo` (`SIGSTOP`) for uncontended benchmarks, always resume it (`SIGCONT`) immediately after.
- Refactors that do not intentionally change codegen must preserve byte-for-byte `.rknn` SHA-256 parity on `models/X_0_0_7_best.onnx`.
