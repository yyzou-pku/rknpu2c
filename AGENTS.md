# rknpu2c-open

Pure-Rust offline ONNX-to-RKNN (v1004) compiler targeting Rockchip RKNPU (`rv1126b` F3 primary, `rk3576` F2, `rk3588` V2). Zero Python / C++ runtime dependencies (`#![forbid(unsafe_code)]`).

## Build & Run
- Build: `cargo build --release` (requires system `protoc` for `prost-build`)
- Test: `cargo test`
- Compile: `./target/release/rknpu2c-open <in.onnx> <out.rknn> [--soc rv1126b] [--fp16-io] [--cal cal.npy] [--input-shape 1,3,640,640]`
- Float `.onnx` inputs are statically calibrated and quantized in-process in pure Rust via `tract-onnx` (2048-bin 99.99% Percentile QDQ); pre-quantized QDQ `.onnx` inputs bypass calibration directly.

## Architecture & Docs
- 3-tier MLIR-style IR & pass pipeline: `Graph IR` (`src/ir/graph.rs`) -> `Engine IR` (`src/ir/engine.rs`) -> `Schedule IR` (`src/ir/schedule.rs`) -> pure backend emit (`src/backend/emit.rs`).
- Architecture & specs:
- Keep `src/` free of Mesa/DRM/TFLite compatibility layers and fake device shims.
- Write all repository documentation, design plans, and code comments in English.

## Hardware & Verification Rules
- Target board: `root@<rv1126b-board>.local` (`/userdata/teflon/rknn_bench inspect <model.rknn>`).
- Keep the board NPU governor at default `rknpu_ondemand`; never overclock, modify the kernel, or rebuild Buildroot.
- Always wrap board commands with `timeout`. If pausing `mouse-detect-demo` (`SIGSTOP`) for uncontended benchmarks, always resume it (`SIGCONT`) immediately after.
- Refactors that do not intentionally change codegen must preserve byte-for-byte `.rknn` SHA-256 parity on `models/X_0_0_7_best.onnx`.
