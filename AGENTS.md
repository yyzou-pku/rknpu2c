# rknpu2c-open

Pure-Rust offline ONNX-to-RKNN (v1004) compiler targeting Rockchip RKNPU (`rv1126b` F3 primary, `rk3576` F2, `rk3588` V2). Zero Python / C++ runtime dependencies (`#![forbid(unsafe_code)]`).

## Build, Test & Compile
- Build compiler: `cargo build --release` (requires system `protoc` for `prost-build`)
- Unit tests: `cargo test`
- Compile ONNX -> RKNN:
  ```bash
  ./target/release/rknpu2c-open <in.onnx> <out.rknn> \
    [--soc rv1126b] [--fp16-io] [--cal cal.npy] \
    [--cal-method percentile|kl|minmax] [--input-shape 1,3,640,640] \
    [--save-qdq out_qdq.onnx] [--dump-ir]
  ```
- Float `.onnx` inputs are statically calibrated and quantized in-process in pure Rust via `tract-onnx` (default: 2048-bin 99.99% Percentile QDQ; also supports `kl` and `minmax`), with single-use `Concat` branch `(scale, zp)` unification for zero-copy aliasing. Pre-quantized QDQ `.onnx` inputs bypass calibration directly.

## Architecture & Docs
- 3-tier MLIR-style IR & pass pipeline:
  - `Frontend` (`src/frontend/`): ONNX import, Conv+BN / Conv+Bias folding, pure-Rust static calibration & QDQ quantization.
  - `Graph IR` (`src/ir/graph.rs`) -> `Canonicalize` (`src/pass/canonicalize.rs`, e.g. padded-branch `Concat` + zero-weight `Conv` expansion, GAP-to-DWConv).
  - `Engine IR` (`src/ir/engine.rs`) -> `LowerToEngine` (`src/pass/lower_engine.rs`, including `Conv+Act`, `ConvTranspose+Act`, and `Conv+Add` DPU EW fusion) -> `LutCanonicalize` (`src/pass/lut_canonicalize.rs`).
  - `Schedule IR` (`src/ir/schedule.rs`) -> `BufferAlias` (per-branch zero-copy `Concat`) -> `TaskSplit` (RV1126B dynamic 4..6 data-bank CBUF split, 64-px PPU MaxPool strip) -> `PackCoefs` -> `ArenaLayout` (best-fit scratch liveness reuse for >= 1 MB, pinned graph inputs) -> pure backend emit (`src/backend/emit.rs`, `src/backend/regcmd.rs`).
- Hardware & design docs:
- Keep `src/` free of Mesa/DRM/TFLite compatibility layers and fake device shims.
- Write all repository documentation, design plans, and code comments in English.

## On-Board Verification & Benchmarking
- **Host test generator (`tools/verify-gen`)**:
  - Build: `cargo build --release --manifest-path tools/verify-gen/Cargo.toml`
  - Generates 24 built-in unit-op micro-tests (`--out-dir <dir>`) plus arbitrary real-model prefix slices (`--skip-unit-ops --model PATH:N,C,H,W:STEP [--cal-npy ...] [--input-f32 ...]`) with both QDQ and FP32 reference outputs.
- **Board runner (`tools/npu-verify`, standalone `aarch64` crate)**:
  - Target RV1126B board: `root@<board-ip>` (hostname `<rv1126b-board>`), deployed at `/tmp/npu-verify` (persistent backup at `/root/npu-verify`).
  - Commands: `npu-verify inspect <model.rknn>`, `npu-verify run <model.rknn> --input <in.f32> [--ref-f32 <ref.f32>] [--profile-ops]`, `npu-verify suite <bundle_dir>`.
- **hardware reference export (local gitignored `ref_convert/`)**:
  - `./ref_convertrun_mac.sh <in.onnx> -o <out.rknn> --shape N,C,H,W [--cal-npy <cal.npy>]`
  - Runs Rockchip `baseline toolchain` (`v1004`) in a `linux/amd64` Docker container via Colima + `qemu-x86_64` (Rosetta 2 hits `SIGILL` in `sparse_weight`).
- **Verification rules**:
  - Keep the board NPU governor at default `rknpu_ondemand`; never overclock, modify the kernel, or rebuild Buildroot.
  - Every codegen, quantization, or pass change must pass `cargo test`, **24/24 unit ops** on RV1126B (`npu-verify suite`), and real-model accuracy/latency checks (`models/ppocrv6/PP-OCRv6_small_det.onnx`, `models/ppocrv6/PP-OCRv6_small_rec_backbone.onnx`, `models/rknn_model_zoo/`) with zero hardware timeouts.
