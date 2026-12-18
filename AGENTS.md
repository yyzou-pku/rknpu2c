# rknpu2c

Open-source offline ONNX-to-RKNN (`v1004`) compiler for Rockchip NPU (currently targeting **RV1126B / RKNPU F3**, `#![forbid(unsafe_code)]`).

## Build, Test & Compile
- Build compiler: `cargo build --release` (requires `protoc` for `prost-build`)
- Run unit tests: `cargo test --workspace`
- Compile ONNX -> RKNN:
  ```bash
  ./target/release/rknpu2c <in.onnx> <out.rknn> \
    [--soc rv1126b] [--fp16-io] [--cal <path>] \
    [--cal-method percentile|kl|mse|minmax] [--equalize] [--ibc] \
    [--auto-hybrid] [--hybrid-ratio 0.25] [--fp16-layers <names>] \
    [--mean 123.675,116.28,103.53 --std 58.395,57.12,57.375] \
    [--input-shape 1,3,640,640] [--save-qdq out_qdq.onnx] [--dump-ir]
  ```
- Float `.onnx` inputs are statically calibrated and quantized in-process via `tract-onnx` (Percentile, two-stage KL, PPQ 2D MSE + weight MSE clipping, CLE + AIMET High Bias Folding + NNCF SmoothQuant, isolated FastBiasCorrection, and perturbation-based mixed-precision ranking). Pre-quantized QDQ `.onnx` inputs bypass calibration directly.

## Architecture
- **Frontend (`src/frontend/`)**:
  - `passes/`: fixed-point FP32 ONNX graph optimization (`cleanup`, `const_fold`, `conv_affine`, `elemwise`, `fuse_ops`, `pad_fusion`, `layout`).
  - `equalize.rs`: Cross-Layer Weight Equalization (CLE), High Bias Folding (HBF), and SmoothQuant.
  - `quantize.rs`: static PTQ calibrator, quantization parameter optimizer, isolated FastBiasCorrection, and end-to-end perturbation sensitivity ranker.
  - `onnx/`: QDQ ONNX loader (`prost` -> `Graph IR`).
- **Multi-Level IR (`src/ir/`) & Transformations (`src/transformation/`)**:
  - `Graph IR` (`src/ir/graph.rs`) -> `NdTo4dPass` -> `Canonicalize` (`lower_layernorm`, `lower_softmax`, `lower_matmul_transpose`, `lower_concat_split`, `lower_pool_resize`, `lower_reduce_elemwise`, `lower_macro_ops`) -> `ActivationFusionPass` -> `MixedPrecisionPass` (`FP16` / `INT8` boundary `DataConvert`).
  - `Engine IR` (`src/ir/engine.rs`) -> `lower_graph_to_engine` -> `LayoutPropagationPass` -> `LutCanonicalizePass`.
  - `Schedule IR` (`src/ir/schedule.rs`) -> `BufferAliasPass` -> `TaskSplitPass` -> `NbufWrbPass` (on-chip `NBUF_WRB` & multi-engine co-issue) -> `PackCoefsPass` -> `ArenaLayoutPass`.
- **PAC & Hardware Backend (`specs/`, `crates/rknpu-pac/`, `src/backend/`)**:
  - `specs/rv1126b_npu.svd` -> `crates/rknpu-pac` (`rknpu_pac::f3` typed register builders & disassembler).
  - `src/backend/`: `coefs.rs`, `task_split.rs`, `regcmd.rs`, `rknn_export.rs`, `emit.rs`.

## Engineering Conventions
- `#![forbid(unsafe_code)]` across the compiler and PAC crates.
- All register encoding goes through typed `rknpu-pac` builders generated from CMSIS-SVD (`specs/`); whenever a new hardware bitfield is verified on silicon, update `specs/rv1126b_npu.svd`.
- Keep `src/` self-contained and free of DRM/Mesa/TFLite shims.
- Write all repository code, SVD descriptions, docs, and commit messages in English.

## On-Board Verification Tools
- **Host test generator (`tools/verify-gen`)**: builds unit-op micro-tests and model prefix slices with FP32/QDQ references (`cargo build --release --manifest-path tools/verify-gen/Cargo.toml`).
- **Board runner (`tools/npu-verify`, standalone `aarch64` crate)**: runs compiled `.rknn` models directly on an RV1126B board (`inspect`, `run`, `suite`, `--profile-ops`, `--compare-ops`).
- Every codegen, quantization, or pass change should pass `cargo test --workspace`, `cargo check --bins`, and on-board RV1126B accuracy/stability verification with zero hardware timeouts.
