# RV1126B On-Board Verification Tools

These two standalone crates are kept separate from the main `rknpu2c-open` compiler crate because they target different architectures:

- **`tools/verify-gen/` (host: macOS / x86_64 Linux)** — Generates test suites (`.rknn`, `.in.f32`, `.fp32.f32`, `.qdq.f32`, `manifest.json`) covering all RKNPU F3 unit ops and layer-by-layer prefixes of real ONNX models.
- **`tools/npu-verify/` (board: `aarch64` Linux RV1126B)** — Minimal standalone `/dev/rknpu` + `/dev/dma_heap/system` runner with zero compiler or `.so` dependencies. Supports ad-hoc single-model execution (`run`), batch suite verification (`suite`), and metadata inspection (`inspect`).

## 1. Build `npu-verify` for RV1126B (`aarch64`)

Static binary (recommended, zero glibc version coupling):

```bash
cd tools/npu-verify
cargo zigbuild --release --target aarch64-unknown-linux-musl
# Output: target/aarch64-unknown-linux-musl/release/npu-verify
```

## 2. Generate a Verification Suite on Host

```bash
cd tools/verify-gen
cargo run --release -- \
  --out-dir /tmp/rv1126b_suite \
  --model ../../models/ppocrv6/PP-OCRv6_small_det.onnx:1,3,640,640:25
```

Copy `npu-verify` and `/tmp/rv1126b_suite` to the board:

```bash
scp tools/npu-verify/target/aarch64-unknown-linux-musl/release/npu-verify root@<board>:/tmp/
scp -r /tmp/rv1126b_suite root@<board>:/tmp/
```

## 3. Run on RV1126B

### Single `.rknn` run (any RKNN v1004 model: ours or official)

```bash
# Inspect header, task count, and I/O tensor layouts (also works on macOS)
/tmp/npu-verify inspect model.rknn

# Run with synthetic or file input, dump output, check golden, and print HW perf
/tmp/npu-verify run model.rknn \
  --input input.f32 \
  --ref-f32 golden.f32 \
  --dump-out out.f32 \
  --warmup 3 --iters 30

# Per-operator (or per-task) HW latency profiling via segmented RKNPU_SUBMIT
/tmp/npu-verify run model.rknn --profile-ops --top 20
/tmp/npu-verify run model.rknn --profile-tasks --top 20

# Per-operator feature-map dump & 3-way (FP32 vs QDQ vs RV1126B NPU) accuracy analysis (no ADB)
# Step 1 (host): rknpu2c-open model.onnx model.rknn --cal cal.npy --diag-quant --diag-out diag.json --dump-taps taps/
# Step 2 (board):
/root/npu-verify run /userdata/model.rknn --input /userdata/in.f32 --compare-ops /userdata/taps --warmup 0 --iters 1 --top 15
/root/npu-verify run /userdata/model.rknn --input /userdata/in.f32 --dump-ops /userdata/npu_ops --warmup 0 --iters 1
```

`--input` accepts `zeros`, `ones`, `ramp`, a flat NCHW `.f32` file, or a raw native `.bin` file.

### Full accuracy + latency suite

```bash
/tmp/npu-verify suite /tmp/rv1126b_suite --warmup 2 --iters 10 --json-out /tmp/report.json
# Filter to a subset (e.g. only LUT ops or layer prefixes):
/tmp/npu-verify suite /tmp/rv1126b_suite --filter lut
```
