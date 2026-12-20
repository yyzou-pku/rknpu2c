# RV1126B On-Board Verification & Profiling Tools

These standalone tools are kept separate from the main `rknpu2c` compiler crate because they target different architectures or runtimes:

- **`tools/verify-gen/` (host: macOS / x86_64 Linux)** — Generates test suites (`.rknn`, `.in.f32`, `.fp32.f32`, `.qdq.f32`, `manifest.json`) covering all RKNPU F3 unit ops and layer-by-layer prefixes of real ONNX models.
- **`tools/npu-verify/` (board: `aarch64` Linux RV1126B)** — Minimal standalone `/dev/rknpu` + `/dev/dma_heap/system` runner with zero compiler or `.so` dependencies. Supports ad-hoc single-model execution (`run`), zero-instrumentation 1 us `PC_TASK_STATUS` + DDR bandwidth profiling (`--profile <trace.csv>`), batch suite verification (`suite`), and metadata inspection (`inspect`).
- **`tools/profile_analyze.py` (host Python 3)** — Joins `npu-verify`'s `--profile` CSVs (`trace.csv` + auto-detected `trace.bw.csv`) with `rknpu2c`'s `.profile.json` sidecar to report per-operator latency, effective GOPS, RV1126B F3 Roofline utilization (1024 INT8 / 512 FP16 MAC/cycle, 64 ch/cycle DW, 4 cycles/pixel pipe floor), theoretical & measured DDR bandwidth (GB/s), and synchronized Perfetto / Chrome Trace JSON.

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

### Single `.rknn` run (any RKNN v1004 model)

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
# Step 1 (host): rknpu2c model.onnx model.rknn --cal cal.npy --diag-quant --diag-out diag.json --dump-taps taps/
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

### RV1126B traffic counters (driver 0.9.8)

Run on an idle NPU. Driver counters include all jobs on the device.
`--profile-traffic` reads ACTION 14–17 before and after each submission without clearing them.

```bash
./npu-verify run model.rknn --input ramp --profile-traffic --iters 5
./npu-verify run model.rknn --input ramp --profile-traffic --profile-ops --profile-tasks --iters 3
```

`TRAFFIC` reports data reads, data writes and weight reads for the first measured submission.
Each raw unit represents 8 bytes of NPU traffic. `VARIABLE` flags differences across samples.
Use whole-graph runs as the baseline. Segmented replay can change execution and outputs.
With `--profile-traffic`, the runner rejects replay results that differ from the baseline.

### Zero-Instrumentation Single-Submit Profiling (`--profile`)

For accurate per-operator / per-task profiling without modifying a single byte of the `.rknn` RegCmd stream or breaking cross-task hardware pipelining (`reuse`, `nbuf_wrb`, `dpu_noraw`), `npu-verify` samples RV1126B's `PC_TASK_STATUS` (`0x2200_0048`) and AXI traffic counters (`0x2200_2234/38/3c`) read-only via `/dev/mem` at ~1 us cadence on `CNTVCT_EL0` (zero kernel module required):

1. **(Optional) Export operator metadata JSON on host** (the `.rknn` itself is 100% unmodified):

```bash
rknpu2c model.onnx model.rknn --profile
# Emits unmodified model.rknn + model.rknn.profile.json
```

2. **Run and export CSVs on RV1126B** (auto-loads `model.rknn.profile.json` if present, or synthesizes spans from the RKNN op table on any unmodified `.rknn`; writes both `trace.csv` and clock-synchronized 1 us DDR bandwidth `trace.bw.csv`):

```bash
./npu-verify run model.rknn \
  --input ramp \
  --warmup 3 --iters 15 --fix-freq \
  --profile trace.csv
```

3. **Analyze offline on host** (auto-detects `trace.bw.csv`, prints per-op-type summary, Top-N hotspots with effective GOPS & measured/theoretical DDR GB/s, and synchronized Perfetto trace with `DDR Total / FeatRd / FeatWr / WtRd` counter tracks):

```bash
python3 tools/profile_analyze.py trace.csv model.rknn.profile.json \
  --top 20 --chrome-trace trace.json
```

## RV1126B F3 resource model

The compiler predicts kernel cycles, engine utilization and AXI bandwidth from the final schedule.
`--npu-mhz` sets the prediction frequency without changing the board clock.

```sh
target/release/rknpu2c model.onnx model.rknn --fp16 --npu-mhz 800 --perfetto model.json
python3 tools/profile_analyze.py trace.csv model.rknn.profile.json --chrome-trace board.json
```
Open the prediction (`model.json`) and board capture (`board.json`) separately in Perfetto.
