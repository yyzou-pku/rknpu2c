# RV1126B On-Board Verification & Profiling Tools

These standalone tools are kept separate from the main `rknpu2c` compiler crate because they target different architectures or runtimes:

- **`tools/verify-gen/` (host: macOS / x86_64 Linux)** — Generates test suites (`.rknn`, `.in.f32`, `.fp32.f32`, `.qdq.f32`, `manifest.json`) covering all RKNPU F3 unit ops and layer-by-layer prefixes of real ONNX models.
- **`tools/npu-verify/` (board: `aarch64` Linux RV1126B)** — Minimal standalone `/dev/rknpu` + `/dev/dma_heap/system` runner with zero compiler or `.so` dependencies. Supports ad-hoc single-model execution (`run`), unified single-submit hardware-timestamp + 1 us DDR bandwidth profiling (`--profile <trace.csv>`), batch suite verification (`suite`), and metadata inspection (`inspect`).
- **`tools/rknpu-profiler-kmod/` (optional board `.ko`)** — Standalone RV1126B kernel module (`/dev/rknpu-profiler`) that uses hardware 24 MHz Timer1 + cyclic `rk-dma` to refresh the DDR timestamp slot with 0% CPU (~0.88 us resolution). Optional: `npu-verify` automatically falls back to a userspace 1 us `CNTVCT_EL0` feeder when the module is not loaded.
- **`tools/profile_analyze.py` (host Python 3)** — Joins `npu-verify`'s `--profile` CSVs (`trace.csv` + auto-detected `trace.bw.csv`) with `rknpu2c`'s `.profile.json` sidecar to report per-span latency, effective GOPS, theoretical & measured DDR bandwidth (GB/s), operator-type breakdown, and synchronized Perfetto / Chrome Trace JSON.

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

Run on an exclusive device. The counters include every job on this NPU.
The flag reads ACTION 14–17 before and after each measured submission without
clearing shared state. The runner restores inputs before each pass and keeps
the counter queries and input copies outside the reported wall interval.

```bash
./npu-verify run model.rknn --input ramp --profile-traffic --iters 5
./npu-verify run op_conv_3x3_s1_tiled.rknn --input ramp --profile-traffic --profile-ops --profile-tasks --iters 3
```

Each TRAFFIC line gives data reads, data writes and weight reads for the first
measured submission, with raw deltas in that order. VARIABLE indicates that
later samples differed. The runner checks the software total at both boundaries
and uses wrapping u32 subtraction. Each interval must fit within one counter
period and remain powered. Snapshots are separate ioctls and cannot exclude a
competing job between them. No traffic from a graph is treated as an error.

Calibration on RV1126B 0.9.8 found **8 bytes per returned unit**. A single
INT8 128×128×3×3 convolution read 18,432 weight units and wrote 4,096 units
for a 128×16×16 output. MaxPool wrote 1,024 units for an 8,192-byte output
and had zero weight reads. Data reads include overhead beyond input tensor
bytes. These are NPU traffic counts, not measurements at the DRAM controller.

Use intact graphs as the baseline. Segmented replay changes submission
boundaries and can disrupt state. With --profile-traffic the runner checks
every logical output after each segmented pass and rejects changed results.
This happened on both compressed and plain YOLOv8n exports even when the
traffic sums agreed. Matching final outputs cannot prove identical internal
execution. Only split known replayable models.

### Single-Submit Hardware-Timestamp Profiling (`--profile full|safe`)

For accurate per-task / per-span profiling without breaking cross-task hardware pipelining (as segmented `--profile-ops` / `--profile-tasks` does), instrument the model at compile time with `rknpu2c`'s `ProfileInstrumentPass`:

1. **Compile on host** (choose `safe` to skip NBUF reuse & non-RAW DPU-only boundaries with ~0.1–0.3% overhead, or `full` for every task boundary with ~0.5% overhead):

```bash
rknpu2c model.onnx model.rknn --profile safe
# Emits model.rknn and model.rknn.profile.json
```

2. **(Optional) Build and load `rknpu-profiler.ko` on RV1126B** for 0% CPU hardware Timer1 + cyclic `rk-dma` timestamping (~0.88 us cadence):

```bash
# Cross-compile against your RV1126B Linux 6.1 kernel tree:
make -C $KDIR M=$(pwd)/tools/rknpu-profiler-kmod ARCH=arm64 CROSS_COMPILE=aarch64-linux- modules
# On the board:
insmod rknpu-profiler.ko   # creates /dev/rknpu-profiler
```

If `/dev/rknpu-profiler` is not loaded, `npu-verify` automatically falls back to a zero-kernel userspace `CNTVCT_EL0` 1 us throttled feeder.

3. **Run and export CSVs on RV1126B** (auto-loads `model.rknn.profile.json` and captures both per-span timestamps `trace.csv` and clock-synchronized 1 us DDR bandwidth `trace.bw.csv`):

```bash
./npu-verify run model.rknn \
  --input ramp \
  --warmup 3 --iters 15 \
  --profile trace.csv
```

4. **Analyze offline on host** (auto-detects `trace.bw.csv`, prints per-op-type summary, Top-N hotspots with effective GOPS & measured/theoretical DDR GB/s, and synchronized Perfetto trace with `DDR Total / FeatRd / FeatWr / WtRd` counter tracks):

```bash
python3 tools/profile_analyze.py trace.csv model.rknn.profile.json \
  --top 20 --chrome-trace trace.json
```
