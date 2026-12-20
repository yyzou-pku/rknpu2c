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

[Compiler reproducers and board failure notes](rv1126b_poc.md) cover the paths excluded from the board sweeps.

### Two independent Perfetto files

```sh
cargo build --release
target/release/rknpu2c model.onnx model.rknn --profile
python3 tools/rv1126b_cycles.py model.rknn.profile.json --chrome-trace model.json
python3 tools/profile_analyze.py trace.csv model.rknn.profile.json --chrome-trace board.json --llm-summary
```

Open each JSON separately in Perfetto. Model generation only requires a compiler sidecar. The clock starts at submission and advances by predicted integer cycles at the selected frequency. The kernel track groups the compiler's consecutive issue ranges. CORE, DPU, WRB and weight refill events come from the same scheduler as the cycle prediction. Tracks show resource reservations, including backpressure gaps. Busy percentages use the sum of reserved cycles divided by kernel cycles. DMA transfer windows show traffic, including the idle spacing between bursts for standalone DPU and PPU. Counter values are payload bytes divided by the respective predicted service windows in GB/s. Bandwidth is piecewise constant. It excludes register commands and does not resolve individual DRAM transactions.

The board exporter accepts kernel names and issue ranges, PC timing CSVs and AXI samples. It never consumes F3 predictions. PC and AXI use one iteration and one time base including pre-roll. The new runner emits trace.tasks.csv for the AXI iteration. Each boundary records its origin as window, pc or interpolated. Zero-duration intervals denote transitions unresolved by sampling. If the task file is absent only kernel spans and available bandwidth samples are shown. No module busy states are inferred from PC samples.

### Frequency selection and validation

```sh
target/release/rknpu2c model.onnx model.rknn --fp16 --npu-mhz 600
python3 tools/rv1126b_cycles.py model.rknn.profile.json --chrome-trace model-600.json
```

`--npu-mhz` takes a positive integer, enables sidecar generation and leaves RKNN bytes and board clocks unchanged. Plain `--profile` uses the target default of 800 MHz. Rust callers can set `TargetSpec.npu_mhz` for `estimate_engine` and `estimate_schedule_for_target`. The legacy `estimate_schedule` uses the default target. Recompute the schedule when changing clocks. Editing the frequency in a completed sidecar would leave the old stalls and event boundaries in place.

The model assumes a constant frequency throughout one submission and unchanged memory settings. It rounds elapsed picoseconds to cycles after aggregating all beats in a transfer. A 3,875 ns submission becomes 1,535 cycles at 396 MHz, 2,325 at 600 MHz and 3,100 at 800 MHz. The time intercept is a calibration assumption. A single tiny task does not separately measure submission and issue latency. Bank capacity, beat width and burst length are independent of the clock.

The lane sweep supports one slot per clock through 600 MHz and about 17 clocks per 16 slots at 700 and 800 MHz. The model interpolates between those operating points and clamps the issue penalty outside them. Memory time still scales in cycles. The PPU line store and feature write port impose respective floors of 52 and 22 clocks per 256 bytes. The DDR clock was unavailable. Predictions outside 396 to 800 MHz are extrapolations.

The table uses the same FP16 binaries across frequencies, five warmups, 31 full submissions and 20 isolated range replays. Errors are signed against the full driver median. The last column counts absolute errors below 5% across both networks, including submission in each independent replay.

| NPU MHz | MobileNetV2-12 | ResNet50-v2-7 | Isolated kernels |
| ---: | ---: | ---: | ---: |
| 396 | −0.84% | −2.20% | 109/133 |
| 510 | −1.50% | −2.04% | 113/133 |
| 600 | −0.01% | −0.65% | 112/133 |
| 700 | −0.53% | −0.53% | 128/133 |
| 800 | −1.55% | −0.71% | 132/133 |

At 800 MHz all 230 issue predictions matched the previous model. In this new capture the short ResNet50 concat exceeded 5% on isolated replay. Low-frequency errors remain concentrated in refill overlap, short tasks and fused paths. The five-clock cadence suite passed 79/80 measurements. The launch sweep passed 40/72. Both are diagnostic sets separate from the original 800 MHz table below. Reproduce them on an idle board using `tools/rv1126b_probe.py` with `--suite cadence --clocks` or `--suite launch --clocks`. The probe restores the original devfreq cap on exit.

### Scheduling model

The Rust entry point `backend::performance::estimate_engine` takes an EngineGraph, the source Graph, a target and a Plan. It runs aliasing and task splitting in temporary storage. Set `partition` to an engine node index and a candidate data bank count from 4 to 6. Set `nbuf` to run WRB and PPU pairing. The input remains unchanged. This does not cause automatic schedule selection. Sidecar `f3.cycles` follows the final Schedule IR, including actual task interleaving, padding, staged rows, weight reuse and compressed payloads when present. `uncompressed_serial_cycles` provides a reference schedule without WRB and pairing.

The scheduling unit is one issue. The model debits 16-byte beats, groups 16 spatial positions per packet and propagates availability through CORE, DPU, on-chip WRB and AXI. A packet can start draining before its final pixel retires. The next packet can use a slot when the consumer starts. This one-packet credit assumption and the exact placement of transitions inside an issue have not been verified with internal hardware counters. Parallel PPU contention is hypothetical. The paired reproducer timed out.

The following experiments constrain the model. Reproduce the comparisons with `tools/rv1126b_evidence.py`.

* **Lane grouping.** Sweep C and K independently from 16 to 96 in increments of 16 on otherwise identical 36x40 3x3 convolutions. Divide the elapsed time difference between 396 and 800 MHz by the difference in clock periods to cancel fixed wall time. The INT8 32-input by 32-output hypothesis has 4.40% median slot residual. Both asymmetric alternatives exceed 28%. For FP16 the effective 32-input by 16-output hypothesis has 4.65% residual versus 20.04% for 16 by 32. This establishes effective issue grouping, not physical wiring. The 600 MHz data provide a third observation.
* **DPU and WRB.** Varying activation and channel count distinguishes 4-channel LUT issue from normal 8-channel drain. A LUT also incurs two 513-entry table writes. The 32-channel 1x1 chain has the same measured output bytes as a single stage. Its 800 MHz marginal cost rises from 8.29 to 12.29 cycles per pixel. WRB reserves an on-chip port alongside drain. A serial DDR round trip would overcount that work.
* **Depthwise tail.** A single output for a 7x7 reduction over 1,280 FP16 channels requires 1,960 useful tap groups. The 396/800 MHz difference implies about 30,700 frequency-dependent cycles. A full 16-position stripe gives 31,360 slots. Invalid positions do not generate write traffic.
* **Weight residency.** Each of the eight banks holds 64 KiB. Reserve one weight bank for ring wrap. Refill excess bytes on the shared bus during compute. For example, at 640x640 channels, changing the spatial extent from 1x1 to 8x8 increases elapsed time from approximately 139k to 157k cycles despite about 52k additional compute slots. Loading every byte before starting compute exaggerates the increase.
* **Calibration limits.** Integer cycle charges for driver submission, launch, CNA setup, 16-beat service, stripe cadence and surface-stride conflicts are effective observations at one operating point. The model uses 3,875 ns for submission, 400 cycles per ordinary issue and 700 ns for ordinary CNA setup. These intercepts are empirical. The measured 17 elapsed clocks per 16 nominal issue slots cannot distinguish stalls from clock error. DDR frequency was unavailable. Exact FIFO depth, arbitration, prefetch distance and packet timing are open questions. Explicit extrapolations include deconvolution, compressed weights, direct FP16 RGB output, non-pixel broadcasts, spatial rearrangement and unusual conversion tails. The model covers every current ScheduledOpKind but coverage does not imply calibration.

### Replay and measurement

```sh
uv run --with onnx tools/rv1126b_cycles.py
uv run --with onnx tools/rv1126b_cycles.py --resources
uv run --with onnx tools/rv1126b_evidence.py
```

Each tool recompiles the ONNX probes and checks the task schedule against saved hardware measurements. Stored prediction fields are historical. The scoring reference is the driver median of 21 iterations after 5 warmups multiplied by observed MHz. The strict pass condition is absolute relative error below 5%. Commands exit nonzero if any suite falls below 95% coverage at that tolerance. The table summarizes the original suites at 800 MHz, including those that fail this coverage check. The evidence tool also replays every measured clock in the multi-frequency suites.

| 800 MHz suite | Below 5% | P95 error |
| --- | ---: | ---: |
| Original calibration | 833/864 | 4.07% |
| Original development | 644/672 | 4.24% |
| Original blind | 707/720 | 3.38% |
| Bank, tile and WRB probes | 81/82 | 3.47% |
| Transitions | 103/112 | 5.97% |
| Resource blind | 110/112 | 4.62% |
| Clock sweep | 151/156 | 4.33% |
| Lanes | 72/72 | 2.30% |
| Stripes | 81/82 | 2.73% |
| WRB pairs and controls | 47/48 | 3.16% |
| Pressure | 69/89 | 8.77% |
| Tail | 76/102 | 9.77% |
| Path checks | 85/88 | 4.68% |
| Confirmation | 90/90 | 3.23% |
| Tail holdout | 53/65 | 7.66% |
| Weight ring | 20/24 | 6.83% |
| Weight refill | 21/24 | 5.53% |
| Odd surfaces | 44/48 | 6.10% |
| Port holdout | 56/60 | 7.21% |
| Single bank | 27/27 | 3.34% |
| Refill boundary | 52/52 | 3.11% |
| Stride holdout | 15/24 | 9.06% |
| Split drain | 26/26 | 3.80% |
| Short drain | 40/68 | 10.31% |
| Fused secondary read | 15/24 | 10.36% |
| Unfused residual and controls | 18/22 | 8.34% |
| Weight window | 55/60 | 5.04% |
| Reload overlap | 48/63 | 9.28% |

At 800 MHz, 3,639 of 3,876 records pass (3,818 distinct case tuples). The pooled score includes calibration cases and repeated geometries. Of the previous 3,613 records, 3,437 pass versus 3,448 before the latest changes. The six new suites contribute 202/263. The raw driver scores include submission and all spans. The fused secondary read suite includes a trailing activation to keep the Add internal to the graph. Check the emitted span types when comparing these results.

The placement experiment uses a temporary compiler copy with padding before and after the weight section. Total arena length and scratch addresses stay fixed across the eight placements of each shape. Run `uv run --with onnx tools/rv1126b_alignment.py "$board" local/cycles/alignment.jsonl` on an idle board. The 64 placement controls are separate from the table. For the 7x7 FP16 576-to-160 pointwise case, the median over aligned placements was 51.75 us versus 59.50 us at the other six offsets. All eight shapes favored offsets divisible by 256. The estimated service costs are effective timings. The experiment does not identify the DRAM address mapping. The production model reads the packed weight offset modulo 256. Before arena layout the Engine IR estimate uses default service costs.

For fused residuals the primary input uses CNA. The DPU reads an equal-sized skip packet during drain before the result write. The predicted split between read and write slots is a scheduling hypothesis. Odd-stride channel extractions use an effective 39 cycles per 256 bytes and a three-burst setup allowance calibrated against short replay timings including the ResNet50 tail. Isolated setup is sensitive to runner and timer resolution. A one-position depthwise reduction uses a shorter setup and still occupies a complete stripe. The LUT setup includes fetch of two 513-entry register programs.

For unpacked K groups larger than 16 KiB that exhaust the resident prefix, except moderate pointwise spills on long spatial sweeps, the scheduler models alternating refill and execution with one bank of maximum prefetch credit. A group occupying at least half the physical weight capacity prevents overlap. For smaller groups that fit within a bank, the 15 to 27 side-length sweep suggests a startup cost that grows with staged input area. The working hypothesis reserves an additional group per 256 staged positions above a 128-position threshold, leaving room for a refill. This is an empirical scheduling rule. The stride holdout does not establish the input-area dependency. Odd 16-byte surface strides in FP16 depthwise and elementwise paths incur 10 extra service cycles per affected surface with unchanged payload. Both hypotheses require further counter evidence.

### Per-kernel hardware comparison

Collect an uninterrupted run with no concurrent board jobs. Keep the RKNN file and its matching sidecar. Compare their binary identity before using an updated model sidecar on existing measurements.

```sh
./npu-verify run net.rknn --fix-freq --input ramp --warmup 5 --iters 31 \
  --profile-ops --profile-traffic --profile net.csv > net.log
python3 tools/rv1126b_kernels.py net.rknn.profile.json net.csv kernels.csv --replay net.log --require-all isolated
```

The PC column uses each kernel's median within the full submission. The isolated column charges one submission for each replayed range. Signed errors use predicted cycles divided by measured cycles minus one. Zero PC medians remain in the denominator with an empty error field. The adjacent pair metric sums both durations per iteration before computing the median, preserving their shared boundary jitter. Replay changes the execution context and can lose cross-kernel overlap. Use the numeric comparison alongside the two independent Perfetto files. The PC monitor provides no ground truth for internal module utilization.

Use `--require-all pc` for the original whole-network boundaries. Use `--require-all estimated_net` to subtract the estimated 3,100-cycle submit cost from the isolated observations before scoring. This sensitivity check has no independent measurement of the actual per-submit overhead. Any unmeasurable row fails the selected gate.

The final repeat used FP16 compilation, ramp input, 5 warmups, 51 whole submissions at 800 MHz and 20 separate range replays with output checks. The binaries matched the calibration run byte for byte. Both graphs informed the model. This repeat checks stability on the same schedules.

| Network | Driver us | Model us | PC | Isolated | Estimated net |
| --- | ---: | ---: | ---: | ---: | ---: |
| MobileNetV2-12 | 6667.25 | 6570.43 | 54/56 | 56/56 | 55/56 |
| ResNet50-v2-7 including stem | 32980.71 | 32751.07 | 74/77 | 77/77 | 76/77 |

Absolute isolated errors peaked at 4.59% and 4.82%. PC misses were MobileNetV2 0 (LUT initialization) and 6 (strided depthwise), plus ResNet50 73 to 75 (channel slice, reduction and concat). The first has a partially observed start. The three tail tasks occupy only a few sample intervals. Faster PC-only polling raised whole-network latency by about 2% and is excluded from the reference. Removing the nominal submission term leaves MobileNetV2 0 and ResNet50 73 outside tolerance.

### Board collection

Collection uses the static runner at /userdata/rknpu_cycles/verify on an idle board. Use fresh output paths. The optional three-clock sweep temporarily changes devfreq max_freq and restores it on shell exit. Use it for clocks, lanes, stripes, banks and tail. The other suites use the default fixed board clock.

```sh
board=root@leafkvm-3c77.local
mkdir -p local/cycles
uv run --with onnx tools/rv1126b_bench.py "$board" local/cycles/grid.jsonl
uv run --with onnx tools/rv1126b_bench.py "$board" local/cycles/holdout.jsonl --blind
uv run --with onnx tools/rv1126b_bench.py "$board" local/cycles/resources.jsonl --resources
uv run --with onnx tools/rv1126b_probe.py "$board" local/cycles/lanes.jsonl --suite lanes --clocks
uv run --with onnx tools/rv1126b_probe.py "$board" local/cycles/tail_holdout.jsonl --suite tail_holdout
```
