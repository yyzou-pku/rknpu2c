---
name: rv1126b-profile
description: >-
  Profile RV1126B RKNN models compiled by rknpu2c using single-submit hardware
  timestamps and clock-synchronized 1 us DDR bandwidth counters, then diagnose
  compute vs. memory bottlenecks via compact LLM digests and per-span drilldowns.
  Use whenever asked to profile a model, analyze NPU latency/bandwidth, find
  slow operators, or propose compiler performance optimizations on RV1126B.
---

# RV1126B NPU Profiling & Bottleneck Diagnosis

Use this workflow to profile any model compiled by `rknpu2c` on an RV1126B board and diagnose whether slow operators are **compute-bound**, **feature-bandwidth-bound**, **weight-bandwidth-bound**, **traffic-amplified**, or **sync/overhead-bound**.

> [!IMPORTANT]
> **Context-window discipline**: NEVER read raw `*.bw.csv` (10k–400k rows) or Perfetto `*.json` traces directly into context. Always start with `tools/profile_analyze.py --llm-summary` (~80–120 lines), and only inspect individual suspicious spans with `--span <idx> --bin-us <N>`.

## Step 1 — Compile with Zero-Instrumentation Metadata Sidecar (Host)

Compile the model with `--profile` (the `.rknn` binary is 100% unmodified; this only emits `<out.rknn>.profile.json` with per-operator task ranges, MACs, dtype, and theoretical traffic):

```bash
./target/release/rknpu2c <model.onnx> <out.rknn> --soc rv1126b --profile [quant/shape flags...]
# Produces: unmodified <out.rknn> and <out.rknn>.profile.json
```

## Step 2 — Capture Single-Submit Trace + 1 us DDR Bandwidth (Board)

Upload `<out.rknn>` and `<out.rknn>.profile.json` to the RV1126B board (never use `/tmp`; use a subdirectory under `/userdata/` or `/root/`), then run `npu-verify` with `--profile`:

```bash
./npu-verify run <out.rknn> --input <input.f32|ramp> --warmup 2 --iters 10 --fix-freq --profile trace.csv
```

What `--profile trace.csv` does automatically (zero kernel module, zero RegCmd instrumentation):
- Auto-loads `<out.rknn>.profile.json` if present (or synthesizes spans from the RKNN op table on any unmodified `.rknn`).
- Samples `PC_TASK_STATUS` (`0x2200_0048`) and AXI traffic counters (`0x2200_2234` `FeatWr`, `0x2200_2238` `FeatRd`, `0x2200_223c` `WtRd`; 16 B/unit) read-only via `/dev/mem` at ~1 us cadence on `CNTVCT_EL0` (24 MHz), holding `22000000.npu` runtime PM active during capture.
- Writes exact per-operator `trace.csv` (covering every task including `reuse`/`nbuf_wrb`/`dpu_noraw`) and clock-synchronized `trace.bw.csv` for the median-latency iteration.

Pull `trace.csv` and `trace.bw.csv` back to the host (under `local/`).

## Step 3 — Read the Compact LLM Digest First

Run `tools/profile_analyze.py` with `--llm-summary` (or `--llm-json <out.json>` if you need machine-readable JSON):

```bash
python3 tools/profile_analyze.py trace.csv <out.rknn>.profile.json --llm-summary --top 20
```

### How to Interpret the Columns

| Column | Meaning | Actionable Signal |
| :--- | :--- | :--- |
| `GOPS` | Effective compute throughput (`MACs / med_us`) | `>= 500` on RV1126B indicates strong MAC utilization |
| `GB/s` & `RD/WR/WT` | Measured NPU AXI bandwidth: `FeatRd / FeatWr / WtRd` | RV1126B DDR3-1600 practical ceiling is `~5.0–6.4 GB/s`; bursts `> 10 GB/s` indicate on-chip NBUF SRAM traffic |
| `AMP` | `meas_bytes / theo_bytes` (traffic amplification) | `AMP < 0.85`: NBUF/WRB reuse working well. `AMP >= 1.30`: redundant DDR reads/writes (tiling spill, missing WRB/fusion, or padding overhead) |
| `SAT` | % of 1 us samples with `tot_gbs >= 4.0 GB/s` | High `SAT` (`>= 50%`) confirms sustained DDR saturation |
| `IDL` | % of 1 us samples with `tot_gbs < 0.2 GB/s` | High `IDL` + low `GOPS` exposes `pc_sync` stalls, tiny-task launch overhead, or pipeline bubbles |
| `TAG` | Auto-classified bottleneck | `COMPUTE`, `BW_FEAT`, `BW_WT`, `TRAFFIC_AMP`, `OVERHEAD`, `MIXED` |

### Mapping Bottleneck Tags to `rknpu2c` Compiler Optimizations

- **`BW_FEAT` on `Concat` / `Resize` / `Add`**: Check zero-copy / in-place output layout alignment, stride-based concat elimination, or fusing elementwise ops into producer DPU epilogues (`src/transformation/`).
- **`TRAFFIC_AMP` (`AMP >= 1.3`)**: Inspect tiling (`src/backend/tiling.rs`), NBUF allocation (`src/backend/nbuf.rs`), and WRB fusion eligibility (`src/transformation/passes/`).
- **`BW_WT` (`WtRd` share >= 30%)**: Test `--compress-weight` (`src/backend/compress.rs`) and check weight reuse / channel grouping.
- **`OVERHEAD` (high `IDL`, low `GOPS`, low `GB/s`)**: Check unnecessary `pc_sync()` barriers (`src/backend/regcmd.rs`) or fragmented tiny tasks.
- **`COMPUTE` (`GOPS >= 500`, low `GB/s`)**: Already near silicon MAC ceiling; further gains require quantization/pruning or fewer MACs, not memory layout changes.

## Step 4 — Drill Down into Individual Spans on Demand

Once you identify 1–3 suspicious spans from `--llm-summary`, inspect their internal resampled bandwidth waveform (typically 20–50 lines):

```bash
python3 tools/profile_analyze.py trace.csv <out.rknn>.profile.json --span <SPAN_IDX> --bin-us 20
```

Use `--bin-us 5` or `10` for short spans (`< 200 us`), and `--bin-us 20` or `50` for long spans (`>= 500 us`). Look for:
- Front-loaded `K` (`WtRd`) stalls before compute starts (weight prefetch / compression opportunity).
- Sustained `R`/`W` (`FeatRd`/`FeatWr`) walls across the whole span (memory-bound data movement).
- Empty gaps inside multi-task spans (cross-task `pc_sync` bubble or ping-pong stall).

## Optional — Perfetto Trace for Human Visualization

When the user wants to visually inspect the timeline in `https://ui.perfetto.dev`:

```bash
python3 tools/profile_analyze.py trace.csv <out.rknn>.profile.json --chrome-trace trace.json
```
