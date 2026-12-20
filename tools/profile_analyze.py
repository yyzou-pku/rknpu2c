#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Analyze RV1126B hardware-timestamp profiling CSV + compiler sidecar JSON.

Joins `npu-verify run --profile <trace.csv>` (plus auto-detected `<stem>.bw.csv`)
with `rknpu2c --profile <full|safe>` `<model>.profile.json` to report per-span
latency, effective GOPS, theoretical & measured DDR bandwidth (GB/s),
operator-type breakdown, and synchronized Perfetto / Chrome Trace JSON.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
from collections import defaultdict
from pathlib import Path


AXI = ("Feature read", "Feature write", "Weight read")


def read_tasks(path, iteration):
    tasks = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            if int(row["iter"]) != iteration:
                continue
            idx = int(row["task"])
            lo, hi = float(row["start_us"]), float(row["end_us"])
            if idx != len(tasks) or hi < lo or (idx and lo != tasks[idx - 1][1]):
                raise ValueError(f"Invalid task sequence in {path}")
            tasks[idx] = (lo, hi, row["start_source"], row["end_source"])
    if not tasks:
        raise ValueError(f"No task timings for iteration {iteration} in {path}")
    return tasks


class BoardTrace:
    def __init__(self, title):
        self.events = []
        self.tracks = {}
        self.add("M", "process_name", args={"name": title})

    def add(self, ph, name, **fields):
        self.events.append({"pid": 1, "ph": ph, "name": name, **fields})

    def interval(self, track, name, lo, hi, args):
        if track not in self.tracks:
            tid = len(self.tracks) + 1
            self.tracks[track] = tid
            self.add("M", "thread_name", tid=tid, args={"name": track})
            self.add("M", "thread_sort_index", tid=tid, args={"sort_index": tid})
        lo, hi = round(lo, 3), round(hi, 3)
        if hi < lo:
            raise ValueError(f"Negative interval on {track}")
        self.add(
            "X",
            name,
            tid=self.tracks[track],
            cat=track,
            ts=lo,
            dur=round(hi - lo, 3),
            args=args,
        )

    def counter(self, name, ts, value):
        self.add("C", name, ts=round(ts, 3), args={"value": round(value, 4)})

    def save(self, path):
        # Preserve the shared PC/AXI clock, including any AXI pre-roll.
        origin = min(e.get("ts", 0) for e in self.events)
        if origin < 0:
            for e in self.events:
                if "ts" in e:
                    e["ts"] = round(e["ts"] - origin, 3)
        path.write_text(
            json.dumps(
                {"traceEvents": self.events}, allow_nan=False, separators=(",", ":")
            )
        )


def bandwidth(trace, samples):
    # The CSV uses interval midpoints. Perfetto holds counters until the next event.
    last = None
    names = (*AXI, "Total")
    for sample in samples:
        t = sample["t_us"] - sample["dt_us"] / 2
        if last is not None and t > last + 0.02:
            for name in names:
                trace.counter(f"AXI {name} GB/s", last, 0)
            trace.interval("Capture gaps", "No AXI samples", last, t, {})
        for name, field in zip(names, ("rd_gbs", "wr_gbs", "wt_gbs", "tot_gbs")):
            trace.counter(f"AXI {name} GB/s", t, sample[field])
        last = t + sample["dt_us"]
    if last is not None:
        for name in names:
            trace.counter(f"AXI {name} GB/s", last, 0)


def title(span):
    return f"[{span['span_idx']}] " + " + ".join(
        f"{op['op_type']} {op['name']}" for op in span["ops"]
    )


def export_board(path, model_name, spans, timings, tasks, samples, iteration):
    trace = BoardTrace(f"Board · {model_name} · iteration {iteration}")
    if tasks and len(tasks) != sum(s["task_end"] - s["task_start"] + 1 for s in spans):
        raise ValueError("Task CSV and kernel map have different task counts")
    for span in spans:
        idx = span["span_idx"]
        first, last = span["task_start"], span["task_end"]
        lo, hi, _ = timings[idx]
        if tasks:
            if abs(tasks[first][0] - lo) > 0.011 or abs(tasks[last][1] - hi) > 0.011:
                raise ValueError(f"Kernel {idx} and task CSV timing mismatch")
            lo, hi = tasks[first][0], tasks[last][1]
        args = {"iteration": iteration, "first_task": first, "last_task": last}
        if hi == lo:
            args["resolution"] = "Unresolved transition"
        trace.interval("Board kernels", title(span), lo, hi, args)
        if tasks:
            for t in range(first, last + 1):
                a, b, left, right = tasks[t]
                trace.interval(
                    "Board PC tasks",
                    f"T{t} · {title(span)}",
                    a,
                    b,
                    {
                        "task": t,
                        "kernel": idx,
                        "start_source": left,
                        "end_source": right,
                    },
                )
    bandwidth(trace, samples)
    trace.save(path)


def quantile(vals, q):
    s = sorted(vals)
    if not s:
        return 0.0
    idx = min(len(s) - 1, int(len(s) * q))
    return s[idx]


def auto_bw_path(csv_path: Path) -> Path | None:
    cand = csv_path.with_name(f"{csv_path.stem}.bw.csv")
    if cand.exists():
        return cand
    cand2 = Path(f"{csv_path}.bw.csv")
    if cand2.exists():
        return cand2
    return None


def load_bw_csv(bw_path: Path):
    bw_iter = None
    samples = []
    with bw_path.open() as f:
        for row in csv.DictReader(f):
            if bw_iter is None:
                bw_iter = int(row["iter"])
            elif int(row["iter"]) != bw_iter:
                raise ValueError("AXI samples must come from one iteration")
            samples.append(
                {
                    "t_us": float(row["t_us"]),
                    "dt_us": float(row["dt_us"]),
                    "tot_gbs": float(row["tot_gbs"]),
                    "rd_gbs": float(row["rd_gbs"]),
                    "wr_gbs": float(row["wr_gbs"]),
                    "wt_gbs": float(row["wt_gbs"]),
                    "rd_bytes": int(row["rd_bytes"]),
                    "wr_bytes": int(row["wr_bytes"]),
                    "wt_bytes": int(row["wt_bytes"]),
                }
            )
    return bw_iter, samples


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", type=Path, help="CSV exported by `npu-verify run --profile`")
    ap.add_argument("meta", type=Path, help="Sidecar `.profile.json` emitted by `rknpu2c --profile`")
    ap.add_argument(
        "--bw-csv",
        type=Path,
        default=None,
        help="Optional bandwidth CSV path (auto-detected `<stem>.bw.csv` by default)",
    )
    ap.add_argument("--tasks-csv",type=Path,help="PC task boundaries (default <stem>.tasks.csv)")
    ap.add_argument("--top", type=int, default=20, help="Number of slowest spans to display")
    ap.add_argument(
        "--chrome-trace",
        type=Path,
        default=None,
        help="Export board-only PC and AXI samples to Perfetto JSON",
    )
    ap.add_argument(
        "--llm-summary",
        action="store_true",
        help="Print a compact LLM-friendly bottleneck digest (roofline, span profiles, opportunities)",
    )
    ap.add_argument(
        "--llm-json",
        type=Path,
        default=None,
        help="Write the compact LLM-friendly bottleneck digest as structured JSON",
    )
    ap.add_argument(
        "--span",
        type=int,
        default=None,
        help="Drill down into a single span's internal resampled bandwidth waveform",
    )
    ap.add_argument(
        "--bin-us",
        type=float,
        default=20.0,
        help="Resampling bin width in microseconds for `--span` drilldown (default: 20)",
    )
    ap.add_argument(
        "--npu-mhz",
        type=float,
        default=None,
        help="Override NPU frequency in MHz (auto-read from trace CSV if present, else 800 MHz)",
    )
    ap.add_argument(
        "--macs-per-cycle",
        type=float,
        default=1024.0,
        help="Peak INT8 MACs/cycle for MacUsage(%%) (RV1126B F3: 1024 INT8 MAC/cycle = 2048 OPs/cycle, 512 FP16 MAC/cycle)",
    )
    ap.add_argument(
        "--ddr-peak-gbs",
        type=float,
        default=5.5,
        help="Practical DDR bandwidth ceiling in GB/s for DDRCycles normalization (default: 5.5)",
    )
    args = ap.parse_args()

    meta = json.loads(args.meta.read_text())
    bw_path = args.bw_csv if args.bw_csv is not None else auto_bw_path(args.csv)
    bw_iter, bw_samples = load_bw_csv(bw_path) if bw_path and bw_path.exists() else (None, [])

    hw_by_iter = {}
    dur_by_span = defaultdict(list)
    start_by_span = defaultdict(list)
    iter_spans = defaultdict(dict)
    csv_npu_mhz = None
    with args.csv.open() as f:
        for row in csv.DictReader(f):
            it = int(row["iter"])
            hw_by_iter[it] = float(row["hw_us"])
            if csv_npu_mhz is None and row.get("npu_mhz"):
                csv_npu_mhz = float(row["npu_mhz"])
            si = int(row["span_idx"])
            st = float(row["start_us"])
            en = float(row["end_us"])
            du = float(row["dur_us"])
            dur_by_span[si].append(du)
            start_by_span[si].append(st)
            iter_spans[it][si] = (st, en, du)

    npu_mhz = args.npu_mhz if args.npu_mhz is not None else (csv_npu_mhz or 800.0)
    # Note: `macs` in profile.json is 2*OH*OW*OC*IC*KH*KW (OPs = 2 * MACs).
    # RV1126B F3 peak: INT8 = 1024 MAC/cycle (2048 OPs/cycle = 1638.4 GOPS @ 800 MHz),
    # FP16 = 512 MAC/cycle (1024 OPs/cycle), DWConv = 64 ch/cycle (128 OPs/cycle), pipe floor = 4 cycles/pixel.
    peak_gops_int8 = (args.macs_per_cycle * 2.0) * npu_mhz / 1e3
    peak_gmacs_s = peak_gops_int8

    hw_vals = list(hw_by_iter.values())
    hw_med = quantile(hw_vals, 0.5)
    trace_iter = bw_iter if bw_iter is not None else min(hw_by_iter,key=lambda it: abs(hw_by_iter[it]-hw_med),default=None)
    if args.chrome_trace and (trace_iter is None or set(iter_spans.get(trace_iter,{})) != {sp["span_idx"] for sp in meta["spans"]}):
        raise ValueError("Incomplete or mismatched kernel timings for the trace iteration")
    hw_min = min(hw_vals) if hw_vals else 0.0
    hw_p95 = quantile(hw_vals, 0.95)

    # Pre-index bandwidth timestamps for fast per-span integration on `bw_iter`.
    bw_ts = [s["t_us"] for s in bw_samples]

    def span_bw_stats(start_us: float, end_us: float):
        if not bw_samples or end_us <= start_us:
            return None
        lo = bisect.bisect_left(bw_ts, start_us)
        hi = bisect.bisect_right(bw_ts, end_us)
        slice_s = bw_samples[lo:hi]
        rd_b = wr_b = wt_b = 0
        sat_cnt = idle_cnt = 0
        dur_us = end_us - start_us
        third = dur_us / 3.0
        p_feat = [0, 0, 0]
        p_wt = [0, 0, 0]
        for s in slice_s:
            rd_b += s["rd_bytes"]
            wr_b += s["wr_bytes"]
            wt_b += s["wt_bytes"]
            if s["tot_gbs"] >= 4.0:
                sat_cnt += 1
            if s["tot_gbs"] < 0.2:
                idle_cnt += 1
            rel = s["t_us"] - start_us
            seg = 0 if rel < third else (1 if rel < 2.0 * third else 2)
            p_feat[seg] += s["rd_bytes"] + s["wr_bytes"]
            p_wt[seg] += s["wt_bytes"]
        n_s = max(len(slice_s), 1)
        tot_b = rd_b + wr_b + wt_b
        seg_us = max(third, 1e-3)
        return {
            "samples": len(slice_s),
            "tot_bytes": tot_b,
            "rd_bytes": rd_b,
            "wr_bytes": wr_b,
            "wt_bytes": wt_b,
            "gbs": tot_b / (dur_us * 1e3),
            "rd_gbs": rd_b / (dur_us * 1e3),
            "wr_gbs": wr_b / (dur_us * 1e3),
            "wt_gbs": wt_b / (dur_us * 1e3),
            "sat_pct": sat_cnt * 100.0 / n_s,
            "idle_pct": idle_cnt * 100.0 / n_s,
            "phase_feat_gbs": [round(b / (seg_us * 1e3), 2) for b in p_feat],
            "phase_wt_gbs": [round(b / (seg_us * 1e3), 2) for b in p_wt],
        }

    def classify_span(gops: float, theo_bytes: int, meas_bw):
        if meas_bw is None:
            return "COMPUTE" if gops >= 500.0 else "UNKNOWN"
        tot_b = meas_bw["tot_bytes"]
        gbs = meas_bw["gbs"]
        wt_share = (meas_bw["wt_bytes"] / tot_b) if tot_b > 0 else 0.0
        amp = (tot_b / theo_bytes) if theo_bytes > 0 else 1.0
        if gops >= 500.0 and gbs < 3.5:
            return "COMPUTE"
        if wt_share >= 0.35 and gbs >= 2.5:
            return "BW_WT"
        if gbs >= 3.5 or meas_bw["sat_pct"] >= 50.0:
            return "TRAFFIC_AMP" if amp >= 1.35 else "BW_FEAT"
        if amp >= 1.35 and gbs >= 2.0:
            return "TRAFFIC_AMP"
        if gops < 150.0 and gbs < 2.0:
            return "OVERHEAD"
        return "MIXED"

    rows = []
    op_type_us = defaultdict(float)
    op_type_cnt = defaultdict(int)
    op_type_macs = defaultdict(int)
    total_span_us = 0.0
    total_macs = 0

    for sp in meta["spans"]:
        si = sp["span_idx"]
        durs = dur_by_span.get(si, [])
        starts = start_by_span.get(si, [0.0])
        med_us = quantile(durs, 0.5)
        p95_us = quantile(durs, 0.95)
        st_us = quantile(starts, 0.5)
        macs = int(sp.get("macs", 0))
        wt_b = int(sp.get("weight_bytes", 0))
        act_b = int(sp.get("act_bytes", 0))
        tot_b = wt_b + act_b
        gops = (macs / (med_us * 1e3)) if med_us > 0 and macs > 0 else 0.0
        gbs = (tot_b / (med_us * 1e3)) if med_us > 0 and tot_b > 0 else 0.0

        # For timeline & measured BW, use the exact same iteration as `bw_samples` when available.
        if bw_iter is not None and si in iter_spans.get(bw_iter, {}):
            tr_st, tr_en, tr_dur = iter_spans[bw_iter][si]
            meas_bw = span_bw_stats(tr_st, tr_en)
        else:
            if args.chrome_trace:
                tr_st, _, tr_dur = iter_spans[trace_iter][si]
            else:
                tr_st, tr_dur = st_us, med_us
            meas_bw = None

        ops = sp.get("ops", [])
        if len(ops) == 1:
            op_type = ops[0]["op_type"]
            op_name = ops[0]["name"]
        elif len(ops) > 1:
            types = []
            for o in ops:
                if not types or types[-1] != o["op_type"]:
                    types.append(o["op_type"])
            op_type = "+".join(types[:3]) + ("+.." if len(types) > 3 else "")
            op_name = f"{ops[0]['name']} .. {ops[-1]['name']} ({len(ops)} ops)"
        else:
            op_type = "Unknown"
            op_name = f"span_{si}"

        total_span_us += med_us
        total_macs += macs
        primary_type = ops[0]["op_type"] if ops else "Unknown"
        op_type_us[primary_type] += med_us
        op_type_cnt[primary_type] += 1
        op_type_macs[primary_type] += macs

        amp = (meas_bw["tot_bytes"] / tot_b) if (meas_bw and tot_b > 0) else None
        tag = classify_span(gops, tot_b, meas_bw)
        span_dtype = sp.get("dtype", "int8")
        span_is_dw = bool(sp.get("is_depthwise", False))
        span_out_px = int(sp.get("out_pixels", 0))
        if span_is_dw:
            span_ops_per_cycle = 128.0
        elif span_dtype == "fp16":
            span_ops_per_cycle = args.macs_per_cycle  # 512 MAC/cycle = 1024 OPs/cycle
        else:
            span_ops_per_cycle = args.macs_per_cycle * 2.0  # 1024 MAC/cycle = 2048 OPs/cycle
        span_peak_gops = span_ops_per_cycle * npu_mhz / 1e3
        mac_usage_pct = (gops / span_peak_gops * 100.0) if span_peak_gops > 0 else 0.0
        compute_cycles = int(round(macs / span_ops_per_cycle)) if span_ops_per_cycle > 0 else 0
        pipe_floor_cycles = span_out_px * 4
        npu_cycles = max(compute_cycles, pipe_floor_cycles) if macs > 0 else pipe_floor_cycles
        eff_bytes = meas_bw["tot_bytes"] if meas_bw else tot_b
        ddr_cycles = (
            int(round((eff_bytes / (args.ddr_peak_gbs * 1e3)) * npu_mhz))
            if args.ddr_peak_gbs > 0 else 0
        )

        rows.append(
            {
                "span_idx": si,
                "task_start": sp["task_start"],
                "task_end": sp["task_end"],
                "task_count": sp["task_count"],
                "start_us": tr_st,
                "trace_dur_us": tr_dur,
                "med_us": med_us,
                "p95_us": p95_us,
                "macs": macs,
                "bytes": tot_b,
                "gops": gops,
                "mac_usage_pct": mac_usage_pct,
                "npu_cycles": npu_cycles,
                "ddr_cycles": ddr_cycles,
                "gbs": gbs,
                "meas_bw": meas_bw,
                "amp": amp,
                "tag": tag,
                "op_type": op_type,
                "op_name": op_name,
            }
        )

    if args.chrome_trace:
        path = args.tasks_csv or args.csv.with_suffix(".tasks.csv")
        tasks = read_tasks(path, trace_iter) if args.tasks_csv or path.exists() else {}
        export_board(args.chrome_trace, meta["model"], meta["spans"], iter_spans[trace_iter],
                     tasks, bw_samples, trace_iter)
        print(f"Wrote Perfetto JSON -> {args.chrome_trace}")

    # Single-span waveform drilldown mode (for progressive LLM/human inspection).
    if args.span is not None:
        match = [r for r in rows if r["span_idx"] == args.span]
        if not match:
            raise SystemExit(f"span {args.span} not found (valid: 0..{len(rows) - 1})")
        r = match[0]
        st, dur = r["start_us"], r["trace_dur_us"]
        en = st + dur
        print(
            f"Span [{r['span_idx']}] tasks={r['task_start']}..{r['task_end']} "
            f"op={r['op_type']} name={r['op_name']}"
        )
        mb = r["meas_bw"]
        if mb:
            amp_s = f"{r['amp']:.2f}x" if r["amp"] is not None else "n/a"
            print(
                f"  dur={dur:.2f}us (med={r['med_us']:.2f}us) gops={r['gops']:.1f} "
                f"meas={mb['gbs']:.2f}GB/s (rd={mb['rd_gbs']:.2f} wr={mb['wr_gbs']:.2f} wt={mb['wt_gbs']:.2f}) "
                f"theo={r['gbs']:.2f}GB/s amp={amp_s} sat={mb['sat_pct']:.0f}% idle={mb['idle_pct']:.0f}% tag={r['tag']}"
            )
            bin_us = max(args.bin_us, 1.0)
            n_bins = max(1, int((dur + bin_us - 1e-6) // bin_us))
            print(f"\n  Resampled waveform (bin={bin_us:.1f}us, {n_bins} bins, scale: 1 char = 0.25 GB/s):")
            print(f"  {'REL_US':>13}  {'TOT':>5} {'RD':>5} {'WR':>5} {'WT':>5}  BAR (R=FeatRd W=FeatWr K=WtRd)")
            print("  " + "-" * 78)
            for b in range(n_bins):
                b0 = st + b * bin_us
                b1 = min(en, b0 + bin_us)
                bdt = max(b1 - b0, 1e-3)
                lo = bisect.bisect_left(bw_ts, b0)
                hi = bisect.bisect_right(bw_ts, b1)
                rd_b = sum(s["rd_bytes"] for s in bw_samples[lo:hi])
                wr_b = sum(s["wr_bytes"] for s in bw_samples[lo:hi])
                wt_b = sum(s["wt_bytes"] for s in bw_samples[lo:hi])
                rd_g = rd_b / (bdt * 1e3)
                wr_g = wr_b / (bdt * 1e3)
                wt_g = wt_b / (bdt * 1e3)
                tot_g = rd_g + wr_g + wt_g
                bar = (
                    "R" * min(24, int(round(rd_g / 0.25)))
                    + "W" * min(24, int(round(wr_g / 0.25)))
                    + "K" * min(24, int(round(wt_g / 0.25)))
                )
                print(
                    f"  {b * bin_us:6.1f}..{min(dur, (b + 1) * bin_us):5.1f}  "
                    f"{tot_g:5.2f} {rd_g:5.2f} {wr_g:5.2f} {wt_g:5.2f}  {bar}"
                )
        else:
            print("  No bandwidth CSV found for this trace.")
        return

    def build_llm_digest():
        tag_us = defaultdict(float)
        for r in rows:
            tag_us[r["tag"]] += r["med_us"]
        sum_rd = sum(s["rd_bytes"] for s in bw_samples) / 1e6 if bw_samples else 0.0
        sum_wr = sum(s["wr_bytes"] for s in bw_samples) / 1e6 if bw_samples else 0.0
        sum_wt = sum(s["wt_bytes"] for s in bw_samples) / 1e6 if bw_samples else 0.0
        tot_mb = sum_rd + sum_wr + sum_wt
        iter_hw = hw_by_iter.get(bw_iter, hw_med) if bw_iter is not None else hw_med
        avg_gbs = (tot_mb * 1e3 / iter_hw) if iter_hw > 0 else 0.0

        sorted_spans = sorted(rows, key=lambda r: r["med_us"], reverse=True)
        hot = []
        cum = 0.0
        for r in sorted_spans:
            if len(hot) >= args.top and (total_span_us > 0 and cum / total_span_us >= 0.85):
                break
            if len(hot) >= max(args.top, 25):
                break
            cum += r["med_us"]
            mb = r["meas_bw"]
            entry = {
                "span": r["span_idx"],
                "tasks": f"{r['task_start']}..{r['task_end']}" if r["task_start"] != r["task_end"] else str(r["task_start"]),
                "op": r["op_type"],
                "name": r["op_name"],
                "us": round(r["med_us"], 1),
                "pct": round(r["med_us"] * 100.0 / total_span_us, 1) if total_span_us > 0 else 0.0,
                "gops": round(r["gops"], 1),
                "mac_pct": round(r["mac_usage_pct"], 1),
                "npu_cyc": r["npu_cycles"],
                "ddr_cyc": r["ddr_cycles"],
                "tag": r["tag"],
            }
            if mb:
                entry.update(
                    {
                        "gbs": round(mb["gbs"], 2),
                        "rd_wr_wt": [round(mb["rd_gbs"], 2), round(mb["wr_gbs"], 2), round(mb["wt_gbs"], 2)],
                        "theo_gbs": round(r["gbs"], 2),
                        "amp": round(r["amp"], 2) if r["amp"] is not None else None,
                        "sat_pct": round(mb["sat_pct"], 0),
                        "idle_pct": round(mb["idle_pct"], 0),
                        "phase_feat": mb["phase_feat_gbs"],
                        "phase_wt": mb["phase_wt_gbs"],
                    }
                )
            hot.append(entry)

        # Opportunities aggregation
        move_ops = [r for r in rows if any(k in r["op_type"] for k in ("Concat", "Resize", "Add", "Transpose", "Reshape"))]
        amp_ops = [r for r in rows if r["amp"] is not None and r["amp"] >= 1.30 and r["med_us"] >= 50.0]
        wt_ops = [
            r for r in rows
            if r["meas_bw"] and r["meas_bw"]["tot_bytes"] > 0
            and (r["meas_bw"]["wt_bytes"] / r["meas_bw"]["tot_bytes"]) >= 0.30
            and r["med_us"] >= 50.0
        ]
        return {
            "model": meta["model"],
            "mode": meta["mode"],
            "npu_mhz": round(npu_mhz, 1),
            "hw_med_us": round(hw_med, 1),
            "eff_tops": round((total_macs / (hw_med * 1e6)) if hw_med > 0 else 0.0, 3),
            "mac_usage_pct": round(((total_macs / (hw_med * 1e3)) / peak_gmacs_s * 100.0) if (hw_med > 0 and peak_gmacs_s > 0) else 0.0, 1),
            "ddr": {
                "total_mb": round(tot_mb, 2),
                "rd_mb": round(sum_rd, 2),
                "wr_mb": round(sum_wr, 2),
                "wt_mb": round(sum_wt, 2),
                "avg_gbs": round(avg_gbs, 2),
            },
            "time_by_bottleneck_pct": {
                k: round(v * 100.0 / total_span_us, 1)
                for k, v in sorted(tag_us.items(), key=lambda kv: kv[1], reverse=True)
            } if total_span_us > 0 else {},
            "hot_spans": hot,
            "opportunities": {
                "data_movement_spans": len(move_ops),
                "data_movement_us": round(sum(r["med_us"] for r in move_ops), 1),
                "data_movement_pct": round(sum(r["med_us"] for r in move_ops) * 100.0 / total_span_us, 1) if total_span_us > 0 else 0.0,
                "high_amp_spans": [
                    {"span": r["span_idx"], "us": round(r["med_us"], 1), "amp": round(r["amp"], 2), "op": r["op_type"]}
                    for r in sorted(amp_ops, key=lambda x: x["med_us"], reverse=True)[:8]
                ],
                "weight_heavy_spans": [
                    {"span": r["span_idx"], "us": round(r["med_us"], 1), "wt_gbs": round(r["meas_bw"]["wt_gbs"], 2), "op": r["op_type"]}
                    for r in sorted(wt_ops, key=lambda x: x["med_us"], reverse=True)[:8]
                ],
            },
        }

    if args.llm_json or args.llm_summary:
        digest = build_llm_digest()
        if args.llm_json:
            args.llm_json.write_text(json.dumps(digest, indent=2))
            print(f"Wrote LLM summary JSON -> {args.llm_json}")
        if args.llm_summary:
            print(f"# RV1126B Profile Digest: {digest['model']} (mode={digest['mode']}, NPU={digest['npu_mhz']}MHz)")
            d = digest["ddr"]
            print(
                f"HW={digest['hw_med_us']}us | {digest['eff_tops']} TOPS (MAC={digest['mac_usage_pct']}%) | "
                f"DDR={d['total_mb']}MB (rd={d['rd_mb']} wr={d['wr_mb']} wt={d['wt_mb']}) avg={d['avg_gbs']}GB/s"
            )
            bt = ", ".join(f"{k}={v}%" for k, v in digest["time_by_bottleneck_pct"].items())
            print(f"Bottleneck split: {bt}")
            print(
                f"\n## Hot Spans ({len(digest['hot_spans'])} spans, "
                f"{sum(s['pct'] for s in digest['hot_spans']):.1f}% of time):"
            )
            print(
                f"{'SP':>3} {'US':>6} {'%':>4} {'MAC%':>4} {'GB/s':>5} {'RD/WR/WT':<15} "
                f"{'AMP':>5} {'SAT':>3} {'IDL':>3} {'TAG':<11} {'OP':<22} NAME"
            )
            for s in digest["hot_spans"]:
                rww = "/".join(f"{x:.1f}" for x in s["rd_wr_wt"]) if "rd_wr_wt" in s else "-"
                amp_s = f"{s['amp']:.2f}x" if s.get("amp") is not None else "-"
                sat_s = f"{int(s['sat_pct']):>2}%" if "sat_pct" in s else "-"
                idl_s = f"{int(s['idle_pct']):>2}%" if "idle_pct" in s else "-"
                gbs_s = f"{s['gbs']:5.2f}" if "gbs" in s else "    -"
                print(
                    f"{s['span']:>3} {s['us']:>6.1f} {s['pct']:>4.1f} {s['mac_pct']:>3.0f}% {gbs_s} {rww:<15} "
                    f"{amp_s:>5} {sat_s:>3} {idl_s:>3} {s['tag']:<11} {s['op'][:22]:<22} {s['name']}"
                )
            opp = digest["opportunities"]
            print(
                f"\n## Optimization Opportunities:\n"
                f"- Data-movement ops (Concat/Resize/Add): {opp['data_movement_spans']} spans, "
                f"{opp['data_movement_us']}us ({opp['data_movement_pct']}%)"
            )
            if opp["high_amp_spans"]:
                ha = ", ".join(f"S{x['span']}({x['op']} {x['us']}us {x['amp']}x)" for x in opp["high_amp_spans"])
                print(f"- Traffic amplification (>=1.3x): {ha}")
            if opp["weight_heavy_spans"]:
                wh = ", ".join(f"S{x['span']}({x['op']} {x['us']}us wt={x['wt_gbs']}GB/s)" for x in opp["weight_heavy_spans"])
                print(f"- Weight-heavy spans (>=30% WtRd): {wh}")
            print("\nTip: drill down any span with `--span <SP> --bin-us 20`")
            return

    eff_tops = (total_macs / (hw_med * 1e6)) if hw_med > 0 else 0.0
    eff_mac_pct = ((total_macs / (hw_med * 1e3)) / peak_gmacs_s * 100.0) if (hw_med > 0 and peak_gmacs_s > 0) else 0.0
    print(f"Model      : {meta['model']} (mode={meta.get('mode', 'pc_status')}, NPU={npu_mhz:.0f} MHz)")
    if "total_tasks" in meta:
        print(
            f"Tasks      : {meta['total_tasks']} tasks, {len(meta['spans'])} operator spans (zero instrumentation)"
        )
    else:
        print(
            f"Tasks      : {meta['total_orig_tasks']} orig -> {meta['total_emitted_tasks']} emitted "
            f"({meta['marker_count']} markers, skipped: reuse={meta.get('skipped_reuse', 0)}, "
            f"dpu_noraw={meta.get('skipped_dpu_noraw', 0)})"
        )
    print(
        f"HW Latency : med={hw_med:.2f} us  min={hw_min:.2f} us  p95={hw_p95:.2f} us  "
        f"({len(hw_vals)} iters) | sum(spans)={total_span_us:.2f} us"
    )
    print(f"Compute    : {total_macs / 1e9:.3f} GMACs -> {eff_tops:.3f} effective TOPS (MacUsage={eff_mac_pct:.1f}%)")
    if bw_samples:
        sum_rd = sum(s["rd_bytes"] for s in bw_samples) / 1e6
        sum_wr = sum(s["wr_bytes"] for s in bw_samples) / 1e6
        sum_wt = sum(s["wt_bytes"] for s in bw_samples) / 1e6
        tot_mb = sum_rd + sum_wr + sum_wt
        peak_gbs = max(s["tot_gbs"] for s in bw_samples)
        iter_hw = hw_by_iter.get(bw_iter, hw_med)
        avg_gbs = (tot_mb * 1e3 / iter_hw) if iter_hw > 0 else 0.0
        print(
            f"DDR Traffic: total={tot_mb:.2f} MB (FeatRd={sum_rd:.2f}, FeatWr={sum_wr:.2f}, WtRd={sum_wt:.2f}) | "
            f"avg={avg_gbs:.2f} GB/s  peak={peak_gbs:.2f} GB/s  (iter={bw_iter}, {len(bw_samples)} samples)"
        )

    print("\nBy Operator Type:")
    print(f"  {'OP TYPE':<22} {'SPANS':>5} {'TIME(us)':>10} {'SHARE':>7} {'GMACs':>8}")
    print("  " + "-" * 58)
    for k, v in sorted(op_type_us.items(), key=lambda kv: kv[1], reverse=True):
        share = (v * 100.0 / total_span_us) if total_span_us > 0 else 0.0
        print(
            f"  {k:<22} {op_type_cnt[k]:>5} {v:>10.2f} {share:>6.1f}% {op_type_macs[k]/1e9:>8.3f}"
        )

    top_rows = sorted(rows, key=lambda r: r["med_us"], reverse=True)[: args.top]
    print(f"\nTop {len(top_rows)} Slowest Spans:")
    if bw_samples:
        print(
            f"  {'SPAN':>4} {'TASKS':<9} {'MED(us)':>9} {'P95(us)':>9} {'SHARE':>6} "
            f"{'MAC%':>5} {'MEAS':>6} {'THEO':>6}  {'OP TYPE':<18} NAME"
        )
        print("  " + "-" * 104)
    else:
        print(
            f"  {'SPAN':>4} {'TASKS':<9} {'MED(us)':>9} {'P95(us)':>9} {'SHARE':>6} "
            f"{'MAC%':>5} {'GB/s':>6}  {'OP TYPE':<18} NAME"
        )
        print("  " + "-" * 96)
    for r in top_rows:
        share = (r["med_us"] * 100.0 / total_span_us) if total_span_us > 0 else 0.0
        t_rng = (
            f"{r['task_start']}"
            if r["task_start"] == r["task_end"]
            else f"{r['task_start']}..{r['task_end']}"
        )
        if bw_samples:
            mgbs = r["meas_bw"]["gbs"] if r["meas_bw"] else 0.0
            print(
                f"  {r['span_idx']:>4} {t_rng:<9} {r['med_us']:>9.2f} {r['p95_us']:>9.2f} "
                f"{share:>5.1f}% {r['mac_usage_pct']:>4.1f}% {mgbs:>6.2f} {r['gbs']:>6.2f}  {r['op_type']:<18} {r['op_name']}"
            )
        else:
            print(
                f"  {r['span_idx']:>4} {t_rng:<9} {r['med_us']:>9.2f} {r['p95_us']:>9.2f} "
                f"{share:>5.1f}% {r['mac_usage_pct']:>4.1f}% {r['gbs']:>6.2f}  {r['op_type']:<18} {r['op_name']}"
            )



if __name__ == "__main__":
    main()
