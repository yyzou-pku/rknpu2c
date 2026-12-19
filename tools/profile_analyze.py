#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Analyze RV1126B hardware-timestamp profiling CSV + compiler sidecar JSON.

Joins `npu-verify --profile-csv <trace.csv>` with `rknpu2c --profile <full|safe>`
`<model>.profile.json` to report per-span latency, effective GOPS, effective DDR
bandwidth (GB/s), operator-type breakdown, and optional Perfetto / Chrome Trace JSON.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def quantile(vals, q):
    s = sorted(vals)
    if not s:
        return 0.0
    idx = min(len(s) - 1, int(len(s) * q))
    return s[idx]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", type=Path, help="CSV exported by `npu-verify run --profile-csv`")
    ap.add_argument("meta", type=Path, help="Sidecar `.profile.json` emitted by `rknpu2c --profile`")
    ap.add_argument("--top", type=int, default=20, help="Number of slowest spans to display")
    ap.add_argument(
        "--chrome-trace",
        type=Path,
        default=None,
        help="Optional path to write Chrome Trace / Perfetto JSON",
    )
    args = ap.parse_args()

    meta = json.loads(args.meta.read_text())
    spans_by_idx = {sp["span_idx"]: sp for sp in meta["spans"]}

    hw_by_iter = {}
    dur_by_span = defaultdict(list)
    start_by_span = defaultdict(list)
    with args.csv.open() as f:
        for row in csv.DictReader(f):
            it = int(row["iter"])
            hw_by_iter[it] = float(row["hw_us"])
            si = int(row["span_idx"])
            dur_by_span[si].append(float(row["dur_us"]))
            start_by_span[si].append(float(row["start_us"]))

    hw_vals = list(hw_by_iter.values())
    hw_med = quantile(hw_vals, 0.5)
    hw_min = min(hw_vals) if hw_vals else 0.0
    hw_p95 = quantile(hw_vals, 0.95)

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

        rows.append(
            {
                "span_idx": si,
                "task_start": sp["task_start"],
                "task_end": sp["task_end"],
                "task_count": sp["task_count"],
                "start_us": st_us,
                "med_us": med_us,
                "p95_us": p95_us,
                "macs": macs,
                "bytes": tot_b,
                "gops": gops,
                "gbs": gbs,
                "op_type": op_type,
                "op_name": op_name,
            }
        )

    eff_tops = (total_macs / (hw_med * 1e6)) if hw_med > 0 else 0.0
    print(f"Model      : {meta['model']} (mode={meta['mode']})")
    print(
        f"Tasks      : {meta['total_orig_tasks']} orig -> {meta['total_emitted_tasks']} emitted "
        f"({meta['marker_count']} markers, skipped: reuse={meta.get('skipped_reuse', 0)}, "
        f"dpu_noraw={meta.get('skipped_dpu_noraw', 0)})"
    )
    print(
        f"HW Latency : med={hw_med:.2f} us  min={hw_min:.2f} us  p95={hw_p95:.2f} us  "
        f"({len(hw_vals)} iters) | sum(spans)={total_span_us:.2f} us"
    )
    print(f"Compute    : {total_macs / 1e9:.3f} GMACs -> {eff_tops:.3f} effective TOPS")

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
    print(
        f"  {'SPAN':>4} {'TASKS':<9} {'MED(us)':>9} {'P95(us)':>9} {'SHARE':>6} "
        f"{'GOPS':>7} {'GB/s':>6}  {'OP TYPE':<18} NAME"
    )
    print("  " + "-" * 98)
    for r in top_rows:
        share = (r["med_us"] * 100.0 / total_span_us) if total_span_us > 0 else 0.0
        t_rng = (
            f"{r['task_start']}"
            if r["task_start"] == r["task_end"]
            else f"{r['task_start']}..{r['task_end']}"
        )
        print(
            f"  {r['span_idx']:>4} {t_rng:<9} {r['med_us']:>9.2f} {r['p95_us']:>9.2f} "
            f"{share:>5.1f}% {r['gops']:>7.1f} {r['gbs']:>6.2f}  {r['op_type']:<18} {r['op_name']}"
        )

    if args.chrome_trace:
        events = []
        for r in rows:
            events.append(
                {
                    "name": f"[{r['span_idx']}] {r['op_type']} {r['op_name']}",
                    "cat": r["op_type"],
                    "ph": "X",
                    "ts": round(r["start_us"], 2),
                    "dur": round(max(r["med_us"], 0.01), 2),
                    "pid": 1,
                    "tid": 1,
                    "args": {
                        "task_start": r["task_start"],
                        "task_end": r["task_end"],
                        "task_count": r["task_count"],
                        "macs": r["macs"],
                        "bytes": r["bytes"],
                        "gops": round(r["gops"], 2),
                        "gb_s": round(r["gbs"], 2),
                    },
                }
            )
        args.chrome_trace.write_text(json.dumps({"traceEvents": events}, indent=2))
        print(f"\nWrote Chrome Trace / Perfetto JSON -> {args.chrome_trace}")


if __name__ == "__main__":
    main()
