// SPDX-License-Identifier: AGPL-3.0-only
//! Prediction-only Perfetto events. Keep time in NPU cycles until serialization.

use super::{schedule_spans, ScheduledProgram};
use crate::backend::performance::{estimate_schedule_for_target, pipeline, Issue};
use crate::target::TargetSpec;
use anyhow::{ensure, Context, Result};
use serde::Serialize;
use serde_json::value::{to_raw_value, RawValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{BufWriter, Write};
use std::path::Path;

const AXI: [&str; 3] = ["Feature read", "Feature write", "Weight read"];
const ENGINES: [&str; 5] = ["CNA", "CORE", "DPU", "PPU", "NBUF_WRB"];

#[derive(Default, Serialize)]
struct Trace {
    #[serde(skip)]
    mhz: u16,
    #[serde(skip)]
    tracks: BTreeMap<String, usize>,
    // Store compact events instead of retaining a JSON tree for every packet.
    #[serde(rename = "traceEvents")]
    events: Vec<Box<RawValue>>,
    // Sum rate changes at equal timestamps before publishing counters.
    #[serde(skip)]
    changes: BTreeMap<u64, [f64; 3]>,
}

impl Trace {
    fn push(&mut self, event: Value) {
        self.events
            .push(to_raw_value(&event).expect("serializable JSON value"));
    }

    fn interval(&mut self, track: &str, name: &str, start: u64, end: u64, args: Value) {
        let tid = if let Some(&id) = self.tracks.get(track) {
            id
        } else {
            let id = self.tracks.len() + 1;
            self.tracks.insert(track.to_owned(), id);
            self.push(json!({"pid":1,"tid":id,"ph":"M","name":"thread_name","args":{"name":format!("Model {track}")}}));
            id
        };
        let us = |cycles: u64| cycles as f64 / f64::from(self.mhz);
        self.push(
            json!({"pid":1,"tid":tid,"ph":"X","cat":format!("Model {track}"),"name":name,
            "ts":us(start),"dur":us(end-start),"args":args}),
        );
    }

    fn counter(&mut self, name: &str, cycle: u64, value: f64) {
        self.push(json!({"pid":1,"ph":"C","name":format!("Model {name}"),
            "ts":cycle as f64 / f64::from(self.mhz),"args":{"value":value}}));
    }

    fn bandwidth(&mut self) {
        let mut rates = [0.0; 3];
        for (cycle, delta) in std::mem::take(&mut self.changes) {
            for (k, channel) in AXI.iter().enumerate() {
                rates[k] += delta[k];
                if rates[k].abs() < 1e-10 {
                    rates[k] = 0.0;
                }
                self.counter(&format!("AXI {channel} GB/s"), cycle, rates[k]);
            }
            self.counter("AXI Total GB/s", cycle, rates.iter().sum());
        }
    }
}

#[derive(Clone, Copy)]
struct Window {
    start: u64,
    end: u64,
    bytes: u64,
}

// Coalesce adjacent reservations only when the transfer rate stays constant.
fn windows(i: &Issue) -> BTreeMap<String, Vec<Window>> {
    let mut tracks = BTreeMap::<String, Vec<Window>>::new();
    let mut add = |name: &str, start, end, bytes: u64| {
        if start == end && bytes == 0 {
            return;
        }
        let row = tracks.entry(name.to_owned()).or_default();
        if let Some(last) = row.last_mut() {
            if last.end == start
                && u128::from(last.bytes) * u128::from(end - start)
                    == u128::from(bytes) * u128::from(last.end - last.start)
            {
                last.end = end;
                last.bytes += bytes;
                return;
            }
        }
        row.push(Window { start, end, bytes });
    };
    let w = i.primary;
    let t = i.startup;
    add("Weight read", t - i.load, t, w.weights - i.streamed_bytes);
    add("CNA", t, t + i.cna, 0);
    pipeline(i, |name, a, b, size| add(name, t + a, t + b, size));
    if w.output_pixels == 0 {
        add("DPU", t, t + i.dpu, 0);
    }
    add("PPU", t, t + i.ppu, 0);
    if let Some(pool) = i.parallel {
        if pool.read > 0 {
            add("PPU Feature read", t, t + i.ppu, pool.read);
        }
        if pool.write > 0 {
            add("PPU Feature write", t, t + i.ppu, pool.write);
        }
    }
    // Packet events already account for residual reads and convolution writes.
    if w.read > w.residual_bytes {
        let end = if !w.ppu && i.cna > 0 {
            t + i.cna
        } else {
            i.cycles
        };
        add(AXI[0], t, end, w.read - w.residual_bytes);
    }
    if w.output_pixels == 0 && w.write > 0 {
        let start = if w.ppu { t } else { t + i.write_start };
        add(AXI[1], start, i.cycles, w.write);
    }
    tracks
}

pub(crate) fn write_perfetto(
    prog: &ScheduledProgram<'_>,
    target: &TargetSpec,
    out: &Path,
    path: &Path,
) -> Result<()> {
    let model = estimate_schedule_for_target(prog, target);
    let total = model.cycles.context("Incomplete schedule prediction")?;
    let name = out.file_name().unwrap_or_default().to_string_lossy();
    let mut trace = Trace {
        mhz: model.mhz,
        ..Trace::default()
    };
    trace.push(json!({
        "pid": 1, "ph": "M", "name": "process_name",
        "args": {"name": format!("Model · {name}")}
    }));
    let mut cursor = model.submit_cycles;
    trace.interval(
        "submission",
        "Submit",
        0,
        cursor,
        json!({"cycles":cursor,"mhz":model.mhz}),
    );
    let mut next = 0;
    for span in schedule_spans(prog) {
        let k = span.span_idx;
        let title = format!("[{k}] {} {}", span.op_type, span.op_name);
        let lo = cursor;
        let mut busy = BTreeMap::<String, u64>::new();
        let mut extrapolated = false;
        ensure!(
            span.task_start == next && span.task_end < model.issues.len(),
            "Invalid kernel {k} range"
        );
        for task in span.task_start..=span.task_end {
            let i = model.issues[task].as_ref().context("Missing F3 issue")?;
            let primary = i.primary;
            extrapolated |= primary.extrapolated || i.parallel.is_some();
            let name = format!("T{task} · {title}");
            let mut args = serde_json::to_value(primary)?;
            let fields = args.as_object_mut().expect("F3 work fields");
            fields.insert("paired_ppu".into(), json!(i.parallel.is_some()));
            fields.insert("group_refill".into(), json!(i.group_refill));
            for (key, value) in [
                ("task", task as u64),
                ("kernel", k as u64),
                ("start_cycle", cursor),
                ("cycles", i.cycles),
                ("core_cycles", i.core),
                ("cna_cycles", i.cna),
                ("dpu_cycles", i.dpu),
                ("ppu_cycles", i.ppu),
                ("wrb_cycles", i.wrb),
                ("axi_cycles", i.axi),
                ("startup_cycles", i.startup),
                ("load_cycles", i.load),
                ("streamed_bytes", i.streamed_bytes),
                ("stream_cycles", i.stream),
                ("burst_cycles", i.burst_cycles),
                ("weight_burst_ps", i.weight_burst_ps),
                ("refill_credit_bytes", i.refill_credit_bytes),
                ("write_start_cycles", i.write_start),
                ("write_service_cycles", i.write_service),
            ] {
                fields.insert(key.into(), value.into());
            }
            trace.interval("issues", &name, cursor, cursor + i.cycles, args);
            trace.interval(
                "setup",
                &name,
                cursor,
                cursor + i.startup - i.load,
                json!({"task":task}),
            );
            let mut payload = [0u64; 3];
            for (track, windows) in windows(i) {
                let channel = track.strip_prefix("PPU ").unwrap_or(&track);
                let active = busy.entry(track.clone()).or_default();
                for Window { start, end, bytes } in windows {
                    ensure!(
                        start < end && end <= i.cycles,
                        "Invalid {track} window at task {task}"
                    );
                    let duration = end - start;
                    *active += duration;
                    let mut args = json!({"task":task,"kernel":k,"active_cycles":duration});
                    if bytes > 0 {
                        let n = AXI
                            .iter()
                            .position(|&s| s == channel)
                            .context("Unknown AXI channel")?;
                        payload[n] += bytes;
                        args["bytes"] = json!(bytes);
                        let rate = bytes as f64 * f64::from(model.mhz) / (1000.0 * duration as f64);
                        trace.changes.entry(cursor + start).or_default()[n] += rate;
                        trace.changes.entry(cursor + end).or_default()[n] -= rate;
                    }
                    trace.interval(&track, &name, cursor + start, cursor + end, args);
                }
            }
            let p = i.parallel.unwrap_or_default();
            ensure!(
                payload
                    == [
                        primary.read + p.read,
                        primary.write + p.write,
                        primary.weights + p.weights
                    ],
                "AXI payload mismatch at task {task}"
            );
            cursor += i.cycles;
            next += 1;
        }
        let mut args = json!({"cycles":cursor-lo,"first_task":span.task_start,"last_task":span.task_end,"extrapolated":extrapolated});
        for engine in ENGINES.into_iter().chain(AXI) {
            let label = if AXI.contains(&engine) {
                "transfer window"
            } else {
                "busy"
            };
            let pct =
                100.0 * busy.get(engine).copied().unwrap_or_default() as f64 / (cursor - lo) as f64;
            args[format!("{engine} {label} %")] = json!(pct);
            trace.counter(&format!("{engine} kernel {label} %"), lo, pct);
        }
        trace.interval("kernels", &title, lo, cursor, args);
    }
    ensure!(
        cursor == total && next == model.issues.len(),
        "Trace and F3 schedule disagree"
    );
    trace.bandwidth();
    let mut writer = BufWriter::new(
        std::fs::File::create(path).with_context(|| format!("Writing {}", path.display()))?,
    );
    serde_json::to_writer(&mut writer, &trace)?;
    writer.flush()?;
    eprintln!(
        "[profile] wrote predicted Perfetto trace to {}",
        path.display()
    );
    Ok(())
}
