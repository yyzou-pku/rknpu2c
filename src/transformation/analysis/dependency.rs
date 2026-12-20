// SPDX-License-Identifier: AGPL-3.0-only
//! F3 execution dependencies. Launch numbers are issue positions, not completion
//! times. Each launch has independent DPU (including CNA) and PPU lanes.
//! The launch barrier orders successive uses of a lane. Only an explicit
//! PC wait is credited with draining both lanes before configuration.
//!
//! Build relative regions before allocation, then bind them to physical DDR.
//! A region represents a single owner. Aliases carry its readers backwards.
//! A tiled DMA conservatively owns its surface from its first through its last
//! launch. No tile-local release is inferred from an address increment.
//! RAW orders definitions and reads, WAR and WAW order reuse. A write into
//! still-live bytes is invalid regardless of waits. The command pass checks
//! actual lane enables, launch barriers, DMA bindings and early wait positions.
use super::access::reads;
use super::cna::{fetch_bytes, is_tight_rgb_conv};
use crate::ir::schedule::*;
use anyhow::{ensure, Context, Result};
use std::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lane {
    Dpu,
    Ppu,
}

fn lane(op: &ScheduledOp) -> Lane {
    match op.kind {
        ScheduledOpKind::MaxPool(_)
        | ScheduledOpKind::SpatialCrop2D(_)
        | ScheduledOpKind::SpatialScatter2D(_) => Lane::Ppu,
        _ => Lane::Dpu,
    }
}

#[derive(Clone, Copy, Debug)]
struct Access {
    first: usize,
    last: usize,
    lane: Lane,
}

#[derive(Debug)]
struct Region {
    surface: usize,
    buffer: usize,
    bytes: Range<u64>,
    writer: Access,
    readers: Vec<Access>,
    until: usize,
}

#[derive(Debug)]
enum Hazard {
    Raw,
    War,
    Waw,
}

#[derive(Debug)]
struct Edge {
    from: usize,
    source: Lane,
    destination: Lane,
    hazard: Hazard,
    surface: usize,
    bytes: Range<u64>,
}

#[derive(Default)]
struct Launch {
    incoming: Vec<Edge>,
    // Non-shadowed configuration must be protected before the launch barrier.
    unpool: bool,
    lut: bool,
}

pub(crate) struct WaitRequirements {
    pub before_config: bool,
    pub before_lut: bool,
    pub latest_cross_lane: usize,
}

pub(crate) struct DependencyGraph {
    // Position zero represents host input. Readback follows the last launch.
    launches: Vec<Launch>,
    regions: Vec<Region>,
    bases: Vec<Option<u32>>,
}

impl DependencyGraph {
    pub(crate) fn build(prog: &ScheduledProgram<'_>) -> Result<Self> {
        let steps = prog.emit_task_schedule();
        let finish = steps.len() + 1;
        let mut first = vec![finish; prog.ops.len()];
        let mut last = vec![0; prog.ops.len()];
        let mut launches = vec![Launch::default()];
        let mut unpool = false;
        let mut seen_dpu = false;
        for (k, &(primary, parallel)) in steps.iter().enumerate() {
            for (i, _) in std::iter::once(primary).chain(parallel) {
                first[i] = first[i].min(k + 1);
                last[i] = k + 1;
            }
            let op = &prog.ops[primary.0];
            let resize = matches!(op.kind, ScheduledOpKind::Resize)
                && op.tasks[primary.1].input_banks == 0;
            let enter = resize && op.tasks[primary.1].num == 0;
            let load = matches!(op.kind, ScheduledOpKind::LutInit { .. });
            launches.push(Launch {
                unpool: enter || (unpool && !resize),
                lut: load && seen_dpu,
                ..Launch::default()
            });
            seen_dpu |= lane(op) == Lane::Dpu;
            unpool = resize;
        }
        let mut readers = vec![Vec::<Access>::new(); prog.tensor_buf.len()];
        let mut regions = Vec::new();
        let mut until = vec![0; prog.tensor_buf.len()];
        let mut ready = vec![None; until.len()];
        let mut size = vec![0u64; until.len()];
        let mut add = |surface: usize,
                       off: u64,
                       len: u64,
                       writer: Access,
                       until: usize,
                       uses: &[Access]|
         -> Result<()> {
            let bid = prog.tensor_buf[surface].context("unbound DDR surface")?;
            let buf = &prog.scratch_bufs[bid];
            let start = u64::from(prog.tensor_offsets[surface]) + off;

            ensure!(
                len > 0 && start + len <= buf.size as u64,
                "s{surface} bytes {start}..{} outside buffer {bid} ({} bytes)",
                start + len,
                buf.size
            );
            regions.push(Region {
                surface,
                buffer: bid,
                bytes: start..start + len,
                writer,
                until,
                readers: uses.to_vec(),
            });
            Ok(())
        };
        // Caller-owned inputs survive repeated submissions. Keep the entire
        // physical binding pinned, including any tail read by a padded view.
        for id in &prog.eng.inputs {
            let Some(bid) = prog.tensor_buf[id.0] else {
                continue;
            };
            ready[id.0] = Some(0);
            size[id.0] = prog.scratch_bufs[bid].size as u64;
            add(
                id.0,
                0,
                size[id.0],
                Access {
                    first: 0,
                    last: 0,
                    lane: Lane::Dpu,
                },
                finish,
                &[],
            )?;
        }
        for id in &prog.eng.outputs {
            until[id.0] = finish;
        }

        // Validate availability in issue order, including zero-task views.
        // On-chip reads are verified separately against each individual WRB tile.
        for (i, op) in prog.ops.iter().enumerate() {
            let y = op.io.output_index;
            if matches!(op.kind, ScheduledOpKind::LutInit { .. }) {
                continue;
            }
            let mut complete = last[i];
            for src in reads(op) {
                if matches!(&op.kind,ScheduledOpKind::Conv(c) if c.wrb_in.is_some() && src==op.io.input_index)
                {
                    continue;
                }
                let done =
                    ready[src].with_context(|| format!("op {i}: s{src} has no DDR producer"))?;
                ensure!(
                    done < first[i],
                    "op {i}: s{src} ready at launch {done}, read starts at {}",
                    first[i]
                );
                complete = complete.max(done);
                // A redirected Concat branch is a view, not a DMA read.
                let redirected = matches!(&op.kind, ScheduledOpKind::Concat(c)
                    if c.inputs.iter().zip(&c.branch_aliased).all(|(&x,&alias)| x != src || alias));
                if last[i] != 0 && !redirected {
                    readers[src].push(Access {
                        first: first[i],
                        last: last[i],
                        lane: lane(op),
                    });
                    until[src] = until[src].max(last[i]);
                }
            }
            if matches!(&op.kind,ScheduledOpKind::Conv(c) if c.wrb_out.is_some()) {
                ensure!(until[y] == 0, "WRB-only surface s{y} required in DDR");
                continue;
            }
            ensure!(ready[y].is_none(), "s{y}: multiple DDR definitions");
            ready[y] = Some(complete);
            size[y] = calc_raw_output_size(&op.io) as u64;
            if let ScheduledOpKind::Elementwise(e) = &op.kind {
                let pixels = u64::from(op.io.output_width) * u64::from(op.io.output_height);
                let elem = op.io.input_dtype.byte_width() as u64;
                let channels = u64::from(op.io.output_channels) * elem;
                let a = pixels * (u64::from(e.a_ch_offset) * elem + channels.next_multiple_of(16));
                ensure!(
                    a <= size[op.io.input_index],
                    "op {i}: primary DPU read exceeds input view"
                );
                if !e.input_b_is_const {
                    use crate::ir::engine::EwBroadcast::*;
                    let count = if e.broadcast == PerChannel { 1 } else { pixels };
                    let width = if e.broadcast == PerChannelByPixel {
                        16
                    } else {
                        channels.next_multiple_of(16)
                    };
                    let b = count * (u64::from(e.b_ch_offset) * elem + width);
                    ensure!(
                        b <= size[e.input_b_index],
                        "op {i}: broadcast read exceeds auxiliary view"
                    );
                }
            }
            if let ScheduledOpKind::Conv(c) = &op.kind {
                if c.wrb_in.is_none() {
                    let x = op.io.input_index;
                    let plane = u64::from(op.io.input_height) * u64::from(op.io.input_width);
                    let elem = op.io.input_dtype.byte_width() as u64;
                    let channels = u64::from(op.io.input_channels);
                    let pitch = if is_tight_rgb_conv(&op.io, c) {
                        3
                    } else {
                        (channels * elem).next_multiple_of(16)
                    };
                    let end = u64::from(c.in_byte_offset)
                        + plane * (u64::from(c.in_ch_offset) * elem + pitch);
                    ensure!(
                        end <= size[x],
                        "op {i}: CNA input s{x} ends at {end}, available {}",
                        size[x]
                    );
                }
                if let Some((x, offset)) = c.dynamic_weight {
                    ensure!(
                        u64::from(offset) + fetch_bytes(&op.io, c) <= size[x],
                        "op {i}: dynamic weight read outside s{x}"
                    );
                }
                if let Some((x, _, _)) = c.ew_add {
                    ensure!(size[y] <= size[x], "op {i}: residual read outside s{x}");
                }
            }
        }
        for id in &prog.eng.outputs {
            ensure!(
                ready[id.0].is_some(),
                "output s{} has no completed DDR write",
                id.0
            );
        }

        // Propagate last use backwards through views. Only real writes create
        // owners. Concat's copied portions and redirected portions have
        // distinct writers, even when they share the same allocation.
        for (i, op) in prog.ops.iter().enumerate().rev() {
            let y = op.io.output_index;
            let end = until[y].max(last[i]);
            let writer = Access {
                first: first[i],
                last: last[i],
                lane: lane(op),
            };
            if matches!(op.kind, ScheduledOpKind::LutInit { .. }) {
                continue;
            }
            let uses = std::mem::take(&mut readers[y]);
            match &op.kind {
                ScheduledOpKind::Conv(c) if c.wrb_out.is_some() => {}
                ScheduledOpKind::Elementwise(e) if e.aliased => {
                    let x = op.io.input_index;
                    let off = u64::from(e.a_ch_offset)
                        * op.io.input_dtype.byte_width() as u64
                        * u64::from(op.io.output_width)
                        * u64::from(op.io.output_height);
                    ensure!(
                        x == e.input_b_index
                            && e.a_ch_offset == e.b_ch_offset
                            && prog.tensor_buf[x] == prog.tensor_buf[y]
                            && off + size[y] <= size[x]
                            && u64::from(prog.tensor_offsets[y])
                                == u64::from(prog.tensor_offsets[x]) + off,
                        "op {i}: s{y} is not a contained view of s{x}"
                    );
                    until[x] = until[x].max(end);
                    readers[x].extend_from_slice(&uses);
                }
                ScheduledOpKind::Concat(c) => {
                    let plane = u64::from(op.io.output_width) * u64::from(op.io.output_height);
                    let mut off = 0;
                    for (k, &x) in c.inputs.iter().enumerate() {
                        let len = plane
                            * (u64::from(c.channels[k]) * op.io.output_dtype.byte_width() as u64)
                                .next_multiple_of(16);
                        ensure!(len <= size[x], "op {i}: branch {k} reads beyond s{x}");
                        if c.branch_aliased[k] {
                            until[x] = until[x].max(end);
                            readers[x].extend_from_slice(&uses);
                        } else {
                            add(y, off, len, writer, end, &uses)?;
                        }
                        off += len;
                    }
                }
                _ => add(y, 0, size[y], writer, end, &uses)?,
            }
        }
        Ok(Self {
            launches,
            regions,
            bases: Vec::new(),
        })
    }

    pub(crate) fn allocation_intervals(&self, count: usize) -> (Vec<usize>, Vec<usize>) {
        let mut first = vec![usize::MAX; count];
        let mut last = vec![0; count];
        for r in &self.regions {
            first[r.buffer] = first[r.buffer].min(r.writer.first);
            last[r.buffer] = last[r.buffer].max(r.until);
        }
        (first, last)
    }

    // Convert relative owner ranges to physical ranges once placement is known.
    // A fence can order reuse but cannot restore a value overwritten too early.
    pub(crate) fn bind(mut self, prog: &ScheduledProgram<'_>) -> Result<Self> {
        self.bases = prog.scratch_bufs.iter().map(|b| b.arena_off).collect();
        for r in &mut self.regions {
            let base = u64::from(
                prog.scratch_bufs[r.buffer]
                    .arena_off
                    .context("unplaced DDR surface")?,
            );
            r.bytes = base + r.bytes.start..base + r.bytes.end;
            ensure!(
                r.writer.first <= r.writer.last,
                "s{} has no writing launch",
                r.surface
            );
            for reader in &r.readers {
                ensure!(
                    r.writer.last < reader.first,
                    "s{} read before completion",
                    r.surface
                );
                if r.writer.last != 0 {
                    self.launches[reader.first].incoming.push(Edge {
                        from: r.writer.last,
                        source: r.writer.lane,
                        destination: reader.lane,
                        hazard: Hazard::Raw,
                        surface: r.surface,
                        bytes: r.bytes.clone(),
                    });
                }
            }
        }
        // The frontier partitions DDR into disjoint half-open intervals.
        // Keep only the latest owner of each byte. Earlier owners are ordered
        // transitively through that owner, including on partial replacement.
        self.regions.sort_unstable_by_key(|r| r.writer.first);
        let mut frontier = std::collections::BTreeMap::<u64, (u64, usize)>::new();
        for (index, new) in self.regions.iter().enumerate() {
            let Range { start, end } = new.bytes.clone();
            while let Some((&lo, &(hi, prior))) = frontier.range(..end).next_back() {
                if hi <= start {
                    break;
                }
                let old = &self.regions[prior];
                let overlap = start.max(lo)..end.min(hi);
                frontier.remove(&lo);
                if lo < start {
                    frontier.insert(lo, (start, prior));
                }
                if hi > end {
                    frontier.insert(end, (hi, prior));
                }
                ensure!(
                    old.until < new.writer.first,
                    "DDR conflict s{} -> s{} bytes {:?}: live through launch {}, overwrite at {}",
                    old.surface,
                    new.surface,
                    overlap,
                    old.until,
                    new.writer.first
                );
                let edges = &mut self.launches[new.writer.first].incoming;
                for prior in std::iter::once(&old.writer).chain(&old.readers) {
                    edges.push(Edge {
                        from: prior.last,
                        source: prior.lane,
                        destination: new.writer.lane,
                        hazard: if prior.last == old.writer.last {
                            Hazard::Waw
                        } else {
                            Hazard::War
                        },
                        surface: old.surface,
                        bytes: overlap.clone(),
                    });
                }
            }
            frontier.insert(start, (end, index));
        }
        Ok(self)
    }

    // All scratch allocations move by the same amount when command,
    // coefficient and weight sizes become known. Preserve every overlap.
    pub(crate) fn check_placement(&self, prog: &ScheduledProgram<'_>, delta: u32) -> Result<()> {
        ensure!(
            self.bases.len() == prog.scratch_bufs.len(),
            "scratch buffer count changed after planning"
        );
        for (id, (base, buf)) in self.bases.iter().zip(&prog.scratch_bufs).enumerate() {
            let expected = base
                .context("missing planned scratch placement")?
                .checked_add(delta)
                .context("scratch relocation overflow")?;
            ensure!(
                buf.arena_off == Some(expected),
                "scratch buffer {id} moved after sync planning"
            );
        }
        Ok(())
    }

    pub(crate) fn relocate(&mut self, delta: u32) {
        // Only the hazard edges are needed by the command passes.
        self.regions.clear();
        self.bases.clear();
        let delta = u64::from(delta);
        for node in &mut self.launches {
            for edge in &mut node.incoming {
                edge.bytes = edge.bytes.start + delta..edge.bytes.end + delta;
            }
        }
    }

    /// Report configuration deadlines and unsatisfied cross-lane dependencies.
    pub(crate) fn requirements(&self) -> impl Iterator<Item = WaitRequirements> + '_ {
        self.launches.iter().skip(1).map(|node| {
            let latest = node
                .incoming
                .iter()
                .filter(|e| e.source != e.destination)
                .map(|e| e.from)
                .max()
                .unwrap_or(0);
            WaitRequirements {
                before_config: node.unpool,
                before_lut: node.lut,
                latest_cross_lane: latest,
            }
        })
    }

    pub(crate) fn dump(&self) {
        eprintln!("--- F3 execution dependencies (one-based launches) ---");
        for (i, node) in self.launches.iter().enumerate().skip(1) {
            for edge in &node.incoming {
                eprintln!(
                    "  {}:{:?} -> {i}:{:?} {:?} s{} bytes {:?}",
                    edge.from, edge.source, edge.destination, edge.hazard, edge.surface, edge.bytes
                );
            }
        }
    }

    // Replay decoded wait evidence, never the planner's decisions.
    pub(crate) fn verify(
        &self,
        i: usize,
        leading: bool,
        before_lut: bool,
        drained: &mut usize,
    ) -> Result<()> {
        let node = &self.launches[i];
        ensure!(
            !node.unpool || leading,
            "missing unpool configuration fence"
        );
        ensure!(!node.lut || before_lut, "LUT SRAM write before PC_SYNC");
        if leading || before_lut {
            *drained = i - 1;
        }
        if let Some(e) = node.missing(*drained) {
            anyhow::bail!(
                "missing PC_SYNC for {:?} s{} bytes {:?}, {:?} launch {} -> {:?} launch {}",
                e.hazard,
                e.surface,
                e.bytes,
                e.source,
                e.from,
                e.destination,
                i
            );
        }
        Ok(())
    }
}

impl Launch {
    fn missing(&self, drained: usize) -> Option<&Edge> {
        self.incoming
            .iter()
            .find(|e| e.source != e.destination && e.from > drained)
    }
}
