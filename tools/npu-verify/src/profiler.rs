// SPDX-License-Identifier: AGPL-3.0-only
//! Runtime hardware-timestamp marker profiler for `npu-verify`.
//!
//! Reads the compiler-emitted `<model>.profile.json`, drives the DDR timestamp
//! slot via `/dev/rknpu-profiler` (0% CPU 24 MHz Timer1 + cyclic `rk-dma`), or
//! automatically falls back to a userspace 1 us throttled `CNTVCT_EL0` writer
//! thread when no kernel module is loaded, and exports per-iteration span
//! timings to CSV.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use anyhow::{bail, ensure, Context, Result};
use nix::fcntl::{open, OFlag};
use nix::sys::stat::Mode;
use serde::Deserialize;

use crate::runtime::LoadedModel;

const PROFILER_IOC_MAGIC: u8 = b'T';

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct ProfilerStart {
    dmabuf_fd: i32,
    offset: u32,
    timer_hz: u32,
    flags: u32,
}

nix::ioctl_readwrite!(ioctl_profiler_start, PROFILER_IOC_MAGIC, 0x01, ProfilerStart);
nix::ioctl_none!(ioctl_profiler_stop, PROFILER_IOC_MAGIC, 0x02);

#[derive(Debug, Deserialize)]
pub struct ProfileSpanJson {
    pub span_idx: usize,
    pub marker_idx: usize,
    pub task_start: usize,
    pub task_end: usize,
}

#[derive(Debug, Deserialize)]
pub struct ProfileMetaJson {
    pub schema_version: u32,
    pub mode: String,
    pub marker_count: usize,
    pub slot_src_offset: u32,
    pub slot_dst_offset: u32,
    pub slot_dst_stride: u32,
    pub spans: Vec<ProfileSpanJson>,
}

impl ProfileMetaJson {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read profile metadata {}", path.display()))?;
        let meta: Self = serde_json::from_str(&text)
            .with_context(|| format!("failed to parse profile metadata {}", path.display()))?;
        ensure!(
            meta.schema_version == 1,
            "unsupported profile metadata schema_version {}",
            meta.schema_version
        );
        ensure!(
            meta.marker_count == meta.spans.len() && meta.marker_count > 0,
            "invalid marker_count ({}) / spans ({})",
            meta.marker_count,
            meta.spans.len()
        );
        Ok(meta)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn read_cntvct_and_freq() -> (u64, u32) {
    let cnt: u64;
    let frq: u64;
    unsafe {
        core::arch::asm!("mrs {}, cntvct_el0", out(reg) cnt, options(nomem, nostack));
        core::arch::asm!("mrs {}, cntfrq_el0", out(reg) frq, options(nomem, nostack));
    }
    (cnt, frq as u32)
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn read_cntvct_and_freq() -> (u64, u32) {
    let mut ts = nix::libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe {
        nix::libc::clock_gettime(nix::libc::CLOCK_MONOTONIC, &mut ts);
    }
    let ns = (ts.tv_sec as u64) * 1_000_000_000 + (ts.tv_nsec as u64);
    (ns / 41, 24_000_000)
}

pub enum FeederBackend {
    HwDma {
        fd: OwnedFd,
        dev_path: &'static str,
    },
    UserspaceCntvct {
        stop: Arc<AtomicBool>,
        handle: Option<JoinHandle<()>>,
    },
}

pub struct ClockFeeder {
    backend: FeederBackend,
    timer_hz: u32,
}

impl ClockFeeder {
    pub fn start(dmabuf_fd: RawFd, slot_ptr_addr: usize, slot_offset: u32) -> Result<Self> {
        for dev_path in ["/dev/rknpu-profiler", "/dev/f3-timer-dma"] {
            if let Ok(fd) = open(dev_path, OFlag::O_RDWR, Mode::empty()) {
                let mut req = ProfilerStart {
                    dmabuf_fd,
                    offset: slot_offset,
                    timer_hz: 0,
                    flags: 0,
                };
                unsafe { ioctl_profiler_start(fd.as_raw_fd(), &mut req) }
                    .with_context(|| format!("RKNPU_PROFILER_IOC_START failed on {dev_path}"))?;
                return Ok(Self {
                    backend: FeederBackend::HwDma { fd, dev_path },
                    timer_hz: req.timer_hz,
                });
            }
        }

        // Fallback: userspace 1 us throttled CNTVCT_EL0 writer thread (0 kernel deps).
        let (_, hz) = read_cntvct_and_freq();
        let timer_hz = if hz > 0 { hz } else { 24_000_000 };
        let step_ticks = (timer_hz / 1_000_000).max(1) as u64;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();
        let handle = thread::spawn(move || {
            let ptr = slot_ptr_addr as *mut u32;
            let (mut last, _) = read_cntvct_and_freq();
            unsafe {
                ptr.write_volatile(!(last as u32));
            }
            while !stop_bg.load(Ordering::Relaxed) {
                let (now, _) = read_cntvct_and_freq();
                if now.wrapping_sub(last) >= step_ticks {
                    last = now;
                    // Store inverted value to match Timer1 count-down convention (`ticks_up = !raw`).
                    unsafe {
                        ptr.write_volatile(!(now as u32));
                    }
                }
            }
        });
        // Wait briefly for the writer thread to publish the first timestamp.
        thread::sleep(std::time::Duration::from_micros(50));
        Ok(Self {
            backend: FeederBackend::UserspaceCntvct {
                stop,
                handle: Some(handle),
            },
            timer_hz,
        })
    }

    pub fn timer_hz(&self) -> u32 {
        self.timer_hz
    }

    pub fn backend_name(&self) -> &'static str {
        match &self.backend {
            FeederBackend::HwDma { dev_path, .. } => dev_path,
            FeederBackend::UserspaceCntvct { .. } => "userspace-cntvct-1us",
        }
    }
}

impl Drop for ClockFeeder {
    fn drop(&mut self) {
        match &mut self.backend {
            FeederBackend::HwDma { fd, .. } => {
                let _ = unsafe { ioctl_profiler_stop(fd.as_raw_fd()) };
            }
            FeederBackend::UserspaceCntvct { stop, handle } => {
                stop.store(true, Ordering::Relaxed);
                if let Some(h) = handle.take() {
                    let _ = h.join();
                }
            }
        }
    }
}

#[inline]
fn ticks_up(raw: u32) -> u32 {
    !raw
}

pub fn init_marker_guard(loaded: &mut LoadedModel, meta: &ProfileMetaJson) {
    let mut guard = [0u8; 64];
    for (i, b) in guard.iter_mut().enumerate() {
        *b = ((i * 19 + 39) & 0xff) as u8;
    }
    loaded.model_write_bytes(meta.slot_src_offset as usize, &guard);
}

pub fn prepare_marker_dst(loaded: &mut LoadedModel, meta: &ProfileMetaJson) {
    let dst_off = meta.slot_dst_offset as usize;
    let dst_len = meta.marker_count * meta.slot_dst_stride as usize;
    loaded.model_fill_bytes(dst_off, dst_len, 0xa5);
}

pub struct RunSample {
    pub iter: usize,
    pub hw_us: f64,
    pub marker_us: Vec<f64>,
}

pub fn capture_run(
    loaded: &mut LoadedModel,
    meta: &ProfileMetaJson,
    feeder: &ClockFeeder,
    iter: usize,
) -> Result<RunSample> {
    prepare_marker_dst(loaded, meta);
    let t0 = ticks_up(loaded.model_read_u32_volatile(meta.slot_src_offset as usize));
    loaded.run()?;
    let hw_us = loaded.last_hardware_elapsed_ns() as f64 / 1000.0;

    let dst_off = meta.slot_dst_offset as usize;
    let stride = meta.slot_dst_stride as usize;
    let dst_len = meta.marker_count * stride;
    let raw_dst = loaded.model_read_range(dst_off..dst_off + dst_len);

    let mut marker_us = Vec::with_capacity(meta.marker_count);
    let hz = feeder.timer_hz() as f64;
    for k in 0..meta.marker_count {
        let slot = &raw_dst[k * stride..(k + 1) * stride];
        if slot[64] != 0xa5 {
            bail!("marker {k} guard byte [64] corrupted: 0x{:02x}", slot[64]);
        }
        for g in 4..64 {
            let expected = ((g * 19 + 39) & 0xff) as u8;
            if slot[g] != expected {
                bail!(
                    "marker {k} payload byte [{g}] corrupted: got 0x{:02x}, expected 0x{:02x}",
                    slot[g],
                    expected
                );
            }
        }
        let raw = u32::from_le_bytes(slot[0..4].try_into().unwrap());
        let dt_ticks = ticks_up(raw).wrapping_sub(t0);
        marker_us.push(dt_ticks as f64 * 1e6 / hz);
    }

    Ok(RunSample {
        iter,
        hw_us,
        marker_us,
    })
}

pub fn write_profile_csv(
    path: &Path,
    meta: &ProfileMetaJson,
    samples: &[RunSample],
) -> Result<()> {
    let f = File::create(path)
        .with_context(|| format!("failed to create profile CSV {}", path.display()))?;
    let mut w = BufWriter::new(f);
    writeln!(
        w,
        "iter,hw_us,span_idx,task_start,task_end,start_us,end_us,dur_us"
    )?;
    for s in samples {
        let mut prev = 0.0f64;
        for sp in &meta.spans {
            let end_us = s.marker_us[sp.marker_idx];
            let dur_us = end_us - prev;
            writeln!(
                w,
                "{},{:.2},{},{},{},{:.2},{:.2},{:.2}",
                s.iter, s.hw_us, sp.span_idx, sp.task_start, sp.task_end, prev, end_us, dur_us
            )?;
            prev = end_us;
        }
    }
    w.flush()?;
    Ok(())
}
