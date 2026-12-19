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
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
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

    pub fn is_hw_dma(&self) -> bool {
        matches!(self.backend, FeederBackend::HwDma { .. })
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

const NPU_BW_PAGE_PHYS: nix::libc::off_t = 0x2200_2000;
const NPU_BW_WR_OFF: usize = 0x234 / 4;
const NPU_BW_RD_OFF: usize = 0x238 / 4;
const NPU_BW_WT_OFF: usize = 0x23c / 4;
const NPU_BW_BYTES_PER_UNIT: f64 = 16.0;

const TIMER1_PAGE_PHYS: nix::libc::off_t = 0x20c1_0000;
const TIMER1_CUR0_OFF: usize = 0x08 / 4;
const PAGE_SIZE: usize = 0x1000;

#[derive(Clone, Copy, Debug)]
pub struct BwRawSample {
    pub t_ticks: u32,
    pub wr: u32,
    pub rd: u32,
    pub wt: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct BwSummary {
    pub iter: usize,
    pub samples: usize,
    pub peak_tot_gbs: f64,
    pub total_rd_mb: f64,
    pub total_wr_mb: f64,
    pub total_wt_mb: f64,
}

/// Lock-free 1 us read-only `/dev/mem` sampler for RV1126B NPU AXI traffic counters
/// (`0x2200_2234` dt_wr, `0x2200_2238` dt_rd, `0x2200_223c` wt_rd), clocked directly
/// from the same 24 MHz source as operator markers (`TIMER1_CUR0` or `CNTVCT_EL0`).
pub struct BwSampler {
    active: Arc<AtomicBool>,
    started: Arc<AtomicBool>,
    ready: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    buf: Arc<Mutex<Vec<BwRawSample>>>,
    handle: Option<JoinHandle<()>>,
    clock_name: &'static str,
}

struct MmapPage {
    ptr: *mut nix::libc::c_void,
}

unsafe impl Send for MmapPage {}

impl MmapPage {
    fn map_ro(fd: RawFd, phys: nix::libc::off_t) -> Result<Self> {
        let ptr = unsafe {
            nix::libc::mmap(
                ptr::null_mut(),
                PAGE_SIZE,
                nix::libc::PROT_READ,
                nix::libc::MAP_SHARED,
                fd,
                phys,
            )
        };
        if ptr == nix::libc::MAP_FAILED {
            bail!(
                "mmap(0x{:x}) failed: {}",
                phys,
                std::io::Error::last_os_error()
            );
        }
        Ok(Self { ptr })
    }

    #[inline]
    fn as_u32_ptr(&self) -> *const u32 {
        self.ptr as *const u32
    }
}

impl Drop for MmapPage {
    fn drop(&mut self) {
        unsafe {
            let _ = nix::libc::munmap(self.ptr, PAGE_SIZE);
        }
    }
}

fn pin_to_last_cpu() {
    unsafe {
        let ncpu = nix::libc::sysconf(nix::libc::_SC_NPROCESSORS_ONLN);
        let target = if ncpu > 1 { (ncpu - 1) as usize } else { 0 };
        let mut set: nix::libc::cpu_set_t = std::mem::zeroed();
        nix::libc::CPU_ZERO(&mut set);
        nix::libc::CPU_SET(target, &mut set);
        let _ = nix::libc::sched_setaffinity(0, std::mem::size_of::<nix::libc::cpu_set_t>(), &set);
    }
}

impl BwSampler {
    pub fn start(use_timer1: bool, timer_hz: u32, step_us: u32) -> Result<Self> {
        let fd = open(
            "/dev/mem",
            OFlag::O_RDONLY | OFlag::O_SYNC,
            Mode::empty(),
        )
        .context("open /dev/mem read-only for NPU bandwidth counters")?;
        let bw_page = MmapPage::map_ro(fd.as_raw_fd(), NPU_BW_PAGE_PHYS)?;
        let timer_page = if use_timer1 {
            Some(MmapPage::map_ro(fd.as_raw_fd(), TIMER1_PAGE_PHYS)?)
        } else {
            None
        };
        // fd can be closed once mappings are established.
        drop(fd);

        let active = Arc::new(AtomicBool::new(false));
        let started = Arc::new(AtomicBool::new(false));
        let ready = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let buf = Arc::new(Mutex::new(Vec::new()));

        let active_bg = active.clone();
        let started_bg = started.clone();
        let ready_bg = ready.clone();
        let stop_bg = stop.clone();
        let buf_bg = buf.clone();
        let step_ticks = ((timer_hz as u64) * (step_us.max(1) as u64) / 1_000_000).max(1) as u32;

        let handle = thread::spawn(move || {
            pin_to_last_cpu();
            let bw_base = bw_page.as_u32_ptr();
            let t1_base = timer_page.as_ref().map(|p| p.as_u32_ptr());
            let read_ticks = || -> u32 {
                if let Some(t1) = t1_base {
                    ticks_up(unsafe { t1.add(TIMER1_CUR0_OFF).read_volatile() })
                } else {
                    read_cntvct_and_freq().0 as u32
                }
            };

            let mut local: Vec<BwRawSample> = Vec::with_capacity(65536);
            while !stop_bg.load(Ordering::Relaxed) {
                if !active_bg.load(Ordering::Acquire) {
                    thread::sleep(std::time::Duration::from_micros(50));
                    continue;
                }
                local.clear();
                started_bg.store(true, Ordering::Release);
                let mut next_t = read_ticks();
                while active_bg.load(Ordering::Relaxed) {
                    let now = read_ticks();
                    if (now.wrapping_sub(next_t) as i32) < 0 {
                        continue;
                    }
                    next_t = now.wrapping_add(step_ticks);
                    let wr = unsafe { bw_base.add(NPU_BW_WR_OFF).read_volatile() };
                    let rd = unsafe { bw_base.add(NPU_BW_RD_OFF).read_volatile() };
                    let wt = unsafe { bw_base.add(NPU_BW_WT_OFF).read_volatile() };
                    local.push(BwRawSample {
                        t_ticks: now,
                        wr,
                        rd,
                        wt,
                    });
                }
                if let Ok(mut guard) = buf_bg.lock() {
                    std::mem::swap(&mut *guard, &mut local);
                }
                ready_bg.store(true, Ordering::Release);
            }
            drop(timer_page);
            drop(bw_page);
        });

        Ok(Self {
            active,
            started,
            ready,
            stop,
            buf,
            handle: Some(handle),
            clock_name: if use_timer1 { "timer1-cur0" } else { "cntvct-el0" },
        })
    }

    pub fn clock_name(&self) -> &'static str {
        self.clock_name
    }

    pub fn begin_capture(&self) {
        self.ready.store(false, Ordering::Relaxed);
        self.started.store(false, Ordering::Relaxed);
        self.active.store(true, Ordering::Release);
        while !self.started.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
    }

    pub fn end_capture(&self) -> Vec<BwRawSample> {
        self.active.store(false, Ordering::Release);
        while !self.ready.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
        let mut out = Vec::new();
        if let Ok(mut guard) = self.buf.lock() {
            std::mem::swap(&mut out, &mut *guard);
        }
        self.ready.store(false, Ordering::Relaxed);
        out
    }
}

impl Drop for BwSampler {
    fn drop(&mut self) {
        self.active.store(false, Ordering::Release);
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

pub fn default_meta_path(model_path: &Path) -> PathBuf {
    let mut os = model_path.as_os_str().to_os_string();
    os.push(".profile.json");
    PathBuf::from(os)
}

pub fn default_bw_csv_path(csv_path: &Path) -> PathBuf {
    if let Some(stem) = csv_path.file_stem() {
        let mut name = stem.to_os_string();
        name.push(".bw.csv");
        csv_path.with_file_name(name)
    } else {
        let mut os = csv_path.as_os_str().to_os_string();
        os.push(".bw.csv");
        PathBuf::from(os)
    }
}

pub struct RunSample {
    pub iter: usize,
    pub hw_us: f64,
    pub t0_ticks: u32,
    pub marker_us: Vec<f64>,
    pub bw_raw: Vec<BwRawSample>,
}

pub fn capture_run(
    loaded: &mut LoadedModel,
    meta: &ProfileMetaJson,
    feeder: &ClockFeeder,
    bw_sampler: Option<&BwSampler>,
    iter: usize,
) -> Result<RunSample> {
    prepare_marker_dst(loaded, meta);
    let t0 = ticks_up(loaded.model_read_u32_volatile(meta.slot_src_offset as usize));
    if let Some(bw) = bw_sampler {
        bw.begin_capture();
    }
    let run_res = loaded.run();
    let bw_raw = if let Some(bw) = bw_sampler {
        bw.end_capture()
    } else {
        Vec::new()
    };
    run_res?;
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
        t0_ticks: t0,
        marker_us,
        bw_raw,
    })
}

pub struct HardwareFreqs {
    pub cpu_khz: Vec<u64>,
    pub npu_hz: Option<u64>,
    pub ddr_hz: Option<u64>,
}

fn read_u64_file(path: &Path) -> Option<u64> {
    std::fs::read_to_string(path).ok()?.trim().parse::<u64>().ok()
}

fn find_devfreq_dir(substr: &str) -> Option<PathBuf> {
    let entries = std::fs::read_dir("/sys/class/devfreq").ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
        if name.contains(substr) {
            return Some(entry.path());
        }
    }
    None
}

impl HardwareFreqs {
    pub fn read() -> Self {
        let mut cpu_khz = Vec::new();
        if let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu/cpufreq") {
            let mut policies: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .map(|n| n.to_string_lossy().starts_with("policy"))
                        .unwrap_or(false)
                })
                .collect();
            policies.sort();
            for p in policies {
                if let Some(f) = read_u64_file(&p.join("scaling_cur_freq")) {
                    cpu_khz.push(f);
                }
            }
        }
        let npu_hz = find_devfreq_dir("npu").and_then(|d| read_u64_file(&d.join("cur_freq")));
        let ddr_hz = find_devfreq_dir("dmc").and_then(|d| read_u64_file(&d.join("cur_freq")));
        Self {
            cpu_khz,
            npu_hz,
            ddr_hz,
        }
    }

    pub fn npu_mhz(&self) -> f64 {
        self.npu_hz.map(|hz| hz as f64 / 1e6).unwrap_or(800.0)
    }

    pub fn format_line(&self) -> String {
        let cpu = if self.cpu_khz.is_empty() {
            "n/a".to_owned()
        } else {
            self.cpu_khz
                .iter()
                .map(|f| format!("{:.0}MHz", *f as f64 / 1e3))
                .collect::<Vec<_>>()
                .join("/")
        };
        let npu = self
            .npu_hz
            .map(|f| format!("{:.0}MHz", f as f64 / 1e6))
            .unwrap_or_else(|| "n/a".to_owned());
        let ddr = self
            .ddr_hz
            .map(|f| format!("{:.0}MHz", f as f64 / 1e6))
            .unwrap_or_else(|| "n/a".to_owned());
        format!("cpu={cpu} npu={npu} ddr={ddr}")
    }
}

/// RAII guard that locks CPU/NPU/DDR governors to `performance` when `--fix-freq` is requested,
/// restoring previous governors on drop.
pub struct FreqGuard {
    saved: Vec<(PathBuf, String)>,
}

impl FreqGuard {
    pub fn lock_max() -> Self {
        let mut saved = Vec::new();
        let mut try_set_perf = |gov_path: PathBuf| {
            if let Ok(prev) = std::fs::read_to_string(&gov_path) {
                let prev_trim = prev.trim().to_owned();
                if prev_trim != "performance" && std::fs::write(&gov_path, "performance").is_ok() {
                    saved.push((gov_path, prev_trim));
                }
            }
        };
        if let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu/cpufreq") {
            for e in entries.flatten() {
                if e.file_name().to_string_lossy().starts_with("policy") {
                    try_set_perf(e.path().join("scaling_governor"));
                }
            }
        }
        if let Some(d) = find_devfreq_dir("npu") {
            try_set_perf(d.join("governor"));
        }
        if let Some(d) = find_devfreq_dir("dmc") {
            try_set_perf(d.join("governor"));
        }
        Self { saved }
    }
}

impl Drop for FreqGuard {
    fn drop(&mut self) {
        for (path, prev) in &self.saved {
            let _ = std::fs::write(path, prev);
        }
    }
}

pub fn write_profile_csv(
    path: &Path,
    meta: &ProfileMetaJson,
    samples: &[RunSample],
    npu_mhz: f64,
) -> Result<()> {
    let f = File::create(path)
        .with_context(|| format!("failed to create profile CSV {}", path.display()))?;
    let mut w = BufWriter::new(f);
    writeln!(
        w,
        "iter,hw_us,npu_mhz,span_idx,task_start,task_end,start_us,end_us,dur_us"
    )?;
    for s in samples {
        let mut prev = 0.0f64;
        for sp in &meta.spans {
            let end_us = s.marker_us[sp.marker_idx];
            let dur_us = end_us - prev;
            writeln!(
                w,
                "{},{:.2},{:.1},{},{},{},{:.2},{:.2},{:.2}",
                s.iter, s.hw_us, npu_mhz, sp.span_idx, sp.task_start, sp.task_end, prev, end_us, dur_us
            )?;
            prev = end_us;
        }
    }
    w.flush()?;
    Ok(())
}

/// Write clock-synchronized DDR bandwidth samples for the median-`hw_us` iteration.
pub fn write_bw_csv(
    path: &Path,
    samples: &[RunSample],
    timer_hz: u32,
) -> Result<Option<BwSummary>> {
    let mut order: Vec<usize> = (0..samples.len())
        .filter(|&i| samples[i].bw_raw.len() >= 2)
        .collect();
    if order.is_empty() {
        return Ok(None);
    }
    order.sort_by(|&a, &b| {
        samples[a]
            .hw_us
            .partial_cmp(&samples[b].hw_us)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let chosen = &samples[order[order.len() / 2]];
    let hz = timer_hz as f64;
    let last_marker_us = chosen.marker_us.last().copied().unwrap_or(chosen.hw_us);

    let f = File::create(path)
        .with_context(|| format!("failed to create bandwidth CSV {}", path.display()))?;
    let mut w = BufWriter::new(f);
    writeln!(
        w,
        "iter,t_us,dt_us,tot_gbs,rd_gbs,wr_gbs,wt_gbs,rd_bytes,wr_bytes,wt_bytes"
    )?;

    let mut summary = BwSummary {
        iter: chosen.iter,
        ..Default::default()
    };
    let mut sum_rd: u64 = 0;
    let mut sum_wr: u64 = 0;
    let mut sum_wt: u64 = 0;

    for pair in chosen.bw_raw.windows(2) {
        let prev = pair[0];
        let cur = pair[1];
        let dt_ticks = cur.t_ticks.wrapping_sub(prev.t_ticks);
        let dt_us = dt_ticks as f64 * 1e6 / hz;
        if dt_us < 0.25 {
            continue;
        }
        // Midpoint of [prev, cur] relative to the same t0 used by operator markers.
        let t_cur_us = (cur.t_ticks.wrapping_sub(chosen.t0_ticks) as i32) as f64 * 1e6 / hz;
        let t_mid_us = t_cur_us - 0.5 * dt_us;
        if t_mid_us < -20.0 || t_mid_us > last_marker_us + 50.0 {
            continue;
        }
        // Guard against hardware counter reset at RKNPU_SUBMIT start.
        let dwr = if cur.wr >= prev.wr { cur.wr - prev.wr } else { cur.wr };
        let drd = if cur.rd >= prev.rd { cur.rd - prev.rd } else { cur.rd };
        let dwt = if cur.wt >= prev.wt { cur.wt - prev.wt } else { cur.wt };

        let rd_bytes = (drd as u64) * (NPU_BW_BYTES_PER_UNIT as u64);
        let wr_bytes = (dwr as u64) * (NPU_BW_BYTES_PER_UNIT as u64);
        let wt_bytes = (dwt as u64) * (NPU_BW_BYTES_PER_UNIT as u64);
        let rd_gbs = (rd_bytes as f64) / (dt_us * 1e3);
        let wr_gbs = (wr_bytes as f64) / (dt_us * 1e3);
        let wt_gbs = (wt_bytes as f64) / (dt_us * 1e3);
        let tot_gbs = rd_gbs + wr_gbs + wt_gbs;

        if tot_gbs > summary.peak_tot_gbs {
            summary.peak_tot_gbs = tot_gbs;
        }
        sum_rd += rd_bytes;
        sum_wr += wr_bytes;
        sum_wt += wt_bytes;
        summary.samples += 1;

        writeln!(
            w,
            "{},{:.2},{:.2},{:.3},{:.3},{:.3},{:.3},{},{},{}",
            chosen.iter,
            t_mid_us,
            dt_us,
            tot_gbs,
            rd_gbs,
            wr_gbs,
            wt_gbs,
            rd_bytes,
            wr_bytes,
            wt_bytes
        )?;
    }
    w.flush()?;
    summary.total_rd_mb = sum_rd as f64 / 1e6;
    summary.total_wr_mb = sum_wr as f64 / 1e6;
    summary.total_wt_mb = sum_wt as f64 / 1e6;
    Ok(Some(summary))
}
