// SPDX-License-Identifier: AGPL-3.0-only
//! Zero-instrumentation runtime profiler for RV1126B (`npu-verify --profile`).
//!
//! Samples `PC_TASK_STATUS` (`0x2200_0048`) and AXI traffic counters
//! (`0x2200_2234` FeatWr, `0x2200_2238` FeatRd, `0x2200_223c` WtRd) read-only
//! via `/dev/mem` at ~1 us cadence using `CNTVCT_EL0` (24 MHz).
//!
//! Safety invariants verified on RV1126B silicon:
//! - ONLY `0x0xxx` (PC) and `0x2234..0x223c` (TOP AXI) are read; downstream
//!   sub-engine blocks (`0x1xxx`, `0x3xxx..0x7xxx`) and unmapped `0x24xx` are
//!   NEVER touched.
//! - `22000000.npu` runtime PM is held `on` (`runtime_status == active`) while
//!   sampling and restored on drop, preventing bus hangs on a suspended NPU.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::os::fd::{AsRawFd, RawFd};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use anyhow::{bail, ensure, Context, Result};
use nix::fcntl::{open, OFlag};
use nix::sys::stat::Mode;
use serde::Deserialize;

use crate::runtime::{LoadedModel, OpSlice};

#[derive(Debug, Clone, Deserialize)]
pub struct ProfileSpanJson {
    pub span_idx: usize,
    pub task_start: usize,
    pub task_end: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ProfileMetaJson {
    pub schema_version: u32,
    #[serde(default)]
    #[allow(dead_code)]
    pub mode: String,
    pub spans: Vec<ProfileSpanJson>,
}

impl ProfileMetaJson {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read profile metadata {}", path.display()))?;
        let meta: Self = serde_json::from_str(&text)
            .with_context(|| format!("failed to parse profile metadata {}", path.display()))?;
        ensure!(
            meta.schema_version == 1 || meta.schema_version == 2,
            "unsupported profile metadata schema_version {}",
            meta.schema_version
        );
        ensure!(!meta.spans.is_empty(), "profile metadata has 0 spans");
        Ok(meta)
    }

    /// Synthesize default spans directly from the `.rknn` model's operator table
    /// (or 1 span per task when no op table is present), enabling zero-sidecar
    /// profiling on any RV1126B `.rknn` model.
    pub fn from_model_ops(ops: &[OpSlice], total_tasks: usize) -> Self {
        let mut spans = Vec::new();
        for op in ops {
            if op.task_count == 0 {
                continue;
            }
            let start = op.task_start as usize;
            let end = (start + op.task_count as usize).saturating_sub(1);
            if start < total_tasks {
                spans.push(ProfileSpanJson {
                    span_idx: spans.len(),
                    task_start: start,
                    task_end: end.min(total_tasks.saturating_sub(1)),
                });
            }
        }
        if spans.is_empty() {
            for t in 0..total_tasks {
                spans.push(ProfileSpanJson {
                    span_idx: t,
                    task_start: t,
                    task_end: t,
                });
            }
        }
        Self {
            schema_version: 2,
            mode: "pc_status".to_owned(),
            spans,
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
pub fn read_cntvct_and_freq() -> (u64, u32) {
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
pub fn read_cntvct_and_freq() -> (u64, u32) {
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

const NPU_MMIO_BASE_PHYS: nix::libc::off_t = 0x2200_0000;
/// Map only `0x2200_0000..0x2200_2fff` (12 KiB): covers `0x0048` and `0x2234..0x223c`,
/// stopping strictly before `0x3000` (sub-engine banks). NEVER read `0x1xxx` or `0x24xx`.
const NPU_MMIO_MAP_LEN: usize = 0x3000;
const NPU_PC_TASK_STATUS_OFF: usize = 0x0048 / 4;
const NPU_BW_WR_OFF: usize = 0x2234 / 4;
const NPU_BW_RD_OFF: usize = 0x2238 / 4;
const NPU_BW_WT_OFF: usize = 0x223c / 4;
const NPU_BW_BYTES_PER_UNIT: f64 = 16.0;

const NPU_PM_CONTROL_PATH: &str = "/sys/devices/platform/22000000.npu/power/control";
const NPU_PM_STATUS_PATH: &str = "/sys/devices/platform/22000000.npu/power/runtime_status";

/// RAII guard that keeps `22000000.npu` runtime PM active while `/dev/mem`
/// MMIO sampling is enabled, restoring the previous control mode on drop.
struct NpuPmWakeGuard {
    prev_control: Option<String>,
}

impl NpuPmWakeGuard {
    fn acquire() -> Result<Self> {
        let prev = std::fs::read_to_string(NPU_PM_CONTROL_PATH)
            .ok()
            .map(|s| s.trim().to_owned());
        let mut prev_control = None;
        if let Some(ref p) = prev {
            if p != "on" {
                std::fs::write(NPU_PM_CONTROL_PATH, "on")
                    .with_context(|| format!("failed to write 'on' to {NPU_PM_CONTROL_PATH}"))?;
                prev_control = Some(p.clone());
            }
        }
        // Verify the NPU power domain is active before touching MMIO.
        if let Ok(st) = std::fs::read_to_string(NPU_PM_STATUS_PATH) {
            if st.trim() != "active" {
                // Wait briefly for runtime resume to settle.
                for _ in 0..50 {
                    thread::sleep(std::time::Duration::from_millis(1));
                    if std::fs::read_to_string(NPU_PM_STATUS_PATH)
                        .map(|s| s.trim() == "active")
                        .unwrap_or(false)
                    {
                        return Ok(Self { prev_control });
                    }
                }
                if let Some(ref p) = prev_control {
                    let _ = std::fs::write(NPU_PM_CONTROL_PATH, p);
                }
                bail!(
                    "22000000.npu runtime_status is '{}' (must be 'active' before MMIO read)",
                    st.trim()
                );
            }
        }
        Ok(Self { prev_control })
    }
}

impl Drop for NpuPmWakeGuard {
    fn drop(&mut self) {
        if let Some(ref prev) = self.prev_control {
            let _ = std::fs::write(NPU_PM_CONTROL_PATH, prev);
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PcBwRawSample {
    pub t_ticks: u32,
    pub pc_status: u32,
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

struct MmapRegion {
    ptr: *mut nix::libc::c_void,
    len: usize,
}

unsafe impl Send for MmapRegion {}

impl MmapRegion {
    fn map_ro(fd: RawFd, phys: nix::libc::off_t, len: usize) -> Result<Self> {
        let ptr = unsafe {
            nix::libc::mmap(
                ptr::null_mut(),
                len,
                nix::libc::PROT_READ,
                nix::libc::MAP_SHARED,
                fd,
                phys,
            )
        };
        if ptr == nix::libc::MAP_FAILED {
            bail!(
                "mmap(0x{:x}, 0x{:x}) failed: {}",
                phys,
                len,
                std::io::Error::last_os_error()
            );
        }
        Ok(Self { ptr, len })
    }

    #[inline]
    fn as_u32_ptr(&self) -> *const u32 {
        self.ptr as *const u32
    }
}

impl Drop for MmapRegion {
    fn drop(&mut self) {
        unsafe {
            let _ = nix::libc::munmap(self.ptr, self.len);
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

/// Lock-free ~1 us read-only `/dev/mem` sampler for RV1126B `PC_TASK_STATUS`
/// (`0x2200_0048`) and AXI traffic counters (`0x2200_2234/38/3c`), clocked on
/// `CNTVCT_EL0` (24 MHz).
pub struct PcBwSampler {
    active: Arc<AtomicBool>,
    started: Arc<AtomicBool>,
    ready: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    buf: Arc<Mutex<Vec<PcBwRawSample>>>,
    handle: Option<JoinHandle<()>>,
    timer_hz: u32,
    _pm_guard: NpuPmWakeGuard,
}

impl PcBwSampler {
    pub fn start(step_us: u32) -> Result<Self> {
        let pm_guard = NpuPmWakeGuard::acquire()?;
        let fd = open(
            "/dev/mem",
            OFlag::O_RDONLY | OFlag::O_SYNC,
            Mode::empty(),
        )
        .context("open /dev/mem read-only for NPU PC_TASK_STATUS + AXI bandwidth counters")?;
        let mmio = MmapRegion::map_ro(fd.as_raw_fd(), NPU_MMIO_BASE_PHYS, NPU_MMIO_MAP_LEN)?;
        drop(fd);

        let (_, hz) = read_cntvct_and_freq();
        let timer_hz = if hz > 0 { hz } else { 24_000_000 };
        let step_ticks = ((timer_hz as u64) * (step_us.max(1) as u64) / 1_000_000).max(1) as u32;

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

        let handle = thread::spawn(move || {
            pin_to_last_cpu();
            let base = mmio.as_u32_ptr();
            let mut local: Vec<PcBwRawSample> = Vec::with_capacity(65536);

            while !stop_bg.load(Ordering::Relaxed) {
                if !active_bg.load(Ordering::Acquire) {
                    thread::sleep(std::time::Duration::from_micros(50));
                    continue;
                }
                local.clear();
                started_bg.store(true, Ordering::Release);
                let mut next_t = read_cntvct_and_freq().0 as u32;
                while active_bg.load(Ordering::Relaxed) {
                    let now = read_cntvct_and_freq().0 as u32;
                    if (now.wrapping_sub(next_t) as i32) < 0 {
                        continue;
                    }
                    next_t = now.wrapping_add(step_ticks);
                    let pc_status = unsafe { base.add(NPU_PC_TASK_STATUS_OFF).read_volatile() };
                    let wr = unsafe { base.add(NPU_BW_WR_OFF).read_volatile() };
                    let rd = unsafe { base.add(NPU_BW_RD_OFF).read_volatile() };
                    let wt = unsafe { base.add(NPU_BW_WT_OFF).read_volatile() };
                    local.push(PcBwRawSample {
                        t_ticks: now,
                        pc_status,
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
            drop(mmio);
        });

        Ok(Self {
            active,
            started,
            ready,
            stop,
            buf,
            handle: Some(handle),
            timer_hz,
            _pm_guard: pm_guard,
        })
    }

    pub fn timer_hz(&self) -> u32 {
        self.timer_hz
    }

    pub fn begin_capture(&self) {
        self.ready.store(false, Ordering::Relaxed);
        self.started.store(false, Ordering::Relaxed);
        self.active.store(true, Ordering::Release);
        while !self.started.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
    }

    pub fn end_capture(&self) -> Vec<PcBwRawSample> {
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

impl Drop for PcBwSampler {
    fn drop(&mut self) {
        self.active.store(false, Ordering::Release);
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        // `_pm_guard` drops after the sampler thread exits and unmaps MMIO.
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
    pub task_start_us: Vec<f64>,
    pub task_end_us: Vec<f64>,
    pub raw: Vec<PcBwRawSample>,
}

/// Extract per-task `[start_us, end_us]` from a `PC_TASK_STATUS` trace.
///
/// On RV1126B, `0x2200_0048` exposes:
/// - `lo = pc & 0xfff`: fetched task counter (`1..N-1`, wrapping to `0` on the last task)
/// - `hi = (pc >> 16) & 0xfff`: currently executing 0-based task index (`0..N-1`)
fn extract_task_timings(
    raw: &[PcBwRawSample],
    total_tasks: usize,
    timer_hz: u32,
    hw_us: f64,
) -> (u32, Vec<f64>, Vec<f64>) {
    let hz = timer_hz as f64;
    if total_tasks == 0 || raw.is_empty() {
        return (0, vec![0.0; total_tasks], vec![hw_us; total_tasks]);
    }

    // Locate the active window where `(lo > 0 || hi > 0)`.
    let start_idx = raw
        .iter()
        .position(|s| (s.pc_status & 0x0fff_0fff) != 0)
        .unwrap_or(0);
    let end_active_idx = raw
        .iter()
        .rposition(|s| (s.pc_status & 0x0fff_0fff) != 0)
        .unwrap_or(raw.len() - 1);

    let t0_ticks = raw[start_idx].t_ticks;
    let t_end_ticks = if end_active_idx + 1 < raw.len() {
        raw[end_active_idx + 1].t_ticks
    } else {
        raw[end_active_idx].t_ticks
    };
    let observed_end_us = (t_end_ticks.wrapping_sub(t0_ticks) as f64) * 1e6 / hz;
    let total_end_us = if observed_end_us > 0.5 {
        observed_end_us
    } else {
        hw_us
    };

    let mut task_start: Vec<Option<f64>> = vec![None; total_tasks];
    task_start[0] = Some(0.0);

    let mut max_seen_hi: usize = 0;
    for s in &raw[start_idx..=end_active_idx] {
        let lo = (s.pc_status & 0xfff) as usize;
        let hi = ((s.pc_status >> 16) & 0xfff) as usize;
        if lo == 0 && hi == 0 {
            continue;
        }
        if hi < total_tasks && hi > max_seen_hi {
            let t_us = (s.t_ticks.wrapping_sub(t0_ticks) as f64) * 1e6 / hz;
            task_start[hi] = Some(t_us);
            max_seen_hi = hi;
        }
    }

    // Fill any ultra-short (<1.2 us) tasks skipped between consecutive polls via linear interpolation.
    let mut start_us = vec![0.0f64; total_tasks];
    let mut last_known_idx = 0usize;
    let mut last_known_t = 0.0f64;
    for i in 1..total_tasks {
        if let Some(t) = task_start[i] {
            let gap = i - last_known_idx;
            if gap > 1 {
                for k in 1..gap {
                    start_us[last_known_idx + k] =
                        last_known_t + (t - last_known_t) * (k as f64 / gap as f64);
                }
            }
            start_us[i] = t;
            last_known_idx = i;
            last_known_t = t;
        }
    }
    if last_known_idx + 1 < total_tasks {
        let gap = total_tasks - last_known_idx;
        for k in 1..gap {
            start_us[last_known_idx + k] =
                last_known_t + (total_end_us - last_known_t) * (k as f64 / gap as f64);
        }
    }

    let mut end_us = vec![total_end_us; total_tasks];
    for i in 0..total_tasks.saturating_sub(1) {
        end_us[i] = start_us[i + 1].max(start_us[i]);
    }
    if let Some(last) = end_us.last_mut() {
        *last = total_end_us.max(*start_us.last().unwrap_or(&0.0));
    }

    (t0_ticks, start_us, end_us)
}

pub fn capture_run(
    loaded: &mut LoadedModel,
    total_tasks: usize,
    sampler: &PcBwSampler,
    iter: usize,
) -> Result<RunSample> {
    sampler.begin_capture();
    let run_res = loaded.run();
    let raw = sampler.end_capture();
    run_res?;
    let hw_us = loaded.last_hardware_elapsed_ns() as f64 / 1000.0;
    let (t0_ticks, task_start_us, task_end_us) =
        extract_task_timings(&raw, total_tasks, sampler.timer_hz(), hw_us);

    Ok(RunSample {
        iter,
        hw_us,
        t0_ticks,
        task_start_us,
        task_end_us,
        raw,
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
        let n_tasks = s.task_start_us.len();
        for sp in &meta.spans {
            if sp.task_start >= n_tasks || sp.task_end >= n_tasks {
                continue;
            }
            let start_us = s.task_start_us[sp.task_start];
            let end_us = s.task_end_us[sp.task_end];
            let dur_us = (end_us - start_us).max(0.0);
            writeln!(
                w,
                "{},{:.2},{:.1},{},{},{},{:.2},{:.2},{:.2}",
                s.iter, s.hw_us, npu_mhz, sp.span_idx, sp.task_start, sp.task_end, start_us, end_us, dur_us
            )?;
        }
    }
    w.flush()?;
    Ok(())
}

/// Preserve PC task boundaries for the same submission as the AXI samples.
/// No additional MMIO reads. A missed transition is interpolated by extract_task_timings.
pub fn write_task_csv(path: &Path, sample: &RunSample) -> Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    writeln!(w, "iter,task,start_us,end_us,start_source,end_source")?;
    let n = sample.task_start_us.len();
    let mut sources = vec!["interpolated"; n + 1];
    sources[0] = "window";
    sources[n] = "window";
    let mut highest = 0;
    for raw in &sample.raw {
        let hi = ((raw.pc_status >> 16) & 0xfff) as usize;
        if hi > highest && hi < n {
            sources[hi] = "pc";
            highest = hi;
        }
    }
    for t in 0..n {
        writeln!(
            w, "{},{},{:.3},{:.3},{},{}",
            sample.iter, t, sample.task_start_us[t], sample.task_end_us[t], sources[t], sources[t + 1]
        )?;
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
        .filter(|&i| samples[i].raw.len() >= 2)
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
    let last_end_us = chosen.task_end_us.last().copied().unwrap_or(chosen.hw_us);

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

    for pair in chosen.raw.windows(2) {
        let prev = pair[0];
        let cur = pair[1];
        let dt_ticks = cur.t_ticks.wrapping_sub(prev.t_ticks);
        let dt_us = dt_ticks as f64 * 1e6 / hz;
        if dt_us < 0.25 {
            continue;
        }
        let t_cur_us = (cur.t_ticks.wrapping_sub(chosen.t0_ticks) as i32) as f64 * 1e6 / hz;
        let t_mid_us = t_cur_us - 0.5 * dt_us;
        if t_mid_us < -20.0 || t_mid_us > last_end_us + 50.0 {
            continue;
        }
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
