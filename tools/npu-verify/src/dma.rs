// SPDX-License-Identifier: AGPL-3.0-only
//! Minimal Linux DMA-BUF heap allocator with Rockchip partial cache sync.

use nix::fcntl::{open, OFlag};
use nix::sys::mman::{mmap, munmap, MapFlags, ProtFlags};
use nix::sys::stat::Mode;
use std::ffi::c_void;
use std::num::NonZeroUsize;
use std::ops::{Deref, DerefMut, Range};
use std::os::fd::{BorrowedFd, FromRawFd as _, OwnedFd};
use std::os::unix::io::{AsFd, AsRawFd, RawFd};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::slice;
use std::sync::{Mutex, MutexGuard, OnceLock};

pub const DEFAULT_HEAP_PATH: &str = "/dev/dma_heap/system";

pub fn default_heap_path() -> &'static Path {
    static HEAP_PATH: OnceLock<PathBuf> = OnceLock::new();
    HEAP_PATH.get_or_init(|| {
        std::env::var_os("RK_DMA_HEAP")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(DEFAULT_HEAP_PATH))
    })
}

const DMA_HEAP_IOC_MAGIC: u8 = b'H';
const DMA_BUF_BASE: u8 = b'b';

const DMA_BUF_SYNC_READ: u64 = 1 << 0;
const DMA_BUF_SYNC_WRITE: u64 = 2;
const DMA_BUF_SYNC_RW: u64 = DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE;
const DMA_BUF_SYNC_START: u64 = 0 << 2;
const DMA_BUF_SYNC_END: u64 = 1 << 2;

nix::ioctl_readwrite!(dma_heap_alloc, DMA_HEAP_IOC_MAGIC, 0x0, DmaHeapAllocationData);
nix::ioctl_write_ptr!(dma_buf_sync, DMA_BUF_BASE, 0, DmaBufSync);
nix::ioctl_write_ptr!(dma_buf_sync_partial, DMA_BUF_BASE, 2, DmaBufSyncPartial);

#[repr(C)]
struct DmaBufSyncPartial {
    flags: u64,
    offset: u32,
    len: u32,
}
const _: () = assert!(std::mem::size_of::<DmaBufSyncPartial>() == 16);

#[repr(C)]
#[derive(Debug, Default)]
struct DmaHeapAllocationData {
    len: u64,
    fd: i32,
    fd_flags: u32,
    heap_flags: u64,
}

#[repr(C)]
#[derive(Debug, Default)]
struct DmaBufSync {
    flags: u64,
}

pub struct MappedDmaBuffer {
    fd: OwnedFd,
    ptr: NonNull<c_void>,
    size: usize,
    readers: Mutex<()>,
}

impl MappedDmaBuffer {
    pub fn map_read_only(fd: BorrowedFd<'_>, size: usize) -> std::io::Result<Self> {
        let fd = fd.try_clone_to_owned()?;
        Self::map_owned(fd, size, ProtFlags::PROT_READ).map_err(std::io::Error::from)
    }

    fn map_owned(fd: OwnedFd, size: usize, prot: ProtFlags) -> Result<Self, nix::Error> {
        let length = NonZeroUsize::new(size).ok_or(nix::errno::Errno::EINVAL)?;
        // SAFETY: mapping owns the FD and unmaps this exact region on drop.
        let ptr = unsafe { mmap(None, length, prot, MapFlags::MAP_SHARED, &fd, 0)? };
        Ok(Self {
            fd,
            ptr,
            size,
            readers: Mutex::new(()),
        })
    }

    pub fn read_ranges<const N: usize>(&self, ranges: [Range<usize>; N]) -> CpuReadRanges<'_, N> {
        self.check_ranges(&ranges);
        let lock = self.readers.lock().unwrap_or_else(|e| e.into_inner());
        self.sync_ranges(DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ, &ranges);
        CpuReadRanges {
            mapping: self,
            ranges,
            _lock: lock,
        }
    }

    fn check_ranges(&self, ranges: &[Range<usize>]) {
        let mut end = 0;
        for r in ranges {
            assert!(
                end <= r.start && r.start <= r.end && r.end <= self.size,
                "DMA-BUF range {r:?} out of bounds, unordered or overlapping (size {})",
                self.size
            );
            assert!(r.end <= u32::MAX as usize);
            end = r.end;
        }
    }

    fn sync_ranges(&self, flags: u64, ranges: &[Range<usize>]) {
        for r in ranges.iter().filter(|r| !r.is_empty()) {
            if let Err(e) = self.sync_range(flags, r) {
                // Fall back to whole-buffer sync if kernel lacks CONFIG_DMABUF_PARTIAL
                if matches!(e, nix::errno::Errno::ENOTTY | nix::errno::Errno::EINVAL) {
                    self.sync(flags);
                    return;
                }
                self.sync_failed("DMA_BUF_IOCTL_SYNC_PARTIAL", flags, e);
            }
        }
    }

    fn sync_range(&self, flags: u64, r: &Range<usize>) -> Result<(), nix::errno::Errno> {
        let args = DmaBufSyncPartial {
            flags,
            offset: r.start as u32,
            len: (r.end - r.start) as u32,
        };
        loop {
            match unsafe { dma_buf_sync_partial(self.fd.as_raw_fd(), &args) } {
                Err(nix::errno::Errno::EINTR | nix::errno::Errno::EAGAIN) => continue,
                result => return result.map(|_| ()),
            }
        }
    }

    fn sync_failed(&self, op: &str, flags: u64, err: nix::errno::Errno) -> ! {
        eprintln!("fatal {op}: fd={}, flags={flags:#x}: {err}", self.fd.as_raw_fd());
        std::process::abort();
    }

    fn sync(&self, flags: u64) {
        let sync_data = DmaBufSync { flags };
        loop {
            match unsafe { dma_buf_sync(self.fd.as_raw_fd(), &sync_data) } {
                Ok(_) => return,
                Err(nix::errno::Errno::EINTR | nix::errno::Errno::EAGAIN) => continue,
                Err(err) => self.sync_failed("DMA_BUF_IOCTL_SYNC", flags, err),
            }
        }
    }
}

impl AsRawFd for MappedDmaBuffer {
    fn as_raw_fd(&self) -> RawFd {
        self.fd.as_raw_fd()
    }
}

impl AsFd for MappedDmaBuffer {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }
}

impl Drop for MappedDmaBuffer {
    fn drop(&mut self) {
        let _ = unsafe { munmap(self.ptr, self.size) };
    }
}

unsafe impl Send for MappedDmaBuffer {}
unsafe impl Sync for MappedDmaBuffer {}

pub struct CpuReadRanges<'a, const N: usize> {
    mapping: &'a MappedDmaBuffer,
    ranges: [Range<usize>; N],
    _lock: MutexGuard<'a, ()>,
}

impl<const N: usize> CpuReadRanges<'_, N> {
    pub fn slices(&self) -> [&[u8]; N] {
        let base = self.mapping.ptr.as_ptr().cast::<u8>();
        std::array::from_fn(|i| unsafe {
            let r = &self.ranges[i];
            slice::from_raw_parts(base.add(r.start), r.len())
        })
    }
}

impl<const N: usize> Drop for CpuReadRanges<'_, N> {
    fn drop(&mut self) {
        self.mapping
            .sync_ranges(DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ, &self.ranges);
    }
}

pub struct CpuWriteRanges<'a, const N: usize> {
    mapping: &'a mut MappedDmaBuffer,
    ranges: [Range<usize>; N],
}

impl<const N: usize> CpuWriteRanges<'_, N> {
    pub fn slices(&mut self) -> [&mut [u8]; N] {
        let base = self.mapping.ptr.as_ptr().cast::<u8>();
        std::array::from_fn(|i| unsafe {
            let r = &self.ranges[i];
            slice::from_raw_parts_mut(base.add(r.start), r.len())
        })
    }
}

impl<const N: usize> Drop for CpuWriteRanges<'_, N> {
    fn drop(&mut self) {
        self.mapping
            .sync_ranges(DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE, &self.ranges);
    }
}

pub struct CpuWriteAccess<'a> {
    mapping: &'a mut MappedDmaBuffer,
    direction: u64,
}

impl Deref for CpuWriteAccess<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        unsafe { slice::from_raw_parts(self.mapping.ptr.as_ptr().cast(), self.mapping.size) }
    }
}

impl DerefMut for CpuWriteAccess<'_> {
    fn deref_mut(&mut self) -> &mut [u8] {
        unsafe { slice::from_raw_parts_mut(self.mapping.ptr.as_ptr().cast(), self.mapping.size) }
    }
}

impl Drop for CpuWriteAccess<'_> {
    fn drop(&mut self) {
        self.mapping.sync(DMA_BUF_SYNC_END | self.direction);
    }
}

pub struct DmaBuffer {
    mapping: MappedDmaBuffer,
}

impl DmaBuffer {
    pub fn new(size: usize) -> Result<Self, nix::Error> {
        Self::new_from_heap(default_heap_path(), size)
    }

    pub fn new_from_heap(heap_path: &Path, size: usize) -> Result<Self, nix::Error> {
        NonZeroUsize::new(size).ok_or(nix::errno::Errno::EINVAL)?;
        let heap_fd = open(heap_path, OFlag::O_RDWR | OFlag::O_CLOEXEC, Mode::empty())?;
        let mut alloc_data = DmaHeapAllocationData {
            len: size as u64,
            fd_flags: (OFlag::O_CLOEXEC | OFlag::O_RDWR).bits() as u32,
            ..Default::default()
        };
        unsafe {
            dma_heap_alloc(heap_fd.as_raw_fd(), &mut alloc_data)?;
        }
        let fd = unsafe { OwnedFd::from_raw_fd(alloc_data.fd) };
        Self::from_fd(fd, size)
    }

    pub fn as_mut_ptr(&self) -> *mut u8 {
        self.mapping.ptr.as_ptr().cast::<u8>()
    }

    pub(crate) fn from_fd(fd: OwnedFd, size: usize) -> Result<Self, nix::Error> {
        let mapping =
            MappedDmaBuffer::map_owned(fd, size, ProtFlags::PROT_READ | ProtFlags::PROT_WRITE)?;
        Ok(Self { mapping })
    }

    pub(crate) fn len(&self) -> usize {
        self.mapping.size
    }

    pub fn write_ranges<const N: usize>(
        &mut self,
        ranges: [Range<usize>; N],
    ) -> CpuWriteRanges<'_, N> {
        self.mapping.check_ranges(&ranges);
        self.mapping
            .sync_ranges(DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE, &ranges);
        CpuWriteRanges {
            mapping: &mut self.mapping,
            ranges,
        }
    }

    pub fn read_write(&mut self) -> CpuWriteAccess<'_> {
        self.mapping.sync(DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW);
        CpuWriteAccess {
            mapping: &mut self.mapping,
            direction: DMA_BUF_SYNC_RW,
        }
    }
}

impl AsRawFd for DmaBuffer {
    fn as_raw_fd(&self) -> RawFd {
        self.mapping.as_raw_fd()
    }
}

impl AsFd for DmaBuffer {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.mapping.as_fd()
    }
}
