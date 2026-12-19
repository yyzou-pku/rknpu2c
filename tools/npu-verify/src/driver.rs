// SPDX-License-Identifier: AGPL-3.0-only
//! Minimal typed bindings for Rockchip `/dev/rknpu` ioctls (RV1126B / RK3576 / RK3588).

use std::cell::Cell;
use std::io;
use std::marker::PhantomData;
use std::ops::Range;
use std::os::fd::{AsFd, AsRawFd, OwnedFd, RawFd};
use std::sync::Arc;

use nix::fcntl::{open, OFlag};
use nix::sys::stat::Mode;

use crate::dma::{CpuReadRanges, CpuWriteAccess, CpuWriteRanges, DmaBuffer, MappedDmaBuffer};

pub const MEMORY_CACHEABLE: u32 = 1 << 1;
pub const MEMORY_KERNEL_MAPPING: u32 = 1 << 3;
pub const JOB_PC: u32 = 1;
pub const JOB_PINGPONG: u32 = 1 << 2;

const ACTION_GET_DRIVER_VERSION: u32 = 1;
const IOCTL_MAGIC: u8 = b'r';

pub(crate) fn check_rv1126b(version: u32) -> anyhow::Result<()> {
    let compatible = std::fs::read("/proc/device-tree/compatible")?;
    anyhow::ensure!(
        version == 908
            && compatible
                .split(|&b| b == 0)
                .any(|id| id == b"rockchip,rv1126b"),
        "traffic and DMA diagnostics require RV1126B driver 0.9.8"
    );
    Ok(())
}

nix::ioctl_readwrite!(ioctl_action, IOCTL_MAGIC, 0x00, Action);
nix::ioctl_readwrite!(ioctl_submit, IOCTL_MAGIC, 0x01, Submit);
nix::ioctl_readwrite!(ioctl_memory_create, IOCTL_MAGIC, 0x02, MemoryCreate);
nix::ioctl_readwrite!(ioctl_memory_destroy, IOCTL_MAGIC, 0x04, MemoryDestroy);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Action {
    pub flags: u32,
    pub value: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MemoryCreate {
    pub handle: u32,
    pub flags: u32,
    pub size: u64,
    pub object_address: u64,
    pub dma_address: u64,
    pub sram_size: u64,
    pub iommu_domain_id: i32,
    pub core_mask: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MemoryDestroy {
    pub handle: u32,
    pub reserved: u32,
    pub object_address: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SubcoreTask {
    pub task_start: u32,
    pub task_number: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Submit {
    pub flags: u32,
    pub timeout_ms: u32,
    pub task_start: u32,
    pub task_number: u32,
    pub task_counter: u32,
    pub priority: i32,
    pub task_object_address: u64,
    pub iommu_domain_id: u32,
    pub reserved: u32,
    pub task_base_address: u64,
    pub hardware_elapsed_time: i64,
    pub core_mask: u32,
    pub fence_fd: i32,
    pub subcore_tasks: [SubcoreTask; 5],
}

#[derive(Clone)]
pub struct Device {
    inner: Arc<DeviceInner>,
}

struct DeviceInner {
    fd: OwnedFd,
}

impl Device {
    pub fn open() -> io::Result<Self> {
        let fd = open("/dev/rknpu", OFlag::O_RDWR, Mode::empty())?;
        Ok(Self {
            inner: Arc::new(DeviceInner { fd }),
        })
    }

    pub fn driver_version_code(&self) -> io::Result<u32> {
        self.query_action(ACTION_GET_DRIVER_VERSION, 0)
    }

    pub fn traffic(&self) -> anyhow::Result<crate::traffic::Traffic> {
        // Unsupported drivers can return success without updating the value.
        crate::traffic::Traffic::snapshot(|id| self.query_action(id, 0xa5a5_a5a5))
    }

    fn query_action(&self, flags: u32, value: u32) -> io::Result<u32> {
        let mut action = Action { flags, value };
        unsafe { ioctl_action(self.raw_fd(), &mut action) }?;
        Ok(action.value)
    }

    fn raw_fd(&self) -> RawFd {
        self.inner.fd.as_raw_fd()
    }

    pub fn allocate_with_flags(&self, size: usize, requested_flags: u32) -> io::Result<Buffer> {
        if size == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "RKNPU allocation cannot be empty",
            ));
        }
        let memory = DmaBuffer::new(size).map_err(io::Error::from)?;
        self.import(memory, requested_flags)
    }

    pub fn allocate_uncached(&self, size: usize) -> io::Result<Buffer> {
        if size == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "RKNPU allocation cannot be empty",
            ));
        }
        let memory = DmaBuffer::new_from_heap(std::path::Path::new("/dev/dma_heap/system-uncached"), size)
            .map_err(io::Error::from)?;
        self.import(memory, 0)
    }

    pub(crate) fn import(&self, memory: DmaBuffer, requested_flags: u32) -> io::Result<Buffer> {
        let size = memory.len();
        let mut create = MemoryCreate {
            handle: memory.as_raw_fd() as u32,
            flags: requested_flags,
            size: size as u64,
            ..MemoryCreate::default()
        };
        unsafe { ioctl_memory_create(self.raw_fd(), &mut create) }?;
        let read_mapping = MappedDmaBuffer::map_read_only(memory.as_fd(), size)?;
        Ok(Buffer {
            device: self.inner.clone(),
            memory,
            read_mapping,
            _not_sync: PhantomData,
            object_address: create.object_address,
            dma_address: create.dma_address,
        })
    }

    pub fn submit(&self, submit: &mut Submit) -> io::Result<()> {
        unsafe { ioctl_submit(self.raw_fd(), submit) }?;
        Ok(())
    }
}

pub struct Buffer {
    device: Arc<DeviceInner>,
    memory: DmaBuffer,
    read_mapping: MappedDmaBuffer,
    _not_sync: PhantomData<Cell<()>>,
    object_address: u64,
    dma_address: u64,
}

impl Buffer {
    pub fn dmabuf_raw_fd(&self) -> RawFd {
        self.memory.as_raw_fd()
    }

    pub fn cpu_mut_ptr(&self) -> *mut u8 {
        self.memory.as_mut_ptr()
    }

    pub fn read_u32_volatile(&self, offset: usize) -> u32 {
        assert!(offset + 4 <= self.memory.len());
        unsafe { self.memory.as_mut_ptr().add(offset).cast::<u32>().read_volatile() }
    }

    pub fn dma_address(&self) -> u64 {
        self.dma_address
    }

    pub fn object_address(&self) -> u64 {
        self.object_address
    }

    pub fn read_write(&mut self) -> CpuWriteAccess<'_> {
        self.memory.read_write()
    }

    pub fn write_range(&mut self, range: Range<usize>) -> CpuWriteRanges<'_, 1> {
        self.memory.write_ranges([range])
    }

    pub fn read_range(&self, range: Range<usize>) -> CpuReadRanges<'_, 1> {
        self.read_mapping.read_ranges([range])
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        let mut destroy = MemoryDestroy {
            object_address: self.object_address,
            ..MemoryDestroy::default()
        };
        let _ = unsafe { ioctl_memory_destroy(self.device.fd.as_raw_fd(), &mut destroy) };
    }
}
