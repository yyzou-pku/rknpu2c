// SPDX-License-Identifier: AGPL-3.0-only
//! Minimal synchronous RKNN v0x1004 runtime backed by `/dev/rknpu`.

use std::ops::Deref;

use anyhow::{bail, Result};

use crate::dma::{CpuReadRanges, CpuWriteRanges};
use crate::driver::{
    Buffer, Device, Submit, JOB_PC, JOB_PINGPONG, MEMORY_CACHEABLE, MEMORY_KERNEL_MAPPING,
};
use crate::model::{
    relocate_task_regcmd_addresses, Model, SubgraphMetadata, TensorDataType, TensorFormat,
};

#[derive(Clone, Debug, PartialEq)]
pub struct TensorBinding {
    pub name: String,
    pub data_type: TensorDataType,
    pub format: TensorFormat,
    pub physical_shape: Vec<u32>,
    pub logical_shape: Vec<u32>,
    pub scales: Vec<f32>,
    pub zero_points: Vec<i32>,
    pub byte_size: usize,
    allocation_offset: usize,
}

pub struct Runtime {
    device: Device,
}

#[derive(Clone, Debug)]
pub struct OpSlice {
    pub op_type: String,
    pub name: String,
    pub task_start: u32,
    pub task_count: u32,
    pub output: Option<TensorBinding>,
}

#[derive(Clone, Copy, Debug)]
pub struct MemoryProfile {
    pub weight_bytes: usize,
    pub internal_bytes: usize,
    pub other_bytes: usize,
    pub total_bytes: usize,
    pub file_bytes: usize,
}

pub struct LoadedModel {
    device: Device,
    tasks: Buffer,
    model: Buffer,
    task_count: u32,
    ping_pong: bool,
    hardware_elapsed_ns: i64,
    memory_profile: MemoryProfile,
    inputs: Vec<TensorBinding>,
    outputs: Vec<TensorBinding>,
    ops: Vec<OpSlice>,
}

impl Runtime {
    pub fn open() -> Result<Self> {
        Ok(Self {
            device: Device::open()?,
        })
    }

    pub fn driver_version_code(&self) -> Result<u32> {
        Ok(self.device.driver_version_code()?)
    }

    pub fn traffic(&self) -> Result<crate::traffic::Traffic> {
        self.device.traffic()
    }

    pub fn load(&self, bytes: &[u8]) -> Result<LoadedModel> {
        self.load_with_options(bytes, false)
    }

    pub fn load_uncached(&self, bytes: &[u8]) -> Result<LoadedModel> {
        self.load_with_options(bytes, true)
    }

    fn load_with_options(&self, bytes: &[u8], uncached_model: bool) -> Result<LoadedModel> {
        let model = Model::parse(bytes)?;
        let metadata = model.metadata()?;
        if metadata.subgraphs.len() != 1 {
            bail!("expected exactly 1 subgraph, found {}", metadata.subgraphs.len());
        }
        let graph = &metadata.subgraphs[0];
        let described_tasks: u32 = graph
            .operators
            .iter()
            .map(|op| op.task_counts.first().copied().unwrap_or(0))
            .sum();
        if described_tasks != model.model_header.task_count {
            bail!(
                "operator task counts ({described_tasks}) != header task_count ({})",
                model.model_header.task_count
            );
        }
        let ping_pong = graph
            .operators
            .iter()
            .flat_map(|op| &op.task_flags)
            .all(|&flag| flag == 0);

        let scratch_offset = model.regcmd.len() + model.misc.len() + model.weights.len();
        let allocation_size = scratch_offset + model.model_header.internal_size as usize;

        let inputs = bindings(
            graph,
            &graph.input_indices,
            scratch_offset,
            model.model_header.internal_size as usize,
        )?;
        let outputs = bindings(
            graph,
            &graph.output_indices,
            scratch_offset,
            model.model_header.internal_size as usize,
        )?;

        let mut tasks = self.device.allocate_with_flags(
            model.tasks.len(),
            MEMORY_CACHEABLE | MEMORY_KERNEL_MAPPING,
        )?;
        let mut allocation = if uncached_model {
            self.device.allocate_uncached(allocation_size)?
        } else {
            self.device
                .allocate_with_flags(allocation_size, MEMORY_CACHEABLE)?
        };
        {
            let mut data = allocation.read_write();
            let mut cursor = 0;
            for section in [model.regcmd, model.misc, model.weights] {
                let end = cursor + section.len();
                data[cursor..end].copy_from_slice(section);
                cursor = end;
            }
        }
        {
            let mut data = tasks.read_write();
            data.copy_from_slice(model.tasks);
            relocate_task_regcmd_addresses(
                &mut data,
                model.model_header.task_count,
                allocation.dma_address(),
            )?;
        }

        let internal_size = model.model_header.internal_size as usize;
        let mut ops = Vec::with_capacity(graph.operators.len());
        let mut cursor_task = 0u32;
        for (i, op) in graph.operators.iter().enumerate() {
            let cnt = op.task_counts.first().copied().unwrap_or(0);
            if cnt > 0 {
                let output = op
                    .output_indices
                    .first()
                    .and_then(|&tidx| bindings(graph, &[tidx], scratch_offset, internal_size).ok())
                    .and_then(|mut v| v.pop());
                ops.push(OpSlice {
                    op_type: op.operator_type.unwrap_or("Unknown").to_owned(),
                    name: op
                        .name
                        .map(|s| s.to_owned())
                        .unwrap_or_else(|| format!("op_{i}")),
                    task_start: cursor_task,
                    task_count: cnt,
                    output,
                });
                cursor_task += cnt;
            }
        }

        let weight_bytes = model.weights.len();
        let other_bytes = model.regcmd.len() + model.misc.len() + model.tasks.len();
        let memory_profile = MemoryProfile {
            weight_bytes,
            internal_bytes: internal_size,
            other_bytes,
            total_bytes: weight_bytes + internal_size + other_bytes,
            file_bytes: bytes.len(),
        };

        Ok(LoadedModel {
            device: self.device.clone(),
            tasks,
            model: allocation,
            task_count: model.model_header.task_count,
            ping_pong,
            hardware_elapsed_ns: 0,
            memory_profile,
            inputs,
            outputs,
            ops,
        })
    }
}

impl LoadedModel {
    pub fn memory_profile(&self) -> MemoryProfile {
        self.memory_profile
    }
    pub fn task_count(&self) -> u32 {
        self.task_count
    }

    pub fn model_dmabuf_raw_fd(&self) -> std::os::fd::RawFd {
        self.model.dmabuf_raw_fd()
    }

    pub fn model_cpu_mut_ptr(&self) -> *mut u8 {
        self.model.cpu_mut_ptr()
    }

    pub fn model_read_u32_volatile(&self, offset: usize) -> u32 {
        self.model.read_u32_volatile(offset)
    }

    pub fn model_write_bytes(&mut self, offset: usize, bytes: &[u8]) {
        let mut w = self.model.write_range(offset..offset + bytes.len());
        w.slices()[0].copy_from_slice(bytes);
    }

    pub fn model_fill_bytes(&mut self, offset: usize, len: usize, val: u8) {
        let mut w = self.model.write_range(offset..offset + len);
        w.slices()[0].fill(val);
    }

    pub fn model_read_range(&self, range: std::ops::Range<usize>) -> Vec<u8> {
        let r = self.model.read_range(range);
        r.slices()[0].to_vec()
    }

    pub fn inputs(&self) -> &[TensorBinding] {
        &self.inputs
    }

    pub fn outputs(&self) -> &[TensorBinding] {
        &self.outputs
    }

    pub fn input_native_mut(&mut self, index: usize) -> Option<TensorWriteAccess<'_>> {
        let binding = self.inputs.get(index)?;
        let range = binding.allocation_offset..binding.allocation_offset + binding.byte_size;
        Some(TensorWriteAccess {
            access: self.model.write_range(range),
        })
    }

    pub fn output_native(&self, index: usize) -> Option<TensorReadAccess<'_>> {
        let binding = self.outputs.get(index)?;
        self.read_binding(binding)
    }

    pub fn read_binding(&self, binding: &TensorBinding) -> Option<TensorReadAccess<'_>> {
        let end = binding.allocation_offset.checked_add(binding.byte_size)?;
        let range = binding.allocation_offset..end;
        Some(TensorReadAccess {
            access: self.model.read_range(range),
        })
    }

    pub fn ops(&self) -> &[OpSlice] {
        &self.ops
    }

    pub fn last_hardware_elapsed_ns(&self) -> i64 {
        self.hardware_elapsed_ns
    }

    pub fn run(&mut self) -> Result<()> {
        self.run_range(0, self.task_count)
    }

    /// Submit a contiguous `[task_start, task_start + task_number)` slice to `/dev/rknpu`.
    pub fn run_range(&mut self, task_start: u32, task_number: u32) -> Result<()> {
        let mut submit = Submit {
            flags: JOB_PC | if self.ping_pong && task_number > 1 { JOB_PINGPONG } else { 0 },
            timeout_ms: 10_000,
            task_start,
            task_number,
            task_object_address: self.tasks.object_address(),
            task_base_address: self.model.dma_address(),
            ..Submit::default()
        };
        self.device.submit(&mut submit)?;
        self.hardware_elapsed_ns = submit.hardware_elapsed_time;
        Ok(())
    }
}

pub struct TensorReadAccess<'a> {
    access: CpuReadRanges<'a, 1>,
}

impl Deref for TensorReadAccess<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.access.slices()[0]
    }
}

pub struct TensorWriteAccess<'a> {
    access: CpuWriteRanges<'a, 1>,
}

impl TensorWriteAccess<'_> {
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        self.access.slices()[0]
    }
}

fn bindings(
    graph: &SubgraphMetadata<'_>,
    indices: &[u32],
    scratch_offset: usize,
    scratch_size: usize,
) -> Result<Vec<TensorBinding>> {
    indices
        .iter()
        .map(|&index| {
            let t = graph
                .tensors
                .get(index as usize)
                .ok_or_else(|| anyhow::anyhow!("graph I/O tensor index {index} out of range"))?;
            let rel = t.data_offset as usize;
            let byte_size = t.byte_size as usize;
            if rel + byte_size > scratch_size {
                bail!("graph I/O tensor '{}' lies outside scratch memory", t.name);
            }
            Ok(TensorBinding {
                name: t.name.to_owned(),
                data_type: t.data_type,
                format: t.format,
                physical_shape: t.physical_shape.clone(),
                logical_shape: t.logical_shape.clone(),
                scales: t.scales.clone(),
                zero_points: t.zero_points.clone(),
                byte_size,
                allocation_offset: scratch_offset + rel,
            })
        })
        .collect()
}
