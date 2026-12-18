// SPDX-License-Identifier: AGPL-3.0-only
//! Minimal zero-copy parser for Rockchip RKNN v0x1004 containers and task relocation.

use std::error::Error;
use std::fmt;

const FILE_HEADER_SIZE: usize = 64;
const MODEL_HEADER_SIZE: usize = 64;
const SERIALIZED_HEADER_SIZE: usize = FILE_HEADER_SIZE + MODEL_HEADER_SIZE;

pub const RKNN_VERSION_1004: u64 = 0x1004;
pub const TASK_DESCRIPTOR_SIZE: usize = 40;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FileHeader {
    pub version: u64,
    pub declared_size: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ModelHeader {
    pub config_size: u32,
    pub task_size: u32,
    pub task_count: u32,
    pub regcmd_size: u32,
    pub internal_size: u32,
    pub weight_size: u32,
    pub misc_size: u32,
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
#[derive(Clone, Copy, Debug)]
pub struct Model<'a> {
    pub file_header: FileHeader,
    pub model_header: ModelHeader,
    pub tasks: &'a [u8],
    pub regcmd: &'a [u8],
    pub misc: &'a [u8],
    pub weights: &'a [u8],
    pub config: &'a [u8],
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ParseError {
    Truncated { needed: usize, available: usize },
    InvalidMagic([u8; 8]),
    UnsupportedVersion(u64),
    SizeOverflow,
    InvalidDeclaredSize { declared: u64, computed: usize },
    InvalidConfigIdentifier([u8; 4]),
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated { needed, available } => {
                write!(f, "truncated RKNN model: need {needed} bytes, have {available}")
            }
            Self::InvalidMagic(magic) => write!(f, "invalid RKNN magic: {magic:02x?}"),
            Self::UnsupportedVersion(version) => {
                write!(f, "unsupported RKNN container version {version:#x}")
            }
            Self::SizeOverflow => f.write_str("RKNN section sizes overflow address space"),
            Self::InvalidDeclaredSize { declared, computed } => write!(
                f,
                "RKNN declared size is {declared:#x}, but sections occupy {computed:#x} bytes"
            ),
            Self::InvalidConfigIdentifier(id) => {
                write!(f, "invalid RKNN FlatBuffer identifier: {id:02x?}")
            }
        }
    }
}

impl Error for ParseError {}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TaskError {
    SizeOverflow,
    SizeMismatch { expected: usize, actual: usize },
    NonzeroPadding,
}

impl fmt::Display for TaskError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SizeOverflow => f.write_str("RKNN task table size overflow"),
            Self::SizeMismatch { expected, actual } => {
                write!(f, "RKNN task table has {actual} bytes; expected {expected}")
            }
            Self::NonzeroPadding => f.write_str("RKNN task table has nonzero trailing padding"),
        }
    }
}

impl Error for TaskError {}

/// Adds the allocated register-command DMA base to every serialized task.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub fn relocate_task_regcmd_addresses(
    task_bytes: &mut [u8],
    count: u32,
    register_command_dma_base: u64,
) -> Result<(), TaskError> {
    let expected = (count as usize)
        .checked_mul(TASK_DESCRIPTOR_SIZE)
        .ok_or(TaskError::SizeOverflow)?;
    if task_bytes.len() < expected {
        return Err(TaskError::SizeMismatch {
            expected,
            actual: task_bytes.len(),
        });
    }
    if task_bytes[expected..].iter().any(|&b| b != 0) {
        return Err(TaskError::NonzeroPadding);
    }
    for task in task_bytes[..expected].chunks_exact_mut(TASK_DESCRIPTOR_SIZE) {
        let encoded = u64::from_le_bytes(task[32..40].try_into().expect("fixed task descriptor"));
        task[32..40].copy_from_slice(
            &encoded
                .wrapping_add(register_command_dma_base)
                .to_le_bytes(),
        );
    }
    Ok(())
}

impl<'a> Model<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self, ParseError> {
        require_len(bytes, SERIALIZED_HEADER_SIZE)?;

        let magic: [u8; 8] = bytes[..8].try_into().expect("fixed-size slice");
        if magic != *b"RKNN\0\0\0\0" {
            return Err(ParseError::InvalidMagic(magic));
        }

        let version = read_u64(bytes, 8);
        if version != RKNN_VERSION_1004 {
            return Err(ParseError::UnsupportedVersion(version));
        }

        let file_header = FileHeader {
            version,
            declared_size: read_u64(bytes, 16),
        };
        let model_header = ModelHeader {
            config_size: read_u32(bytes, 64),
            task_size: read_u32(bytes, 68),
            task_count: read_u32(bytes, 72),
            regcmd_size: read_u32(bytes, 76),
            internal_size: read_u32(bytes, 80),
            weight_size: read_u32(bytes, 84),
            misc_size: read_u32(bytes, 88),
        };

        let mut cursor = SERIALIZED_HEADER_SIZE;
        let tasks = take(bytes, &mut cursor, model_header.task_size)?;
        let regcmd = take(bytes, &mut cursor, model_header.regcmd_size)?;
        let misc = take(bytes, &mut cursor, model_header.misc_size)?;
        let weights = take(bytes, &mut cursor, model_header.weight_size)?;
        let config = take(bytes, &mut cursor, model_header.config_size)?;

        let computed_declared = cursor - FILE_HEADER_SIZE;
        if file_header.declared_size != computed_declared as u64 {
            return Err(ParseError::InvalidDeclaredSize {
                declared: file_header.declared_size,
                computed: computed_declared,
            });
        }
        if config.len() < 8 {
            return Err(ParseError::Truncated {
                needed: 8,
                available: config.len(),
            });
        }
        let identifier: [u8; 4] = config[4..8].try_into().expect("fixed-size slice");
        if identifier != *b"RKNN" {
            return Err(ParseError::InvalidConfigIdentifier(identifier));
        }

        Ok(Self {
            file_header,
            model_header,
            tasks,
            regcmd,
            misc,
            weights,
            config,
        })
    }

    pub fn metadata(&self) -> Result<ModelMetadata<'a>, MetadataError> {
        ModelMetadata::parse(self.config)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModelMetadata<'a> {
    pub schema_version: u32,
    pub target: Option<&'a str>,
    pub compiler: Option<&'a str>,
    pub platform: Option<&'a str>,
    pub subgraphs: Vec<SubgraphMetadata<'a>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SubgraphMetadata<'a> {
    pub tensors: Vec<TensorMetadata<'a>>,
    pub operators: Vec<OperatorMetadata<'a>>,
    pub input_indices: Vec<u32>,
    pub output_indices: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct OperatorMetadata<'a> {
    pub operator_type: Option<&'a str>,
    pub name: Option<&'a str>,
    pub output_indices: Vec<u32>,
    pub task_counts: Vec<u32>,
    pub task_flags: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TensorMetadata<'a> {
    pub name: &'a str,
    pub data_type: TensorDataType,
    pub format: TensorFormat,
    pub physical_shape: Vec<u32>,
    pub logical_shape: Vec<u32>,
    pub scales: Vec<f32>,
    pub zero_points: Vec<i32>,
    pub byte_size: u32,
    pub data_offset: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TensorDataType {
    BFloat16,
    Float32,
    Uint8,
    Int8,
    Uint16,
    Int16,
    Int32,
    Int64,
    Bool,
    Float16,
    Uint32,
    Int4,
    Unknown(u8),
}

impl From<u8> for TensorDataType {
    fn from(value: u8) -> Self {
        match value {
            0 => Self::BFloat16,
            1 => Self::Float32,
            2 => Self::Uint8,
            3 => Self::Int8,
            4 => Self::Uint16,
            5 => Self::Int16,
            6 => Self::Int32,
            7 => Self::Int64,
            9 => Self::Bool,
            10 => Self::Float16,
            12 => Self::Uint32,
            13 => Self::Int4,
            other => Self::Unknown(other),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TensorFormat {
    Undefined,
    Nhwc,
    Nchw,
    Nc1hwc2,
    PackedWeight,
    DeviceSpecific(u8),
}

impl From<u8> for TensorFormat {
    fn from(value: u8) -> Self {
        match value {
            0 => Self::Undefined,
            1 => Self::Nhwc,
            2 => Self::Nchw,
            64 => Self::Nc1hwc2,
            65 => Self::PackedWeight,
            other => Self::DeviceSpecific(other),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MetadataError {
    Malformed(&'static str),
    InvalidUtf8,
}

impl fmt::Display for MetadataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Malformed(reason) => write!(f, "malformed RKNN FlatBuffer: {reason}"),
            Self::InvalidUtf8 => f.write_str("RKNN FlatBuffer contains invalid UTF-8"),
        }
    }
}

impl Error for MetadataError {}

impl<'a> ModelMetadata<'a> {
    fn parse(config: &'a [u8]) -> Result<Self, MetadataError> {
        if config.get(4..8) != Some(b"RKNN") {
            return Err(MetadataError::Malformed("wrong file identifier"));
        }
        let root = Table::new(config, fb_u32(config, 0)? as usize)?;
        let mut subgraphs = Vec::new();
        for subgraph in root.table_vector(2)? {
            let subgraph = subgraph?;
            let mut tensors = Vec::new();
            for tensor in subgraph.table_vector(0)? {
                let tensor = tensor?;
                tensors.push(TensorMetadata {
                    name: tensor.string(5)?.unwrap_or(""),
                    data_type: tensor.scalar_u8(0, 0)?.into(),
                    format: tensor.scalar_u8(1, 0)?.into(),
                    physical_shape: tensor.u32_vector(3)?,
                    logical_shape: tensor.u32_vector(4)?,
                    scales: tensor.f32_vector(6)?,
                    zero_points: tensor.i32_vector(7)?,
                    byte_size: tensor.scalar_u32(8, 0)?,
                    data_offset: tensor.scalar_u32(9, 0)?,
                });
            }
            let mut operators = Vec::new();
            for operator in subgraph.table_vector(1)? {
                let operator = operator?;
                operators.push(OperatorMetadata {
                    operator_type: operator.string(1)?,
                    name: operator.string(2)?,
                    output_indices: operator.u32_vector(5)?,
                    task_counts: operator.u32_vector(9)?,
                    task_flags: operator.u32_vector(10)?,
                });
            }
            subgraphs.push(SubgraphMetadata {
                tensors,
                operators,
                input_indices: subgraph.u32_vector(2)?,
                output_indices: subgraph.u32_vector(3)?,
            });
        }

        Ok(Self {
            schema_version: root.scalar_u32(0, 0)?,
            target: root.string(1)?,
            compiler: root.string(5)?,
            platform: root.string(6)?,
            subgraphs,
        })
    }
}

#[derive(Clone, Copy)]
struct Table<'a> {
    bytes: &'a [u8],
    position: usize,
    vtable: usize,
    vtable_size: usize,
    object_size: usize,
}

impl<'a> Table<'a> {
    fn new(bytes: &'a [u8], position: usize) -> Result<Self, MetadataError> {
        let displacement = fb_i32(bytes, position)? as i64;
        let vtable = (position as i64)
            .checked_sub(displacement)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or(MetadataError::Malformed("invalid vtable offset"))?;
        let vtable_size = fb_u16(bytes, vtable)? as usize;
        let object_size = fb_u16(bytes, vtable + 2)? as usize;
        if vtable_size < 4 || vtable_size % 2 != 0 {
            return Err(MetadataError::Malformed("invalid vtable size"));
        }
        checked_range(bytes, vtable, vtable_size)?;
        checked_range(bytes, position, object_size)?;
        Ok(Self {
            bytes,
            position,
            vtable,
            vtable_size,
            object_size,
        })
    }

    fn field(&self, slot: usize, width: usize) -> Result<Option<usize>, MetadataError> {
        let entry = 4_usize
            .checked_add(
                slot.checked_mul(2)
                    .ok_or(MetadataError::Malformed("field index overflow"))?,
            )
            .ok_or(MetadataError::Malformed("field index overflow"))?;
        if entry + 2 > self.vtable_size {
            return Ok(None);
        }
        let offset = fb_u16(self.bytes, self.vtable + entry)? as usize;
        if offset == 0 {
            return Ok(None);
        }
        let end = offset
            .checked_add(width)
            .ok_or(MetadataError::Malformed("field offset overflow"))?;
        if end > self.object_size {
            return Err(MetadataError::Malformed("field lies outside table"));
        }
        Ok(Some(self.position + offset))
    }

    fn scalar_u8(&self, slot: usize, default: u8) -> Result<u8, MetadataError> {
        Ok(match self.field(slot, 1)? {
            Some(pos) => self.bytes[pos],
            None => default,
        })
    }

    fn scalar_u32(&self, slot: usize, default: u32) -> Result<u32, MetadataError> {
        match self.field(slot, 4)? {
            Some(pos) => fb_u32(self.bytes, pos),
            None => Ok(default),
        }
    }

    fn reference(&self, slot: usize) -> Result<Option<usize>, MetadataError> {
        let Some(pos) = self.field(slot, 4)? else {
            return Ok(None);
        };
        let rel = fb_u32(self.bytes, pos)? as usize;
        if rel == 0 {
            return Err(MetadataError::Malformed("null relative offset"));
        }
        let target = pos
            .checked_add(rel)
            .ok_or(MetadataError::Malformed("relative offset overflow"))?;
        checked_range(self.bytes, target, 4)?;
        Ok(Some(target))
    }

    fn string(&self, slot: usize) -> Result<Option<&'a str>, MetadataError> {
        let Some(pos) = self.reference(slot)? else {
            return Ok(None);
        };
        let len = fb_u32(self.bytes, pos)? as usize;
        let range = checked_range(self.bytes, pos + 4, len)?;
        std::str::from_utf8(&self.bytes[range])
            .map(Some)
            .map_err(|_| MetadataError::InvalidUtf8)
    }

    fn u32_vector(&self, slot: usize) -> Result<Vec<u32>, MetadataError> {
        self.fixed_vector(slot, fb_u32)
    }

    fn i32_vector(&self, slot: usize) -> Result<Vec<i32>, MetadataError> {
        self.fixed_vector(slot, fb_i32)
    }

    fn f32_vector(&self, slot: usize) -> Result<Vec<f32>, MetadataError> {
        self.fixed_vector(slot, fb_f32)
    }

    fn fixed_vector<T>(
        &self,
        slot: usize,
        decode: fn(&[u8], usize) -> Result<T, MetadataError>,
    ) -> Result<Vec<T>, MetadataError> {
        let Some(pos) = self.reference(slot)? else {
            return Ok(Vec::new());
        };
        let len = fb_u32(self.bytes, pos)? as usize;
        checked_range(
            self.bytes,
            pos + 4,
            len.checked_mul(4)
                .ok_or(MetadataError::Malformed("vector size overflow"))?,
        )?;
        (0..len)
            .map(|i| decode(self.bytes, pos + 4 + i * 4))
            .collect()
    }

    fn table_vector(&self, slot: usize) -> Result<TableVector<'a>, MetadataError> {
        let Some(pos) = self.reference(slot)? else {
            return Ok(TableVector {
                bytes: self.bytes,
                position: 0,
                length: 0,
                index: 0,
            });
        };
        let len = fb_u32(self.bytes, pos)? as usize;
        checked_range(
            self.bytes,
            pos + 4,
            len.checked_mul(4)
                .ok_or(MetadataError::Malformed("table vector size overflow"))?,
        )?;
        Ok(TableVector {
            bytes: self.bytes,
            position: pos + 4,
            length: len,
            index: 0,
        })
    }
}

struct TableVector<'a> {
    bytes: &'a [u8],
    position: usize,
    length: usize,
    index: usize,
}

impl<'a> Iterator for TableVector<'a> {
    type Item = Result<Table<'a>, MetadataError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.index == self.length {
            return None;
        }
        let pos = self.position + self.index * 4;
        self.index += 1;
        Some(
            fb_u32(self.bytes, pos)
                .and_then(|rel| {
                    pos.checked_add(rel as usize)
                        .ok_or(MetadataError::Malformed("table offset overflow"))
                })
                .and_then(|table| Table::new(self.bytes, table)),
        )
    }
}

fn checked_range(
    bytes: &[u8],
    start: usize,
    length: usize,
) -> Result<std::ops::Range<usize>, MetadataError> {
    let end = start
        .checked_add(length)
        .ok_or(MetadataError::Malformed("range overflow"))?;
    if end > bytes.len() {
        return Err(MetadataError::Malformed("offset outside buffer"));
    }
    Ok(start..end)
}

fn fb_u16(bytes: &[u8], offset: usize) -> Result<u16, MetadataError> {
    let range = checked_range(bytes, offset, 2)?;
    Ok(u16::from_le_bytes(bytes[range].try_into().expect("2 bytes")))
}

fn fb_u32(bytes: &[u8], offset: usize) -> Result<u32, MetadataError> {
    let range = checked_range(bytes, offset, 4)?;
    Ok(u32::from_le_bytes(bytes[range].try_into().expect("4 bytes")))
}

fn fb_i32(bytes: &[u8], offset: usize) -> Result<i32, MetadataError> {
    let range = checked_range(bytes, offset, 4)?;
    Ok(i32::from_le_bytes(bytes[range].try_into().expect("4 bytes")))
}

fn fb_f32(bytes: &[u8], offset: usize) -> Result<f32, MetadataError> {
    Ok(f32::from_bits(fb_u32(bytes, offset)?))
}

fn require_len(bytes: &[u8], needed: usize) -> Result<(), ParseError> {
    if bytes.len() < needed {
        Err(ParseError::Truncated {
            needed,
            available: bytes.len(),
        })
    } else {
        Ok(())
    }
}

fn take<'a>(bytes: &'a [u8], cursor: &mut usize, size: u32) -> Result<&'a [u8], ParseError> {
    let end = cursor
        .checked_add(size as usize)
        .ok_or(ParseError::SizeOverflow)?;
    require_len(bytes, end)?;
    let section = &bytes[*cursor..end];
    *cursor = end;
    Ok(section)
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("4 bytes"))
}

fn read_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().expect("8 bytes"))
}
