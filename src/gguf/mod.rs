//! Independent native Rust GGUF (v2/v3) file parser and zero-copy tensor registry.

use std::collections::HashMap;
use std::fmt;
use std::path::Path;

use crate::memory::MappedFile;

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
pub const DEFAULT_ALIGNMENT: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    Unknown = 255,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            _ => Self::Unknown,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q8_1 => "Q8_1",
            Self::Q2K => "Q2_K",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Q8K => "Q8_K",
            Self::Unknown => "UNKNOWN",
        }
    }

    /// Block element count and byte size for supported tensor types.
    pub fn block_layout(&self) -> Option<(usize, usize)> {
        match self {
            Self::F32 => Some((1, 4)),
            Self::F16 => Some((1, 2)),
            Self::Q4_0 => Some((32, 18)),
            Self::Q4_1 => Some((32, 20)),
            Self::Q5_0 => Some((32, 22)),
            Self::Q5_1 => Some((32, 24)),
            Self::Q8_0 => Some((32, 34)),
            Self::Q8_1 => Some((32, 36)),
            Self::Q2K => Some((256, 84)),
            Self::Q3K => Some((256, 110)),
            Self::Q4K => Some((256, 144)),
            Self::Q5K => Some((256, 176)),
            Self::Q6K => Some((256, 210)),
            Self::Q8K => Some((256, 292)),
            Self::Unknown => None,
        }
    }

    pub fn is_supported(&self) -> bool {
        matches!(self, Self::F32 | Self::Q4K | Self::Q6K)
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub enum MetadataValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Array(Vec<MetadataValue>),
}

impl MetadataValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u32(&self) -> Option<u32> {
        match self {
            Self::U32(v) => Some(*v),
            Self::I32(v) if *v >= 0 => Some(*v as u32),
            Self::U64(v) => u32::try_from(*v).ok(),
            Self::I64(v) if *v >= 0 => u32::try_from(*v).ok(),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        match self {
            Self::U32(v) => Some(*v as usize),
            Self::I32(v) if *v >= 0 => Some(*v as usize),
            Self::U64(v) => usize::try_from(*v).ok(),
            Self::I64(v) if *v >= 0 => usize::try_from(*v).ok(),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::F32(v) => Some(*v),
            Self::F64(v) => Some(*v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[MetadataValue]> {
        match self {
            Self::Array(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<usize>,
    pub ggml_type: GgmlType,
    pub offset: usize,
    pub byte_len: usize,
}

impl TensorInfo {
    #[allow(dead_code)]
    pub fn num_elements(&self) -> usize {
        self.dims.iter().copied().product::<usize>()
    }
}

#[derive(Debug)]
pub enum GgufError {
    Io(std::io::Error),
    InvalidMagic,
    UnsupportedVersion(u32),
    UnexpectedEof,
    InvalidUtf8,
    InvalidValueType(u32),
    InvalidTensorType(String, u32),
    OutOfBounds(String),
    MissingMetadata(String),
    MissingTensor(String),
}

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {}", e),
            Self::InvalidMagic => write!(f, "Invalid GGUF magic header (expected 'GGUF')"),
            Self::UnsupportedVersion(v) => write!(f, "Unsupported GGUF version: {}", v),
            Self::UnexpectedEof => write!(f, "Unexpected end of GGUF file (file may be truncated or corrupted)"),
            Self::InvalidUtf8 => write!(f, "Invalid UTF-8 string in GGUF metadata"),
            Self::InvalidValueType(t) => write!(f, "Invalid GGUF metadata value type: {}", t),
            Self::InvalidTensorType(name, t) => write!(f, "Unsupported tensor type {} on tensor '{}'", t, name),
            Self::OutOfBounds(name) => write!(f, "Tensor '{}' data exceeds file boundaries", name),
            Self::MissingMetadata(k) => write!(f, "Missing required metadata key: '{}'", k),
            Self::MissingTensor(t) => write!(f, "Missing required tensor: '{}'", t),
        }
    }
}

impl From<std::io::Error> for GgufError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], GgufError> {
        let end = self.pos.checked_add(n).ok_or(GgufError::UnexpectedEof)?;
        if end > self.data.len() {
            return Err(GgufError::UnexpectedEof);
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, GgufError> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_i8(&mut self) -> Result<i8, GgufError> {
        Ok(self.read_u8()? as i8)
    }

    fn read_u16(&mut self) -> Result<u16, GgufError> {
        Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }

    fn read_i16(&mut self) -> Result<i16, GgufError> {
        Ok(i16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }

    fn read_u32(&mut self) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }

    fn read_i32(&mut self) -> Result<i32, GgufError> {
        Ok(i32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }

    fn read_i64(&mut self) -> Result<i64, GgufError> {
        Ok(i64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }

    fn read_f32(&mut self) -> Result<f32, GgufError> {
        Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }

    fn read_f64(&mut self) -> Result<f64, GgufError> {
        Ok(f64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }

    fn read_string(&mut self) -> Result<String, GgufError> {
        let len = usize::try_from(self.read_u64()?).map_err(|_| GgufError::UnexpectedEof)?;
        let bytes = self.read_bytes(len)?;
        std::str::from_utf8(bytes)
            .map(|s| s.to_string())
            .map_err(|_| GgufError::InvalidUtf8)
    }

    fn read_value(&mut self, vtype: u32) -> Result<MetadataValue, GgufError> {
        match vtype {
            0 => Ok(MetadataValue::U8(self.read_u8()?)),
            1 => Ok(MetadataValue::I8(self.read_i8()?)),
            2 => Ok(MetadataValue::U16(self.read_u16()?)),
            3 => Ok(MetadataValue::I16(self.read_i16()?)),
            4 => Ok(MetadataValue::U32(self.read_u32()?)),
            5 => Ok(MetadataValue::I32(self.read_i32()?)),
            6 => Ok(MetadataValue::F32(self.read_f32()?)),
            7 => Ok(MetadataValue::Bool(self.read_u8()? != 0)),
            8 => Ok(MetadataValue::String(self.read_string()?)),
            9 => {
                let elem_type = self.read_u32()?;
                let count = usize::try_from(self.read_u64()?).map_err(|_| GgufError::UnexpectedEof)?;
                let mut items = Vec::with_capacity(count.min(65536));
                for _ in 0..count {
                    items.push(self.read_value(elem_type)?);
                }
                Ok(MetadataValue::Array(items))
            }
            10 => Ok(MetadataValue::U64(self.read_u64()?)),
            11 => Ok(MetadataValue::I64(self.read_i64()?)),
            12 => Ok(MetadataValue::F64(self.read_f64()?)),
            other => Err(GgufError::InvalidValueType(other)),
        }
    }
}

#[allow(dead_code)]
pub struct GgufFile {
    mmap: MappedFile,
    pub version: u32,
    pub alignment: usize,
    pub data_offset: usize,
    pub metadata: HashMap<String, MetadataValue>,
    pub tensors: HashMap<String, TensorInfo>,
    pub tensor_order: Vec<String>,
}

impl GgufFile {
    pub fn open(path: &Path) -> Result<Self, GgufError> {
        let mmap = MappedFile::open(path)?;
        // Load entire model into physical RAM upfront to prevent inference page faults
        mmap.prefault_all();
        let data = mmap.as_slice();
        let mut cursor = Cursor::new(data);

        let magic = cursor.read_bytes(4)?;
        if magic != GGUF_MAGIC {
            return Err(GgufError::InvalidMagic);
        }

        let version = cursor.read_u32()?;
        if version != 2 && version != 3 {
            return Err(GgufError::UnsupportedVersion(version));
        }

        let tensor_count = usize::try_from(cursor.read_u64()?).map_err(|_| GgufError::UnexpectedEof)?;
        let kv_count = usize::try_from(cursor.read_u64()?).map_err(|_| GgufError::UnexpectedEof)?;

        let mut metadata = HashMap::with_capacity(kv_count);
        for _ in 0..kv_count {
            let key = cursor.read_string()?;
            let vtype = cursor.read_u32()?;
            let val = cursor.read_value(vtype)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_usize())
            .filter(|&a| a > 0 && a.is_power_of_two())
            .unwrap_or(DEFAULT_ALIGNMENT);

        let mut tensors = HashMap::with_capacity(tensor_count);
        let mut tensor_order = Vec::with_capacity(tensor_count);
        let mut raw_infos: Vec<(String, Vec<usize>, GgmlType, usize)> = Vec::with_capacity(tensor_count);

        for _ in 0..tensor_count {
            let name = cursor.read_string()?;
            let n_dims = cursor.read_u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                let d = usize::try_from(cursor.read_u64()?).map_err(|_| GgufError::UnexpectedEof)?;
                dims.push(d);
            }
            let type_id = cursor.read_u32()?;
            let ggml_type = GgmlType::from_u32(type_id);
            let offset = usize::try_from(cursor.read_u64()?).map_err(|_| GgufError::UnexpectedEof)?;
            if ggml_type == GgmlType::Unknown {
                return Err(GgufError::InvalidTensorType(name, type_id));
            }
            raw_infos.push((name, dims, ggml_type, offset));
        }

        let data_offset = align_up(cursor.pos, alignment);
        if data_offset > data.len() {
            return Err(GgufError::UnexpectedEof);
        }

        for (name, dims, ggml_type, rel_offset) in raw_infos {
            let (block_elems, block_bytes) = ggml_type
                .block_layout()
                .ok_or_else(|| GgufError::InvalidTensorType(name.clone(), ggml_type as u32))?;
            let n_elems: usize = dims.iter().copied().product();
            let byte_len = (n_elems / block_elems) * block_bytes;
            let abs_offset = data_offset
                .checked_add(rel_offset)
                .ok_or_else(|| GgufError::OutOfBounds(name.clone()))?;
            let end = abs_offset
                .checked_add(byte_len)
                .ok_or_else(|| GgufError::OutOfBounds(name.clone()))?;
            if end > data.len() {
                return Err(GgufError::OutOfBounds(name.clone()));
            }
            tensor_order.push(name.clone());
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dims,
                    ggml_type,
                    offset: abs_offset,
                    byte_len,
                },
            );
        }

        Ok(Self {
            mmap,
            version,
            alignment,
            data_offset,
            metadata,
            tensors,
            tensor_order,
        })
    }

    #[inline]
    pub fn file_size(&self) -> usize {
        self.mmap.len()
    }

    pub fn get_meta(&self, key: &str) -> Option<&MetadataValue> {
        self.metadata.get(key)
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(|v| v.as_str())
    }

    pub fn get_usize(&self, key: &str) -> Option<usize> {
        self.metadata.get(key).and_then(|v| v.as_usize())
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(|v| v.as_f32())
    }

    pub fn tensor_info(&self, name: &str) -> Result<&TensorInfo, GgufError> {
        self.tensors
            .get(name)
            .ok_or_else(|| GgufError::MissingTensor(name.to_string()))
    }

    /// Zero-copy read-only byte slice of a tensor inside the memory-mapped GGUF file.
    #[inline]
    pub fn tensor_bytes(&self, info: &TensorInfo) -> &[u8] {
        &self.mmap.as_slice()[info.offset..info.offset + info.byte_len]
    }

    /// Raw mapped file bytes (used for one-shot upload to GPU VRAM).
    #[inline]
    pub fn raw_bytes(&self) -> &[u8] {
        self.mmap.as_slice()
    }

    pub fn architecture(&self) -> &str {
        self.get_str("general.architecture").unwrap_or("unknown")
    }

    pub fn model_name(&self) -> &str {
        self.get_str("general.name").unwrap_or("Unnamed Model")
    }
}

#[inline]
fn align_up(pos: usize, align: usize) -> usize {
    (pos + align - 1) & !(align - 1)
}
