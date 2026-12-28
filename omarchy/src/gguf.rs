//! Zero-copy GGUF v2/v3 parser directly backed by memory-mapped files.
//!
//! Metadata entries store their byte offsets rather than eagerly materializing
//! huge tokenizer arrays (100k+ entries), keeping inspect/load instantaneous and
//! memory overhead near zero.

use crate::sys::Mmap;
use std::collections::HashMap;
use std::path::Path;

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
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
    IQ2XXS = 16,
    IQ2XS = 17,
    IQ3XXS = 18,
    IQ1S = 19,
    IQ4NL = 20,
    IQ3S = 21,
    IQ2S = 22,
    IQ4XS = 23,
    BF16 = 30,
    Q2_0 = 42,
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
            16 => Self::IQ2XXS,
            17 => Self::IQ2XS,
            18 => Self::IQ3XXS,
            19 => Self::IQ1S,
            20 => Self::IQ4NL,
            21 => Self::IQ3S,
            22 => Self::IQ2S,
            23 => Self::IQ4XS,
            30 => Self::BF16,
            42 => Self::Q2_0,
            _ => Self::Unknown,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::Q2_0 => "Q2_0",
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
            Self::IQ2XXS => "IQ2_XXS",
            Self::IQ2XS => "IQ2_XS",
            Self::IQ3XXS => "IQ3_XXS",
            Self::IQ1S => "IQ1_S",
            Self::IQ4NL => "IQ4_NL",
            Self::IQ3S => "IQ3_S",
            Self::IQ2S => "IQ2_S",
            Self::IQ4XS => "IQ4_XS",
            Self::Unknown => "UNKNOWN",
        }
    }

    /// Number of scalar elements per quantization block.
    #[inline]
    pub const fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0
            | Self::Q4_1
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q8_0
            | Self::Q8_1
            | Self::IQ4NL => 32,
            Self::Q2_0 => 64,
            Self::Q2K
            | Self::Q3K
            | Self::Q4K
            | Self::Q5K
            | Self::Q6K
            | Self::Q8K
            | Self::IQ1S
            | Self::IQ2XXS
            | Self::IQ2XS
            | Self::IQ3XXS
            | Self::IQ3S
            | Self::IQ2S
            | Self::IQ4XS => 256,
            Self::Unknown => 1,
        }
    }

    /// Byte size of one quantization block.
    #[inline]
    pub const fn type_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q2_0 => 18,
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q8_1 => 36,
            Self::IQ1S => 50,
            Self::IQ4NL => 18,
            Self::IQ2XXS => 66,
            Self::IQ2XS => 74,
            Self::IQ2S => 82,
            Self::IQ3XXS => 98,
            Self::IQ3S => 110,
            Self::IQ4XS => 136,
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Q8K => 292,
            Self::Unknown => 0,
        }
    }

    /// Compute total byte length for `n_elements` elements.
    #[inline]
    pub const fn row_bytes(self, n_elements: usize) -> usize {
        (n_elements / self.block_size()) * self.type_size()
    }

    /// Checked byte length for `n_elements` elements (prevents integer overflow on malformed headers).
    #[inline]
    pub const fn checked_row_bytes(self, n_elements: usize) -> Option<usize> {
        let bs = self.block_size();
        if bs == 0 || n_elements % bs != 0 {
            return None;
        }
        (n_elements / bs).checked_mul(self.type_size())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgufValueType {
    UInt8 = 0,
    Int8 = 1,
    UInt16 = 2,
    Int16 = 3,
    UInt32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    UInt64 = 10,
    Int64 = 11,
    Float64 = 12,
}

impl GgufValueType {
    fn from_u32(v: u32) -> Result<Self, String> {
        match v {
            0 => Ok(Self::UInt8),
            1 => Ok(Self::Int8),
            2 => Ok(Self::UInt16),
            3 => Ok(Self::Int16),
            4 => Ok(Self::UInt32),
            5 => Ok(Self::Int32),
            6 => Ok(Self::Float32),
            7 => Ok(Self::Bool),
            8 => Ok(Self::String),
            9 => Ok(Self::Array),
            10 => Ok(Self::UInt64),
            11 => Ok(Self::Int64),
            12 => Ok(Self::Float64),
            _ => Err(format!("unknown GGUF metadata value type {v}")),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MetaLoc {
    pub vtype: GgufValueType,
    pub offset: usize,
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: [usize; 4],
    pub n_dims: usize,
    pub ggml_type: GgmlType,
    pub shard_idx: usize,
    pub data_offset: usize,
    pub byte_len: usize,
}

impl TensorInfo {
    pub fn n_elements(&self) -> usize {
        let mut n = 1usize;
        for i in 0..self.n_dims {
            n *= self.dims[i];
        }
        n
    }
}

#[allow(dead_code)]
pub struct GgufFile {
    pub mmap: Mmap,
    pub extra_mmaps: Vec<Mmap>,
    pub version: u32,
    pub alignment: usize,
    pub tensor_data_offset: usize,
    pub metadata: HashMap<String, MetaLoc>,
    pub tensors: HashMap<String, TensorInfo>,
    pub tensor_order: Vec<String>,
    synthetic_bytes: u64,
    synthetic_params: u64,
    synthetic_quant: Option<&'static str>,
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    #[inline]
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self { data, pos }
    }

    #[inline]
    fn ensure(&self, n: usize) -> Result<(), String> {
        if self.pos.checked_add(n).is_some_and(|e| e <= self.data.len()) {
            Ok(())
        } else {
            Err(format!(
                "unexpected EOF at offset {} (needed {} bytes, len {})",
                self.pos,
                n,
                self.data.len()
            ))
        }
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8, String> {
        self.ensure(1)?;
        let v = self.data[self.pos];
        self.pos += 1;
        Ok(v)
    }

    #[inline]
    fn read_u16(&mut self) -> Result<u16, String> {
        self.ensure(2)?;
        let v = u16::from_le_bytes([self.data[self.pos], self.data[self.pos + 1]]);
        self.pos += 2;
        Ok(v)
    }

    #[inline]
    fn read_u32(&mut self) -> Result<u32, String> {
        self.ensure(4)?;
        let b = &self.data[self.pos..self.pos + 4];
        let v = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        self.pos += 4;
        Ok(v)
    }

    #[inline]
    fn read_i32(&mut self) -> Result<i32, String> {
        Ok(self.read_u32()? as i32)
    }

    #[inline]
    fn read_u64(&mut self) -> Result<u64, String> {
        self.ensure(8)?;
        let b = &self.data[self.pos..self.pos + 8];
        let v = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        self.pos += 8;
        Ok(v)
    }

    #[inline]
    fn read_f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.read_u32()?))
    }

    #[inline]
    fn read_f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_bits(self.read_u64()?))
    }

    #[inline]
    fn read_str(&mut self) -> Result<&'a str, String> {
        let len = self.read_u64()? as usize;
        self.ensure(len)?;
        let slice = &self.data[self.pos..self.pos + len];
        self.pos += len;
        std::str::from_utf8(slice).map_err(|_| format!("invalid UTF-8 string at {}", self.pos))
    }

    #[inline]
    fn read_bytes_lossy(&mut self) -> Result<&'a [u8], String> {
        let len = self.read_u64()? as usize;
        self.ensure(len)?;
        let slice = &self.data[self.pos..self.pos + len];
        self.pos += len;
        Ok(slice)
    }

    fn skip_value(&mut self, vtype: GgufValueType) -> Result<(), String> {
        match vtype {
            GgufValueType::UInt8 | GgufValueType::Int8 | GgufValueType::Bool => {
                self.ensure(1)?;
                self.pos += 1;
            }
            GgufValueType::UInt16 | GgufValueType::Int16 => {
                self.ensure(2)?;
                self.pos += 2;
            }
            GgufValueType::UInt32 | GgufValueType::Int32 | GgufValueType::Float32 => {
                self.ensure(4)?;
                self.pos += 4;
            }
            GgufValueType::UInt64 | GgufValueType::Int64 | GgufValueType::Float64 => {
                self.ensure(8)?;
                self.pos += 8;
            }
            GgufValueType::String => {
                let len = self.read_u64()? as usize;
                self.ensure(len)?;
                self.pos += len;
            }
            GgufValueType::Array => {
                let elem_type = GgufValueType::from_u32(self.read_u32()?)?;
                let count = self.read_u64()? as usize;
                match elem_type {
                    GgufValueType::UInt8 | GgufValueType::Int8 | GgufValueType::Bool => {
                        self.ensure(count)?;
                        self.pos += count;
                    }
                    GgufValueType::UInt16 | GgufValueType::Int16 => {
                        let bytes = count.checked_mul(2).ok_or("array overflow")?;
                        self.ensure(bytes)?;
                        self.pos += bytes;
                    }
                    GgufValueType::UInt32 | GgufValueType::Int32 | GgufValueType::Float32 => {
                        let bytes = count.checked_mul(4).ok_or("array overflow")?;
                        self.ensure(bytes)?;
                        self.pos += bytes;
                    }
                    GgufValueType::UInt64 | GgufValueType::Int64 | GgufValueType::Float64 => {
                        let bytes = count.checked_mul(8).ok_or("array overflow")?;
                        self.ensure(bytes)?;
                        self.pos += bytes;
                    }
                    _ => {
                        for _ in 0..count {
                            self.skip_value(elem_type)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

impl GgufFile {
    pub fn open<P: AsRef<Path>>(path: P, lock_memory: bool) -> Result<Self, String> {
        let path_ref = path.as_ref();
        // If this looks like a non-first split shard (`...-00002-of-00003.gguf`), resolve shard 1 first.
        let primary_path = resolve_primary_split_path(path_ref).unwrap_or_else(|| path_ref.to_path_buf());
        let mmap = Mmap::open(&primary_path, lock_memory).map_err(|e| format!("mmap failed: {e}"))?;
        let mut file = Self::from_mmap(mmap)?;

        let split_count = file.meta_u64("split.count").unwrap_or(1) as usize;
        if split_count > 1 {
            let shard_paths = split_shard_paths(&primary_path, split_count)?;
            for (s_idx, sp) in shard_paths.into_iter().enumerate().skip(1) {
                let extra = Mmap::open(&sp, lock_memory)
                    .map_err(|e| format!("failed to mmap shard {}: {e}", sp.display()))?;
                let shard_tensors = parse_shard_tensors(&extra, s_idx)?;
                for info in shard_tensors {
                    file.tensor_order.push(info.name.clone());
                    file.tensors.insert(info.name.clone(), info);
                }
                file.extra_mmaps.push(extra);
            }
        }

        // Auto-load sibling MTP sidecar GGUF (e.g. `mtp-Qwen4-35B-A3B-Q4_0.gguf`)
        // for missing `blk.{n_layer}` tensors AND/OR fast Q4_0 `mtp.output.weight` draft head.
        let arch = file.architecture().to_string();
        if matches!(arch.as_str(), "qwen4exp" | "qwen35moe")
            && std::env::var("NANOLLAMA_NO_MTP").is_err()
        {
            if let (Some(block_count), Some(dir)) = (
                file.meta_usize(&format!("{arch}.block_count")),
                primary_path.parent(),
            ) {
                let nextn = file
                    .meta_usize(&format!("{arch}.nextn_predict_layers"))
                    .unwrap_or(0);
                let n_layer = block_count.saturating_sub(nextn);
                let target_tensor = format!("blk.{n_layer}.nextn.eh_proj.weight");
                if let Ok(entries) = std::fs::read_dir(dir) {
                    let mut cands: Vec<std::path::PathBuf> = entries
                        .flatten()
                        .map(|e| e.path())
                        .filter(|p| {
                            p.is_file()
                                && p.file_name()
                                    .and_then(|s| s.to_str())
                                    .is_some_and(|n| {
                                        n.starts_with("mtp-") && n.ends_with(".gguf")
                                    })
                        })
                        .collect();
                    cands.sort();
                    let expected_embd = file.meta_usize(&format!("{arch}.embedding_length"));
                    let expected_experts = file.meta_usize(&format!("{arch}.expert_count"));
                    let expected_out_dims = file
                        .tensors
                        .get("output.weight")
                        .map(|t| (t.n_dims, [t.dims[0], t.dims[1]]));
                    let router_tensor = format!("blk.{n_layer}.ffn_gate_inp.weight");
                    for cand in cands {
                        if let Ok(extra) = Mmap::open(&cand, lock_memory) {
                            let s_idx = file.shard_count();
                            if let Ok(shard_tensors) = parse_shard_tensors(&extra, s_idx) {
                                let Some(eh) = shard_tensors.iter().find(|t| t.name == target_tensor) else {
                                    continue;
                                };
                                // Verify sidecar architecture dimensions match the loaded model
                                if let Some(embd) = expected_embd {
                                    if eh.n_dims < 2 || eh.dims[0] != 2 * embd || eh.dims[1] != embd {
                                        continue;
                                    }
                                }
                                if let (Some(n_exp), Some(embd)) = (expected_experts, expected_embd) {
                                    if let Some(rt) = shard_tensors.iter().find(|t| t.name == router_tensor) {
                                        if rt.n_dims < 2 || rt.dims[0] != embd || rt.dims[1] != n_exp {
                                            continue;
                                        }
                                    }
                                }
                                let mut added = false;
                                for mut info in shard_tensors {
                                    if info.name == "output.weight"
                                        && !file.tensors.contains_key("mtp.output.weight")
                                    {
                                        // Only register sidecar draft head if its vocab & embedding dims match
                                        let dims_ok = expected_out_dims.is_none_or(|(nd, d)| {
                                            info.n_dims == nd && info.dims[0] == d[0] && info.dims[1] == d[1]
                                        });
                                        if dims_ok {
                                            info.name = "mtp.output.weight".to_string();
                                            file.tensor_order.push(info.name.clone());
                                            file.tensors.insert(info.name.clone(), info);
                                            added = true;
                                        }
                                    } else if !file.tensors.contains_key(&info.name) {
                                        file.tensor_order.push(info.name.clone());
                                        file.tensors.insert(info.name.clone(), info);
                                        added = true;
                                    }
                                }
                                if added {
                                    file.extra_mmaps.push(extra);
                                }
                                break;
                            }
                        }
                    }
                }
            }
        }
        Ok(file)
    }

    pub fn from_mmap(mmap: Mmap) -> Result<Self, String> {
        let data: &[u8] = &mmap;
        if data.len() < 24 || &data[0..4] != GGUF_MAGIC {
            return Err("not a valid GGUF file (bad magic)".into());
        }
        let mut cur = Cursor::new(data, 4);
        let version = cur.read_u32()?;
        if version != 2 && version != 3 {
            return Err(format!("unsupported GGUF version {version} (expected 2 or 3)"));
        }

        let tensor_count = cur.read_u64()? as usize;
        let kv_count = cur.read_u64()? as usize;

        let mut metadata = HashMap::with_capacity(kv_count);
        for _ in 0..kv_count {
            let key = cur.read_str()?.to_string();
            let vtype = GgufValueType::from_u32(cur.read_u32()?)?;
            let offset = cur.pos;
            cur.skip_value(vtype)?;
            metadata.insert(key, MetaLoc { vtype, offset });
        }

        let mut alignment = 32usize;
        if let Some(loc) = metadata.get("general.alignment") {
            let mut c = Cursor::new(data, loc.offset);
            if let Ok(a) = read_as_u64(&mut c, loc.vtype) {
                if a > 0 {
                    alignment = a as usize;
                }
            }
        }

        let mut raw_tensors = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = cur.read_str()?.to_string();
            let n_dims = cur.read_u32()? as usize;
            if n_dims == 0 || n_dims > 4 {
                return Err(format!("invalid tensor n_dims {n_dims} for '{name}'"));
            }
            let mut dims = [1usize; 4];
            for d in dims.iter_mut().take(n_dims) {
                *d = cur.read_u64()? as usize;
            }
            let ggml_type = GgmlType::from_u32(cur.read_u32()?);
            let rel_offset = cur.read_u64()? as usize;
            raw_tensors.push((name, dims, n_dims, ggml_type, rel_offset));
        }

        let rem = cur.pos % alignment;
        let tensor_data_offset = if rem == 0 {
            cur.pos
        } else {
            cur.pos + (alignment - rem)
        };

        let mut tensors = HashMap::with_capacity(tensor_count);
        let mut tensor_order = Vec::with_capacity(tensor_count);
        for (name, dims, n_dims, ggml_type, rel_offset) in raw_tensors {
            let abs_offset = tensor_data_offset
                .checked_add(rel_offset)
                .ok_or("tensor offset overflow")?;
            let n_elems: usize = dims[..n_dims]
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| format!("tensor '{name}' element count overflow"))?;
            let byte_len = if ggml_type != GgmlType::Unknown {
                ggml_type
                    .checked_row_bytes(n_elems)
                    .ok_or_else(|| format!("tensor '{name}' byte length overflow"))?
            } else {
                0
            };
            if abs_offset.checked_add(byte_len).is_none_or(|e| e > data.len()) {
                return Err(format!(
                    "tensor '{name}' exceeds file bounds (offset {abs_offset} + {byte_len} > {})",
                    data.len()
                ));
            }
            tensor_order.push(name.clone());
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dims,
                    n_dims,
                    ggml_type,
                    shard_idx: 0,
                    data_offset: abs_offset,
                    byte_len,
                },
            );
        }

        Ok(Self {
            mmap,
            extra_mmaps: Vec::new(),
            version,
            alignment,
            tensor_data_offset,
            metadata,
            tensors,
            tensor_order,
            synthetic_bytes: 0,
            synthetic_params: 0,
            synthetic_quant: None,
        })
    }

    /// Lightweight metadata summary placeholder for non-GGUF safetensors models (e.g. NemoChonk).
    pub fn empty_summary(total_bytes: u64, total_params: u64, quant: &'static str) -> Self {
        Self {
            mmap: Mmap::empty(),
            extra_mmaps: Vec::new(),
            version: 0,
            alignment: 32,
            tensor_data_offset: 0,
            metadata: HashMap::new(),
            tensors: HashMap::new(),
            tensor_order: Vec::new(),
            synthetic_bytes: total_bytes,
            synthetic_params: total_params,
            synthetic_quant: Some(quant),
        }
    }

    #[inline]
    pub fn shard_count(&self) -> usize {
        1 + self.extra_mmaps.len()
    }

    #[inline]
    pub fn shard_mmap(&self, shard_idx: usize) -> &Mmap {
        if shard_idx == 0 {
            &self.mmap
        } else {
            &self.extra_mmaps[shard_idx - 1]
        }
    }

    #[inline]
    pub fn shard_data(&self, shard_idx: usize) -> &[u8] {
        self.shard_mmap(shard_idx)
    }

    #[inline]
    pub fn total_bytes(&self) -> u64 {
        if self.synthetic_bytes > 0 {
            return self.synthetic_bytes;
        }
        let mut tot = self.mmap.len() as u64;
        for m in &self.extra_mmaps {
            tot += m.len() as u64;
        }
        tot
    }

    /// Zero-copy slice directly into the mmapped tensor data (works across multi-shard GGUFs).
    #[inline]
    pub fn tensor_bytes(&self, info: &TensorInfo) -> &[u8] {
        let data = self.shard_data(info.shard_idx);
        &data[info.data_offset..info.data_offset + info.byte_len]
    }

    pub fn get_tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    pub fn meta_str(&self, key: &str) -> Option<&str> {
        let loc = self.metadata.get(key)?;
        if loc.vtype != GgufValueType::String {
            return None;
        }
        let mut c = Cursor::new(&self.mmap, loc.offset);
        c.read_str().ok()
    }

    pub fn meta_u64(&self, key: &str) -> Option<u64> {
        let loc = self.metadata.get(key)?;
        let mut c = Cursor::new(&self.mmap, loc.offset);
        read_as_u64(&mut c, loc.vtype).ok()
    }

    pub fn meta_usize(&self, key: &str) -> Option<usize> {
        if let Some(v) = self.meta_u64(key) {
            return Some(v as usize);
        }
        // Some architectures (e.g., inkling2_loop) store per-layer scalars as arrays.
        self.meta_i32_array(key)
            .and_then(|arr| arr.first().copied())
            .filter(|&v| v >= 0)
            .map(|v| v as usize)
    }

    pub fn meta_bool_array(&self, key: &str) -> Option<Vec<bool>> {
        let loc = self.metadata.get(key)?;
        if loc.vtype != GgufValueType::Array {
            return None;
        }
        let mut c = Cursor::new(&self.mmap, loc.offset);
        let etype = GgufValueType::from_u32(c.read_u32().ok()?).ok()?;
        let count = c.read_u64().ok()? as usize;
        let mut out = Vec::with_capacity(count);
        match etype {
            GgufValueType::Bool | GgufValueType::UInt8 | GgufValueType::Int8 => {
                for _ in 0..count {
                    out.push(c.read_u8().ok()? != 0);
                }
            }
            GgufValueType::Int32 | GgufValueType::UInt32 => {
                for _ in 0..count {
                    out.push(c.read_i32().ok()? != 0);
                }
            }
            _ => return None,
        }
        Some(out)
    }

    pub fn meta_f32(&self, key: &str) -> Option<f32> {
        let loc = self.metadata.get(key)?;
        let mut c = Cursor::new(&self.mmap, loc.offset);
        match loc.vtype {
            GgufValueType::Float32 => c.read_f32().ok(),
            GgufValueType::Float64 => c.read_f64().ok().map(|v| v as f32),
            _ => read_as_u64(&mut c, loc.vtype).ok().map(|v| v as f32),
        }
    }

    pub fn meta_bool(&self, key: &str) -> Option<bool> {
        let loc = self.metadata.get(key)?;
        if loc.vtype != GgufValueType::Bool {
            return None;
        }
        let mut c = Cursor::new(&self.mmap, loc.offset);
        c.read_u8().ok().map(|b| b != 0)
    }

    /// Stream string array metadata directly from mmap (used for tokenizer vocab/merges).
    pub fn meta_string_array(&self, key: &str) -> Option<Vec<String>> {
        let loc = self.metadata.get(key)?;
        if loc.vtype != GgufValueType::Array {
            return None;
        }
        let mut c = Cursor::new(&self.mmap, loc.offset);
        let etype = GgufValueType::from_u32(c.read_u32().ok()?).ok()?;
        if etype != GgufValueType::String {
            return None;
        }
        let count = c.read_u64().ok()? as usize;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let bytes = c.read_bytes_lossy().ok()?;
            match std::str::from_utf8(bytes) {
                Ok(s) => out.push(s.to_string()),
                Err(_) => out.push(String::from_utf8_lossy(bytes).into_owned()),
            }
        }
        Some(out)
    }

    pub fn meta_f32_array(&self, key: &str) -> Option<Vec<f32>> {
        let loc = self.metadata.get(key)?;
        if loc.vtype != GgufValueType::Array {
            return None;
        }
        let mut c = Cursor::new(&self.mmap, loc.offset);
        let etype = GgufValueType::from_u32(c.read_u32().ok()?).ok()?;
        if etype != GgufValueType::Float32 {
            return None;
        }
        let count = c.read_u64().ok()? as usize;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(c.read_f32().ok()?);
        }
        Some(out)
    }

    pub fn meta_i32_array(&self, key: &str) -> Option<Vec<i32>> {
        let loc = self.metadata.get(key)?;
        if loc.vtype != GgufValueType::Array {
            return None;
        }
        let mut c = Cursor::new(&self.mmap, loc.offset);
        let etype = GgufValueType::from_u32(c.read_u32().ok()?).ok()?;
        let count = c.read_u64().ok()? as usize;
        let mut out = Vec::with_capacity(count);
        match etype {
            GgufValueType::Int32 | GgufValueType::UInt32 => {
                for _ in 0..count {
                    out.push(c.read_i32().ok()?);
                }
            }
            GgufValueType::Int8 | GgufValueType::UInt8 => {
                for _ in 0..count {
                    out.push(c.read_u8().ok()? as i8 as i32);
                }
            }
            _ => return None,
        }
        Some(out)
    }

    pub fn meta_u64_array(&self, key: &str) -> Option<Vec<u64>> {
        let loc = self.metadata.get(key)?;
        if loc.vtype != GgufValueType::Array {
            return None;
        }
        let mut c = Cursor::new(&self.mmap, loc.offset);
        let etype = GgufValueType::from_u32(c.read_u32().ok()?).ok()?;
        let count = c.read_u64().ok()? as usize;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(read_as_u64(&mut c, etype).ok()?);
        }
        Some(out)
    }

    pub fn architecture(&self) -> &str {
        self.meta_str("general.architecture").unwrap_or("llama")
    }

    pub fn total_params(&self) -> u64 {
        if self.synthetic_params > 0 {
            return self.synthetic_params;
        }
        self.tensors
            .values()
            .map(|t| t.n_elements() as u64)
            .sum()
    }

    pub fn dominant_quant(&self) -> &'static str {
        if let Some(q) = self.synthetic_quant {
            return q;
        }
        let mut counts: HashMap<u32, usize> = HashMap::new();
        for t in self.tensors.values() {
            if t.n_dims >= 2 {
                *counts.entry(t.ggml_type as u32).or_insert(0) += t.n_elements();
            }
        }
        counts
            .into_iter()
            .max_by_key(|(_, n)| *n)
            .map(|(ty, _)| GgmlType::from_u32(ty).name())
            .unwrap_or("UNKNOWN")
    }
}

fn read_as_u64(c: &mut Cursor<'_>, vtype: GgufValueType) -> Result<u64, String> {
    match vtype {
        GgufValueType::UInt8 => Ok(c.read_u8()? as u64),
        GgufValueType::Int8 => Ok(c.read_u8()? as i8 as u64),
        GgufValueType::UInt16 => Ok(c.read_u16()? as u64),
        GgufValueType::Int16 => Ok(c.read_u16()? as i16 as u64),
        GgufValueType::UInt32 => Ok(c.read_u32()? as u64),
        GgufValueType::Int32 => Ok(c.read_i32()? as u64),
        GgufValueType::UInt64 => c.read_u64(),
        GgufValueType::Int64 => c.read_u64(),
        _ => Err("metadata value is not an integer".into()),
    }
}

/// Detect split GGUF filename suffix `-XXXXX-of-YYYYY.gguf` and return `(prefix, width, total)`.
fn parse_split_suffix(fname: &str) -> Option<(&str, usize, usize)> {
    let stem = fname.strip_suffix(".gguf")?;
    let (before_of, total_s) = stem.rsplit_once("-of-")?;
    if total_s.is_empty() || !total_s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let (prefix, idx_s) = before_of.rsplit_once('-')?;
    if idx_s.is_empty() || !idx_s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let total: usize = total_s.parse().ok()?;
    if total < 2 {
        return None;
    }
    Some((prefix, idx_s.len().max(total_s.len()), total))
}

fn resolve_primary_split_path(path: &Path) -> Option<std::path::PathBuf> {
    let fname = path.file_name()?.to_str()?;
    let (prefix, width, total) = parse_split_suffix(fname)?;
    let shard1 = format!("{prefix}-{:0width$}-of-{:0width$}.gguf", 1, total);
    let cand = path.with_file_name(shard1);
    if cand.is_file() {
        Some(cand)
    } else {
        None
    }
}

fn split_shard_paths(primary: &Path, split_count: usize) -> Result<Vec<std::path::PathBuf>, String> {
    let fname = primary
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or("invalid split GGUF filename")?;
    let (prefix, width, total) = parse_split_suffix(fname).ok_or_else(|| {
        format!("multi-shard GGUF '{fname}' (split.count={split_count}) does not follow '-00001-of-NNNNN.gguf' naming")
    })?;
    if total != split_count {
        return Err(format!(
            "split GGUF filename total {total} disagrees with metadata split.count={split_count}"
        ));
    }
    let mut out = Vec::with_capacity(split_count);
    for idx in 1..=split_count {
        let name = format!("{prefix}-{idx:0width$}-of-{split_count:0width$}.gguf");
        let p = primary.with_file_name(name);
        if !p.is_file() {
            return Err(format!("missing GGUF split shard: {}", p.display()));
        }
        out.push(p);
    }
    Ok(out)
}

fn parse_shard_tensors(data: &[u8], shard_idx: usize) -> Result<Vec<TensorInfo>, String> {
    if data.len() < 24 || &data[0..4] != GGUF_MAGIC {
        return Err(format!("shard {shard_idx}: not a valid GGUF file"));
    }
    let mut cur = Cursor::new(data, 4);
    let version = cur.read_u32()?;
    if version != 2 && version != 3 {
        return Err(format!("shard {shard_idx}: unsupported GGUF version {version}"));
    }
    let tensor_count = cur.read_u64()? as usize;
    let kv_count = cur.read_u64()? as usize;
    let mut alignment = 32usize;
    for _ in 0..kv_count {
        let key = cur.read_str()?;
        let vtype = GgufValueType::from_u32(cur.read_u32()?)?;
        let offset = cur.pos;
        cur.skip_value(vtype)?;
        if key == "general.alignment" {
            let mut c = Cursor::new(data, offset);
            if let Ok(a) = read_as_u64(&mut c, vtype) {
                if a > 0 {
                    alignment = a as usize;
                }
            }
        }
    }
    let mut raw = Vec::with_capacity(tensor_count);
    for _ in 0..tensor_count {
        let name = cur.read_str()?.to_string();
        let n_dims = cur.read_u32()? as usize;
        if n_dims == 0 || n_dims > 4 {
            return Err(format!("shard {shard_idx}: invalid n_dims {n_dims} for '{name}'"));
        }
        let mut dims = [1usize; 4];
        for d in dims.iter_mut().take(n_dims) {
            *d = cur.read_u64()? as usize;
        }
        let ggml_type = GgmlType::from_u32(cur.read_u32()?);
        let rel_offset = cur.read_u64()? as usize;
        raw.push((name, dims, n_dims, ggml_type, rel_offset));
    }
    let rem = cur.pos % alignment;
    let base_off = if rem == 0 { cur.pos } else { cur.pos + (alignment - rem) };
    let mut out = Vec::with_capacity(tensor_count);
    for (name, dims, n_dims, ggml_type, rel_offset) in raw {
        let abs_offset = base_off.checked_add(rel_offset).ok_or("tensor offset overflow")?;
        let n_elems: usize = dims[..n_dims]
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| format!("shard {shard_idx}: tensor '{name}' element count overflow"))?;
        let byte_len = if ggml_type != GgmlType::Unknown {
            ggml_type
                .checked_row_bytes(n_elems)
                .ok_or_else(|| format!("shard {shard_idx}: tensor '{name}' byte length overflow"))?
        } else {
            0
        };
        if abs_offset.checked_add(byte_len).is_none_or(|e| e > data.len()) {
            return Err(format!(
                "shard {shard_idx}: tensor '{name}' exceeds bounds ({abs_offset} + {byte_len} > {})",
                data.len()
            ));
        }
        out.push(TensorInfo {
            name,
            dims,
            n_dims,
            ggml_type,
            shard_idx,
            data_offset: abs_offset,
            byte_len,
        });
    }
    Ok(out)
}
