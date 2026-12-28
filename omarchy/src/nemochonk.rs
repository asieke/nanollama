//! Native zero-dependency Mistral 5 NemoChonk (`NemoChonk-Nano-95B-A7B-Preview`)
//! multi-shard safetensors loader, architecture parser, MXFP4/BF16 decoders, and
//! exact FP32 CPU reference engine.
//!
//! Architecture summary (`mistral/Mistral5-NemoChonk-Preview`):
//! - 3-stream wide residual (`num_residuals = 3`, `max_forget = 0.1`):
//!   - init: `streams = repeat(embed(tok), 3)`
//!   - write: `s = s * (1 - max_forget * sigmoid(-ret_logit)) + upd * (2 * sigmoid(write_logit))`
//!   - read:  `RMSNorm(sum_s sigmoid(read_logit[s]) * stream[s], eps = 1e-5)`
//! - 40 decoder blocks (`72` sublayers: `32` GDP + `8` DSA; `4` dense FFN + `28` shortcut MoE + `8` none)
//! - Gated DeltaProduct (GDP): 24 QK/V heads (`d_k = 128`, `d_v = 64`), width-4 causal conv1d + SiLU,
//!   softplus decay (`-exp(A_log) * softplus(decay + dt_bias)`), 3-step Householder delta rule
//!   (L2 norm `eps = 1e-6`, `q_scale = d_k^-0.5`, decay on step 0 only, readout after step 2),
//!   `RMSNormGated(norm_before_gate = false, group_size = 64, activation = silu)`.
//! - DSA Sparse NoPE MQA: 16 Q heads, 1 KV head (`head_dim = 256`, NoPE, `scale = 1/16`),
//!   4-head 128-dim Lightning Indexer (`LayerNorm(1e-6)`, `sum_h w_h * relu(q_h . k_j)`, top-2048).
//! - Clamped Squared-ReLU FFN & Shortcut Latent MoE: `relu(16 * tanh(x / 16))^2`,
//!   512 MXFP4 (E2M1 + UE8M0) routed experts (`latent = 768`, `hidden = 4096`), top-10
//!   `sigmoid + router_biases` (`bias_space = score`, `routed_scale = 3.16`), plus BF16 shared expert.

use crate::json::JsonValue;
use crate::model::{Activation, KvQuant, ModelConfig, RopeStyle};
use crate::pool::ThreadPool;
use crate::sys::Mmap;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Standard IEEE/OCP MXFP4 E2M1 lookup table (sign in bit 3, even element in low nibble).
pub const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

#[inline(always)]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline(always)]
#[allow(dead_code)]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding = 0x7FFFu32 + lsb;
    (bits.wrapping_add(rounding) >> 16) as u16
}

#[inline(always)]
pub fn e8m0_to_f32(u: u8) -> f32 {
    if u == 0 {
        f32::from_bits(0x0040_0000) // 2^-127 (PyTorch float8_e8m0fnu)
    } else if u == 255 {
        f32::NAN
    } else {
        f32::from_bits((u as u32) << 23)
    }
}

#[inline(always)]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline(always)]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline(always)]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[inline(always)]
pub fn clamped_relu2(x: f32, clamp_scale: f32) -> f32 {
    let y = (clamp_scale * (x / clamp_scale).tanh()).max(0.0);
    y * y
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StDtype {
    F32,
    F16,
    BF16,
    U8,
    I8,
    F8E4M3,
}

impl StDtype {
    #[allow(dead_code)]
    pub fn elem_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::U8 | Self::I8 | Self::F8E4M3 => 1,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct StTensorRef {
    pub shard: u16,
    pub dtype: StDtype,
    /// Absolute byte offset within the shard's `Mmap` (includes 8 + header_len).
    pub offset: usize,
    pub nbytes: usize,
    pub shape: [usize; 4],
    pub ndim: u8,
}

impl StTensorRef {
    #[inline]
    pub fn numel(&self) -> usize {
        let mut n = 1usize;
        for i in 0..self.ndim as usize {
            n *= self.shape[i];
        }
        n
    }
}

/// Zero-copy multi-shard safetensors backing store.
#[allow(dead_code)]
pub struct SafetensorsStore {
    pub dir: PathBuf,
    pub shard_paths: Vec<PathBuf>,
    pub shards: Vec<Mmap>,
    pub tensors: HashMap<String, StTensorRef>,
    pub total_bytes: u64,
    pub total_params: u64,
}

impl SafetensorsStore {
    pub fn open_dir(dir: &Path, lock_memory: bool) -> Result<Self, String> {
        // Discover shards: prefer consolidated.safetensors.index.json if present, else *.safetensors.
        let mut shard_names: Vec<String> = Vec::new();
        let index_path = dir.join("consolidated.safetensors.index.json");
        if index_path.is_file() {
            let idx_bytes = std::fs::read(&index_path)
                .map_err(|e| format!("failed to read {}: {e}", index_path.display()))?;
            let mut seen = std::collections::HashSet::new();
            scan_index_shard_names(&idx_bytes, &mut seen, &mut shard_names);
        }
        if shard_names.is_empty() {
            let rd = std::fs::read_dir(dir)
                .map_err(|e| format!("failed to read directory {}: {e}", dir.display()))?;
            for ent in rd.flatten() {
                let p = ent.path();
                if p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
                {
                    if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                        shard_names.push(name.to_string());
                    }
                }
            }
        }
        shard_names.sort();
        shard_names.dedup();
        if shard_names.is_empty() {
            return Err(format!("no .safetensors shards found in {}", dir.display()));
        }

        let mut shard_paths = Vec::with_capacity(shard_names.len());
        let mut shards = Vec::with_capacity(shard_names.len());
        let mut tensors = HashMap::with_capacity(65536);
        let mut total_bytes = 0u64;
        let mut total_params = 0u64;

        for (si, sname) in shard_names.iter().enumerate() {
            let sp = dir.join(sname);
            let mmap = Mmap::open(&sp, lock_memory)
                .map_err(|e| format!("failed to mmap {}: {e}", sp.display()))?;
            total_bytes += mmap.len() as u64;
            parse_safetensors_header(&mmap, si as u16, &mut tensors, &mut total_params)?;
            shard_paths.push(sp);
            shards.push(mmap);
        }

        Ok(Self {
            dir: dir.to_path_buf(),
            shard_paths,
            shards,
            tensors,
            total_bytes,
            total_params,
        })
    }

    #[inline]
    pub fn get(&self, name: &str) -> Result<StTensorRef, String> {
        self.tensors
            .get(name)
            .copied()
            .ok_or_else(|| format!("missing safetensors weight '{name}'"))
    }

    #[inline]
    pub fn slice(&self, r: &StTensorRef) -> &[u8] {
        let s = &self.shards[r.shard as usize];
        &s[r.offset..r.offset + r.nbytes]
    }

    pub fn read_f32_vec(&self, name: &str) -> Result<Vec<f32>, String> {
        let r = self.get(name)?;
        let raw = self.slice(&r);
        let n = r.numel();
        let mut out = Vec::with_capacity(n);
        match r.dtype {
            StDtype::F32 => {
                for ch in raw.chunks_exact(4) {
                    out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                }
            }
            StDtype::BF16 => {
                for ch in raw.chunks_exact(2) {
                    out.push(bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
                }
            }
            StDtype::F16 => {
                for ch in raw.chunks_exact(2) {
                    out.push(crate::quant::f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
                }
            }
            other => {
                return Err(format!(
                    "cannot decode tensor '{name}' of dtype {other:?} as f32"
                ));
            }
        }
        Ok(out)
    }
}

/// Extract unique `*.safetensors` values from `consolidated.safetensors.index.json` quickly.
fn scan_index_shard_names(
    data: &[u8],
    seen: &mut std::collections::HashSet<String>,
    out: &mut Vec<String>,
) {
    let mut i = 0usize;
    while i < data.len() {
        if data[i] == b'"' {
            let start = i + 1;
            i += 1;
            while i < data.len() && data[i] != b'"' {
                if data[i] == b'\\' {
                    i += 2;
                } else {
                    i += 1;
                }
            }
            if i > start && i < data.len() {
                let s = &data[start..i];
                if s.ends_with(b".safetensors") {
                    if let Ok(st) = std::str::from_utf8(s) {
                        if seen.insert(st.to_string()) {
                            out.push(st.to_string());
                        }
                    }
                }
            }
        }
        i += 1;
    }
}

/// Zero-copy streaming safetensors header parser (~15 ms for 60k tensors).
fn parse_safetensors_header(
    data: &[u8],
    shard: u16,
    out: &mut HashMap<String, StTensorRef>,
    total_params: &mut u64,
) -> Result<(), String> {
    if data.len() < 8 {
        return Err("safetensors file shorter than 8 bytes".into());
    }
    let header_len = u64::from_le_bytes(data[0..8].try_into().unwrap()) as usize;
    let data_base = 8usize
        .checked_add(header_len)
        .ok_or("safetensors header length overflow")?;
    if data_base > data.len() {
        return Err(format!(
            "safetensors header length {header_len} exceeds file size {} (incomplete download?)",
            data.len()
        ));
    }
    let hdr = &data[8..data_base];
    let mut i = 0usize;
    st_skip_ws(hdr, &mut i);
    st_expect(hdr, &mut i, b'{')?;
    loop {
        st_skip_ws(hdr, &mut i);
        if i >= hdr.len() || hdr[i] == b'}' {
            break;
        }
        let name = st_parse_str(hdr, &mut i)?;
        st_skip_ws(hdr, &mut i);
        st_expect(hdr, &mut i, b':')?;
        st_skip_ws(hdr, &mut i);
        if name == "__metadata__" {
            st_skip_val(hdr, &mut i)?;
        } else {
            st_expect(hdr, &mut i, b'{')?;
            let mut dtype = StDtype::BF16;
            let mut shape = [0usize; 4];
            let mut ndim = 0u8;
            let mut off_start = 0usize;
            let mut off_end = 0usize;
            loop {
                st_skip_ws(hdr, &mut i);
                if i >= hdr.len() || hdr[i] == b'}' {
                    if i < hdr.len() {
                        i += 1;
                    }
                    break;
                }
                let fk = st_parse_str(hdr, &mut i)?;
                st_skip_ws(hdr, &mut i);
                st_expect(hdr, &mut i, b':')?;
                st_skip_ws(hdr, &mut i);
                match fk {
                    "dtype" => {
                        let dt = st_parse_str(hdr, &mut i)?;
                        dtype = match dt {
                            "F32" => StDtype::F32,
                            "F16" => StDtype::F16,
                            "BF16" => StDtype::BF16,
                            "U8" => StDtype::U8,
                            "I8" => StDtype::I8,
                            "F8_E4M3" => StDtype::F8E4M3,
                            other => {
                                return Err(format!("unsupported safetensors dtype '{other}'"));
                            }
                        };
                    }
                    "shape" => {
                        st_expect(hdr, &mut i, b'[')?;
                        ndim = 0;
                        loop {
                            st_skip_ws(hdr, &mut i);
                            if hdr.get(i) == Some(&b']') {
                                i += 1;
                                break;
                            }
                            let d = st_parse_u64(hdr, &mut i)? as usize;
                            if (ndim as usize) < 4 {
                                shape[ndim as usize] = d;
                                ndim += 1;
                            }
                            st_skip_ws(hdr, &mut i);
                            if hdr.get(i) == Some(&b',') {
                                i += 1;
                            }
                        }
                    }
                    "data_offsets" => {
                        st_expect(hdr, &mut i, b'[')?;
                        st_skip_ws(hdr, &mut i);
                        off_start = st_parse_u64(hdr, &mut i)? as usize;
                        st_skip_ws(hdr, &mut i);
                        st_expect(hdr, &mut i, b',')?;
                        st_skip_ws(hdr, &mut i);
                        off_end = st_parse_u64(hdr, &mut i)? as usize;
                        st_skip_ws(hdr, &mut i);
                        st_expect(hdr, &mut i, b']')?;
                    }
                    _ => st_skip_val(hdr, &mut i)?,
                }
                st_skip_ws(hdr, &mut i);
                if hdr.get(i) == Some(&b',') {
                    i += 1;
                }
            }
            let abs_off = data_base
                .checked_add(off_start)
                .ok_or("safetensors offset overflow")?;
            let nbytes = off_end
                .checked_sub(off_start)
                .ok_or("safetensors invalid data_offsets")?;
            if abs_off + nbytes > data.len() {
                return Err(format!(
                    "tensor '{name}' extends past EOF ({} > {})",
                    abs_off + nbytes,
                    data.len()
                ));
            }
            let tref = StTensorRef {
                shard,
                dtype,
                offset: abs_off,
                nbytes,
                shape,
                ndim,
            };
            // Count parameters (MXFP4 packed U8 holds 2 params/byte; skip scale tensors).
            if !name.ends_with(".weight_scale") && !name.ends_with(".qscale_weight") {
                if dtype == StDtype::U8 && name.contains(".experts.") {
                    *total_params += (tref.numel() as u64) * 2;
                } else {
                    *total_params += tref.numel() as u64;
                }
            }
            out.insert(name.to_string(), tref);
        }
        st_skip_ws(hdr, &mut i);
        if hdr.get(i) == Some(&b',') {
            i += 1;
        }
    }
    Ok(())
}

#[inline]
fn st_skip_ws(b: &[u8], i: &mut usize) {
    while *i < b.len() && matches!(b[*i], b' ' | b'\n' | b'\r' | b'\t') {
        *i += 1;
    }
}

#[inline]
fn st_expect(b: &[u8], i: &mut usize, c: u8) -> Result<(), String> {
    if b.get(*i) == Some(&c) {
        *i += 1;
        Ok(())
    } else {
        Err(format!(
            "safetensors header parse error at byte {}: expected '{}'",
            *i, c as char
        ))
    }
}

#[inline]
fn st_parse_str<'a>(b: &'a [u8], i: &mut usize) -> Result<&'a str, String> {
    st_expect(b, i, b'"')?;
    let start = *i;
    while *i < b.len() {
        if b[*i] == b'"' {
            let s = std::str::from_utf8(&b[start..*i])
                .map_err(|e| format!("invalid utf8 in safetensors header: {e}"))?;
            *i += 1;
            return Ok(s);
        }
        if b[*i] == b'\\' {
            *i += 2;
        } else {
            *i += 1;
        }
    }
    Err("unterminated string in safetensors header".into())
}

#[inline]
fn st_parse_u64(b: &[u8], i: &mut usize) -> Result<u64, String> {
    let start = *i;
    let mut v = 0u64;
    while *i < b.len() && b[*i].is_ascii_digit() {
        v = v.wrapping_mul(10).wrapping_add((b[*i] - b'0') as u64);
        *i += 1;
    }
    if *i == start {
        return Err(format!("expected u64 at byte {start} in safetensors header"));
    }
    Ok(v)
}

fn st_skip_val(b: &[u8], i: &mut usize) -> Result<(), String> {
    st_skip_ws(b, i);
    if *i >= b.len() {
        return Err("unexpected EOF in safetensors header".into());
    }
    match b[*i] {
        b'"' => {
            let _ = st_parse_str(b, i)?;
            Ok(())
        }
        b'{' | b'[' => {
            let mut depth = 0usize;
            while *i < b.len() {
                match b[*i] {
                    b'"' => {
                        let _ = st_parse_str(b, i)?;
                    }
                    b'{' | b'[' => {
                        depth += 1;
                        *i += 1;
                    }
                    b'}' | b']' => {
                        depth -= 1;
                        *i += 1;
                        if depth == 0 {
                            return Ok(());
                        }
                    }
                    _ => *i += 1,
                }
            }
            Err("unterminated nested value in safetensors header".into())
        }
        _ => {
            while *i < b.len()
                && !matches!(b[*i], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t')
            {
                *i += 1;
            }
            Ok(())
        }
    }
}

// ============================================================================
// NemoChonk Config & Hybrid Layer Pattern
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NemoMixerKind {
    Gdp,
    Dsa,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NemoFfnKind {
    None,
    Dense,
    MoE,
}

#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
pub struct NemoBlockSpec {
    pub block_idx: usize,
    pub mixer_sublayer: usize,
    pub ffn_sublayer: Option<usize>,
    pub mixer_kind: NemoMixerKind,
    pub ffn_kind: NemoFfnKind,
    pub has_indexer: bool,
    /// Dense index within GDP layers (`0..n_gdp`) or DSA layers (`0..n_dsa`).
    pub mixer_slot: usize,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct NemoChonkConfig {
    pub dim: usize,
    pub vocab_size: usize,
    pub norm_eps: f32,
    pub max_position_embeddings: usize,
    pub max_seq_len: usize,
    pub num_residual_streams: usize,
    pub wide_residual_max_forget: f32,
    pub hidden_dim: usize,
    pub clamp_scale: f32,
    // DSA sparse MQA
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub dsa_topk: usize,
    pub dsa_n_heads: usize,
    pub dsa_head_dim: usize,
    pub dsa_norm_eps: f32,
    // GDP linear attention
    pub gdp_n_qk_heads: usize,
    pub gdp_n_v_heads: usize,
    pub gdp_qk_head_dim: usize,
    pub gdp_v_head_dim: usize,
    pub gdp_conv_kernel: usize,
    pub gdp_num_householder: usize,
    pub gdp_decay_lower_bound: Option<f32>,
    // Latent shortcut MoE
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub routed_scale: f32,
    pub expert_hidden_dim: usize,
    pub expert_latent_dim: usize,
    pub hybrid_layer_pattern: String,
    pub blocks: Vec<NemoBlockSpec>,
    pub n_gdp_layers: usize,
    pub n_dsa_layers: usize,
    pub n_moe_layers: usize,
    pub n_dense_layers: usize,
    pub kv_quant: KvQuant,
}

/// Detect whether `path` is a NemoChonk checkpoint directory (or a file inside one).
pub fn resolve_nemochonk_dir(path: &Path) -> Option<PathBuf> {
    let dir = if path.is_dir() {
        path.to_path_buf()
    } else if path.is_file() {
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if fname == "params.json"
            || fname == "consolidated.safetensors.index.json"
            || fname.ends_with(".safetensors")
        {
            path.parent()?.to_path_buf()
        } else {
            return None;
        }
    } else {
        return None;
    };
    let params_path = dir.join("params.json");
    if !params_path.is_file() {
        return None;
    }
    let text = std::fs::read_to_string(&params_path).ok()?;
    if text.contains("\"hybrid_layer_pattern\"")
        && text.contains("\"gdp\"")
        && text.contains("\"wide_residual\"")
    {
        Some(dir)
    } else {
        None
    }
}

impl NemoChonkConfig {
    pub fn from_params_json(
        path: &Path,
        ctx_override: Option<usize>,
        kv_quant: KvQuant,
    ) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        let j = JsonValue::parse(&text)
            .map_err(|e| format!("failed to parse {}: {e}", path.display()))?;

        let dim = j.get("dim").and_then(JsonValue::as_usize).ok_or("missing dim")?;
        let vocab_size = j
            .get("vocab_size")
            .and_then(JsonValue::as_usize)
            .ok_or("missing vocab_size")?;
        let norm_eps = j.get("norm_eps").and_then(JsonValue::as_f64).unwrap_or(1e-5) as f32;
        let max_position_embeddings = j
            .get("max_position_embeddings")
            .and_then(JsonValue::as_usize)
            .or_else(|| j.get("max_seq_len").and_then(JsonValue::as_usize))
            .unwrap_or(131072);
        let max_seq_len = ctx_override
            .unwrap_or_else(|| max_position_embeddings.min(8192))
            .min(max_position_embeddings)
            .max(16);
        let hidden_dim = j
            .get("hidden_dim")
            .and_then(JsonValue::as_usize)
            .unwrap_or(dim * 4);
        let clamp_scale = j
            .get("squared_relu_tanh_clamp_scale")
            .and_then(JsonValue::as_f64)
            .unwrap_or(16.0) as f32;

        let n_heads = j.get("n_heads").and_then(JsonValue::as_usize).unwrap_or(16);
        let n_kv_heads = j.get("n_kv_heads").and_then(JsonValue::as_usize).unwrap_or(1);
        let head_dim = j
            .get("head_dim")
            .and_then(JsonValue::as_usize)
            .unwrap_or(dim / n_heads.max(1));

        let dsa = j.get("dsa");
        let dsa_topk = dsa
            .and_then(|d| d.get("topk"))
            .and_then(JsonValue::as_usize)
            .unwrap_or(2048);
        let dsa_n_heads = dsa
            .and_then(|d| d.get("n_heads"))
            .and_then(JsonValue::as_usize)
            .unwrap_or(4);
        let dsa_head_dim = dsa
            .and_then(|d| d.get("head_dim"))
            .and_then(JsonValue::as_usize)
            .unwrap_or(128);
        let dsa_norm_eps = dsa
            .and_then(|d| d.get("norm_eps"))
            .and_then(JsonValue::as_f64)
            .unwrap_or(1e-6) as f32;
        let dsa_sharing_str = dsa.and_then(|d| d.get("sharing")).and_then(JsonValue::as_str);

        let gdp = j.get("gdp").ok_or("missing gdp config in params.json")?;
        let gdp_n_qk_heads = gdp
            .get("n_qk_heads")
            .and_then(JsonValue::as_usize)
            .ok_or("missing gdp.n_qk_heads")?;
        let gdp_n_v_heads = gdp
            .get("n_v_heads")
            .and_then(JsonValue::as_usize)
            .unwrap_or(gdp_n_qk_heads);
        let gdp_qk_head_dim = gdp
            .get("qk_head_dim")
            .and_then(JsonValue::as_usize)
            .ok_or("missing gdp.qk_head_dim")?;
        let gdp_v_head_dim = gdp
            .get("v_head_dim")
            .and_then(JsonValue::as_usize)
            .ok_or("missing gdp.v_head_dim")?;
        let gdp_conv_kernel = gdp
            .get("conv_kernel_size")
            .and_then(JsonValue::as_usize)
            .unwrap_or(4);
        let gdp_num_householder = gdp
            .get("num_householder")
            .and_then(JsonValue::as_usize)
            .unwrap_or(3);
        let gdp_decay_lower_bound = gdp
            .get("decay")
            .and_then(|d| d.get("lower_bound"))
            .and_then(JsonValue::as_f64)
            .map(|v| v as f32);

        let wr = j
            .get("residual")
            .and_then(|r| r.get("wide_residual"))
            .ok_or("missing residual.wide_residual")?;
        let num_residual_streams = wr
            .get("num_residuals")
            .and_then(JsonValue::as_usize)
            .unwrap_or(3);
        let wide_residual_max_forget = wr
            .get("retention")
            .and_then(|r| r.get("max_forget"))
            .and_then(JsonValue::as_f64)
            .unwrap_or(0.1) as f32;

        let moe = j.get("moe");
        let num_experts = moe
            .and_then(|m| m.get("num_experts"))
            .and_then(JsonValue::as_usize)
            .unwrap_or(512);
        let num_experts_per_tok = moe
            .and_then(|m| m.get("num_experts_per_tok"))
            .and_then(JsonValue::as_usize)
            .unwrap_or(10);
        let routed_scale = moe
            .and_then(|m| m.get("routed_scale"))
            .and_then(JsonValue::as_f64)
            .unwrap_or(3.16) as f32;
        let expert_hidden_dim = moe
            .and_then(|m| m.get("expert_hidden_dim"))
            .and_then(JsonValue::as_usize)
            .unwrap_or(4096);
        let expert_latent_dim = moe
            .and_then(|m| m.get("expert_latent_dim"))
            .and_then(JsonValue::as_usize)
            .unwrap_or(768);

        let hybrid_layer_pattern = j
            .get("hybrid_layer_pattern")
            .and_then(JsonValue::as_str)
            .ok_or("missing hybrid_layer_pattern")?
            .to_string();

        let (blocks, n_gdp_layers, n_dsa_layers, n_moe_layers, n_dense_layers) =
            parse_hybrid_blocks(&hybrid_layer_pattern, dsa_sharing_str)?;

        Ok(Self {
            dim,
            vocab_size,
            norm_eps,
            max_position_embeddings,
            max_seq_len,
            num_residual_streams,
            wide_residual_max_forget,
            hidden_dim,
            clamp_scale,
            n_heads,
            n_kv_heads,
            head_dim,
            dsa_topk,
            dsa_n_heads,
            dsa_head_dim,
            dsa_norm_eps,
            gdp_n_qk_heads,
            gdp_n_v_heads,
            gdp_qk_head_dim,
            gdp_v_head_dim,
            gdp_conv_kernel,
            gdp_num_householder,
            gdp_decay_lower_bound,
            num_experts,
            num_experts_per_tok,
            routed_scale,
            expert_hidden_dim,
            expert_latent_dim,
            hybrid_layer_pattern,
            blocks,
            n_gdp_layers,
            n_dsa_layers,
            n_moe_layers,
            n_dense_layers,
            kv_quant,
        })
    }

    pub fn to_model_config(&self, dir_name: &str) -> ModelConfig {
        ModelConfig {
            arch: "nemochonk".to_string(),
            name: dir_name.to_string(),
            vocab_size: self.vocab_size,
            n_embd: self.dim,
            n_layer: self.blocks.len(),
            n_head: self.n_heads,
            n_head_kv: self.n_kv_heads,
            head_dim: self.head_dim,
            ffn_dim: self.hidden_dim,
            max_seq_len: self.max_seq_len,
            train_ctx_len: self.max_position_embeddings,
            rms_eps: self.norm_eps,
            rope_theta: 0.0,
            rope_dim: 0,
            rope_style: RopeStyle::Neox,
            activation: Activation::SiLU,
            embd_scale: 1.0,
            attn_softcap: None,
            final_softcap: None,
            kv_quant: self.kv_quant,
        }
    }

    #[inline]
    pub fn gdp_q_dim(&self) -> usize {
        self.gdp_n_qk_heads * self.gdp_qk_head_dim
    }
    #[inline]
    pub fn gdp_k_dim(&self) -> usize {
        self.gdp_n_qk_heads * self.gdp_num_householder * self.gdp_qk_head_dim
    }
    #[inline]
    pub fn gdp_v_dim(&self) -> usize {
        self.gdp_n_v_heads * self.gdp_num_householder * self.gdp_v_head_dim
    }
    #[inline]
    pub fn gdp_out_dim(&self) -> usize {
        self.gdp_n_v_heads * self.gdp_v_head_dim
    }
    #[inline]
    pub fn gdp_conv_dim(&self) -> usize {
        self.gdp_q_dim() + self.gdp_k_dim() + self.gdp_v_dim()
    }
}

pub fn parse_hybrid_blocks(
    pattern: &str,
    sharing_str: Option<&str>,
) -> Result<(Vec<NemoBlockSpec>, usize, usize, usize, usize), String> {
    let chars: Vec<char> = pattern.chars().collect();
    if chars.is_empty() {
        return Err("empty hybrid_layer_pattern".into());
    }
    let sharing_modes: Vec<&str> = match sharing_str {
        Some(s) => s.split(',').map(str::trim).collect(),
        None => Vec::new(),
    };

    let mut blocks = Vec::new();
    let mut n_gdp = 0usize;
    let mut n_dsa = 0usize;
    let mut n_moe = 0usize;
    let mut n_dense = 0usize;

    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        let (mixer_kind, mixer_slot) = match ch {
            'M' => {
                let s = n_gdp;
                n_gdp += 1;
                (NemoMixerKind::Gdp, s)
            }
            '*' => {
                let s = n_dsa;
                n_dsa += 1;
                (NemoMixerKind::Dsa, s)
            }
            other => {
                return Err(format!(
                    "expected mixer ('M' or '*') at sublayer {i} in pattern '{pattern}', got '{other}'"
                ));
            }
        };
        let has_indexer = if mixer_kind == NemoMixerKind::Dsa {
            if sharing_modes.is_empty() {
                true
            } else {
                sharing_modes
                    .get(i % sharing_modes.len())
                    .is_none_or(|&m| m == "full")
            }
        } else {
            false
        };
        let mixer_sublayer = i;
        i += 1;
        let (ffn_kind, ffn_sublayer) = if i < chars.len() && matches!(chars[i], '-' | 'E') {
            let fc = chars[i];
            let fs = i;
            i += 1;
            if fc == '-' {
                n_dense += 1;
                (NemoFfnKind::Dense, Some(fs))
            } else {
                n_moe += 1;
                (NemoFfnKind::MoE, Some(fs))
            }
        } else {
            (NemoFfnKind::None, None)
        };
        blocks.push(NemoBlockSpec {
            block_idx: blocks.len(),
            mixer_sublayer,
            ffn_sublayer,
            mixer_kind,
            ffn_kind,
            has_indexer,
            mixer_slot,
        });
    }
    Ok((blocks, n_gdp, n_dsa, n_moe, n_dense))
}

// ============================================================================
// Structured Weight References (zero-copy over SafetensorsStore)
// ============================================================================

#[derive(Debug, Clone)]
pub struct WideConnWeights {
    pub read_logit: Vec<f32>,
    pub write_logit: Vec<f32>,
    pub retention_logit: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct GdpMixerWeights {
    pub wq: StTensorRef,
    pub wk: StTensorRef,
    pub wv: StTensorRef,
    pub wo_gate: StTensorRef,
    pub wo: StTensorRef,
    pub w_beta: StTensorRef,
    pub w_decay: StTensorRef,
    /// Stacked `[q_conv1d; k_conv1d; v_conv1d]`, shape `[conv_dim, conv_kernel]` in F32.
    pub conv1d_w: Vec<f32>,
    pub a_log: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub o_norm_w: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct DsaIndexerWeights {
    pub q_input_norm_w: Vec<f32>,
    pub q_input_norm_b: Vec<f32>,
    pub wq_b: StTensorRef,
    pub wk: StTensorRef,
    pub weights_proj: StTensorRef,
    pub k_norm_w: Vec<f32>,
    pub k_norm_b: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct DsaMixerWeights {
    pub wq: StTensorRef,
    pub wk: StTensorRef,
    pub wv: StTensorRef,
    pub wo: StTensorRef,
    pub indexer: Option<DsaIndexerWeights>,
}

#[derive(Debug, Clone)]
pub enum NemoMixerWeights {
    Gdp(GdpMixerWeights),
    Dsa(DsaMixerWeights),
}

#[derive(Debug, Clone, Copy)]
pub struct Mxfp4ExpertRef {
    pub w1: StTensorRef,
    pub w1_scale: StTensorRef,
    pub w2: StTensorRef,
    pub w2_scale: StTensorRef,
}

#[derive(Debug, Clone)]
pub struct DenseFfnWeights {
    pub w1: StTensorRef,
    pub w2: StTensorRef,
}

#[derive(Debug, Clone)]
pub struct ShortcutMoeWeights {
    pub shortcut_read_logit: Vec<f32>,
    pub shortcut_norm_w: Vec<f32>,
    pub gate: StTensorRef,
    pub router_biases: Vec<f32>,
    pub routed_down: StTensorRef,
    pub routed_norm_w: Vec<f32>,
    pub routed_up: StTensorRef,
    pub shared_w1: StTensorRef,
    pub shared_w2: StTensorRef,
    pub experts: Vec<Mxfp4ExpertRef>,
}

#[derive(Debug, Clone)]
pub enum NemoFfnWeights {
    None,
    Dense(DenseFfnWeights),
    MoE(ShortcutMoeWeights),
}

#[derive(Debug, Clone)]
pub struct NemoBlockWeights {
    pub spec: NemoBlockSpec,
    pub attn_conn: WideConnWeights,
    pub attn_norm_w: Vec<f32>,
    pub mixer: NemoMixerWeights,
    pub ffn_conn: Option<WideConnWeights>,
    pub ffn_norm_w: Option<Vec<f32>>,
    pub ffn: NemoFfnWeights,
}

pub struct NemoChonkWeights {
    pub cfg: NemoChonkConfig,
    pub store: SafetensorsStore,
    pub tok_embeddings: StTensorRef,
    pub output_weight: StTensorRef,
    pub wide_readout_logit: Vec<f32>,
    pub final_norm_w: Vec<f32>,
    pub blocks: Vec<NemoBlockWeights>,
}

impl NemoChonkWeights {
    pub fn load(
        dir: &Path,
        ctx_override: Option<usize>,
        kv_quant: KvQuant,
        lock_memory: bool,
    ) -> Result<Self, String> {
        let cfg = NemoChonkConfig::from_params_json(&dir.join("params.json"), ctx_override, kv_quant)?;
        let store = SafetensorsStore::open_dir(dir, lock_memory)?;

        let tok_embeddings = store
            .get("tok_embeddings.weight")
            .or_else(|_| store.get("mm_embeddings.tok_embeddings.weight"))?;
        let output_weight = store.get("output.weight")?;
        let wide_readout_logit = store.read_f32_vec("wide_residual_readout.read_logit")?;
        let final_norm_w = store.read_f32_vec("norm.weight")?;

        let mut blocks = Vec::with_capacity(cfg.blocks.len());
        for &spec in &cfg.blocks {
            let m = spec.mixer_sublayer;
            let attn_conn = WideConnWeights {
                read_logit: store.read_f32_vec(&format!("layers.{m}.attention_connection.reader.read_logit"))?,
                write_logit: store.read_f32_vec(&format!("layers.{m}.attention_connection.writer.write_logit"))?,
                retention_logit: store.read_f32_vec(&format!(
                    "layers.{m}.attention_connection.writer.discount.retention_logit"
                ))?,
            };
            let attn_norm_w = store.read_f32_vec(&format!("layers.{m}.attention_norm.weight"))?;

            let mixer = match spec.mixer_kind {
                NemoMixerKind::Gdp => {
                    let q_conv = store.read_f32_vec(&format!("layers.{m}.attention.q_conv1d.weight"))?;
                    let k_conv = store.read_f32_vec(&format!("layers.{m}.attention.k_conv1d.weight"))?;
                    let v_conv = store.read_f32_vec(&format!("layers.{m}.attention.v_conv1d.weight"))?;
                    let mut conv1d_w = Vec::with_capacity(q_conv.len() + k_conv.len() + v_conv.len());
                    conv1d_w.extend_from_slice(&q_conv);
                    conv1d_w.extend_from_slice(&k_conv);
                    conv1d_w.extend_from_slice(&v_conv);
                    NemoMixerWeights::Gdp(GdpMixerWeights {
                        wq: store.get(&format!("layers.{m}.attention.wq.weight"))?,
                        wk: store.get(&format!("layers.{m}.attention.wk.weight"))?,
                        wv: store.get(&format!("layers.{m}.attention.wv.weight"))?,
                        wo_gate: store.get(&format!("layers.{m}.attention.wo_gate.weight"))?,
                        wo: store.get(&format!("layers.{m}.attention.wo.weight"))?,
                        w_beta: store.get(&format!("layers.{m}.attention.w_beta.weight"))?,
                        w_decay: store.get(&format!("layers.{m}.attention.w_decay.weight"))?,
                        conv1d_w,
                        a_log: store.read_f32_vec(&format!("layers.{m}.attention.decay.A_log"))?,
                        dt_bias: store.read_f32_vec(&format!("layers.{m}.attention.decay.dt_bias"))?,
                        o_norm_w: store.read_f32_vec(&format!("layers.{m}.attention.o_norm.weight"))?,
                    })
                }
                NemoMixerKind::Dsa => {
                    let indexer = if spec.has_indexer {
                        Some(DsaIndexerWeights {
                            q_input_norm_w: store.read_f32_vec(&format!(
                                "layers.{m}.attention.indexer.q_input_norm.weight"
                            ))?,
                            q_input_norm_b: store.read_f32_vec(&format!(
                                "layers.{m}.attention.indexer.q_input_norm.bias"
                            ))?,
                            wq_b: store.get(&format!("layers.{m}.attention.indexer.wq_b.weight"))?,
                            wk: store.get(&format!("layers.{m}.attention.indexer.wk.weight"))?,
                            weights_proj: store
                                .get(&format!("layers.{m}.attention.indexer.weights_proj.weight"))?,
                            k_norm_w: store
                                .read_f32_vec(&format!("layers.{m}.attention.indexer.k_norm.weight"))?,
                            k_norm_b: store
                                .read_f32_vec(&format!("layers.{m}.attention.indexer.k_norm.bias"))?,
                        })
                    } else {
                        None
                    };
                    NemoMixerWeights::Dsa(DsaMixerWeights {
                        wq: store.get(&format!("layers.{m}.attention.wq.weight"))?,
                        wk: store.get(&format!("layers.{m}.attention.wk.weight"))?,
                        wv: store.get(&format!("layers.{m}.attention.wv.weight"))?,
                        wo: store.get(&format!("layers.{m}.attention.wo.weight"))?,
                        indexer,
                    })
                }
            };

            // Resolve FFN sublayer: dense FFNs live at `layers.<ffn_sublayer>`;
            // shortcut MoE blocks in NemoChonk live at `layers.<mixer_sublayer>` (Megatron fused
            // shortcut_moe_pos1), with fallback to `layers.<ffn_sublayer>` if separate.
            let (ffn_conn, ffn_norm_w, ffn) = match spec.ffn_kind {
                NemoFfnKind::None => (None, None, NemoFfnWeights::None),
                NemoFfnKind::Dense => {
                    let f = spec.ffn_sublayer.unwrap_or(m);
                    let conn = WideConnWeights {
                        read_logit: store
                            .read_f32_vec(&format!("layers.{f}.ffn_connection.reader.read_logit"))?,
                        write_logit: store
                            .read_f32_vec(&format!("layers.{f}.ffn_connection.writer.write_logit"))?,
                        retention_logit: store.read_f32_vec(&format!(
                            "layers.{f}.ffn_connection.writer.discount.retention_logit"
                        ))?,
                    };
                    let norm_w = store.read_f32_vec(&format!("layers.{f}.ffn_norm.weight"))?;
                    let w1 = store
                        .get(&format!("layers.{f}.ffn.ffn.w1.weight"))
                        .or_else(|_| store.get(&format!("layers.{f}.feed_forward.w1.weight")))?;
                    let w2 = store
                        .get(&format!("layers.{f}.ffn.ffn.w2.weight"))
                        .or_else(|_| store.get(&format!("layers.{f}.feed_forward.w2.weight")))?;
                    (Some(conn), Some(norm_w), NemoFfnWeights::Dense(DenseFfnWeights { w1, w2 }))
                }
                NemoFfnKind::MoE => {
                    let f_cand = spec.ffn_sublayer.unwrap_or(m);
                    let f = if store.tensors.contains_key(&format!("layers.{m}.gate.weight")) {
                        m
                    } else {
                        f_cand
                    };
                    let conn = WideConnWeights {
                        read_logit: store
                            .read_f32_vec(&format!("layers.{f}.ffn_connection.reader.read_logit"))?,
                        write_logit: store
                            .read_f32_vec(&format!("layers.{f}.ffn_connection.writer.write_logit"))?,
                        retention_logit: store.read_f32_vec(&format!(
                            "layers.{f}.ffn_connection.writer.discount.retention_logit"
                        ))?,
                    };
                    let norm_w = store.read_f32_vec(&format!("layers.{f}.ffn_norm.weight"))?;
                    let shortcut_read_logit =
                        store.read_f32_vec(&format!("layers.{f}.shortcut_moe_reader.read_logit"))?;
                    let shortcut_norm_w =
                        store.read_f32_vec(&format!("layers.{f}.shortcut_moe_pre_norm.weight"))?;
                    let gate = store.get(&format!("layers.{f}.gate.weight"))?;
                    let router_biases = store.read_f32_vec(&format!("layers.{f}.router_biases"))?;
                    let routed_down =
                        store.get(&format!("layers.{f}.routed_expert_down_proj.weight"))?;
                    let routed_norm_w =
                        store.read_f32_vec(&format!("layers.{f}.routed_expert_norm.weight"))?;
                    let routed_up =
                        store.get(&format!("layers.{f}.routed_expert_up_proj.weight"))?;
                    let shared_w1 = store.get(&format!("layers.{f}.shared_experts.w1.weight"))?;
                    let shared_w2 = store.get(&format!("layers.{f}.shared_experts.w2.weight"))?;

                    let mut experts = Vec::with_capacity(cfg.num_experts);
                    for e in 0..cfg.num_experts {
                        experts.push(Mxfp4ExpertRef {
                            w1: store.get(&format!("layers.{f}.experts.{e}.w1.weight"))?,
                            w1_scale: store
                                .get(&format!("layers.{f}.experts.{e}.w1.weight_scale"))?,
                            w2: store.get(&format!("layers.{f}.experts.{e}.w2.weight"))?,
                            w2_scale: store
                                .get(&format!("layers.{f}.experts.{e}.w2.weight_scale"))?,
                        });
                    }
                    (
                        Some(conn),
                        Some(norm_w),
                        NemoFfnWeights::MoE(ShortcutMoeWeights {
                            shortcut_read_logit,
                            shortcut_norm_w,
                            gate,
                            router_biases,
                            routed_down,
                            routed_norm_w,
                            routed_up,
                            shared_w1,
                            shared_w2,
                            experts,
                        }),
                    )
                }
            };

            blocks.push(NemoBlockWeights {
                spec,
                attn_conn,
                attn_norm_w,
                mixer,
                ffn_conn,
                ffn_norm_w,
                ffn,
            });
        }

        Ok(Self {
            cfg,
            store,
            tok_embeddings,
            output_weight,
            wide_readout_logit,
            final_norm_w,
            blocks,
        })
    }
}

// ============================================================================
// Exact FP32 CPU Reference State & Forward Pass
// ============================================================================

pub struct GdpCpuState {
    /// `[conv_dim, conv_kernel - 1]` rolling history (oldest -> newest).
    pub conv_state: Vec<f32>,
    /// `[n_v_heads, v_head_dim, qk_head_dim]` FP32 recurrent delta-rule state.
    pub ssm_state: Vec<f32>,
}

pub struct DsaCpuState {
    /// `[max_seq_len, head_dim]`
    pub k_cache: Vec<f32>,
    /// `[max_seq_len, head_dim]`
    pub v_cache: Vec<f32>,
    /// `[max_seq_len, dsa_head_dim]` (LayerNorm'd indexer keys)
    pub idx_k_cache: Vec<f32>,
}

pub struct NemoChonkCpuState {
    pub gdp: Vec<GdpCpuState>,
    pub dsa: Vec<DsaCpuState>,
    pub streams: Vec<f32>,
    pub x_norm: Vec<f32>,
    pub x_shortcut: Vec<f32>,
    pub mixer_out: Vec<f32>,
    pub ffn_out: Vec<f32>,
    pub ffn_h: Vec<f32>,
    pub gdp_qkv: Vec<f32>,
    pub gdp_gate: Vec<f32>,
    pub gdp_decay: Vec<f32>,
    pub gdp_beta: Vec<f32>,
    pub gdp_o: Vec<f32>,
    pub dsa_q: Vec<f32>,
    pub dsa_k: Vec<f32>,
    pub dsa_v: Vec<f32>,
    pub dsa_o: Vec<f32>,
    pub idx_q_in: Vec<f32>,
    pub idx_q: Vec<f32>,
    pub idx_k: Vec<f32>,
    pub idx_w: Vec<f32>,
    pub moe_logits: Vec<f32>,
    pub moe_latent: Vec<f32>,
    pub moe_routed_sum: Vec<f32>,
    pub moe_exp_h: Vec<f32>,
    pub moe_exp_out: Vec<f32>,
    pub moe_routed_up: Vec<f32>,
    pub moe_shared_h: Vec<f32>,
    pub moe_shared_out: Vec<f32>,
}

impl NemoChonkCpuState {
    pub fn new(cfg: &NemoChonkConfig) -> Self {
        let conv_dim = cfg.gdp_conv_dim();
        let conv_hist = cfg.gdp_conv_kernel.saturating_sub(1);
        let ssm_len = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim;
        let gdp = (0..cfg.n_gdp_layers)
            .map(|_| GdpCpuState {
                conv_state: vec![0.0f32; conv_dim * conv_hist],
                ssm_state: vec![0.0f32; ssm_len],
            })
            .collect();
        let dsa = (0..cfg.n_dsa_layers)
            .map(|_| DsaCpuState {
                k_cache: vec![0.0f32; cfg.max_seq_len * cfg.head_dim],
                v_cache: vec![0.0f32; cfg.max_seq_len * cfg.head_dim],
                idx_k_cache: vec![0.0f32; cfg.max_seq_len * cfg.dsa_head_dim],
            })
            .collect();
        Self {
            gdp,
            dsa,
            streams: vec![0.0f32; cfg.num_residual_streams * cfg.dim],
            x_norm: vec![0.0f32; cfg.dim],
            x_shortcut: vec![0.0f32; cfg.dim],
            mixer_out: vec![0.0f32; cfg.dim],
            ffn_out: vec![0.0f32; cfg.dim],
            ffn_h: vec![0.0f32; cfg.hidden_dim],
            gdp_qkv: vec![0.0f32; conv_dim],
            gdp_gate: vec![0.0f32; cfg.gdp_out_dim()],
            gdp_decay: vec![0.0f32; cfg.gdp_n_v_heads],
            gdp_beta: vec![0.0f32; cfg.gdp_n_v_heads * cfg.gdp_num_householder],
            gdp_o: vec![0.0f32; cfg.gdp_out_dim()],
            dsa_q: vec![0.0f32; cfg.n_heads * cfg.head_dim],
            dsa_k: vec![0.0f32; cfg.n_kv_heads * cfg.head_dim],
            dsa_v: vec![0.0f32; cfg.n_kv_heads * cfg.head_dim],
            dsa_o: vec![0.0f32; cfg.n_heads * cfg.head_dim],
            idx_q_in: vec![0.0f32; cfg.dim],
            idx_q: vec![0.0f32; cfg.dsa_n_heads * cfg.dsa_head_dim],
            idx_k: vec![0.0f32; cfg.dsa_head_dim],
            idx_w: vec![0.0f32; cfg.dsa_n_heads],
            moe_logits: vec![0.0f32; cfg.num_experts],
            moe_latent: vec![0.0f32; cfg.expert_latent_dim],
            moe_routed_sum: vec![0.0f32; cfg.expert_latent_dim],
            moe_exp_h: vec![0.0f32; cfg.expert_hidden_dim],
            moe_exp_out: vec![0.0f32; cfg.expert_latent_dim],
            moe_routed_up: vec![0.0f32; cfg.dim],
            moe_shared_h: vec![0.0f32; cfg.expert_hidden_dim],
            moe_shared_out: vec![0.0f32; cfg.dim],
        }
    }

    pub fn clear(&mut self) {
        for g in &mut self.gdp {
            g.conv_state.fill(0.0);
            g.ssm_state.fill(0.0);
        }
        for d in &mut self.dsa {
            d.k_cache.fill(0.0);
            d.v_cache.fill(0.0);
            d.idx_k_cache.fill(0.0);
        }
    }
}

fn rms_norm_slice(dst: &mut [f32], src: &[f32], w: &[f32], eps: f32) {
    let n = src.len();
    let mut ss = 0.0f32;
    for &v in src {
        ss += v * v;
    }
    let inv = 1.0 / (ss / n as f32 + eps).sqrt();
    for i in 0..n {
        dst[i] = src[i] * inv * w[i];
    }
}

fn layer_norm_slice(dst: &mut [f32], src: &[f32], w: &[f32], b: &[f32], eps: f32) {
    let n = src.len();
    let mut mean = 0.0f32;
    for &v in src {
        mean += v;
    }
    mean /= n as f32;
    let mut var = 0.0f32;
    for &v in src {
        let d = v - mean;
        var += d * d;
    }
    let inv = 1.0 / (var / n as f32 + eps).sqrt();
    for i in 0..n {
        dst[i] = (src[i] - mean) * inv * w[i] + b[i];
    }
}

fn wide_read_rmsnorm(
    dst: &mut [f32],
    streams: &[f32],
    num_streams: usize,
    dim: usize,
    read_logit: &[f32],
    norm_w: &[f32],
    eps: f32,
) {
    let mut f = [0.0f32; 8];
    for s in 0..num_streams {
        f[s] = sigmoid(read_logit[s]);
    }
    let mut ss = 0.0f32;
    for d in 0..dim {
        let mut acc = 0.0f32;
        for s in 0..num_streams {
            acc += f[s] * streams[s * dim + d];
        }
        dst[d] = acc;
        ss += acc * acc;
    }
    let inv = 1.0 / (ss / dim as f32 + eps).sqrt();
    for d in 0..dim {
        dst[d] = dst[d] * inv * norm_w[d];
    }
}

fn wide_write(
    streams: &mut [f32],
    update: &[f32],
    num_streams: usize,
    dim: usize,
    write_logit: &[f32],
    retention_logit: &[f32],
    max_forget: f32,
) {
    for s in 0..num_streams {
        let w = 2.0 * sigmoid(write_logit[s]);
        let r = 1.0 - max_forget * sigmoid(-retention_logit[s]);
        let row = &mut streams[s * dim..(s + 1) * dim];
        for d in 0..dim {
            row[d] = row[d] * r + update[d] * w;
        }
    }
}

fn linear_cpu(
    store: &SafetensorsStore,
    w: &StTensorRef,
    x: &[f32],
    out: &mut [f32],
    pool: &ThreadPool,
) {
    let rows = w.shape[0];
    let cols = w.shape[1];
    debug_assert_eq!(out.len(), rows);
    debug_assert_eq!(x.len(), cols);
    let raw = store.slice(w);
    match w.dtype {
        StDtype::BF16 => {
            let out_ptr = out.as_mut_ptr() as usize;
            let work = |r_start: usize, r_end: usize| {
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(r_start), r_end - r_start)
                };
                for (i, d) in dst.iter_mut().enumerate() {
                    let row_off = (r_start + i) * cols * 2;
                    let rb = &raw[row_off..row_off + cols * 2];
                    let mut sum = 0.0f32;
                    for c in 0..cols {
                        let bits = u16::from_le_bytes([rb[c * 2], rb[c * 2 + 1]]);
                        sum += bf16_to_f32(bits) * x[c];
                    }
                    *d = sum;
                }
            };
            if rows >= 256 && pool.num_threads() > 1 {
                pool.parallel_for(rows, work);
            } else {
                work(0, rows);
            }
        }
        StDtype::F32 => {
            for r in 0..rows {
                let row_off = r * cols * 4;
                let rb = &raw[row_off..row_off + cols * 4];
                let mut sum = 0.0f32;
                for c in 0..cols {
                    let v = f32::from_le_bytes([
                        rb[c * 4],
                        rb[c * 4 + 1],
                        rb[c * 4 + 2],
                        rb[c * 4 + 3],
                    ]);
                    sum += v * x[c];
                }
                out[r] = sum;
            }
        }
        StDtype::F16 => {
            for r in 0..rows {
                let row_off = r * cols * 2;
                let rb = &raw[row_off..row_off + cols * 2];
                let mut sum = 0.0f32;
                for c in 0..cols {
                    let bits = u16::from_le_bytes([rb[c * 2], rb[c * 2 + 1]]);
                    sum += crate::quant::f16_to_f32(bits) * x[c];
                }
                out[r] = sum;
            }
        }
        other => panic!("unexpected dtype {other:?} in linear_cpu"),
    }
}

pub fn mxfp4_matvec_cpu(
    store: &SafetensorsStore,
    w: &StTensorRef,
    s: &StTensorRef,
    x: &[f32],
    out: &mut [f32],
) {
    let rows = w.shape[0];
    let packed_cols = w.shape[1];
    let cols = packed_cols * 2;
    let scale_cols = s.shape[1];
    debug_assert_eq!(out.len(), rows);
    debug_assert_eq!(x.len(), cols);
    debug_assert_eq!(scale_cols * 32, cols);
    let w_raw = store.slice(w);
    let s_raw = store.slice(s);

    for r in 0..rows {
        let wb = &w_raw[r * packed_cols..(r + 1) * packed_cols];
        let sb = &s_raw[r * scale_cols..(r + 1) * scale_cols];
        let mut acc = 0.0f32;
        for blk in 0..scale_cols {
            let scale = e8m0_to_f32(sb[blk]);
            let mut bsum = 0.0f32;
            let xbase = blk * 32;
            let wbase = blk * 16;
            for j in 0..16 {
                let byte = wb[wbase + j];
                let v0 = E2M1_LUT[(byte & 0x0F) as usize];
                let v1 = E2M1_LUT[(byte >> 4) as usize];
                bsum += v0 * x[xbase + j * 2] + v1 * x[xbase + j * 2 + 1];
            }
            acc += bsum * scale;
        }
        out[r] = acc;
    }
}

impl NemoChonkWeights {
    pub fn forward_token_cpu(
        &self,
        st: &mut NemoChonkCpuState,
        pool: &ThreadPool,
        token: u32,
        pos: usize,
        logits: &mut [f32],
        compute_logits: bool,
    ) -> Result<(), String> {
        let cfg = &self.cfg;
        if pos >= cfg.max_seq_len {
            return Err(format!(
                "position {pos} exceeds context length {}",
                cfg.max_seq_len
            ));
        }
        let dim = cfg.dim;
        let tok_idx = (token as usize).min(cfg.vocab_size - 1);

        // 1. Embedding lookup & 3-stream wide residual init (`repeat(num_streams)`).
        let emb_raw = self.store.slice(&self.tok_embeddings);
        match self.tok_embeddings.dtype {
            StDtype::BF16 => {
                let row = &emb_raw[tok_idx * dim * 2..(tok_idx + 1) * dim * 2];
                for d in 0..dim {
                    let v = bf16_to_f32(u16::from_le_bytes([row[d * 2], row[d * 2 + 1]]));
                    for s in 0..cfg.num_residual_streams {
                        st.streams[s * dim + d] = v;
                    }
                }
            }
            StDtype::F32 => {
                let row = &emb_raw[tok_idx * dim * 4..(tok_idx + 1) * dim * 4];
                for d in 0..dim {
                    let v = f32::from_le_bytes([
                        row[d * 4],
                        row[d * 4 + 1],
                        row[d * 4 + 2],
                        row[d * 4 + 3],
                    ]);
                    for s in 0..cfg.num_residual_streams {
                        st.streams[s * dim + d] = v;
                    }
                }
            }
            other => return Err(format!("unsupported tok_embeddings dtype {other:?}")),
        }

        // 2. Run all 40 decoder blocks.
        for blk in &self.blocks {
            // Read pre-mixer input from streams.
            wide_read_rmsnorm(
                &mut st.x_norm,
                &st.streams,
                cfg.num_residual_streams,
                dim,
                &blk.attn_conn.read_logit,
                &blk.attn_norm_w,
                cfg.norm_eps,
            );

            // If this block has a shortcut MoE, read its pre-mixer shortcut NOW before mixer writes!
            if let NemoFfnWeights::MoE(ref moe) = blk.ffn {
                wide_read_rmsnorm(
                    &mut st.x_shortcut,
                    &st.streams,
                    cfg.num_residual_streams,
                    dim,
                    &moe.shortcut_read_logit,
                    &moe.shortcut_norm_w,
                    cfg.norm_eps,
                );
            }

            // Mixer: GDP or DSA.
            match &blk.mixer {
                NemoMixerWeights::Gdp(gdp) => {
                    self.run_gdp_cpu(st, pool, blk.spec.mixer_slot, gdp);
                }
                NemoMixerWeights::Dsa(dsa) => {
                    self.run_dsa_cpu(st, pool, blk.spec.mixer_slot, pos, dsa);
                }
            }

            // Write mixer update to wide residual streams.
            wide_write(
                &mut st.streams,
                &st.mixer_out,
                cfg.num_residual_streams,
                dim,
                &blk.attn_conn.write_logit,
                &blk.attn_conn.retention_logit,
                cfg.wide_residual_max_forget,
            );

            // Optional FFN (Dense or Shortcut Latent MoE).
            match &blk.ffn {
                NemoFfnWeights::None => {}
                NemoFfnWeights::Dense(dense) => {
                    let ffn_conn = blk.ffn_conn.as_ref().unwrap();
                    let ffn_norm = blk.ffn_norm_w.as_ref().unwrap();
                    wide_read_rmsnorm(
                        &mut st.x_norm,
                        &st.streams,
                        cfg.num_residual_streams,
                        dim,
                        &ffn_conn.read_logit,
                        ffn_norm,
                        cfg.norm_eps,
                    );
                    linear_cpu(&self.store, &dense.w1, &st.x_norm, &mut st.ffn_h, pool);
                    for v in &mut st.ffn_h {
                        *v = clamped_relu2(*v, cfg.clamp_scale);
                    }
                    linear_cpu(&self.store, &dense.w2, &st.ffn_h, &mut st.ffn_out, pool);
                    wide_write(
                        &mut st.streams,
                        &st.ffn_out,
                        cfg.num_residual_streams,
                        dim,
                        &ffn_conn.write_logit,
                        &ffn_conn.retention_logit,
                        cfg.wide_residual_max_forget,
                    );
                }
                NemoFfnWeights::MoE(moe) => {
                    let ffn_conn = blk.ffn_conn.as_ref().unwrap();
                    let ffn_norm = blk.ffn_norm_w.as_ref().unwrap();
                    // Shared expert reads POST-mixer streams.
                    wide_read_rmsnorm(
                        &mut st.x_norm,
                        &st.streams,
                        cfg.num_residual_streams,
                        dim,
                        &ffn_conn.read_logit,
                        ffn_norm,
                        cfg.norm_eps,
                    );
                    linear_cpu(
                        &self.store,
                        &moe.shared_w1,
                        &st.x_norm,
                        &mut st.moe_shared_h,
                        pool,
                    );
                    for v in &mut st.moe_shared_h {
                        *v = clamped_relu2(*v, cfg.clamp_scale);
                    }
                    linear_cpu(
                        &self.store,
                        &moe.shared_w2,
                        &st.moe_shared_h,
                        &mut st.moe_shared_out,
                        pool,
                    );

                    // Routed experts read PRE-mixer `x_shortcut`.
                    linear_cpu(
                        &self.store,
                        &moe.gate,
                        &st.x_shortcut,
                        &mut st.moe_logits,
                        pool,
                    );
                    // Router: scores = sigmoid(logits), keys = scores + router_biases, top-k,
                    // weights = scores[topk] / sum(scores[topk]) * routed_scale.
                    let k_top = cfg.num_experts_per_tok;
                    let mut top_idx = [0usize; 32];
                    let mut top_key = [f32::NEG_INFINITY; 32];
                    let mut top_score = [0.0f32; 32];
                    for e in 0..cfg.num_experts {
                        let sc = sigmoid(st.moe_logits[e]);
                        let key = sc + moe.router_biases[e];
                        // Insert into sorted top-k (descending key).
                        if key > top_key[k_top - 1] {
                            let mut pos_ins = k_top - 1;
                            while pos_ins > 0 && key > top_key[pos_ins - 1] {
                                top_key[pos_ins] = top_key[pos_ins - 1];
                                top_idx[pos_ins] = top_idx[pos_ins - 1];
                                top_score[pos_ins] = top_score[pos_ins - 1];
                                pos_ins -= 1;
                            }
                            top_key[pos_ins] = key;
                            top_idx[pos_ins] = e;
                            top_score[pos_ins] = sc;
                        }
                    }
                    let mut sum_sc = 0.0f32;
                    for s in 0..k_top {
                        sum_sc += top_score[s];
                    }
                    let inv_sum = if sum_sc > 0.0 {
                        cfg.routed_scale / sum_sc
                    } else {
                        0.0
                    };

                    // Latent down projection: [dim -> latent]
                    linear_cpu(
                        &self.store,
                        &moe.routed_down,
                        &st.x_shortcut,
                        &mut st.moe_latent,
                        pool,
                    );
                    st.moe_routed_sum.fill(0.0);
                    for s in 0..k_top {
                        let e = top_idx[s];
                        let w_e = top_score[s] * inv_sum;
                        let ex = &moe.experts[e];
                        mxfp4_matvec_cpu(
                            &self.store,
                            &ex.w1,
                            &ex.w1_scale,
                            &st.moe_latent,
                            &mut st.moe_exp_h,
                        );
                        for v in &mut st.moe_exp_h {
                            *v = clamped_relu2(*v, cfg.clamp_scale);
                        }
                        mxfp4_matvec_cpu(
                            &self.store,
                            &ex.w2,
                            &ex.w2_scale,
                            &st.moe_exp_h,
                            &mut st.moe_exp_out,
                        );
                        for i in 0..cfg.expert_latent_dim {
                            st.moe_routed_sum[i] += w_e * st.moe_exp_out[i];
                        }
                    }
                    // Routed expert latent RMSNorm -> up_proj.
                    rms_norm_slice(
                        &mut st.moe_latent,
                        &st.moe_routed_sum,
                        &moe.routed_norm_w,
                        cfg.norm_eps,
                    );
                    linear_cpu(
                        &self.store,
                        &moe.routed_up,
                        &st.moe_latent,
                        &mut st.moe_routed_up,
                        pool,
                    );
                    for d in 0..dim {
                        st.ffn_out[d] = st.moe_routed_up[d] + st.moe_shared_out[d];
                    }
                    wide_write(
                        &mut st.streams,
                        &st.ffn_out,
                        cfg.num_residual_streams,
                        dim,
                        &ffn_conn.write_logit,
                        &ffn_conn.retention_logit,
                        cfg.wide_residual_max_forget,
                    );
                }
            }
        }

        if compute_logits {
            wide_read_rmsnorm(
                &mut st.x_norm,
                &st.streams,
                cfg.num_residual_streams,
                dim,
                &self.wide_readout_logit,
                &self.final_norm_w,
                cfg.norm_eps,
            );
            linear_cpu(&self.store, &self.output_weight, &st.x_norm, logits, pool);
        }
        Ok(())
    }

    fn run_gdp_cpu(
        &self,
        st: &mut NemoChonkCpuState,
        pool: &ThreadPool,
        gdp_slot: usize,
        gdp: &GdpMixerWeights,
    ) {
        let cfg = &self.cfg;
        let q_dim = cfg.gdp_q_dim();
        let k_dim = cfg.gdp_k_dim();
        let v_dim = cfg.gdp_v_dim();
        let conv_dim = q_dim + k_dim + v_dim;
        let k_sz = cfg.gdp_conv_kernel;
        let hist = k_sz - 1;

        linear_cpu(&self.store, &gdp.wq, &st.x_norm, &mut st.gdp_qkv[0..q_dim], pool);
        linear_cpu(
            &self.store,
            &gdp.wk,
            &st.x_norm,
            &mut st.gdp_qkv[q_dim..q_dim + k_dim],
            pool,
        );
        linear_cpu(
            &self.store,
            &gdp.wv,
            &st.x_norm,
            &mut st.gdp_qkv[q_dim + k_dim..conv_dim],
            pool,
        );
        linear_cpu(&self.store, &gdp.wo_gate, &st.x_norm, &mut st.gdp_gate, pool);
        linear_cpu(&self.store, &gdp.w_decay, &st.x_norm, &mut st.gdp_decay, pool);
        linear_cpu(&self.store, &gdp.w_beta, &st.x_norm, &mut st.gdp_beta, pool);

        // Width-k causal conv1d + SiLU on [q | k | v].
        let gs = &mut st.gdp[gdp_slot];
        for c in 0..conv_dim {
            let x_cur = st.gdp_qkv[c];
            let s_base = c * hist;
            let w_base = c * k_sz;
            let mut acc = 0.0f32;
            for j in 0..hist {
                acc += gs.conv_state[s_base + j] * gdp.conv1d_w[w_base + j];
            }
            acc += x_cur * gdp.conv1d_w[w_base + hist];
            for j in 0..hist.saturating_sub(1) {
                gs.conv_state[s_base + j] = gs.conv_state[s_base + j + 1];
            }
            if hist > 0 {
                gs.conv_state[s_base + hist - 1] = x_cur;
            }
            st.gdp_qkv[c] = silu(acc);
        }

        // Gated DeltaProduct recurrence (rank-H Householder updates per token).
        let n_heads = cfg.gdp_n_v_heads;
        let dk = cfg.gdp_qk_head_dim;
        let dv = cfg.gdp_v_head_dim;
        let nh = cfg.gdp_num_householder;
        let q_scale = (dk as f32).powf(-0.5);
        let q_slice = &st.gdp_qkv[0..q_dim];
        let k_slice = &st.gdp_qkv[q_dim..q_dim + k_dim];
        let v_slice = &st.gdp_qkv[q_dim + k_dim..conv_dim];

        let mut q_norm = vec![0.0f32; dk];
        let mut k_norm = vec![0.0f32; dk];

        for h in 0..n_heads {
            let mut log_decay = -gdp.a_log[h].exp() * softplus(st.gdp_decay[h] + gdp.dt_bias[h]);
            if let Some(lb) = cfg.gdp_decay_lower_bound {
                log_decay = log_decay.max(lb);
            }
            let alpha = log_decay.exp();
            let s_head = &mut gs.ssm_state[h * dv * dk..(h + 1) * dv * dk];

            // Decay applied ONCE on Householder step 0.
            for val in s_head.iter_mut() {
                *val *= alpha;
            }

            // `nh` consecutive delta-rule Householder updates (head-major [h, u, d]).
            for u in 0..nh {
                let beta = sigmoid(st.gdp_beta[h * nh + u]);
                let k_raw = &k_slice[(h * nh + u) * dk..(h * nh + u + 1) * dk];
                let v_raw = &v_slice[(h * nh + u) * dv..(h * nh + u + 1) * dv];
                let mut k_ss = 0.0f32;
                for j in 0..dk {
                    k_ss += k_raw[j] * k_raw[j];
                }
                let k_inv = 1.0 / (k_ss + 1e-6).sqrt();
                for j in 0..dk {
                    k_norm[j] = k_raw[j] * k_inv;
                }
                for iv in 0..dv {
                    let row = &mut s_head[iv * dk..(iv + 1) * dk];
                    let mut pred = 0.0f32;
                    for ik in 0..dk {
                        pred += row[ik] * k_norm[ik];
                    }
                    let delta = (v_raw[iv] - pred) * beta;
                    for ik in 0..dk {
                        row[ik] += delta * k_norm[ik];
                    }
                }
            }

            // Readout after last Householder step with L2-normed, scaled Q.
            let q_raw = &q_slice[h * dk..(h + 1) * dk];
            let mut q_ss = 0.0f32;
            for j in 0..dk {
                q_ss += q_raw[j] * q_raw[j];
            }
            let q_inv = q_scale / (q_ss + 1e-6).sqrt();
            for j in 0..dk {
                q_norm[j] = q_raw[j] * q_inv;
            }
            for iv in 0..dv {
                let row = &s_head[iv * dk..(iv + 1) * dk];
                let mut out_v = 0.0f32;
                for ik in 0..dk {
                    out_v += row[ik] * q_norm[ik];
                }
                st.gdp_o[h * dv + iv] = out_v;
            }

            // RMSNormGated(norm_before_gate = False, group_size = dv, activation = silu):
            // out = RMSNorm(o * silu(gate)) * o_norm_w
            let mut ss = 0.0f32;
            for iv in 0..dv {
                let idx = h * dv + iv;
                let z = st.gdp_o[idx] * silu(st.gdp_gate[idx]);
                st.gdp_o[idx] = z;
                ss += z * z;
            }
            let inv_rms = 1.0 / (ss / dv as f32 + cfg.norm_eps).sqrt();
            for iv in 0..dv {
                let idx = h * dv + iv;
                st.gdp_o[idx] = st.gdp_o[idx] * inv_rms * gdp.o_norm_w[idx];
            }
        }

        linear_cpu(&self.store, &gdp.wo, &st.gdp_o, &mut st.mixer_out, pool);
    }

    fn run_dsa_cpu(
        &self,
        st: &mut NemoChonkCpuState,
        pool: &ThreadPool,
        dsa_slot: usize,
        pos: usize,
        dsa: &DsaMixerWeights,
    ) {
        let cfg = &self.cfg;
        let nh = cfg.n_heads;
        let hd = cfg.head_dim;
        let seq_len = pos + 1;

        linear_cpu(&self.store, &dsa.wq, &st.x_norm, &mut st.dsa_q, pool);
        linear_cpu(&self.store, &dsa.wk, &st.x_norm, &mut st.dsa_k, pool);
        linear_cpu(&self.store, &dsa.wv, &st.x_norm, &mut st.dsa_v, pool);

        let ds = &mut st.dsa[dsa_slot];
        ds.k_cache[pos * hd..(pos + 1) * hd].copy_from_slice(&st.dsa_k);
        ds.v_cache[pos * hd..(pos + 1) * hd].copy_from_slice(&st.dsa_v);

        // Update indexer key cache; only run top-k selection when seq_len > dsa_topk.
        let mut selected: Vec<usize> = Vec::new();
        if let Some(ref idx) = dsa.indexer {
            let ihd = cfg.dsa_head_dim;
            let inh = cfg.dsa_n_heads;
            // Always update k_norm(wk(x_norm)) in indexer cache for future tokens.
            linear_cpu(&self.store, &idx.wk, &st.x_norm, &mut st.idx_k, pool);
            layer_norm_slice(
                &mut ds.idx_k_cache[pos * ihd..(pos + 1) * ihd],
                &st.idx_k,
                &idx.k_norm_w,
                &idx.k_norm_b,
                cfg.dsa_norm_eps,
            );
            if seq_len > cfg.dsa_topk {
                layer_norm_slice(
                    &mut st.idx_q_in,
                    &st.x_norm,
                    &idx.q_input_norm_w,
                    &idx.q_input_norm_b,
                    cfg.dsa_norm_eps,
                );
                linear_cpu(&self.store, &idx.wq_b, &st.idx_q_in, &mut st.idx_q, pool);
                linear_cpu(&self.store, &idx.weights_proj, &st.x_norm, &mut st.idx_w, pool);
                let w_scale = (ihd as f32).powf(-0.5) * (inh as f32).powf(-0.5);
                let mut scores: Vec<(f32, usize)> = Vec::with_capacity(seq_len);
                for j in 0..seq_len {
                    let kj = &ds.idx_k_cache[j * ihd..(j + 1) * ihd];
                    let mut sc = 0.0f32;
                    for h in 0..inh {
                        let qh = &st.idx_q[h * ihd..(h + 1) * ihd];
                        let mut dot = 0.0f32;
                        for d in 0..ihd {
                            dot += qh[d] * kj[d];
                        }
                        if dot > 0.0 {
                            sc += (st.idx_w[h] * w_scale) * dot;
                        }
                    }
                    scores.push((sc, j));
                }
                scores.select_nth_unstable_by(cfg.dsa_topk, |a, b| {
                    b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                });
                selected.extend(scores[..cfg.dsa_topk].iter().map(|&(_, j)| j));
                selected.sort_unstable();
            }
        }

        // NoPE MQA attention (16 Q heads, 1 KV head, scale = 1/sqrt(head_dim)).
        let scale = (hd as f32).powf(-0.5);
        st.dsa_o.fill(0.0);
        for h in 0..nh {
            let qh = &st.dsa_q[h * hd..(h + 1) * hd];
            let oh = &mut st.dsa_o[h * hd..(h + 1) * hd];
            let mut max_s = f32::NEG_INFINITY;
            let mut sum_e = 0.0f32;

            if selected.is_empty() {
                for j in 0..seq_len {
                    let kj = &ds.k_cache[j * hd..(j + 1) * hd];
                    let vj = &ds.v_cache[j * hd..(j + 1) * hd];
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += qh[d] * kj[d];
                    }
                    let s = dot * scale;
                    if s > max_s {
                        let rescale = (max_s - s).exp();
                        sum_e = sum_e * rescale + 1.0;
                        for d in 0..hd {
                            oh[d] = oh[d] * rescale + vj[d];
                        }
                        max_s = s;
                    } else {
                        let p = (s - max_s).exp();
                        sum_e += p;
                        for d in 0..hd {
                            oh[d] += p * vj[d];
                        }
                    }
                }
            } else {
                for &j in &selected {
                    let kj = &ds.k_cache[j * hd..(j + 1) * hd];
                    let vj = &ds.v_cache[j * hd..(j + 1) * hd];
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += qh[d] * kj[d];
                    }
                    let s = dot * scale;
                    if s > max_s {
                        let rescale = (max_s - s).exp();
                        sum_e = sum_e * rescale + 1.0;
                        for d in 0..hd {
                            oh[d] = oh[d] * rescale + vj[d];
                        }
                        max_s = s;
                    } else {
                        let p = (s - max_s).exp();
                        sum_e += p;
                        for d in 0..hd {
                            oh[d] += p * vj[d];
                        }
                    }
                }
            }
            let inv = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
            for d in 0..hd {
                oh[d] *= inv;
            }
        }

        linear_cpu(&self.store, &dsa.wo, &st.dsa_o, &mut st.mixer_out, pool);
    }
}

#[cfg(test)]
pub(crate) mod test_helpers {
    use super::*;
    use std::io::Write;

    struct StWriter {
        entries: Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
    }

    impl StWriter {
        fn new() -> Self {
            Self {
                entries: Vec::new(),
            }
        }
        fn push_bf16(&mut self, name: impl Into<String>, shape: Vec<usize>, vals: &[f32]) {
            let mut bytes = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                bytes.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
            self.entries.push((name.into(), "BF16", shape, bytes));
        }
        fn push_f32(&mut self, name: impl Into<String>, shape: Vec<usize>, vals: &[f32]) {
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            self.entries.push((name.into(), "F32", shape, bytes));
        }
        fn push_u8(&mut self, name: impl Into<String>, shape: Vec<usize>, bytes: Vec<u8>) {
            self.entries.push((name.into(), "U8", shape, bytes));
        }
        fn write_to(&self, path: &Path) {
            let mut hdr = String::from("{");
            let mut off = 0usize;
            for (idx, (name, dtype, shape, bytes)) in self.entries.iter().enumerate() {
                if idx > 0 {
                    hdr.push(',');
                }
                let end = off + bytes.len();
                let sh: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
                hdr.push_str(&format!(
                    "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{off},{end}]}}",
                    sh.join(",")
                ));
                off = end;
            }
            hdr.push('}');
            while hdr.len() % 8 != 0 {
                hdr.push(' ');
            }
            let hb = hdr.as_bytes();
            let mut f = std::fs::File::create(path).unwrap();
            f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
            f.write_all(hb).unwrap();
            for (_, _, _, bytes) in &self.entries {
                f.write_all(bytes).unwrap();
            }
        }
    }

    fn det_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((s >> 40) as f32) / ((1u32 << 24) as f32) - 0.5;
                u * scale
            })
            .collect()
    }

    fn det_u8(n: usize, seed: u64) -> Vec<u8> {
        let mut s = seed.wrapping_add(0xD1B5_4A32_D192_ED03);
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (s >> 56) as u8
            })
            .collect()
    }

    /// Build a complete synthetic NemoChonk checkpoint directory exercising ALL 4 block types:
    /// pattern `M-M*EME` (4 blocks: GDP+Dense, GDP-only, DSA+ShortcutMoE, GDP+ShortcutMoE)
    /// with realistic dimensions aligned to 32/64/128 for MXFP4 & Metal 4 parity tests!
    pub fn build_synthetic_nemochonk_dir(dir: &Path) {
        let _ = std::fs::remove_dir_all(dir);
        std::fs::create_dir_all(dir).unwrap();

        let dim = 64usize;
        let vocab = 272usize; // 16 special + 256 byte tokens
        let hidden_dim = 128usize;
        let n_heads = 4usize;
        let head_dim = 64usize; // DSA MQA
        let dsa_topk = 4usize; // small topk so sparse path triggers on seq_len > 4!
        let dsa_n_heads = 2usize;
        let dsa_head_dim = 32usize;
        let gdp_heads = 2usize;
        let gdp_dk = 32usize;
        let gdp_dv = 32usize;
        let gdp_nh = 3usize;
        let num_experts = 6usize;
        let top_k = 2usize;
        let exp_hidden = 64usize;
        let exp_latent = 32usize;
        let pattern = "M-M*EME";

        let params = format!(
            r#"{{
                "dim": {dim},
                "n_layers": 7,
                "head_dim": {head_dim},
                "hidden_dim": {hidden_dim},
                "n_heads": {n_heads},
                "n_kv_heads": 1,
                "norm_eps": 1e-5,
                "vocab_size": {vocab},
                "tied_embeddings": false,
                "max_position_embeddings": 128,
                "nope": "nope",
                "dsa": {{
                    "topk": {dsa_topk},
                    "n_heads": {dsa_n_heads},
                    "head_dim": {dsa_head_dim},
                    "norm_eps": 1e-6,
                    "sharing": "off,off,off,full,off,off,off"
                }},
                "moe": {{
                    "num_experts": {num_experts},
                    "num_experts_per_tok": {top_k},
                    "routed_scale": 3.16,
                    "expert_hidden_dim": {exp_hidden},
                    "num_shared_experts": 1,
                    "expert_latent_dim": {exp_latent},
                    "expert_latent_rms_norm": true,
                    "shortcut_moe_pos1": true,
                    "renorm_strategy": "NORMALIZED_SIGMOID",
                    "router_bias_space": "score"
                }},
                "hybrid_layer_pattern": "{pattern}",
                "ffn_type": "squared_relu",
                "squared_relu_tanh_clamp_scale": 16.0,
                "gdp": {{
                    "n_qk_heads": {gdp_heads},
                    "n_v_heads": {gdp_heads},
                    "qk_head_dim": {gdp_dk},
                    "v_head_dim": {gdp_dv},
                    "conv_kernel_size": 4,
                    "output_gate": "mamba2",
                    "decay": {{ "activation": "softplus", "lower_bound": null }},
                    "num_householder": {gdp_nh}
                }},
                "residual": {{
                    "wide_residual": {{
                        "num_residuals": 3,
                        "retention": {{ "init": 0.999, "max_forget": 0.1 }}
                    }}
                }}
            }}"#
        );
        std::fs::write(dir.join("params.json"), params).unwrap();

        // Minimal tekken.json (8 special tokens + 256 byte tokens = 264 vocab)
        let mut vocab_arr = Vec::new();
        const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for b in 0u8..=255 {
            let b64 = format!(
                "{}{}==",
                B64[(b >> 2) as usize] as char,
                B64[((b & 3) << 4) as usize] as char
            );
            vocab_arr.push(format!(r#"{{"rank":{b},"token_bytes":"{b64}"}}"#));
        }
        let tekken = format!(
            r#"{{
                "config": {{
                    "pattern": "\\p{{N}}{{1,3}}(?=(?:\\p{{N}}{{3}})*(?!\\p{{N}}))",
                    "default_vocab_size": {vocab},
                    "default_num_special_tokens": 16,
                    "version": "v15"
                }},
                "vocab": [{}],
                "special_tokens": [
                    {{"rank":0,"token_str":"<unk>","is_control":true}},
                    {{"rank":1,"token_str":"<s>","is_control":true}},
                    {{"rank":2,"token_str":"</s>","is_control":true}},
                    {{"rank":3,"token_str":"[INST]","is_control":true}},
                    {{"rank":4,"token_str":"[/INST]","is_control":true}},
                    {{"rank":5,"token_str":"[THINK]","is_control":true}},
                    {{"rank":6,"token_str":"[/THINK]","is_control":true}},
                    {{"rank":7,"token_str":"[TOOL_CALLS]","is_control":true}},
                    {{"rank":8,"token_str":"[ARGS]","is_control":true}},
                    {{"rank":9,"token_str":"[MODEL_SETTINGS]","is_control":true}},
                    {{"rank":10,"token_str":"[/MODEL_SETTINGS]","is_control":true}},
                    {{"rank":11,"token_str":"[SYSTEM_PROMPT]","is_control":true}},
                    {{"rank":12,"token_str":"[/SYSTEM_PROMPT]","is_control":true}},
                    {{"rank":13,"token_str":"[AVAILABLE_TOOLS]","is_control":true}},
                    {{"rank":14,"token_str":"[/AVAILABLE_TOOLS]","is_control":true}},
                    {{"rank":15,"token_str":"<pad>","is_control":true}}
                ]
            }}"#,
            vocab_arr.join(",")
        );
        std::fs::write(dir.join("tekken.json"), tekken).unwrap();

        // Split weights across 2 shards to exercise multi-shard zero-copy binding!
        let mut w0 = StWriter::new();
        let mut w1 = StWriter::new();
        let mut sd = 1u64;
        let mut next_seed = || {
            sd += 1;
            sd * 131
        };

        w0.push_bf16(
            "tok_embeddings.weight",
            vec![vocab, dim],
            &det_vec(vocab * dim, next_seed(), 0.2),
        );
        w1.push_bf16(
            "output.weight",
            vec![vocab, dim],
            &det_vec(vocab * dim, next_seed(), 0.2),
        );
        w1.push_bf16("wide_residual_readout.read_logit", vec![3], &[0.1, -0.2, 0.3]);
        w1.push_bf16("norm.weight", vec![dim], &vec![1.0f32; dim]);

        let (blocks, _, _, _, _) = parse_hybrid_blocks(pattern, Some("off,off,off,full,off,off,off")).unwrap();
        for blk in &blocks {
            let sw = if blk.block_idx < 2 { &mut w0 } else { &mut w1 };
            let m = blk.mixer_sublayer;
            sw.push_bf16(
                format!("layers.{m}.attention_connection.reader.read_logit"),
                vec![3],
                &det_vec(3, next_seed(), 1.0),
            );
            sw.push_bf16(
                format!("layers.{m}.attention_connection.writer.write_logit"),
                vec![3],
                &det_vec(3, next_seed(), 1.0),
            );
            sw.push_bf16(
                format!("layers.{m}.attention_connection.writer.discount.retention_logit"),
                vec![3],
                &det_vec(3, next_seed(), 2.0),
            );
            sw.push_bf16(
                format!("layers.{m}.attention_norm.weight"),
                vec![dim],
                &vec![1.0f32; dim],
            );

            match blk.mixer_kind {
                NemoMixerKind::Gdp => {
                    let qd = gdp_heads * gdp_dk;
                    let kd = gdp_heads * gdp_nh * gdp_dk;
                    let vd = gdp_heads * gdp_nh * gdp_dv;
                    let od = gdp_heads * gdp_dv;
                    sw.push_bf16(
                        format!("layers.{m}.attention.wq.weight"),
                        vec![qd, dim],
                        &det_vec(qd * dim, next_seed(), 0.25),
                    );
                    sw.push_bf16(
                        format!("layers.{m}.attention.wk.weight"),
                        vec![kd, dim],
                        &det_vec(kd * dim, next_seed(), 0.25),
                    );
                    sw.push_bf16(
                        format!("layers.{m}.attention.wv.weight"),
                        vec![vd, dim],
                        &det_vec(vd * dim, next_seed(), 0.25),
                    );
                    sw.push_bf16(
                        format!("layers.{m}.attention.wo_gate.weight"),
                        vec![od, dim],
                        &det_vec(od * dim, next_seed(), 0.25),
                    );
                    sw.push_bf16(
                        format!("layers.{m}.attention.wo.weight"),
                        vec![dim, od],
                        &det_vec(dim * od, next_seed(), 0.25),
                    );
                    sw.push_bf16(
                        format!("layers.{m}.attention.w_beta.weight"),
                        vec![gdp_heads * gdp_nh, dim],
                        &det_vec(gdp_heads * gdp_nh * dim, next_seed(), 0.3),
                    );
                    sw.push_bf16(
                        format!("layers.{m}.attention.w_decay.weight"),
                        vec![gdp_heads, dim],
                        &det_vec(gdp_heads * dim, next_seed(), 0.3),
                    );
                    sw.push_bf16(
                        format!("layers.{m}.attention.q_conv1d.weight"),
                        vec![qd, 4],
                        &det_vec(qd * 4, next_seed(), 0.5),
                    );
                    sw.push_bf16(
                        format!("layers.{m}.attention.k_conv1d.weight"),
                        vec![kd, 4],
                        &det_vec(kd * 4, next_seed(), 0.5),
                    );
                    sw.push_bf16(
                        format!("layers.{m}.attention.v_conv1d.weight"),
                        vec![vd, 4],
                        &det_vec(vd * 4, next_seed(), 0.5),
                    );
                    sw.push_bf16(
                        format!("layers.{m}.attention.decay.A_log"),
                        vec![gdp_heads],
                        &det_vec(gdp_heads, next_seed(), 0.5),
                    );
                    sw.push_bf16(
                        format!("layers.{m}.attention.decay.dt_bias"),
                        vec![gdp_heads],
                        &det_vec(gdp_heads, next_seed(), 0.5),
                    );
                    sw.push_bf16(
                        format!("layers.{m}.attention.o_norm.weight"),
                        vec![od],
                        &vec![1.0f32; od],
                    );
                }
                NemoMixerKind::Dsa => {
                    sw.push_bf16(
                        format!("layers.{m}.attention.wq.weight"),
                        vec![n_heads * head_dim, dim],
                        &det_vec(n_heads * head_dim * dim, next_seed(), 0.25),
                    );
                    sw.push_bf16(
                        format!("layers.{m}.attention.wk.weight"),
                        vec![head_dim, dim],
                        &det_vec(head_dim * dim, next_seed(), 0.25),
                    );
                    sw.push_bf16(
                        format!("layers.{m}.attention.wv.weight"),
                        vec![head_dim, dim],
                        &det_vec(head_dim * dim, next_seed(), 0.25),
                    );
                    sw.push_bf16(
                        format!("layers.{m}.attention.wo.weight"),
                        vec![dim, n_heads * head_dim],
                        &det_vec(dim * n_heads * head_dim, next_seed(), 0.25),
                    );
                    if blk.has_indexer {
                        sw.push_bf16(
                            format!("layers.{m}.attention.indexer.q_input_norm.weight"),
                            vec![dim],
                            &vec![1.0f32; dim],
                        );
                        sw.push_bf16(
                            format!("layers.{m}.attention.indexer.q_input_norm.bias"),
                            vec![dim],
                            &det_vec(dim, next_seed(), 0.05),
                        );
                        sw.push_bf16(
                            format!("layers.{m}.attention.indexer.wq_b.weight"),
                            vec![dsa_n_heads * dsa_head_dim, dim],
                            &det_vec(dsa_n_heads * dsa_head_dim * dim, next_seed(), 0.25),
                        );
                        sw.push_bf16(
                            format!("layers.{m}.attention.indexer.wk.weight"),
                            vec![dsa_head_dim, dim],
                            &det_vec(dsa_head_dim * dim, next_seed(), 0.25),
                        );
                        sw.push_bf16(
                            format!("layers.{m}.attention.indexer.weights_proj.weight"),
                            vec![dsa_n_heads, dim],
                            &det_vec(dsa_n_heads * dim, next_seed(), 0.5),
                        );
                        sw.push_bf16(
                            format!("layers.{m}.attention.indexer.k_norm.weight"),
                            vec![dsa_head_dim],
                            &vec![1.0f32; dsa_head_dim],
                        );
                        sw.push_bf16(
                            format!("layers.{m}.attention.indexer.k_norm.bias"),
                            vec![dsa_head_dim],
                            &det_vec(dsa_head_dim, next_seed(), 0.05),
                        );
                    }
                }
            }

            match blk.ffn_kind {
                NemoFfnKind::None => {}
                NemoFfnKind::Dense => {
                    let f = blk.ffn_sublayer.unwrap();
                    sw.push_bf16(
                        format!("layers.{f}.ffn_connection.reader.read_logit"),
                        vec![3],
                        &det_vec(3, next_seed(), 1.0),
                    );
                    sw.push_bf16(
                        format!("layers.{f}.ffn_connection.writer.write_logit"),
                        vec![3],
                        &det_vec(3, next_seed(), 1.0),
                    );
                    sw.push_bf16(
                        format!("layers.{f}.ffn_connection.writer.discount.retention_logit"),
                        vec![3],
                        &det_vec(3, next_seed(), 2.0),
                    );
                    sw.push_bf16(
                        format!("layers.{f}.ffn_norm.weight"),
                        vec![dim],
                        &vec![1.0f32; dim],
                    );
                    sw.push_bf16(
                        format!("layers.{f}.ffn.ffn.w1.weight"),
                        vec![hidden_dim, dim],
                        &det_vec(hidden_dim * dim, next_seed(), 0.25),
                    );
                    sw.push_bf16(
                        format!("layers.{f}.ffn.ffn.w2.weight"),
                        vec![dim, hidden_dim],
                        &det_vec(dim * hidden_dim, next_seed(), 0.25),
                    );
                }
                NemoFfnKind::MoE => {
                    // Stored under mixer sublayer `m`, matching real NemoChonk checkpoint!
                    sw.push_bf16(
                        format!("layers.{m}.ffn_connection.reader.read_logit"),
                        vec![3],
                        &det_vec(3, next_seed(), 1.0),
                    );
                    sw.push_bf16(
                        format!("layers.{m}.ffn_connection.writer.write_logit"),
                        vec![3],
                        &det_vec(3, next_seed(), 1.0),
                    );
                    sw.push_bf16(
                        format!("layers.{m}.ffn_connection.writer.discount.retention_logit"),
                        vec![3],
                        &det_vec(3, next_seed(), 2.0),
                    );
                    sw.push_bf16(
                        format!("layers.{m}.ffn_norm.weight"),
                        vec![dim],
                        &vec![1.0f32; dim],
                    );
                    sw.push_bf16(
                        format!("layers.{m}.shortcut_moe_reader.read_logit"),
                        vec![3],
                        &det_vec(3, next_seed(), 1.0),
                    );
                    sw.push_bf16(
                        format!("layers.{m}.shortcut_moe_pre_norm.weight"),
                        vec![dim],
                        &vec![1.0f32; dim],
                    );
                    sw.push_bf16(
                        format!("layers.{m}.gate.weight"),
                        vec![num_experts, dim],
                        &det_vec(num_experts * dim, next_seed(), 0.5),
                    );
                    sw.push_f32(
                        format!("layers.{m}.router_biases"),
                        vec![num_experts],
                        &det_vec(num_experts, next_seed(), 0.2),
                    );
                    sw.push_bf16(
                        format!("layers.{m}.routed_expert_down_proj.weight"),
                        vec![exp_latent, dim],
                        &det_vec(exp_latent * dim, next_seed(), 0.25),
                    );
                    sw.push_bf16(
                        format!("layers.{m}.routed_expert_norm.weight"),
                        vec![exp_latent],
                        &vec![1.0f32; exp_latent],
                    );
                    sw.push_bf16(
                        format!("layers.{m}.routed_expert_up_proj.weight"),
                        vec![dim, exp_latent],
                        &det_vec(dim * exp_latent, next_seed(), 0.25),
                    );
                    sw.push_bf16(
                        format!("layers.{m}.shared_experts.w1.weight"),
                        vec![exp_hidden, dim],
                        &det_vec(exp_hidden * dim, next_seed(), 0.25),
                    );
                    sw.push_bf16(
                        format!("layers.{m}.shared_experts.w2.weight"),
                        vec![dim, exp_hidden],
                        &det_vec(dim * exp_hidden, next_seed(), 0.25),
                    );
                    for e in 0..num_experts {
                        // Put half the experts in shard 0 and half in shard 1 to verify cross-shard MoE!
                        let ew = if e % 2 == 0 { &mut w0 } else { &mut w1 };
                        ew.push_u8(
                            format!("layers.{m}.experts.{e}.w1.weight"),
                            vec![exp_hidden, exp_latent / 2],
                            det_u8(exp_hidden * (exp_latent / 2), next_seed()),
                        );
                        ew.push_u8(
                            format!("layers.{m}.experts.{e}.w1.weight_scale"),
                            vec![exp_hidden, exp_latent / 32],
                            vec![122u8; exp_hidden * (exp_latent / 32)],
                        );
                        ew.push_u8(
                            format!("layers.{m}.experts.{e}.w2.weight"),
                            vec![exp_latent, exp_hidden / 2],
                            det_u8(exp_latent * (exp_hidden / 2), next_seed()),
                        );
                        ew.push_u8(
                            format!("layers.{m}.experts.{e}.w2.weight_scale"),
                            vec![exp_latent, exp_hidden / 32],
                            vec![122u8; exp_latent * (exp_hidden / 32)],
                        );
                    }
                }
            }
        }

        w0.write_to(&dir.join("consolidated-00001-of-00002.safetensors"));
        w1.write_to(&dir.join("consolidated-00002-of-00002.safetensors"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_nano_hybrid_pattern_exact_counts() {
        let pat = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
        let (blocks, ng, nd, nm, ndense) = parse_hybrid_blocks(pat, None).unwrap();
        assert_eq!(blocks.len(), 40);
        assert_eq!(ng, 32);
        assert_eq!(nd, 8);
        assert_eq!(nm, 28);
        assert_eq!(ndense, 4);
        assert_eq!(blocks[0].mixer_sublayer, 0);
        assert_eq!(blocks[0].ffn_sublayer, Some(1));
        assert_eq!(blocks[3].mixer_kind, NemoMixerKind::Dsa);
        assert_eq!(blocks[3].ffn_kind, NemoFfnKind::MoE);
        assert_eq!(blocks[3].mixer_sublayer, 5);
    }

    #[test]
    fn mxfp4_and_e8m0_decode_exact() {
        assert_eq!(e8m0_to_f32(127), 1.0);
        assert_eq!(e8m0_to_f32(128), 2.0);
        assert_eq!(e8m0_to_f32(120), 2.0f32.powi(-7));
        assert_eq!(e8m0_to_f32(0), 2.0f32.powi(-127));
        assert!((clamped_relu2(0.0, 16.0)).abs() < 1e-7);
        assert!((clamped_relu2(-3.0, 16.0)).abs() < 1e-7);
        let y = 16.0f32 * (2.0f32 / 16.0).tanh();
        assert!((clamped_relu2(2.0, 16.0) - y * y).abs() < 1e-6);
    }

    #[test]
    fn synthetic_nemochonk_cpu_loads_and_runs() {
        let dir = std::env::temp_dir().join("nanollama_syn_nemochonk_cpu");
        test_helpers::build_synthetic_nemochonk_dir(&dir);
        let w = NemoChonkWeights::load(&dir, Some(64), KvQuant::F16, false).unwrap();
        let mut st = NemoChonkCpuState::new(&w.cfg);
        let pool = ThreadPool::new(2);
        let mut logits = vec![0.0f32; w.cfg.vocab_size];
        // Run 8 tokens so DSA crosses dsa_topk=4 and exercises BOTH dense and sparse DSA paths!
        for (pos, &tok) in [1u32, 72, 101, 108, 108, 111, 33, 10].iter().enumerate() {
            w.forward_token_cpu(&mut st, &pool, tok, pos, &mut logits, pos == 7)
                .unwrap();
        }
        assert!(logits.iter().all(|v| v.is_finite()));
        assert!(logits.iter().any(|v| v.abs() > 1e-4));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
