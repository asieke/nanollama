//! Native Linux/CPU Qwen4Exp (`Qwen4-35B-A3B`) + PEFT LoRA inference engine for Omarchy.
//!
//! Zero external crate dependencies. Streams the 20B PLE n-gram embedding table directly
//! from NVMe via `mmap` (never forcing it resident in RAM), and runs all 40 layers
//! (30 Gated DeltaNet + 10 Qwen Sparse Attention + 256-expert MoE + Shared Expert +
//! 4-stream Hyper-Connections + rank 1..32 PEFT LoRA) on multi-core x86_64 SIMD.

use crate::gguf::{GgmlType, GgufFile, TensorInfo};
use crate::json::JsonValue as J;
use crate::model::{Activation, KvQuant, ModelConfig, RopeStyle};
use crate::pool::ThreadPool;
use crate::quant::{
    bf16_to_f32, dequantize_row, f16_to_f32, f32_to_f16, prefers_q8_0, prefers_q8_k,
    quantize_row_q8_0, quantize_row_q8_k, read_f16_le, BlockQ8K, BlockQ8_0,
};
use crate::simd::{
    axpy_f16, dot_f16_f32, dot_f32_slices, vec_dot_2rows, vec_dot_4rows, vec_dot_row,
    vec_dot_row_4tok, vec_dot_row_ntok, QuantInput,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

#[derive(Clone, Copy, Debug)]
pub struct TensorRef {
    pub shard: usize,
    pub offset: usize,
    pub ty: GgmlType,
    pub cols: usize,
    pub rows: usize,
    pub n_slices: usize,
    pub row_bytes: usize,
    pub slice_bytes: usize,
}

impl TensorRef {
    pub fn from_info(info: &TensorInfo) -> Self {
        let cols = info.dims[0];
        let rows = if info.n_dims >= 2 { info.dims[1] } else { 1 };
        let n_slices = if info.n_dims >= 3 { info.dims[2] } else { 1 };
        let row_bytes = info.ggml_type.row_bytes(cols);
        let slice_bytes = rows * row_bytes;
        Self {
            shard: info.shard_idx,
            offset: info.data_offset,
            ty: info.ggml_type,
            cols,
            rows,
            n_slices,
            row_bytes,
            slice_bytes,
        }
    }

    #[inline]
    pub fn row_slice<'a>(&self, gguf: &'a GgufFile, row: usize) -> &'a [u8] {
        let data = gguf.shard_data(self.shard);
        let start = self.offset + row * self.row_bytes;
        &data[start..start + self.row_bytes]
    }

    #[inline]
    pub fn expert_row_slice<'a>(&self, gguf: &'a GgufFile, expert: usize, row: usize) -> &'a [u8] {
        let data = gguf.shard_data(self.shard);
        let start = self.offset + expert * self.slice_bytes + row * self.row_bytes;
        &data[start..start + self.row_bytes]
    }

    #[inline]
    pub fn raw_bytes<'a>(&self, gguf: &'a GgufFile) -> &'a [u8] {
        let data = gguf.shard_data(self.shard);
        let len = self.n_slices * self.slice_bytes;
        &data[self.offset..self.offset + len]
    }
}

fn load_f32_vec(gguf: &GgufFile, info: &TensorInfo) -> Vec<f32> {
    let n: usize = info.dims[..info.n_dims].iter().product();
    let mut out = vec![0.0f32; n];
    let raw = gguf.tensor_bytes(info);
    match info.ggml_type {
        GgmlType::F32 => {
            for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(4)) {
                *dst = f32::from_le_bytes(chunk.try_into().unwrap());
            }
        }
        GgmlType::F16 => {
            for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *dst = read_f16_le(chunk);
            }
        }
        GgmlType::BF16 => {
            for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *dst = bf16_to_f32(u16::from_le_bytes(chunk.try_into().unwrap()));
            }
        }
        _ => {
            let cols = info.dims[0];
            let rows = n / cols.max(1);
            let rb = info.ggml_type.row_bytes(cols);
            for r in 0..rows {
                let _ = dequantize_row(
                    info.ggml_type,
                    &raw[r * rb..(r + 1) * rb],
                    &mut out[r * cols..(r + 1) * cols],
                );
            }
        }
    }
    out
}

#[inline]
fn fast_exp_f32(x: f32) -> f32 {
    // Cephes / Schraudolph-refined minimax exp(x) accurate to < 2e-7 over [-88, 88]
    let xc = x.clamp(-88.0, 88.0);
    const LN2_HI: f32 = 0.693359375;
    const LN2_LO: f32 = -2.12194440e-4;
    const LOG2E: f32 = 1.4426950408889634;
    let fx = (xc * LOG2E).round();
    let r = (xc - fx * LN2_HI) - fx * LN2_LO;
    let p = ((((1.9875691500e-4 * r + 1.3981999507e-3) * r + 8.3334519073e-3) * r
        + 4.1665795894e-2)
        * r
        + 1.6666665459e-1)
        * r
        + 5.0000001201e-1;
    let y = p * r * r + r + 1.0;
    let pow2n = f32::from_bits(((fx as i32 + 127) as u32) << 23);
    y * pow2n
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + fast_exp_f32(-x))
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + fast_exp_f32(-x))
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[inline]
fn gdn_row_step(m_row: &mut [f32], k: &[f32], q: &[f32], decay: f32, beta: f32, v_j: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") && m_row.len() == 128 {
            return unsafe { gdn_row_step_128_avx512(m_row, k, q, decay, beta, v_j) };
        }
    }
    let s = m_row.len();
    let mut pred = 0.0f32;
    for c in 0..s {
        let mv = m_row[c] * decay;
        m_row[c] = mv;
        pred += mv * k[c];
    }
    let delta_j = (v_j - pred) * beta;
    let mut oj = 0.0f32;
    for c in 0..s {
        let mv = m_row[c] + delta_j * k[c];
        m_row[c] = mv;
        oj += mv * q[c];
    }
    oj
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn gdn_row_step_128_avx512(
    m_row: &mut [f32],
    k: &[f32],
    q: &[f32],
    decay: f32,
    beta: f32,
    v_j: f32,
) -> f32 {
    use std::arch::x86_64::*;
    let mp = m_row.as_mut_ptr();
    let kp = k.as_ptr();
    let qp = q.as_ptr();
    let vdec = _mm512_set1_ps(decay);
    // Keep all 128 floats of m_row in 8 ZMM registers — ZERO intermediate DRAM store/reload!
    let mut m0 = _mm512_mul_ps(_mm512_loadu_ps(mp), vdec);
    let mut m1 = _mm512_mul_ps(_mm512_loadu_ps(mp.add(16)), vdec);
    let mut m2 = _mm512_mul_ps(_mm512_loadu_ps(mp.add(32)), vdec);
    let mut m3 = _mm512_mul_ps(_mm512_loadu_ps(mp.add(48)), vdec);
    let mut m4 = _mm512_mul_ps(_mm512_loadu_ps(mp.add(64)), vdec);
    let mut m5 = _mm512_mul_ps(_mm512_loadu_ps(mp.add(80)), vdec);
    let mut m6 = _mm512_mul_ps(_mm512_loadu_ps(mp.add(96)), vdec);
    let mut m7 = _mm512_mul_ps(_mm512_loadu_ps(mp.add(112)), vdec);

    let k0 = _mm512_loadu_ps(kp);
    let k1 = _mm512_loadu_ps(kp.add(16));
    let k2 = _mm512_loadu_ps(kp.add(32));
    let k3 = _mm512_loadu_ps(kp.add(48));
    let k4 = _mm512_loadu_ps(kp.add(64));
    let k5 = _mm512_loadu_ps(kp.add(80));
    let k6 = _mm512_loadu_ps(kp.add(96));
    let k7 = _mm512_loadu_ps(kp.add(112));

    let p0 = _mm512_fmadd_ps(m0, k0, _mm512_mul_ps(m1, k1));
    let p1 = _mm512_fmadd_ps(m2, k2, _mm512_mul_ps(m3, k3));
    let p2 = _mm512_fmadd_ps(m4, k4, _mm512_mul_ps(m5, k5));
    let p3 = _mm512_fmadd_ps(m6, k6, _mm512_mul_ps(m7, k7));
    let pred = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(p0, p1), _mm512_add_ps(p2, p3)));

    let vdel = _mm512_set1_ps((v_j - pred) * beta);
    m0 = _mm512_fmadd_ps(vdel, k0, m0);
    m1 = _mm512_fmadd_ps(vdel, k1, m1);
    m2 = _mm512_fmadd_ps(vdel, k2, m2);
    m3 = _mm512_fmadd_ps(vdel, k3, m3);
    m4 = _mm512_fmadd_ps(vdel, k4, m4);
    m5 = _mm512_fmadd_ps(vdel, k5, m5);
    m6 = _mm512_fmadd_ps(vdel, k6, m6);
    m7 = _mm512_fmadd_ps(vdel, k7, m7);

    _mm512_storeu_ps(mp, m0);
    _mm512_storeu_ps(mp.add(16), m1);
    _mm512_storeu_ps(mp.add(32), m2);
    _mm512_storeu_ps(mp.add(48), m3);
    _mm512_storeu_ps(mp.add(64), m4);
    _mm512_storeu_ps(mp.add(80), m5);
    _mm512_storeu_ps(mp.add(96), m6);
    _mm512_storeu_ps(mp.add(112), m7);

    let o0 = _mm512_fmadd_ps(m0, _mm512_loadu_ps(qp), _mm512_mul_ps(m1, _mm512_loadu_ps(qp.add(16))));
    let o1 = _mm512_fmadd_ps(m2, _mm512_loadu_ps(qp.add(32)), _mm512_mul_ps(m3, _mm512_loadu_ps(qp.add(48))));
    let o2 = _mm512_fmadd_ps(m4, _mm512_loadu_ps(qp.add(64)), _mm512_mul_ps(m5, _mm512_loadu_ps(qp.add(80))));
    let o3 = _mm512_fmadd_ps(m6, _mm512_loadu_ps(qp.add(96)), _mm512_mul_ps(m7, _mm512_loadu_ps(qp.add(112))));
    _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(o0, o1), _mm512_add_ps(o2, o3)))
}

#[inline]
fn rms_norm_into(x: &[f32], w: &[f32], out: &mut [f32], eps: f32) {
    let ss = dot_f32_slices(x, x);
    let inv = 1.0 / (ss / (x.len() as f32) + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * w[i];
    }
}

#[inline]
fn rms_norm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let ss = dot_f32_slices(x, x);
    let inv = 1.0 / (ss / (x.len() as f32) + eps).sqrt();
    for i in 0..x.len() {
        x[i] *= inv * w[i];
    }
}

#[inline]
fn apply_neox_rope(x: &mut [f32], pos: usize, rope_dim: usize, theta: f32) {
    let half = rope_dim / 2;
    let p = pos as f32;
    for i in 0..half {
        let freq = theta.powf(-(2.0 * i as f32) / (rope_dim as f32));
        let ang = p * freq;
        let (s, c) = ang.sin_cos();
        let x0 = x[i];
        let x1 = x[i + half];
        x[i] = x0 * c - x1 * s;
        x[i + half] = x0 * s + x1 * c;
    }
}

// ============================================================================
// PEFT LoRA for Qwen4-35B-A3B (CPU)
// ============================================================================

pub struct CpuLoraProjection {
    pub a: Vec<f32>, // [experts, rank, width]
    pub b: Vec<f32>, // [experts, rows, rank]
    pub rank: usize,
    pub width: usize,
    pub rows: usize,
    pub scale: f32,
}

impl CpuLoraProjection {
    #[inline]
    pub fn add_dense(&self, x: &[f32], dst: &mut [f32]) {
        let mut h = [0.0f32; 32];
        for r in 0..self.rank {
            let a_row = &self.a[r * self.width..(r + 1) * self.width];
            h[r] = dot_f32_slices(a_row, x) * self.scale;
        }
        let r = self.rank;
        for row in 0..self.rows {
            let b_row = &self.b[row * r..(row + 1) * r];
            let mut acc = 0.0f32;
            for k in 0..r {
                acc += b_row[k] * h[k];
            }
            dst[row] += acc;
        }
    }

    #[inline]
    pub fn add_expert(&self, expert: usize, weight: f32, x: &[f32], dst: &mut [f32]) {
        let r = self.rank;
        let a_base = expert * r * self.width;
        let b_base = expert * self.rows * r;
        let mut h = [0.0f32; 32];
        let eff_scale = self.scale * weight;
        for k in 0..r {
            let a_row = &self.a[a_base + k * self.width..a_base + (k + 1) * self.width];
            h[k] = dot_f32_slices(a_row, x) * eff_scale;
        }
        for row in 0..self.rows {
            let b_row = &self.b[b_base + row * r..b_base + (row + 1) * r];
            let mut acc = 0.0f32;
            for k in 0..r {
                acc += b_row[k] * h[k];
            }
            dst[row] += acc;
        }
    }
}

#[derive(Default)]
pub struct CpuLoraLayer {
    pub mixer: Option<CpuLoraProjection>,
    pub shared: Option<CpuLoraProjection>,
    pub routed: Option<CpuLoraProjection>,
}

fn lora_number(v: &J) -> Result<usize, String> {
    v.as_f64()
        .filter(|x| *x >= 0. && x.fract() == 0. && *x <= u32::MAX as f64)
        .map(|x| x as usize)
        .ok_or_else(|| "invalid LoRA integer".into())
}

fn lora_pair(v: Option<&[J]>) -> Result<[usize; 2], String> {
    let Some([a, b]) = v else {
        return Err("expected LoRA matrix or offset pair".into());
    };
    Ok([lora_number(a)?, lora_number(b)?])
}

fn lora_tensor_values(meta: &J, data: &[u8], expected: [usize; 2]) -> Result<Vec<f32>, String> {
    if lora_pair(meta.get_array("shape"))? != expected {
        return Err(format!("expected LoRA shape {expected:?}"));
    }
    let [lo, hi] = lora_pair(meta.get_array("data_offsets"))?;
    let bytes = data.get(lo..hi).ok_or("invalid LoRA data offsets")?;
    let ty = meta.get_str("dtype").ok_or("missing LoRA dtype")?;
    let stride = match ty {
        "F32" => 4,
        "F16" | "BF16" => 2,
        _ => return Err(format!("unsupported LoRA dtype {ty}")),
    };
    if bytes.len() != expected[0] * expected[1] * stride {
        return Err("wrong LoRA tensor size".into());
    }
    let values: Vec<_> = bytes
        .chunks_exact(stride)
        .map(|x| match ty {
            "F32" => f32::from_le_bytes(x.try_into().unwrap()),
            "F16" => read_f16_le(x),
            _ => bf16_to_f32(u16::from_le_bytes(x.try_into().unwrap())),
        })
        .collect();
    if !values.iter().all(|x| x.is_finite()) {
        return Err("nonfinite LoRA tensor".into());
    }
    Ok(values)
}

fn lora_factors(file: &[u8]) -> Result<(BTreeMap<String, [J; 2]>, &[u8]), String> {
    let len = u64::from_le_bytes(
        file.get(..8)
            .ok_or("short safetensors")?
            .try_into()
            .unwrap(),
    ) as usize;
    if len > 16 << 20 || len > file.len() - 8 {
        return Err("invalid safetensors header length".into());
    }
    let (header, data) = file[8..].split_at(len);
    let J::Object(items) =
        J::parse(std::str::from_utf8(header).map_err(|_| "invalid safetensors UTF-8")?)?
    else {
        return Err("bad safetensors header".into());
    };
    let mut pairs = BTreeMap::new();
    let mut spans = Vec::new();
    for (name, v) in items {
        if name == "__metadata__" {
            continue;
        }
        let (key, idx) = if let Some(k) = name.strip_suffix(".lora_A.weight") {
            (k, 0)
        } else if let Some(k) = name.strip_suffix(".lora_B.weight") {
            (k, 1)
        } else {
            return Err(format!("unsupported LoRA tensor {name}"));
        };
        let p = pairs.entry(key.to_owned()).or_insert([J::Null, J::Null]);
        if p[idx] != J::Null {
            return Err(format!("duplicate LoRA entry {name}"));
        }
        spans.push(lora_pair(v.get_array("data_offsets"))?);
        p[idx] = v;
    }
    spans.sort_unstable();
    let mut end = 0;
    for [lo, hi] in spans {
        if lo != end || hi <= lo {
            return Err("overlap or gap in LoRA data".into());
        }
        end = hi;
    }
    if end != data.len() || pairs.is_empty() || pairs.values().any(|v| v.contains(&J::Null)) {
        return Err("empty, truncated or incomplete LoRA pairs".into());
    }
    Ok((pairs, data))
}

fn lora_pack_b(b: Vec<f32>, experts: usize) -> Vec<f32> {
    if experts == 1 {
        return b;
    }
    let stride = b.len() / experts;
    let mut out = vec![0.0f32; b.len()];
    for (i, v) in b.into_iter().enumerate() {
        out[(i % experts) * stride + i / experts] = v;
    }
    out
}

fn lora_pack_gdn(a: &mut [f32]) {
    for row in a.chunks_exact_mut(4096) {
        let hf = row.to_vec();
        for (head, dst) in row.chunks_exact_mut(128).enumerate() {
            let start = (head % 16 * 2 + head / 16) * 128;
            dst.copy_from_slice(&hf[start..start + 128]);
        }
    }
}

fn lora_config(c: &J, strength: f32) -> Result<(usize, f32), String> {
    if c.get_str("peft_type") != Some("LORA")
        || c.get_str("base_model_name_or_path") != Some("Qwen/Qwen4-35B-A3B")
    {
        return Err("expected a PEFT LoRA for Qwen/Qwen4-35B-A3B".into());
    }
    for key in [
        "use_dora",
        "use_rslora",
        "fan_in_fan_out",
        "lora_bias",
        "use_bdlora",
        "use_qalora",
    ] {
        if c.get_bool(key) == Some(true) {
            return Err(format!("unsupported LoRA option {key}"));
        }
    }
    for key in [
        "rank_pattern",
        "alpha_pattern",
        "layer_replication",
        "modules_to_save",
        "alora_invocation_tokens",
    ] {
        match c.get(key) {
            None | Some(J::Null) => (),
            Some(J::Object(v)) if v.is_empty() => (),
            _ => return Err(format!("unsupported LoRA option {key}")),
        }
    }
    if c.get_str("bias").unwrap_or("none") != "none" {
        return Err("LoRA bias not supported".into());
    }
    let rank = lora_number(c.get("r").ok_or("missing LoRA rank")?)?;
    let alpha = c.get_f64("lora_alpha").ok_or("missing lora_alpha")? as f32;
    let scale = strength * alpha / rank as f32;
    if !(1..=32).contains(&rank) || !scale.is_finite() || alpha <= 0. {
        return Err("expected LoRA rank 1..32 and finite scaling".into());
    }
    Ok((rank, scale))
}

// ============================================================================
// Architecture Weights
// ============================================================================

pub struct HcMixWeights {
    pub norm: Vec<f32>, // [hc_mult * n_embd]
    pub down_inject: Option<TensorRef>,
    pub down: Option<TensorRef>,
    pub inject: Option<TensorRef>,
    pub up: TensorRef,
}

pub struct PleConfig {
    pub table: TensorRef,
    pub scale: f32,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub conv_kernel: usize,
    pub eos_token_id: u32,
    pub mult: [u64; 4],
    pub head_offsets: [u32; 16],
    pub head_vocab_sizes: [u32; 16],
}

pub struct PleLayerWeights {
    pub key: TensorRef,
    pub value: TensorRef,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    pub conv1d: Vec<f32>, // [hc_dim * conv_kernel]
}

pub struct QsaWeights {
    pub q_proj: TensorRef,
    pub k_proj: TensorRef,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub n_idx_h: usize,
    pub idx_dim: usize,
    pub kpool: usize,
    pub top_k: usize,
    pub qsa_layer_idx: usize,
}

pub enum Qwen4Mixer {
    GatedDeltaNet {
        wqkv: TensorRef,
        wgate: TensorRef,
        ssm_ba: Option<TensorRef>,
        ssm_ba_mode: u32,
        ssm_beta: Option<TensorRef>,
        ssm_alpha: Option<TensorRef>,
        ssm_conv1d: Vec<f32>,
        ssm_dt_bias: Vec<f32>,
        ssm_a: Vec<f32>,
        ssm_norm: Vec<f32>,
        ssm_out: TensorRef,
        num_k_heads: usize,
        num_v_heads: usize,
        s_v: usize,
        d_conv: usize,
        gdn_layer_idx: usize,
    },
    Attention {
        wq: TensorRef,
        wk: TensorRef,
        wv: TensorRef,
        wo: TensorRef,
        q_norm: Option<Vec<f32>>,
        k_norm: Option<Vec<f32>>,
        n_head: usize,
        n_head_kv: usize,
        head_dim: usize,
        rope_dim: usize,
        rope_theta: f32,
        attn_scale: f32,
        kv_layer_idx: usize,
        qsa: Option<QsaWeights>,
    },
}

pub struct Qwen4Moe {
    pub gate_inp: TensorRef,
    pub gate_exps: TensorRef,
    pub up_exps: Option<TensorRef>,
    pub down_exps: TensorRef,
    pub n_expert: usize,
    pub k_used: usize,
    pub n_ff_exp: usize,
    pub w_scale: f32,
    pub shexp_gate_inp: Vec<f32>,
    pub shexp_gate: TensorRef,
    pub shexp_up: TensorRef,
    pub shexp_down: TensorRef,
    pub n_ff_shexp: usize,
}

pub struct Qwen4Layer {
    pub ple: Option<PleLayerWeights>,
    pub hc_attn: HcMixWeights,
    pub mixer: Qwen4Mixer,
    pub hc_ffn: HcMixWeights,
    pub moe: Qwen4Moe,
    pub adapter: Option<Box<CpuLoraLayer>>,
}

pub struct MtpWeights {
    pub enorm: Vec<f32>,
    pub hnorm: Vec<f32>,
    pub eh_proj: TensorRef,
    pub hc_head: HcMixWeights,
    pub draft_head: Option<TensorRef>,
    pub layer: Qwen4Layer,
}

pub struct Qwen4CpuEngine {
    pub cfg: ModelConfig,
    pub n_embd: usize,
    pub vocab_size: usize,
    pub rms_eps: f32,
    pub hc_mult: usize,
    pub hc_low_rank: usize,
    pub token_embd: TensorRef,
    pub output_weight: TensorRef,
    pub hc_head: HcMixWeights,
    pub ple_cfg: Option<PleConfig>,
    pub layers: Vec<Qwen4Layer>,
    pub mtp: Option<MtpWeights>,
    pub n_gdn_layers: usize,
    pub n_kv_layers: usize,
    pub n_qsa_layers: usize,
    pub gdn_conv_dim: usize,
    pub gdn_d_conv: usize,
    pub gdn_num_v_heads: usize,
    pub gdn_s_v: usize,
    pub kv_n_head: usize,
    pub kv_head_dim: usize,
    pub qsa_idx_dim: usize,
    pub qsa_kpool: usize,
}

// ============================================================================
// Runtime State
// ============================================================================

pub const MTP_MAX_K: usize = 6;

pub struct MtpCpuState {
    pub pending_h: Vec<f32>,         // [hc_dim]
    pub eh_in: Vec<f32>,             // [2 * n_embd]
    pub eh_q8_0: Vec<BlockQ8_0>,     // [(2 * n_embd) / 32]
    pub eh_q8_k: Vec<BlockQ8K>,      // [(2 * n_embd) / 256]
    pub draft_res_hc: Vec<f32>,      // [hc_dim]
    pub draft_logits: Vec<f32>,      // [vocab_size]
    pub verify_logits: Vec<f32>,     // [(MTP_MAX_K + 1) * vocab_size]
    pub verify_h: Vec<f32>,          // [(MTP_MAX_K + 1) * hc_dim]
    pub snap_gdn_conv: Vec<f32>,     // [gdn_conv_state.len()]
    pub snap_gdn_ssm: Vec<f32>,      // [gdn_ssm_state.len()]
    pub snap_ple_prev: [u32; 2],
    pub snap_ple_conv: Vec<f32>,     // [ple_conv_state.len()]
    pub catchup_toks: Vec<u32>,
    pub catchup_h: Vec<f32>,         // [MTP_MAX_K * hc_dim]
    pub catchup_pos: usize,
    pub verified_queue: std::collections::VecDeque<u32>,
    pub total_drafts: u64,
    pub total_accepted: u64,
    pub total_rounds: u64,
}

impl MtpCpuState {
    pub fn new(eng: &Qwen4CpuEngine, gdn_conv_len: usize, gdn_ssm_len: usize, ple_conv_len: usize) -> Self {
        let hc_dim = eng.hc_mult * eng.n_embd;
        let eh_k = 2 * eng.n_embd;
        Self {
            pending_h: vec![0.0; hc_dim],
            eh_in: vec![0.0; eh_k],
            eh_q8_0: vec![BlockQ8_0::default(); (eh_k + 31) / 32],
            eh_q8_k: vec![BlockQ8K::default(); (eh_k + 255) / 256],
            draft_res_hc: vec![0.0; hc_dim],
            draft_logits: vec![0.0; eng.vocab_size],
            verify_logits: vec![0.0; (MTP_MAX_K + 1) * eng.vocab_size],
            verify_h: vec![0.0; (MTP_MAX_K + 1) * hc_dim],
            snap_gdn_conv: vec![0.0; gdn_conv_len],
            snap_gdn_ssm: vec![0.0; gdn_ssm_len],
            snap_ple_prev: [u32::MAX, u32::MAX],
            snap_ple_conv: vec![0.0; ple_conv_len],
            catchup_toks: Vec::with_capacity(MTP_MAX_K + 1),
            catchup_h: vec![0.0; (MTP_MAX_K + 1) * hc_dim],
            catchup_pos: 0,
            verified_queue: std::collections::VecDeque::with_capacity(MTP_MAX_K + 2),
            total_drafts: 0,
            total_accepted: 0,
            total_rounds: 0,
        }
    }

    pub fn clear(&mut self) {
        self.pending_h.fill(0.0);
        self.catchup_toks.clear();
        self.catchup_pos = 0;
        self.verified_queue.clear();
    }
}

pub struct Qwen4CpuState {
    pub max_seq_len: usize,
    pub mtp: Option<MtpCpuState>,
    // PLE state
    pub ple_prev: [u32; 2],
    pub ple_conv_state: Vec<f32>, // [hist * hc_dim]
    // GDN state
    pub gdn_conv_state: Vec<f32>, // [n_gdn * gdn_conv_dim * (d_conv - 1)]
    pub gdn_ssm_state: Vec<f32>,  // [n_gdn * num_v_heads * s_v * s_v]
    // Attention F16 KV cache: [n_kv, max_seq_len, kv_n_head * kv_head_dim]
    pub k_cache: Vec<u16>,
    pub v_cache: Vec<u16>,
    // QSA indexer F16 caches
    pub qsa_k_raw_cache: Vec<u16>,  // [n_qsa, max_seq_len, idx_dim]
    pub qsa_k_pool_cache: Vec<u16>, // [n_qsa, max_blocks, idx_dim]
    // Reusable scratch buffers (zero per-token allocations)
    pub res_hc: Vec<f32>,
    pub hc_xn: Vec<f32>,
    pub hc_lo_inj: Vec<f32>,
    pub hc_lo: Vec<f32>,
    pub hc_inject: Vec<f32>,
    pub hc_gate: Vec<f32>,
    pub xb: Vec<f32>,
    pub xb2: Vec<f32>,
    pub ple_emb: Vec<f32>,
    pub ple_key: Vec<f32>,
    pub ple_val: Vec<f32>,
    pub ple_gated: Vec<f32>,
    pub ple_normed: Vec<f32>,
    pub qkv: Vec<f32>,
    pub z_buf: Vec<f32>,
    pub ba_buf: Vec<f32>,
    pub gdn_out: Vec<f32>,
    pub q_buf: Vec<f32>,
    pub k_buf: Vec<f32>,
    pub v_buf: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub qsa_k_raw: Vec<f32>,
    pub qsa_q_buf: Vec<f32>,
    pub qsa_scores: Vec<f32>,
    pub router_logits: Vec<f32>,
    pub exp_outs: Vec<f32>, // [16 * n_embd] per-expert outputs for single-barrier MoE
    pub shexp_gate_buf: Vec<f32>,
    pub shexp_up_buf: Vec<f32>,
    pub shexp_out: Vec<f32>,
    pub xq_8_0: Vec<BlockQ8_0>,
    pub xq_8_k: Vec<BlockQ8K>,
}

impl Qwen4CpuState {
    pub fn new(eng: &Qwen4CpuEngine) -> Self {
        let max_seq_len = eng.cfg.max_seq_len;
        let hc_dim = eng.hc_mult * eng.n_embd;
        let ple_hist = eng
            .ple_cfg
            .as_ref()
            .map(|p| (p.conv_kernel.saturating_sub(1)) * p.ngram_size)
            .unwrap_or(0);
        let ple_dim = eng
            .ple_cfg
            .as_ref()
            .map(|p| p.n_heads * p.head_dim)
            .unwrap_or(0);
        let max_blocks = if eng.qsa_kpool > 0 {
            (max_seq_len / eng.qsa_kpool).max(1)
        } else {
            0
        };
        let kv_dim = eng.kv_n_head * eng.kv_head_dim;
        let max_k = hc_dim.max(eng.n_embd).max(4096).max(ple_dim);
        let gdn_conv_len = eng.n_gdn_layers * eng.gdn_conv_dim * (eng.gdn_d_conv - 1);
        let gdn_ssm_len = eng.n_gdn_layers * eng.gdn_num_v_heads * eng.gdn_s_v * eng.gdn_s_v;
        let ple_conv_len = ple_hist * hc_dim;
        let mtp = if eng.mtp.is_some() {
            Some(MtpCpuState::new(eng, gdn_conv_len, gdn_ssm_len, ple_conv_len))
        } else {
            None
        };
        Self {
            max_seq_len,
            mtp,
            ple_prev: [u32::MAX, u32::MAX],
            ple_conv_state: vec![0.0; ple_conv_len],
            gdn_conv_state: vec![0.0; gdn_conv_len],
            gdn_ssm_state: vec![0.0; gdn_ssm_len],
            k_cache: vec![0u16; eng.n_kv_layers * max_seq_len * kv_dim],
            v_cache: vec![0u16; eng.n_kv_layers * max_seq_len * kv_dim],
            qsa_k_raw_cache: vec![0u16; eng.n_qsa_layers * max_seq_len * eng.qsa_idx_dim],
            qsa_k_pool_cache: vec![0u16; eng.n_qsa_layers * max_blocks * eng.qsa_idx_dim],
            res_hc: vec![0.0; hc_dim],
            hc_xn: vec![0.0; hc_dim],
            hc_lo_inj: vec![0.0; eng.hc_low_rank + eng.hc_mult],
            hc_lo: vec![0.0; eng.hc_low_rank],
            hc_inject: vec![0.0; eng.hc_mult],
            hc_gate: vec![0.0; hc_dim],
            xb: vec![0.0; eng.n_embd],
            xb2: vec![0.0; eng.n_embd],
            ple_emb: vec![0.0; ple_dim],
            ple_key: vec![0.0; hc_dim],
            ple_val: vec![0.0; eng.n_embd],
            ple_gated: vec![0.0; hc_dim],
            ple_normed: vec![0.0; hc_dim],
            qkv: vec![0.0; eng.gdn_conv_dim],
            z_buf: vec![0.0; eng.gdn_num_v_heads * eng.gdn_s_v],
            ba_buf: vec![0.0; 2 * eng.gdn_num_v_heads],
            gdn_out: vec![0.0; eng.gdn_num_v_heads * eng.gdn_s_v],
            q_buf: vec![0.0; 2 * eng.cfg.n_head * eng.kv_head_dim],
            k_buf: vec![0.0; kv_dim],
            v_buf: vec![0.0; kv_dim],
            attn_out: vec![0.0; eng.cfg.n_head * eng.kv_head_dim],
            qsa_k_raw: vec![0.0; eng.qsa_idx_dim.max(1)],
            qsa_q_buf: vec![0.0; 4 * eng.qsa_idx_dim.max(1)],
            qsa_scores: vec![0.0; max_blocks.max(1)],
            router_logits: vec![0.0; 256],
            exp_outs: vec![0.0; 16 * eng.n_embd],
            shexp_gate_buf: vec![0.0; 1024],
            shexp_up_buf: vec![0.0; 1024],
            shexp_out: vec![0.0; eng.n_embd],
            xq_8_0: vec![BlockQ8_0::default(); (max_k + 31) / 32],
            xq_8_k: vec![BlockQ8K::default(); (max_k + 255) / 256],
        }
    }

    pub fn clear(&mut self) {
        self.ple_prev = [u32::MAX, u32::MAX];
        self.ple_conv_state.fill(0.0);
        self.gdn_conv_state.fill(0.0);
        self.gdn_ssm_state.fill(0.0);
        self.k_cache.fill(0);
        self.v_cache.fill(0);
        self.qsa_k_raw_cache.fill(0);
        self.qsa_k_pool_cache.fill(0);
        if let Some(m) = self.mtp.as_mut() {
            m.clear();
        }
    }

    pub fn kv_cache_bytes(&self) -> usize {
        (self.k_cache.len()
            + self.v_cache.len()
            + self.qsa_k_raw_cache.len()
            + self.qsa_k_pool_cache.len())
            * 2
            + (self.gdn_conv_state.len() + self.gdn_ssm_state.len() + self.ple_conv_state.len())
                * 4
    }

    pub fn scratch_bytes(&self) -> usize {
        (self.res_hc.len()
            + self.hc_xn.len()
            + self.hc_lo_inj.len()
            + self.hc_lo.len()
            + self.hc_inject.len()
            + self.hc_gate.len()
            + self.xb.len()
            + self.xb2.len()
            + self.ple_emb.len()
            + self.ple_key.len()
            + self.ple_val.len()
            + self.ple_gated.len()
            + self.ple_normed.len()
            + self.qkv.len()
            + self.z_buf.len()
            + self.ba_buf.len()
            + self.gdn_out.len()
            + self.q_buf.len()
            + self.k_buf.len()
            + self.v_buf.len()
            + self.attn_out.len())
            * 4
    }
}

// ============================================================================
// Matvec Helper
// ============================================================================

#[inline]
fn prepare_quant_input<'a>(
    ty: GgmlType,
    x: &'a [f32],
    q8_0: &'a mut [BlockQ8_0],
    q8_k: &'a mut [BlockQ8K],
) -> QuantInput<'a> {
    if prefers_q8_k(ty) {
        let nb = x.len() / 256;
        quantize_row_q8_k(x, &mut q8_k[..nb]);
        QuantInput {
            f32: x,
            q8_0: &[],
            q8_k: &q8_k[..nb],
        }
    } else if prefers_q8_0(ty) {
        let nb = x.len() / 32;
        quantize_row_q8_0(x, &mut q8_0[..nb]);
        QuantInput {
            f32: x,
            q8_0: &q8_0[..nb],
            q8_k: &[],
        }
    } else {
        QuantInput {
            f32: x,
            q8_0: &[],
            q8_k: &[],
        }
    }
}

#[inline]
fn matvec_range(
    gguf: &GgufFile,
    w: &TensorRef,
    expert: usize,
    row_offset: usize,
    start: usize,
    end: usize,
    inp: QuantInput<'_>,
    out_slice: &mut [f32],
) {
    let data = gguf.shard_data(w.shard);
    let base = w.offset + expert * w.slice_bytes + row_offset * w.row_bytes;
    let rb = w.row_bytes;
    let ty = w.ty;
    let mut r = start;
    while r + 4 <= end {
        let r0 = &data[base + r * rb..base + (r + 1) * rb];
        let r1 = &data[base + (r + 1) * rb..base + (r + 2) * rb];
        let r2 = &data[base + (r + 2) * rb..base + (r + 3) * rb];
        let r3 = &data[base + (r + 3) * rb..base + (r + 4) * rb];
        let v = vec_dot_4rows(ty, r0, r1, r2, r3, inp);
        out_slice[r] = v[0];
        out_slice[r + 1] = v[1];
        out_slice[r + 2] = v[2];
        out_slice[r + 3] = v[3];
        r += 4;
    }
    while r + 2 <= end {
        let r0 = &data[base + r * rb..base + (r + 1) * rb];
        let r1 = &data[base + (r + 1) * rb..base + (r + 2) * rb];
        let (v0, v1) = vec_dot_2rows(ty, r0, r1, inp);
        out_slice[r] = v0;
        out_slice[r + 1] = v1;
        r += 2;
    }
    if r < end {
        let row_bytes = &data[base + r * rb..base + (r + 1) * rb];
        out_slice[r] = vec_dot_row(ty, row_bytes, inp);
    }
}

#[inline]
fn matvec_single_thread(
    gguf: &GgufFile,
    w: &TensorRef,
    expert: usize,
    row_offset: usize,
    n_rows: usize,
    inp: QuantInput<'_>,
    out: &mut [f32],
) {
    matvec_range(gguf, w, expert, row_offset, 0, n_rows, inp, out);
}

#[inline]
fn matvec_multi_parallel(
    pool: &ThreadPool,
    gguf: &GgufFile,
    specs: &[(&TensorRef, usize, usize)], // (tensor, out_ptr, n_rows)
    inp: QuantInput<'_>,
) {
    let total_rows: usize = specs.iter().map(|s| s.2).sum();
    pool.parallel_for(total_rows, |g_start, g_end| {
        let mut off = 0usize;
        for &(w, out_ptr, rows) in specs {
            let s = g_start.max(off);
            let e = g_end.min(off + rows);
            if s < e {
                let out_slice = unsafe { std::slice::from_raw_parts_mut(out_ptr as *mut f32, rows) };
                matvec_range(gguf, w, 0, 0, s - off, e - off, inp, out_slice);
            }
            off += rows;
        }
    });
}

struct QuantBatch<'a> {
    t_len: usize,
    k: usize,
    f32_buf: &'a [f32],
    q8_0: Vec<BlockQ8_0>,
    q8_k: Vec<BlockQ8K>,
    nb_0: usize,
    nb_k: usize,
}

impl<'a> QuantBatch<'a> {
    fn new(pool: &ThreadPool, f32_buf: &'a [f32], t_len: usize, k: usize, need_0: bool, need_k: bool) -> Self {
        let nb_0 = if need_0 { k / 32 } else { 0 };
        let nb_k = if need_k { k / 256 } else { 0 };
        let mut q8_0 = vec![BlockQ8_0::default(); t_len * nb_0];
        let mut q8_k = vec![BlockQ8K::default(); t_len * nb_k];
        if need_0 || need_k {
            let p0 = q8_0.as_mut_ptr() as usize;
            let pk = q8_k.as_mut_ptr() as usize;
            pool.parallel_for(t_len, |ts, te| {
                for t in ts..te {
                    let row = &f32_buf[t * k..(t + 1) * k];
                    if need_0 {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut((p0 as *mut BlockQ8_0).add(t * nb_0), nb_0)
                        };
                        quantize_row_q8_0(row, dst);
                    }
                    if need_k {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut((pk as *mut BlockQ8K).add(t * nb_k), nb_k)
                        };
                        quantize_row_q8_k(row, dst);
                    }
                }
            });
        }
        Self {
            t_len,
            k,
            f32_buf,
            q8_0,
            q8_k,
            nb_0,
            nb_k,
        }
    }

    #[inline]
    fn tok(&self, t: usize) -> QuantInput<'_> {
        QuantInput {
            f32: &self.f32_buf[t * self.k..(t + 1) * self.k],
            q8_0: if self.nb_0 > 0 {
                &self.q8_0[t * self.nb_0..(t + 1) * self.nb_0]
            } else {
                &[]
            },
            q8_k: if self.nb_k > 0 {
                &self.q8_k[t * self.nb_k..(t + 1) * self.nb_k]
            } else {
                &[]
            },
        }
    }
}

#[inline]
fn matvec_batch_parallel(
    pool: &ThreadPool,
    gguf: &GgufFile,
    w: &TensorRef,
    qb: &QuantBatch<'_>,
    out: &mut [f32], // [t_len, out_stride]
    out_stride: usize,
) {
    let rows = w.rows.min(out_stride);
    let t_len = qb.t_len;
    let data = gguf.shard_data(w.shard);
    let base = w.offset;
    let rb = w.row_bytes;
    let ty = w.ty;
    let out_ptr = out.as_mut_ptr() as usize;

    pool.parallel_for(rows, |r_start, r_end| {
        let out_raw = out_ptr as *mut f32;
        for r in r_start..r_end {
            let w_row = &data[base + r * rb..base + (r + 1) * rb];
            let mut t = 0usize;
            if t_len == 5 {
                let inps = std::array::from_fn::<_, 5, _>(|k| qb.tok(k));
                let vals = vec_dot_row_ntok::<5>(ty, w_row, &inps);
                unsafe { for k in 0..5 { *out_raw.add(k * out_stride + r) = vals[k]; } }
                continue;
            }
            while t + 4 <= t_len {
                let inps = std::array::from_fn::<_, 4, _>(|k| qb.tok(t + k));
                let vals = vec_dot_row_ntok::<4>(ty, w_row, &inps);
                unsafe {
                    for k in 0..4 {
                        *out_raw.add((t + k) * out_stride + r) = vals[k];
                    }
                }
                t += 4;
            }
            match t_len - t {
                3 => {
                    let inps = std::array::from_fn::<_, 3, _>(|k| qb.tok(t + k));
                    let vals = vec_dot_row_ntok::<3>(ty, w_row, &inps);
                    unsafe { for k in 0..3 { *out_raw.add((t + k) * out_stride + r) = vals[k]; } }
                }
                2 => {
                    let inps = std::array::from_fn::<_, 2, _>(|k| qb.tok(t + k));
                    let vals = vec_dot_row_ntok::<2>(ty, w_row, &inps);
                    unsafe { for k in 0..2 { *out_raw.add((t + k) * out_stride + r) = vals[k]; } }
                }
                1 => {
                    let v = vec_dot_row(ty, w_row, qb.tok(t));
                    unsafe { *out_raw.add(t * out_stride + r) = v; }
                }
                _ => {}
            }
        }
    });
}

#[inline]
fn matvec_parallel(
    pool: &ThreadPool,
    gguf: &GgufFile,
    w: &TensorRef,
    inp: QuantInput<'_>,
    out: &mut [f32],
) {
    let rows = w.rows.min(out.len());
    let out_ptr = out.as_mut_ptr() as usize;
    pool.parallel_for(rows, |start, end| {
        let out_slice = unsafe { std::slice::from_raw_parts_mut(out_ptr as *mut f32, rows) };
        matvec_range(gguf, w, 0, 0, start, end, inp, out_slice);
    });
}

#[inline]
fn matvec_slice_parallel(
    pool: &ThreadPool,
    gguf: &GgufFile,
    w: &TensorRef,
    expert: usize,
    row_offset: usize,
    n_rows: usize,
    inp: QuantInput<'_>,
    out: &mut [f32],
) {
    let data = gguf.shard_data(w.shard);
    let base = w.offset + expert * w.slice_bytes + row_offset * w.row_bytes;
    let rb = w.row_bytes;
    let ty = w.ty;
    let out_ptr = out.as_mut_ptr() as usize;

    pool.parallel_for(n_rows, |start, end| {
        let out_slice = unsafe { std::slice::from_raw_parts_mut(out_ptr as *mut f32, n_rows) };
        let mut r = start;
        while r + 1 < end {
            let r0 = &data[base + r * rb..base + (r + 1) * rb];
            let r1 = &data[base + (r + 1) * rb..base + (r + 2) * rb];
            let (v0, v1) = vec_dot_2rows(ty, r0, r1, inp);
            out_slice[r] = v0;
            out_slice[r + 1] = v1;
            r += 2;
        }
        if r < end {
            let row_bytes = &data[base + r * rb..base + (r + 1) * rb];
            out_slice[r] = vec_dot_row(ty, row_bytes, inp);
        }
    });
}

// ============================================================================
// Engine Construction & LoRA Attachment
// ============================================================================

struct MtpVerifyCapture<'a> {
    verify_logits: &'a mut [f32],
    verify_h: &'a mut [f32],
    gdn_qkv: Vec<Vec<f32>>,
    gdn_ba: Vec<Vec<f32>>,
    ple_normed: Vec<f32>,
}

impl Qwen4CpuEngine {
    pub fn load(
        gguf: &GgufFile,
        ctx_override: Option<usize>,
        kv_quant: KvQuant,
    ) -> Result<Self, String> {
        let arch = gguf.architecture().to_string();
        if arch != "qwen4exp" {
            return Err(format!("Qwen4CpuEngine expected qwen4exp, got {arch}"));
        }
        let meta_u = |s: &str| gguf.meta_usize(&format!("{arch}.{s}"));
        let meta_f = |s: &str| gguf.meta_f32(&format!("{arch}.{s}"));
        let req_info = |name: &str| {
            gguf.get_tensor(name)
                .ok_or_else(|| format!("missing tensor '{name}'"))
        };
        let req_t = |name: &str| Ok::<TensorRef, String>(TensorRef::from_info(req_info(name)?));
        let opt_t = |name: &str| gguf.get_tensor(name).map(TensorRef::from_info);

        let n_embd = meta_u("embedding_length").ok_or("missing embedding_length")?;
        let block_count = meta_u("block_count").ok_or("missing block_count")?;
        let nextn = meta_u("nextn_predict_layers").unwrap_or(0);
        let n_layer = block_count.saturating_sub(nextn);
        let n_head = meta_u("attention.head_count").ok_or("missing head_count")?;
        let default_kv_h = meta_u("attention.head_count_kv").unwrap_or(2);
        let head_dim = meta_u("attention.key_length").unwrap_or(256);
        let rope_dim = meta_u("rope.dimension_count").unwrap_or(64);
        let rope_theta = meta_f("rope.freq_base").unwrap_or(10_000_000.0);
        let rms_eps = meta_f("attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let ffn_dim = meta_u("feed_forward_length").unwrap_or(512);
        let n_expert = meta_u("expert_count").unwrap_or(256);
        let k_used = meta_u("expert_used_count").unwrap_or(8);
        let n_ff_exp = meta_u("expert_feed_forward_length").unwrap_or(512);
        let exp_weights_scale = meta_f("expert_weights_scale").unwrap_or(1.0);

        let token_embd_info = req_info("token_embd.weight")?;
        let vocab_size = token_embd_info.dims[1];
        let token_embd = TensorRef::from_info(token_embd_info);
        let output_weight = opt_t("output.weight").unwrap_or(token_embd);

        let hc_mult = meta_u("hyper_connection.count").unwrap_or(4);
        let hc_low_rank = meta_u("hyper_connection.low_rank").unwrap_or(256);

        let hc_head = HcMixWeights {
            norm: load_f32_vec(gguf, req_info("output_hc_norm.weight")?),
            down_inject: None,
            down: Some(req_t("output_hc_down.weight")?),
            inject: None,
            up: req_t("output_hc_up.weight")?,
        };

        let ple_layers_vec = gguf
            .meta_u64_array(&format!("{arch}.ple.layers"))
            .unwrap_or_default();
        let ple_cfg = if !ple_layers_vec.is_empty() {
            let ngram_size = meta_u("ple.ngram_size").unwrap_or(3);
            let heads_per_ngram = meta_u("ple.heads_per_ngram").unwrap_or(8);
            let n_heads = (ngram_size - 1) * heads_per_ngram;
            let ple_head_dim = meta_u("embedding_length_per_layer_input").unwrap_or(128);
            let conv_kernel = meta_u("ple.conv_kernel").unwrap_or(4);
            let eos_token_id = meta_u("ple.eos_token_id").unwrap_or(248044) as u32;
            let mult_v = gguf
                .meta_u64_array(&format!("{arch}.ple.layer_multipliers"))
                .ok_or("missing ple.layer_multipliers")?;
            let off_v = gguf
                .meta_u64_array(&format!("{arch}.ple.head_offsets"))
                .ok_or("missing ple.head_offsets")?;
            let vsz_v = gguf
                .meta_u64_array(&format!("{arch}.ple.head_vocab_sizes"))
                .ok_or("missing ple.head_vocab_sizes")?;
            let mut mult = [0u64; 4];
            for (i, &m) in mult_v.iter().take(4).enumerate() {
                mult[i] = m;
            }
            let mut head_offsets = [0u32; 16];
            let mut head_vocab_sizes = [1u32; 16];
            for i in 0..n_heads.min(16) {
                head_offsets[i] = off_v[i] as u32;
                head_vocab_sizes[i] = vsz_v[i] as u32;
            }
            let table = req_t("per_layer_token_embd.weight")?;
            // Advise kernel MADV_RANDOM on the 20B PLE table so 4KB random lookups don't trigger 128KB readahead thrashing!
            #[cfg(target_os = "linux")]
            unsafe {
                extern "C" {
                    fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32;
                }
                const MADV_RANDOM: i32 = 1;
                let data = gguf.shard_data(table.shard);
                let byte_len = table.rows * table.row_bytes;
                if table.offset + byte_len <= data.len() {
                    let ptr = data.as_ptr().add(table.offset) as usize;
                    let page = 4096usize;
                    let aligned = ptr & !(page - 1);
                    let adj_len = byte_len + (ptr - aligned);
                    let _ = madvise(aligned as *mut u8, adj_len, MADV_RANDOM);
                }
            }
            let scale = if let Some(si) = gguf.get_tensor("per_layer_token_embd.scale") {
                let raw = gguf.tensor_bytes(si);
                if raw.len() >= 4 {
                    f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])
                } else {
                    1.0
                }
            } else {
                1.0
            };
            Some(PleConfig {
                table,
                scale,
                ngram_size,
                heads_per_ngram,
                n_heads,
                head_dim: ple_head_dim,
                conv_kernel,
                eos_token_id,
                mult,
                head_offsets,
                head_vocab_sizes,
            })
        } else {
            None
        };

        let qsa_n_idx_h = meta_u("attention.indexer.head_count").unwrap_or(4);
        let qsa_idx_dim = meta_u("attention.indexer.key_length").unwrap_or(128);
        let qsa_top_k = meta_u("attention.indexer.top_k").unwrap_or(2048);
        let compress_ratios = gguf.meta_u64_array(&format!("{arch}.attention.compress_ratios"));
        let qsa_kpool = compress_ratios
            .as_ref()
            .and_then(|v| v.iter().copied().find(|&r| r > 0))
            .map(|r| r as usize)
            .unwrap_or(0);

        let gdn_d_conv = meta_u("ssm.conv_kernel").unwrap_or(4);
        let gdn_s_v = meta_u("ssm.state_size").unwrap_or(128);
        let gdn_num_k_heads = meta_u("ssm.group_count").unwrap_or(16);
        let gdn_num_v_heads = meta_u("ssm.time_step_rank").unwrap_or(32);
        let gdn_d_inner = meta_u("ssm.inner_size").unwrap_or(gdn_num_v_heads * gdn_s_v);
        let gdn_conv_dim = 2 * gdn_num_k_heads * gdn_s_v + gdn_num_v_heads * gdn_s_v;
        let full_attn_interval = meta_u("full_attention_interval").unwrap_or(4);
        let recr_arr = gguf.meta_bool_array(&format!("{arch}.attention.recurrent_layers"));

        let mut layers = Vec::with_capacity(n_layer);
        let mut n_gdn_layers = 0usize;
        let mut n_kv_layers = 0usize;
        let mut n_qsa_layers = 0usize;

        for il in 0..n_layer {
            let hc_attn_di = opt_t(&format!("blk.{il}.hc_attn_down_inject.weight"));
            let hc_attn = HcMixWeights {
                norm: load_f32_vec(gguf, req_info(&format!("blk.{il}.hc_attn_norm.weight"))?),
                down_inject: hc_attn_di,
                down: if hc_attn_di.is_some() {
                    None
                } else {
                    Some(req_t(&format!("blk.{il}.hc_attn_down.weight"))?)
                },
                inject: if hc_attn_di.is_some() {
                    None
                } else {
                    Some(req_t(&format!("blk.{il}.hc_attn_inject.weight"))?)
                },
                up: req_t(&format!("blk.{il}.hc_attn_up.weight"))?,
            };

            let ple = if ple_layers_vec.iter().any(|&l| l as usize == il) {
                Some(PleLayerWeights {
                    key: req_t(&format!("blk.{il}.ple_key.weight"))?,
                    value: req_t(&format!("blk.{il}.ple_value.weight"))?,
                    norm_key: load_f32_vec(gguf, req_info(&format!("blk.{il}.ple_norm_key.weight"))?),
                    norm_query: load_f32_vec(gguf, req_info(&format!("blk.{il}.ple_norm_query.weight"))?),
                    norm_conv: load_f32_vec(gguf, req_info(&format!("blk.{il}.ple_norm_conv.weight"))?),
                    conv1d: load_f32_vec(gguf, req_info(&format!("blk.{il}.ple_conv1d.weight"))?),
                })
            } else {
                None
            };

            let is_recr = recr_arr
                .as_ref()
                .and_then(|a| a.get(il).copied())
                .unwrap_or((il + 1) % full_attn_interval != 0);

            let mixer = if is_recr {
                let gdn_idx = n_gdn_layers;
                n_gdn_layers += 1;
                let (wqkv, wgate) = if let Some(merged) = opt_t(&format!("blk.{il}.attn_qkv_gate.weight")) {
                    let mut qkv = merged;
                    qkv.rows = gdn_conv_dim;
                    qkv.slice_bytes = qkv.rows * qkv.row_bytes;
                    let mut gate = merged;
                    gate.offset += gdn_conv_dim * merged.row_bytes;
                    gate.rows = gdn_d_inner;
                    gate.slice_bytes = gate.rows * gate.row_bytes;
                    (qkv, gate)
                } else {
                    (
                        req_t(&format!("blk.{il}.attn_qkv.weight"))?,
                        req_t(&format!("blk.{il}.attn_gate.weight"))?,
                    )
                };
                let (ssm_ba, ssm_ba_mode, ssm_beta, ssm_alpha) =
                    if let Some(merged_ba) = opt_t(&format!("blk.{il}.ssm_beta_alpha.weight")) {
                        (Some(merged_ba), 2u32, None, None)
                    } else {
                        let ba = opt_t(&format!("blk.{il}.ssm_ba.weight"));
                        let beta = opt_t(&format!("blk.{il}.ssm_beta.weight"));
                        let alpha = opt_t(&format!("blk.{il}.ssm_alpha.weight"));
                        let mode = if ba.is_some() { 0u32 } else { 1u32 };
                        (ba, mode, beta, alpha)
                    };
                Qwen4Mixer::GatedDeltaNet {
                    wqkv,
                    wgate,
                    ssm_ba,
                    ssm_ba_mode,
                    ssm_beta,
                    ssm_alpha,
                    ssm_conv1d: load_f32_vec(gguf, req_info(&format!("blk.{il}.ssm_conv1d.weight"))?),
                    ssm_dt_bias: load_f32_vec(gguf, req_info(&format!("blk.{il}.ssm_dt.bias"))?),
                    ssm_a: load_f32_vec(gguf, req_info(&format!("blk.{il}.ssm_a"))?),
                    ssm_norm: load_f32_vec(gguf, req_info(&format!("blk.{il}.ssm_norm.weight"))?),
                    ssm_out: req_t(&format!("blk.{il}.ssm_out.weight"))?,
                    num_k_heads: gdn_num_k_heads,
                    num_v_heads: gdn_num_v_heads,
                    s_v: gdn_s_v,
                    d_conv: gdn_d_conv,
                    gdn_layer_idx: gdn_idx,
                }
            } else {
                let kv_idx = n_kv_layers;
                n_kv_layers += 1;
                let qsa = if qsa_kpool > 0 {
                    let ratio = compress_ratios
                        .as_ref()
                        .and_then(|v| v.get(il).copied())
                        .unwrap_or(0) as usize;
                    if ratio > 0 {
                        let qi = n_qsa_layers;
                        n_qsa_layers += 1;
                        Some(QsaWeights {
                            q_proj: req_t(&format!("blk.{il}.indexer.q_proj.weight"))?,
                            k_proj: req_t(&format!("blk.{il}.indexer.k_proj.weight"))?,
                            q_norm: load_f32_vec(gguf, req_info(&format!("blk.{il}.indexer.q_norm.weight"))?),
                            k_norm: load_f32_vec(gguf, req_info(&format!("blk.{il}.indexer.k_norm.weight"))?),
                            n_idx_h: qsa_n_idx_h,
                            idx_dim: qsa_idx_dim,
                            kpool: ratio,
                            top_k: qsa_top_k,
                            qsa_layer_idx: qi,
                        })
                    } else {
                        None
                    }
                } else {
                    None
                };
                Qwen4Mixer::Attention {
                    wq: req_t(&format!("blk.{il}.attn_q.weight"))?,
                    wk: req_t(&format!("blk.{il}.attn_k.weight"))?,
                    wv: req_t(&format!("blk.{il}.attn_v.weight"))?,
                    wo: req_t(&format!("blk.{il}.attn_output.weight"))?,
                    q_norm: gguf
                        .get_tensor(&format!("blk.{il}.attn_q_norm.weight"))
                        .map(|t| load_f32_vec(gguf, t)),
                    k_norm: gguf
                        .get_tensor(&format!("blk.{il}.attn_k_norm.weight"))
                        .map(|t| load_f32_vec(gguf, t)),
                    n_head,
                    n_head_kv: default_kv_h,
                    head_dim,
                    rope_dim,
                    rope_theta,
                    attn_scale: 1.0 / (head_dim as f32).sqrt(),
                    kv_layer_idx: kv_idx,
                    qsa,
                }
            };

            let hc_ffn_di = opt_t(&format!("blk.{il}.hc_ffn_down_inject.weight"));
            let hc_ffn = HcMixWeights {
                norm: load_f32_vec(gguf, req_info(&format!("blk.{il}.hc_ffn_norm.weight"))?),
                down_inject: hc_ffn_di,
                down: if hc_ffn_di.is_some() {
                    None
                } else {
                    Some(req_t(&format!("blk.{il}.hc_ffn_down.weight"))?)
                },
                inject: if hc_ffn_di.is_some() {
                    None
                } else {
                    Some(req_t(&format!("blk.{il}.hc_ffn_inject.weight"))?)
                },
                up: req_t(&format!("blk.{il}.hc_ffn_up.weight"))?,
            };

            let (gate_exps, up_exps) = if let Some(gu) = opt_t(&format!("blk.{il}.ffn_gate_up_exps.weight")) {
                (gu, None)
            } else {
                (
                    req_t(&format!("blk.{il}.ffn_gate_exps.weight"))?,
                    Some(req_t(&format!("blk.{il}.ffn_up_exps.weight"))?),
                )
            };
            let shexp_gate = req_t(&format!("blk.{il}.ffn_gate_shexp.weight"))?;
            let n_ff_shexp = shexp_gate.rows;
            let moe = Qwen4Moe {
                gate_inp: req_t(&format!("blk.{il}.ffn_gate_inp.weight"))?,
                gate_exps,
                up_exps,
                down_exps: req_t(&format!("blk.{il}.ffn_down_exps.weight"))?,
                n_expert,
                k_used,
                n_ff_exp,
                w_scale: exp_weights_scale,
                shexp_gate_inp: load_f32_vec(gguf, req_info(&format!("blk.{il}.ffn_gate_inp_shexp.weight"))?),
                shexp_gate,
                shexp_up: req_t(&format!("blk.{il}.ffn_up_shexp.weight"))?,
                shexp_down: req_t(&format!("blk.{il}.ffn_down_shexp.weight"))?,
                n_ff_shexp,
            };

            layers.push(Qwen4Layer {
                ple,
                hc_attn,
                mixer,
                hc_ffn,
                moe,
                adapter: None,
            });
        }

        // Optional MTP (Multi-Token Prediction) drafter at `blk.{n_layer}` (inline or sibling `mtp-*.gguf`)
        let mtp = if std::env::var("NANOLLAMA_NO_MTP").is_err()
            && gguf.get_tensor(&format!("blk.{n_layer}.nextn.eh_proj.weight")).is_some()
        {
            let il = n_layer;
            let enorm = load_f32_vec(gguf, req_info(&format!("blk.{il}.nextn.enorm.weight"))?);
            let hnorm = load_f32_vec(gguf, req_info(&format!("blk.{il}.nextn.hnorm.weight"))?);
            let eh_proj = req_t(&format!("blk.{il}.nextn.eh_proj.weight"))?;
            let mtp_hc_head = HcMixWeights {
                norm: load_f32_vec(gguf, req_info(&format!("blk.{il}.nextn.hc_head_norm.weight"))?),
                down_inject: None,
                down: Some(req_t(&format!("blk.{il}.nextn.hc_head_down.weight"))?),
                inject: None,
                up: req_t(&format!("blk.{il}.nextn.hc_head_up.weight"))?,
            };
            let hc_attn = HcMixWeights {
                norm: load_f32_vec(gguf, req_info(&format!("blk.{il}.hc_attn_norm.weight"))?),
                down_inject: opt_t(&format!("blk.{il}.hc_attn_down_inject.weight")),
                down: opt_t(&format!("blk.{il}.hc_attn_down.weight")),
                inject: opt_t(&format!("blk.{il}.hc_attn_inject.weight")),
                up: req_t(&format!("blk.{il}.hc_attn_up.weight"))?,
            };
            let kv_idx = n_kv_layers;
            n_kv_layers += 1;
            let wq = req_t(&format!("blk.{il}.attn_q.weight"))?;
            let wk = req_t(&format!("blk.{il}.attn_k.weight"))?;
            let wv = req_t(&format!("blk.{il}.attn_v.weight"))?;
            let wo = req_t(&format!("blk.{il}.attn_output.weight"))?;
            let q_norm = load_f32_vec(gguf, req_info(&format!("blk.{il}.attn_q_norm.weight"))?);
            let k_norm = load_f32_vec(gguf, req_info(&format!("blk.{il}.attn_k_norm.weight"))?);
            let has_q_gate = wq.rows == 2 * n_head * head_dim;
            let qsa = if qsa_kpool > 0
                && gguf.get_tensor(&format!("blk.{il}.indexer.q_proj.weight")).is_some()
            {
                let qi = n_qsa_layers;
                n_qsa_layers += 1;
                Some(QsaWeights {
                    q_proj: req_t(&format!("blk.{il}.indexer.q_proj.weight"))?,
                    k_proj: req_t(&format!("blk.{il}.indexer.k_proj.weight"))?,
                    q_norm: load_f32_vec(gguf, req_info(&format!("blk.{il}.indexer.q_norm.weight"))?),
                    k_norm: load_f32_vec(gguf, req_info(&format!("blk.{il}.indexer.k_norm.weight"))?),
                    n_idx_h: qsa_n_idx_h,
                    idx_dim: qsa_idx_dim,
                    kpool: qsa_kpool,
                    top_k: qsa_top_k,
                    qsa_layer_idx: qi,
                })
            } else {
                None
            };
            let mixer = Qwen4Mixer::Attention {
                kv_layer_idx: kv_idx,
                n_head,
                n_head_kv: default_kv_h,
                head_dim,
                rope_dim,
                rope_theta,
                attn_scale: 1.0 / (head_dim as f32).sqrt(),
                wq,
                wk,
                wv,
                wo,
                q_norm: Some(q_norm),
                k_norm: Some(k_norm),
                qsa,
            };
            let _ = has_q_gate;
            let hc_ffn = HcMixWeights {
                norm: load_f32_vec(gguf, req_info(&format!("blk.{il}.hc_ffn_norm.weight"))?),
                down_inject: opt_t(&format!("blk.{il}.hc_ffn_down_inject.weight")),
                down: opt_t(&format!("blk.{il}.hc_ffn_down.weight")),
                inject: opt_t(&format!("blk.{il}.hc_ffn_inject.weight")),
                up: req_t(&format!("blk.{il}.hc_ffn_up.weight"))?,
            };
            let gate_exps = req_t(&format!("blk.{il}.ffn_gate_exps.weight"))?;
            let up_exps = req_t(&format!("blk.{il}.ffn_up_exps.weight"))?;
            let shexp_gate = req_t(&format!("blk.{il}.ffn_gate_shexp.weight"))?;
            let n_ff_exp = gate_exps.rows;
            let n_ff_shexp = shexp_gate.rows;
            let moe = Qwen4Moe {
                gate_inp: req_t(&format!("blk.{il}.ffn_gate_inp.weight"))?,
                gate_exps,
                up_exps: Some(up_exps),
                down_exps: req_t(&format!("blk.{il}.ffn_down_exps.weight"))?,
                n_expert,
                k_used,
                n_ff_exp,
                w_scale: exp_weights_scale,
                shexp_gate_inp: load_f32_vec(
                    gguf,
                    req_info(&format!("blk.{il}.ffn_gate_inp_shexp.weight"))?,
                ),
                shexp_gate,
                shexp_up: req_t(&format!("blk.{il}.ffn_up_shexp.weight"))?,
                shexp_down: req_t(&format!("blk.{il}.ffn_down_shexp.weight"))?,
                n_ff_shexp,
            };
            let draft_head = opt_t("mtp.output.weight");
            eprintln!(
                "[mtp-cpu] loaded blk.{il} MTP drafter ({}, kv_slot={kv_idx}{})",
                eh_proj.ty.name(),
                if let Some(ref dh) = draft_head {
                    format!(", draft_head={}", dh.ty.name())
                } else {
                    String::new()
                }
            );
            Some(MtpWeights {
                enorm,
                hnorm,
                eh_proj,
                hc_head: mtp_hc_head,
                draft_head,
                layer: Qwen4Layer {
                    ple: None,
                    hc_attn,
                    mixer,
                    hc_ffn,
                    moe,
                    adapter: None,
                },
            })
        } else {
            None
        };

        let train_ctx_len = meta_u("context_length").unwrap_or(1_048_576);
        let max_seq_len = ctx_override.unwrap_or(8192).min(train_ctx_len);
        let cfg = ModelConfig {
            arch: arch.clone(),
            name: gguf.meta_str("general.name").unwrap_or("Qwen4-35B-A3B").to_string(),
            vocab_size,
            n_embd,
            n_layer,
            n_head,
            n_head_kv: default_kv_h,
            head_dim,
            ffn_dim,
            max_seq_len,
            train_ctx_len,
            rms_eps,
            rope_theta,
            rope_dim,
            rope_style: RopeStyle::Neox,
            activation: Activation::SiLU,
            embd_scale: 1.0,
            attn_softcap: None,
            final_softcap: None,
            kv_quant,
        };

        Ok(Self {
            cfg,
            n_embd,
            vocab_size,
            rms_eps,
            hc_mult,
            hc_low_rank,
            token_embd,
            output_weight,
            hc_head,
            ple_cfg,
            layers,
            mtp,
            n_gdn_layers,
            n_kv_layers,
            n_qsa_layers,
            gdn_conv_dim,
            gdn_d_conv,
            gdn_num_v_heads,
            gdn_s_v,
            kv_n_head: default_kv_h,
            kv_head_dim: head_dim,
            qsa_idx_dim,
            qsa_kpool,
        })
    }

    pub fn attach_lora(&mut self, gguf: &GgufFile, path: &Path, strength: f32) -> Result<(), String> {
        let (dir, weights) = if path.is_dir() {
            (path, path.join("adapter_model.safetensors"))
        } else {
            (path.parent().ok_or("invalid LoRA path")?, path.to_owned())
        };
        let cfg = J::parse(
            &fs::read_to_string(dir.join("adapter_config.json"))
                .map_err(|e| format!("adapter_config.json: {e}"))?,
        )?;
        let (rank, scale) = lora_config(&cfg, strength)?;
        let bytes = fs::read(&weights).map_err(|e| format!("{}: {e}", weights.display()))?;
        let (pairs, data) = lora_factors(&bytes)?;
        let count = pairs.len();
        let mut layers: BTreeMap<usize, CpuLoraLayer> = BTreeMap::new();
        for (name, [a, b]) in pairs {
            let (number, target) = name
                .strip_prefix("base_model.model.model.language_model.layers.")
                .and_then(|s| s.split_once('.'))
                .ok_or_else(|| format!("unsupported LoRA path {name}"))?;
            let il = number.parse::<usize>().map_err(|_| "invalid LoRA layer")?;
            if il >= self.layers.len() {
                return Err(format!("invalid LoRA layer {il}"));
            }
            let slot = layers.entry(il).or_default();
            let (field, key, width, experts) = match target {
                "linear_attn.out_proj" => (&mut slot.mixer, "ssm_out", 4096, 1),
                "self_attn.o_proj" => (&mut slot.mixer, "attn_output", 4096, 1),
                "mlp.shared_expert.down_proj" => (&mut slot.shared, "ffn_down_shexp", 512, 1),
                "mlp.experts" | "mlp.experts.down_proj" => {
                    (&mut slot.routed, "ffn_down_exps", 512, 256)
                }
                _ => return Err(format!("unsupported LoRA projection {name}")),
            };
            let tensor = format!("blk.{il}.{key}.weight");
            let w = gguf
                .get_tensor(&tensor)
                .ok_or_else(|| format!("missing {tensor}"))?;
            if field.is_some()
                || w.dims[..2] != [width, 2048]
                || (experts == 1 && w.n_dims != 2)
                || (experts > 1 && (w.n_dims != 3 || w.dims[2] != experts))
            {
                return Err(format!("incompatible or duplicate LoRA target {tensor}"));
            }
            let mut a_vals = lora_tensor_values(&a, data, [rank * experts, width])
                .map_err(|e| format!("{name} A: {e}"))?;
            if key == "ssm_out" {
                lora_pack_gdn(&mut a_vals);
            }
            let b_vals = lora_tensor_values(&b, data, [2048, rank * experts])
                .map_err(|e| format!("{name} B: {e}"))?;
            *field = Some(CpuLoraProjection {
                a: a_vals,
                b: lora_pack_b(b_vals, experts),
                rank,
                width,
                rows: 2048,
                scale,
            });
        }
        eprintln!(
            "[lora-cpu] {}: {} projections on {} layers, rank {}, scale {}",
            weights.display(),
            count,
            layers.len(),
            rank,
            strength
        );
        for (i, layer) in layers {
            self.layers[i].adapter = Some(Box::new(layer));
        }
        Ok(())
    }

    // ========================================================================
    // Forward Pass (Single Token & Batch)
    // ========================================================================

    pub fn forward_tokens(
        &self,
        gguf: &GgufFile,
        pool: &ThreadPool,
        st: &mut Qwen4CpuState,
        tokens: &[u32],
        pos_start: usize,
        mut logits_out: Option<&mut [f32]>,
    ) -> Result<(), String> {
        if tokens.is_empty() {
            return Ok(());
        }
        if tokens.len() >= 4 {
            const CHUNK: usize = 32;
            let mut off = 0usize;
            while off < tokens.len() {
                let end = (off + CHUNK).min(tokens.len());
                let is_last = end == tokens.len();
                let slice = &tokens[off..end];
                if slice.len() >= 4 {
                    self.forward_batch_chunk(
                        gguf,
                        pool,
                        st,
                        slice,
                        pos_start + off,
                        if is_last { logits_out.as_deref_mut() } else { None },
                        None,
                    )?;
                } else {
                    for (i, &tok) in slice.iter().enumerate() {
                        let need = is_last && i + 1 == slice.len();
                        self.forward_one(
                            gguf,
                            pool,
                            st,
                            tok,
                            pos_start + off + i,
                            if need { logits_out.as_deref_mut() } else { None },
                        )?;
                    }
                }
                off = end;
            }
            return Ok(());
        }
        let last = tokens.len() - 1;
        for (i, &tok) in tokens.iter().enumerate() {
            let need_logits = i == last && logits_out.is_some();
            self.forward_one(
                gguf,
                pool,
                st,
                tok,
                pos_start + i,
                if need_logits {
                    logits_out.as_deref_mut()
                } else {
                    None
                },
            )?;
        }
        Ok(())
    }

    fn run_hc_mix_batch(
        &self,
        gguf: &GgufFile,
        pool: &ThreadPool,
        hc: &HcMixWeights,
        res_hc: &[f32],   // [T, hc_dim]
        hc_xn: &mut [f32],
        hc_inject: &mut [f32], // [T, hc_mult]
        xb: &mut [f32],        // [T, n_embd]
        t_len: usize,
    ) {
        let n = self.n_embd;
        let hc_mult = self.hc_mult;
        let hc_dim = hc_mult * n;
        let low_rank = self.hc_low_rank;
        let inv_hc = 1.0f32 / (hc_mult as f32);

        // 1. Grouped RMSNorm per stream across all T tokens
        let xn_ptr = hc_xn.as_mut_ptr() as usize;
        pool.parallel_for(t_len, |ts, te| {
            for t in ts..te {
                for c in 0..hc_mult {
                    let off = t * hc_dim + c * n;
                    let w_off = c * n;
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut((xn_ptr as *mut f32).add(off), n)
                    };
                    rms_norm_into(&res_hc[off..off + n], &hc.norm[w_off..w_off + n], dst, self.rms_eps);
                }
            }
        });

        // 2. Low-rank down + inject batched across T tokens
        let mut hc_lo = vec![0.0f32; t_len * low_rank];
        if let Some(ref w_di) = hc.down_inject {
            let qb = QuantBatch::new(pool, hc_xn, t_len, hc_dim, prefers_q8_0(w_di.ty), prefers_q8_k(w_di.ty));
            let stride = low_rank + hc_mult;
            let mut lo_inj = vec![0.0f32; t_len * stride];
            matvec_batch_parallel(pool, gguf, w_di, &qb, &mut lo_inj, stride);
            for t in 0..t_len {
                for i in 0..low_rank {
                    hc_lo[t * low_rank + i] = silu(lo_inj[t * stride + i] * inv_hc);
                }
                for c in 0..hc_mult {
                    hc_inject[t * hc_mult + c] = lo_inj[t * stride + low_rank + c] * inv_hc;
                }
            }
        } else {
            let w_d = hc.down.as_ref().unwrap();
            let qb = QuantBatch::new(
                pool,
                hc_xn,
                t_len,
                hc_dim,
                prefers_q8_0(w_d.ty) || hc.inject.as_ref().is_some_and(|w| prefers_q8_0(w.ty)),
                prefers_q8_k(w_d.ty) || hc.inject.as_ref().is_some_and(|w| prefers_q8_k(w.ty)),
            );
            matvec_batch_parallel(pool, gguf, w_d, &qb, &mut hc_lo, low_rank);
            for v in hc_lo.iter_mut() {
                *v = silu(*v * inv_hc);
            }
            if let Some(w_inj) = hc.inject.as_ref() {
                matvec_batch_parallel(pool, gguf, w_inj, &qb, hc_inject, hc_mult);
                for v in hc_inject.iter_mut() {
                    *v *= inv_hc;
                }
            }
        }

        // 3. Up projection batched across T tokens -> gate [T, hc_dim]
        let qb_lo = QuantBatch::new(
            pool,
            &hc_lo,
            t_len,
            low_rank,
            prefers_q8_0(hc.up.ty),
            prefers_q8_k(hc.up.ty),
        );
        let mut hc_gate = vec![0.0f32; t_len * hc_dim];
        matvec_batch_parallel(pool, gguf, &hc.up, &qb_lo, &mut hc_gate, hc_dim);

        // 4. Gate mean -> xb [T, n_embd]
        let xb_ptr = xb.as_mut_ptr() as usize;
        let xn_ref = &hc_xn[..t_len * hc_dim];
        let g_ref = &hc_gate[..t_len * hc_dim];
        pool.parallel_for(t_len, |ts, te| {
            for t in ts..te {
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((xb_ptr as *mut f32).add(t * n), n)
                };
                for d in 0..n {
                    let mut acc = 0.0f32;
                    for c in 0..hc_mult {
                        let idx = t * hc_dim + c * n + d;
                        acc += xn_ref[idx] * sigmoid(g_ref[idx]);
                    }
                    dst[d] = acc * inv_hc;
                }
            }
        });
    }

    fn forward_batch_chunk(
        &self,
        gguf: &GgufFile,
        pool: &ThreadPool,
        st: &mut Qwen4CpuState,
        tokens: &[u32],
        pos_start: usize,
        logits_out: Option<&mut [f32]>,
        mut verify_cap: Option<&mut MtpVerifyCapture<'_>>,
    ) -> Result<(), String> {
        let t_len = tokens.len();
        if pos_start + t_len > st.max_seq_len {
            return Err(format!(
                "sequence position {} exceeds configured context length {}",
                pos_start + t_len - 1,
                st.max_seq_len
            ));
        }
        let n = self.n_embd;
        let hc_mult = self.hc_mult;
        let hc_dim = hc_mult * n;

        // 1. Token embeddings -> res_hc [T, hc_dim]
        let mut res_hc = vec![0.0f32; t_len * hc_dim];
        for (t, &tok) in tokens.iter().enumerate() {
            let tok_idx = (tok as usize).min(self.vocab_size.saturating_sub(1));
            let _ = dequantize_row(
                self.token_embd.ty,
                self.token_embd.row_slice(gguf, tok_idx),
                &mut st.xb[..n],
            );
            for c in 0..hc_mult {
                res_hc[t * hc_dim + c * n..t * hc_dim + (c + 1) * n].copy_from_slice(&st.xb[..n]);
            }
        }

        // 2. PLE n-gram hash + gather for all T tokens
        let ple_dim = self.ple_cfg.as_ref().map(|p| p.n_heads * p.head_dim).unwrap_or(0);
        let mut ple_emb_batch = vec![0.0f32; t_len * ple_dim];
        if let Some(ref pcfg) = self.ple_cfg {
            let mut all_row_ids = vec![0usize; t_len * pcfg.n_heads];
            for (t, &tok) in tokens.iter().enumerate() {
                let mut ctx = [pcfg.eos_token_id; 4];
                ctx[0] = tok;
                let old_prev1 = st.ple_prev[1];
                let old_prev2 = st.ple_prev[0];
                let mut cut = tok == pcfg.eos_token_id;
                for s in 1..pcfg.ngram_size {
                    let pt = if !cut {
                        if s == 1 { old_prev1 } else if s == 2 { old_prev2 } else { u32::MAX }
                    } else {
                        u32::MAX
                    };
                    cut = cut || pt == u32::MAX || pt == pcfg.eos_token_id;
                    ctx[s] = if cut { pcfg.eos_token_id } else { pt };
                }
                st.ple_prev[0] = old_prev1;
                st.ple_prev[1] = tok;
                for ng in 2..=pcfg.ngram_size {
                    let mut mixed = (ctx[0] as u64).wrapping_mul(pcfg.mult[0]);
                    for j in 1..ng {
                        mixed ^= (ctx[j] as u64).wrapping_mul(pcfg.mult[j]);
                    }
                    let base = (ng - 2) * pcfg.heads_per_ngram;
                    for g in 0..pcfg.heads_per_ngram {
                        let hi = base + g;
                        all_row_ids[t * pcfg.n_heads + hi] =
                            ((mixed % (pcfg.head_vocab_sizes[hi] as u64)) as u32
                                + pcfg.head_offsets[hi]) as usize;
                    }
                }
            }
            // Parallelize all t_len * n_heads PLE 4KB NVMe gathers across 8 cores!
            let total_gathers = t_len * pcfg.n_heads;
            let ple_ptr = ple_emb_batch.as_mut_ptr() as usize;
            let n_h = pcfg.n_heads;
            let hd = pcfg.head_dim;
            let sc = pcfg.scale;
            let row_ids_ref = &all_row_ids;
            pool.parallel_for(total_gathers, |gs, ge| {
                for idx in gs..ge {
                    let t = idx / n_h;
                    let hi = idx % n_h;
                    let row_id = row_ids_ref[idx];
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (ple_ptr as *mut f32).add(t * ple_dim + hi * hd),
                            hd,
                        )
                    };
                    let _ = dequantize_row(pcfg.table.ty, pcfg.table.row_slice(gguf, row_id), dst);
                    if sc != 1.0 {
                        for v in dst.iter_mut() {
                            *v *= sc;
                        }
                    }
                }
            });
        }

        let mut hc_xn = vec![0.0f32; t_len * hc_dim];
        let mut hc_inject = vec![0.0f32; t_len * hc_mult];
        let mut xb = vec![0.0f32; t_len * n];
        let mut xb2 = vec![0.0f32; t_len * n];

        for layer in &self.layers {
            // 3a. Optional PLE module
            if let (Some(ref ple), Some(ref pcfg)) = (&layer.ple, &self.ple_cfg) {
                let qb_ple = QuantBatch::new(
                    pool,
                    &ple_emb_batch,
                    t_len,
                    ple_dim,
                    prefers_q8_0(ple.key.ty) || prefers_q8_0(ple.value.ty),
                    prefers_q8_k(ple.key.ty) || prefers_q8_k(ple.value.ty),
                );
                let mut ple_key = vec![0.0f32; t_len * hc_dim];
                let mut ple_val = vec![0.0f32; t_len * n];
                matvec_batch_parallel(pool, gguf, &ple.key, &qb_ple, &mut ple_key, hc_dim);
                matvec_batch_parallel(pool, gguf, &ple.value, &qb_ple, &mut ple_val, n);

                let inv_sqrt_n = 1.0 / (n as f32).sqrt();
                let mut ple_gated = vec![0.0f32; t_len * hc_dim];
                let mut ple_normed = vec![0.0f32; t_len * hc_dim];
                for t in 0..t_len {
                    for c in 0..hc_mult {
                        let off = t * hc_dim + c * n;
                        let w_off = c * n;
                        let k_c = &ple_key[off..off + n];
                        let q_c = &res_hc[off..off + n];
                        let wk = &ple.norm_key[w_off..w_off + n];
                        let wq = &ple.norm_query[w_off..w_off + n];
                        let wc = &ple.norm_conv[w_off..w_off + n];
                        let inv_k = 1.0 / (dot_f32_slices(k_c, k_c) / (n as f32) + self.rms_eps).sqrt();
                        let inv_q = 1.0 / (dot_f32_slices(q_c, q_c) / (n as f32) + self.rms_eps).sqrt();
                        let mut dp = 0.0f32;
                        for i in 0..n {
                            dp += (k_c[i] * inv_k * wk[i]) * (q_c[i] * inv_q * wq[i]);
                        }
                        let s = dp * inv_sqrt_n;
                        let sgn = if s > 0.0 { 1.0 } else if s < 0.0 { -1.0 } else { 0.0 };
                        let gate = sigmoid(sgn * s.abs().max(1e-6).sqrt());
                        let v_t = &ple_val[t * n..(t + 1) * n];
                        let mut ssg = 0.0f32;
                        for i in 0..n {
                            let gv = v_t[i] * gate;
                            ple_gated[off + i] = gv;
                            ssg += gv * gv;
                        }
                        let inv_g = 1.0 / (ssg / (n as f32) + self.rms_eps).sqrt();
                        for i in 0..n {
                            ple_normed[off + i] = ple_gated[off + i] * inv_g * wc[i];
                        }
                    }
                }
                let kern = pcfg.conv_kernel;
                let dil = pcfg.ngram_size;
                let hist = (kern - 1) * dil;
                for ch in 0..hc_dim {
                    let w = &ple.conv1d[ch * kern..(ch + 1) * kern];
                    let mut hbuf = [0.0f32; 16];
                    for s in 0..hist {
                        hbuf[s] = st.ple_conv_state[s * hc_dim + ch];
                    }
                    for t in 0..t_len {
                        let idx = t * hc_dim + ch;
                        let x_cur = ple_normed[idx];
                        let mut acc = w[kern - 1] * x_cur;
                        for k in 0..kern - 1 {
                            acc += w[k] * hbuf[k * dil];
                        }
                        for s in 0..hist.saturating_sub(1) {
                            hbuf[s] = hbuf[s + 1];
                        }
                        if hist > 0 {
                            hbuf[hist - 1] = x_cur;
                        }
                        res_hc[idx] += ple_gated[idx] + silu(acc);
                    }
                    for s in 0..hist {
                        st.ple_conv_state[s * hc_dim + ch] = hbuf[s];
                    }
                }
                if let Some(ref mut vc) = verify_cap {
                    vc.ple_normed = ple_normed;
                }
            }

            // 3b. Pre-mixer HC mix batched
            self.run_hc_mix_batch(gguf, pool, &layer.hc_attn, &res_hc, &mut hc_xn, &mut hc_inject, &mut xb, t_len);

            // 3c. Mixer batched
            match &layer.mixer {
                Qwen4Mixer::GatedDeltaNet {
                    wqkv,
                    wgate,
                    ssm_ba,
                    ssm_ba_mode,
                    ssm_beta,
                    ssm_alpha,
                    ssm_conv1d,
                    ssm_dt_bias,
                    ssm_a,
                    ssm_norm,
                    ssm_out,
                    num_k_heads,
                    num_v_heads,
                    s_v,
                    d_conv,
                    gdn_layer_idx,
                } => {
                    let conv_dim = 2 * num_k_heads * s_v + num_v_heads * s_v;
                    let d_inner = num_v_heads * s_v;
                    let need_0 = prefers_q8_0(wqkv.ty) || prefers_q8_0(wgate.ty)
                        || ssm_ba.as_ref().is_some_and(|w| prefers_q8_0(w.ty));
                    let need_k = prefers_q8_k(wqkv.ty) || prefers_q8_k(wgate.ty)
                        || ssm_ba.as_ref().is_some_and(|w| prefers_q8_k(w.ty));
                    let qb = QuantBatch::new(pool, &xb, t_len, n, need_0, need_k);

                    let mut qkv = vec![0.0f32; t_len * conv_dim];
                    let mut z_buf = vec![0.0f32; t_len * d_inner];
                    let mut ba_buf = vec![0.0f32; t_len * 2 * num_v_heads];
                    matvec_batch_parallel(pool, gguf, wqkv, &qb, &mut qkv, conv_dim);
                    matvec_batch_parallel(pool, gguf, wgate, &qb, &mut z_buf, d_inner);
                    if let Some(ref wba) = ssm_ba {
                        matvec_batch_parallel(pool, gguf, wba, &qb, &mut ba_buf, 2 * num_v_heads);
                    } else {
                        let wb = ssm_beta.as_ref().unwrap();
                        let wa = ssm_alpha.as_ref().unwrap();
                        let mut b_tmp = vec![0.0f32; t_len * num_v_heads];
                        let mut a_tmp = vec![0.0f32; t_len * num_v_heads];
                        matvec_batch_parallel(pool, gguf, wb, &qb, &mut b_tmp, *num_v_heads);
                        matvec_batch_parallel(pool, gguf, wa, &qb, &mut a_tmp, *num_v_heads);
                        for t in 0..t_len {
                            ba_buf[t * 2 * num_v_heads..t * 2 * num_v_heads + num_v_heads]
                                .copy_from_slice(&b_tmp[t * num_v_heads..(t + 1) * num_v_heads]);
                            ba_buf[t * 2 * num_v_heads + num_v_heads..(t + 1) * 2 * num_v_heads]
                                .copy_from_slice(&a_tmp[t * num_v_heads..(t + 1) * num_v_heads]);
                        }
                    }

                    if let Some(ref mut vc) = verify_cap {
                        vc.gdn_qkv[*gdn_layer_idx] = qkv.clone();
                        vc.gdn_ba[*gdn_layer_idx] = ba_buf.clone();
                    }

                    // Conv1d + SiLU across T tokens (parallel over conv_dim channels)
                    let c_off = gdn_layer_idx * conv_dim * (d_conv - 1);
                    let qkv_ptr = qkv.as_mut_ptr() as usize;
                    let cs_ptr = st.gdn_conv_state.as_mut_ptr() as usize;
                    pool.parallel_for(conv_dim, |c_start, c_end| {
                        let qp = qkv_ptr as *mut f32;
                        let cp = cs_ptr as *mut f32;
                        for ch in c_start..c_end {
                            let cw = &ssm_conv1d[ch * d_conv..(ch + 1) * d_conv];
                            let cs = unsafe {
                                std::slice::from_raw_parts_mut(cp.add(c_off + ch * (d_conv - 1)), d_conv - 1)
                            };
                            let (mut s0, mut s1, mut s2) = (cs[0], cs[1], cs[2]);
                            for t in 0..t_len {
                                let p = unsafe { qp.add(t * conv_dim + ch) };
                                let x = unsafe { *p };
                                let y = s0 * cw[0] + s1 * cw[1] + s2 * cw[2] + x * cw[3];
                                unsafe { *p = silu(y) };
                                s0 = s1;
                                s1 = s2;
                                s2 = x;
                            }
                            cs[0] = s0;
                            cs[1] = s1;
                            cs[2] = s2;
                        }
                    });

                    // L2 norm Q & K across T tokens
                    let k_base = num_k_heads * s_v;
                    let v_base = 2 * num_k_heads * s_v;
                    let qkv_ptr2 = qkv.as_mut_ptr() as usize;
                    let eps = self.rms_eps;
                    let n_kh = *num_k_heads;
                    let s = *s_v;
                    pool.parallel_for(t_len, |ts, te| {
                        let qp = qkv_ptr2 as *mut f32;
                        for t in ts..te {
                            for hk in 0..n_kh {
                                let qs = unsafe { std::slice::from_raw_parts_mut(qp.add(t * conv_dim + hk * s), s) };
                                let inv_q = 1.0 / (dot_f32_slices(qs, qs) + eps).sqrt();
                                for v in qs.iter_mut() { *v *= inv_q; }
                                let ks = unsafe { std::slice::from_raw_parts_mut(qp.add(t * conv_dim + k_base + hk * s), s) };
                                let inv_k = 1.0 / (dot_f32_slices(ks, ks) + eps).sqrt();
                                for v in ks.iter_mut() { *v *= inv_k; }
                            }
                        }
                    });

                    // GDN scan across all T tokens in-cache (parallel over 32 V-heads!)
                    let mut gdn_out = vec![0.0f32; t_len * d_inner];
                    let q_scale = 1.0 / (s as f32).sqrt();
                    let ssm_layer_off = gdn_layer_idx * num_v_heads * s * s;
                    let ssm_ptr = st.gdn_ssm_state.as_mut_ptr() as usize;
                    let out_ptr = gdn_out.as_mut_ptr() as usize;
                    let qkv_ref = &qkv[..];
                    let z_ref = &z_buf[..];
                    let ba_ref = &ba_buf[..];
                    let n_vh = *num_v_heads;
                    let ba_mode = *ssm_ba_mode;

                    pool.parallel_for(n_vh, |hv_start, hv_end| {
                        let mut out_head = [0.0f32; 128];
                        for hv in hv_start..hv_end {
                            let hk = hv % n_kh;
                            let m_base = ssm_layer_off + hv * s * s;
                            let m_slice = unsafe {
                                std::slice::from_raw_parts_mut((ssm_ptr as *mut f32).add(m_base), s * s)
                            };
                            for t in 0..t_len {
                                let (b_raw, a_raw) = if ba_mode == 0 {
                                    let r = n_vh / n_kh;
                                    let hkb = hv / r;
                                    let sub = hv % r;
                                    (ba_ref[t * 2 * n_vh + hkb * 2 * r + sub], ba_ref[t * 2 * n_vh + hkb * 2 * r + r + sub])
                                } else {
                                    (ba_ref[t * 2 * n_vh + hv], ba_ref[t * 2 * n_vh + n_vh + hv])
                                };
                                let beta = sigmoid(b_raw);
                                let decay = (softplus(a_raw + ssm_dt_bias[hv]) * ssm_a[hv]).exp();
                                let row_off = t * conv_dim;
                                let q = &qkv_ref[row_off + hk * s..row_off + (hk + 1) * s];
                                let k = &qkv_ref[row_off + k_base + hk * s..row_off + k_base + (hk + 1) * s];
                                let v = &qkv_ref[row_off + v_base + hv * s..row_off + v_base + (hv + 1) * s];
                                let z = &z_ref[t * d_inner + hv * s..t * d_inner + (hv + 1) * s];

                                for row_j in 0..s {
                                    let m_row = &mut m_slice[row_j * s..(row_j + 1) * s];
                                    let mut pred = 0.0f32;
                                    for c in 0..s {
                                        let mv = m_row[c] * decay;
                                        m_row[c] = mv;
                                        pred += mv * k[c];
                                    }
                                    let delta_j = (v[row_j] - pred) * beta;
                                    let mut oj = 0.0f32;
                                    for c in 0..s {
                                        let mv = m_row[c] + delta_j * k[c];
                                        m_row[c] = mv;
                                        oj += mv * q[c];
                                    }
                                    out_head[row_j] = oj * q_scale;
                                }
                                let inv_o = 1.0 / (dot_f32_slices(&out_head[..s], &out_head[..s]) / (s as f32) + eps).sqrt();
                                let out_dst = unsafe {
                                    std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(t * d_inner + hv * s), s)
                                };
                                for j in 0..s {
                                    out_dst[j] = (out_head[j] * inv_o * ssm_norm[j]) * sigmoid(z[j]);
                                }
                            }
                        }
                    });

                    // ssm_out batched + optional mixer LoRA
                    let qb_o = QuantBatch::new(pool, &gdn_out, t_len, d_inner, prefers_q8_0(ssm_out.ty), prefers_q8_k(ssm_out.ty));
                    matvec_batch_parallel(pool, gguf, ssm_out, &qb_o, &mut xb2, n);
                    if let Some(lora) = layer.adapter.as_deref().and_then(|a| a.mixer.as_ref()) {
                        for t in 0..t_len {
                            lora.add_dense(&gdn_out[t * d_inner..(t + 1) * d_inner], &mut xb2[t * n..(t + 1) * n]);
                        }
                    }
                }
                Qwen4Mixer::Attention {
                    wq,
                    wk,
                    wv,
                    wo,
                    q_norm,
                    k_norm,
                    n_head,
                    n_head_kv,
                    head_dim,
                    rope_dim,
                    rope_theta,
                    attn_scale,
                    kv_layer_idx,
                    qsa,
                } => {
                    let q_head_stride = 2 * head_dim;
                    let q_proj_dim = n_head * q_head_stride;
                    let kv_dim = n_head_kv * head_dim;
                    let attn_dim = n_head * head_dim;
                    let need_0 = prefers_q8_0(wq.ty) || prefers_q8_0(wk.ty) || prefers_q8_0(wv.ty);
                    let need_k = prefers_q8_k(wq.ty) || prefers_q8_k(wk.ty) || prefers_q8_k(wv.ty);
                    let qb = QuantBatch::new(pool, &xb, t_len, n, need_0, need_k);

                    let mut q_buf = vec![0.0f32; t_len * q_proj_dim];
                    let mut k_buf = vec![0.0f32; t_len * kv_dim];
                    let mut v_buf = vec![0.0f32; t_len * kv_dim];
                    matvec_batch_parallel(pool, gguf, wq, &qb, &mut q_buf, q_proj_dim);
                    matvec_batch_parallel(pool, gguf, wk, &qb, &mut k_buf, kv_dim);
                    matvec_batch_parallel(pool, gguf, wv, &qb, &mut v_buf, kv_dim);

                    let kv_layer_off = kv_layer_idx * st.max_seq_len * kv_dim;
                    for t in 0..t_len {
                        let pos = pos_start + t;
                        for h in 0..*n_head {
                            let qh = &mut q_buf[t * q_proj_dim + h * q_head_stride..t * q_proj_dim + h * q_head_stride + head_dim];
                            if let Some(ref qn) = q_norm { rms_norm_inplace(qh, qn, self.rms_eps); }
                            apply_neox_rope(qh, pos, *rope_dim, *rope_theta);
                        }
                        for h in 0..*n_head_kv {
                            let kh = &mut k_buf[t * kv_dim + h * head_dim..t * kv_dim + (h + 1) * head_dim];
                            if let Some(ref kn) = k_norm { rms_norm_inplace(kh, kn, self.rms_eps); }
                            apply_neox_rope(kh, pos, *rope_dim, *rope_theta);
                        }
                        let kv_pos_off = kv_layer_off + pos * kv_dim;
                        for i in 0..kv_dim {
                            st.k_cache[kv_pos_off + i] = f32_to_f16(k_buf[t * kv_dim + i]);
                            st.v_cache[kv_pos_off + i] = f32_to_f16(v_buf[t * kv_dim + i]);
                        }
                    }

                    // Update QSA raw & pooled caches
                    if let Some(ref qw) = qsa {
                        let idx_dim = qw.idx_dim;
                        let mut k_raw = vec![0.0f32; t_len * idx_dim];
                        let qb_qk = QuantBatch::new(pool, &xb, t_len, n, prefers_q8_0(qw.k_proj.ty), prefers_q8_k(qw.k_proj.ty));
                        matvec_batch_parallel(pool, gguf, &qw.k_proj, &qb_qk, &mut k_raw, idx_dim);
                        let raw_layer_off = qw.qsa_layer_idx * st.max_seq_len * idx_dim;
                        let max_blocks = (st.max_seq_len / qw.kpool).max(1);
                        for t in 0..t_len {
                            let pos = pos_start + t;
                            for d in 0..idx_dim {
                                st.qsa_k_raw_cache[raw_layer_off + pos * idx_dim + d] =
                                    f32_to_f16(k_raw[t * idx_dim + d]);
                            }
                            if (pos + 1) % qw.kpool == 0 {
                                let b = pos / qw.kpool;
                                let pos0 = b * qw.kpool;
                                let mut pooled = vec![0.0f32; idx_dim];
                                let inv_kp = 1.0 / (qw.kpool as f32);
                                for m in 0..qw.kpool {
                                    let off = raw_layer_off + (pos0 + m) * idx_dim;
                                    for d in 0..idx_dim {
                                        pooled[d] += f16_to_f32(st.qsa_k_raw_cache[off + d]) * inv_kp;
                                    }
                                }
                                rms_norm_inplace(&mut pooled, &qw.k_norm, self.rms_eps);
                                apply_neox_rope(&mut pooled, pos0, *rope_dim, *rope_theta);
                                let pool_off = (qw.qsa_layer_idx * max_blocks + b) * idx_dim;
                                for d in 0..idx_dim {
                                    st.qsa_k_pool_cache[pool_off + d] = f32_to_f16(pooled[d]);
                                }
                            }
                        }
                    }

                    // Causal GQA attention across T tokens & n_head heads
                    let mut attn_out = vec![0.0f32; t_len * attn_dim];
                    let gqa_ratio = n_head / n_head_kv;
                    let hd = *head_dim;
                    let scale = *attn_scale;
                    let k_cache_ref = &st.k_cache[..];
                    let v_cache_ref = &st.v_cache[..];
                    let q_buf_ref = &q_buf[..];
                    let out_ptr = attn_out.as_mut_ptr() as usize;
                    let total_jobs = t_len * n_head;

                    pool.parallel_for(total_jobs, |j_start, j_end| {
                        let mut acc = vec![0.0f32; hd];
                        for job in j_start..j_end {
                            let t = job / n_head;
                            let h = job % n_head;
                            let pos = pos_start + t;
                            let kv_h = h / gqa_ratio;
                            let qh = &q_buf_ref[t * q_proj_dim + h * q_head_stride..t * q_proj_dim + h * q_head_stride + hd];
                            let gh = &q_buf_ref[t * q_proj_dim + h * q_head_stride + hd..t * q_proj_dim + h * q_head_stride + 2 * hd];
                            acc.fill(0.0);
                            let mut max_s = f32::NEG_INFINITY;
                            let mut sum_e = 0.0f32;
                            for p in 0..=pos {
                                let off = kv_layer_off + p * kv_dim + kv_h * hd;
                                let s = dot_f16_f32(&k_cache_ref[off..off + hd], qh) * scale;
                                if s > max_s {
                                    let corr = (max_s - s).exp();
                                    sum_e *= corr;
                                    for a in acc.iter_mut() { *a *= corr; }
                                    max_s = s;
                                }
                                let w = (s - max_s).exp();
                                sum_e += w;
                                crate::simd::axpy_f16(&mut acc, &v_cache_ref[off..off + hd], w);
                            }
                            let inv_sum = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(t * attn_dim + h * hd), hd)
                            };
                            for d in 0..hd {
                                dst[d] = (acc[d] * inv_sum) * sigmoid(gh[d]);
                            }
                        }
                    });

                    // wo batched + optional mixer LoRA
                    let qb_o = QuantBatch::new(pool, &attn_out, t_len, attn_dim, prefers_q8_0(wo.ty), prefers_q8_k(wo.ty));
                    matvec_batch_parallel(pool, gguf, wo, &qb_o, &mut xb2, n);
                    if let Some(lora) = layer.adapter.as_deref().and_then(|a| a.mixer.as_ref()) {
                        for t in 0..t_len {
                            lora.add_dense(&attn_out[t * attn_dim..(t + 1) * attn_dim], &mut xb2[t * n..(t + 1) * n]);
                        }
                    }
                }
            }

            // 3d. Combine mixer output into res_hc
            for t in 0..t_len {
                for c in 0..hc_mult {
                    let w = 2.0 * sigmoid(hc_inject[t * hc_mult + c]);
                    let dst = &mut res_hc[t * hc_dim + c * n..t * hc_dim + (c + 1) * n];
                    let src = &xb2[t * n..(t + 1) * n];
                    for d in 0..n {
                        dst[d] += src[d] * w;
                    }
                }
            }

            // 3e. Pre-FFN HC mix batched
            self.run_hc_mix_batch(gguf, pool, &layer.hc_ffn, &res_hc, &mut hc_xn, &mut hc_inject, &mut xb, t_len);

            // 3f. Router + Expert-Grouped Batched MoE + Batched Shared Expert
            let moe = &layer.moe;
            let need_0 = prefers_q8_0(moe.gate_inp.ty)
                || prefers_q8_0(moe.gate_exps.ty)
                || moe.up_exps.as_ref().is_some_and(|u| prefers_q8_0(u.ty))
                || prefers_q8_0(moe.shexp_gate.ty)
                || prefers_q8_0(moe.shexp_up.ty);
            let need_k = prefers_q8_k(moe.gate_inp.ty)
                || prefers_q8_k(moe.gate_exps.ty)
                || moe.up_exps.as_ref().is_some_and(|u| prefers_q8_k(u.ty))
                || prefers_q8_k(moe.shexp_gate.ty)
                || prefers_q8_k(moe.shexp_up.ty);
            let qb_xb = QuantBatch::new(pool, &xb, t_len, n, need_0, need_k);

            let mut router_logits = vec![0.0f32; t_len * moe.n_expert];
            matvec_batch_parallel(pool, gguf, &moe.gate_inp, &qb_xb, &mut router_logits, moe.n_expert);

            // Group token assignments by expert_id so each expert's weights are loaded ONCE for all tokens hitting it!
            let k_used = moe.k_used.min(16);
            let mut by_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); moe.n_expert];
            for t in 0..t_len {
                let r_slice = &mut router_logits[t * moe.n_expert..(t + 1) * moe.n_expert];
                let max_r = r_slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum_r = 0.0f32;
                for v in r_slice.iter_mut() {
                    *v = (*v - max_r).exp();
                    sum_r += *v;
                }
                let inv_r = 1.0 / sum_r;
                let mut top: [(usize, f32); 16] = [(0, -1.0); 16];
                for (e, &p) in r_slice.iter().enumerate() {
                    let prob = p * inv_r;
                    if prob > top[k_used - 1].1 {
                        top[k_used - 1] = (e, prob);
                        let mut j = k_used - 1;
                        while j > 0 && top[j].1 > top[j - 1].1 {
                            top.swap(j, j - 1);
                            j -= 1;
                        }
                    }
                }
                let top_sum: f32 = top[..k_used].iter().map(|&(_, w)| w).sum();
                let norm_scale = if top_sum > 0.0 { moe.w_scale / top_sum } else { moe.w_scale };
                for &(exp_id, w) in &top[..k_used] {
                    by_expert[exp_id].push((t, w * norm_scale));
                }
            }

            let active_experts: Vec<(usize, Vec<(usize, f32)>)> = by_expert
                .into_iter()
                .enumerate()
                .filter(|(_, v)| !v.is_empty())
                .collect();

            // Shared expert batched first -> xb2 (directly initialized with gated shared expert output!)
            let n_ff_s = moe.n_ff_shexp;
            let mut sg_buf = vec![0.0f32; t_len * n_ff_s];
            let mut su_buf = vec![0.0f32; t_len * n_ff_s];
            matvec_batch_parallel(pool, gguf, &moe.shexp_gate, &qb_xb, &mut sg_buf, n_ff_s);
            matvec_batch_parallel(pool, gguf, &moe.shexp_up, &qb_xb, &mut su_buf, n_ff_s);
            for i in 0..t_len * n_ff_s {
                sg_buf[i] = silu(sg_buf[i]) * su_buf[i];
            }
            let qb_sd = QuantBatch::new(pool, &sg_buf, t_len, n_ff_s, prefers_q8_0(moe.shexp_down.ty), prefers_q8_k(moe.shexp_down.ty));
            matvec_batch_parallel(pool, gguf, &moe.shexp_down, &qb_sd, &mut xb2, n);
            let shared_lora = layer.adapter.as_deref().and_then(|a| a.shared.as_ref());
            for t in 0..t_len {
                if let Some(lora) = shared_lora {
                    lora.add_dense(&sg_buf[t * n_ff_s..(t + 1) * n_ff_s], &mut xb2[t * n..(t + 1) * n]);
                }
                let s_gate = sigmoid(dot_f32_slices(&moe.shexp_gate_inp, &xb[t * n..(t + 1) * n]));
                for d in 0..n {
                    xb2[t * n + d] *= s_gate;
                }
            }

            // Routed experts grouped by expert_id across physical cores (each worker accumulates into private [T, n] buffer!)
            let n_threads = pool.num_threads();
            let mut worker_acc = vec![0.0f32; n_threads * t_len * n];
            let acc_ptr = worker_acc.as_mut_ptr() as usize;
            let routed_lora = layer.adapter.as_deref().and_then(|a| a.routed.as_ref());
            let n_ff_exp = moe.n_ff_exp;
            let n_active = active_experts.len();

            pool.parallel_workers(|tid, n_workers| {
                let dst_all = unsafe {
                    std::slice::from_raw_parts_mut((acc_ptr as *mut f32).add(tid * t_len * n), t_len * n)
                };
                let mut g_toks = Vec::new();
                let mut u_toks = Vec::new();
                let mut d_out = Vec::new();
                let mut q8_0_d = Vec::new();
                let mut q8_k_d = Vec::new();
                let mut idx = tid;
                while idx < n_active {
                    let (exp_id, ref items) = active_experts[idx];
                    let m = items.len();
                    g_toks.resize(m * n_ff_exp, 0.0);
                    u_toks.resize(m * n_ff_exp, 0.0);
                    d_out.resize(m * n, 0.0);

                    // Gate & Up sharing expert weights across all `m` tokens in this group!
                    let g_data = gguf.shard_data(moe.gate_exps.shard);
                    let g_base = moe.gate_exps.offset + exp_id * moe.gate_exps.slice_bytes;
                    let g_rb = moe.gate_exps.row_bytes;
                    let g_ty = moe.gate_exps.ty;

                    let (u_data, u_base, u_rb, u_ty) = if let Some(ref wu) = moe.up_exps {
                        (gguf.shard_data(wu.shard), wu.offset + exp_id * wu.slice_bytes, wu.row_bytes, wu.ty)
                    } else {
                        (g_data, g_base + n_ff_exp * g_rb, g_rb, g_ty)
                    };

                    #[inline]
                    fn eval_expert_mat<'a>(
                        ty: crate::gguf::GgmlType,
                        data: &[u8],
                        base: usize,
                        rb: usize,
                        n_rows: usize,
                        m: usize,
                        get_inp: impl Fn(usize) -> QuantInput<'a>,
                        out: &mut [f32],
                    ) {
                        for r in 0..n_rows {
                            let w_row = &data[base + r * rb..base + (r + 1) * rb];
                            let mut i = 0usize;
                            if m == 5 {
                                let inps = std::array::from_fn::<_, 5, _>(|k| get_inp(k));
                                let vals = vec_dot_row_ntok::<5>(ty, w_row, &inps);
                                for k in 0..5 { out[k * n_rows + r] = vals[k]; }
                                continue;
                            }
                            while i + 4 <= m {
                                let inps = std::array::from_fn::<_, 4, _>(|k| get_inp(i + k));
                                let vals = vec_dot_row_ntok::<4>(ty, w_row, &inps);
                                for k in 0..4 { out[(i + k) * n_rows + r] = vals[k]; }
                                i += 4;
                            }
                            match m - i {
                                3 => {
                                    let inps = std::array::from_fn::<_, 3, _>(|k| get_inp(i + k));
                                    let vals = vec_dot_row_ntok::<3>(ty, w_row, &inps);
                                    for k in 0..3 { out[(i + k) * n_rows + r] = vals[k]; }
                                }
                                2 => {
                                    let inps = std::array::from_fn::<_, 2, _>(|k| get_inp(i + k));
                                    let vals = vec_dot_row_ntok::<2>(ty, w_row, &inps);
                                    for k in 0..2 { out[(i + k) * n_rows + r] = vals[k]; }
                                }
                                1 => {
                                    out[i * n_rows + r] = vec_dot_row(ty, w_row, get_inp(i));
                                }
                                _ => {}
                            }
                        }
                    }

                    eval_expert_mat(g_ty, g_data, g_base, g_rb, n_ff_exp, m, |i| qb_xb.tok(items[i].0), &mut g_toks);
                    eval_expert_mat(u_ty, u_data, u_base, u_rb, n_ff_exp, m, |i| qb_xb.tok(items[i].0), &mut u_toks);

                    for i in 0..m * n_ff_exp {
                        g_toks[i] = silu(g_toks[i]) * u_toks[i];
                    }

                    // Quantize m hidden vectors for down_exps
                    let d_ty = moe.down_exps.ty;
                    let nb0 = if prefers_q8_0(d_ty) { n_ff_exp / 32 } else { 0 };
                    let nbk = if prefers_q8_k(d_ty) { n_ff_exp / 256 } else { 0 };
                    q8_0_d.resize(m * nb0, BlockQ8_0::default());
                    q8_k_d.resize(m * nbk, BlockQ8K::default());
                    for i in 0..m {
                        let row = &g_toks[i * n_ff_exp..(i + 1) * n_ff_exp];
                        if nb0 > 0 { quantize_row_q8_0(row, &mut q8_0_d[i * nb0..(i + 1) * nb0]); }
                        if nbk > 0 { quantize_row_q8_k(row, &mut q8_k_d[i * nbk..(i + 1) * nbk]); }
                    }
                    let d_inp = |i: usize| QuantInput {
                        f32: &g_toks[i * n_ff_exp..(i + 1) * n_ff_exp],
                        q8_0: if nb0 > 0 { &q8_0_d[i * nb0..(i + 1) * nb0] } else { &[] },
                        q8_k: if nbk > 0 { &q8_k_d[i * nbk..(i + 1) * nbk] } else { &[] },
                    };

                    let d_data = gguf.shard_data(moe.down_exps.shard);
                    let d_base = moe.down_exps.offset + exp_id * moe.down_exps.slice_bytes;
                    let d_rb = moe.down_exps.row_bytes;
                    eval_expert_mat(d_ty, d_data, d_base, d_rb, n, m, d_inp, &mut d_out);

                    for (i, &(tok_t, exp_w)) in items.iter().enumerate() {
                        let dst_t = &mut dst_all[tok_t * n..(tok_t + 1) * n];
                        let src = &d_out[i * n..(i + 1) * n];
                        for d in 0..n {
                            dst_t[d] += exp_w * src[d];
                        }
                        if let Some(lora) = routed_lora {
                            lora.add_expert(exp_id, exp_w, &g_toks[i * n_ff_exp..(i + 1) * n_ff_exp], dst_t);
                        }
                    }
                    idx += n_workers;
                }
            });

            // Reduce worker accumulators into xb2
            for tid in 0..n_threads {
                let src = &worker_acc[tid * t_len * n..(tid + 1) * t_len * n];
                for i in 0..t_len * n {
                    xb2[i] += src[i];
                }
            }

            // 3g. Combine FFN output into res_hc
            for t in 0..t_len {
                for c in 0..hc_mult {
                    let w = 2.0 * sigmoid(hc_inject[t * hc_mult + c]);
                    let dst = &mut res_hc[t * hc_dim + c * n..t * hc_dim + (c + 1) * n];
                    let src = &xb2[t * n..(t + 1) * n];
                    for d in 0..n {
                        dst[d] += src[d] * w;
                    }
                }
            }
        }

        // Save last token's trunk hidden state for MTP drafter
        if let Some(ref mut m) = st.mtp {
            let last_off = (t_len - 1) * hc_dim;
            m.pending_h[..hc_dim].copy_from_slice(&res_hc[last_off..last_off + hc_dim]);
        }

        // 4. Final hc_head mix + LM head logits
        if let Some(vc) = verify_cap {
            vc.verify_h[..t_len * hc_dim].copy_from_slice(&res_hc[..t_len * hc_dim]);
            self.run_hc_mix_batch(gguf, pool, &self.hc_head, &res_hc, &mut hc_xn, &mut hc_inject, &mut xb, t_len);
            let need_0 = prefers_q8_0(self.output_weight.ty);
            let need_k = prefers_q8_k(self.output_weight.ty);
            let qb_head = QuantBatch::new(pool, &xb, t_len, n, need_0, need_k);
            matvec_batch_parallel(pool, gguf, &self.output_weight, &qb_head, vc.verify_logits, self.vocab_size);
        } else if let Some(logits) = logits_out {
            let last_off = (t_len - 1) * hc_dim;
            st.res_hc[..hc_dim].copy_from_slice(&res_hc[last_off..last_off + hc_dim]);
            self.run_hc_mix(gguf, pool, st, &self.hc_head, false);
            let inp = prepare_quant_input(
                self.output_weight.ty,
                &st.xb[..n],
                &mut st.xq_8_0,
                &mut st.xq_8_k,
            );
            matvec_parallel(pool, gguf, &self.output_weight, inp, &mut logits[..self.vocab_size]);
        }

        Ok(())
    }

    fn run_hc_mix(
        &self,
        gguf: &GgufFile,
        pool: &ThreadPool,
        st: &mut Qwen4CpuState,
        hc: &HcMixWeights,
        need_inject: bool,
    ) {
        let n = self.n_embd;
        let hc_mult = self.hc_mult;
        let hc_dim = hc_mult * n;
        let low_rank = self.hc_low_rank;
        let inv_hc = 1.0f32 / (hc_mult as f32);

        // 1. Grouped RMSNorm per stream
        for c in 0..hc_mult {
            let off = c * n;
            rms_norm_into(
                &st.res_hc[off..off + n],
                &hc.norm[off..off + n],
                &mut st.hc_xn[off..off + n],
                self.rms_eps,
            );
        }

        // 2. Low-rank down + inject projection
        if let Some(ref w_di) = hc.down_inject {
            let inp = prepare_quant_input(w_di.ty, &st.hc_xn[..hc_dim], &mut st.xq_8_0, &mut st.xq_8_k);
            matvec_parallel(pool, gguf, w_di, inp, &mut st.hc_lo_inj[..low_rank + hc_mult]);
            for i in 0..low_rank {
                st.hc_lo[i] = silu(st.hc_lo_inj[i] * inv_hc);
            }
            if need_inject {
                for c in 0..hc_mult {
                    st.hc_inject[c] = st.hc_lo_inj[low_rank + c] * inv_hc;
                }
            }
        } else {
            let w_d = hc.down.as_ref().unwrap();
            let inp = prepare_quant_input(w_d.ty, &st.hc_xn[..hc_dim], &mut st.xq_8_0, &mut st.xq_8_k);
            matvec_parallel(pool, gguf, w_d, inp, &mut st.hc_lo[..low_rank]);
            for i in 0..low_rank {
                st.hc_lo[i] = silu(st.hc_lo[i] * inv_hc);
            }
            if need_inject {
                let w_inj = hc.inject.as_ref().unwrap();
                let inp_inj = prepare_quant_input(
                    w_inj.ty,
                    &st.hc_xn[..hc_dim],
                    &mut st.xq_8_0,
                    &mut st.xq_8_k,
                );
                matvec_parallel(pool, gguf, w_inj, inp_inj, &mut st.hc_inject[..hc_mult]);
                for c in 0..hc_mult {
                    st.hc_inject[c] *= inv_hc;
                }
            }
        }

        // 3. Up projection -> gate [hc_dim]
        let inp_up = prepare_quant_input(hc.up.ty, &st.hc_lo[..low_rank], &mut st.xq_8_0, &mut st.xq_8_k);
        matvec_parallel(pool, gguf, &hc.up, inp_up, &mut st.hc_gate[..hc_dim]);

        // 4. Gate mean -> st.xb[n_embd] (parallelized across cores!)
        let xn_ref = &st.hc_xn[..hc_dim];
        let g_ref = &st.hc_gate[..hc_dim];
        let xb_ptr = st.xb.as_mut_ptr() as usize;
        pool.parallel_for(n, |ds, de| {
            let dst = unsafe { std::slice::from_raw_parts_mut(xb_ptr as *mut f32, n) };
            for d in ds..de {
                let mut acc = 0.0f32;
                for c in 0..hc_mult {
                    let idx = c * n + d;
                    acc += xn_ref[idx] * sigmoid(g_ref[idx]);
                }
                dst[d] = acc * inv_hc;
            }
        });
    }

    fn run_hc_combine(&self, st: &mut Qwen4CpuState) {
        let n = self.n_embd;
        for c in 0..self.hc_mult {
            let w = 2.0 * sigmoid(st.hc_inject[c]);
            let dst = &mut st.res_hc[c * n..(c + 1) * n];
            let src = &st.xb2[..n];
            for d in 0..n {
                dst[d] += src[d] * w;
            }
        }
    }

    fn forward_one(
        &self,
        gguf: &GgufFile,
        pool: &ThreadPool,
        st: &mut Qwen4CpuState,
        token: u32,
        pos: usize,
        logits_out: Option<&mut [f32]>,
    ) -> Result<(), String> {
        if pos >= st.max_seq_len {
            return Err(format!(
                "sequence position {pos} exceeds configured context length {}",
                st.max_seq_len
            ));
        }
        let n = self.n_embd;
        let hc_mult = self.hc_mult;
        let hc_dim = hc_mult * n;

        let prof = std::env::var_os("NANOLLAMA_PROFILE").is_some();
        let t0 = std::time::Instant::now();
        let (mut us_ple, mut us_hc, mut us_gdn, mut us_attn, mut us_moe, mut us_shexp, mut us_head) =
            (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);

        // 1. Token embedding -> broadcast to all hc_mult streams of res_hc
        let tok_idx = (token as usize).min(self.vocab_size.saturating_sub(1));
        let _ = dequantize_row(
            self.token_embd.ty,
            self.token_embd.row_slice(gguf, tok_idx),
            &mut st.xb[..n],
        );
        for c in 0..hc_mult {
            st.res_hc[c * n..(c + 1) * n].copy_from_slice(&st.xb[..n]);
        }

        // 2. PLE n-gram hash + gather (streamed from NVMe via mmap, never resident)
        if let Some(ref pcfg) = self.ple_cfg {
            let old_prev2 = st.ple_prev[0];
            let old_prev1 = st.ple_prev[1];
            let mut ctx = [0u32; 4];
            ctx[0] = token;
            let mut cut = false;
            for s in 1..pcfg.ngram_size {
                let pt = if !cut {
                    if s == 1 {
                        old_prev1
                    } else if s == 2 {
                        old_prev2
                    } else {
                        u32::MAX
                    }
                } else {
                    u32::MAX
                };
                cut = cut || pt == u32::MAX || pt == pcfg.eos_token_id;
                ctx[s] = if cut { pcfg.eos_token_id } else { pt };
            }
            st.ple_prev[0] = old_prev1;
            st.ple_prev[1] = token;

            let mut row_ids = [0usize; 16];
            for ng in 2..=pcfg.ngram_size {
                let mut mixed = (ctx[0] as u64).wrapping_mul(pcfg.mult[0]);
                for j in 1..ng {
                    mixed ^= (ctx[j] as u64).wrapping_mul(pcfg.mult[j]);
                }
                let base = (ng - 2) * pcfg.heads_per_ngram;
                for g in 0..pcfg.heads_per_ngram {
                    let hi = base + g;
                    row_ids[hi] = ((mixed % (pcfg.head_vocab_sizes[hi] as u64)) as u32
                        + pcfg.head_offsets[hi]) as usize;
                }
            }
            // Parallelize the 16 PLE gathers so NVMe services random 4KB faults concurrently (QD=8..16)!
            let ple_ptr = st.ple_emb.as_mut_ptr() as usize;
            let hd = pcfg.head_dim;
            let sc = pcfg.scale;
            let n_h = pcfg.n_heads;
            pool.parallel_for(n_h, |hs, he| {
                for hi in hs..he {
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut((ple_ptr as *mut f32).add(hi * hd), hd)
                    };
                    let _ = dequantize_row(
                        pcfg.table.ty,
                        pcfg.table.row_slice(gguf, row_ids[hi]),
                        dst,
                    );
                    if sc != 1.0 {
                        for v in dst.iter_mut() {
                            *v *= sc;
                        }
                    }
                }
            });
        }

        if prof {
            us_ple += t0.elapsed().as_micros() as u64;
        }

        // 3. Transformer layers
        for layer in &self.layers {
            let tl0 = if prof { std::time::Instant::now() } else { t0 };
            // 3a. Optional PLE (Engram) module
            if let (Some(ref ple), Some(ref pcfg)) = (&layer.ple, &self.ple_cfg) {
                let ple_dim = pcfg.n_heads * pcfg.head_dim;
                let inp_k = prepare_quant_input(
                    ple.key.ty,
                    &st.ple_emb[..ple_dim],
                    &mut st.xq_8_0,
                    &mut st.xq_8_k,
                );
                matvec_parallel(pool, gguf, &ple.key, inp_k, &mut st.ple_key[..hc_dim]);
                let inp_v = prepare_quant_input(
                    ple.value.ty,
                    &st.ple_emb[..ple_dim],
                    &mut st.xq_8_0,
                    &mut st.xq_8_k,
                );
                matvec_parallel(pool, gguf, &ple.value, inp_v, &mut st.ple_val[..n]);

                let inv_sqrt_n = 1.0 / (n as f32).sqrt();
                for c in 0..hc_mult {
                    let off = c * n;
                    let k_c = &st.ple_key[off..off + n];
                    let q_c = &st.res_hc[off..off + n];
                    let wk = &ple.norm_key[off..off + n];
                    let wq = &ple.norm_query[off..off + n];
                    let wc = &ple.norm_conv[off..off + n];
                    let inv_k = 1.0 / (dot_f32_slices(k_c, k_c) / (n as f32) + self.rms_eps).sqrt();
                    let inv_q = 1.0 / (dot_f32_slices(q_c, q_c) / (n as f32) + self.rms_eps).sqrt();
                    let mut dp = 0.0f32;
                    for i in 0..n {
                        dp += (k_c[i] * inv_k * wk[i]) * (q_c[i] * inv_q * wq[i]);
                    }
                    let s = dp * inv_sqrt_n;
                    let sgn = if s > 0.0 {
                        1.0
                    } else if s < 0.0 {
                        -1.0
                    } else {
                        0.0
                    };
                    let gate = sigmoid(sgn * s.abs().max(1e-6).sqrt());
                    let g_dst = &mut st.ple_gated[off..off + n];
                    let mut ssg = 0.0f32;
                    for i in 0..n {
                        let gv = st.ple_val[i] * gate;
                        g_dst[i] = gv;
                        ssg += gv * gv;
                    }
                    let inv_g = 1.0 / (ssg / (n as f32) + self.rms_eps).sqrt();
                    let n_dst = &mut st.ple_normed[off..off + n];
                    for i in 0..n {
                        n_dst[i] = g_dst[i] * inv_g * wc[i];
                    }
                }

                // Dilated causal depthwise conv1d + SiLU + res_hc += gated + conv_out
                let kern = pcfg.conv_kernel;
                let dil = pcfg.ngram_size;
                let hist = (kern - 1) * dil;
                for ch in 0..hc_dim {
                    let w = &ple.conv1d[ch * kern..(ch + 1) * kern];
                    let x_cur = st.ple_normed[ch];
                    let mut acc = w[kern - 1] * x_cur;
                    for k in 0..kern - 1 {
                        acc += w[k] * st.ple_conv_state[k * dil * hc_dim + ch];
                    }
                    for s in 0..hist.saturating_sub(1) {
                        st.ple_conv_state[s * hc_dim + ch] =
                            st.ple_conv_state[(s + 1) * hc_dim + ch];
                    }
                    if hist > 0 {
                        st.ple_conv_state[(hist - 1) * hc_dim + ch] = x_cur;
                    }
                    st.res_hc[ch] += st.ple_gated[ch] + silu(acc);
                }
            }

            if prof { us_ple += tl0.elapsed().as_micros() as u64; }
            let tl1 = if prof { std::time::Instant::now() } else { t0 };
            // 3b. Pre-mixer Hyper-Connection mix -> st.xb
            self.run_hc_mix(gguf, pool, st, &layer.hc_attn, true);
            if prof { us_hc += tl1.elapsed().as_micros() as u64; }
            let tl2 = if prof { std::time::Instant::now() } else { t0 };

            // 3c. Mixer (GatedDeltaNet or QSA Attention) -> st.xb2
            match &layer.mixer {
                Qwen4Mixer::GatedDeltaNet {
                    wqkv,
                    wgate,
                    ssm_ba,
                    ssm_ba_mode,
                    ssm_beta,
                    ssm_alpha,
                    ssm_conv1d,
                    ssm_dt_bias,
                    ssm_a,
                    ssm_norm,
                    ssm_out,
                    num_k_heads,
                    num_v_heads,
                    s_v,
                    d_conv,
                    gdn_layer_idx,
                } => {
                    let conv_dim = 2 * num_k_heads * s_v + num_v_heads * s_v;
                    let d_inner = num_v_heads * s_v;

                    // Quantize xb ONCE and fuse wqkv + wgate + ssm_ba into 1 barrier!
                    let nb_0 = n / 32;
                    let nb_k = n / 256;
                    let need_0 = prefers_q8_0(wqkv.ty) || prefers_q8_0(wgate.ty)
                        || ssm_ba.as_ref().is_some_and(|w| prefers_q8_0(w.ty))
                        || ssm_beta.as_ref().is_some_and(|w| prefers_q8_0(w.ty))
                        || ssm_alpha.as_ref().is_some_and(|w| prefers_q8_0(w.ty));
                    let need_k = prefers_q8_k(wqkv.ty) || prefers_q8_k(wgate.ty)
                        || ssm_ba.as_ref().is_some_and(|w| prefers_q8_k(w.ty))
                        || ssm_beta.as_ref().is_some_and(|w| prefers_q8_k(w.ty))
                        || ssm_alpha.as_ref().is_some_and(|w| prefers_q8_k(w.ty));
                    if need_0 { quantize_row_q8_0(&st.xb[..n], &mut st.xq_8_0[..nb_0]); }
                    if need_k { quantize_row_q8_k(&st.xb[..n], &mut st.xq_8_k[..nb_k]); }
                    let inp_xb = QuantInput {
                        f32: &st.xb[..n],
                        q8_0: &st.xq_8_0[..nb_0],
                        q8_k: &st.xq_8_k[..nb_k],
                    };
                    if let Some(ref wba) = ssm_ba {
                        let specs = [
                            (wqkv, st.qkv.as_mut_ptr() as usize, conv_dim),
                            (wgate, st.z_buf.as_mut_ptr() as usize, d_inner),
                            (wba, st.ba_buf.as_mut_ptr() as usize, 2 * num_v_heads),
                        ];
                        matvec_multi_parallel(pool, gguf, &specs, inp_xb);
                    } else {
                        let wb = ssm_beta.as_ref().unwrap();
                        let wa = ssm_alpha.as_ref().unwrap();
                        let specs = [
                            (wqkv, st.qkv.as_mut_ptr() as usize, conv_dim),
                            (wgate, st.z_buf.as_mut_ptr() as usize, d_inner),
                            (wb, st.ba_buf.as_mut_ptr() as usize, *num_v_heads),
                            (wa, unsafe { st.ba_buf.as_mut_ptr().add(*num_v_heads) } as usize, *num_v_heads),
                        ];
                        matvec_multi_parallel(pool, gguf, &specs, inp_xb);
                    }

                    // Parallel causal depthwise conv1d + SiLU on qkv (8,192 channels across 8 cores!)
                    let c_off = gdn_layer_idx * conv_dim * (d_conv - 1);
                    let qkv_ptr_c = st.qkv.as_mut_ptr() as usize;
                    let cs_ptr_c = st.gdn_conv_state.as_mut_ptr() as usize;
                    let dc = *d_conv;
                    pool.parallel_for(conv_dim, |ch_start, ch_end| {
                        let qp = qkv_ptr_c as *mut f32;
                        let cp = cs_ptr_c as *mut f32;
                        for ch in ch_start..ch_end {
                            let cw = &ssm_conv1d[ch * dc..(ch + 1) * dc];
                            let cs = unsafe {
                                std::slice::from_raw_parts_mut(cp.add(c_off + ch * (dc - 1)), dc - 1)
                            };
                            let x = unsafe { *qp.add(ch) };
                            let y = cs[0] * cw[0] + cs[1] * cw[1] + cs[2] * cw[2] + x * cw[3];
                            unsafe { *qp.add(ch) = silu(y) };
                            cs[0] = cs[1];
                            cs[1] = cs[2];
                            cs[2] = x;
                        }
                    });

                    // Beta & gate per V-head
                    let mut beta_v = [0.0f32; 64];
                    let mut gate_v = [0.0f32; 64];
                    for hv in 0..*num_v_heads {
                        let (b_raw, a_raw) = if *ssm_ba_mode == 0 {
                            let r = num_v_heads / num_k_heads;
                            let hk = hv / r;
                            let sub = hv % r;
                            (st.ba_buf[hk * 2 * r + sub], st.ba_buf[hk * 2 * r + r + sub])
                        } else {
                            (st.ba_buf[hv], st.ba_buf[num_v_heads + hv])
                        };
                        beta_v[hv] = sigmoid(b_raw);
                        gate_v[hv] = softplus(a_raw + ssm_dt_bias[hv]) * ssm_a[hv];
                    }

                    // L2-norm Q and K heads
                    let k_base = num_k_heads * s_v;
                    let v_base = 2 * num_k_heads * s_v;
                    for hk in 0..*num_k_heads {
                        let qs = &mut st.qkv[hk * s_v..(hk + 1) * s_v];
                        let inv_q = 1.0 / (dot_f32_slices(qs, qs) + self.rms_eps).sqrt();
                        for v in qs.iter_mut() {
                            *v *= inv_q;
                        }
                        let ks = &mut st.qkv[k_base + hk * s_v..k_base + (hk + 1) * s_v];
                        let inv_k = 1.0 / (dot_f32_slices(ks, ks) + self.rms_eps).sqrt();
                        for v in ks.iter_mut() {
                            *v *= inv_k;
                        }
                    }

                    // Parallel recurrent GDN update across 32 V-heads
                    let s = *s_v;
                    let q_scale = 1.0 / (s as f32).sqrt();
                    let ssm_layer_off = gdn_layer_idx * num_v_heads * s * s;
                    let ssm_ptr = st.gdn_ssm_state.as_mut_ptr() as usize;
                    let out_ptr = st.gdn_out.as_mut_ptr() as usize;
                    let qkv_ref = &st.qkv[..conv_dim];
                    let z_ref = &st.z_buf[..d_inner];
                    let eps = self.rms_eps;
                    let n_kh = *num_k_heads;
                    let n_vh = *num_v_heads;

                    pool.parallel_for(n_vh, |hv_start, hv_end| {
                        let mut out_head = [0.0f32; 128];
                        for hv in hv_start..hv_end {
                            let hk = hv % n_kh;
                            let q = &qkv_ref[hk * s..(hk + 1) * s];
                            let k = &qkv_ref[k_base + hk * s..k_base + (hk + 1) * s];
                            let v = &qkv_ref[v_base + hv * s..v_base + (hv + 1) * s];
                            let z = &z_ref[hv * s..(hv + 1) * s];
                            let decay = gate_v[hv].exp();
                            let beta = beta_v[hv];
                            let m_base = ssm_layer_off + hv * s * s;
                            let m_slice = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (ssm_ptr as *mut f32).add(m_base),
                                    s * s,
                                )
                            };

                            for row_j in 0..s {
                                let m_row = &mut m_slice[row_j * s..(row_j + 1) * s];
                                out_head[row_j] = gdn_row_step(m_row, k, q, decay, beta, v[row_j]) * q_scale;
                            }

                            let inv_o = 1.0
                                / (dot_f32_slices(&out_head[..s], &out_head[..s]) / (s as f32) + eps)
                                    .sqrt();
                            let out_dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (out_ptr as *mut f32).add(hv * s),
                                    s,
                                )
                            };
                            for j in 0..s {
                                out_dst[j] = (out_head[j] * inv_o * ssm_norm[j]) * sigmoid(z[j]);
                            }
                        }
                    });

                    // ssm_out projection + optional mixer LoRA
                    let inp_o = prepare_quant_input(
                        ssm_out.ty,
                        &st.gdn_out[..d_inner],
                        &mut st.xq_8_0,
                        &mut st.xq_8_k,
                    );
                    matvec_parallel(pool, gguf, ssm_out, inp_o, &mut st.xb2[..n]);
                    if let Some(lora) = layer.adapter.as_deref().and_then(|a| a.mixer.as_ref()) {
                        lora.add_dense(&st.gdn_out[..d_inner], &mut st.xb2[..n]);
                    }
                }
                Qwen4Mixer::Attention {
                    wq,
                    wk,
                    wv,
                    wo,
                    q_norm,
                    k_norm,
                    n_head,
                    n_head_kv,
                    head_dim,
                    rope_dim,
                    rope_theta,
                    attn_scale,
                    kv_layer_idx,
                    qsa,
                } => {
                    let q_head_stride = 2 * head_dim;
                    let q_proj_dim = n_head * q_head_stride;
                    let kv_dim = n_head_kv * head_dim;
                    let attn_dim = n_head * head_dim;

                    let nb_0 = n / 32;
                    let nb_k = n / 256;
                    let need_0 = prefers_q8_0(wq.ty) || prefers_q8_0(wk.ty) || prefers_q8_0(wv.ty);
                    let need_k = prefers_q8_k(wq.ty) || prefers_q8_k(wk.ty) || prefers_q8_k(wv.ty);
                    if need_0 { quantize_row_q8_0(&st.xb[..n], &mut st.xq_8_0[..nb_0]); }
                    if need_k { quantize_row_q8_k(&st.xb[..n], &mut st.xq_8_k[..nb_k]); }
                    let inp_qkv = QuantInput {
                        f32: &st.xb[..n],
                        q8_0: &st.xq_8_0[..nb_0],
                        q8_k: &st.xq_8_k[..nb_k],
                    };
                    let qkv_specs = [
                        (wq, st.q_buf.as_mut_ptr() as usize, q_proj_dim),
                        (wk, st.k_buf.as_mut_ptr() as usize, kv_dim),
                        (wv, st.v_buf.as_mut_ptr() as usize, kv_dim),
                    ];
                    matvec_multi_parallel(pool, gguf, &qkv_specs, inp_qkv);

                    // Per-head Q norm + NeoX RoPE (only first head_dim of each 2*head_dim slice)
                    for h in 0..*n_head {
                        let qh = &mut st.q_buf[h * q_head_stride..h * q_head_stride + head_dim];
                        if let Some(ref qn) = q_norm {
                            rms_norm_inplace(qh, qn, self.rms_eps);
                        }
                        apply_neox_rope(qh, pos, *rope_dim, *rope_theta);
                    }
                    // Per-head K norm + NeoX RoPE
                    for h in 0..*n_head_kv {
                        let kh = &mut st.k_buf[h * head_dim..(h + 1) * head_dim];
                        if let Some(ref kn) = k_norm {
                            rms_norm_inplace(kh, kn, self.rms_eps);
                        }
                        apply_neox_rope(kh, pos, *rope_dim, *rope_theta);
                    }

                    // Store K/V into F16 KV cache
                    let kv_layer_off = kv_layer_idx * st.max_seq_len * kv_dim;
                    let kv_pos_off = kv_layer_off + pos * kv_dim;
                    for i in 0..kv_dim {
                        st.k_cache[kv_pos_off + i] = f32_to_f16(st.k_buf[i]);
                        st.v_cache[kv_pos_off + i] = f32_to_f16(st.v_buf[i]);
                    }

                    // Optional QSA indexer update & sparse block selection
                    let mut selected_blocks: Option<Vec<usize>> = None;
                    let mut qsa_tail_start = 0usize;
                    if let Some(ref qw) = qsa {
                        let idx_dim = qw.idx_dim;
                        let inp_qk = prepare_quant_input(
                            qw.k_proj.ty,
                            &st.xb[..n],
                            &mut st.xq_8_0,
                            &mut st.xq_8_k,
                        );
                        matvec_parallel(pool, gguf, &qw.k_proj, inp_qk, &mut st.qsa_k_raw[..idx_dim]);
                        let raw_layer_off = qw.qsa_layer_idx * st.max_seq_len * idx_dim;
                        for d in 0..idx_dim {
                            st.qsa_k_raw_cache[raw_layer_off + pos * idx_dim + d] =
                                f32_to_f16(st.qsa_k_raw[d]);
                        }
                        if (pos + 1) % qw.kpool == 0 {
                            let b = pos / qw.kpool;
                            let pos0 = b * qw.kpool;
                            let mut pooled = vec![0.0f32; idx_dim];
                            let inv_kp = 1.0 / (qw.kpool as f32);
                            for m in 0..qw.kpool {
                                let off = raw_layer_off + (pos0 + m) * idx_dim;
                                for d in 0..idx_dim {
                                    pooled[d] += f16_to_f32(st.qsa_k_raw_cache[off + d]) * inv_kp;
                                }
                            }
                            rms_norm_inplace(&mut pooled, &qw.k_norm, self.rms_eps);
                            apply_neox_rope(&mut pooled, pos0, *rope_dim, *rope_theta);
                            let max_blocks = (st.max_seq_len / qw.kpool).max(1);
                            let pool_off = (qw.qsa_layer_idx * max_blocks + b) * idx_dim;
                            for d in 0..idx_dim {
                                st.qsa_k_pool_cache[pool_off + d] = f32_to_f16(pooled[d]);
                            }
                        }

                        if pos + 1 > qw.top_k + qw.kpool - 1 {
                            let inp_qq = prepare_quant_input(
                                qw.q_proj.ty,
                                &st.xb[..n],
                                &mut st.xq_8_0,
                                &mut st.xq_8_k,
                            );
                            let q_idx_dim = qw.n_idx_h * idx_dim;
                            matvec_parallel(pool, gguf, &qw.q_proj, inp_qq, &mut st.qsa_q_buf[..q_idx_dim]);
                            for h in 0..qw.n_idx_h {
                                let qh = &mut st.qsa_q_buf[h * idx_dim..(h + 1) * idx_dim];
                                rms_norm_inplace(qh, &qw.q_norm, self.rms_eps);
                                apply_neox_rope(qh, pos, *rope_dim, *rope_theta);
                            }
                            let n_full = (pos + 1) / qw.kpool;
                            let max_blocks = (st.max_seq_len / qw.kpool).max(1);
                            let pool_layer_off = qw.qsa_layer_idx * max_blocks * idx_dim;
                            let inv_sqrt_idx = 1.0 / (idx_dim as f32).sqrt();
                            let mut scored: Vec<(f32, usize)> = Vec::with_capacity(n_full);
                            for b in 0..n_full {
                                let kp = &st.qsa_k_pool_cache
                                    [pool_layer_off + b * idx_dim..pool_layer_off + (b + 1) * idx_dim];
                                let mut tot = 0.0f32;
                                for h in 0..qw.n_idx_h {
                                    let qh = &st.qsa_q_buf[h * idx_dim..(h + 1) * idx_dim];
                                    tot += dot_f16_f32(kp, qh).max(0.0);
                                }
                                scored.push((tot * inv_sqrt_idx, b));
                            }
                            let top_b = qw.top_k / qw.kpool;
                            if scored.len() > top_b {
                                scored.select_nth_unstable_by(top_b, |a, b| b.0.total_cmp(&a.0));
                                scored.truncate(top_b);
                            }
                            let mut blks: Vec<usize> = scored.into_iter().map(|(_, b)| b).collect();
                            blks.sort_unstable();
                            qsa_tail_start = n_full * qw.kpool;
                            selected_blocks = Some(blks);
                        }
                    }

                    // GQA attention with per-head sigmoid(gate) across 16 heads in parallel
                    let gqa_ratio = n_head / n_head_kv;
                    let hd = *head_dim;
                    let scale = *attn_scale;
                    let k_cache_ref = &st.k_cache[..];
                    let v_cache_ref = &st.v_cache[..];
                    let q_buf_ref = &st.q_buf[..q_proj_dim];
                    let out_ptr = st.attn_out.as_mut_ptr() as usize;
                    let kpool = qsa.as_ref().map(|q| q.kpool).unwrap_or(0);
                    let sel_ref = selected_blocks.as_deref();

                    pool.parallel_for(*n_head, |h_start, h_end| {
                        let mut acc = vec![0.0f32; hd];
                        for h in h_start..h_end {
                            let kv_h = h / gqa_ratio;
                            let qh = &q_buf_ref[h * q_head_stride..h * q_head_stride + hd];
                            let gh = &q_buf_ref[h * q_head_stride + hd..h * q_head_stride + 2 * hd];
                            acc.fill(0.0);
                            let mut max_s = f32::NEG_INFINITY;
                            let mut sum_e = 0.0f32;

                            let mut attend_pos = |p: usize| {
                                let off = kv_layer_off + p * kv_dim + kv_h * hd;
                                let s = dot_f16_f32(&k_cache_ref[off..off + hd], qh) * scale;
                                if s > max_s {
                                    let corr = (max_s - s).exp();
                                    sum_e *= corr;
                                    for a in acc.iter_mut() {
                                        *a *= corr;
                                    }
                                    max_s = s;
                                }
                                let w = (s - max_s).exp();
                                sum_e += w;
                                axpy_f16(&mut acc, &v_cache_ref[off..off + hd], w);
                            };

                            if let Some(blks) = sel_ref {
                                for &b in blks {
                                    let p0 = b * kpool;
                                    for m in 0..kpool {
                                        attend_pos(p0 + m);
                                    }
                                }
                                for p in qsa_tail_start..=pos {
                                    attend_pos(p);
                                }
                            } else {
                                for p in 0..=pos {
                                    attend_pos(p);
                                }
                            }

                            let inv_sum = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (out_ptr as *mut f32).add(h * hd),
                                    hd,
                                )
                            };
                            for d in 0..hd {
                                dst[d] = (acc[d] * inv_sum) * sigmoid(gh[d]);
                            }
                        }
                    });

                    // wo projection + optional mixer LoRA
                    let inp_o = prepare_quant_input(
                        wo.ty,
                        &st.attn_out[..attn_dim],
                        &mut st.xq_8_0,
                        &mut st.xq_8_k,
                    );
                    matvec_parallel(pool, gguf, wo, inp_o, &mut st.xb2[..n]);
                    if let Some(lora) = layer.adapter.as_deref().and_then(|a| a.mixer.as_ref()) {
                        lora.add_dense(&st.attn_out[..attn_dim], &mut st.xb2[..n]);
                    }
                }
            }

            if prof {
                match layer.mixer {
                    Qwen4Mixer::GatedDeltaNet { .. } => us_gdn += tl2.elapsed().as_micros() as u64,
                    Qwen4Mixer::Attention { .. } => us_attn += tl2.elapsed().as_micros() as u64,
                }
            }
            let tl3 = if prof { std::time::Instant::now() } else { t0 };
            // 3d. Combine mixer output into res_hc
            self.run_hc_combine(st);

            // 3e. Pre-FFN Hyper-Connection mix -> st.xb
            self.run_hc_mix(gguf, pool, st, &layer.hc_ffn, true);
            if prof { us_hc += tl3.elapsed().as_micros() as u64; }
            let tl4 = if prof { std::time::Instant::now() } else { t0 };

            // 3f. MoE (256 routed experts, top-8) + Shared Expert -> st.xb2
            let moe = &layer.moe;
            let inp_r = prepare_quant_input(
                moe.gate_inp.ty,
                &st.xb[..n],
                &mut st.xq_8_0,
                &mut st.xq_8_k,
            );
            matvec_parallel(pool, gguf, &moe.gate_inp, inp_r, &mut st.router_logits[..moe.n_expert]);

            // Softmax over router logits + top-k selection + normalization
            let max_r = st.router_logits[..moe.n_expert]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let mut sum_r = 0.0f32;
            for v in st.router_logits[..moe.n_expert].iter_mut() {
                *v = (*v - max_r).exp();
                sum_r += *v;
            }
            let inv_r = 1.0 / sum_r;
            let mut top: [(usize, f32); 16] = [(0, -1.0); 16];
            let k_used = moe.k_used.min(16);
            for (e, &p) in st.router_logits[..moe.n_expert].iter().enumerate() {
                let prob = p * inv_r;
                if prob > top[k_used - 1].1 {
                    top[k_used - 1] = (e, prob);
                    let mut j = k_used - 1;
                    while j > 0 && top[j].1 > top[j - 1].1 {
                        top.swap(j, j - 1);
                        j -= 1;
                    }
                }
            }
            let top_sum: f32 = top[..k_used].iter().map(|&(_, w)| w).sum();
            let norm_scale = if top_sum > 0.0 {
                moe.w_scale / top_sum
            } else {
                moe.w_scale
            };
            for item in top[..k_used].iter_mut() {
                item.1 *= norm_scale;
            }

            st.xb2[..n].fill(0.0);

            // Single-barrier expert-parallel MoE: 1 thread per routed expert (zero heap allocs!)
            let routed_lora = layer.adapter.as_deref().and_then(|a| a.routed.as_ref());
            let shared_lora = layer.adapter.as_deref().and_then(|a| a.shared.as_ref());
            let n_ff_exp = moe.n_ff_exp;

            // Pre-quantize xb once into both Q8_K and Q8_0 (if needed) on stack/state
            let xb_slice = &st.xb[..n];
            let nb_k = n / 256;
            let nb_0 = n / 32;
            let need_k = prefers_q8_k(moe.gate_exps.ty)
                || moe.up_exps.as_ref().is_some_and(|u| prefers_q8_k(u.ty))
                || prefers_q8_k(moe.shexp_gate.ty)
                || prefers_q8_k(moe.shexp_up.ty);
            let need_0 = prefers_q8_0(moe.gate_exps.ty)
                || moe.up_exps.as_ref().is_some_and(|u| prefers_q8_0(u.ty))
                || prefers_q8_0(moe.shexp_gate.ty)
                || prefers_q8_0(moe.shexp_up.ty);
            if need_k {
                quantize_row_q8_k(xb_slice, &mut st.xq_8_k[..nb_k]);
            }
            if need_0 {
                quantize_row_q8_0(xb_slice, &mut st.xq_8_0[..nb_0]);
            }
            let inp_xb = QuantInput {
                f32: xb_slice,
                q8_0: &st.xq_8_0[..nb_0],
                q8_k: &st.xq_8_k[..nb_k],
            };

            let exp_outs_ptr = st.exp_outs.as_mut_ptr() as usize;
            let top_slice = &top[..k_used];
            pool.parallel_for(k_used, |e_start, e_end| {
                let mut gate_buf = [0.0f32; 1024];
                let mut up_buf = [0.0f32; 1024];
                let mut local_q8_k = [BlockQ8K::default(); 4];
                let mut local_q8_0 = [BlockQ8_0::default(); 32];
                for slot in e_start..e_end {
                    let (exp_id, _exp_w) = top_slice[slot];
                    if let Some(ref w_up) = moe.up_exps {
                        matvec_single_thread(gguf, &moe.gate_exps, exp_id, 0, n_ff_exp, inp_xb, &mut gate_buf[..n_ff_exp]);
                        matvec_single_thread(gguf, w_up, exp_id, 0, n_ff_exp, inp_xb, &mut up_buf[..n_ff_exp]);
                    } else {
                        matvec_single_thread(gguf, &moe.gate_exps, exp_id, 0, n_ff_exp, inp_xb, &mut gate_buf[..n_ff_exp]);
                        matvec_single_thread(gguf, &moe.gate_exps, exp_id, n_ff_exp, n_ff_exp, inp_xb, &mut up_buf[..n_ff_exp]);
                    }
                    for i in 0..n_ff_exp {
                        gate_buf[i] = silu(gate_buf[i]) * up_buf[i];
                    }
                    let inp_d = prepare_quant_input(
                        moe.down_exps.ty,
                        &gate_buf[..n_ff_exp],
                        &mut local_q8_0,
                        &mut local_q8_k,
                    );
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut((exp_outs_ptr as *mut f32).add(slot * n), n)
                    };
                    matvec_single_thread(gguf, &moe.down_exps, exp_id, 0, n, inp_d, dst);
                    if let Some(lora) = routed_lora {
                        lora.add_expert(exp_id, 1.0, &gate_buf[..n_ff_exp], dst);
                    }
                }
            });

            // Weighted reduction of k_used expert outputs into st.xb2
            let w0 = top[0].1;
            for d in 0..n {
                st.xb2[d] = w0 * st.exp_outs[d];
            }
            for slot in 1..k_used {
                let ws = top[slot].1;
                let src = &st.exp_outs[slot * n..(slot + 1) * n];
                for d in 0..n {
                    st.xb2[d] += ws * src[d];
                }
            }

            if prof { us_moe += tl4.elapsed().as_micros() as u64; }
            let tl5 = if prof { std::time::Instant::now() } else { t0 };
            // Shared expert (reuses inp_xb! Fused gate+up in 1 barrier!) + shared LoRA (before scalar sigmoid gate!)
            let n_ff_s = moe.n_ff_shexp;
            let sh_specs = [
                (&moe.shexp_gate, st.shexp_gate_buf.as_mut_ptr() as usize, n_ff_s),
                (&moe.shexp_up, st.shexp_up_buf.as_mut_ptr() as usize, n_ff_s),
            ];
            matvec_multi_parallel(pool, gguf, &sh_specs, inp_xb);
            for i in 0..n_ff_s {
                st.shexp_gate_buf[i] = silu(st.shexp_gate_buf[i]) * st.shexp_up_buf[i];
            }
            let inp_sd = prepare_quant_input(
                moe.shexp_down.ty,
                &st.shexp_gate_buf[..n_ff_s],
                &mut st.xq_8_0,
                &mut st.xq_8_k,
            );
            matvec_parallel(pool, gguf, &moe.shexp_down, inp_sd, &mut st.shexp_out[..n]);
            if let Some(lora) = shared_lora {
                lora.add_dense(&st.shexp_gate_buf[..n_ff_s], &mut st.shexp_out[..n]);
            }
            let s_gate = sigmoid(dot_f32_slices(&moe.shexp_gate_inp, &st.xb[..n]));
            for d in 0..n {
                st.xb2[d] += s_gate * st.shexp_out[d];
            }

            if prof { us_shexp += tl5.elapsed().as_micros() as u64; }
            let tl6 = if prof { std::time::Instant::now() } else { t0 };
            // 3g. Combine FFN output into res_hc
            self.run_hc_combine(st);
            if prof { us_hc += tl6.elapsed().as_micros() as u64; }
        }

        // Save trunk hidden state for MTP drafter
        if let Some(ref mut m) = st.mtp {
            let hc_dim = self.hc_mult * self.n_embd;
            m.pending_h[..hc_dim].copy_from_slice(&st.res_hc[..hc_dim]);
        }

        // 4. Final hc_head mix + LM head logits
        if let Some(logits) = logits_out {
            let th = if prof { std::time::Instant::now() } else { t0 };
            self.run_hc_mix(gguf, pool, st, &self.hc_head, false);
            let inp = prepare_quant_input(
                self.output_weight.ty,
                &st.xb[..n],
                &mut st.xq_8_0,
                &mut st.xq_8_k,
            );
            matvec_parallel(pool, gguf, &self.output_weight, inp, &mut logits[..self.vocab_size]);
            if prof {
                us_head += th.elapsed().as_micros() as u64;
                eprintln!(
                    "[prof pos={pos}] total={:.1}ms | ple={:.1} hc={:.1} gdn={:.1} attn={:.1} moe={:.1} shexp={:.1} head={:.1}",
                    t0.elapsed().as_secs_f64() * 1000.0,
                    us_ple as f64 / 1000.0,
                    us_hc as f64 / 1000.0,
                    us_gdn as f64 / 1000.0,
                    us_attn as f64 / 1000.0,
                    us_moe as f64 / 1000.0,
                    us_shexp as f64 / 1000.0,
                    us_head as f64 / 1000.0,
                );
            }
        }

        Ok(())
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    pub fn mtp_k_default(&self) -> usize {
        if self.mtp.is_none() {
            return 0;
        }
        std::env::var("NANOLLAMA_MTP_K")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4)
            .clamp(1, MTP_MAX_K)
    }

    /// Run one single-token step of `blk.{n_layer}` MTP drafter.
    /// Reads `h_in[hc_dim]` + `tok`, writes updated hidden state to `st.res_hc[hc_dim]`,
    /// and if `want_draft_tok` is true, runs `mtp.hc_head` + `output_weight` and returns greedy argmax.
    fn run_mtp_step(
        &self,
        gguf: &GgufFile,
        pool: &ThreadPool,
        st: &mut Qwen4CpuState,
        tok: u32,
        h_in: &[f32],
        mtp_pos: usize,
        want_draft_tok: bool,
    ) -> Result<Option<u32>, String> {
        let mtp = self.mtp.as_ref().ok_or("MTP not loaded")?;
        let n = self.n_embd;
        let hc_mult = self.hc_mult;
        let hc_dim = hc_mult * n;

        // 1. Embed `tok` -> st.xb2[..n], normalize with enorm -> st.xb[..n]
        let tid = (tok as usize).min(self.vocab_size.saturating_sub(1));
        dequantize_row(self.token_embd.ty, self.token_embd.row_slice(gguf, tid), &mut st.xb2[..n])?;
        rms_norm_into(&st.xb2[..n], &mtp.enorm, &mut st.xb[..n], self.rms_eps);

        // 2. For each HC stream c: eh_in = [enorm(emb), hnorm_c(h_in_c)], res_hc[c] = eh_proj @ eh_in
        let mut eh_in = [0.0f32; 4096];
        let eh_k = 2 * n;
        let mut eh_q8_0 = [BlockQ8_0::default(); 128];
        let mut eh_q8_k = [BlockQ8K::default(); 16];
        for c in 0..hc_mult {
            eh_in[..n].copy_from_slice(&st.xb[..n]);
            rms_norm_into(
                &h_in[c * n..(c + 1) * n],
                &mtp.hnorm[c * n..(c + 1) * n],
                &mut eh_in[n..eh_k],
                self.rms_eps,
            );
            let inp = prepare_quant_input(
                mtp.eh_proj.ty,
                &eh_in[..eh_k],
                &mut eh_q8_0[..(eh_k + 31) / 32],
                &mut eh_q8_k[..(eh_k + 255) / 256],
            );
            matvec_parallel(pool, gguf, &mtp.eh_proj, inp, &mut st.res_hc[c * n..(c + 1) * n]);
        }

        // 3. Run blk.40: hc_attn -> Attention -> hc_combine -> hc_ffn -> MoE+ShExp -> hc_combine
        let layer = &mtp.layer;
        self.run_hc_mix(gguf, pool, st, &layer.hc_attn, true);

        if let Qwen4Mixer::Attention {
            kv_layer_idx,
            n_head,
            n_head_kv,
            head_dim,
            wq,
            wk,
            wv,
            wo,
            q_norm,
            k_norm,
            qsa,
            ..
        } = &layer.mixer
        {
            let has_q_gate = wq.rows == 2 * n_head * head_dim;
            let q_proj_dim = wq.rows;
            let kv_dim = n_head_kv * head_dim;
            let nb_0 = n / 32;
            let nb_k = n / 256;
            let need_0 = prefers_q8_0(wq.ty) || prefers_q8_0(wk.ty) || prefers_q8_0(wv.ty);
            let need_k = prefers_q8_k(wq.ty) || prefers_q8_k(wk.ty) || prefers_q8_k(wv.ty);
            if need_0 { quantize_row_q8_0(&st.xb[..n], &mut st.xq_8_0[..nb_0]); }
            if need_k { quantize_row_q8_k(&st.xb[..n], &mut st.xq_8_k[..nb_k]); }
            let inp_qkv = QuantInput {
                f32: &st.xb[..n],
                q8_0: &st.xq_8_0[..nb_0],
                q8_k: &st.xq_8_k[..nb_k],
            };
            let qkv_specs = [
                (wq, st.q_buf.as_mut_ptr() as usize, q_proj_dim),
                (wk, st.k_buf.as_mut_ptr() as usize, kv_dim),
                (wv, st.v_buf.as_mut_ptr() as usize, kv_dim),
            ];
            matvec_multi_parallel(pool, gguf, &qkv_specs, inp_qkv);

            let hd = *head_dim;
            let q_stride = if has_q_gate { 2 * hd } else { hd };
            for h in 0..*n_head {
                let qh = &mut st.q_buf[h * q_stride..h * q_stride + hd];
                if let Some(qn) = q_norm.as_deref() {
                    rms_norm_inplace(qh, qn, self.rms_eps);
                }
                apply_neox_rope(qh, mtp_pos, self.cfg.rope_dim, self.cfg.rope_theta);
            }
            for kh in 0..*n_head_kv {
                let k_h = &mut st.k_buf[kh * hd..(kh + 1) * hd];
                if let Some(kn) = k_norm.as_deref() {
                    rms_norm_inplace(k_h, kn, self.rms_eps);
                }
                apply_neox_rope(k_h, mtp_pos, self.cfg.rope_dim, self.cfg.rope_theta);
            }

            let kv_layer_off = kv_layer_idx * st.max_seq_len * kv_dim;
            let kv_pos_off = kv_layer_off + mtp_pos * kv_dim;
            for i in 0..kv_dim {
                st.k_cache[kv_pos_off + i] = f32_to_f16(st.k_buf[i]);
                st.v_cache[kv_pos_off + i] = f32_to_f16(st.v_buf[i]);
            }

            let _ = qsa; // Full attention for MTP (fast over short/medium contexts)
            let seq_len = mtp_pos + 1;
            let scale = 1.0 / (hd as f32).sqrt();
            let gqa = *n_head / *n_head_kv;
            let q_buf_ref = &st.q_buf[..q_proj_dim];
            let k_cache_ref = &st.k_cache[kv_layer_off..kv_layer_off + seq_len * kv_dim];
            let v_cache_ref = &st.v_cache[kv_layer_off..kv_layer_off + seq_len * kv_dim];
            let attn_out_ptr = st.attn_out.as_mut_ptr() as usize;
            let has_gate = has_q_gate;
            pool.parallel_for(*n_head, |h_start, h_end| {
                let mut scores = vec![0.0f32; seq_len];
                let mut acc = vec![0.0f32; hd];
                for h in h_start..h_end {
                    let qh = &q_buf_ref[h * q_stride..h * q_stride + hd];
                    let kh = h / gqa;
                    let mut max_s = f32::NEG_INFINITY;
                    for t in 0..seq_len {
                        let off = t * kv_dim + kh * hd;
                        let s = dot_f16_f32(&k_cache_ref[off..off + hd], qh) * scale;
                        scores[t] = s;
                        if s > max_s { max_s = s; }
                    }
                    acc.fill(0.0);
                    let mut sum_e = 0.0f32;
                    for t in 0..seq_len {
                        let w = (scores[t] - max_s).exp();
                        sum_e += w;
                        let off = t * kv_dim + kh * hd;
                        axpy_f16(&mut acc, &v_cache_ref[off..off + hd], w);
                    }
                    let inv = 1.0 / sum_e;
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut((attn_out_ptr as *mut f32).add(h * hd), hd)
                    };
                    if has_gate {
                        let gh = &q_buf_ref[h * q_stride + hd..h * q_stride + 2 * hd];
                        for d in 0..hd {
                            dst[d] = acc[d] * inv * sigmoid(gh[d]);
                        }
                    } else {
                        for d in 0..hd {
                            dst[d] = acc[d] * inv;
                        }
                    }
                }
            });

            let attn_dim = *n_head * hd;
            let inp_o = prepare_quant_input(wo.ty, &st.attn_out[..attn_dim], &mut st.xq_8_0, &mut st.xq_8_k);
            matvec_parallel(pool, gguf, wo, inp_o, &mut st.xb2[..n]);
        }

        self.run_hc_combine(st);
        self.run_hc_mix(gguf, pool, st, &layer.hc_ffn, true);

        // MoE + Shared expert for blk.40
        let moe = &layer.moe;
        let nb_0 = n / 32;
        let nb_k = n / 256;
        let need_0 = prefers_q8_0(moe.gate_inp.ty)
            || prefers_q8_0(moe.gate_exps.ty)
            || moe.up_exps.as_ref().is_some_and(|w| prefers_q8_0(w.ty))
            || prefers_q8_0(moe.shexp_gate.ty)
            || prefers_q8_0(moe.shexp_up.ty);
        let need_k = prefers_q8_k(moe.gate_inp.ty)
            || prefers_q8_k(moe.gate_exps.ty)
            || moe.up_exps.as_ref().is_some_and(|w| prefers_q8_k(w.ty))
            || prefers_q8_k(moe.shexp_gate.ty)
            || prefers_q8_k(moe.shexp_up.ty);
        if need_0 { quantize_row_q8_0(&st.xb[..n], &mut st.xq_8_0[..nb_0]); }
        if need_k { quantize_row_q8_k(&st.xb[..n], &mut st.xq_8_k[..nb_k]); }
        let inp_xb = QuantInput {
            f32: &st.xb[..n],
            q8_0: &st.xq_8_0[..nb_0],
            q8_k: &st.xq_8_k[..nb_k],
        };
        matvec_single_thread(gguf, &moe.gate_inp, 0, 0, moe.n_expert, inp_xb, &mut st.router_logits[..moe.n_expert]);

        let mut max_r = f32::NEG_INFINITY;
        for &v in &st.router_logits[..moe.n_expert] {
            if v > max_r { max_r = v; }
        }
        let mut sum_r = 0.0f32;
        for v in &mut st.router_logits[..moe.n_expert] {
            *v = (*v - max_r).exp();
            sum_r += *v;
        }
        let inv_r = 1.0 / sum_r;
        for v in &mut st.router_logits[..moe.n_expert] {
            *v *= inv_r;
        }
        let k_used = moe.k_used;
        let mut topk: [(usize, f32); 16] = [(0, 0.0); 16];
        for slot in 0..k_used {
            let mut best_i = 0usize;
            let mut best_v = -1.0f32;
            for e in 0..moe.n_expert {
                let v = st.router_logits[e];
                if v > best_v {
                    let mut used = false;
                    for prev in 0..slot {
                        if topk[prev].0 == e { used = true; break; }
                    }
                    if !used { best_v = v; best_i = e; }
                }
            }
            topk[slot] = (best_i, best_v);
        }
        let sum_top: f32 = topk[..k_used].iter().map(|t| t.1).sum();
        let norm_top = if sum_top > 0.0 { moe.w_scale / sum_top } else { 1.0 };
        for t in &mut topk[..k_used] {
            t.1 *= norm_top;
        }

        let n_ff = moe.n_ff_exp;
        let exp_outs_ptr = st.exp_outs.as_mut_ptr() as usize;
        pool.parallel_for(k_used, |e_start, e_end| {
            let mut gate_buf = [0.0f32; 1024];
            let mut up_buf = [0.0f32; 1024];
            let mut hq_0 = [BlockQ8_0::default(); 32];
            let mut hq_k = [BlockQ8K::default(); 4];
            for slot in e_start..e_end {
                let (exp_id, _) = topk[slot];
                matvec_single_thread(gguf, &moe.gate_exps, exp_id, 0, n_ff, inp_xb, &mut gate_buf[..n_ff]);
                if let Some(ref up_w) = moe.up_exps {
                    matvec_single_thread(gguf, up_w, exp_id, 0, n_ff, inp_xb, &mut up_buf[..n_ff]);
                } else {
                    matvec_single_thread(gguf, &moe.gate_exps, exp_id, n_ff, n_ff, inp_xb, &mut up_buf[..n_ff]);
                }
                for j in 0..n_ff {
                    gate_buf[j] = silu(gate_buf[j]) * up_buf[j];
                }
                let inp_h = prepare_quant_input(moe.down_exps.ty, &gate_buf[..n_ff], &mut hq_0, &mut hq_k);
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((exp_outs_ptr as *mut f32).add(slot * n), n)
                };
                matvec_single_thread(gguf, &moe.down_exps, exp_id, 0, n, inp_h, dst);
            }
        });
        st.xb2[..n].fill(0.0);
        for slot in 0..k_used {
            let (_, ew) = topk[slot];
            let src = &st.exp_outs[slot * n..(slot + 1) * n];
            for d in 0..n {
                st.xb2[d] += ew * src[d];
            }
        }
        let n_ff_s = moe.n_ff_shexp;
        let sh_specs = [
            (&moe.shexp_gate, st.shexp_gate_buf.as_mut_ptr() as usize, n_ff_s),
            (&moe.shexp_up, st.shexp_up_buf.as_mut_ptr() as usize, n_ff_s),
        ];
        matvec_multi_parallel(pool, gguf, &sh_specs, inp_xb);
        for j in 0..n_ff_s {
            st.shexp_gate_buf[j] = silu(st.shexp_gate_buf[j]) * st.shexp_up_buf[j];
        }
        let inp_sh = prepare_quant_input(moe.shexp_down.ty, &st.shexp_gate_buf[..n_ff_s], &mut st.xq_8_0, &mut st.xq_8_k);
        matvec_parallel(pool, gguf, &moe.shexp_down, inp_sh, &mut st.shexp_out[..n]);
        let s_gate = sigmoid(dot_f32_slices(&moe.shexp_gate_inp, &st.xb[..n]));
        for d in 0..n {
            st.xb2[d] += s_gate * st.shexp_out[d];
        }
        self.run_hc_combine(st);

        if !want_draft_tok {
            return Ok(None);
        }

        // 4. mtp.hc_head -> fast draft_head (Q4_0 if available, else output_weight) -> greedy argmax
        self.run_hc_mix(gguf, pool, st, &mtp.hc_head, false);
        let head_w = mtp.draft_head.as_ref().unwrap_or(&self.output_weight);
        let inp_head = prepare_quant_input(head_w.ty, &st.xb[..n], &mut st.xq_8_0, &mut st.xq_8_k);
        let mut draft_logits = st
            .mtp
            .as_mut()
            .map(|m| std::mem::take(&mut m.draft_logits))
            .unwrap_or_else(|| vec![0.0f32; self.vocab_size]);
        matvec_parallel(pool, gguf, head_w, inp_head, &mut draft_logits[..self.vocab_size]);
        let mut best_id = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in draft_logits[..self.vocab_size].iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_id = i;
            }
        }
        if let Some(ref mut m) = st.mtp {
            m.draft_logits = draft_logits;
        }
        let _ = hc_dim;
        Ok(Some(best_id as u32))
    }

    /// CPU MTP speculative decode round:
    /// 1. Catch up blk.40 KV for any accepted tokens from previous round
    /// 2. Draft `k_draft` tokens on blk.40
    /// 3. Verify `[cur_tok, d_0, ..., d_{k-1}]` in ONE batched trunk pass (`forward_batch_chunk`)
    /// 4. Exact lossless greedy/stochastic verification + instant GDN/PLE rollback if `n_acc < k_draft`
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_draft_and_verify(
        &self,
        gguf: &GgufFile,
        pool: &ThreadPool,
        st: &mut Qwen4CpuState,
        cur_tok: u32,
        pos_start: usize,
        k_draft: usize,
        sampler: &mut crate::sampler::Sampler,
        recent_tokens: &mut Vec<u32>,
        params: &crate::sampler::SamplingParams,
    ) -> Result<(Vec<u32>, u32), String> {
        let k_draft = k_draft.clamp(1, MTP_MAX_K);
        let t_verify = k_draft + 1;
        if pos_start + t_verify > st.max_seq_len {
            return Err(format!("MTP verify pos {} exceeds max_seq_len {}", pos_start + t_verify - 1, st.max_seq_len));
        }
        let hc_dim = self.hc_mult * self.n_embd;

        let prof = std::env::var_os("NANOLLAMA_PROFILE").is_some();
        let tp0 = std::time::Instant::now();
        // 1. Pull pending_h & deferred catch-up out of st.mtp
        let (catchup_toks, catchup_h, catchup_pos, pending_h) = {
            let m = st.mtp.as_mut().ok_or("MTP state not initialized")?;
            let ct = std::mem::take(&mut m.catchup_toks);
            let ch = m.catchup_h[..ct.len() * hc_dim].to_vec();
            let cp = m.catchup_pos;
            let ph = m.pending_h[..hc_dim].to_vec();
            (ct, ch, cp, ph)
        };
        for (i, &ctok) in catchup_toks.iter().enumerate() {
            let _ = self.run_mtp_step(
                gguf,
                pool,
                st,
                ctok,
                &catchup_h[i * hc_dim..(i + 1) * hc_dim],
                catchup_pos + i,
                false,
            )?;
        }

        let ms_catchup = if prof { tp0.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
        let tp1 = if prof { std::time::Instant::now() } else { tp0 };
        // 2. Draft k_draft tokens on blk.40
        let mut draft_toks = [0u32; MTP_MAX_K];
        let mut cur_h = pending_h;
        let mut d_in_tok = cur_tok;
        let mtp_base_pos = pos_start.saturating_sub(1);
        for s in 0..k_draft {
            let d = self
                .run_mtp_step(gguf, pool, st, d_in_tok, &cur_h, mtp_base_pos + s, true)?
                .unwrap_or(0);
            draft_toks[s] = d;
            cur_h.copy_from_slice(&st.res_hc[..hc_dim]);
            d_in_tok = d;
        }

        let ms_draft = if prof { tp1.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
        let tp2 = if prof { std::time::Instant::now() } else { tp0 };
        // 3. Snapshot recurrent state (GDN + PLE) before batched verify
        let snap_ple_prev = st.ple_prev;
        let (snap_gdn_conv, snap_gdn_ssm, snap_ple_conv) = {
            let m = st.mtp.as_mut().unwrap();
            m.snap_gdn_conv.copy_from_slice(&st.gdn_conv_state);
            m.snap_gdn_ssm.copy_from_slice(&st.gdn_ssm_state);
            m.snap_ple_conv.copy_from_slice(&st.ple_conv_state);
            (
                std::mem::take(&mut m.snap_gdn_conv),
                std::mem::take(&mut m.snap_gdn_ssm),
                std::mem::take(&mut m.snap_ple_conv),
            )
        };

        let ms_snap = if prof { tp2.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
        let tp3 = if prof { std::time::Instant::now() } else { tp0 };
        // 4. Batched trunk verification of [cur_tok, d_0, ..., d_{k-1}]
        let mut verify_toks = [0u32; MTP_MAX_K + 1];
        verify_toks[0] = cur_tok;
        verify_toks[1..t_verify].copy_from_slice(&draft_toks[..k_draft]);

        let mut verify_logits = {
            let m = st.mtp.as_mut().unwrap();
            std::mem::take(&mut m.verify_logits)
        };
        let mut verify_h = {
            let m = st.mtp.as_mut().unwrap();
            std::mem::take(&mut m.verify_h)
        };
        let (cap_gdn_qkv, cap_gdn_ba, cap_ple_normed) = {
            let mut cap = MtpVerifyCapture {
                verify_logits: &mut verify_logits[..t_verify * self.vocab_size],
                verify_h: &mut verify_h[..t_verify * hc_dim],
                gdn_qkv: vec![Vec::new(); self.n_gdn_layers],
                gdn_ba: vec![Vec::new(); self.n_gdn_layers],
                ple_normed: Vec::new(),
            };
            self.forward_batch_chunk(
                gguf,
                pool,
                st,
                &verify_toks[..t_verify],
                pos_start,
                None,
                Some(&mut cap),
            )?;
            (cap.gdn_qkv, cap.gdn_ba, cap.ple_normed)
        };

        let ms_verify = if prof { tp3.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
        let tp4 = if prof { std::time::Instant::now() } else { tp0 };
        // 5. Exact lossless verification
        let greedy = params.temperature <= 1e-5 && (params.repeat_penalty - 1.0).abs() < 1e-5;
        let mut accepted = Vec::with_capacity(k_draft);
        let bonus;
        if greedy {
            let mut b = 0u32;
            for i in 0..t_verify {
                let row = &verify_logits[i * self.vocab_size..(i + 1) * self.vocab_size];
                let mut best_id = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for (j, &v) in row.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best_id = j;
                    }
                }
                let target_tok = best_id as u32;
                if i < k_draft && target_tok == draft_toks[i] {
                    accepted.push(target_tok);
                    recent_tokens.push(target_tok);
                } else {
                    b = target_tok;
                    break;
                }
            }
            bonus = b;
        } else {
            let mut n_acc = 0usize;
            let mut b = 0u32;
            for i in 0..t_verify {
                let row = &mut verify_logits[i * self.vocab_size..(i + 1) * self.vocab_size];
                let target_tok = sampler.sample(row, recent_tokens, params);
                if i < k_draft && target_tok == draft_toks[i] {
                    accepted.push(target_tok);
                    recent_tokens.push(target_tok);
                    n_acc += 1;
                } else {
                    b = target_tok;
                    break;
                }
            }
            let _ = n_acc;
            bonus = b;
        }
        let n_acc = accepted.len();

        // 6. Rollback GDN + PLE if n_acc < k_draft (zero matmuls — replays only 0..=n_acc recurrent ops!)
        if n_acc < k_draft {
            let n_keep = n_acc + 1;
            // Rollback PLE (ple_prev[1] = most recent token, ple_prev[0] = previous token)
            st.ple_prev = snap_ple_prev;
            for t in 0..n_keep {
                let tok = verify_toks[t];
                st.ple_prev[0] = st.ple_prev[1];
                st.ple_prev[1] = tok;
            }
            st.ple_conv_state.copy_from_slice(&snap_ple_conv);
            if let Some(ref pcfg) = self.ple_cfg {
                let hist = (pcfg.conv_kernel.saturating_sub(1)) * pcfg.ngram_size;
                if hist > 0 && !cap_ple_normed.is_empty() {
                    for t in 0..n_keep {
                        for s in 0..hist.saturating_sub(1) {
                            let src_off = (s + 1) * hc_dim;
                            let dst_off = s * hc_dim;
                            st.ple_conv_state.copy_within(src_off..src_off + hc_dim, dst_off);
                        }
                        st.ple_conv_state[(hist - 1) * hc_dim..hist * hc_dim]
                            .copy_from_slice(&cap_ple_normed[t * hc_dim..(t + 1) * hc_dim]);
                    }
                }
            }

            // Rollback GDN (restore snapshot + replay 0..n_keep conv1d + M updates)
            st.gdn_conv_state.copy_from_slice(&snap_gdn_conv);
            st.gdn_ssm_state.copy_from_slice(&snap_gdn_ssm);
            for layer in &self.layers {
                if let Qwen4Mixer::GatedDeltaNet {
                    ssm_ba_mode,
                    ssm_conv1d,
                    ssm_dt_bias,
                    ssm_a,
                    num_k_heads,
                    num_v_heads,
                    s_v,
                    d_conv,
                    gdn_layer_idx,
                    ..
                } = &layer.mixer
                {
                    let conv_dim = 2 * num_k_heads * s_v + num_v_heads * s_v;
                    let mut qkv_rep = cap_gdn_qkv[*gdn_layer_idx][..n_keep * conv_dim].to_vec();
                    let ba_rep = &cap_gdn_ba[*gdn_layer_idx];
                    let c_off = gdn_layer_idx * conv_dim * (d_conv - 1);
                    let qkv_ptr = qkv_rep.as_mut_ptr() as usize;
                    let cs_ptr = st.gdn_conv_state.as_mut_ptr() as usize;
                    let dc = *d_conv;
                    pool.parallel_for(conv_dim, |c_start, c_end| {
                        let qp = qkv_ptr as *mut f32;
                        let cp = cs_ptr as *mut f32;
                        for ch in c_start..c_end {
                            let cw = &ssm_conv1d[ch * dc..(ch + 1) * dc];
                            let cs = unsafe {
                                std::slice::from_raw_parts_mut(cp.add(c_off + ch * (dc - 1)), dc - 1)
                            };
                            let (mut s0, mut s1, mut s2) = (cs[0], cs[1], cs[2]);
                            for t in 0..n_keep {
                                let p = unsafe { qp.add(t * conv_dim + ch) };
                                let x = unsafe { *p };
                                let y = s0 * cw[0] + s1 * cw[1] + s2 * cw[2] + x * cw[3];
                                unsafe { *p = silu(y) };
                                s0 = s1;
                                s1 = s2;
                                s2 = x;
                            }
                            cs[0] = s0;
                            cs[1] = s1;
                            cs[2] = s2;
                        }
                    });

                    let s = *s_v;
                    let s_off = gdn_layer_idx * num_v_heads * s * s;
                    let q_dim = num_k_heads * s;
                    let k_off_c = q_dim;
                    let v_off_c = 2 * q_dim;
                    let q_scale = 1.0 / (s as f32).sqrt();
                    let n_kh = *num_k_heads;
                    let n_vh = *num_v_heads;
                    let ssm_ptr = st.gdn_ssm_state.as_mut_ptr() as usize;
                    let qkv_ref = &qkv_rep;
                    let ba_mode = *ssm_ba_mode;
                    pool.parallel_for(n_vh, |vh_start, vh_end| {
                        let mut q_normed = [0.0f32; 256];
                        let mut k_normed = [0.0f32; 256];
                        for vh in vh_start..vh_end {
                            let kh = vh % n_kh;
                            let m_slice = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (ssm_ptr as *mut f32).add(s_off + vh * s * s),
                                    s * s,
                                )
                            };
                            for t in 0..n_keep {
                                let q_raw = &qkv_ref[t * conv_dim + kh * s..t * conv_dim + (kh + 1) * s];
                                let k_raw = &qkv_ref[t * conv_dim + k_off_c + kh * s..t * conv_dim + k_off_c + (kh + 1) * s];
                                let v_raw = &qkv_ref[t * conv_dim + v_off_c + vh * s..t * conv_dim + v_off_c + (vh + 1) * s];
                                let qn = 1.0 / (dot_f32_slices(q_raw, q_raw) + 1e-6).sqrt();
                                let kn = 1.0 / (dot_f32_slices(k_raw, k_raw) + 1e-6).sqrt();
                                for d in 0..s {
                                    q_normed[d] = q_raw[d] * qn;
                                    k_normed[d] = k_raw[d] * kn;
                                }
                                let (raw_b, raw_a) = if ba_mode == 0 {
                                    let r = n_vh / n_kh;
                                    let hkb = vh / r;
                                    let sub = vh % r;
                                    (ba_rep[t * 2 * n_vh + hkb * 2 * r + sub], ba_rep[t * 2 * n_vh + hkb * 2 * r + r + sub])
                                } else {
                                    (ba_rep[t * 2 * n_vh + vh], ba_rep[t * 2 * n_vh + n_vh + vh])
                                };
                                let beta = sigmoid(raw_b);
                                let a_sp = softplus(raw_a + ssm_dt_bias[vh]);
                                let decay = (ssm_a[vh] * a_sp).exp();
                                for row_j in 0..s {
                                    let m_row = &mut m_slice[row_j * s..(row_j + 1) * s];
                                    let _ = gdn_row_step(m_row, &k_normed[..s], &q_normed[..s], decay, beta, v_raw[row_j]) * q_scale;
                                }
                            }
                        }
                    });
                }
            }
        }

        // 7. Put buffers back + update pending_h & deferred catch-up for accepted tokens
        {
            let m = st.mtp.as_mut().unwrap();
            m.pending_h[..hc_dim].copy_from_slice(&verify_h[n_acc * hc_dim..(n_acc + 1) * hc_dim]);
            m.catchup_toks.clear();
            if n_acc > 0 {
                // blk.40 already ran for cur_tok at pos_start-1, so catch up d_0..d_{n_acc-1} using exact trunk verify_h[0..n_acc]
                m.catchup_toks.extend_from_slice(&accepted[..n_acc]);
                m.catchup_h[..n_acc * hc_dim].copy_from_slice(&verify_h[..n_acc * hc_dim]);
                m.catchup_pos = pos_start;
            }
            m.snap_gdn_conv = snap_gdn_conv;
            m.snap_gdn_ssm = snap_gdn_ssm;
            m.snap_ple_conv = snap_ple_conv;
            m.verify_logits = verify_logits;
            m.verify_h = verify_h;
            m.total_drafts += k_draft as u64;
            m.total_accepted += n_acc as u64;
            m.total_rounds += 1;
        }

        if prof {
            let ms_roll = tp4.elapsed().as_secs_f64() * 1000.0;
            let ms_tot = tp0.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[mtp-prof pos={pos_start} k={k_draft} acc={n_acc}] tot={ms_tot:.1}ms | catchup={ms_catchup:.1} draft={ms_draft:.1} snap={ms_snap:.1} verify={ms_verify:.1} roll={ms_roll:.1}"
            );
        }

        Ok((accepted, bonus))
    }
}
