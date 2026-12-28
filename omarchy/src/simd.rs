//! Bare-metal SIMD quantized dot-product and vector math kernels.
//!
//! Dispatches automatically at runtime to:
//! - ARM64 NEON + SDOT (`sdot` 16× int8×int8 -> int32 per instruction, plus `fcvtl` FP16->FP32)
//! - x86_64 AVX2 + FMA
//! - Clean auto-vectorizable scalar fallback

use crate::gguf::GgmlType;
use crate::iq1s_grid::IQ1S_GRID;
use crate::iq_grids::{
    IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS, KVALUES_IQ4NL,
};
use crate::quant::{
    bf16_to_f32, get_scale_min_k4, read_f16_le, read_u32_le, BlockQ8K, BlockQ8_0, IQ1S_DELTA,
};

#[derive(Clone, Copy)]
pub struct QuantInput<'a> {
    pub f32: &'a [f32],
    pub q8_0: &'a [BlockQ8_0],
    pub q8_k: &'a [BlockQ8K],
}

/// Compute a single row dot product between a quantized weight row and pre-quantized/f32 input.
#[inline]
pub fn vec_dot_row(ty: GgmlType, weight_row: &[u8], inp: QuantInput<'_>) -> f32 {
    match ty {
        GgmlType::F32 => vec_dot_f32(weight_row, inp.f32),
        GgmlType::F16 => vec_dot_f16(weight_row, inp.f32),
        GgmlType::BF16 => vec_dot_bf16(weight_row, inp.f32),
        GgmlType::Q2_0 => vec_dot_q2_0_q8_0(weight_row, inp.q8_0),
        GgmlType::Q4_0 => vec_dot_q4_0_q8_0(weight_row, inp.q8_0),
        GgmlType::Q4_1 => vec_dot_q4_1_q8_0(weight_row, inp.q8_0),
        GgmlType::Q5_0 => vec_dot_q5_0_q8_0(weight_row, inp.q8_0),
        GgmlType::Q5_1 => vec_dot_q5_1_q8_0(weight_row, inp.q8_0),
        GgmlType::Q8_0 => vec_dot_q8_0_q8_0(weight_row, inp.q8_0),
        GgmlType::Q2K => vec_dot_q2_k_q8_k(weight_row, inp.q8_k),
        GgmlType::Q3K => vec_dot_q3_k_q8_k(weight_row, inp.q8_k),
        GgmlType::Q4K => vec_dot_q4_k_q8_k(weight_row, inp.q8_k),
        GgmlType::Q5K => vec_dot_q5_k_q8_k(weight_row, inp.q8_k),
        GgmlType::Q6K => vec_dot_q6_k_q8_k(weight_row, inp.q8_k),
        GgmlType::IQ1S => vec_dot_iq1_s_q8_k(weight_row, inp.q8_k),
        GgmlType::IQ4NL => vec_dot_iq4_nl_f32(weight_row, inp.f32),
        GgmlType::IQ4XS => vec_dot_iq4_xs_f32(weight_row, inp.f32),
        GgmlType::IQ2XXS => vec_dot_iq2_xxs_q8_k(weight_row, inp.q8_k),
        GgmlType::IQ2XS => vec_dot_iq2_xs_q8_k(weight_row, inp.q8_k),
        GgmlType::IQ2S => vec_dot_iq2_s_q8_k(weight_row, inp.q8_k),
        GgmlType::IQ3XXS => vec_dot_iq3_xxs_q8_k(weight_row, inp.q8_k),
        GgmlType::IQ3S => vec_dot_iq3_s_q8_k(weight_row, inp.q8_k),
        _ => 0.0,
    }
}

/// Compute 4 adjacent weight rows against a shared quantized activation vector in one pass
/// (quarters L1 activation loads and saturates Zen 4 AVX-512 VNNI + DDR5 prefetch queues).
#[inline]
pub fn vec_dot_4rows(
    ty: GgmlType,
    row0: &[u8],
    row1: &[u8],
    row2: &[u8],
    row3: &[u8],
    inp: QuantInput<'_>,
) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            match ty {
                GgmlType::Q4K => {
                    return unsafe {
                        vec_dot_q4_k_q8_k_4rows_avx512vnni(row0, row1, row2, row3, inp.q8_k)
                    };
                }
                GgmlType::Q4_0 => {
                    return unsafe {
                        vec_dot_q4_0_q8_0_4rows_avx512vnni(row0, row1, row2, row3, inp.q8_0)
                    };
                }
                GgmlType::Q8_0 => {
                    return unsafe {
                        vec_dot_q8_0_q8_0_4rows_avx512vnni(row0, row1, row2, row3, inp.q8_0)
                    };
                }
                GgmlType::BF16 => {
                    return unsafe {
                        vec_dot_bf16_4rows_avx512(row0, row1, row2, row3, inp.f32)
                    };
                }
                _ => {}
            }
        }
    }
    let (a, b) = vec_dot_2rows(ty, row0, row1, inp);
    let (c, d) = vec_dot_2rows(ty, row2, row3, inp);
    [a, b, c, d]
}

/// Compute 2 adjacent weight rows against a shared quantized activation vector in one pass
/// (halves L1 activation loads and doubles SIMD instruction-level parallelism).
#[inline]
pub fn vec_dot_2rows(ty: GgmlType, row0: &[u8], row1: &[u8], inp: QuantInput<'_>) -> (f32, f32) {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            match ty {
                GgmlType::Q2_0 => return unsafe { vec_dot_q2_0_q8_0_2rows_sdot(row0, row1, inp.q8_0) },
                GgmlType::Q4K => return unsafe { vec_dot_q4_k_q8_k_2rows_sdot(row0, row1, inp.q8_k) },
                GgmlType::Q6K => return unsafe { vec_dot_q6_k_q8_k_2rows_sdot(row0, row1, inp.q8_k) },
                GgmlType::Q4_0 => return unsafe { vec_dot_q4_0_q8_0_2rows_sdot(row0, row1, inp.q8_0) },
                GgmlType::Q5_0 => return unsafe { vec_dot_q5_0_q8_0_2rows_sdot(row0, row1, inp.q8_0) },
                GgmlType::Q8_0 => return unsafe { vec_dot_q8_0_q8_0_2rows_sdot(row0, row1, inp.q8_0) },
                GgmlType::IQ1S => return unsafe { vec_dot_iq1_s_q8_k_2rows_sdot(row0, row1, inp.q8_k) },
                _ => {}
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            match ty {
                GgmlType::Q4K => return unsafe { vec_dot_q4_k_q8_k_2rows_avx512vnni(row0, row1, inp.q8_k) },
                GgmlType::Q6K => return unsafe { vec_dot_q6_k_q8_k_2rows_avx512vnni(row0, row1, inp.q8_k) },
                GgmlType::Q8_0 => return unsafe { vec_dot_q8_0_q8_0_2rows_avx512vnni(row0, row1, inp.q8_0) },
                GgmlType::BF16 => return unsafe { vec_dot_bf16_2rows_avx512(row0, row1, inp.f32) },
                _ => {}
            }
        }
    }
    (vec_dot_row(ty, row0, inp), vec_dot_row(ty, row1, inp))
}

// ============================================================================
// High-speed float vector primitives (dot, rmsnorm, softmax, axpy, silu, gelu)
// ============================================================================

#[inline]
pub fn dot_f32_slices(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { dot_f32_neon(a, b) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return unsafe { dot_f32_avx512(a, b) };
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
    #[allow(unreachable_code)]
    {
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let n = a.len();
        let n4 = n & !3;
        let mut i = 0;
        while i < n4 {
            s0 += a[i] * b[i];
            s1 += a[i + 1] * b[i + 1];
            s2 += a[i + 2] * b[i + 2];
            s3 += a[i + 3] * b[i + 3];
            i += 4;
        }
        let mut sum = (s0 + s1) + (s2 + s3);
        while i < n {
            sum += a[i] * b[i];
            i += 1;
        }
        sum
    }
}

/// Dot product of an f16 slice (stored as raw u16 bits) with an f32 slice (used in F16 KV cache).
#[inline]
pub fn dot_f16_f32(a_f16: &[u16], b: &[f32]) -> f32 {
    debug_assert_eq!(a_f16.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { dot_f16_f32_neon(a_f16.as_ptr(), b.as_ptr(), b.len()) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            return unsafe { dot_f16_f32_avx512(a_f16, b) };
        }
    }
    #[allow(unreachable_code)]
    {
        let mut sum = 0.0f32;
        for (&h, &v) in a_f16.iter().zip(b.iter()) {
            sum += crate::quant::f16_to_f32(h) * v;
        }
        sum
    }
}

/// Fused multiply-add: `dst[i] += weight * src_f16[i]` (used in F16 KV cache value aggregation).
#[inline]
pub fn axpy_f16(dst: &mut [f32], src_f16: &[u16], weight: f32) {
    debug_assert_eq!(dst.len(), src_f16.len());
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { axpy_f16_neon(dst.as_mut_ptr(), src_f16.as_ptr(), weight, dst.len()) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            unsafe { axpy_f16_avx512(dst, src_f16, weight) };
            return;
        }
    }
    #[allow(unreachable_code)]
    {
        for (d, &h) in dst.iter_mut().zip(src_f16.iter()) {
            *d += weight * crate::quant::f16_to_f32(h);
        }
    }
}

/// Dot product of a Q8_0 quantized KV head (`scale`, `qs: &[i8]`) with f32 query head.
#[inline]
pub fn dot_q8_head_f32(scales: &[f32], qs: &[i8], q: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (b, (&sc, q_chunk)) in scales.iter().zip(q.chunks_exact(32)).enumerate() {
        let k_chunk = &qs[b * 32..(b + 1) * 32];
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let mut i = 0;
        while i < 32 {
            s0 += (k_chunk[i] as f32) * q_chunk[i];
            s1 += (k_chunk[i + 1] as f32) * q_chunk[i + 1];
            s2 += (k_chunk[i + 2] as f32) * q_chunk[i + 2];
            s3 += (k_chunk[i + 3] as f32) * q_chunk[i + 3];
            i += 4;
        }
        total += sc * ((s0 + s1) + (s2 + s3));
    }
    total
}

/// `dst += weight * dequant(scales, qs)` for Q8_0 KV cache value aggregation.
#[inline]
pub fn axpy_q8_head(dst: &mut [f32], scales: &[f32], qs: &[i8], weight: f32) {
    for (b, (&sc, d_chunk)) in scales.iter().zip(dst.chunks_exact_mut(32)).enumerate() {
        let w = weight * sc;
        let v_chunk = &qs[b * 32..(b + 1) * 32];
        for i in 0..32 {
            d_chunk[i] += w * (v_chunk[i] as f32);
        }
    }
}

#[inline]
pub fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    let ss = dot_f32_slices(x, x);
    let inv = 1.0 / (ss / (x.len() as f32) + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * weight[i];
    }
}

#[inline]
pub fn rmsnorm_inplace(x: &mut [f32], weight: &[f32], eps: f32) {
    let ss = dot_f32_slices(x, x);
    let inv = 1.0 / (ss / (x.len() as f32) + eps).sqrt();
    for i in 0..x.len() {
        x[i] = x[i] * inv * weight[i];
    }
}

#[inline]
pub fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let mut max_v = x[0];
    for &v in &x[1..] {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        let e = (*v - max_v).exp();
        *v = e;
        sum += e;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

#[inline]
pub fn swiglu_inplace(gate: &mut [f32], up: &[f32]) {
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        let x = *g;
        *g = (x / (1.0 + (-x).exp())) * u;
    }
}

#[inline]
pub fn geglu_inplace(gate: &mut [f32], up: &[f32]) {
    const SQRT_2_OVER_PI: f32 = 0.7978845608028654;
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        let x = *g;
        let inner = SQRT_2_OVER_PI * (x + 0.044715 * x * x * x);
        let gelu = 0.5 * x * (1.0 + inner.tanh());
        *g = gelu * u;
    }
}

// ============================================================================
// Float weight dot products (F32 / F16 / BF16)
// ============================================================================

#[inline]
fn vec_dot_f32(w_bytes: &[u8], x: &[f32]) -> f32 {
    if (w_bytes.as_ptr() as usize) % 4 == 0 {
        let w = unsafe { std::slice::from_raw_parts(w_bytes.as_ptr().cast::<f32>(), x.len()) };
        return dot_f32_slices(w, x);
    }
    let mut sum = 0.0f32;
    for (b, &xv) in w_bytes.chunks_exact(4).zip(x.iter()) {
        sum += f32::from_le_bytes([b[0], b[1], b[2], b[3]]) * xv;
    }
    sum
}

#[inline]
fn vec_dot_f16(w_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if (w_bytes.as_ptr() as usize) % 2 == 0 {
            return unsafe { dot_f16_f32_neon(w_bytes.as_ptr().cast::<u16>(), x.as_ptr(), x.len()) };
        }
    }
    let mut sum = 0.0f32;
    for (b, &xv) in w_bytes.chunks_exact(2).zip(x.iter()) {
        sum += read_f16_le(b) * xv;
    }
    sum
}

#[inline]
fn vec_dot_bf16(w_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return unsafe { vec_dot_bf16_avx512(w_bytes, x) };
        }
    }
    let mut sum = 0.0f32;
    for (b, &xv) in w_bytes.chunks_exact(2).zip(x.iter()) {
        sum += bf16_to_f32(u16::from_le_bytes([b[0], b[1]])) * xv;
    }
    sum
}

// ============================================================================
// Quantized dot products (dispatching to ARM64 SDOT / x86_64 AVX2 / scalar)
// ============================================================================

#[inline]
pub fn vec_dot_q2_0_q8_0(w: &[u8], x: &[BlockQ8_0]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_q2_0_q8_0_sdot(w, x) };
        }
    }
    let nb = x.len() / 2;
    let mut sumf = 0.0f32;
    for i in 0..nb {
        let blk = &w[i * 18..(i + 1) * 18];
        let d = read_f16_le(&blk[0..2]);
        let qs = &blk[2..18];
        let x0 = &x[i * 2];
        let x1 = &x[i * 2 + 1];
        let mut s0 = 0i32;
        for b in 0..8 {
            let byte = qs[b];
            let base = b * 4;
            s0 += ((byte & 3) as i32 - 1) * (x0.qs[base] as i32)
                + (((byte >> 2) & 3) as i32 - 1) * (x0.qs[base + 1] as i32)
                + (((byte >> 4) & 3) as i32 - 1) * (x0.qs[base + 2] as i32)
                + (((byte >> 6) & 3) as i32 - 1) * (x0.qs[base + 3] as i32);
        }
        let mut s1 = 0i32;
        for b in 0..8 {
            let byte = qs[b + 8];
            let base = b * 4;
            s1 += ((byte & 3) as i32 - 1) * (x1.qs[base] as i32)
                + (((byte >> 2) & 3) as i32 - 1) * (x1.qs[base + 1] as i32)
                + (((byte >> 4) & 3) as i32 - 1) * (x1.qs[base + 2] as i32)
                + (((byte >> 6) & 3) as i32 - 1) * (x1.qs[base + 3] as i32);
        }
        sumf += d * (x0.d * (s0 as f32) + x1.d * (s1 as f32));
    }
    sumf
}

#[inline]
pub fn vec_dot_iq1_s_q8_k(w: &[u8], x: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_iq1_s_q8_k_sdot(w, x) };
        }
    }
    let mut sumf = 0.0f32;
    for (i, xb) in x.iter().enumerate() {
        let blk = &w[i * 50..(i + 1) * 50];
        let d = read_f16_le(&blk[0..2]);
        let qs = &blk[2..34];
        let qh_bytes = &blk[34..50];
        let mut blk_sum = 0.0f32;
        for ib in 0..8 {
            let qh = u16::from_le_bytes([qh_bytes[ib * 2], qh_bytes[ib * 2 + 1]]);
            let dl = (2 * ((qh >> 12) & 7) + 1) as f32;
            let delta = if (qh & 0x8000) != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            };
            let mut sumi = 0i32;
            let xbase = ib * 32;
            for l in 0..4 {
                let idx = (qs[ib * 4 + l] as usize) | ((((qh >> (3 * l)) & 7) as usize) << 8);
                let g = IQ1S_GRID[idx].to_le_bytes();
                let off = xbase + l * 8;
                for j in 0..8 {
                    sumi += (g[j] as i8) as i32 * (xb.qs[off + j] as i32);
                }
            }
            let bsum = (xb.bsums[ib * 2] as i32 + xb.bsums[ib * 2 + 1] as i32) as f32;
            blk_sum += dl * (sumi as f32 + delta * bsum);
        }
        sumf += d * xb.d * blk_sum;
    }
    sumf
}

pub fn vec_dot_iq4_nl_f32(w: &[u8], x: &[f32]) -> f32 {
    let nb = x.len() / 32;
    let mut sumf = 0.0f32;
    for i in 0..nb {
        let blk = &w[i * 18..(i + 1) * 18];
        let d = read_f16_le(&blk[0..2]);
        let qs = &blk[2..18];
        let xb = &x[i * 32..(i + 1) * 32];
        let mut s = 0.0f32;
        for j in 0..16 {
            let b = qs[j];
            s += (KVALUES_IQ4NL[(b & 0x0F) as usize] as f32) * xb[j]
                + (KVALUES_IQ4NL[(b >> 4) as usize] as f32) * xb[j + 16];
        }
        sumf += d * s;
    }
    sumf
}

pub fn vec_dot_iq4_xs_f32(w: &[u8], x: &[f32]) -> f32 {
    let nb = x.len() / 256;
    let mut sumf = 0.0f32;
    for i in 0..nb {
        let blk = &w[i * 136..(i + 1) * 136];
        let d = read_f16_le(&blk[0..2]);
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs_all = &blk[8..136];
        for ib in 0..8 {
            let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32)
                | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
            let dl = d * ((ls - 32) as f32);
            let qs = &qs_all[ib * 16..(ib + 1) * 16];
            let xb = &x[i * 256 + ib * 32..i * 256 + (ib + 1) * 32];
            let mut s = 0.0f32;
            for j in 0..16 {
                let b = qs[j];
                s += (KVALUES_IQ4NL[(b & 0x0F) as usize] as f32) * xb[j]
                    + (KVALUES_IQ4NL[(b >> 4) as usize] as f32) * xb[j + 16];
            }
            sumf += dl * s;
        }
    }
    sumf
}

pub fn vec_dot_iq3_xxs_f32(w: &[u8], x: &[f32]) -> f32 {
    let nb = x.len() / 256;
    let mut sumf = 0.0f32;
    for i in 0..nb {
        let blk = &w[i * 98..(i + 1) * 98];
        let d = read_f16_le(&blk[0..2]);
        let qs_all = &blk[2..66];
        let ss_all = &blk[66..98];
        for ib32 in 0..8 {
            let aux32 = read_u32_le(&ss_all[ib32 * 4..ib32 * 4 + 4]);
            let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
            let qs = &qs_all[ib32 * 8..(ib32 + 1) * 8];
            let xb = &x[i * 256 + ib32 * 32..i * 256 + (ib32 + 1) * 32];
            let mut s = 0.0f32;
            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                let g1 = IQ3XXS_GRID[qs[2 * l] as usize].to_le_bytes();
                let g2 = IQ3XXS_GRID[qs[2 * l + 1] as usize].to_le_bytes();
                for j in 0..4 {
                    let s0 = if (signs & (1u8 << j)) != 0 { -1.0f32 } else { 1.0f32 };
                    let s1 = if (signs & (1u8 << (j + 4))) != 0 { -1.0f32 } else { 1.0f32 };
                    s += (g1[j] as f32) * s0 * xb[l * 8 + j]
                        + (g2[j] as f32) * s1 * xb[l * 8 + j + 4];
                }
            }
            sumf += db * s;
        }
    }
    sumf
}

pub fn vec_dot_iq2_s_f32(w: &[u8], x: &[f32]) -> f32 {
    let nb = x.len() / 256;
    let mut sumf = 0.0f32;
    for i in 0..nb {
        let blk = &w[i * 82..(i + 1) * 82];
        let d = read_f16_le(&blk[0..2]);
        let qs_all = &blk[2..34];
        let signs_all = &blk[34..66];
        let qh_all = &blk[66..74];
        let scales_all = &blk[74..82];
        for ib32 in 0..8 {
            let sc = scales_all[ib32];
            let db0 = d * (0.5 + (sc & 0x0F) as f32) * 0.25;
            let db1 = d * (0.5 + (sc >> 4) as f32) * 0.25;
            let qh = qh_all[ib32] as usize;
            let xb = &x[i * 256 + ib32 * 32..i * 256 + (ib32 + 1) * 32];
            for l in 0..4 {
                let dl = if l < 2 { db0 } else { db1 };
                let idx = (qs_all[ib32 * 4 + l] as usize) | (((qh >> (2 * l)) & 3) << 8);
                let g = IQ2S_GRID[idx].to_le_bytes();
                let signs = signs_all[ib32 * 4 + l];
                let mut s = 0.0f32;
                for j in 0..8 {
                    let sg = if (signs & (1u8 << j)) != 0 { -1.0f32 } else { 1.0f32 };
                    s += (g[j] as f32) * sg * xb[l * 8 + j];
                }
                sumf += dl * s;
            }
        }
    }
    sumf
}

#[inline]
pub fn vec_dot_q4_0_q8_0(w: &[u8], x: &[BlockQ8_0]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_q4_0_q8_0_sdot(w, x) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { vec_dot_q4_0_q8_0_avx2(w, x) };
        }
    }
    vec_dot_q4_0_q8_0_scalar(w, x)
}

#[inline]
pub fn vec_dot_q4_1_q8_0(w: &[u8], x: &[BlockQ8_0]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_q4_1_q8_0_sdot(w, x) };
        }
    }
    vec_dot_q4_1_q8_0_scalar(w, x)
}

#[inline]
pub fn vec_dot_q5_0_q8_0(w: &[u8], x: &[BlockQ8_0]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_q5_0_q8_0_sdot(w, x) };
        }
    }
    let mut sumf = 0.0f32;
    for (i, xb) in x.iter().enumerate() {
        let blk = &w[i * 22..(i + 1) * 22];
        let d = read_f16_le(&blk[0..2]);
        let qh = read_u32_le(&blk[2..6]);
        let qs = &blk[6..22];
        let mut sumi = 0i32;
        for j in 0..16 {
            let b = qs[j];
            let xh0 = ((qh >> j) & 1) << 4;
            let xh1 = ((qh >> (j + 16)) & 1) << 4;
            let w0 = ((b & 0x0F) as u32 | xh0) as i32 - 16;
            let w1 = ((b >> 4) as u32 | xh1) as i32 - 16;
            sumi += w0 * (xb.qs[j] as i32) + w1 * (xb.qs[j + 16] as i32);
        }
        sumf += d * xb.d * (sumi as f32);
    }
    sumf
}

#[inline]
pub fn vec_dot_q5_1_q8_0(w: &[u8], x: &[BlockQ8_0]) -> f32 {
    let mut sumf = 0.0f32;
    for (i, xb) in x.iter().enumerate() {
        let blk = &w[i * 24..(i + 1) * 24];
        let d = read_f16_le(&blk[0..2]);
        let m = read_f16_le(&blk[2..4]);
        let qh = read_u32_le(&blk[4..8]);
        let qs = &blk[8..24];
        let mut sumi = 0i32;
        for j in 0..16 {
            let b = qs[j];
            let xh0 = ((qh >> j) & 1) << 4;
            let xh1 = ((qh >> (j + 16)) & 1) << 4;
            let w0 = ((b & 0x0F) as u32 | xh0) as i32;
            let w1 = ((b >> 4) as u32 | xh1) as i32;
            sumi += w0 * (xb.qs[j] as i32) + w1 * (xb.qs[j + 16] as i32);
        }
        sumf += d * xb.d * (sumi as f32) + m * xb.s;
    }
    sumf
}

#[inline]
pub fn vec_dot_q8_0_q8_0(w: &[u8], x: &[BlockQ8_0]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_q8_0_q8_0_sdot(w, x) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            return unsafe { vec_dot_q8_0_q8_0_avx512vnni(w, x) };
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { vec_dot_q8_0_q8_0_avx2(w, x) };
        }
    }
    vec_dot_q8_0_q8_0_scalar(w, x)
}

#[inline]
pub fn vec_dot_q4_k_q8_k(w: &[u8], x: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_q4_k_q8_k_sdot(w, x) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            return unsafe { vec_dot_q4_k_q8_k_avx512vnni(w, x) };
        }
    }
    vec_dot_q4_k_q8_k_scalar(w, x)
}

#[inline]
pub fn vec_dot_q6_k_q8_k(w: &[u8], x: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_q6_k_q8_k_sdot(w, x) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            return unsafe { vec_dot_q6_k_q8_k_avx512vnni(w, x) };
        }
    }
    vec_dot_q6_k_q8_k_scalar(w, x)
}

#[inline]
pub fn vec_dot_q5_k_q8_k(w: &[u8], x: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            return unsafe { vec_dot_q5_k_q8_k_avx512vnni(w, x) };
        }
    }
    let mut sumf = 0.0f32;
    for (i, xb) in x.iter().enumerate() {
        let blk = &w[i * 176..(i + 1) * 176];
        let d = read_f16_le(&blk[0..2]);
        let dmin = read_f16_le(&blk[2..4]);
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];

        let mut sum_m = 0i32;
        let mut sum_q = 0i32;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        for c in 0..4 {
            let (sc1, m1) = get_scale_min_k4(c * 2, scales);
            let (sc2, m2) = get_scale_min_k4(c * 2 + 1, scales);
            sum_m += (m1 as i32) * (xb.bsums[c * 4] as i32 + xb.bsums[c * 4 + 1] as i32);
            sum_m += (m2 as i32) * (xb.bsums[c * 4 + 2] as i32 + xb.bsums[c * 4 + 3] as i32);

            let q = &qs[c * 32..(c + 1) * 32];
            let xq1 = &xb.qs[c * 64..c * 64 + 32];
            let xq2 = &xb.qs[c * 64 + 32..c * 64 + 64];
            let mut s1 = 0i32;
            let mut s2 = 0i32;
            for l in 0..32 {
                let hi1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                let hi2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                s1 += ((q[l] & 0x0F) + hi1) as i32 * (xq1[l] as i32);
                s2 += ((q[l] >> 4) + hi2) as i32 * (xq2[l] as i32);
            }
            sum_q += (sc1 as i32) * s1 + (sc2 as i32) * s2;
            u1 = u1.wrapping_shl(2);
            u2 = u2.wrapping_shl(2);
        }
        sumf += d * xb.d * (sum_q as f32) - dmin * xb.d * (sum_m as f32);
    }
    sumf
}

#[inline]
pub fn vec_dot_q2_k_q8_k(w: &[u8], x: &[BlockQ8K]) -> f32 {
    let mut sumf = 0.0f32;
    for (i, xb) in x.iter().enumerate() {
        let blk = &w[i * 84..(i + 1) * 84];
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = read_f16_le(&blk[80..82]);
        let dmin = read_f16_le(&blk[82..84]);

        let mut sum_m = 0i32;
        for j in 0..16 {
            sum_m += (scales[j] >> 4) as i32 * (xb.bsums[j] as i32);
        }

        let mut sum_q = 0i32;
        let mut is = 0usize;
        let mut x_off = 0usize;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            for shift in [0u8, 2, 4, 6] {
                let sc0 = (scales[is] & 0x0F) as i32;
                let mut s0 = 0i32;
                for l in 0..16 {
                    s0 += ((q[l] >> shift) & 3) as i32 * (xb.qs[x_off + l] as i32);
                }
                sum_q += sc0 * s0;
                is += 1;
                x_off += 16;

                let sc1 = (scales[is] & 0x0F) as i32;
                let mut s1 = 0i32;
                for l in 0..16 {
                    s1 += ((q[l + 16] >> shift) & 3) as i32 * (xb.qs[x_off + l] as i32);
                }
                sum_q += sc1 * s1;
                is += 1;
                x_off += 16;
            }
        }
        sumf += d * xb.d * (sum_q as f32) - dmin * xb.d * (sum_m as f32);
    }
    sumf
}

#[inline]
pub fn vec_dot_q3_k_q8_k(w: &[u8], x: &[BlockQ8K]) -> f32 {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0F0F_0F0F;
    let mut sumf = 0.0f32;
    for (i, xb) in x.iter().enumerate() {
        let blk = &w[i * 110..(i + 1) * 110];
        let hmask = &blk[0..32];
        let qs = &blk[32..96];
        let scales_raw = &blk[96..108];
        let d_all = read_f16_le(&blk[108..110]);

        let a0 = read_u32_le(&scales_raw[0..4]);
        let a1 = read_u32_le(&scales_raw[4..8]);
        let tmp = read_u32_le(&scales_raw[8..12]);
        let words = [
            (a0 & KMASK2) | ((tmp & KMASK1) << 4),
            (a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4),
            ((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4),
            ((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4),
        ];
        let mut scales = [0i8; 16];
        for (k, word) in words.into_iter().enumerate() {
            let bs = word.to_le_bytes();
            for j in 0..4 {
                scales[k * 4 + j] = (bs[j] as i32 - 32) as i8;
            }
        }

        let mut sum_q = 0i32;
        let mut is = 0usize;
        let mut x_off = 0usize;
        let mut m = 1u8;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            for shift in [0u8, 2, 4, 6] {
                let mut s0 = 0i32;
                for l in 0..16 {
                    let qv =
                        ((q[l] >> shift) & 3) as i32 - if (hmask[l] & m) != 0 { 0 } else { 4 };
                    s0 += qv * (xb.qs[x_off + l] as i32);
                }
                sum_q += (scales[is] as i32) * s0;
                is += 1;
                x_off += 16;

                let mut s1 = 0i32;
                for l in 0..16 {
                    let qv = ((q[l + 16] >> shift) & 3) as i32
                        - if (hmask[l + 16] & m) != 0 { 0 } else { 4 };
                    s1 += qv * (xb.qs[x_off + l] as i32);
                }
                sum_q += (scales[is] as i32) * s1;
                is += 1;
                x_off += 16;

                m = m.wrapping_shl(1);
            }
        }
        sumf += d_all * xb.d * (sum_q as f32);
    }
    sumf
}

// ============================================================================
// Scalar reference kernels (fallback + used to validate SIMD kernels in tests)
// ============================================================================

#[inline]
fn vec_dot_q4_0_q8_0_scalar(w: &[u8], x: &[BlockQ8_0]) -> f32 {
    let mut sumf = 0.0f32;
    for (i, xb) in x.iter().enumerate() {
        let blk = &w[i * 18..(i + 1) * 18];
        let d = read_f16_le(&blk[0..2]);
        let qs = &blk[2..18];
        let mut sumi = 0i32;
        for j in 0..16 {
            let b = qs[j];
            let v0 = (b & 0x0F) as i32 - 8;
            let v1 = (b >> 4) as i32 - 8;
            sumi += v0 * (xb.qs[j] as i32) + v1 * (xb.qs[j + 16] as i32);
        }
        sumf += d * xb.d * (sumi as f32);
    }
    sumf
}

#[inline]
fn vec_dot_q4_1_q8_0_scalar(w: &[u8], x: &[BlockQ8_0]) -> f32 {
    let mut sumf = 0.0f32;
    for (i, xb) in x.iter().enumerate() {
        let blk = &w[i * 20..(i + 1) * 20];
        let d = read_f16_le(&blk[0..2]);
        let m = read_f16_le(&blk[2..4]);
        let qs = &blk[4..20];
        let mut sumi = 0i32;
        for j in 0..16 {
            let b = qs[j];
            sumi += ((b & 0x0F) as i32) * (xb.qs[j] as i32)
                + ((b >> 4) as i32) * (xb.qs[j + 16] as i32);
        }
        sumf += d * xb.d * (sumi as f32) + m * xb.s;
    }
    sumf
}

#[inline]
fn vec_dot_q8_0_q8_0_scalar(w: &[u8], x: &[BlockQ8_0]) -> f32 {
    let mut sumf = 0.0f32;
    for (i, xb) in x.iter().enumerate() {
        let blk = &w[i * 34..(i + 1) * 34];
        let d = read_f16_le(&blk[0..2]);
        let qs = &blk[2..34];
        let mut sumi = 0i32;
        for j in 0..32 {
            sumi += (qs[j] as i8) as i32 * (xb.qs[j] as i32);
        }
        sumf += d * xb.d * (sumi as f32);
    }
    sumf
}

#[inline]
fn vec_dot_q4_k_q8_k_scalar(w: &[u8], x: &[BlockQ8K]) -> f32 {
    let mut sumf = 0.0f32;
    for (i, xb) in x.iter().enumerate() {
        let blk = &w[i * 144..(i + 1) * 144];
        let d = read_f16_le(&blk[0..2]);
        let dmin = read_f16_le(&blk[2..4]);
        let scales = &blk[4..16];
        let qs = &blk[16..144];

        let mut sum_m = 0i32;
        let mut sum_q = 0i32;
        for c in 0..4 {
            let (sc1, m1) = get_scale_min_k4(c * 2, scales);
            let (sc2, m2) = get_scale_min_k4(c * 2 + 1, scales);
            sum_m += (m1 as i32) * (xb.bsums[c * 4] as i32 + xb.bsums[c * 4 + 1] as i32);
            sum_m += (m2 as i32) * (xb.bsums[c * 4 + 2] as i32 + xb.bsums[c * 4 + 3] as i32);

            let q = &qs[c * 32..(c + 1) * 32];
            let xq1 = &xb.qs[c * 64..c * 64 + 32];
            let xq2 = &xb.qs[c * 64 + 32..c * 64 + 64];
            let mut s1 = 0i32;
            let mut s2 = 0i32;
            for l in 0..32 {
                s1 += (q[l] & 0x0F) as i32 * (xq1[l] as i32);
                s2 += (q[l] >> 4) as i32 * (xq2[l] as i32);
            }
            sum_q += (sc1 as i32) * s1 + (sc2 as i32) * s2;
        }
        sumf += d * xb.d * (sum_q as f32) - dmin * xb.d * (sum_m as f32);
    }
    sumf
}

#[inline]
fn vec_dot_q6_k_q8_k_scalar(w: &[u8], x: &[BlockQ8K]) -> f32 {
    let mut sumf = 0.0f32;
    for (i, xb) in x.iter().enumerate() {
        let blk = &w[i * 210..(i + 1) * 210];
        let ql_all = &blk[0..128];
        let qh_all = &blk[128..192];
        let sc_all = &blk[192..208];
        let d = read_f16_le(&blk[208..210]);
        let mut block_sum = 0i32;
        for half in 0..2 {
            let ql = &ql_all[half * 64..(half + 1) * 64];
            let qh = &qh_all[half * 32..(half + 1) * 32];
            let sc = &sc_all[half * 8..(half + 1) * 8];
            let xq = &xb.qs[half * 128..(half + 1) * 128];
            for seg in 0..2 {
                let mut s1 = 0i32;
                let mut s2 = 0i32;
                let mut s3 = 0i32;
                let mut s4 = 0i32;
                let base = seg * 16;
                for k in 0..16 {
                    let l = base + k;
                    let q1 = (((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) as i8) - 32;
                    let q2 = (((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i8) - 32;
                    let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8) - 32;
                    let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8) - 32;
                    s1 += (q1 as i32) * (xq[l] as i32);
                    s2 += (q2 as i32) * (xq[l + 32] as i32);
                    s3 += (q3 as i32) * (xq[l + 64] as i32);
                    s4 += (q4 as i32) * (xq[l + 96] as i32);
                }
                block_sum += (sc[seg] as i8) as i32 * s1
                    + (sc[seg + 2] as i8) as i32 * s2
                    + (sc[seg + 4] as i8) as i32 * s3
                    + (sc[seg + 6] as i8) as i32 * s4;
            }
        }
        sumf += d * xb.d * (block_sum as f32);
    }
    sumf
}

// ============================================================================
// ARM64 Bare-Metal NEON + SDOT (`sdot`) Kernels (Apple Silicon / ARMv8.2+)
// ============================================================================

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[inline]
unsafe fn vdotq_s32_sdot(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    core::arch::asm!(
        "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
        acc = inout(vreg) acc,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack)
    );
    acc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn f16x8_to_f32x4x2(h: uint16x8_t) -> (float32x4_t, float32x4_t) {
    let lo: float32x4_t;
    let hi: float32x4_t;
    core::arch::asm!(
        "fcvtl {lo:v}.4s, {h:v}.4h",
        "fcvtl2 {hi:v}.4s, {h:v}.8h",
        lo = out(vreg) lo,
        hi = lateout(vreg) hi,
        h = in(vreg) h,
        options(pure, nomem, nostack)
    );
    (lo, hi)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 16 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4)));
        acc2 = vfmaq_f32(acc2, vld1q_f32(ap.add(i + 8)), vld1q_f32(bp.add(i + 8)));
        acc3 = vfmaq_f32(acc3, vld1q_f32(ap.add(i + 12)), vld1q_f32(bp.add(i + 12)));
        i += 16;
    }
    while i + 4 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
        i += 4;
    }
    let sum_v = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    let mut sum = vaddvq_f32(sum_v);
    while i < n {
        sum += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_f16_f32_neon(ap: *const u16, bp: *const f32, n: usize) -> f32 {
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 16 <= n {
        let h0 = vld1q_u16(ap.add(i));
        let h1 = vld1q_u16(ap.add(i + 8));
        let (f0, f1) = f16x8_to_f32x4x2(h0);
        let (f2, f3) = f16x8_to_f32x4x2(h1);
        acc0 = vfmaq_f32(acc0, f0, vld1q_f32(bp.add(i)));
        acc1 = vfmaq_f32(acc1, f1, vld1q_f32(bp.add(i + 4)));
        acc2 = vfmaq_f32(acc2, f2, vld1q_f32(bp.add(i + 8)));
        acc3 = vfmaq_f32(acc3, f3, vld1q_f32(bp.add(i + 12)));
        i += 16;
    }
    while i + 8 <= n {
        let h0 = vld1q_u16(ap.add(i));
        let (f0, f1) = f16x8_to_f32x4x2(h0);
        acc0 = vfmaq_f32(acc0, f0, vld1q_f32(bp.add(i)));
        acc1 = vfmaq_f32(acc1, f1, vld1q_f32(bp.add(i + 4)));
        i += 8;
    }
    let sum_v = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    let mut sum = vaddvq_f32(sum_v);
    while i < n {
        sum += crate::quant::f16_to_f32(*ap.add(i)) * *bp.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn axpy_f16_neon(dst: *mut f32, src: *const u16, weight: f32, n: usize) {
    let wv = vdupq_n_f32(weight);
    let mut i = 0usize;
    while i + 8 <= n {
        let h = vld1q_u16(src.add(i));
        let (f0, f1) = f16x8_to_f32x4x2(h);
        let d0 = vld1q_f32(dst.add(i));
        let d1 = vld1q_f32(dst.add(i + 4));
        vst1q_f32(dst.add(i), vfmaq_f32(d0, f0, wv));
        vst1q_f32(dst.add(i + 4), vfmaq_f32(d1, f1, wv));
        i += 8;
    }
    while i < n {
        *dst.add(i) += weight * crate::quant::f16_to_f32(*src.add(i));
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn vec_dot_q4_0_q8_0_sdot(w: &[u8], x: &[BlockQ8_0]) -> f32 {
    let nb = x.len();
    let wp = w.as_ptr();
    let xp = x.as_ptr();
    let mask_lo = vdupq_n_u8(0x0F);
    let sub8 = vdupq_n_s8(8);
    let zero = vdupq_n_s32(0);

    let mut sumf0 = 0.0f32;
    let mut sumf1 = 0.0f32;
    let mut i = 0usize;

    while i + 1 < nb {
        let b0 = wp.add(i * 18);
        let b1 = wp.add((i + 1) * 18);
        let x0 = &*xp.add(i);
        let x1 = &*xp.add(i + 1);

        let d0 = crate::quant::f16_to_f32(u16::from_le_bytes([*b0, *b0.add(1)])) * x0.d;
        let d1 = crate::quant::f16_to_f32(u16::from_le_bytes([*b1, *b1.add(1)])) * x1.d;

        let q0 = vld1q_u8(b0.add(2));
        let q1 = vld1q_u8(b1.add(2));

        let q0_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q0, mask_lo)), sub8);
        let q0_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), sub8);
        let q1_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q1, mask_lo)), sub8);
        let q1_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), sub8);

        let x0_lo = vld1q_s8(x0.qs.as_ptr());
        let x0_hi = vld1q_s8(x0.qs.as_ptr().add(16));
        let x1_lo = vld1q_s8(x1.qs.as_ptr());
        let x1_hi = vld1q_s8(x1.qs.as_ptr().add(16));

        let acc0 = vdotq_s32_sdot(vdotq_s32_sdot(zero, q0_lo, x0_lo), q0_hi, x0_hi);
        let acc1 = vdotq_s32_sdot(vdotq_s32_sdot(zero, q1_lo, x1_lo), q1_hi, x1_hi);

        sumf0 += d0 * (vaddvq_s32(acc0) as f32);
        sumf1 += d1 * (vaddvq_s32(acc1) as f32);
        i += 2;
    }

    if i < nb {
        let b0 = wp.add(i * 18);
        let x0 = &*xp.add(i);
        let d0 = crate::quant::f16_to_f32(u16::from_le_bytes([*b0, *b0.add(1)])) * x0.d;
        let q0 = vld1q_u8(b0.add(2));
        let q0_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q0, mask_lo)), sub8);
        let q0_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), sub8);
        let x0_lo = vld1q_s8(x0.qs.as_ptr());
        let x0_hi = vld1q_s8(x0.qs.as_ptr().add(16));
        let acc0 = vdotq_s32_sdot(vdotq_s32_sdot(zero, q0_lo, x0_lo), q0_hi, x0_hi);
        sumf0 += d0 * (vaddvq_s32(acc0) as f32);
    }

    sumf0 + sumf1
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn vec_dot_q4_1_q8_0_sdot(w: &[u8], x: &[BlockQ8_0]) -> f32 {
    let nb = x.len();
    let wp = w.as_ptr();
    let xp = x.as_ptr();
    let mask_lo = vdupq_n_u8(0x0F);
    let zero = vdupq_n_s32(0);

    let mut sumf = 0.0f32;
    for i in 0..nb {
        let b = wp.add(i * 20);
        let xb = &*xp.add(i);
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*b, *b.add(1)]));
        let m = crate::quant::f16_to_f32(u16::from_le_bytes([*b.add(2), *b.add(3)]));
        let q = vld1q_u8(b.add(4));
        let q_lo = vreinterpretq_s8_u8(vandq_u8(q, mask_lo));
        let q_hi = vreinterpretq_s8_u8(vshrq_n_u8(q, 4));
        let x_lo = vld1q_s8(xb.qs.as_ptr());
        let x_hi = vld1q_s8(xb.qs.as_ptr().add(16));
        let acc = vdotq_s32_sdot(vdotq_s32_sdot(zero, q_lo, x_lo), q_hi, x_hi);
        sumf += d * xb.d * (vaddvq_s32(acc) as f32) + m * xb.s;
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn vec_dot_q8_0_q8_0_sdot(w: &[u8], x: &[BlockQ8_0]) -> f32 {
    let nb = x.len();
    let wp = w.as_ptr();
    let xp = x.as_ptr();
    let zero = vdupq_n_s32(0);

    let mut sumf0 = 0.0f32;
    let mut sumf1 = 0.0f32;
    let mut i = 0usize;

    while i + 1 < nb {
        let b0 = wp.add(i * 34);
        let b1 = wp.add((i + 1) * 34);
        let x0 = &*xp.add(i);
        let x1 = &*xp.add(i + 1);

        let d0 = crate::quant::f16_to_f32(u16::from_le_bytes([*b0, *b0.add(1)])) * x0.d;
        let d1 = crate::quant::f16_to_f32(u16::from_le_bytes([*b1, *b1.add(1)])) * x1.d;

        let w0_lo = vld1q_s8(b0.add(2).cast::<i8>());
        let w0_hi = vld1q_s8(b0.add(18).cast::<i8>());
        let w1_lo = vld1q_s8(b1.add(2).cast::<i8>());
        let w1_hi = vld1q_s8(b1.add(18).cast::<i8>());

        let x0_lo = vld1q_s8(x0.qs.as_ptr());
        let x0_hi = vld1q_s8(x0.qs.as_ptr().add(16));
        let x1_lo = vld1q_s8(x1.qs.as_ptr());
        let x1_hi = vld1q_s8(x1.qs.as_ptr().add(16));

        let acc0 = vdotq_s32_sdot(vdotq_s32_sdot(zero, w0_lo, x0_lo), w0_hi, x0_hi);
        let acc1 = vdotq_s32_sdot(vdotq_s32_sdot(zero, w1_lo, x1_lo), w1_hi, x1_hi);

        sumf0 += d0 * (vaddvq_s32(acc0) as f32);
        sumf1 += d1 * (vaddvq_s32(acc1) as f32);
        i += 2;
    }

    if i < nb {
        let b0 = wp.add(i * 34);
        let x0 = &*xp.add(i);
        let d0 = crate::quant::f16_to_f32(u16::from_le_bytes([*b0, *b0.add(1)])) * x0.d;
        let w0_lo = vld1q_s8(b0.add(2).cast::<i8>());
        let w0_hi = vld1q_s8(b0.add(18).cast::<i8>());
        let x0_lo = vld1q_s8(x0.qs.as_ptr());
        let x0_hi = vld1q_s8(x0.qs.as_ptr().add(16));
        let acc0 = vdotq_s32_sdot(vdotq_s32_sdot(zero, w0_lo, x0_lo), w0_hi, x0_hi);
        sumf0 += d0 * (vaddvq_s32(acc0) as f32);
    }

    sumf0 + sumf1
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn vec_dot_q4_k_q8_k_sdot(w: &[u8], x: &[BlockQ8K]) -> f32 {
    let nb = x.len();
    let wp = w.as_ptr();
    let xp = x.as_ptr();
    let mask_lo = vdupq_n_u8(0x0F);
    let zero = vdupq_n_s32(0);

    let mut sumf = 0.0f32;
    for i in 0..nb {
        let blk = wp.add(i * 144);
        let xb = &*xp.add(i);
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let dmin = crate::quant::f16_to_f32(u16::from_le_bytes([*blk.add(2), *blk.add(3)]));
        let scales = std::slice::from_raw_parts(blk.add(4), 12);
        let qs = blk.add(16);
        let xqs = xb.qs.as_ptr();

        let mut sum_m = 0i32;
        let mut sum_q = 0i32;

        for c in 0..4 {
            let (sc1, m1) = get_scale_min_k4(c * 2, scales);
            let (sc2, m2) = get_scale_min_k4(c * 2 + 1, scales);
            sum_m += (m1 as i32) * (xb.bsums[c * 4] as i32 + xb.bsums[c * 4 + 1] as i32);
            sum_m += (m2 as i32) * (xb.bsums[c * 4 + 2] as i32 + xb.bsums[c * 4 + 3] as i32);

            let q_ptr = qs.add(c * 32);
            let q0 = vld1q_u8(q_ptr);
            let q1 = vld1q_u8(q_ptr.add(16));

            let q0_lo = vreinterpretq_s8_u8(vandq_u8(q0, mask_lo));
            let q1_lo = vreinterpretq_s8_u8(vandq_u8(q1, mask_lo));
            let q0_hi = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
            let q1_hi = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));

            let x_ptr = xqs.add(c * 64);
            let x0 = vld1q_s8(x_ptr);
            let x1 = vld1q_s8(x_ptr.add(16));
            let x2 = vld1q_s8(x_ptr.add(32));
            let x3 = vld1q_s8(x_ptr.add(48));

            let acc1 = vdotq_s32_sdot(vdotq_s32_sdot(zero, q0_lo, x0), q1_lo, x1);
            let acc2 = vdotq_s32_sdot(vdotq_s32_sdot(zero, q0_hi, x2), q1_hi, x3);

            sum_q += (sc1 as i32) * vaddvq_s32(acc1) + (sc2 as i32) * vaddvq_s32(acc2);
        }

        sumf += d * xb.d * (sum_q as f32) - dmin * xb.d * (sum_m as f32);
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn vec_dot_q6_k_q8_k_sdot(w: &[u8], x: &[BlockQ8K]) -> f32 {
    let nb = x.len();
    let wp = w.as_ptr();
    let xp = x.as_ptr();
    let mask_lo = vdupq_n_u8(0x0F);
    let mask_2b = vdupq_n_u8(0x03);
    let sub32 = vdupq_n_s8(32);
    let zero = vdupq_n_s32(0);

    let mut sumf = 0.0f32;
    for i in 0..nb {
        let blk = wp.add(i * 210);
        let xb = &*xp.add(i);
        let ql_all = blk;
        let qh_all = blk.add(128);
        let sc_all = blk.add(192).cast::<i8>();
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk.add(208), *blk.add(209)]));
        let xqs = xb.qs.as_ptr();

        let mut block_sum = 0i32;
        for half in 0..2 {
            let ql = ql_all.add(half * 64);
            let qh = qh_all.add(half * 32);
            let sc = sc_all.add(half * 8);
            let xq = xqs.add(half * 128);

            for seg in 0..2 {
                let off = seg * 16;
                let ql0 = vld1q_u8(ql.add(off));
                let ql1 = vld1q_u8(ql.add(off + 32));
                let qhv = vld1q_u8(qh.add(off));

                let h0 = vshlq_n_u8(vandq_u8(qhv, mask_2b), 4);
                let h1 = vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), mask_2b), 4);
                let h2 = vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), mask_2b), 4);
                let h3 = vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 6), mask_2b), 4);

                let q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, mask_lo), h0)), sub32);
                let q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, mask_lo), h1)), sub32);
                let q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), h2)), sub32);
                let q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), h3)), sub32);

                let x1 = vld1q_s8(xq.add(off));
                let x2 = vld1q_s8(xq.add(off + 32));
                let x3 = vld1q_s8(xq.add(off + 64));
                let x4 = vld1q_s8(xq.add(off + 96));

                let d1 = vaddvq_s32(vdotq_s32_sdot(zero, q1, x1));
                let d2 = vaddvq_s32(vdotq_s32_sdot(zero, q2, x2));
                let d3 = vaddvq_s32(vdotq_s32_sdot(zero, q3, x3));
                let d4 = vaddvq_s32(vdotq_s32_sdot(zero, q4, x4));

                block_sum += (*sc.add(seg) as i32) * d1
                    + (*sc.add(seg + 2) as i32) * d2
                    + (*sc.add(seg + 4) as i32) * d3
                    + (*sc.add(seg + 6) as i32) * d4;
            }
        }
        sumf += d * xb.d * (block_sum as f32);
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn vec_dot_q2_0_q8_0_sdot(w: &[u8], x: &[BlockQ8_0]) -> f32 {
    let nb = x.len() / 2;
    let wp = w.as_ptr();
    let xp = x.as_ptr();
    let mask2 = vdup_n_u8(0x03);
    let sub1 = vdupq_n_s8(1);
    let zero = vdupq_n_s32(0);

    let mut sumf = 0.0f32;
    for i in 0..nb {
        let blk = wp.add(i * 18);
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let x0 = &*xp.add(i * 2);
        let x1 = &*xp.add(i * 2 + 1);

        // First 32 elements: 8 packed bytes -> 4 lanes of 8 elements via vld4_s8 on x0.qs
        let q_lo = vld1_u8(blk.add(2));
        let w0 = vsubq_s8(
            vreinterpretq_s8_u8(vcombine_u8(vand_u8(q_lo, mask2), vand_u8(vshr_n_u8(q_lo, 2), mask2))),
            sub1,
        );
        let w1 = vsubq_s8(
            vreinterpretq_s8_u8(vcombine_u8(vand_u8(vshr_n_u8(q_lo, 4), mask2), vshr_n_u8(q_lo, 6))),
            sub1,
        );
        let xd0 = vld4_s8(x0.qs.as_ptr());
        let xv0 = vcombine_s8(xd0.0, xd0.1);
        let xv1 = vcombine_s8(xd0.2, xd0.3);
        let acc0 = vdotq_s32_sdot(vdotq_s32_sdot(zero, w0, xv0), w1, xv1);

        // Second 32 elements: 8 packed bytes -> vld4_s8 on x1.qs
        let q_hi = vld1_u8(blk.add(10));
        let w2 = vsubq_s8(
            vreinterpretq_s8_u8(vcombine_u8(vand_u8(q_hi, mask2), vand_u8(vshr_n_u8(q_hi, 2), mask2))),
            sub1,
        );
        let w3 = vsubq_s8(
            vreinterpretq_s8_u8(vcombine_u8(vand_u8(vshr_n_u8(q_hi, 4), mask2), vshr_n_u8(q_hi, 6))),
            sub1,
        );
        let xd1 = vld4_s8(x1.qs.as_ptr());
        let xv2 = vcombine_s8(xd1.0, xd1.1);
        let xv3 = vcombine_s8(xd1.2, xd1.3);
        let acc1 = vdotq_s32_sdot(vdotq_s32_sdot(zero, w2, xv2), w3, xv3);

        sumf += d * (x0.d * (vaddvq_s32(acc0) as f32) + x1.d * (vaddvq_s32(acc1) as f32));
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn vec_dot_q2_0_q8_0_2rows_sdot(w0: &[u8], w1: &[u8], x: &[BlockQ8_0]) -> (f32, f32) {
    let nb = x.len() / 2;
    let wp0 = w0.as_ptr();
    let wp1 = w1.as_ptr();
    let xp = x.as_ptr();
    let mask2 = vdup_n_u8(0x03);
    let sub1 = vdupq_n_s8(1);
    let zero = vdupq_n_s32(0);

    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    for i in 0..nb {
        let b0 = wp0.add(i * 18);
        let b1 = wp1.add(i * 18);
        let d0 = crate::quant::f16_to_f32(u16::from_le_bytes([*b0, *b0.add(1)]));
        let d1 = crate::quant::f16_to_f32(u16::from_le_bytes([*b1, *b1.add(1)]));
        let x0 = &*xp.add(i * 2);
        let x1 = &*xp.add(i * 2 + 1);

        // Deinterleave x0 and x1 ONCE for both rows!
        let xd0 = vld4_s8(x0.qs.as_ptr());
        let xv0 = vcombine_s8(xd0.0, xd0.1);
        let xv1 = vcombine_s8(xd0.2, xd0.3);
        let xd1 = vld4_s8(x1.qs.as_ptr());
        let xv2 = vcombine_s8(xd1.0, xd1.1);
        let xv3 = vcombine_s8(xd1.2, xd1.3);

        // Row 0
        let qa0 = vld1_u8(b0.add(2));
        let ra0 = vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(qa0, mask2), vand_u8(vshr_n_u8(qa0, 2), mask2))), sub1);
        let ra1 = vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(vshr_n_u8(qa0, 4), mask2), vshr_n_u8(qa0, 6))), sub1);
        let acc0a = vdotq_s32_sdot(vdotq_s32_sdot(zero, ra0, xv0), ra1, xv1);

        let qa1 = vld1_u8(b0.add(10));
        let ra2 = vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(qa1, mask2), vand_u8(vshr_n_u8(qa1, 2), mask2))), sub1);
        let ra3 = vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(vshr_n_u8(qa1, 4), mask2), vshr_n_u8(qa1, 6))), sub1);
        let acc0b = vdotq_s32_sdot(vdotq_s32_sdot(zero, ra2, xv2), ra3, xv3);

        sum0 += d0 * (x0.d * (vaddvq_s32(acc0a) as f32) + x1.d * (vaddvq_s32(acc0b) as f32));

        // Row 1
        let qb0 = vld1_u8(b1.add(2));
        let rb0 = vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(qb0, mask2), vand_u8(vshr_n_u8(qb0, 2), mask2))), sub1);
        let rb1 = vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(vshr_n_u8(qb0, 4), mask2), vshr_n_u8(qb0, 6))), sub1);
        let acc1a = vdotq_s32_sdot(vdotq_s32_sdot(zero, rb0, xv0), rb1, xv1);

        let qb1 = vld1_u8(b1.add(10));
        let rb2 = vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(qb1, mask2), vand_u8(vshr_n_u8(qb1, 2), mask2))), sub1);
        let rb3 = vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(vshr_n_u8(qb1, 4), mask2), vshr_n_u8(qb1, 6))), sub1);
        let acc1b = vdotq_s32_sdot(vdotq_s32_sdot(zero, rb2, xv2), rb3, xv3);

        sum1 += d1 * (x0.d * (vaddvq_s32(acc1a) as f32) + x1.d * (vaddvq_s32(acc1b) as f32));
    }
    (sum0, sum1)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn vec_dot_iq1_s_q8_k_sdot(w: &[u8], x: &[BlockQ8K]) -> f32 {
    let nb = x.len();
    let wp = w.as_ptr();
    let xp = x.as_ptr();
    let gp = IQ1S_GRID.as_ptr();
    let zero = vdupq_n_s32(0);

    let mut sumf = 0.0f32;
    for i in 0..nb {
        let blk = wp.add(i * 50);
        let xb = &*xp.add(i);
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let qs = blk.add(2);
        let qhp = blk.add(34);
        let xqs = xb.qs.as_ptr();
        let mut blk_sum = 0.0f32;

        for ib in 0..8 {
            let qh = u16::from_le_bytes([*qhp.add(ib * 2), *qhp.add(ib * 2 + 1)]);
            let dl = (2 * ((qh >> 12) & 7) + 1) as f32;
            let delta = if (qh & 0x8000) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };

            let qoff = ib * 4;
            let g0 = *gp.add((*qs.add(qoff) as usize) | (((qh & 7) as usize) << 8));
            let g1 = *gp.add((*qs.add(qoff + 1) as usize) | ((((qh >> 3) & 7) as usize) << 8));
            let g2 = *gp.add((*qs.add(qoff + 2) as usize) | ((((qh >> 6) & 7) as usize) << 8));
            let g3 = *gp.add((*qs.add(qoff + 3) as usize) | ((((qh >> 9) & 7) as usize) << 8));

            let v0 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(g0), vcreate_u64(g1)));
            let v1 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(g2), vcreate_u64(g3)));

            let x0 = vld1q_s8(xqs.add(ib * 32));
            let x1 = vld1q_s8(xqs.add(ib * 32 + 16));
            let acc = vdotq_s32_sdot(vdotq_s32_sdot(zero, v0, x0), v1, x1);
            let sumi = vaddvq_s32(acc) as f32;
            let bsum = (xb.bsums[ib * 2] as i32 + xb.bsums[ib * 2 + 1] as i32) as f32;
            blk_sum += dl * (sumi + delta * bsum);
        }
        sumf += d * xb.d * blk_sum;
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn vec_dot_iq1_s_q8_k_2rows_sdot(w0: &[u8], w1: &[u8], x: &[BlockQ8K]) -> (f32, f32) {
    let nb = x.len();
    let wp0 = w0.as_ptr();
    let wp1 = w1.as_ptr();
    let xp = x.as_ptr();
    let gp = IQ1S_GRID.as_ptr();
    let zero = vdupq_n_s32(0);

    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    for i in 0..nb {
        let b0 = wp0.add(i * 50);
        let b1 = wp1.add(i * 50);
        let xb = &*xp.add(i);
        let d0 = crate::quant::f16_to_f32(u16::from_le_bytes([*b0, *b0.add(1)]));
        let d1 = crate::quant::f16_to_f32(u16::from_le_bytes([*b1, *b1.add(1)]));
        let qs0 = b0.add(2);
        let qhp0 = b0.add(34);
        let qs1 = b1.add(2);
        let qhp1 = b1.add(34);
        let xqs = xb.qs.as_ptr();
        let mut bs0 = 0.0f32;
        let mut bs1 = 0.0f32;

        for ib in 0..8 {
            let x0 = vld1q_s8(xqs.add(ib * 32));
            let x1 = vld1q_s8(xqs.add(ib * 32 + 16));
            let bsum = (xb.bsums[ib * 2] as i32 + xb.bsums[ib * 2 + 1] as i32) as f32;
            let qoff = ib * 4;

            let qh0 = u16::from_le_bytes([*qhp0.add(ib * 2), *qhp0.add(ib * 2 + 1)]);
            let dl0 = (2 * ((qh0 >> 12) & 7) + 1) as f32;
            let del0 = if (qh0 & 0x8000) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
            let v0a = vreinterpretq_s8_u64(vcombine_u64(
                vcreate_u64(*gp.add((*qs0.add(qoff) as usize) | (((qh0 & 7) as usize) << 8))),
                vcreate_u64(*gp.add((*qs0.add(qoff + 1) as usize) | ((((qh0 >> 3) & 7) as usize) << 8))),
            ));
            let v0b = vreinterpretq_s8_u64(vcombine_u64(
                vcreate_u64(*gp.add((*qs0.add(qoff + 2) as usize) | ((((qh0 >> 6) & 7) as usize) << 8))),
                vcreate_u64(*gp.add((*qs0.add(qoff + 3) as usize) | ((((qh0 >> 9) & 7) as usize) << 8))),
            ));
            bs0 += dl0 * (vaddvq_s32(vdotq_s32_sdot(vdotq_s32_sdot(zero, v0a, x0), v0b, x1)) as f32 + del0 * bsum);

            let qh1 = u16::from_le_bytes([*qhp1.add(ib * 2), *qhp1.add(ib * 2 + 1)]);
            let dl1 = (2 * ((qh1 >> 12) & 7) + 1) as f32;
            let del1 = if (qh1 & 0x8000) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
            let v1a = vreinterpretq_s8_u64(vcombine_u64(
                vcreate_u64(*gp.add((*qs1.add(qoff) as usize) | (((qh1 & 7) as usize) << 8))),
                vcreate_u64(*gp.add((*qs1.add(qoff + 1) as usize) | ((((qh1 >> 3) & 7) as usize) << 8))),
            ));
            let v1b = vreinterpretq_s8_u64(vcombine_u64(
                vcreate_u64(*gp.add((*qs1.add(qoff + 2) as usize) | ((((qh1 >> 6) & 7) as usize) << 8))),
                vcreate_u64(*gp.add((*qs1.add(qoff + 3) as usize) | ((((qh1 >> 9) & 7) as usize) << 8))),
            ));
            bs1 += dl1 * (vaddvq_s32(vdotq_s32_sdot(vdotq_s32_sdot(zero, v1a, x0), v1b, x1)) as f32 + del1 * bsum);
        }
        sum0 += d0 * xb.d * bs0;
        sum1 += d1 * xb.d * bs1;
    }
    (sum0, sum1)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn vec_dot_q5_0_q8_0_sdot(w: &[u8], x: &[BlockQ8_0]) -> f32 {
    static BITMASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let nb = x.len();
    let wp = w.as_ptr();
    let xp = x.as_ptr();
    let bmask = vld1q_u8(BITMASK.as_ptr());
    let mask_lo = vdupq_n_u8(0x0F);
    let bit16 = vdupq_n_u8(0x10);
    let sub16 = vdupq_n_s8(16);
    let zero = vdupq_n_s32(0);

    let mut sumf = 0.0f32;
    for i in 0..nb {
        let b = wp.add(i * 22);
        let xb = &*xp.add(i);
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*b, *b.add(1)])) * xb.d;
        let qh0 = *b.add(2);
        let qh1 = *b.add(3);
        let qh2 = *b.add(4);
        let qh3 = *b.add(5);
        let q = vld1q_u8(b.add(6));

        let hb_lo = vandq_u8(vtstq_u8(vcombine_u8(vdup_n_u8(qh0), vdup_n_u8(qh1)), bmask), bit16);
        let hb_hi = vandq_u8(vtstq_u8(vcombine_u8(vdup_n_u8(qh2), vdup_n_u8(qh3)), bmask), bit16);

        let w_lo = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q, mask_lo), hb_lo)), sub16);
        let w_hi = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q, 4), hb_hi)), sub16);

        let x_lo = vld1q_s8(xb.qs.as_ptr());
        let x_hi = vld1q_s8(xb.qs.as_ptr().add(16));

        let acc = vdotq_s32_sdot(vdotq_s32_sdot(zero, w_lo, x_lo), w_hi, x_hi);
        sumf += d * (vaddvq_s32(acc) as f32);
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn vec_dot_q5_0_q8_0_2rows_sdot(w0: &[u8], w1: &[u8], x: &[BlockQ8_0]) -> (f32, f32) {
    static BITMASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let nb = x.len();
    let wp0 = w0.as_ptr();
    let wp1 = w1.as_ptr();
    let xp = x.as_ptr();
    let bmask = vld1q_u8(BITMASK.as_ptr());
    let mask_lo = vdupq_n_u8(0x0F);
    let bit16 = vdupq_n_u8(0x10);
    let sub16 = vdupq_n_s8(16);
    let zero = vdupq_n_s32(0);

    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    for i in 0..nb {
        let b0 = wp0.add(i * 22);
        let b1 = wp1.add(i * 22);
        let xb = &*xp.add(i);

        let d0 = crate::quant::f16_to_f32(u16::from_le_bytes([*b0, *b0.add(1)])) * xb.d;
        let d1 = crate::quant::f16_to_f32(u16::from_le_bytes([*b1, *b1.add(1)])) * xb.d;

        let x_lo = vld1q_s8(xb.qs.as_ptr());
        let x_hi = vld1q_s8(xb.qs.as_ptr().add(16));

        let q0 = vld1q_u8(b0.add(6));
        let hb0_lo = vandq_u8(vtstq_u8(vcombine_u8(vdup_n_u8(*b0.add(2)), vdup_n_u8(*b0.add(3))), bmask), bit16);
        let hb0_hi = vandq_u8(vtstq_u8(vcombine_u8(vdup_n_u8(*b0.add(4)), vdup_n_u8(*b0.add(5))), bmask), bit16);
        let w0_lo = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q0, mask_lo), hb0_lo)), sub16);
        let w0_hi = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q0, 4), hb0_hi)), sub16);

        let q1 = vld1q_u8(b1.add(6));
        let hb1_lo = vandq_u8(vtstq_u8(vcombine_u8(vdup_n_u8(*b1.add(2)), vdup_n_u8(*b1.add(3))), bmask), bit16);
        let hb1_hi = vandq_u8(vtstq_u8(vcombine_u8(vdup_n_u8(*b1.add(4)), vdup_n_u8(*b1.add(5))), bmask), bit16);
        let w1_lo = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q1, mask_lo), hb1_lo)), sub16);
        let w1_hi = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q1, 4), hb1_hi)), sub16);

        let acc0 = vdotq_s32_sdot(vdotq_s32_sdot(zero, w0_lo, x_lo), w0_hi, x_hi);
        let acc1 = vdotq_s32_sdot(vdotq_s32_sdot(zero, w1_lo, x_lo), w1_hi, x_hi);

        sum0 += d0 * (vaddvq_s32(acc0) as f32);
        sum1 += d1 * (vaddvq_s32(acc1) as f32);
    }
    (sum0, sum1)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn vec_dot_q4_0_q8_0_2rows_sdot(w0: &[u8], w1: &[u8], x: &[BlockQ8_0]) -> (f32, f32) {
    let nb = x.len();
    let wp0 = w0.as_ptr();
    let wp1 = w1.as_ptr();
    let xp = x.as_ptr();
    let mask_lo = vdupq_n_u8(0x0F);
    let sub8 = vdupq_n_s8(8);
    let zero = vdupq_n_s32(0);

    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    for i in 0..nb {
        let b0 = wp0.add(i * 18);
        let b1 = wp1.add(i * 18);
        let xb = &*xp.add(i);

        let d0 = crate::quant::f16_to_f32(u16::from_le_bytes([*b0, *b0.add(1)])) * xb.d;
        let d1 = crate::quant::f16_to_f32(u16::from_le_bytes([*b1, *b1.add(1)])) * xb.d;

        let x_lo = vld1q_s8(xb.qs.as_ptr());
        let x_hi = vld1q_s8(xb.qs.as_ptr().add(16));

        let q0 = vld1q_u8(b0.add(2));
        let q1 = vld1q_u8(b1.add(2));

        let q0_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q0, mask_lo)), sub8);
        let q0_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), sub8);
        let q1_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q1, mask_lo)), sub8);
        let q1_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), sub8);

        let acc0 = vdotq_s32_sdot(vdotq_s32_sdot(zero, q0_lo, x_lo), q0_hi, x_hi);
        let acc1 = vdotq_s32_sdot(vdotq_s32_sdot(zero, q1_lo, x_lo), q1_hi, x_hi);

        sum0 += d0 * (vaddvq_s32(acc0) as f32);
        sum1 += d1 * (vaddvq_s32(acc1) as f32);
    }
    (sum0, sum1)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn vec_dot_q8_0_q8_0_2rows_sdot(w0: &[u8], w1: &[u8], x: &[BlockQ8_0]) -> (f32, f32) {
    let nb = x.len();
    let wp0 = w0.as_ptr();
    let wp1 = w1.as_ptr();
    let xp = x.as_ptr();
    let zero = vdupq_n_s32(0);

    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    for i in 0..nb {
        let b0 = wp0.add(i * 34);
        let b1 = wp1.add(i * 34);
        let xb = &*xp.add(i);

        let d0 = crate::quant::f16_to_f32(u16::from_le_bytes([*b0, *b0.add(1)])) * xb.d;
        let d1 = crate::quant::f16_to_f32(u16::from_le_bytes([*b1, *b1.add(1)])) * xb.d;

        let x_lo = vld1q_s8(xb.qs.as_ptr());
        let x_hi = vld1q_s8(xb.qs.as_ptr().add(16));

        let w0_lo = vld1q_s8(b0.add(2).cast::<i8>());
        let w0_hi = vld1q_s8(b0.add(18).cast::<i8>());
        let w1_lo = vld1q_s8(b1.add(2).cast::<i8>());
        let w1_hi = vld1q_s8(b1.add(18).cast::<i8>());

        let acc0 = vdotq_s32_sdot(vdotq_s32_sdot(zero, w0_lo, x_lo), w0_hi, x_hi);
        let acc1 = vdotq_s32_sdot(vdotq_s32_sdot(zero, w1_lo, x_lo), w1_hi, x_hi);

        sum0 += d0 * (vaddvq_s32(acc0) as f32);
        sum1 += d1 * (vaddvq_s32(acc1) as f32);
    }
    (sum0, sum1)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn vec_dot_q4_k_q8_k_2rows_sdot(w0: &[u8], w1: &[u8], x: &[BlockQ8K]) -> (f32, f32) {
    let nb = x.len();
    let wp0 = w0.as_ptr();
    let wp1 = w1.as_ptr();
    let xp = x.as_ptr();
    let mask_lo = vdupq_n_u8(0x0F);
    let zero = vdupq_n_s32(0);

    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    for i in 0..nb {
        let b0 = wp0.add(i * 144);
        let b1 = wp1.add(i * 144);
        let xb = &*xp.add(i);

        let d0 = crate::quant::f16_to_f32(u16::from_le_bytes([*b0, *b0.add(1)]));
        let dm0 = crate::quant::f16_to_f32(u16::from_le_bytes([*b0.add(2), *b0.add(3)]));
        let d1 = crate::quant::f16_to_f32(u16::from_le_bytes([*b1, *b1.add(1)]));
        let dm1 = crate::quant::f16_to_f32(u16::from_le_bytes([*b1.add(2), *b1.add(3)]));

        let sc_r0 = std::slice::from_raw_parts(b0.add(4), 12);
        let sc_r1 = std::slice::from_raw_parts(b1.add(4), 12);
        let qs0 = b0.add(16);
        let qs1 = b1.add(16);
        let xqs = xb.qs.as_ptr();

        let mut sm0 = 0i32;
        let mut sq0 = 0i32;
        let mut sm1 = 0i32;
        let mut sq1 = 0i32;

        for c in 0..4 {
            let bsum_a = xb.bsums[c * 4] as i32 + xb.bsums[c * 4 + 1] as i32;
            let bsum_b = xb.bsums[c * 4 + 2] as i32 + xb.bsums[c * 4 + 3] as i32;

            let (s0a, m0a) = get_scale_min_k4(c * 2, sc_r0);
            let (s0b, m0b) = get_scale_min_k4(c * 2 + 1, sc_r0);
            let (s1a, m1a) = get_scale_min_k4(c * 2, sc_r1);
            let (s1b, m1b) = get_scale_min_k4(c * 2 + 1, sc_r1);

            sm0 += (m0a as i32) * bsum_a + (m0b as i32) * bsum_b;
            sm1 += (m1a as i32) * bsum_a + (m1b as i32) * bsum_b;

            // Load activation vectors ONCE for both rows!
            let x_ptr = xqs.add(c * 64);
            let x0 = vld1q_s8(x_ptr);
            let x1 = vld1q_s8(x_ptr.add(16));
            let x2 = vld1q_s8(x_ptr.add(32));
            let x3 = vld1q_s8(x_ptr.add(48));

            let p0 = qs0.add(c * 32);
            let r0_q0 = vld1q_u8(p0);
            let r0_q1 = vld1q_u8(p0.add(16));
            let a0 = vdotq_s32_sdot(
                vdotq_s32_sdot(zero, vreinterpretq_s8_u8(vandq_u8(r0_q0, mask_lo)), x0),
                vreinterpretq_s8_u8(vandq_u8(r0_q1, mask_lo)),
                x1,
            );
            let b0_acc = vdotq_s32_sdot(
                vdotq_s32_sdot(zero, vreinterpretq_s8_u8(vshrq_n_u8(r0_q0, 4)), x2),
                vreinterpretq_s8_u8(vshrq_n_u8(r0_q1, 4)),
                x3,
            );
            sq0 += (s0a as i32) * vaddvq_s32(a0) + (s0b as i32) * vaddvq_s32(b0_acc);

            let p1 = qs1.add(c * 32);
            let r1_q0 = vld1q_u8(p1);
            let r1_q1 = vld1q_u8(p1.add(16));
            let a1 = vdotq_s32_sdot(
                vdotq_s32_sdot(zero, vreinterpretq_s8_u8(vandq_u8(r1_q0, mask_lo)), x0),
                vreinterpretq_s8_u8(vandq_u8(r1_q1, mask_lo)),
                x1,
            );
            let b1_acc = vdotq_s32_sdot(
                vdotq_s32_sdot(zero, vreinterpretq_s8_u8(vshrq_n_u8(r1_q0, 4)), x2),
                vreinterpretq_s8_u8(vshrq_n_u8(r1_q1, 4)),
                x3,
            );
            sq1 += (s1a as i32) * vaddvq_s32(a1) + (s1b as i32) * vaddvq_s32(b1_acc);
        }

        sum0 += d0 * xb.d * (sq0 as f32) - dm0 * xb.d * (sm0 as f32);
        sum1 += d1 * xb.d * (sq1 as f32) - dm1 * xb.d * (sm1 as f32);
    }
    (sum0, sum1)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn vec_dot_q6_k_q8_k_2rows_sdot(w0: &[u8], w1: &[u8], x: &[BlockQ8K]) -> (f32, f32) {
    let nb = x.len();
    let wp0 = w0.as_ptr();
    let wp1 = w1.as_ptr();
    let xp = x.as_ptr();
    let mask_lo = vdupq_n_u8(0x0F);
    let mask_2b = vdupq_n_u8(0x03);
    let sub32 = vdupq_n_s8(32);
    let zero = vdupq_n_s32(0);

    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    for i in 0..nb {
        let b0 = wp0.add(i * 210);
        let b1 = wp1.add(i * 210);
        let xb = &*xp.add(i);
        let d0 = crate::quant::f16_to_f32(u16::from_le_bytes([*b0.add(208), *b0.add(209)]));
        let d1 = crate::quant::f16_to_f32(u16::from_le_bytes([*b1.add(208), *b1.add(209)]));
        let xqs = xb.qs.as_ptr();

        let mut bs0 = 0i32;
        let mut bs1 = 0i32;
        for half in 0..2 {
            let xq = xqs.add(half * 128);
            let ql_a = b0.add(half * 64);
            let qh_a = b0.add(128 + half * 32);
            let sc_a = b0.add(192 + half * 8).cast::<i8>();
            let ql_b = b1.add(half * 64);
            let qh_b = b1.add(128 + half * 32);
            let sc_b = b1.add(192 + half * 8).cast::<i8>();

            for seg in 0..2 {
                let off = seg * 16;
                let x1 = vld1q_s8(xq.add(off));
                let x2 = vld1q_s8(xq.add(off + 32));
                let x3 = vld1q_s8(xq.add(off + 64));
                let x4 = vld1q_s8(xq.add(off + 96));

                // Row 0
                let ql0 = vld1q_u8(ql_a.add(off));
                let ql1 = vld1q_u8(ql_a.add(off + 32));
                let qhv = vld1q_u8(qh_a.add(off));
                let q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, mask_lo), vshlq_n_u8(vandq_u8(qhv, mask_2b), 4))), sub32);
                let q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, mask_lo), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), mask_2b), 4))), sub32);
                let q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), mask_2b), 4))), sub32);
                let q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 6), mask_2b), 4))), sub32);
                bs0 += (*sc_a.add(seg) as i32) * vaddvq_s32(vdotq_s32_sdot(zero, q1, x1))
                    + (*sc_a.add(seg + 2) as i32) * vaddvq_s32(vdotq_s32_sdot(zero, q2, x2))
                    + (*sc_a.add(seg + 4) as i32) * vaddvq_s32(vdotq_s32_sdot(zero, q3, x3))
                    + (*sc_a.add(seg + 6) as i32) * vaddvq_s32(vdotq_s32_sdot(zero, q4, x4));

                // Row 1
                let ql0 = vld1q_u8(ql_b.add(off));
                let ql1 = vld1q_u8(ql_b.add(off + 32));
                let qhv = vld1q_u8(qh_b.add(off));
                let q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, mask_lo), vshlq_n_u8(vandq_u8(qhv, mask_2b), 4))), sub32);
                let q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, mask_lo), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), mask_2b), 4))), sub32);
                let q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), mask_2b), 4))), sub32);
                let q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 6), mask_2b), 4))), sub32);
                bs1 += (*sc_b.add(seg) as i32) * vaddvq_s32(vdotq_s32_sdot(zero, q1, x1))
                    + (*sc_b.add(seg + 2) as i32) * vaddvq_s32(vdotq_s32_sdot(zero, q2, x2))
                    + (*sc_b.add(seg + 4) as i32) * vaddvq_s32(vdotq_s32_sdot(zero, q3, x3))
                    + (*sc_b.add(seg + 6) as i32) * vaddvq_s32(vdotq_s32_sdot(zero, q4, x4));
            }
        }
        sum0 += d0 * xb.d * (bs0 as f32);
        sum1 += d1 * xb.d * (bs1 as f32);
    }
    (sum0, sum1)
}

// ============================================================================
// x86_64 AVX2 + FMA Kernels
// ============================================================================

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(ap.add(i + 8)),
            _mm256_loadu_ps(bp.add(i + 8)),
            acc1,
        );
        i += 16;
    }
    while i + 8 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
        i += 8;
    }
    let acc = _mm256_add_ps(acc0, acc1);
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    let mut sum = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
    while i < n {
        sum += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_q4_0_q8_0_avx2(w: &[u8], x: &[BlockQ8_0]) -> f32 {
    let mask_lo = _mm256_set1_epi8(0x0F);
    let sub8 = _mm256_set1_epi8(8);
    let ones16 = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();

    for (i, xb) in x.iter().enumerate() {
        let blk = w.as_ptr().add(i * 18);
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)])) * xb.d;
        let q128 = _mm_loadu_si128(blk.add(2).cast::<__m128i>());
        let q_lo = _mm_and_si128(q128, _mm_set1_epi8(0x0F));
        let q_hi = _mm_and_si128(_mm_srli_epi16(q128, 4), _mm_set1_epi8(0x0F));
        let q256 = _mm256_sub_epi8(_mm256_set_m128i(q_hi, q_lo), sub8);
        let _ = mask_lo;
        let x256 = _mm256_loadu_si256(xb.qs.as_ptr().cast::<__m256i>());
        // Signed * signed via sign(q) trick: abs(q) * sign(x, q)
        let aq = _mm256_sign_epi8(q256, q256);
        let sx = _mm256_sign_epi8(x256, q256);
        let prod16 = _mm256_maddubs_epi16(aq, sx);
        let prod32 = _mm256_madd_epi16(prod16, ones16);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(prod32), acc);
    }

    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let s128 = _mm_add_ps(lo, hi);
    let s64 = _mm_add_ps(s128, _mm_movehdup_ps(s128));
    let s32 = _mm_add_ss(s64, _mm_movehl_ps(s64, s64));
    _mm_cvtss_f32(s32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_q8_0_q8_0_avx2(w: &[u8], x: &[BlockQ8_0]) -> f32 {
    let ones16 = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();

    for (i, xb) in x.iter().enumerate() {
        let blk = w.as_ptr().add(i * 34);
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)])) * xb.d;
        let w256 = _mm256_loadu_si256(blk.add(2).cast::<__m256i>());
        let x256 = _mm256_loadu_si256(xb.qs.as_ptr().cast::<__m256i>());
        let aw = _mm256_sign_epi8(w256, w256);
        let sx = _mm256_sign_epi8(x256, w256);
        let prod16 = _mm256_maddubs_epi16(aw, sx);
        let prod32 = _mm256_madd_epi16(prod16, ones16);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(prod32), acc);
    }

    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let s128 = _mm_add_ps(lo, hi);
    let s64 = _mm_add_ps(s128, _mm_movehdup_ps(s128));
    let s32 = _mm_add_ss(s64, _mm_movehl_ps(s64, s64));
    _mm_cvtss_f32(s32)
}

// ============================================================================
// x86_64 Zen 4 AVX-512 + AVX-512 VNNI + F16C Kernels (Omarchy)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_f32_avx512(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(i)), _mm512_loadu_ps(bp.add(i)), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(i + 16)), _mm512_loadu_ps(bp.add(i + 16)), acc1);
        i += 32;
    }
    while i + 16 <= n {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(i)), _mm512_loadu_ps(bp.add(i)), acc0);
        i += 16;
    }
    let mut sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    while i < n {
        sum += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,f16c")]
unsafe fn dot_f16_f32_avx512(a_f16: &[u16], b: &[f32]) -> f32 {
    let n = b.len();
    let ap = a_f16.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        let a0 = _mm512_cvtph_ps(_mm256_loadu_si256(ap.add(i).cast::<__m256i>()));
        let a1 = _mm512_cvtph_ps(_mm256_loadu_si256(ap.add(i + 16).cast::<__m256i>()));
        acc0 = _mm512_fmadd_ps(a0, _mm512_loadu_ps(bp.add(i)), acc0);
        acc1 = _mm512_fmadd_ps(a1, _mm512_loadu_ps(bp.add(i + 16)), acc1);
        i += 32;
    }
    while i + 16 <= n {
        let a0 = _mm512_cvtph_ps(_mm256_loadu_si256(ap.add(i).cast::<__m256i>()));
        acc0 = _mm512_fmadd_ps(a0, _mm512_loadu_ps(bp.add(i)), acc0);
        i += 16;
    }
    let mut sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    while i < n {
        sum += crate::quant::f16_to_f32(*ap.add(i)) * *bp.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,f16c")]
unsafe fn axpy_f16_avx512(dst: &mut [f32], src_f16: &[u16], weight: f32) {
    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let sp = src_f16.as_ptr();
    let vw = _mm512_set1_ps(weight);
    let mut i = 0usize;
    while i + 16 <= n {
        let sv = _mm512_cvtph_ps(_mm256_loadu_si256(sp.add(i).cast::<__m256i>()));
        let dv = _mm512_loadu_ps(dp.add(i));
        _mm512_storeu_ps(dp.add(i), _mm512_fmadd_ps(sv, vw, dv));
        i += 16;
    }
    while i < n {
        *dp.add(i) += weight * crate::quant::f16_to_f32(*sp.add(i));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn vec_dot_bf16_avx512(w_bytes: &[u8], x: &[f32]) -> f32 {
    let n = x.len();
    let wp = w_bytes.as_ptr();
    let xp = x.as_ptr();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        let w0 = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(wp.add(i * 2).cast::<__m256i>())),
            16,
        ));
        let w1 = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(wp.add((i + 16) * 2).cast::<__m256i>())),
            16,
        ));
        acc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xp.add(i)), acc0);
        acc1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp.add(i + 16)), acc1);
        i += 32;
    }
    while i + 16 <= n {
        let w0 = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(wp.add(i * 2).cast::<__m256i>())),
            16,
        ));
        acc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xp.add(i)), acc0);
        i += 16;
    }
    let mut sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    while i < n {
        let bits = u16::from_le_bytes([*wp.add(i * 2), *wp.add(i * 2 + 1)]);
        sum += bf16_to_f32(bits) * *xp.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn vec_dot_bf16_2rows_avx512(w0_bytes: &[u8], w1_bytes: &[u8], x: &[f32]) -> (f32, f32) {
    let n = x.len();
    let wp0 = w0_bytes.as_ptr();
    let wp1 = w1_bytes.as_ptr();
    let xp = x.as_ptr();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let xv = _mm512_loadu_ps(xp.add(i));
        let v0 = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(wp0.add(i * 2).cast::<__m256i>())),
            16,
        ));
        let v1 = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(wp1.add(i * 2).cast::<__m256i>())),
            16,
        ));
        acc0 = _mm512_fmadd_ps(v0, xv, acc0);
        acc1 = _mm512_fmadd_ps(v1, xv, acc1);
        i += 16;
    }
    let mut s0 = _mm512_reduce_add_ps(acc0);
    let mut s1 = _mm512_reduce_add_ps(acc1);
    while i < n {
        let xv = *xp.add(i);
        s0 += bf16_to_f32(u16::from_le_bytes([*wp0.add(i * 2), *wp0.add(i * 2 + 1)])) * xv;
        s1 += bf16_to_f32(u16::from_le_bytes([*wp1.add(i * 2), *wp1.add(i * 2 + 1)])) * xv;
        i += 1;
    }
    (s0, s1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512vl,avx512vnni,avx2,fma")]
unsafe fn vec_dot_q8_0_q8_0_avx512vnni(w: &[u8], x: &[BlockQ8_0]) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let zero = _mm256_setzero_si256();
    for (i, xb) in x.iter().enumerate() {
        let blk = w.as_ptr().add(i * 34);
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)])) * xb.d;
        let w256 = _mm256_loadu_si256(blk.add(2).cast::<__m256i>());
        let x256 = _mm256_loadu_si256(xb.qs.as_ptr().cast::<__m256i>());
        let aw = _mm256_sign_epi8(w256, w256);
        let sx = _mm256_sign_epi8(x256, w256);
        let prod32 = _mm256_dpbusd_epi32(zero, aw, sx);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(prod32), acc);
    }
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let s128 = _mm_add_ps(lo, hi);
    let s64 = _mm_add_ps(s128, _mm_movehdup_ps(s128));
    let s32 = _mm_add_ss(s64, _mm_movehl_ps(s64, s64));
    _mm_cvtss_f32(s32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512vl,avx512vnni,avx2,fma")]
unsafe fn vec_dot_q8_0_q8_0_2rows_avx512vnni(
    w0: &[u8],
    w1: &[u8],
    x: &[BlockQ8_0],
) -> (f32, f32) {
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let zero = _mm256_setzero_si256();
    for (i, xb) in x.iter().enumerate() {
        let b0 = w0.as_ptr().add(i * 34);
        let b1 = w1.as_ptr().add(i * 34);
        let d0 = crate::quant::f16_to_f32(u16::from_le_bytes([*b0, *b0.add(1)])) * xb.d;
        let d1 = crate::quant::f16_to_f32(u16::from_le_bytes([*b1, *b1.add(1)])) * xb.d;
        let x256 = _mm256_loadu_si256(xb.qs.as_ptr().cast::<__m256i>());
        let vw0 = _mm256_loadu_si256(b0.add(2).cast::<__m256i>());
        let vw1 = _mm256_loadu_si256(b1.add(2).cast::<__m256i>());
        let p0 = _mm256_dpbusd_epi32(zero, _mm256_sign_epi8(vw0, vw0), _mm256_sign_epi8(x256, vw0));
        let p1 = _mm256_dpbusd_epi32(zero, _mm256_sign_epi8(vw1, vw1), _mm256_sign_epi8(x256, vw1));
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(p0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(p1), acc1);
    }
    let hsum = |a: __m256| {
        let hi = _mm256_extractf128_ps(a, 1);
        let lo = _mm256_castps256_ps128(a);
        let s128 = _mm_add_ps(lo, hi);
        let s64 = _mm_add_ps(s128, _mm_movehdup_ps(s128));
        let s32 = _mm_add_ss(s64, _mm_movehl_ps(s64, s64));
        _mm_cvtss_f32(s32)
    };
    (hsum(acc0), hsum(acc1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_q4_k_q8_k_avx512vnni(w: &[u8], x: &[BlockQ8K]) -> f32 {
    let mask_lo = _mm256_set1_epi8(0x0F);
    let zero512 = _mm512_setzero_si512();
    let mut sumf = 0.0f32;

    for (i, xb) in x.iter().enumerate() {
        let blk = w.as_ptr().add(i * 144);
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let dmin = crate::quant::f16_to_f32(u16::from_le_bytes([*blk.add(2), *blk.add(3)]));
        let scales = std::slice::from_raw_parts(blk.add(4), 12);
        let qs = blk.add(16);
        let xqp = xb.qs.as_ptr();

        let mut acc_q = _mm512_setzero_si512();
        let mut sum_m = 0i32;

        for c in 0..4usize {
            let (sc1, m1) = get_scale_min_k4(c * 2, scales);
            let (sc2, m2) = get_scale_min_k4(c * 2 + 1, scales);
            sum_m += (m1 as i32) * (xb.bsums[c * 4] as i32 + xb.bsums[c * 4 + 1] as i32);
            sum_m += (m2 as i32) * (xb.bsums[c * 4 + 2] as i32 + xb.bsums[c * 4 + 3] as i32);

            let q256 = _mm256_loadu_si256(qs.add(c * 32).cast::<__m256i>());
            let q_lo = _mm256_and_si256(q256, mask_lo);
            let q_hi = _mm256_and_si256(_mm256_srli_epi16(q256, 4), mask_lo);
            let q512 = _mm512_inserti64x4(_mm512_castsi256_si512(q_lo), q_hi, 1);
            let x512 = _mm512_loadu_si512(xqp.add(c * 64).cast::<__m512i>());
            let prod = _mm512_dpbusd_epi32(zero512, q512, x512);
            let sc_vec = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set1_epi32(sc1 as i32)),
                _mm256_set1_epi32(sc2 as i32),
                1,
            );
            acc_q = _mm512_add_epi32(acc_q, _mm512_mullo_epi32(prod, sc_vec));
        }

        let sum_q = _mm512_reduce_add_epi32(acc_q);
        sumf += d * xb.d * (sum_q as f32) - dmin * xb.d * (sum_m as f32);
    }
    sumf
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_q4_k_q8_k_2rows_avx512vnni(
    w0: &[u8],
    w1: &[u8],
    x: &[BlockQ8K],
) -> (f32, f32) {
    let mask_lo = _mm256_set1_epi8(0x0F);
    let zero512 = _mm512_setzero_si512();
    let mut sumf0 = 0.0f32;
    let mut sumf1 = 0.0f32;

    for (i, xb) in x.iter().enumerate() {
        let blk0 = w0.as_ptr().add(i * 144);
        let blk1 = w1.as_ptr().add(i * 144);
        let d0 = crate::quant::f16_to_f32(u16::from_le_bytes([*blk0, *blk0.add(1)]));
        let dmin0 = crate::quant::f16_to_f32(u16::from_le_bytes([*blk0.add(2), *blk0.add(3)]));
        let d1 = crate::quant::f16_to_f32(u16::from_le_bytes([*blk1, *blk1.add(1)]));
        let dmin1 = crate::quant::f16_to_f32(u16::from_le_bytes([*blk1.add(2), *blk1.add(3)]));
        let sc_arr0 = std::slice::from_raw_parts(blk0.add(4), 12);
        let sc_arr1 = std::slice::from_raw_parts(blk1.add(4), 12);
        let qs0 = blk0.add(16);
        let qs1 = blk1.add(16);
        let xqp = xb.qs.as_ptr();

        let mut acc0 = _mm512_setzero_si512();
        let mut acc1 = _mm512_setzero_si512();
        let mut sum_m0 = 0i32;
        let mut sum_m1 = 0i32;

        for c in 0..4usize {
            let bsum_lo = xb.bsums[c * 4] as i32 + xb.bsums[c * 4 + 1] as i32;
            let bsum_hi = xb.bsums[c * 4 + 2] as i32 + xb.bsums[c * 4 + 3] as i32;

            let (sc0a, m0a) = get_scale_min_k4(c * 2, sc_arr0);
            let (sc0b, m0b) = get_scale_min_k4(c * 2 + 1, sc_arr0);
            sum_m0 += (m0a as i32) * bsum_lo + (m0b as i32) * bsum_hi;

            let (sc1a, m1a) = get_scale_min_k4(c * 2, sc_arr1);
            let (sc1b, m1b) = get_scale_min_k4(c * 2 + 1, sc_arr1);
            sum_m1 += (m1a as i32) * bsum_lo + (m1b as i32) * bsum_hi;

            let x512 = _mm512_loadu_si512(xqp.add(c * 64).cast::<__m512i>());

            let q0 = _mm256_loadu_si256(qs0.add(c * 32).cast::<__m256i>());
            let q0_512 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_and_si256(q0, mask_lo)),
                _mm256_and_si256(_mm256_srli_epi16(q0, 4), mask_lo),
                1,
            );
            let p0 = _mm512_dpbusd_epi32(zero512, q0_512, x512);
            let sv0 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set1_epi32(sc0a as i32)),
                _mm256_set1_epi32(sc0b as i32),
                1,
            );
            acc0 = _mm512_add_epi32(acc0, _mm512_mullo_epi32(p0, sv0));

            let q1 = _mm256_loadu_si256(qs1.add(c * 32).cast::<__m256i>());
            let q1_512 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_and_si256(q1, mask_lo)),
                _mm256_and_si256(_mm256_srli_epi16(q1, 4), mask_lo),
                1,
            );
            let p1 = _mm512_dpbusd_epi32(zero512, q1_512, x512);
            let sv1 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set1_epi32(sc1a as i32)),
                _mm256_set1_epi32(sc1b as i32),
                1,
            );
            acc1 = _mm512_add_epi32(acc1, _mm512_mullo_epi32(p1, sv1));
        }

        let sq0 = _mm512_reduce_add_epi32(acc0);
        let sq1 = _mm512_reduce_add_epi32(acc1);
        sumf0 += d0 * xb.d * (sq0 as f32) - dmin0 * xb.d * (sum_m0 as f32);
        sumf1 += d1 * xb.d * (sq1 as f32) - dmin1 * xb.d * (sum_m1 as f32);
    }
    (sumf0, sumf1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_q6_k_q8_k_avx512vnni(w: &[u8], x: &[BlockQ8K]) -> f32 {
    let m_lo = _mm256_set1_epi8(0x0F);
    let m_h = _mm256_set1_epi8(0x03);
    let zero = _mm256_setzero_si256();
    let mut sumf = 0.0f32;

    for (i, xb) in x.iter().enumerate() {
        let blk = w.as_ptr().add(i * 210);
        let ql_all = blk;
        let qh_all = blk.add(128);
        let sc_all = blk.add(192) as *const i8;
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk.add(208), *blk.add(209)]));
        let mut block_sum = 0i32;

        for half in 0..2usize {
            let ql = ql_all.add(half * 64);
            let qh = qh_all.add(half * 32);
            let sc = sc_all.add(half * 8);
            let xq = xb.qs.as_ptr().add(half * 128);
            let bs = &xb.bsums[half * 8..half * 8 + 8];

            let ql0 = _mm256_loadu_si256(ql.cast::<__m256i>());
            let ql1 = _mm256_loadu_si256(ql.add(32).cast::<__m256i>());
            let qhv = _mm256_loadu_si256(qh.cast::<__m256i>());

            let q1 = _mm256_or_si256(
                _mm256_and_si256(ql0, m_lo),
                _mm256_slli_epi16(_mm256_and_si256(qhv, m_h), 4),
            );
            let q2 = _mm256_or_si256(
                _mm256_and_si256(ql1, m_lo),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m_h), 4),
            );
            let q3 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(ql0, 4), m_lo),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m_h), 4),
            );
            let q4 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(ql1, 4), m_lo),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m_h), 4),
            );

            let p1 = _mm256_dpbusd_epi32(zero, q1, _mm256_loadu_si256(xq.cast::<__m256i>()));
            let p2 = _mm256_dpbusd_epi32(zero, q2, _mm256_loadu_si256(xq.add(32).cast::<__m256i>()));
            let p3 = _mm256_dpbusd_epi32(zero, q3, _mm256_loadu_si256(xq.add(64).cast::<__m256i>()));
            let p4 = _mm256_dpbusd_epi32(zero, q4, _mm256_loadu_si256(xq.add(96).cast::<__m256i>()));

            let mut a1 = [0i32; 8];
            let mut a2 = [0i32; 8];
            let mut a3 = [0i32; 8];
            let mut a4 = [0i32; 8];
            _mm256_storeu_si256(a1.as_mut_ptr().cast::<__m256i>(), p1);
            _mm256_storeu_si256(a2.as_mut_ptr().cast::<__m256i>(), p2);
            _mm256_storeu_si256(a3.as_mut_ptr().cast::<__m256i>(), p3);
            _mm256_storeu_si256(a4.as_mut_ptr().cast::<__m256i>(), p4);

            let s1_0 = (a1[0] + a1[1] + a1[2] + a1[3]) - 32 * (bs[0] as i32);
            let s1_1 = (a1[4] + a1[5] + a1[6] + a1[7]) - 32 * (bs[1] as i32);
            let s2_0 = (a2[0] + a2[1] + a2[2] + a2[3]) - 32 * (bs[2] as i32);
            let s2_1 = (a2[4] + a2[5] + a2[6] + a2[7]) - 32 * (bs[3] as i32);
            let s3_0 = (a3[0] + a3[1] + a3[2] + a3[3]) - 32 * (bs[4] as i32);
            let s3_1 = (a3[4] + a3[5] + a3[6] + a3[7]) - 32 * (bs[5] as i32);
            let s4_0 = (a4[0] + a4[1] + a4[2] + a4[3]) - 32 * (bs[6] as i32);
            let s4_1 = (a4[4] + a4[5] + a4[6] + a4[7]) - 32 * (bs[7] as i32);

            block_sum += (*sc.add(0) as i32) * s1_0
                + (*sc.add(1) as i32) * s1_1
                + (*sc.add(2) as i32) * s2_0
                + (*sc.add(3) as i32) * s2_1
                + (*sc.add(4) as i32) * s3_0
                + (*sc.add(5) as i32) * s3_1
                + (*sc.add(6) as i32) * s4_0
                + (*sc.add(7) as i32) * s4_1;
        }
        sumf += d * xb.d * (block_sum as f32);
    }
    sumf
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_q6_k_q8_k_2rows_avx512vnni(
    w0: &[u8],
    w1: &[u8],
    x: &[BlockQ8K],
) -> (f32, f32) {
    let m_lo = _mm256_set1_epi8(0x0F);
    let m_h = _mm256_set1_epi8(0x03);
    let zero = _mm256_setzero_si256();
    let mut sumf0 = 0.0f32;
    let mut sumf1 = 0.0f32;

    #[inline(always)]
    unsafe fn hsum_lo_hi(v: __m256i) -> (i32, i32) {
        let lo128 = _mm256_castsi256_si128(v);
        let hi128 = _mm256_extracti128_si256(v, 1);
        let lo2 = _mm_add_epi32(lo128, _mm_srli_si128(lo128, 8));
        let lo1 = _mm_add_epi32(lo2, _mm_srli_si128(lo2, 4));
        let hi2 = _mm_add_epi32(hi128, _mm_srli_si128(hi128, 8));
        let hi1 = _mm_add_epi32(hi2, _mm_srli_si128(hi2, 4));
        (_mm_cvtsi128_si32(lo1), _mm_cvtsi128_si32(hi1))
    }

    let nb = x.len();
    for (i, xb) in x.iter().enumerate() {
        let blk0 = w0.as_ptr().add(i * 210);
        let blk1 = w1.as_ptr().add(i * 210);
        if i + 2 < nb {
            _mm_prefetch(w0.as_ptr().add((i + 2) * 210).cast::<i8>(), _MM_HINT_T0);
            _mm_prefetch(w1.as_ptr().add((i + 2) * 210).cast::<i8>(), _MM_HINT_T0);
        }
        let d0 = crate::quant::f16_to_f32(u16::from_le_bytes([*blk0.add(208), *blk0.add(209)]));
        let d1 = crate::quant::f16_to_f32(u16::from_le_bytes([*blk1.add(208), *blk1.add(209)]));
        let mut bsum0 = 0i32;
        let mut bsum1 = 0i32;

        for half in 0..2usize {
            let xq = xb.qs.as_ptr().add(half * 128);
            let xv0 = _mm256_loadu_si256(xq.cast::<__m256i>());
            let xv1 = _mm256_loadu_si256(xq.add(32).cast::<__m256i>());
            let xv2 = _mm256_loadu_si256(xq.add(64).cast::<__m256i>());
            let xv3 = _mm256_loadu_si256(xq.add(96).cast::<__m256i>());
            let bs = &xb.bsums[half * 8..half * 8 + 8];

            for (blk, bsum) in [(blk0, &mut bsum0), (blk1, &mut bsum1)] {
                let ql = blk.add(half * 64);
                let qh = blk.add(128 + half * 32);
                let sc = blk.add(192 + half * 8) as *const i8;
                let ql0 = _mm256_loadu_si256(ql.cast::<__m256i>());
                let ql1 = _mm256_loadu_si256(ql.add(32).cast::<__m256i>());
                let qhv = _mm256_loadu_si256(qh.cast::<__m256i>());

                let q1 = _mm256_or_si256(_mm256_and_si256(ql0, m_lo), _mm256_slli_epi16(_mm256_and_si256(qhv, m_h), 4));
                let q2 = _mm256_or_si256(_mm256_and_si256(ql1, m_lo), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m_h), 4));
                let q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m_lo), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m_h), 4));
                let q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m_lo), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m_h), 4));

                let (s1a, s1b) = hsum_lo_hi(_mm256_dpbusd_epi32(zero, q1, xv0));
                let (s2a, s2b) = hsum_lo_hi(_mm256_dpbusd_epi32(zero, q2, xv1));
                let (s3a, s3b) = hsum_lo_hi(_mm256_dpbusd_epi32(zero, q3, xv2));
                let (s4a, s4b) = hsum_lo_hi(_mm256_dpbusd_epi32(zero, q4, xv3));

                *bsum += (*sc.add(0) as i32) * (s1a - 32 * bs[0] as i32)
                    + (*sc.add(1) as i32) * (s1b - 32 * bs[1] as i32)
                    + (*sc.add(2) as i32) * (s2a - 32 * bs[2] as i32)
                    + (*sc.add(3) as i32) * (s2b - 32 * bs[3] as i32)
                    + (*sc.add(4) as i32) * (s3a - 32 * bs[4] as i32)
                    + (*sc.add(5) as i32) * (s3b - 32 * bs[5] as i32)
                    + (*sc.add(6) as i32) * (s4a - 32 * bs[6] as i32)
                    + (*sc.add(7) as i32) * (s4b - 32 * bs[7] as i32);
            }
        }
        sumf0 += d0 * xb.d * (bsum0 as f32);
        sumf1 += d1 * xb.d * (bsum1 as f32);
    }
    (sumf0, sumf1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_q4_k_q8_k_4rows_avx512vnni(
    w0: &[u8],
    w1: &[u8],
    w2: &[u8],
    w3: &[u8],
    x: &[BlockQ8K],
) -> [f32; 4] {
    let mask_lo = _mm256_set1_epi8(0x0F);
    let zero512 = _mm512_setzero_si512();
    let mut sumf = [0.0f32; 4];
    let nb = x.len();
    let ws = [w0.as_ptr(), w1.as_ptr(), w2.as_ptr(), w3.as_ptr()];

    for (i, xb) in x.iter().enumerate() {
        let off_b = i * 144;
        if i + 2 < nb {
            let pf = (i + 2) * 144;
            _mm_prefetch(ws[0].add(pf).cast::<i8>(), _MM_HINT_T0);
            _mm_prefetch(ws[1].add(pf).cast::<i8>(), _MM_HINT_T0);
            _mm_prefetch(ws[2].add(pf).cast::<i8>(), _MM_HINT_T0);
            _mm_prefetch(ws[3].add(pf).cast::<i8>(), _MM_HINT_T0);
        }
        let blks = [ws[0].add(off_b), ws[1].add(off_b), ws[2].add(off_b), ws[3].add(off_b)];
        let mut acc = [zero512; 4];
        let mut sm = [0i32; 4];
        let xqp = xb.qs.as_ptr();

        for c in 0..4usize {
            let bsum_lo = xb.bsums[c * 4] as i32 + xb.bsums[c * 4 + 1] as i32;
            let bsum_hi = xb.bsums[c * 4 + 2] as i32 + xb.bsums[c * 4 + 3] as i32;
            let x512 = _mm512_loadu_si512(xqp.add(c * 64).cast::<__m512i>());

            for r in 0..4usize {
                let sc_arr = std::slice::from_raw_parts(blks[r].add(4), 12);
                let (sca, ma) = get_scale_min_k4(c * 2, sc_arr);
                let (scb, mb) = get_scale_min_k4(c * 2 + 1, sc_arr);
                sm[r] += (ma as i32) * bsum_lo + (mb as i32) * bsum_hi;
                let q = _mm256_loadu_si256(blks[r].add(16 + c * 32).cast::<__m256i>());
                let q512 = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_and_si256(q, mask_lo)),
                    _mm256_and_si256(_mm256_srli_epi16(q, 4), mask_lo),
                    1,
                );
                let p = _mm512_dpbusd_epi32(zero512, q512, x512);
                let sv = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_set1_epi32(sca as i32)),
                    _mm256_set1_epi32(scb as i32),
                    1,
                );
                acc[r] = _mm512_add_epi32(acc[r], _mm512_mullo_epi32(p, sv));
            }
        }

        for r in 0..4usize {
            let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blks[r], *blks[r].add(1)]));
            let dmin = crate::quant::f16_to_f32(u16::from_le_bytes([*blks[r].add(2), *blks[r].add(3)]));
            sumf[r] += d * xb.d * (_mm512_reduce_add_epi32(acc[r]) as f32) - dmin * xb.d * (sm[r] as f32);
        }
    }
    sumf
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512vl,avx512vnni,avx2,fma")]
unsafe fn vec_dot_q8_0_q8_0_4rows_avx512vnni(
    w0: &[u8],
    w1: &[u8],
    w2: &[u8],
    w3: &[u8],
    x: &[BlockQ8_0],
) -> [f32; 4] {
    let zero = _mm256_setzero_si256();
    let mut acc = [_mm256_setzero_ps(); 4];
    let ws = [w0.as_ptr(), w1.as_ptr(), w2.as_ptr(), w3.as_ptr()];
    for (i, xb) in x.iter().enumerate() {
        let off = i * 34;
        let x256 = _mm256_loadu_si256(xb.qs.as_ptr().cast::<__m256i>());
        for r in 0..4usize {
            let b = ws[r].add(off);
            let d = crate::quant::f16_to_f32(u16::from_le_bytes([*b, *b.add(1)])) * xb.d;
            let vw = _mm256_loadu_si256(b.add(2).cast::<__m256i>());
            let p = _mm256_dpbusd_epi32(zero, _mm256_sign_epi8(vw, vw), _mm256_sign_epi8(x256, vw));
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(p), acc[r]);
        }
    }
    let hsum = |a: __m256| {
        let hi = _mm256_extractf128_ps(a, 1);
        let lo = _mm256_castps256_ps128(a);
        let s128 = _mm_add_ps(lo, hi);
        let s64 = _mm_add_ps(s128, _mm_movehdup_ps(s128));
        let s32 = _mm_add_ss(s64, _mm_movehl_ps(s64, s64));
        _mm_cvtss_f32(s32)
    };
    [hsum(acc[0]), hsum(acc[1]), hsum(acc[2]), hsum(acc[3])]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn vec_dot_bf16_4rows_avx512(
    w0: &[u8],
    w1: &[u8],
    w2: &[u8],
    w3: &[u8],
    x: &[f32],
) -> [f32; 4] {
    let n = x.len();
    let ws = [w0.as_ptr(), w1.as_ptr(), w2.as_ptr(), w3.as_ptr()];
    let xp = x.as_ptr();
    let mut acc = [_mm512_setzero_ps(); 4];
    let mut i = 0usize;
    while i + 16 <= n {
        let xv = _mm512_loadu_ps(xp.add(i));
        for r in 0..4usize {
            let v = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(ws[r].add(i * 2).cast::<__m256i>())),
                16,
            ));
            acc[r] = _mm512_fmadd_ps(v, xv, acc[r]);
        }
        i += 16;
    }
    let mut s = [
        _mm512_reduce_add_ps(acc[0]),
        _mm512_reduce_add_ps(acc[1]),
        _mm512_reduce_add_ps(acc[2]),
        _mm512_reduce_add_ps(acc[3]),
    ];
    while i < n {
        let xv = *xp.add(i);
        for r in 0..4usize {
            s[r] += bf16_to_f32(u16::from_le_bytes([*ws[r].add(i * 2), *ws[r].add(i * 2 + 1)])) * xv;
        }
        i += 1;
    }
    s
}

/// Const-generic N-token AVX-512 VNNI dot product (amortizes weight DRAM reads & unpacking across N tokens!).
/// Used for 8-token prefill GEMM, exact (K+1)-token MTP verification (T=2..=6 in 1 weight read!), and MoE groups.
#[inline]
pub fn vec_dot_row_ntok<const NT: usize>(
    ty: GgmlType,
    weight_row: &[u8],
    inps: &[QuantInput<'_>; NT],
) -> [f32; NT] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            match ty {
                GgmlType::Q4K => {
                    let xs: [&[BlockQ8K]; NT] = std::array::from_fn(|t| inps[t].q8_k);
                    return unsafe { vec_dot_q4_k_q8_k_ntok_avx512vnni(weight_row, xs) };
                }
                GgmlType::Q5K => {
                    let xs: [&[BlockQ8K]; NT] = std::array::from_fn(|t| inps[t].q8_k);
                    return unsafe { vec_dot_q5_k_q8_k_ntok_avx512vnni(weight_row, xs) };
                }
                GgmlType::Q6K => {
                    let xs: [&[BlockQ8K]; NT] = std::array::from_fn(|t| inps[t].q8_k);
                    return unsafe { vec_dot_q6_k_q8_k_ntok_avx512vnni(weight_row, xs) };
                }
                GgmlType::Q8_0 => {
                    let xs: [&[BlockQ8_0]; NT] = std::array::from_fn(|t| inps[t].q8_0);
                    return unsafe { vec_dot_q8_0_q8_0_ntok_avx512vnni(weight_row, xs) };
                }
                GgmlType::BF16 => {
                    let xs: [&[f32]; NT] = std::array::from_fn(|t| inps[t].f32);
                    return unsafe { vec_dot_bf16_ntok_avx512(weight_row, xs) };
                }
                GgmlType::IQ2XXS => {
                    let xs: [&[BlockQ8K]; NT] = std::array::from_fn(|t| inps[t].q8_k);
                    return unsafe { vec_dot_iq2_xxs_q8_k_ntok_avx512vnni(weight_row, xs) };
                }
                GgmlType::IQ2XS => {
                    let xs: [&[BlockQ8K]; NT] = std::array::from_fn(|t| inps[t].q8_k);
                    return unsafe { vec_dot_iq2_xs_q8_k_ntok_avx512vnni(weight_row, xs) };
                }
                GgmlType::IQ2S => {
                    let xs: [&[BlockQ8K]; NT] = std::array::from_fn(|t| inps[t].q8_k);
                    return unsafe { vec_dot_iq2_s_q8_k_ntok_avx512vnni(weight_row, xs) };
                }
                GgmlType::IQ3XXS => {
                    let xs: [&[BlockQ8K]; NT] = std::array::from_fn(|t| inps[t].q8_k);
                    return unsafe { vec_dot_iq3_xxs_q8_k_ntok_avx512vnni(weight_row, xs) };
                }
                GgmlType::IQ3S => {
                    let xs: [&[BlockQ8K]; NT] = std::array::from_fn(|t| inps[t].q8_k);
                    return unsafe { vec_dot_iq3_s_q8_k_ntok_avx512vnni(weight_row, xs) };
                }
                _ => {}
            }
        }
    }
    std::array::from_fn(|t| vec_dot_row(ty, weight_row, inps[t]))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_q4_k_q8_k_ntok_avx512vnni<const NT: usize>(w: &[u8], xs: [&[BlockQ8K]; NT]) -> [f32; NT] {
    let mask_lo = _mm256_set1_epi8(0x0F);
    let zero512 = _mm512_setzero_si512();
    let mut sumf = [0.0f32; NT];
    let nb = xs[0].len();
    for i in 0..nb {
        let blk = w.as_ptr().add(i * 144);
        if i + 2 < nb {
            _mm_prefetch(w.as_ptr().add((i + 2) * 144).cast::<i8>(), _MM_HINT_T0);
        }
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let dmin = crate::quant::f16_to_f32(u16::from_le_bytes([*blk.add(2), *blk.add(3)]));
        let scales = std::slice::from_raw_parts(blk.add(4), 12);
        let qs = blk.add(16);
        let mut acc = [zero512; NT];
        let mut sm = [0i32; NT];
        for c in 0..4usize {
            let (sc1, m1) = get_scale_min_k4(c * 2, scales);
            let (sc2, m2) = get_scale_min_k4(c * 2 + 1, scales);
            let m1i = m1 as i32;
            let m2i = m2 as i32;
            let q256 = _mm256_loadu_si256(qs.add(c * 32).cast::<__m256i>());
            let q512 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_and_si256(q256, mask_lo)),
                _mm256_and_si256(_mm256_srli_epi16(q256, 4), mask_lo),
                1,
            );
            let sc_vec = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set1_epi32(sc1 as i32)),
                _mm256_set1_epi32(sc2 as i32),
                1,
            );
            let off = c * 64;
            for t in 0..NT {
                let xb = &xs[t][i];
                sm[t] += m1i * (xb.bsums[c * 4] as i32 + xb.bsums[c * 4 + 1] as i32)
                    + m2i * (xb.bsums[c * 4 + 2] as i32 + xb.bsums[c * 4 + 3] as i32);
                let p = _mm512_dpbusd_epi32(
                    zero512,
                    q512,
                    _mm512_loadu_si512(xb.qs.as_ptr().add(off).cast::<__m512i>()),
                );
                acc[t] = _mm512_add_epi32(acc[t], _mm512_mullo_epi32(p, sc_vec));
            }
        }
        for t in 0..NT {
            let xd = xs[t][i].d;
            sumf[t] += d * xd * (_mm512_reduce_add_epi32(acc[t]) as f32) - dmin * xd * (sm[t] as f32);
        }
    }
    sumf
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_q5_k_q8_k_ntok_avx512vnni<const NT: usize>(w: &[u8], xs: [&[BlockQ8K]; NT]) -> [f32; NT] {
    let m_lo = _mm256_set1_epi8(0x0F);
    let v16 = _mm256_set1_epi8(16);
    let zero512 = _mm512_setzero_si512();
    let mut sumf = [0.0f32; NT];
    let nb = xs[0].len();
    for i in 0..nb {
        let blk = w.as_ptr().add(i * 176);
        if i + 2 < nb {
            _mm_prefetch(w.as_ptr().add((i + 2) * 176).cast::<i8>(), _MM_HINT_T0);
        }
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let dmin = crate::quant::f16_to_f32(u16::from_le_bytes([*blk.add(2), *blk.add(3)]));
        let scales = std::slice::from_raw_parts(blk.add(4), 12);
        let qh = _mm256_loadu_si256(blk.add(16).cast::<__m256i>());
        let qs = blk.add(48);
        let mut acc = [zero512; NT];
        let mut sm = [0i32; NT];
        for c in 0..4usize {
            let (sc1, m1) = get_scale_min_k4(c * 2, scales);
            let (sc2, m2) = get_scale_min_k4(c * 2 + 1, scales);
            let m1i = m1 as i32;
            let m2i = m2 as i32;
            let qv = _mm256_loadu_si256(qs.add(c * 32).cast::<__m256i>());
            let b1 = _mm256_set1_epi8(1u8.wrapping_shl((c * 2) as u32) as i8);
            let b2 = _mm256_set1_epi8(1u8.wrapping_shl((c * 2 + 1) as u32) as i8);
            let m_h1 = _mm256_test_epi8_mask(qh, b1);
            let m_h2 = _mm256_test_epi8_mask(qh, b2);
            let qlo = _mm256_mask_add_epi8(_mm256_and_si256(qv, m_lo), m_h1, _mm256_and_si256(qv, m_lo), v16);
            let qhi = _mm256_mask_add_epi8(_mm256_and_si256(_mm256_srli_epi16(qv, 4), m_lo), m_h2, _mm256_and_si256(_mm256_srli_epi16(qv, 4), m_lo), v16);
            let q512 = _mm512_inserti64x4(_mm512_castsi256_si512(qlo), qhi, 1);
            let sc_vec = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set1_epi32(sc1 as i32)),
                _mm256_set1_epi32(sc2 as i32),
                1,
            );
            let off = c * 64;
            for t in 0..NT {
                let xb = &xs[t][i];
                sm[t] += m1i * (xb.bsums[c * 4] as i32 + xb.bsums[c * 4 + 1] as i32)
                    + m2i * (xb.bsums[c * 4 + 2] as i32 + xb.bsums[c * 4 + 3] as i32);
                let p = _mm512_dpbusd_epi32(zero512, q512, _mm512_loadu_si512(xb.qs.as_ptr().add(off).cast::<__m512i>()));
                acc[t] = _mm512_add_epi32(acc[t], _mm512_mullo_epi32(p, sc_vec));
            }
        }
        for t in 0..NT {
            let xd = xs[t][i].d;
            sumf[t] += d * xd * (_mm512_reduce_add_epi32(acc[t]) as f32) - dmin * xd * (sm[t] as f32);
        }
    }
    sumf
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_q6_k_q8_k_ntok_avx512vnni<const NT: usize>(w: &[u8], xs: [&[BlockQ8K]; NT]) -> [f32; NT] {
    let m_lo = _mm256_set1_epi8(0x0F);
    let m_h = _mm256_set1_epi8(0x03);
    let zero = _mm256_setzero_si256();
    let mut sumf = [0.0f32; NT];
    let nb = xs[0].len();
    for i in 0..nb {
        let blk = w.as_ptr().add(i * 210);
        if i + 2 < nb {
            _mm_prefetch(w.as_ptr().add((i + 2) * 210).cast::<i8>(), _MM_HINT_T0);
        }
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk.add(208), *blk.add(209)]));
        let mut bsum = [0i32; NT];
        for half in 0..2usize {
            let ql = blk.add(half * 64);
            let qh = blk.add(128 + half * 32);
            let sc = blk.add(192 + half * 8) as *const i8;
            let ql0 = _mm256_loadu_si256(ql.cast::<__m256i>());
            let ql1 = _mm256_loadu_si256(ql.add(32).cast::<__m256i>());
            let qhv = _mm256_loadu_si256(qh.cast::<__m256i>());
            let q1 = _mm256_or_si256(_mm256_and_si256(ql0, m_lo), _mm256_slli_epi16(_mm256_and_si256(qhv, m_h), 4));
            let q2 = _mm256_or_si256(_mm256_and_si256(ql1, m_lo), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m_h), 4));
            let q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m_lo), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m_h), 4));
            let q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m_lo), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m_h), 4));
            let sc0 = *sc.add(0) as i32;
            let sc1 = *sc.add(1) as i32;
            let sc2 = *sc.add(2) as i32;
            let sc3 = *sc.add(3) as i32;
            let sc4 = *sc.add(4) as i32;
            let sc5 = *sc.add(5) as i32;
            let sc6 = *sc.add(6) as i32;
            let sc7 = *sc.add(7) as i32;
            for t in 0..NT {
                let xb = &xs[t][i];
                let xq = xb.qs.as_ptr().add(half * 128);
                let bs = &xb.bsums[half * 8..half * 8 + 8];
                let (s1a, s1b) = hsum256_lo_hi_i32(_mm256_dpbusd_epi32(zero, q1, _mm256_loadu_si256(xq.cast::<__m256i>())));
                let (s2a, s2b) = hsum256_lo_hi_i32(_mm256_dpbusd_epi32(zero, q2, _mm256_loadu_si256(xq.add(32).cast::<__m256i>())));
                let (s3a, s3b) = hsum256_lo_hi_i32(_mm256_dpbusd_epi32(zero, q3, _mm256_loadu_si256(xq.add(64).cast::<__m256i>())));
                let (s4a, s4b) = hsum256_lo_hi_i32(_mm256_dpbusd_epi32(zero, q4, _mm256_loadu_si256(xq.add(96).cast::<__m256i>())));
                bsum[t] += sc0 * (s1a - 32 * bs[0] as i32)
                    + sc1 * (s1b - 32 * bs[1] as i32)
                    + sc2 * (s2a - 32 * bs[2] as i32)
                    + sc3 * (s2b - 32 * bs[3] as i32)
                    + sc4 * (s3a - 32 * bs[4] as i32)
                    + sc5 * (s3b - 32 * bs[5] as i32)
                    + sc6 * (s4a - 32 * bs[6] as i32)
                    + sc7 * (s4b - 32 * bs[7] as i32);
            }
        }
        for t in 0..NT {
            sumf[t] += d * xs[t][i].d * (bsum[t] as f32);
        }
    }
    sumf
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_q8_0_q8_0_ntok_avx512vnni<const NT: usize>(w: &[u8], xs: [&[BlockQ8_0]; NT]) -> [f32; NT] {
    let zero = _mm256_setzero_si256();
    let mut sumf = [0.0f32; NT];
    let nb = xs[0].len();
    let mut i = 0usize;
    while i + 2 <= nb {
        if i + 6 < nb {
            _mm_prefetch(w.as_ptr().add((i + 6) * 34).cast::<i8>(), _MM_HINT_T0);
        }
        let b0 = w.as_ptr().add(i * 34);
        let b1 = w.as_ptr().add((i + 1) * 34);
        let d0 = crate::quant::f16_to_f32(u16::from_le_bytes([*b0, *b0.add(1)]));
        let d1 = crate::quant::f16_to_f32(u16::from_le_bytes([*b1, *b1.add(1)]));
        let q0 = _mm256_loadu_si256(b0.add(2).cast::<__m256i>());
        let q1 = _mm256_loadu_si256(b1.add(2).cast::<__m256i>());
        let qa0 = _mm256_abs_epi8(q0);
        let qa1 = _mm256_abs_epi8(q1);
        for t in 0..NT {
            let xb0 = &xs[t][i];
            let xb1 = &xs[t][i + 1];
            let x0 = _mm256_sign_epi8(_mm256_loadu_si256(xb0.qs.as_ptr().cast::<__m256i>()), q0);
            let x1 = _mm256_sign_epi8(_mm256_loadu_si256(xb1.qs.as_ptr().cast::<__m256i>()), q1);
            let p0 = _mm256_dpbusd_epi32(zero, qa0, x0);
            let p1 = _mm256_dpbusd_epi32(zero, qa1, x1);
            let s0 = hsum256_i32(p0) as f32;
            let s1 = hsum256_i32(p1) as f32;
            sumf[t] += d0 * xb0.d * s0 + d1 * xb1.d * s1;
        }
        i += 2;
    }
    if i < nb {
        let blk = w.as_ptr().add(i * 34);
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let q = _mm256_loadu_si256(blk.add(2).cast::<__m256i>());
        let qa = _mm256_abs_epi8(q);
        for t in 0..NT {
            let xb = &xs[t][i];
            let x = _mm256_sign_epi8(_mm256_loadu_si256(xb.qs.as_ptr().cast::<__m256i>()), q);
            sumf[t] += d * xb.d * (hsum256_i32(_mm256_dpbusd_epi32(zero, qa, x)) as f32);
        }
    }
    sumf
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn vec_dot_bf16_ntok_avx512<const NT: usize>(w: &[u8], xs: [&[f32]; NT]) -> [f32; NT] {
    let n = xs[0].len();
    let mut acc = [_mm512_setzero_ps(); NT];
    let mut i = 0usize;
    let wp = w.as_ptr() as *const u16;
    while i + 16 <= n {
        let b16 = _mm256_loadu_si256(wp.add(i).cast::<__m256i>());
        let w32 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b16), 16));
        for t in 0..NT {
            let xv = _mm512_loadu_ps(xs[t].as_ptr().add(i));
            acc[t] = _mm512_fmadd_ps(w32, xv, acc[t]);
        }
        i += 16;
    }
    let mut out = [0.0f32; NT];
    for t in 0..NT {
        out[t] = _mm512_reduce_add_ps(acc[t]);
    }
    while i < n {
        let wf = f32::from_bits((*wp.add(i) as u32) << 16);
        for t in 0..NT {
            out[t] += wf * *xs[t].get_unchecked(i);
        }
        i += 1;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_iq2_xxs_q8_k_ntok_avx512vnni<const NT: usize>(w: &[u8], xs: [&[BlockQ8K]; NT]) -> [f32; NT] {
    let zero512 = _mm512_setzero_si512();
    let mut sumf = [0.0f32; NT];
    let nb = xs[0].len();
    for i in 0..nb {
        let blk = w.as_ptr().add(i * 66);
        if i + 2 < nb {
            _mm_prefetch(w.as_ptr().add((i + 2) * 66).cast::<i8>(), _MM_HINT_T0);
        }
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let qs = blk.add(2);
        let mut acc = [zero512; NT];
        for p in 0..4usize {
            let ib0 = p * 2;
            let ib1 = p * 2 + 1;
            let a0_0 = (qs.add(ib0 * 8) as *const u32).read_unaligned();
            let a1_0 = (qs.add(ib0 * 8 + 4) as *const u32).read_unaligned();
            let a0_1 = (qs.add(ib1 * 8) as *const u32).read_unaligned();
            let a1_1 = (qs.add(ib1 * 8 + 4) as *const u32).read_unaligned();
            let sc0 = (2 * (a1_0 >> 28) + 1) as i32;
            let sc1 = (2 * (a1_1 >> 28) + 1) as i32;
            let i0 = a0_0.to_le_bytes();
            let i1 = a0_1.to_le_bytes();
            let gv = _mm512_set_epi64(
                *IQ2XXS_GRID.get_unchecked(i1[3] as usize) as i64,
                *IQ2XXS_GRID.get_unchecked(i1[2] as usize) as i64,
                *IQ2XXS_GRID.get_unchecked(i1[1] as usize) as i64,
                *IQ2XXS_GRID.get_unchecked(i1[0] as usize) as i64,
                *IQ2XXS_GRID.get_unchecked(i0[3] as usize) as i64,
                *IQ2XXS_GRID.get_unchecked(i0[2] as usize) as i64,
                *IQ2XXS_GRID.get_unchecked(i0[1] as usize) as i64,
                *IQ2XXS_GRID.get_unchecked(i0[0] as usize) as i64,
            );
            let mask64 = u64::from_le_bytes([
                *KSIGNS_IQ2XS.get_unchecked((a1_0 & 127) as usize),
                *KSIGNS_IQ2XS.get_unchecked(((a1_0 >> 7) & 127) as usize),
                *KSIGNS_IQ2XS.get_unchecked(((a1_0 >> 14) & 127) as usize),
                *KSIGNS_IQ2XS.get_unchecked(((a1_0 >> 21) & 127) as usize),
                *KSIGNS_IQ2XS.get_unchecked((a1_1 & 127) as usize),
                *KSIGNS_IQ2XS.get_unchecked(((a1_1 >> 7) & 127) as usize),
                *KSIGNS_IQ2XS.get_unchecked(((a1_1 >> 14) & 127) as usize),
                *KSIGNS_IQ2XS.get_unchecked(((a1_1 >> 21) & 127) as usize),
            ]);
            let sc_vec = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set1_epi32(sc0)),
                _mm256_set1_epi32(sc1),
                1,
            );
            let off = p * 64;
            for t in 0..NT {
                let xq = _mm512_loadu_si512(xs[t][i].qs.as_ptr().add(off).cast::<__m512i>());
                let xsg = _mm512_mask_sub_epi8(xq, mask64, zero512, xq);
                let dot = _mm512_dpbusd_epi32(zero512, gv, xsg);
                acc[t] = _mm512_add_epi32(acc[t], _mm512_mullo_epi32(dot, sc_vec));
            }
        }
        for t in 0..NT {
            sumf[t] += d * 0.125 * xs[t][i].d * (_mm512_reduce_add_epi32(acc[t]) as f32);
        }
    }
    sumf
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_iq2_xs_q8_k_ntok_avx512vnni<const NT: usize>(w: &[u8], xs: [&[BlockQ8K]; NT]) -> [f32; NT] {
    let zero512 = _mm512_setzero_si512();
    let mut sumf = [0.0f32; NT];
    let nb = xs[0].len();
    for i in 0..nb {
        let blk = w.as_ptr().add(i * 74);
        if i + 2 < nb {
            _mm_prefetch(w.as_ptr().add((i + 2) * 74).cast::<i8>(), _MM_HINT_T0);
        }
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let qs = blk.add(2) as *const u16;
        let scales = blk.add(66);
        let mut acc = [zero512; NT];
        for p in 0..4usize {
            let ib0 = p * 2;
            let ib1 = p * 2 + 1;
            let s_a = *scales.add(ib0);
            let s_b = *scales.add(ib1);
            let sc_vec = _mm512_set_epi32(
                (2 * (s_b >> 4) + 1) as i32, (2 * (s_b >> 4) + 1) as i32, (2 * (s_b >> 4) + 1) as i32, (2 * (s_b >> 4) + 1) as i32,
                (2 * (s_b & 0x0F) + 1) as i32, (2 * (s_b & 0x0F) + 1) as i32, (2 * (s_b & 0x0F) + 1) as i32, (2 * (s_b & 0x0F) + 1) as i32,
                (2 * (s_a >> 4) + 1) as i32, (2 * (s_a >> 4) + 1) as i32, (2 * (s_a >> 4) + 1) as i32, (2 * (s_a >> 4) + 1) as i32,
                (2 * (s_a & 0x0F) + 1) as i32, (2 * (s_a & 0x0F) + 1) as i32, (2 * (s_a & 0x0F) + 1) as i32, (2 * (s_a & 0x0F) + 1) as i32,
            );
            let q0 = qs.add(ib0 * 4).read_unaligned();
            let q1 = qs.add(ib0 * 4 + 1).read_unaligned();
            let q2 = qs.add(ib0 * 4 + 2).read_unaligned();
            let q3 = qs.add(ib0 * 4 + 3).read_unaligned();
            let q4 = qs.add(ib1 * 4).read_unaligned();
            let q5 = qs.add(ib1 * 4 + 1).read_unaligned();
            let q6 = qs.add(ib1 * 4 + 2).read_unaligned();
            let q7 = qs.add(ib1 * 4 + 3).read_unaligned();
            let gv = _mm512_set_epi64(
                *IQ2XS_GRID.get_unchecked((q7 & 511) as usize) as i64,
                *IQ2XS_GRID.get_unchecked((q6 & 511) as usize) as i64,
                *IQ2XS_GRID.get_unchecked((q5 & 511) as usize) as i64,
                *IQ2XS_GRID.get_unchecked((q4 & 511) as usize) as i64,
                *IQ2XS_GRID.get_unchecked((q3 & 511) as usize) as i64,
                *IQ2XS_GRID.get_unchecked((q2 & 511) as usize) as i64,
                *IQ2XS_GRID.get_unchecked((q1 & 511) as usize) as i64,
                *IQ2XS_GRID.get_unchecked((q0 & 511) as usize) as i64,
            );
            let mask64 = u64::from_le_bytes([
                *KSIGNS_IQ2XS.get_unchecked((q0 >> 9) as usize),
                *KSIGNS_IQ2XS.get_unchecked((q1 >> 9) as usize),
                *KSIGNS_IQ2XS.get_unchecked((q2 >> 9) as usize),
                *KSIGNS_IQ2XS.get_unchecked((q3 >> 9) as usize),
                *KSIGNS_IQ2XS.get_unchecked((q4 >> 9) as usize),
                *KSIGNS_IQ2XS.get_unchecked((q5 >> 9) as usize),
                *KSIGNS_IQ2XS.get_unchecked((q6 >> 9) as usize),
                *KSIGNS_IQ2XS.get_unchecked((q7 >> 9) as usize),
            ]);
            let off = p * 64;
            for t in 0..NT {
                let xq = _mm512_loadu_si512(xs[t][i].qs.as_ptr().add(off).cast::<__m512i>());
                let xsg = _mm512_mask_sub_epi8(xq, mask64, zero512, xq);
                let dot = _mm512_dpbusd_epi32(zero512, gv, xsg);
                acc[t] = _mm512_add_epi32(acc[t], _mm512_mullo_epi32(dot, sc_vec));
            }
        }
        for t in 0..NT {
            sumf[t] += d * 0.125 * xs[t][i].d * (_mm512_reduce_add_epi32(acc[t]) as f32);
        }
    }
    sumf
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_iq2_s_q8_k_ntok_avx512vnni<const NT: usize>(w: &[u8], xs: [&[BlockQ8K]; NT]) -> [f32; NT] {
    let zero512 = _mm512_setzero_si512();
    let mut sumf = [0.0f32; NT];
    let nb = xs[0].len();
    for i in 0..nb {
        let blk = w.as_ptr().add(i * 82);
        if i + 2 < nb {
            _mm_prefetch(w.as_ptr().add((i + 2) * 82).cast::<i8>(), _MM_HINT_T0);
        }
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let qs = blk.add(2);
        let signs = blk.add(34);
        let qh = blk.add(66);
        let scales = blk.add(74);
        let mut acc = [zero512; NT];
        for p in 0..4usize {
            let ib0 = p * 2;
            let ib1 = p * 2 + 1;
            let s_a = *scales.add(ib0);
            let s_b = *scales.add(ib1);
            let sc_vec = _mm512_set_epi32(
                (2 * (s_b >> 4) + 1) as i32, (2 * (s_b >> 4) + 1) as i32, (2 * (s_b >> 4) + 1) as i32, (2 * (s_b >> 4) + 1) as i32,
                (2 * (s_b & 0x0F) + 1) as i32, (2 * (s_b & 0x0F) + 1) as i32, (2 * (s_b & 0x0F) + 1) as i32, (2 * (s_b & 0x0F) + 1) as i32,
                (2 * (s_a >> 4) + 1) as i32, (2 * (s_a >> 4) + 1) as i32, (2 * (s_a >> 4) + 1) as i32, (2 * (s_a >> 4) + 1) as i32,
                (2 * (s_a & 0x0F) + 1) as i32, (2 * (s_a & 0x0F) + 1) as i32, (2 * (s_a & 0x0F) + 1) as i32, (2 * (s_a & 0x0F) + 1) as i32,
            );
            let qh0 = *qh.add(ib0) as usize;
            let qh1 = *qh.add(ib1) as usize;
            let gv = _mm512_set_epi64(
                *IQ2S_GRID.get_unchecked((*qs.add(ib1 * 4 + 3) as usize) | (((qh1 >> 6) & 3) << 8)) as i64,
                *IQ2S_GRID.get_unchecked((*qs.add(ib1 * 4 + 2) as usize) | (((qh1 >> 4) & 3) << 8)) as i64,
                *IQ2S_GRID.get_unchecked((*qs.add(ib1 * 4 + 1) as usize) | (((qh1 >> 2) & 3) << 8)) as i64,
                *IQ2S_GRID.get_unchecked((*qs.add(ib1 * 4 + 0) as usize) | ((qh1 & 3) << 8)) as i64,
                *IQ2S_GRID.get_unchecked((*qs.add(ib0 * 4 + 3) as usize) | (((qh0 >> 6) & 3) << 8)) as i64,
                *IQ2S_GRID.get_unchecked((*qs.add(ib0 * 4 + 2) as usize) | (((qh0 >> 4) & 3) << 8)) as i64,
                *IQ2S_GRID.get_unchecked((*qs.add(ib0 * 4 + 1) as usize) | (((qh0 >> 2) & 3) << 8)) as i64,
                *IQ2S_GRID.get_unchecked((*qs.add(ib0 * 4 + 0) as usize) | ((qh0 & 3) << 8)) as i64,
            );
            let mask64 = (signs.add(ib0 * 4) as *const u64).read_unaligned();
            let off = p * 64;
            for t in 0..NT {
                let xq = _mm512_loadu_si512(xs[t][i].qs.as_ptr().add(off).cast::<__m512i>());
                let xsg = _mm512_mask_sub_epi8(xq, mask64, zero512, xq);
                let dot = _mm512_dpbusd_epi32(zero512, gv, xsg);
                acc[t] = _mm512_add_epi32(acc[t], _mm512_mullo_epi32(dot, sc_vec));
            }
        }
        for t in 0..NT {
            sumf[t] += d * 0.125 * xs[t][i].d * (_mm512_reduce_add_epi32(acc[t]) as f32);
        }
    }
    sumf
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_iq3_xxs_q8_k_ntok_avx512vnni<const NT: usize>(w: &[u8], xs: [&[BlockQ8K]; NT]) -> [f32; NT] {
    let zero = _mm256_setzero_si256();
    let mut sumf = [0.0f32; NT];
    let nb = xs[0].len();
    for i in 0..nb {
        let blk = w.as_ptr().add(i * 98);
        if i + 2 < nb {
            _mm_prefetch(w.as_ptr().add((i + 2) * 98).cast::<i8>(), _MM_HINT_T0);
        }
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let qs = blk.add(2);
        let ss = blk.add(66);
        let mut blk_acc = [0i32; NT];
        for ib32 in 0..8usize {
            let aux32 = (ss.add(ib32 * 4) as *const u32).read_unaligned();
            let sc = (2 * (aux32 >> 28) + 1) as i32;
            let q = qs.add(ib32 * 8);
            let gv = _mm256_set_epi32(
                *IQ3XXS_GRID.get_unchecked(*q.add(7) as usize) as i32,
                *IQ3XXS_GRID.get_unchecked(*q.add(6) as usize) as i32,
                *IQ3XXS_GRID.get_unchecked(*q.add(5) as usize) as i32,
                *IQ3XXS_GRID.get_unchecked(*q.add(4) as usize) as i32,
                *IQ3XXS_GRID.get_unchecked(*q.add(3) as usize) as i32,
                *IQ3XXS_GRID.get_unchecked(*q.add(2) as usize) as i32,
                *IQ3XXS_GRID.get_unchecked(*q.add(1) as usize) as i32,
                *IQ3XXS_GRID.get_unchecked(*q.add(0) as usize) as i32,
            );
            let mask32 = u32::from_le_bytes([
                *KSIGNS_IQ2XS.get_unchecked((aux32 & 127) as usize),
                *KSIGNS_IQ2XS.get_unchecked(((aux32 >> 7) & 127) as usize),
                *KSIGNS_IQ2XS.get_unchecked(((aux32 >> 14) & 127) as usize),
                *KSIGNS_IQ2XS.get_unchecked(((aux32 >> 21) & 127) as usize),
            ]);
            for t in 0..NT {
                let xq = _mm256_loadu_si256(xs[t][i].qs.as_ptr().add(ib32 * 32).cast::<__m256i>());
                let xsg = _mm256_mask_sub_epi8(xq, mask32, zero, xq);
                blk_acc[t] += sc * hsum256_i32(_mm256_dpbusd_epi32(zero, gv, xsg));
            }
        }
        for t in 0..NT {
            sumf[t] += d * 0.25 * xs[t][i].d * (blk_acc[t] as f32);
        }
    }
    sumf
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_iq3_s_q8_k_ntok_avx512vnni<const NT: usize>(w: &[u8], xs: [&[BlockQ8K]; NT]) -> [f32; NT] {
    let zero = _mm256_setzero_si256();
    let mut sumf = [0.0f32; NT];
    let nb = xs[0].len();
    for i in 0..nb {
        let blk = w.as_ptr().add(i * 110);
        if i + 2 < nb {
            _mm_prefetch(w.as_ptr().add((i + 2) * 110).cast::<i8>(), _MM_HINT_T0);
        }
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let qs = blk.add(2);
        let qh = blk.add(66);
        let signs = blk.add(74);
        let scales = blk.add(106);
        let mut blk_acc = [0i32; NT];
        for ib32 in 0..8usize {
            let scb = *scales.add(ib32 / 2);
            let sc = (1 + 2 * (if ib32 & 1 == 0 { scb & 0x0F } else { scb >> 4 })) as i32;
            let qhb = *qh.add(ib32) as usize;
            let q = qs.add(ib32 * 8);
            let gv = _mm256_set_epi32(
                *IQ3S_GRID.get_unchecked((*q.add(7) as usize) | (((qhb >> 7) & 1) << 8)) as i32,
                *IQ3S_GRID.get_unchecked((*q.add(6) as usize) | (((qhb >> 6) & 1) << 8)) as i32,
                *IQ3S_GRID.get_unchecked((*q.add(5) as usize) | (((qhb >> 5) & 1) << 8)) as i32,
                *IQ3S_GRID.get_unchecked((*q.add(4) as usize) | (((qhb >> 4) & 1) << 8)) as i32,
                *IQ3S_GRID.get_unchecked((*q.add(3) as usize) | (((qhb >> 3) & 1) << 8)) as i32,
                *IQ3S_GRID.get_unchecked((*q.add(2) as usize) | (((qhb >> 2) & 1) << 8)) as i32,
                *IQ3S_GRID.get_unchecked((*q.add(1) as usize) | (((qhb >> 1) & 1) << 8)) as i32,
                *IQ3S_GRID.get_unchecked((*q.add(0) as usize) | ((qhb & 1) << 8)) as i32,
            );
            let mask32 = (signs.add(ib32 * 4) as *const u32).read_unaligned();
            for t in 0..NT {
                let xq = _mm256_loadu_si256(xs[t][i].qs.as_ptr().add(ib32 * 32).cast::<__m256i>());
                let xsg = _mm256_mask_sub_epi8(xq, mask32, zero, xq);
                blk_acc[t] += sc * hsum256_i32(_mm256_dpbusd_epi32(zero, gv, xsg));
            }
        }
        for t in 0..NT {
            sumf[t] += d * xs[t][i].d * (blk_acc[t] as f32);
        }
    }
    sumf
}

/// Compute 1 weight row against 4 token activations simultaneously (amortizes DRAM weight loads 4× during prefill!).
#[inline]
pub fn vec_dot_row_4tok(
    ty: GgmlType,
    weight_row: &[u8],
    inps: [QuantInput<'_>; 4],
) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            match ty {
                GgmlType::Q4K => {
                    return unsafe {
                        vec_dot_q4_k_q8_k_4tok_avx512vnni(
                            weight_row,
                            [inps[0].q8_k, inps[1].q8_k, inps[2].q8_k, inps[3].q8_k],
                        )
                    };
                }
                GgmlType::Q5K => {
                    return unsafe {
                        vec_dot_q5_k_q8_k_4tok_avx512vnni(
                            weight_row,
                            [inps[0].q8_k, inps[1].q8_k, inps[2].q8_k, inps[3].q8_k],
                        )
                    };
                }
                GgmlType::IQ2XXS => {
                    return unsafe {
                        vec_dot_iq2_xxs_q8_k_4tok_avx512vnni(
                            weight_row,
                            [inps[0].q8_k, inps[1].q8_k, inps[2].q8_k, inps[3].q8_k],
                        )
                    };
                }
                GgmlType::IQ2XS => {
                    return unsafe {
                        vec_dot_iq2_xs_q8_k_4tok_avx512vnni(
                            weight_row,
                            [inps[0].q8_k, inps[1].q8_k, inps[2].q8_k, inps[3].q8_k],
                        )
                    };
                }
                GgmlType::IQ2S => {
                    return unsafe {
                        vec_dot_iq2_s_q8_k_4tok_avx512vnni(
                            weight_row,
                            [inps[0].q8_k, inps[1].q8_k, inps[2].q8_k, inps[3].q8_k],
                        )
                    };
                }
                GgmlType::IQ3XXS => {
                    return unsafe {
                        vec_dot_iq3_xxs_q8_k_4tok_avx512vnni(
                            weight_row,
                            [inps[0].q8_k, inps[1].q8_k, inps[2].q8_k, inps[3].q8_k],
                        )
                    };
                }
                GgmlType::IQ3S => {
                    return unsafe {
                        vec_dot_iq3_s_q8_k_4tok_avx512vnni(
                            weight_row,
                            [inps[0].q8_k, inps[1].q8_k, inps[2].q8_k, inps[3].q8_k],
                        )
                    };
                }
                GgmlType::Q6K => {
                    return unsafe {
                        vec_dot_q6_k_q8_k_4tok_avx512vnni(
                            weight_row,
                            [inps[0].q8_k, inps[1].q8_k, inps[2].q8_k, inps[3].q8_k],
                        )
                    };
                }
                GgmlType::Q8_0 => {
                    return unsafe {
                        vec_dot_q8_0_q8_0_4tok_avx512vnni(
                            weight_row,
                            [inps[0].q8_0, inps[1].q8_0, inps[2].q8_0, inps[3].q8_0],
                        )
                    };
                }
                GgmlType::BF16 => {
                    return unsafe {
                        vec_dot_bf16_4tok_avx512(
                            weight_row,
                            [inps[0].f32, inps[1].f32, inps[2].f32, inps[3].f32],
                        )
                    };
                }
                _ => {}
            }
        }
    }
    [
        vec_dot_row(ty, weight_row, inps[0]),
        vec_dot_row(ty, weight_row, inps[1]),
        vec_dot_row(ty, weight_row, inps[2]),
        vec_dot_row(ty, weight_row, inps[3]),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_q4_k_q8_k_4tok_avx512vnni(w: &[u8], xs: [&[BlockQ8K]; 4]) -> [f32; 4] {
    let mask_lo = _mm256_set1_epi8(0x0F);
    let zero512 = _mm512_setzero_si512();
    let mut sumf = [0.0f32; 4];
    let nb = xs[0].len();

    for i in 0..nb {
        let blk = w.as_ptr().add(i * 144);
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let dmin = crate::quant::f16_to_f32(u16::from_le_bytes([*blk.add(2), *blk.add(3)]));
        let scales = std::slice::from_raw_parts(blk.add(4), 12);
        let qs = blk.add(16);

        let xb0 = &xs[0][i];
        let xb1 = &xs[1][i];
        let xb2 = &xs[2][i];
        let xb3 = &xs[3][i];

        let mut acc0 = _mm512_setzero_si512();
        let mut acc1 = _mm512_setzero_si512();
        let mut acc2 = _mm512_setzero_si512();
        let mut acc3 = _mm512_setzero_si512();
        let mut sm0 = 0i32;
        let mut sm1 = 0i32;
        let mut sm2 = 0i32;
        let mut sm3 = 0i32;

        for c in 0..4usize {
            let (sc1, m1) = get_scale_min_k4(c * 2, scales);
            let (sc2, m2) = get_scale_min_k4(c * 2 + 1, scales);
            let m1i = m1 as i32;
            let m2i = m2 as i32;
            sm0 += m1i * (xb0.bsums[c * 4] as i32 + xb0.bsums[c * 4 + 1] as i32)
                + m2i * (xb0.bsums[c * 4 + 2] as i32 + xb0.bsums[c * 4 + 3] as i32);
            sm1 += m1i * (xb1.bsums[c * 4] as i32 + xb1.bsums[c * 4 + 1] as i32)
                + m2i * (xb1.bsums[c * 4 + 2] as i32 + xb1.bsums[c * 4 + 3] as i32);
            sm2 += m1i * (xb2.bsums[c * 4] as i32 + xb2.bsums[c * 4 + 1] as i32)
                + m2i * (xb2.bsums[c * 4 + 2] as i32 + xb2.bsums[c * 4 + 3] as i32);
            sm3 += m1i * (xb3.bsums[c * 4] as i32 + xb3.bsums[c * 4 + 1] as i32)
                + m2i * (xb3.bsums[c * 4 + 2] as i32 + xb3.bsums[c * 4 + 3] as i32);

            let q256 = _mm256_loadu_si256(qs.add(c * 32).cast::<__m256i>());
            let q512 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_and_si256(q256, mask_lo)),
                _mm256_and_si256(_mm256_srli_epi16(q256, 4), mask_lo),
                1,
            );
            let sc_vec = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set1_epi32(sc1 as i32)),
                _mm256_set1_epi32(sc2 as i32),
                1,
            );
            let off = c * 64;
            let p0 = _mm512_dpbusd_epi32(zero512, q512, _mm512_loadu_si512(xb0.qs.as_ptr().add(off).cast::<__m512i>()));
            let p1 = _mm512_dpbusd_epi32(zero512, q512, _mm512_loadu_si512(xb1.qs.as_ptr().add(off).cast::<__m512i>()));
            let p2 = _mm512_dpbusd_epi32(zero512, q512, _mm512_loadu_si512(xb2.qs.as_ptr().add(off).cast::<__m512i>()));
            let p3 = _mm512_dpbusd_epi32(zero512, q512, _mm512_loadu_si512(xb3.qs.as_ptr().add(off).cast::<__m512i>()));
            acc0 = _mm512_add_epi32(acc0, _mm512_mullo_epi32(p0, sc_vec));
            acc1 = _mm512_add_epi32(acc1, _mm512_mullo_epi32(p1, sc_vec));
            acc2 = _mm512_add_epi32(acc2, _mm512_mullo_epi32(p2, sc_vec));
            acc3 = _mm512_add_epi32(acc3, _mm512_mullo_epi32(p3, sc_vec));
        }

        sumf[0] += d * xb0.d * (_mm512_reduce_add_epi32(acc0) as f32) - dmin * xb0.d * (sm0 as f32);
        sumf[1] += d * xb1.d * (_mm512_reduce_add_epi32(acc1) as f32) - dmin * xb1.d * (sm1 as f32);
        sumf[2] += d * xb2.d * (_mm512_reduce_add_epi32(acc2) as f32) - dmin * xb2.d * (sm2 as f32);
        sumf[3] += d * xb3.d * (_mm512_reduce_add_epi32(acc3) as f32) - dmin * xb3.d * (sm3 as f32);
    }
    sumf
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_q6_k_q8_k_4tok_avx512vnni(w: &[u8], xs: [&[BlockQ8K]; 4]) -> [f32; 4] {
    let m_lo = _mm256_set1_epi8(0x0F);
    let m_h = _mm256_set1_epi8(0x03);
    let zero = _mm256_setzero_si256();
    let mut sumf = [0.0f32; 4];
    let nb = xs[0].len();

    #[inline(always)]
    unsafe fn hsum_lo_hi(v: __m256i) -> (i32, i32) {
        let lo128 = _mm256_castsi256_si128(v);
        let hi128 = _mm256_extracti128_si256(v, 1);
        let lo2 = _mm_add_epi32(lo128, _mm_srli_si128(lo128, 8));
        let lo1 = _mm_add_epi32(lo2, _mm_srli_si128(lo2, 4));
        let hi2 = _mm_add_epi32(hi128, _mm_srli_si128(hi128, 8));
        let hi1 = _mm_add_epi32(hi2, _mm_srli_si128(hi2, 4));
        (_mm_cvtsi128_si32(lo1), _mm_cvtsi128_si32(hi1))
    }

    for i in 0..nb {
        let blk = w.as_ptr().add(i * 210);
        if i + 2 < nb {
            _mm_prefetch(w.as_ptr().add((i + 2) * 210).cast::<i8>(), _MM_HINT_T0);
        }
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk.add(208), *blk.add(209)]));
        let mut bsum = [0i32; 4];

        for half in 0..2usize {
            let ql = blk.add(half * 64);
            let qh = blk.add(128 + half * 32);
            let sc = blk.add(192 + half * 8) as *const i8;
            let ql0 = _mm256_loadu_si256(ql.cast::<__m256i>());
            let ql1 = _mm256_loadu_si256(ql.add(32).cast::<__m256i>());
            let qhv = _mm256_loadu_si256(qh.cast::<__m256i>());

            let q1 = _mm256_or_si256(_mm256_and_si256(ql0, m_lo), _mm256_slli_epi16(_mm256_and_si256(qhv, m_h), 4));
            let q2 = _mm256_or_si256(_mm256_and_si256(ql1, m_lo), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m_h), 4));
            let q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m_lo), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m_h), 4));
            let q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m_lo), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m_h), 4));

            let sc0 = *sc.add(0) as i32;
            let sc1 = *sc.add(1) as i32;
            let sc2 = *sc.add(2) as i32;
            let sc3 = *sc.add(3) as i32;
            let sc4 = *sc.add(4) as i32;
            let sc5 = *sc.add(5) as i32;
            let sc6 = *sc.add(6) as i32;
            let sc7 = *sc.add(7) as i32;

            for t in 0..4usize {
                let xb = &xs[t][i];
                let xq = xb.qs.as_ptr().add(half * 128);
                let bs = &xb.bsums[half * 8..half * 8 + 8];
                let (s1a, s1b) = hsum_lo_hi(_mm256_dpbusd_epi32(zero, q1, _mm256_loadu_si256(xq.cast::<__m256i>())));
                let (s2a, s2b) = hsum_lo_hi(_mm256_dpbusd_epi32(zero, q2, _mm256_loadu_si256(xq.add(32).cast::<__m256i>())));
                let (s3a, s3b) = hsum_lo_hi(_mm256_dpbusd_epi32(zero, q3, _mm256_loadu_si256(xq.add(64).cast::<__m256i>())));
                let (s4a, s4b) = hsum_lo_hi(_mm256_dpbusd_epi32(zero, q4, _mm256_loadu_si256(xq.add(96).cast::<__m256i>())));

                bsum[t] += sc0 * (s1a - 32 * bs[0] as i32)
                    + sc1 * (s1b - 32 * bs[1] as i32)
                    + sc2 * (s2a - 32 * bs[2] as i32)
                    + sc3 * (s2b - 32 * bs[3] as i32)
                    + sc4 * (s3a - 32 * bs[4] as i32)
                    + sc5 * (s3b - 32 * bs[5] as i32)
                    + sc6 * (s4a - 32 * bs[6] as i32)
                    + sc7 * (s4b - 32 * bs[7] as i32);
            }
        }
        for t in 0..4usize {
            sumf[t] += d * xs[t][i].d * (bsum[t] as f32);
        }
    }
    sumf
}

#[inline]
pub fn vec_dot_iq2_xxs_q8_k(w: &[u8], x: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            return unsafe { vec_dot_iq2_xxs_q8_k_avx512vnni(w, x) };
        }
    }
    let mut sumf = 0.0f32;
    for (i, xb) in x.iter().enumerate() {
        let blk = &w[i * 66..(i + 1) * 66];
        let d = read_f16_le(&blk[0..2]);
        let qs = &blk[2..66];
        let mut blk_acc = 0i32;
        for ib32 in 0..8 {
            let a0 = read_u32_le(&qs[ib32 * 8..ib32 * 8 + 4]);
            let a1 = read_u32_le(&qs[ib32 * 8 + 4..ib32 * 8 + 8]);
            let sc = (2 * (a1 >> 28) + 1) as i32;
            let idx_b = a0.to_le_bytes();
            let mut dot = 0i32;
            for l in 0..4 {
                let g = IQ2XXS_GRID[idx_b[l] as usize].to_le_bytes();
                let sg = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
                let xq = &xb.qs[ib32 * 32 + l * 8..ib32 * 32 + l * 8 + 8];
                for j in 0..8 {
                    let v = xq[j] as i32;
                    dot += (g[j] as i32) * if (sg & (1 << j)) != 0 { -v } else { v };
                }
            }
            blk_acc += sc * dot;
        }
        sumf += d * 0.125 * xb.d * (blk_acc as f32);
    }
    sumf
}

#[inline]
pub fn vec_dot_iq2_xs_q8_k(w: &[u8], x: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            return unsafe { vec_dot_iq2_xs_q8_k_avx512vnni(w, x) };
        }
    }
    let mut sumf = 0.0f32;
    for (i, xb) in x.iter().enumerate() {
        let blk = &w[i * 74..(i + 1) * 74];
        let d = read_f16_le(&blk[0..2]);
        let qs = &blk[2..66];
        let scales = &blk[66..74];
        let mut blk_acc = 0i32;
        for ib32 in 0..8 {
            let sc = scales[ib32];
            let s0 = (2 * (sc & 0x0F) + 1) as i32;
            let s1 = (2 * (sc >> 4) + 1) as i32;
            let mut d0 = 0i32;
            let mut d1 = 0i32;
            for l in 0..4 {
                let q16 = u16::from_le_bytes([qs[(ib32 * 4 + l) * 2], qs[(ib32 * 4 + l) * 2 + 1]]);
                let g = IQ2XS_GRID[(q16 & 511) as usize].to_le_bytes();
                let sg = KSIGNS_IQ2XS[(q16 >> 9) as usize];
                let xq = &xb.qs[ib32 * 32 + l * 8..ib32 * 32 + l * 8 + 8];
                let mut dd = 0i32;
                for j in 0..8 {
                    let v = xq[j] as i32;
                    dd += (g[j] as i32) * if (sg & (1 << j)) != 0 { -v } else { v };
                }
                if l < 2 { d0 += dd; } else { d1 += dd; }
            }
            blk_acc += s0 * d0 + s1 * d1;
        }
        sumf += d * 0.125 * xb.d * (blk_acc as f32);
    }
    sumf
}

#[inline]
pub fn vec_dot_iq2_s_q8_k(w: &[u8], x: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            return unsafe { vec_dot_iq2_s_q8_k_avx512vnni(w, x) };
        }
    }
    let mut sumf = 0.0f32;
    for (i, xb) in x.iter().enumerate() {
        let blk = &w[i * 82..(i + 1) * 82];
        let d = read_f16_le(&blk[0..2]);
        let qs = &blk[2..34];
        let signs = &blk[34..66];
        let qh = &blk[66..74];
        let scales = &blk[74..82];
        let mut blk_acc = 0i32;
        for ib32 in 0..8 {
            let sc = scales[ib32];
            let s0 = (2 * (sc & 0x0F) + 1) as i32;
            let s1 = (2 * (sc >> 4) + 1) as i32;
            let qhb = qh[ib32] as usize;
            let mut d0 = 0i32;
            let mut d1 = 0i32;
            for l in 0..4 {
                let idx = (qs[ib32 * 4 + l] as usize) | (((qhb >> (2 * l)) & 3) << 8);
                let g = IQ2S_GRID[idx].to_le_bytes();
                let sg = signs[ib32 * 4 + l];
                let xq = &xb.qs[ib32 * 32 + l * 8..ib32 * 32 + l * 8 + 8];
                let mut dd = 0i32;
                for j in 0..8 {
                    let v = xq[j] as i32;
                    dd += (g[j] as i32) * if (sg & (1 << j)) != 0 { -v } else { v };
                }
                if l < 2 { d0 += dd; } else { d1 += dd; }
            }
            blk_acc += s0 * d0 + s1 * d1;
        }
        sumf += d * 0.125 * xb.d * (blk_acc as f32);
    }
    sumf
}

#[inline]
pub fn vec_dot_iq3_xxs_q8_k(w: &[u8], x: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            return unsafe { vec_dot_iq3_xxs_q8_k_avx512vnni(w, x) };
        }
    }
    let mut sumf = 0.0f32;
    for (i, xb) in x.iter().enumerate() {
        let blk = &w[i * 98..(i + 1) * 98];
        let d = read_f16_le(&blk[0..2]);
        let qs = &blk[2..66];
        let ss = &blk[66..98];
        let mut blk_acc = 0i32;
        for ib32 in 0..8 {
            let aux32 = read_u32_le(&ss[ib32 * 4..ib32 * 4 + 4]);
            let sc = (2 * (aux32 >> 28) + 1) as i32;
            let mut dot = 0i32;
            for l in 0..4 {
                let sg = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                let g1 = IQ3XXS_GRID[qs[ib32 * 8 + 2 * l] as usize].to_le_bytes();
                let g2 = IQ3XXS_GRID[qs[ib32 * 8 + 2 * l + 1] as usize].to_le_bytes();
                let xq = &xb.qs[ib32 * 32 + l * 8..ib32 * 32 + l * 8 + 8];
                for j in 0..4 {
                    let v0 = xq[j] as i32;
                    let v1 = xq[j + 4] as i32;
                    dot += (g1[j] as i32) * if (sg & (1 << j)) != 0 { -v0 } else { v0 };
                    dot += (g2[j] as i32) * if (sg & (1 << (j + 4))) != 0 { -v1 } else { v1 };
                }
            }
            blk_acc += sc * dot;
        }
        sumf += d * 0.25 * xb.d * (blk_acc as f32);
    }
    sumf
}

#[inline]
pub fn vec_dot_iq3_s_q8_k(w: &[u8], x: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            return unsafe { vec_dot_iq3_s_q8_k_avx512vnni(w, x) };
        }
    }
    let mut sumf = 0.0f32;
    for (i, xb) in x.iter().enumerate() {
        let blk = &w[i * 110..(i + 1) * 110];
        let d = read_f16_le(&blk[0..2]);
        let qs = &blk[2..66];
        let qh = &blk[66..74];
        let signs = &blk[74..106];
        let scales = &blk[106..110];
        let mut blk_acc = 0i32;
        for ib32 in 0..8 {
            let scb = scales[ib32 / 2];
            let sc = (1 + 2 * (if ib32 & 1 == 0 { scb & 0x0F } else { scb >> 4 })) as i32;
            let qhb = qh[ib32] as usize;
            let mut dot = 0i32;
            for l in 0..4 {
                let i1 = (qs[ib32 * 8 + 2 * l] as usize) | (((qhb >> (2 * l)) & 1) << 8);
                let i2 = (qs[ib32 * 8 + 2 * l + 1] as usize) | (((qhb >> (2 * l + 1)) & 1) << 8);
                let g1 = IQ3S_GRID[i1].to_le_bytes();
                let g2 = IQ3S_GRID[i2].to_le_bytes();
                let sg = signs[ib32 * 4 + l];
                let xq = &xb.qs[ib32 * 32 + l * 8..ib32 * 32 + l * 8 + 8];
                for j in 0..4 {
                    let v0 = xq[j] as i32;
                    let v1 = xq[j + 4] as i32;
                    dot += (g1[j] as i32) * if (sg & (1 << j)) != 0 { -v0 } else { v0 };
                    dot += (g2[j] as i32) * if (sg & (1 << (j + 4))) != 0 { -v1 } else { v1 };
                }
            }
            blk_acc += sc * dot;
        }
        sumf += d * xb.d * (blk_acc as f32);
    }
    sumf
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn hsum256_i32(v: __m256i) -> i32 {
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256(v, 1);
    let s4 = _mm_add_epi32(lo, hi);
    let s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
    let s1 = _mm_add_epi32(s2, _mm_srli_si128(s2, 4));
    _mm_cvtsi128_si32(s1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn hsum256_lo_hi_i32(v: __m256i) -> (i32, i32) {
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256(v, 1);
    let l2 = _mm_add_epi32(lo, _mm_srli_si128(lo, 8));
    let l1 = _mm_add_epi32(l2, _mm_srli_si128(l2, 4));
    let h2 = _mm_add_epi32(hi, _mm_srli_si128(hi, 8));
    let h1 = _mm_add_epi32(h2, _mm_srli_si128(h2, 4));
    (_mm_cvtsi128_si32(l1), _mm_cvtsi128_si32(h1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_q5_k_q8_k_avx512vnni(w: &[u8], x: &[BlockQ8K]) -> f32 {
    let m_lo = _mm256_set1_epi8(0x0F);
    let v16 = _mm256_set1_epi8(16);
    let zero = _mm256_setzero_si256();
    let mut sumf = 0.0f32;
    let nb = x.len();
    for i in 0..nb {
        let blk = w.as_ptr().add(i * 176);
        if i + 2 < nb {
            _mm_prefetch(w.as_ptr().add((i + 2) * 176).cast::<i8>(), _MM_HINT_T0);
        }
        let xb = &x[i];
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let dmin = crate::quant::f16_to_f32(u16::from_le_bytes([*blk.add(2), *blk.add(3)]));
        let scales = std::slice::from_raw_parts(blk.add(4), 12);
        let qh = _mm256_loadu_si256(blk.add(16).cast::<__m256i>());
        let qs = blk.add(48);

        let mut sum_m = 0i32;
        let mut sum_q = 0i32;
        for c in 0..4usize {
            let (sc1, m1) = get_scale_min_k4(c * 2, scales);
            let (sc2, m2) = get_scale_min_k4(c * 2 + 1, scales);
            sum_m += (m1 as i32) * (xb.bsums[c * 4] as i32 + xb.bsums[c * 4 + 1] as i32)
                + (m2 as i32) * (xb.bsums[c * 4 + 2] as i32 + xb.bsums[c * 4 + 3] as i32);

            let qv = _mm256_loadu_si256(qs.add(c * 32).cast::<__m256i>());
            let b1 = _mm256_set1_epi8(1u8.wrapping_shl((c * 2) as u32) as i8);
            let b2 = _mm256_set1_epi8(1u8.wrapping_shl((c * 2 + 1) as u32) as i8);
            let m_h1 = _mm256_test_epi8_mask(qh, b1);
            let m_h2 = _mm256_test_epi8_mask(qh, b2);
            let qlo = _mm256_mask_add_epi8(_mm256_and_si256(qv, m_lo), m_h1, _mm256_and_si256(qv, m_lo), v16);
            let qhi = _mm256_mask_add_epi8(_mm256_and_si256(_mm256_srli_epi16(qv, 4), m_lo), m_h2, _mm256_and_si256(_mm256_srli_epi16(qv, 4), m_lo), v16);

            let xlo = _mm256_loadu_si256(xb.qs.as_ptr().add(c * 64).cast::<__m256i>());
            let xhi = _mm256_loadu_si256(xb.qs.as_ptr().add(c * 64 + 32).cast::<__m256i>());
            sum_q += (sc1 as i32) * hsum256_i32(_mm256_dpbusd_epi32(zero, qlo, xlo))
                + (sc2 as i32) * hsum256_i32(_mm256_dpbusd_epi32(zero, qhi, xhi));
        }
        sumf += d * xb.d * (sum_q as f32) - dmin * xb.d * (sum_m as f32);
    }
    sumf
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_q5_k_q8_k_4tok_avx512vnni(w: &[u8], xs: [&[BlockQ8K]; 4]) -> [f32; 4] {
    let m_lo = _mm256_set1_epi8(0x0F);
    let v16 = _mm256_set1_epi8(16);
    let zero = _mm256_setzero_si256();
    let mut sumf = [0.0f32; 4];
    let nb = xs[0].len();
    for i in 0..nb {
        let blk = w.as_ptr().add(i * 176);
        if i + 2 < nb {
            _mm_prefetch(w.as_ptr().add((i + 2) * 176).cast::<i8>(), _MM_HINT_T0);
        }
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let dmin = crate::quant::f16_to_f32(u16::from_le_bytes([*blk.add(2), *blk.add(3)]));
        let scales = std::slice::from_raw_parts(blk.add(4), 12);
        let qh = _mm256_loadu_si256(blk.add(16).cast::<__m256i>());
        let qs = blk.add(48);

        let mut sum_m = [0i32; 4];
        let mut sum_q = [0i32; 4];
        for c in 0..4usize {
            let (sc1, m1) = get_scale_min_k4(c * 2, scales);
            let (sc2, m2) = get_scale_min_k4(c * 2 + 1, scales);
            let qv = _mm256_loadu_si256(qs.add(c * 32).cast::<__m256i>());
            let b1 = _mm256_set1_epi8(1u8.wrapping_shl((c * 2) as u32) as i8);
            let b2 = _mm256_set1_epi8(1u8.wrapping_shl((c * 2 + 1) as u32) as i8);
            let m_h1 = _mm256_test_epi8_mask(qh, b1);
            let m_h2 = _mm256_test_epi8_mask(qh, b2);
            let qlo = _mm256_mask_add_epi8(_mm256_and_si256(qv, m_lo), m_h1, _mm256_and_si256(qv, m_lo), v16);
            let qhi = _mm256_mask_add_epi8(_mm256_and_si256(_mm256_srli_epi16(qv, 4), m_lo), m_h2, _mm256_and_si256(_mm256_srli_epi16(qv, 4), m_lo), v16);
            for t in 0..4usize {
                let xb = &xs[t][i];
                sum_m[t] += (m1 as i32) * (xb.bsums[c * 4] as i32 + xb.bsums[c * 4 + 1] as i32)
                    + (m2 as i32) * (xb.bsums[c * 4 + 2] as i32 + xb.bsums[c * 4 + 3] as i32);
                let xlo = _mm256_loadu_si256(xb.qs.as_ptr().add(c * 64).cast::<__m256i>());
                let xhi = _mm256_loadu_si256(xb.qs.as_ptr().add(c * 64 + 32).cast::<__m256i>());
                sum_q[t] += (sc1 as i32) * hsum256_i32(_mm256_dpbusd_epi32(zero, qlo, xlo))
                    + (sc2 as i32) * hsum256_i32(_mm256_dpbusd_epi32(zero, qhi, xhi));
            }
        }
        for t in 0..4usize {
            let xd = xs[t][i].d;
            sumf[t] += d * xd * (sum_q[t] as f32) - dmin * xd * (sum_m[t] as f32);
        }
    }
    sumf
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_iq2_xxs_q8_k_avx512vnni(w: &[u8], x: &[BlockQ8K]) -> f32 {
    let zero = _mm256_setzero_si256();
    let mut sumf = 0.0f32;
    let nb = x.len();
    for i in 0..nb {
        let blk = w.as_ptr().add(i * 66);
        if i + 2 < nb {
            _mm_prefetch(w.as_ptr().add((i + 2) * 66).cast::<i8>(), _MM_HINT_T0);
        }
        let xb = &x[i];
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let qs = blk.add(2);
        let mut blk_acc = 0i32;
        for ib32 in 0..8usize {
            let a0 = (qs.add(ib32 * 8) as *const u32).read_unaligned();
            let a1 = (qs.add(ib32 * 8 + 4) as *const u32).read_unaligned();
            let sc = (2 * (a1 >> 28) + 1) as i32;
            let idx = a0.to_le_bytes();
            let gv = _mm256_set_epi64x(
                *IQ2XXS_GRID.get_unchecked(idx[3] as usize) as i64,
                *IQ2XXS_GRID.get_unchecked(idx[2] as usize) as i64,
                *IQ2XXS_GRID.get_unchecked(idx[1] as usize) as i64,
                *IQ2XXS_GRID.get_unchecked(idx[0] as usize) as i64,
            );
            let mask32 = u32::from_le_bytes([
                *KSIGNS_IQ2XS.get_unchecked((a1 & 127) as usize),
                *KSIGNS_IQ2XS.get_unchecked(((a1 >> 7) & 127) as usize),
                *KSIGNS_IQ2XS.get_unchecked(((a1 >> 14) & 127) as usize),
                *KSIGNS_IQ2XS.get_unchecked(((a1 >> 21) & 127) as usize),
            ]);
            let xq = _mm256_loadu_si256(xb.qs.as_ptr().add(ib32 * 32).cast::<__m256i>());
            let xs = _mm256_mask_sub_epi8(xq, mask32, zero, xq);
            blk_acc += sc * hsum256_i32(_mm256_dpbusd_epi32(zero, gv, xs));
        }
        sumf += d * 0.125 * xb.d * (blk_acc as f32);
    }
    sumf
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_iq2_xxs_q8_k_4tok_avx512vnni(w: &[u8], xs: [&[BlockQ8K]; 4]) -> [f32; 4] {
    let zero = _mm256_setzero_si256();
    let mut sumf = [0.0f32; 4];
    let nb = xs[0].len();
    for i in 0..nb {
        let blk = w.as_ptr().add(i * 66);
        if i + 2 < nb {
            _mm_prefetch(w.as_ptr().add((i + 2) * 66).cast::<i8>(), _MM_HINT_T0);
        }
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let qs = blk.add(2);
        let mut blk_acc = [0i32; 4];
        for ib32 in 0..8usize {
            let a0 = (qs.add(ib32 * 8) as *const u32).read_unaligned();
            let a1 = (qs.add(ib32 * 8 + 4) as *const u32).read_unaligned();
            let sc = (2 * (a1 >> 28) + 1) as i32;
            let idx = a0.to_le_bytes();
            let gv = _mm256_set_epi64x(
                *IQ2XXS_GRID.get_unchecked(idx[3] as usize) as i64,
                *IQ2XXS_GRID.get_unchecked(idx[2] as usize) as i64,
                *IQ2XXS_GRID.get_unchecked(idx[1] as usize) as i64,
                *IQ2XXS_GRID.get_unchecked(idx[0] as usize) as i64,
            );
            let mask32 = u32::from_le_bytes([
                *KSIGNS_IQ2XS.get_unchecked((a1 & 127) as usize),
                *KSIGNS_IQ2XS.get_unchecked(((a1 >> 7) & 127) as usize),
                *KSIGNS_IQ2XS.get_unchecked(((a1 >> 14) & 127) as usize),
                *KSIGNS_IQ2XS.get_unchecked(((a1 >> 21) & 127) as usize),
            ]);
            for t in 0..4usize {
                let xq = _mm256_loadu_si256(xs[t][i].qs.as_ptr().add(ib32 * 32).cast::<__m256i>());
                let xsg = _mm256_mask_sub_epi8(xq, mask32, zero, xq);
                blk_acc[t] += sc * hsum256_i32(_mm256_dpbusd_epi32(zero, gv, xsg));
            }
        }
        for t in 0..4usize {
            sumf[t] += d * 0.125 * xs[t][i].d * (blk_acc[t] as f32);
        }
    }
    sumf
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_iq2_xs_q8_k_avx512vnni(w: &[u8], x: &[BlockQ8K]) -> f32 {
    let zero = _mm256_setzero_si256();
    let mut sumf = 0.0f32;
    let nb = x.len();
    for i in 0..nb {
        let blk = w.as_ptr().add(i * 74);
        if i + 2 < nb {
            _mm_prefetch(w.as_ptr().add((i + 2) * 74).cast::<i8>(), _MM_HINT_T0);
        }
        let xb = &x[i];
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let qs = blk.add(2) as *const u16;
        let scales = blk.add(66);
        let mut blk_acc = 0i32;
        for ib32 in 0..8usize {
            let sc = *scales.add(ib32);
            let s0 = (2 * (sc & 0x0F) + 1) as i32;
            let s1 = (2 * (sc >> 4) + 1) as i32;
            let q0 = qs.add(ib32 * 4).read_unaligned();
            let q1 = qs.add(ib32 * 4 + 1).read_unaligned();
            let q2 = qs.add(ib32 * 4 + 2).read_unaligned();
            let q3 = qs.add(ib32 * 4 + 3).read_unaligned();
            let gv = _mm256_set_epi64x(
                *IQ2XS_GRID.get_unchecked((q3 & 511) as usize) as i64,
                *IQ2XS_GRID.get_unchecked((q2 & 511) as usize) as i64,
                *IQ2XS_GRID.get_unchecked((q1 & 511) as usize) as i64,
                *IQ2XS_GRID.get_unchecked((q0 & 511) as usize) as i64,
            );
            let mask32 = u32::from_le_bytes([
                *KSIGNS_IQ2XS.get_unchecked((q0 >> 9) as usize),
                *KSIGNS_IQ2XS.get_unchecked((q1 >> 9) as usize),
                *KSIGNS_IQ2XS.get_unchecked((q2 >> 9) as usize),
                *KSIGNS_IQ2XS.get_unchecked((q3 >> 9) as usize),
            ]);
            let xq = _mm256_loadu_si256(xb.qs.as_ptr().add(ib32 * 32).cast::<__m256i>());
            let xs = _mm256_mask_sub_epi8(xq, mask32, zero, xq);
            let (d0, d1) = hsum256_lo_hi_i32(_mm256_dpbusd_epi32(zero, gv, xs));
            blk_acc += s0 * d0 + s1 * d1;
        }
        sumf += d * 0.125 * xb.d * (blk_acc as f32);
    }
    sumf
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_iq2_xs_q8_k_4tok_avx512vnni(w: &[u8], xs: [&[BlockQ8K]; 4]) -> [f32; 4] {
    let zero = _mm256_setzero_si256();
    let mut sumf = [0.0f32; 4];
    let nb = xs[0].len();
    for i in 0..nb {
        let blk = w.as_ptr().add(i * 74);
        if i + 2 < nb {
            _mm_prefetch(w.as_ptr().add((i + 2) * 74).cast::<i8>(), _MM_HINT_T0);
        }
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let qs = blk.add(2) as *const u16;
        let scales = blk.add(66);
        let mut blk_acc = [0i32; 4];
        for ib32 in 0..8usize {
            let sc = *scales.add(ib32);
            let s0 = (2 * (sc & 0x0F) + 1) as i32;
            let s1 = (2 * (sc >> 4) + 1) as i32;
            let q0 = qs.add(ib32 * 4).read_unaligned();
            let q1 = qs.add(ib32 * 4 + 1).read_unaligned();
            let q2 = qs.add(ib32 * 4 + 2).read_unaligned();
            let q3 = qs.add(ib32 * 4 + 3).read_unaligned();
            let gv = _mm256_set_epi64x(
                *IQ2XS_GRID.get_unchecked((q3 & 511) as usize) as i64,
                *IQ2XS_GRID.get_unchecked((q2 & 511) as usize) as i64,
                *IQ2XS_GRID.get_unchecked((q1 & 511) as usize) as i64,
                *IQ2XS_GRID.get_unchecked((q0 & 511) as usize) as i64,
            );
            let mask32 = u32::from_le_bytes([
                *KSIGNS_IQ2XS.get_unchecked((q0 >> 9) as usize),
                *KSIGNS_IQ2XS.get_unchecked((q1 >> 9) as usize),
                *KSIGNS_IQ2XS.get_unchecked((q2 >> 9) as usize),
                *KSIGNS_IQ2XS.get_unchecked((q3 >> 9) as usize),
            ]);
            for t in 0..4usize {
                let xq = _mm256_loadu_si256(xs[t][i].qs.as_ptr().add(ib32 * 32).cast::<__m256i>());
                let xsg = _mm256_mask_sub_epi8(xq, mask32, zero, xq);
                let (d0, d1) = hsum256_lo_hi_i32(_mm256_dpbusd_epi32(zero, gv, xsg));
                blk_acc[t] += s0 * d0 + s1 * d1;
            }
        }
        for t in 0..4usize {
            sumf[t] += d * 0.125 * xs[t][i].d * (blk_acc[t] as f32);
        }
    }
    sumf
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_iq2_s_q8_k_avx512vnni(w: &[u8], x: &[BlockQ8K]) -> f32 {
    let zero = _mm256_setzero_si256();
    let mut sumf = 0.0f32;
    let nb = x.len();
    for i in 0..nb {
        let blk = w.as_ptr().add(i * 82);
        if i + 2 < nb {
            _mm_prefetch(w.as_ptr().add((i + 2) * 82).cast::<i8>(), _MM_HINT_T0);
        }
        let xb = &x[i];
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let qs = blk.add(2);
        let signs = blk.add(34);
        let qh = blk.add(66);
        let scales = blk.add(74);
        let mut blk_acc = 0i32;
        for ib32 in 0..8usize {
            let sc = *scales.add(ib32);
            let s0 = (2 * (sc & 0x0F) + 1) as i32;
            let s1 = (2 * (sc >> 4) + 1) as i32;
            let qhb = *qh.add(ib32) as usize;
            let i0 = (*qs.add(ib32 * 4) as usize) | ((qhb & 3) << 8);
            let i1 = (*qs.add(ib32 * 4 + 1) as usize) | (((qhb >> 2) & 3) << 8);
            let i2 = (*qs.add(ib32 * 4 + 2) as usize) | (((qhb >> 4) & 3) << 8);
            let i3 = (*qs.add(ib32 * 4 + 3) as usize) | (((qhb >> 6) & 3) << 8);
            let gv = _mm256_set_epi64x(
                *IQ2S_GRID.get_unchecked(i3) as i64,
                *IQ2S_GRID.get_unchecked(i2) as i64,
                *IQ2S_GRID.get_unchecked(i1) as i64,
                *IQ2S_GRID.get_unchecked(i0) as i64,
            );
            let mask32 = (signs.add(ib32 * 4) as *const u32).read_unaligned();
            let xq = _mm256_loadu_si256(xb.qs.as_ptr().add(ib32 * 32).cast::<__m256i>());
            let xs = _mm256_mask_sub_epi8(xq, mask32, zero, xq);
            let (d0, d1) = hsum256_lo_hi_i32(_mm256_dpbusd_epi32(zero, gv, xs));
            blk_acc += s0 * d0 + s1 * d1;
        }
        sumf += d * 0.125 * xb.d * (blk_acc as f32);
    }
    sumf
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_iq2_s_q8_k_4tok_avx512vnni(w: &[u8], xs: [&[BlockQ8K]; 4]) -> [f32; 4] {
    let zero = _mm256_setzero_si256();
    let mut sumf = [0.0f32; 4];
    let nb = xs[0].len();
    for i in 0..nb {
        let blk = w.as_ptr().add(i * 82);
        if i + 2 < nb {
            _mm_prefetch(w.as_ptr().add((i + 2) * 82).cast::<i8>(), _MM_HINT_T0);
        }
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let qs = blk.add(2);
        let signs = blk.add(34);
        let qh = blk.add(66);
        let scales = blk.add(74);
        let mut blk_acc = [0i32; 4];
        for ib32 in 0..8usize {
            let sc = *scales.add(ib32);
            let s0 = (2 * (sc & 0x0F) + 1) as i32;
            let s1 = (2 * (sc >> 4) + 1) as i32;
            let qhb = *qh.add(ib32) as usize;
            let i0 = (*qs.add(ib32 * 4) as usize) | ((qhb & 3) << 8);
            let i1 = (*qs.add(ib32 * 4 + 1) as usize) | (((qhb >> 2) & 3) << 8);
            let i2 = (*qs.add(ib32 * 4 + 2) as usize) | (((qhb >> 4) & 3) << 8);
            let i3 = (*qs.add(ib32 * 4 + 3) as usize) | (((qhb >> 6) & 3) << 8);
            let gv = _mm256_set_epi64x(
                *IQ2S_GRID.get_unchecked(i3) as i64,
                *IQ2S_GRID.get_unchecked(i2) as i64,
                *IQ2S_GRID.get_unchecked(i1) as i64,
                *IQ2S_GRID.get_unchecked(i0) as i64,
            );
            let mask32 = (signs.add(ib32 * 4) as *const u32).read_unaligned();
            for t in 0..4usize {
                let xq = _mm256_loadu_si256(xs[t][i].qs.as_ptr().add(ib32 * 32).cast::<__m256i>());
                let xsg = _mm256_mask_sub_epi8(xq, mask32, zero, xq);
                let (d0, d1) = hsum256_lo_hi_i32(_mm256_dpbusd_epi32(zero, gv, xsg));
                blk_acc[t] += s0 * d0 + s1 * d1;
            }
        }
        for t in 0..4usize {
            sumf[t] += d * 0.125 * xs[t][i].d * (blk_acc[t] as f32);
        }
    }
    sumf
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_iq3_xxs_q8_k_avx512vnni(w: &[u8], x: &[BlockQ8K]) -> f32 {
    let zero = _mm256_setzero_si256();
    let mut sumf = 0.0f32;
    let nb = x.len();
    for i in 0..nb {
        let blk = w.as_ptr().add(i * 98);
        if i + 2 < nb {
            _mm_prefetch(w.as_ptr().add((i + 2) * 98).cast::<i8>(), _MM_HINT_T0);
        }
        let xb = &x[i];
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let qs = blk.add(2);
        let ss = blk.add(66);
        let mut blk_acc = 0i32;
        for ib32 in 0..8usize {
            let aux32 = (ss.add(ib32 * 4) as *const u32).read_unaligned();
            let sc = (2 * (aux32 >> 28) + 1) as i32;
            let q = qs.add(ib32 * 8);
            let gv = _mm256_set_epi32(
                *IQ3XXS_GRID.get_unchecked(*q.add(7) as usize) as i32,
                *IQ3XXS_GRID.get_unchecked(*q.add(6) as usize) as i32,
                *IQ3XXS_GRID.get_unchecked(*q.add(5) as usize) as i32,
                *IQ3XXS_GRID.get_unchecked(*q.add(4) as usize) as i32,
                *IQ3XXS_GRID.get_unchecked(*q.add(3) as usize) as i32,
                *IQ3XXS_GRID.get_unchecked(*q.add(2) as usize) as i32,
                *IQ3XXS_GRID.get_unchecked(*q.add(1) as usize) as i32,
                *IQ3XXS_GRID.get_unchecked(*q.add(0) as usize) as i32,
            );
            let mask32 = u32::from_le_bytes([
                *KSIGNS_IQ2XS.get_unchecked((aux32 & 127) as usize),
                *KSIGNS_IQ2XS.get_unchecked(((aux32 >> 7) & 127) as usize),
                *KSIGNS_IQ2XS.get_unchecked(((aux32 >> 14) & 127) as usize),
                *KSIGNS_IQ2XS.get_unchecked(((aux32 >> 21) & 127) as usize),
            ]);
            let xq = _mm256_loadu_si256(xb.qs.as_ptr().add(ib32 * 32).cast::<__m256i>());
            let xs = _mm256_mask_sub_epi8(xq, mask32, zero, xq);
            blk_acc += sc * hsum256_i32(_mm256_dpbusd_epi32(zero, gv, xs));
        }
        sumf += d * 0.25 * xb.d * (blk_acc as f32);
    }
    sumf
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_iq3_xxs_q8_k_4tok_avx512vnni(w: &[u8], xs: [&[BlockQ8K]; 4]) -> [f32; 4] {
    let zero = _mm256_setzero_si256();
    let mut sumf = [0.0f32; 4];
    let nb = xs[0].len();
    for i in 0..nb {
        let blk = w.as_ptr().add(i * 98);
        if i + 2 < nb {
            _mm_prefetch(w.as_ptr().add((i + 2) * 98).cast::<i8>(), _MM_HINT_T0);
        }
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let qs = blk.add(2);
        let ss = blk.add(66);
        let mut blk_acc = [0i32; 4];
        for ib32 in 0..8usize {
            let aux32 = (ss.add(ib32 * 4) as *const u32).read_unaligned();
            let sc = (2 * (aux32 >> 28) + 1) as i32;
            let q = qs.add(ib32 * 8);
            let gv = _mm256_set_epi32(
                *IQ3XXS_GRID.get_unchecked(*q.add(7) as usize) as i32,
                *IQ3XXS_GRID.get_unchecked(*q.add(6) as usize) as i32,
                *IQ3XXS_GRID.get_unchecked(*q.add(5) as usize) as i32,
                *IQ3XXS_GRID.get_unchecked(*q.add(4) as usize) as i32,
                *IQ3XXS_GRID.get_unchecked(*q.add(3) as usize) as i32,
                *IQ3XXS_GRID.get_unchecked(*q.add(2) as usize) as i32,
                *IQ3XXS_GRID.get_unchecked(*q.add(1) as usize) as i32,
                *IQ3XXS_GRID.get_unchecked(*q.add(0) as usize) as i32,
            );
            let mask32 = u32::from_le_bytes([
                *KSIGNS_IQ2XS.get_unchecked((aux32 & 127) as usize),
                *KSIGNS_IQ2XS.get_unchecked(((aux32 >> 7) & 127) as usize),
                *KSIGNS_IQ2XS.get_unchecked(((aux32 >> 14) & 127) as usize),
                *KSIGNS_IQ2XS.get_unchecked(((aux32 >> 21) & 127) as usize),
            ]);
            for t in 0..4usize {
                let xq = _mm256_loadu_si256(xs[t][i].qs.as_ptr().add(ib32 * 32).cast::<__m256i>());
                let xsg = _mm256_mask_sub_epi8(xq, mask32, zero, xq);
                blk_acc[t] += sc * hsum256_i32(_mm256_dpbusd_epi32(zero, gv, xsg));
            }
        }
        for t in 0..4usize {
            sumf[t] += d * 0.25 * xs[t][i].d * (blk_acc[t] as f32);
        }
    }
    sumf
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_iq3_s_q8_k_avx512vnni(w: &[u8], x: &[BlockQ8K]) -> f32 {
    let zero = _mm256_setzero_si256();
    let mut sumf = 0.0f32;
    let nb = x.len();
    for i in 0..nb {
        let blk = w.as_ptr().add(i * 110);
        if i + 2 < nb {
            _mm_prefetch(w.as_ptr().add((i + 2) * 110).cast::<i8>(), _MM_HINT_T0);
        }
        let xb = &x[i];
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let qs = blk.add(2);
        let qh = blk.add(66);
        let signs = blk.add(74);
        let scales = blk.add(106);
        let mut blk_acc = 0i32;
        for ib32 in 0..8usize {
            let scb = *scales.add(ib32 / 2);
            let sc = (1 + 2 * (if ib32 & 1 == 0 { scb & 0x0F } else { scb >> 4 })) as i32;
            let qhb = *qh.add(ib32) as usize;
            let q = qs.add(ib32 * 8);
            let gv = _mm256_set_epi32(
                *IQ3S_GRID.get_unchecked((*q.add(7) as usize) | (((qhb >> 7) & 1) << 8)) as i32,
                *IQ3S_GRID.get_unchecked((*q.add(6) as usize) | (((qhb >> 6) & 1) << 8)) as i32,
                *IQ3S_GRID.get_unchecked((*q.add(5) as usize) | (((qhb >> 5) & 1) << 8)) as i32,
                *IQ3S_GRID.get_unchecked((*q.add(4) as usize) | (((qhb >> 4) & 1) << 8)) as i32,
                *IQ3S_GRID.get_unchecked((*q.add(3) as usize) | (((qhb >> 3) & 1) << 8)) as i32,
                *IQ3S_GRID.get_unchecked((*q.add(2) as usize) | (((qhb >> 2) & 1) << 8)) as i32,
                *IQ3S_GRID.get_unchecked((*q.add(1) as usize) | (((qhb >> 1) & 1) << 8)) as i32,
                *IQ3S_GRID.get_unchecked((*q.add(0) as usize) | ((qhb & 1) << 8)) as i32,
            );
            let mask32 = (signs.add(ib32 * 4) as *const u32).read_unaligned();
            let xq = _mm256_loadu_si256(xb.qs.as_ptr().add(ib32 * 32).cast::<__m256i>());
            let xs = _mm256_mask_sub_epi8(xq, mask32, zero, xq);
            blk_acc += sc * hsum256_i32(_mm256_dpbusd_epi32(zero, gv, xs));
        }
        sumf += d * xb.d * (blk_acc as f32);
    }
    sumf
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_iq3_s_q8_k_4tok_avx512vnni(w: &[u8], xs: [&[BlockQ8K]; 4]) -> [f32; 4] {
    let zero = _mm256_setzero_si256();
    let mut sumf = [0.0f32; 4];
    let nb = xs[0].len();
    for i in 0..nb {
        let blk = w.as_ptr().add(i * 110);
        if i + 2 < nb {
            _mm_prefetch(w.as_ptr().add((i + 2) * 110).cast::<i8>(), _MM_HINT_T0);
        }
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let qs = blk.add(2);
        let qh = blk.add(66);
        let signs = blk.add(74);
        let scales = blk.add(106);
        let mut blk_acc = [0i32; 4];
        for ib32 in 0..8usize {
            let scb = *scales.add(ib32 / 2);
            let sc = (1 + 2 * (if ib32 & 1 == 0 { scb & 0x0F } else { scb >> 4 })) as i32;
            let qhb = *qh.add(ib32) as usize;
            let q = qs.add(ib32 * 8);
            let gv = _mm256_set_epi32(
                *IQ3S_GRID.get_unchecked((*q.add(7) as usize) | (((qhb >> 7) & 1) << 8)) as i32,
                *IQ3S_GRID.get_unchecked((*q.add(6) as usize) | (((qhb >> 6) & 1) << 8)) as i32,
                *IQ3S_GRID.get_unchecked((*q.add(5) as usize) | (((qhb >> 5) & 1) << 8)) as i32,
                *IQ3S_GRID.get_unchecked((*q.add(4) as usize) | (((qhb >> 4) & 1) << 8)) as i32,
                *IQ3S_GRID.get_unchecked((*q.add(3) as usize) | (((qhb >> 3) & 1) << 8)) as i32,
                *IQ3S_GRID.get_unchecked((*q.add(2) as usize) | (((qhb >> 2) & 1) << 8)) as i32,
                *IQ3S_GRID.get_unchecked((*q.add(1) as usize) | (((qhb >> 1) & 1) << 8)) as i32,
                *IQ3S_GRID.get_unchecked((*q.add(0) as usize) | ((qhb & 1) << 8)) as i32,
            );
            let mask32 = (signs.add(ib32 * 4) as *const u32).read_unaligned();
            for t in 0..4usize {
                let xq = _mm256_loadu_si256(xs[t][i].qs.as_ptr().add(ib32 * 32).cast::<__m256i>());
                let xsg = _mm256_mask_sub_epi8(xq, mask32, zero, xq);
                blk_acc[t] += sc * hsum256_i32(_mm256_dpbusd_epi32(zero, gv, xsg));
            }
        }
        for t in 0..4usize {
            sumf[t] += d * xs[t][i].d * (blk_acc[t] as f32);
        }
    }
    sumf
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_q4_0_q8_0_4rows_avx512vnni(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x: &[BlockQ8_0],
) -> [f32; 4] {
    let m_lo = _mm_set1_epi8(0x0F);
    let zero = _mm256_setzero_si256();
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut sum2 = 0.0f32;
    let mut sum3 = 0.0f32;
    let nb = x.len();
    for i in 0..nb {
        let off = i * 18;
        if i + 4 < nb {
            let po = (i + 4) * 18;
            _mm_prefetch(r0.as_ptr().add(po).cast::<i8>(), _MM_HINT_T0);
            _mm_prefetch(r1.as_ptr().add(po).cast::<i8>(), _MM_HINT_T0);
            _mm_prefetch(r2.as_ptr().add(po).cast::<i8>(), _MM_HINT_T0);
            _mm_prefetch(r3.as_ptr().add(po).cast::<i8>(), _MM_HINT_T0);
        }
        let xb = &x[i];
        let xq = _mm256_loadu_si256(xb.qs.as_ptr().cast::<__m256i>());
        let xd = xb.d;
        let xs8 = 8.0 * xb.s;

        #[inline(always)]
        unsafe fn do_row(
            rp: *const u8,
            xq: __m256i,
            m_lo: __m128i,
            zero: __m256i,
            xd: f32,
            xs8: f32,
        ) -> f32 {
            let d = crate::quant::f16_to_f32(u16::from_le_bytes([*rp, *rp.add(1)]));
            let q = _mm_loadu_si128(rp.add(2).cast::<__m128i>());
            let q_lo = _mm_and_si128(q, m_lo);
            let q_hi = _mm_and_si128(_mm_srli_epi16(q, 4), m_lo);
            let q256 = _mm256_set_m128i(q_hi, q_lo);
            let dot = hsum256_i32(_mm256_dpbusd_epi32(zero, q256, xq));
            d * (xd * (dot as f32) - xs8)
        }

        sum0 += do_row(r0.as_ptr().add(off), xq, m_lo, zero, xd, xs8);
        sum1 += do_row(r1.as_ptr().add(off), xq, m_lo, zero, xd, xs8);
        sum2 += do_row(r2.as_ptr().add(off), xq, m_lo, zero, xd, xs8);
        sum3 += do_row(r3.as_ptr().add(off), xq, m_lo, zero, xd, xs8);
    }
    [sum0, sum1, sum2, sum3]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512vl,avx512vnni,avx2,fma")]
unsafe fn vec_dot_q8_0_q8_0_4tok_avx512vnni(w: &[u8], xs: [&[BlockQ8_0]; 4]) -> [f32; 4] {
    let zero = _mm256_setzero_si256();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let nb = xs[0].len();
    for i in 0..nb {
        let blk = w.as_ptr().add(i * 34);
        let dw = crate::quant::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let w256 = _mm256_loadu_si256(blk.add(2).cast::<__m256i>());
        let aw = _mm256_sign_epi8(w256, w256);

        let x0 = _mm256_loadu_si256(xs[0][i].qs.as_ptr().cast::<__m256i>());
        let x1 = _mm256_loadu_si256(xs[1][i].qs.as_ptr().cast::<__m256i>());
        let x2 = _mm256_loadu_si256(xs[2][i].qs.as_ptr().cast::<__m256i>());
        let x3 = _mm256_loadu_si256(xs[3][i].qs.as_ptr().cast::<__m256i>());

        let p0 = _mm256_dpbusd_epi32(zero, aw, _mm256_sign_epi8(x0, w256));
        let p1 = _mm256_dpbusd_epi32(zero, aw, _mm256_sign_epi8(x1, w256));
        let p2 = _mm256_dpbusd_epi32(zero, aw, _mm256_sign_epi8(x2, w256));
        let p3 = _mm256_dpbusd_epi32(zero, aw, _mm256_sign_epi8(x3, w256));

        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(dw * xs[0][i].d), _mm256_cvtepi32_ps(p0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(dw * xs[1][i].d), _mm256_cvtepi32_ps(p1), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_set1_ps(dw * xs[2][i].d), _mm256_cvtepi32_ps(p2), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_set1_ps(dw * xs[3][i].d), _mm256_cvtepi32_ps(p3), acc3);
    }
    let hsum = |a: __m256| {
        let hi = _mm256_extractf128_ps(a, 1);
        let lo = _mm256_castps256_ps128(a);
        let s128 = _mm_add_ps(lo, hi);
        let s64 = _mm_add_ps(s128, _mm_movehdup_ps(s128));
        let s32 = _mm_add_ss(s64, _mm_movehl_ps(s64, s64));
        _mm_cvtss_f32(s32)
    };
    [hsum(acc0), hsum(acc1), hsum(acc2), hsum(acc3)]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn vec_dot_bf16_4tok_avx512(w_bytes: &[u8], xs: [&[f32]; 4]) -> [f32; 4] {
    let n = xs[0].len();
    let wp = w_bytes.as_ptr();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let wv = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(wp.add(i * 2).cast::<__m256i>())),
            16,
        ));
        acc0 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(xs[0].as_ptr().add(i)), acc0);
        acc1 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(xs[1].as_ptr().add(i)), acc1);
        acc2 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(xs[2].as_ptr().add(i)), acc2);
        acc3 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(xs[3].as_ptr().add(i)), acc3);
        i += 16;
    }
    let mut res = [
        _mm512_reduce_add_ps(acc0),
        _mm512_reduce_add_ps(acc1),
        _mm512_reduce_add_ps(acc2),
        _mm512_reduce_add_ps(acc3),
    ];
    while i < n {
        let wv = bf16_to_f32(u16::from_le_bytes([*wp.add(i * 2), *wp.add(i * 2 + 1)]));
        for t in 0..4 {
            res[t] += wv * xs[t][i];
        }
        i += 1;
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{dequantize_row, f32_to_f16, quantize_row_q8_0, quantize_row_q8_k, QK8_0, QK_K};

    fn pseudo_vec(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((s >> 33) as f32) / (u32::MAX as f32);
                u * 2.0 - 1.0
            })
            .collect()
    }

    fn pseudo_bytes(n: usize, seed: u64) -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
                (s >> 24) as u8
            })
            .collect()
    }

    fn verify_quant_dot(ty: GgmlType) {
        let n = 512usize;
        let x = pseudo_vec(n, 42);
        let nb = n / ty.block_size();
        let mut w = pseudo_bytes(nb * ty.type_size(), 1337);
        // Set valid finite f16 scales in every block so dequant never hits NaN/Inf
        let scale_bits = f32_to_f16(0.05).to_le_bytes();
        let min_bits = f32_to_f16(0.02).to_le_bytes();
        for b in 0..nb {
            let off = b * ty.type_size();
            match ty {
                GgmlType::Q2_0 | GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q8_0 | GgmlType::IQ1S => {
                    w[off..off + 2].copy_from_slice(&scale_bits);
                }
                GgmlType::Q4_1 | GgmlType::Q5_1 | GgmlType::Q4K | GgmlType::Q5K => {
                    w[off..off + 2].copy_from_slice(&scale_bits);
                    w[off + 2..off + 4].copy_from_slice(&min_bits);
                }
                GgmlType::Q2K => {
                    w[off + 80..off + 82].copy_from_slice(&scale_bits);
                    w[off + 82..off + 84].copy_from_slice(&min_bits);
                }
                GgmlType::Q3K => {
                    w[off + 108..off + 110].copy_from_slice(&scale_bits);
                }
                GgmlType::Q6K => {
                    w[off + 208..off + 210].copy_from_slice(&scale_bits);
                }
                _ => {}
            }
        }

        let mut deq = vec![0.0f32; n];
        dequantize_row(ty, &w, &mut deq).unwrap();
        let ref_dot = dot_f32_slices(&deq, &x);

        let mut q8_0 = vec![BlockQ8_0::default(); n / QK8_0];
        let mut q8_k = vec![BlockQ8K::default(); n / QK_K];
        quantize_row_q8_0(&x, &mut q8_0);
        quantize_row_q8_k(&x, &mut q8_k);

        let inp = QuantInput {
            f32: &x,
            q8_0: &q8_0,
            q8_k: &q8_k,
        };
        let got = vec_dot_row(ty, &w, inp);
        let (g0, g1) = vec_dot_2rows(ty, &w, &w, inp);
        assert!(
            (g0 - got).abs() < 1e-4 && (g1 - got).abs() < 1e-4,
            "{ty:?}: 2rows mismatch ({g0}, {g1}) vs {got}"
        );
        let rel_err = (got - ref_dot).abs() / ref_dot.abs().max(1.0);
        assert!(
            rel_err < 0.02,
            "{ty:?}: got={got}, ref={ref_dot}, rel_err={rel_err}"
        );
    }

    #[test]
    fn test_all_quant_simd_kernels() {
        for ty in [
            GgmlType::Q2_0,
            GgmlType::Q4_0,
            GgmlType::Q4_1,
            GgmlType::Q5_0,
            GgmlType::Q5_1,
            GgmlType::Q8_0,
            GgmlType::Q2K,
            GgmlType::Q3K,
            GgmlType::Q4K,
            GgmlType::Q5K,
            GgmlType::Q6K,
            GgmlType::IQ1S,
        ] {
            verify_quant_dot(ty);
        }
    }

    #[test]
    fn test_f16_simd_dot_and_axpy() {
        let a = pseudo_vec(133, 7);
        let b = pseudo_vec(133, 9);
        let a_f16: Vec<u16> = a.iter().map(|&v| f32_to_f16(v)).collect();
        let ref_dot: f32 = a_f16
            .iter()
            .zip(&b)
            .map(|(&h, &v)| crate::quant::f16_to_f32(h) * v)
            .sum();
        let got = dot_f16_f32(&a_f16, &b);
        assert!((got - ref_dot).abs() < 1e-3, "got={got} ref={ref_dot}");

        let mut dst = vec![1.0f32; 133];
        axpy_f16(&mut dst, &a_f16, 0.5);
        for i in 0..133 {
            let exp = 1.0 + 0.5 * crate::quant::f16_to_f32(a_f16[i]);
            assert!((dst[i] - exp).abs() < 1e-4);
        }
    }
}
