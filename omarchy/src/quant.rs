//! GGML quantization formats, IEEE-754 f16/bf16 conversion, row dequantization
//! (for embeddings & norms), and fast runtime activation quantization (Q8_0 & Q8_K).

use crate::gguf::GgmlType;
use crate::iq1s_grid::IQ1S_GRID;
use crate::iq_grids::{
    IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS, KVALUES_IQ4NL,
};

pub const QK2_0: usize = 64;
pub const QK4_0: usize = 32;
pub const QK4_1: usize = 32;
pub const QK5_0: usize = 32;
pub const QK5_1: usize = 32;
pub const QK8_0: usize = 32;
pub const QK_K: usize = 256;
pub const IQ1S_DELTA: f32 = 0.125;

/// Runtime quantized activation block (32 weights) for Q4_0 / Q4_1 / Q5_0 / Q5_1 / Q8_0 matvec.
/// Stores `d` in f32 and precomputed block sum `s` for fast zero-overhead dot products.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct BlockQ8_0 {
    pub d: f32,
    pub s: f32,
    pub qs: [i8; 32],
}

impl Default for BlockQ8_0 {
    fn default() -> Self {
        Self {
            d: 0.0,
            s: 0.0,
            qs: [0; 32],
        }
    }
}

/// Runtime quantized activation block (256 weights) for K-quant (Q2_K..Q6_K) matvec.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct BlockQ8K {
    pub d: f32,
    pub qs: [i8; 256],
    pub bsums: [i16; 16],
}

impl Default for BlockQ8K {
    fn default() -> Self {
        Self {
            d: 0.0,
            qs: [0; 256],
            bsums: [0; 16],
        }
    }
}

/// IEEE-754 binary16 -> binary32 conversion (exact for normals, subnormals, zero, inf, NaN).
#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        let out: f32;
        unsafe {
            core::arch::asm!(
                "fmov {v:s}, {h:w}",
                "fcvt {v:s}, {v:h}",
                h = in(reg) h as u32,
                v = lateout(vreg) out,
                options(pure, nomem, nostack)
            );
        }
        return out;
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let sign = ((h as u32) & 0x8000) << 16;
        let exp = ((h >> 10) & 0x1F) as u32;
        let mant = (h & 0x03FF) as u32;

        let bits = if exp == 0 {
            if mant == 0 {
                sign
            } else {
                // Subnormal f16 -> normal f32
                let mut m = mant;
                let mut e = 127 - 14;
                while (m & 0x0400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x03FF;
                sign | (e << 23) | (m << 13)
            }
        } else if exp == 31 {
            sign | 0x7F80_0000 | (mant << 13)
        } else {
            sign | ((exp + (127 - 15)) << 23) | (mant << 13)
        };
        f32::from_bits(bits)
    }
}

/// IEEE-754 binary32 -> binary16 conversion with round-to-nearest-even.
#[inline(always)]
pub fn f32_to_f16(v: f32) -> u16 {
    #[cfg(target_arch = "aarch64")]
    {
        let bits: u32;
        unsafe {
            core::arch::asm!(
                "fcvt {tmp:h}, {inp:s}",
                "fmov {out:w}, {tmp:s}",
                inp = in(vreg) v,
                tmp = lateout(vreg) _,
                out = lateout(reg) bits,
                options(pure, nomem, nostack)
            );
        }
        return bits as u16;
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let mant = bits & 0x007F_FFFF;

        if exp == 255 {
            // Inf or NaN
            let m = if mant != 0 {
                ((mant >> 13) as u16) | 1
            } else {
                0
            };
            return sign | 0x7C00 | m;
        }

        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            return sign | 0x7C00; // Overflow -> Inf
        }
        if new_exp <= 0 {
            if new_exp < -10 {
                return sign; // Underflow -> 0
            }
            let m = (mant | 0x0080_0000) >> (1 - new_exp + 13);
            return sign | (m as u16);
        }

        // Round to nearest even
        let round_bit = 1u32 << 12;
        let mut rounded = mant + round_bit - 1 + ((mant >> 13) & 1);
        let mut e = new_exp as u32;
        if rounded >= 0x0080_0000 {
            rounded = 0;
            e += 1;
            if e >= 31 {
                return sign | 0x7C00;
            }
        }
        sign | ((e as u16) << 10) | ((rounded >> 13) as u16)
    }
}

#[inline(always)]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline(always)]
pub fn read_f16_le(bytes: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]))
}

#[inline(always)]
pub fn read_u32_le(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// Unpack 6-bit scale and min for Q4_K / Q5_K sub-block `j` (`0..8`).
#[inline(always)]
pub fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Quantize f32 activation vector into `BlockQ8_0` blocks (32 elements per block).
pub fn quantize_row_q8_0(x: &[f32], out: &mut [BlockQ8_0]) {
    debug_assert_eq!(x.len(), out.len() * QK8_0);
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { quantize_row_q8_0_neon(x, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            unsafe { quantize_row_q8_0_avx512(x, out) };
            return;
        }
    }
    #[allow(unreachable_code)]
    for (blk, chunk) in out.iter_mut().zip(x.chunks_exact(QK8_0)) {
        let mut amax = 0.0f32;
        for &v in chunk {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        if amax == 0.0 {
            blk.d = 0.0;
            blk.s = 0.0;
            blk.qs = [0; 32];
            continue;
        }
        let d = amax / 127.0;
        let id = 127.0 / amax;
        let mut sum_q = 0i32;
        for (dst, &v) in blk.qs.iter_mut().zip(chunk.iter()) {
            let q = (v * id).round() as i32;
            let qc = q.clamp(-127, 127) as i8;
            *dst = qc;
            sum_q += qc as i32;
        }
        blk.d = d;
        blk.s = d * (sum_q as f32);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn quantize_row_q8_0_neon(x: &[f32], out: &mut [BlockQ8_0]) {
    use std::arch::aarch64::*;
    let nb = out.len();
    let xp = x.as_ptr();
    let op = out.as_mut_ptr();

    for i in 0..nb {
        let p = xp.add(i * 32);
        let v0 = vld1q_f32(p);
        let v1 = vld1q_f32(p.add(4));
        let v2 = vld1q_f32(p.add(8));
        let v3 = vld1q_f32(p.add(12));
        let v4 = vld1q_f32(p.add(16));
        let v5 = vld1q_f32(p.add(20));
        let v6 = vld1q_f32(p.add(24));
        let v7 = vld1q_f32(p.add(28));

        let m0 = vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1));
        let m1 = vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3));
        let m2 = vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5));
        let m3 = vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7));
        let m01 = vmaxq_f32(m0, m1);
        let m23 = vmaxq_f32(m2, m3);
        let amax = vmaxvq_f32(vmaxq_f32(m01, m23));

        let blk = &mut *op.add(i);
        if amax == 0.0 {
            blk.d = 0.0;
            blk.s = 0.0;
            blk.qs = [0; 32];
            continue;
        }
        let d = amax / 127.0;
        let idv = vdupq_n_f32(127.0 / amax);

        let i0 = vcvtnq_s32_f32(vmulq_f32(v0, idv));
        let i1 = vcvtnq_s32_f32(vmulq_f32(v1, idv));
        let i2 = vcvtnq_s32_f32(vmulq_f32(v2, idv));
        let i3 = vcvtnq_s32_f32(vmulq_f32(v3, idv));
        let i4 = vcvtnq_s32_f32(vmulq_f32(v4, idv));
        let i5 = vcvtnq_s32_f32(vmulq_f32(v5, idv));
        let i6 = vcvtnq_s32_f32(vmulq_f32(v6, idv));
        let i7 = vcvtnq_s32_f32(vmulq_f32(v7, idv));

        let s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
        let s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
        let s45 = vcombine_s16(vqmovn_s32(i4), vqmovn_s32(i5));
        let s67 = vcombine_s16(vqmovn_s32(i6), vqmovn_s32(i7));

        let b0 = vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23));
        let b1 = vcombine_s8(vqmovn_s16(s45), vqmovn_s16(s67));

        vst1q_s8(blk.qs.as_mut_ptr(), b0);
        vst1q_s8(blk.qs.as_mut_ptr().add(16), b1);

        let sum_q = (vaddlvq_s8(b0) as i32) + (vaddlvq_s8(b1) as i32);
        blk.d = d;
        blk.s = d * (sum_q as f32);
    }
}

/// Quantize f32 activation vector into `BlockQ8K` blocks (256 elements per block).
pub fn quantize_row_q8_k(x: &[f32], out: &mut [BlockQ8K]) {
    debug_assert_eq!(x.len(), out.len() * QK_K);
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { quantize_row_q8_k_neon(x, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            unsafe { quantize_row_q8_k_avx512(x, out) };
            return;
        }
    }
    #[allow(unreachable_code)]
    for (blk, chunk) in out.iter_mut().zip(x.chunks_exact(QK_K)) {
        let mut amax = 0.0f32;
        let mut max_val = 0.0f32;
        for &v in chunk {
            let a = v.abs();
            if a > amax {
                amax = a;
                max_val = v;
            }
        }
        if amax == 0.0 {
            blk.d = 0.0;
            blk.qs = [0; 256];
            blk.bsums = [0; 16];
            continue;
        }
        let iscale = -127.0 / max_val;
        blk.d = 1.0 / iscale;
        for (b_idx, sub) in chunk.chunks_exact(16).enumerate() {
            let mut sum = 0i16;
            let base = b_idx * 16;
            for j in 0..16 {
                let q = (sub[j] * iscale).round() as i32;
                let qc = q.clamp(-128, 127) as i8;
                blk.qs[base + j] = qc;
                sum += qc as i16;
            }
            blk.bsums[b_idx] = sum;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn quantize_row_q8_k_neon(x: &[f32], out: &mut [BlockQ8K]) {
    use std::arch::aarch64::*;
    let nb = out.len();
    let xp = x.as_ptr();
    let op = out.as_mut_ptr();

    for i in 0..nb {
        let base = xp.add(i * 256);
        let mut vmax0 = vld1q_f32(base);
        let mut vmin0 = vmax0;
        let mut vmax1 = vld1q_f32(base.add(4));
        let mut vmin1 = vmax1;
        let mut vmax2 = vld1q_f32(base.add(8));
        let mut vmin2 = vmax2;
        let mut vmax3 = vld1q_f32(base.add(12));
        let mut vmin3 = vmax3;
        let mut j = 16usize;
        while j < 256 {
            let a0 = vld1q_f32(base.add(j));
            let a1 = vld1q_f32(base.add(j + 4));
            let a2 = vld1q_f32(base.add(j + 8));
            let a3 = vld1q_f32(base.add(j + 12));
            vmax0 = vmaxq_f32(vmax0, a0);
            vmin0 = vminq_f32(vmin0, a0);
            vmax1 = vmaxq_f32(vmax1, a1);
            vmin1 = vminq_f32(vmin1, a1);
            vmax2 = vmaxq_f32(vmax2, a2);
            vmin2 = vminq_f32(vmin2, a2);
            vmax3 = vmaxq_f32(vmax3, a3);
            vmin3 = vminq_f32(vmin3, a3);
            j += 16;
        }
        let max_v = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vmax0, vmax1), vmaxq_f32(vmax2, vmax3)));
        let min_v = vminvq_f32(vminq_f32(vminq_f32(vmin0, vmin1), vminq_f32(vmin2, vmin3)));
        let max_val = if max_v >= -min_v { max_v } else { min_v };

        let blk = &mut *op.add(i);
        if max_val == 0.0 {
            blk.d = 0.0;
            blk.qs = [0; 256];
            blk.bsums = [0; 16];
            continue;
        }
        let iscale = -127.0 / max_val;
        blk.d = 1.0 / iscale;
        let isv = vdupq_n_f32(iscale);

        for b_idx in 0..16 {
            let p = base.add(b_idx * 16);
            let i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p), isv));
            let i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p.add(4)), isv));
            let i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p.add(8)), isv));
            let i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p.add(12)), isv));
            let s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            let s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            let b = vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23));
            vst1q_s8(blk.qs.as_mut_ptr().add(b_idx * 16), b);
            blk.bsums[b_idx] = vaddlvq_s8(b);
        }
    }
}

/// Dequantize a single row of any supported GGML type into `out` (`len == n_elements`).
/// Used for token embedding lookup, 1D norm weights, bias loading, and numerical verification.
pub fn dequantize_row(ty: GgmlType, src: &[u8], out: &mut [f32]) -> Result<(), String> {
    let n = out.len();
    match ty {
        GgmlType::F32 => {
            for (dst, b) in out.iter_mut().zip(src.chunks_exact(4)) {
                *dst = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
        }
        GgmlType::F16 => {
            for (dst, b) in out.iter_mut().zip(src.chunks_exact(2)) {
                *dst = read_f16_le(b);
            }
        }
        GgmlType::BF16 => {
            for (dst, b) in out.iter_mut().zip(src.chunks_exact(2)) {
                *dst = bf16_to_f32(u16::from_le_bytes([b[0], b[1]]));
            }
        }
        GgmlType::Q2_0 => {
            let nb = n / QK2_0;
            for i in 0..nb {
                let blk = &src[i * 18..(i + 1) * 18];
                let d = read_f16_le(&blk[0..2]);
                let qs = &blk[2..18];
                let dst = &mut out[i * QK2_0..(i + 1) * QK2_0];
                for j in 0..QK2_0 {
                    let q = (qs[j / 4] >> ((j % 4) * 2)) & 0x03;
                    dst[j] = (q as i32 - 1) as f32 * d;
                }
            }
        }
        GgmlType::IQ1S => {
            let nb = n / QK_K;
            for i in 0..nb {
                let blk = &src[i * 50..(i + 1) * 50];
                let d = read_f16_le(&blk[0..2]);
                let qs = &blk[2..34];
                let qh_bytes = &blk[34..50];
                let mut y_idx = i * QK_K;
                for ib in 0..8 {
                    let qh = u16::from_le_bytes([qh_bytes[ib * 2], qh_bytes[ib * 2 + 1]]);
                    let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
                    let delta = if (qh & 0x8000) != 0 {
                        -IQ1S_DELTA
                    } else {
                        IQ1S_DELTA
                    };
                    for l in 0..4 {
                        let idx = (qs[ib * 4 + l] as usize) | ((((qh >> (3 * l)) & 7) as usize) << 8);
                        let grid_bytes = IQ1S_GRID[idx].to_le_bytes();
                        for &gb in &grid_bytes {
                            out[y_idx] = dl * ((gb as i8) as f32 + delta);
                            y_idx += 1;
                        }
                    }
                }
            }
        }
        GgmlType::Q4_0 => {
            let nb = n / QK4_0;
            for i in 0..nb {
                let blk = &src[i * 18..(i + 1) * 18];
                let d = read_f16_le(&blk[0..2]);
                let qs = &blk[2..18];
                let dst = &mut out[i * 32..(i + 1) * 32];
                for j in 0..16 {
                    let b = qs[j];
                    dst[j] = ((b & 0x0F) as i32 - 8) as f32 * d;
                    dst[j + 16] = ((b >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
        GgmlType::Q4_1 => {
            let nb = n / QK4_1;
            for i in 0..nb {
                let blk = &src[i * 20..(i + 1) * 20];
                let d = read_f16_le(&blk[0..2]);
                let m = read_f16_le(&blk[2..4]);
                let qs = &blk[4..20];
                let dst = &mut out[i * 32..(i + 1) * 32];
                for j in 0..16 {
                    let b = qs[j];
                    dst[j] = (b & 0x0F) as f32 * d + m;
                    dst[j + 16] = (b >> 4) as f32 * d + m;
                }
            }
        }
        GgmlType::Q5_0 => {
            let nb = n / QK5_0;
            for i in 0..nb {
                let blk = &src[i * 22..(i + 1) * 22];
                let d = read_f16_le(&blk[0..2]);
                let qh = read_u32_le(&blk[2..6]);
                let qs = &blk[6..22];
                let dst = &mut out[i * 32..(i + 1) * 32];
                for j in 0..16 {
                    let b = qs[j];
                    let xh0 = ((qh >> j) & 1) << 4;
                    let xh1 = ((qh >> (j + 16)) & 1) << 4;
                    dst[j] = (((b & 0x0F) as u32 | xh0) as i32 - 16) as f32 * d;
                    dst[j + 16] = (((b >> 4) as u32 | xh1) as i32 - 16) as f32 * d;
                }
            }
        }
        GgmlType::Q5_1 => {
            let nb = n / QK5_1;
            for i in 0..nb {
                let blk = &src[i * 24..(i + 1) * 24];
                let d = read_f16_le(&blk[0..2]);
                let m = read_f16_le(&blk[2..4]);
                let qh = read_u32_le(&blk[4..8]);
                let qs = &blk[8..24];
                let dst = &mut out[i * 32..(i + 1) * 32];
                for j in 0..16 {
                    let b = qs[j];
                    let xh0 = ((qh >> j) & 1) << 4;
                    let xh1 = ((qh >> (j + 16)) & 1) << 4;
                    dst[j] = ((b & 0x0F) as u32 | xh0) as f32 * d + m;
                    dst[j + 16] = ((b >> 4) as u32 | xh1) as f32 * d + m;
                }
            }
        }
        GgmlType::Q8_0 => {
            let nb = n / QK8_0;
            for i in 0..nb {
                let blk = &src[i * 34..(i + 1) * 34];
                let d = read_f16_le(&blk[0..2]);
                let qs = &blk[2..34];
                let dst = &mut out[i * 32..(i + 1) * 32];
                for j in 0..32 {
                    dst[j] = (qs[j] as i8) as f32 * d;
                }
            }
        }
        GgmlType::Q2K => {
            let nb = n / QK_K;
            for i in 0..nb {
                let blk = &src[i * 84..(i + 1) * 84];
                let scales = &blk[0..16];
                let qs = &blk[16..80];
                let d = read_f16_le(&blk[80..82]);
                let dmin = read_f16_le(&blk[82..84]);
                let mut y_idx = i * QK_K;
                let mut is = 0usize;
                for half in 0..2 {
                    let q = &qs[half * 32..(half + 1) * 32];
                    for shift in [0u8, 2, 4, 6] {
                        let sc = scales[is];
                        let dl = d * (sc & 0x0F) as f32;
                        let ml = dmin * (sc >> 4) as f32;
                        is += 1;
                        for l in 0..16 {
                            out[y_idx] = dl * ((q[l] >> shift) & 3) as f32 - ml;
                            y_idx += 1;
                        }
                        let sc = scales[is];
                        let dl = d * (sc & 0x0F) as f32;
                        let ml = dmin * (sc >> 4) as f32;
                        is += 1;
                        for l in 0..16 {
                            out[y_idx] = dl * ((q[l + 16] >> shift) & 3) as f32 - ml;
                            y_idx += 1;
                        }
                    }
                }
            }
        }
        GgmlType::Q3K => {
            let nb = n / QK_K;
            for i in 0..nb {
                let blk = &src[i * 110..(i + 1) * 110];
                let hmask = &blk[0..32];
                let qs = &blk[32..96];
                let scales_raw = &blk[96..108];
                let d_all = read_f16_le(&blk[108..110]);

                const KMASK1: u32 = 0x0303_0303;
                const KMASK2: u32 = 0x0F0F_0F0F;
                let a0 = read_u32_le(&scales_raw[0..4]);
                let a1 = read_u32_le(&scales_raw[4..8]);
                let tmp = read_u32_le(&scales_raw[8..12]);
                let w0 = (a0 & KMASK2) | ((tmp & KMASK1) << 4);
                let w1 = (a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
                let w2 = ((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
                let w3 = ((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
                let mut scales = [0i8; 16];
                for (k, word) in [w0, w1, w2, w3].into_iter().enumerate() {
                    let bs = word.to_le_bytes();
                    for j in 0..4 {
                        scales[k * 4 + j] = (bs[j] as i32 - 32) as i8;
                    }
                }

                let mut y_idx = i * QK_K;
                let mut is = 0usize;
                let mut m = 1u8;
                for half in 0..2 {
                    let q = &qs[half * 32..(half + 1) * 32];
                    for shift in [0u8, 2, 4, 6] {
                        let dl = d_all * (scales[is] as f32);
                        is += 1;
                        for l in 0..16 {
                            let qv = ((q[l] >> shift) & 3) as i32
                                - if (hmask[l] & m) != 0 { 0 } else { 4 };
                            out[y_idx] = dl * (qv as f32);
                            y_idx += 1;
                        }
                        let dl = d_all * (scales[is] as f32);
                        is += 1;
                        for l in 0..16 {
                            let qv = ((q[l + 16] >> shift) & 3) as i32
                                - if (hmask[l + 16] & m) != 0 { 0 } else { 4 };
                            out[y_idx] = dl * (qv as f32);
                            y_idx += 1;
                        }
                        m = m.wrapping_shl(1);
                    }
                }
            }
        }
        GgmlType::Q4K => {
            let nb = n / QK_K;
            for i in 0..nb {
                let blk = &src[i * 144..(i + 1) * 144];
                let d = read_f16_le(&blk[0..2]);
                let dmin = read_f16_le(&blk[2..4]);
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let mut y_idx = i * QK_K;
                for c in 0..4 {
                    let q = &qs[c * 32..(c + 1) * 32];
                    let (sc1, m1) = get_scale_min_k4(c * 2, scales);
                    let (sc2, m2) = get_scale_min_k4(c * 2 + 1, scales);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    for l in 0..32 {
                        out[y_idx + l] = d1 * (q[l] & 0x0F) as f32 - min1;
                    }
                    for l in 0..32 {
                        out[y_idx + 32 + l] = d2 * (q[l] >> 4) as f32 - min2;
                    }
                    y_idx += 64;
                }
            }
        }
        GgmlType::Q5K => {
            let nb = n / QK_K;
            for i in 0..nb {
                let blk = &src[i * 176..(i + 1) * 176];
                let d = read_f16_le(&blk[0..2]);
                let dmin = read_f16_le(&blk[2..4]);
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let mut y_idx = i * QK_K;
                let mut u1 = 1u8;
                let mut u2 = 2u8;
                for c in 0..4 {
                    let q = &qs[c * 32..(c + 1) * 32];
                    let (sc1, m1) = get_scale_min_k4(c * 2, scales);
                    let (sc2, m2) = get_scale_min_k4(c * 2 + 1, scales);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    for l in 0..32 {
                        let hi = if (qh[l] & u1) != 0 { 16 } else { 0 };
                        out[y_idx + l] = d1 * ((q[l] & 0x0F) + hi) as f32 - min1;
                    }
                    for l in 0..32 {
                        let hi = if (qh[l] & u2) != 0 { 16 } else { 0 };
                        out[y_idx + 32 + l] = d2 * ((q[l] >> 4) + hi) as f32 - min2;
                    }
                    y_idx += 64;
                    u1 = u1.wrapping_shl(2);
                    u2 = u2.wrapping_shl(2);
                }
            }
        }
        GgmlType::Q6K => {
            let nb = n / QK_K;
            for i in 0..nb {
                let blk = &src[i * 210..(i + 1) * 210];
                let ql_all = &blk[0..128];
                let qh_all = &blk[128..192];
                let sc_all = &blk[192..208];
                let d = read_f16_le(&blk[208..210]);
                for half in 0..2 {
                    let ql = &ql_all[half * 64..(half + 1) * 64];
                    let qh = &qh_all[half * 32..(half + 1) * 32];
                    let sc = &sc_all[half * 8..(half + 1) * 8];
                    let dst = &mut out[i * QK_K + half * 128..i * QK_K + (half + 1) * 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) as i8) - 32;
                        let q2 = (((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i8) - 32;
                        let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8) - 32;
                        let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8) - 32;
                        dst[l] = d * (sc[is] as i8) as f32 * (q1 as f32);
                        dst[l + 32] = d * (sc[is + 2] as i8) as f32 * (q2 as f32);
                        dst[l + 64] = d * (sc[is + 4] as i8) as f32 * (q3 as f32);
                        dst[l + 96] = d * (sc[is + 6] as i8) as f32 * (q4 as f32);
                    }
                }
            }
        }
        GgmlType::IQ4NL => {
            let nb = n / 32;
            for i in 0..nb {
                let blk = &src[i * 18..(i + 1) * 18];
                let d = read_f16_le(&blk[0..2]);
                let qs = &blk[2..18];
                let dst = &mut out[i * 32..(i + 1) * 32];
                for j in 0..16 {
                    let b = qs[j];
                    dst[j] = d * (KVALUES_IQ4NL[(b & 0x0F) as usize] as f32);
                    dst[j + 16] = d * (KVALUES_IQ4NL[(b >> 4) as usize] as f32);
                }
            }
        }
        GgmlType::IQ4XS => {
            let nb = n / QK_K;
            for i in 0..nb {
                let blk = &src[i * 136..(i + 1) * 136];
                let d = read_f16_le(&blk[0..2]);
                let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
                let scales_l = &blk[4..8];
                let qs_all = &blk[8..136];
                for ib in 0..8 {
                    let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32)
                        | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
                    let dl = d * ((ls - 32) as f32);
                    let qs = &qs_all[ib * 16..(ib + 1) * 16];
                    let dst = &mut out[i * QK_K + ib * 32..i * QK_K + (ib + 1) * 32];
                    for j in 0..16 {
                        let b = qs[j];
                        dst[j] = dl * (KVALUES_IQ4NL[(b & 0x0F) as usize] as f32);
                        dst[j + 16] = dl * (KVALUES_IQ4NL[(b >> 4) as usize] as f32);
                    }
                }
            }
        }
        GgmlType::IQ3XXS => {
            let nb = n / QK_K;
            for i in 0..nb {
                let blk = &src[i * 98..(i + 1) * 98];
                let d = read_f16_le(&blk[0..2]);
                let qs_all = &blk[2..66];
                let ss_all = &blk[66..98];
                for ib32 in 0..8 {
                    let aux32 = read_u32_le(&ss_all[ib32 * 4..ib32 * 4 + 4]);
                    let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
                    let qs = &qs_all[ib32 * 8..(ib32 + 1) * 8];
                    let dst = &mut out[i * QK_K + ib32 * 32..i * QK_K + (ib32 + 1) * 32];
                    for l in 0..4 {
                        let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                        let g1 = IQ3XXS_GRID[qs[2 * l] as usize].to_le_bytes();
                        let g2 = IQ3XXS_GRID[qs[2 * l + 1] as usize].to_le_bytes();
                        for j in 0..4 {
                            let s0 = if (signs & (1u8 << j)) != 0 { -1.0f32 } else { 1.0f32 };
                            let s1 = if (signs & (1u8 << (j + 4))) != 0 { -1.0f32 } else { 1.0f32 };
                            dst[l * 8 + j] = db * (g1[j] as f32) * s0;
                            dst[l * 8 + j + 4] = db * (g2[j] as f32) * s1;
                        }
                    }
                }
            }
        }
        GgmlType::IQ2XXS => {
            let nb = n / QK_K;
            for i in 0..nb {
                let blk = &src[i * 66..(i + 1) * 66];
                let d = read_f16_le(&blk[0..2]);
                let qs = &blk[2..66];
                for ib32 in 0..8 {
                    let a0 = read_u32_le(&qs[ib32 * 8..ib32 * 8 + 4]);
                    let a1 = read_u32_le(&qs[ib32 * 8 + 4..ib32 * 8 + 8]);
                    let db = d * (0.5 + (a1 >> 28) as f32) * 0.25;
                    let idx_bytes = a0.to_le_bytes();
                    let dst = &mut out[i * QK_K + ib32 * 32..i * QK_K + (ib32 + 1) * 32];
                    for l in 0..4 {
                        let g = IQ2XXS_GRID[idx_bytes[l] as usize].to_le_bytes();
                        let signs = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
                        for j in 0..8 {
                            let s = if (signs & (1u8 << j)) != 0 { -1.0f32 } else { 1.0f32 };
                            dst[l * 8 + j] = db * (g[j] as f32) * s;
                        }
                    }
                }
            }
        }
        GgmlType::IQ2XS => {
            let nb = n / QK_K;
            for i in 0..nb {
                let blk = &src[i * 74..(i + 1) * 74];
                let d = read_f16_le(&blk[0..2]);
                let qs = &blk[2..66];
                let scales = &blk[66..74];
                for ib32 in 0..8 {
                    let sc = scales[ib32];
                    let db0 = d * (0.5 + (sc & 0x0F) as f32) * 0.25;
                    let db1 = d * (0.5 + (sc >> 4) as f32) * 0.25;
                    let dst = &mut out[i * QK_K + ib32 * 32..i * QK_K + (ib32 + 1) * 32];
                    for l in 0..4 {
                        let dl = if l < 2 { db0 } else { db1 };
                        let q16 = u16::from_le_bytes([
                            qs[(ib32 * 4 + l) * 2],
                            qs[(ib32 * 4 + l) * 2 + 1],
                        ]);
                        let g = IQ2XS_GRID[(q16 & 511) as usize].to_le_bytes();
                        let signs = KSIGNS_IQ2XS[(q16 >> 9) as usize];
                        for j in 0..8 {
                            let s = if (signs & (1u8 << j)) != 0 { -1.0f32 } else { 1.0f32 };
                            dst[l * 8 + j] = dl * (g[j] as f32) * s;
                        }
                    }
                }
            }
        }
        GgmlType::IQ3S => {
            let nb = n / QK_K;
            for i in 0..nb {
                let blk = &src[i * 110..(i + 1) * 110];
                let d = read_f16_le(&blk[0..2]);
                let qs = &blk[2..66];
                let qh = &blk[66..74];
                let signs = &blk[74..106];
                let scales = &blk[106..110];
                for ib32 in 0..8 {
                    let sc = scales[ib32 / 2];
                    let db = d * (1 + 2 * (if ib32 & 1 == 0 { sc & 0x0F } else { sc >> 4 })) as f32;
                    let qhb = qh[ib32] as usize;
                    let dst = &mut out[i * QK_K + ib32 * 32..i * QK_K + (ib32 + 1) * 32];
                    for l in 0..4 {
                        let i1 = (qs[ib32 * 8 + 2 * l] as usize) | (((qhb >> (2 * l)) & 1) << 8);
                        let i2 = (qs[ib32 * 8 + 2 * l + 1] as usize)
                            | (((qhb >> (2 * l + 1)) & 1) << 8);
                        let g1 = IQ3S_GRID[i1].to_le_bytes();
                        let g2 = IQ3S_GRID[i2].to_le_bytes();
                        let sg = signs[ib32 * 4 + l];
                        for j in 0..4 {
                            let s0 = if (sg & (1u8 << j)) != 0 { -1.0f32 } else { 1.0f32 };
                            let s1 = if (sg & (1u8 << (j + 4))) != 0 { -1.0f32 } else { 1.0f32 };
                            dst[l * 8 + j] = db * (g1[j] as f32) * s0;
                            dst[l * 8 + j + 4] = db * (g2[j] as f32) * s1;
                        }
                    }
                }
            }
        }
        GgmlType::IQ2S => {
            let nb = n / QK_K;
            for i in 0..nb {
                let blk = &src[i * 82..(i + 1) * 82];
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
                    let dst = &mut out[i * QK_K + ib32 * 32..i * QK_K + (ib32 + 1) * 32];
                    for l in 0..4 {
                        let dl = if l < 2 { db0 } else { db1 };
                        let idx = (qs_all[ib32 * 4 + l] as usize) | (((qh >> (2 * l)) & 3) << 8);
                        let g = IQ2S_GRID[idx].to_le_bytes();
                        let signs = signs_all[ib32 * 4 + l];
                        for j in 0..8 {
                            let s = if (signs & (1u8 << j)) != 0 { -1.0f32 } else { 1.0f32 };
                            dst[l * 8 + j] = dl * (g[j] as f32) * s;
                        }
                    }
                }
            }
        }
        other => {
            return Err(format!("unsupported quantization type for dequant: {other:?}"));
        }
    }
    Ok(())
}

/// Returns whether a weight matrix type uses Q8_K activation quantization (vs Q8_0 or F32).
#[inline]
pub const fn prefers_q8_k(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q2K
            | GgmlType::Q3K
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::IQ1S
            | GgmlType::IQ2XXS
            | GgmlType::IQ2XS
            | GgmlType::IQ3XXS
            | GgmlType::IQ3S
            | GgmlType::IQ2S
            | GgmlType::IQ4XS
    )
}

/// Returns whether a weight matrix type uses Q8_0 activation quantization.
#[inline]
pub const fn prefers_q8_0(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q2_0
            | GgmlType::Q4_0
            | GgmlType::Q4_1
            | GgmlType::Q5_0
            | GgmlType::Q5_1
            | GgmlType::Q8_0
            | GgmlType::IQ4NL
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn quantize_row_q8_0_avx512(x: &[f32], out: &mut [BlockQ8_0]) {
    use std::arch::x86_64::*;
    let abs_mask = _mm512_set1_epi32(0x7FFF_FFFFu32 as i32);
    let vmin_i32 = _mm512_set1_epi32(-127);
    let vmax_i32 = _mm512_set1_epi32(127);
    let xp = x.as_ptr();
    for (i, blk) in out.iter_mut().enumerate() {
        let p = xp.add(i * 32);
        let v0 = _mm512_loadu_ps(p);
        let v1 = _mm512_loadu_ps(p.add(16));
        let a0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v0), abs_mask));
        let a1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v1), abs_mask));
        let amax = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));
        if amax == 0.0 {
            blk.d = 0.0;
            blk.s = 0.0;
            blk.qs = [0; 32];
            continue;
        }
        let d = amax / 127.0;
        let id = _mm512_set1_ps(127.0 / amax);
        let q0 = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v0, id)), vmin_i32), vmax_i32);
        let q1 = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v1, id)), vmin_i32), vmax_i32);
        let sum_q = _mm512_reduce_add_epi32(_mm512_add_epi32(q0, q1));
        let b0 = _mm512_cvtepi32_epi8(q0);
        let b1 = _mm512_cvtepi32_epi8(q1);
        _mm_storeu_si128(blk.qs.as_mut_ptr().cast::<__m128i>(), b0);
        _mm_storeu_si128(blk.qs.as_mut_ptr().add(16).cast::<__m128i>(), b1);
        blk.d = d;
        blk.s = d * (sum_q as f32);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn quantize_row_q8_k_avx512(x: &[f32], out: &mut [BlockQ8K]) {
    use std::arch::x86_64::*;
    let vmin_i32 = _mm512_set1_epi32(-128);
    let vmax_i32 = _mm512_set1_epi32(127);
    let xp = x.as_ptr();
    for (i, blk) in out.iter_mut().enumerate() {
        let base = xp.add(i * 256);
        let mut vmax0 = _mm512_loadu_ps(base);
        let mut vmin0 = vmax0;
        let mut vmax1 = _mm512_loadu_ps(base.add(16));
        let mut vmin1 = vmax1;
        let mut j = 32usize;
        while j < 256 {
            let v0 = _mm512_loadu_ps(base.add(j));
            let v1 = _mm512_loadu_ps(base.add(j + 16));
            vmax0 = _mm512_max_ps(vmax0, v0);
            vmin0 = _mm512_min_ps(vmin0, v0);
            vmax1 = _mm512_max_ps(vmax1, v1);
            vmin1 = _mm512_min_ps(vmin1, v1);
            j += 32;
        }
        let max_v = _mm512_reduce_max_ps(_mm512_max_ps(vmax0, vmax1));
        let min_v = _mm512_reduce_min_ps(_mm512_min_ps(vmin0, vmin1));
        let max_val = if max_v >= -min_v { max_v } else { min_v };
        if max_val == 0.0 {
            blk.d = 0.0;
            blk.qs = [0; 256];
            blk.bsums = [0; 16];
            continue;
        }
        let iscale = -127.0 / max_val;
        let visc = _mm512_set1_ps(iscale);
        blk.d = 1.0 / iscale;
        for b_idx in 0..16usize {
            let v = _mm512_loadu_ps(base.add(b_idx * 16));
            let q = _mm512_min_epi32(
                _mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v, visc)), vmin_i32),
                vmax_i32,
            );
            blk.bsums[b_idx] = _mm512_reduce_add_epi32(q) as i16;
            let b = _mm512_cvtepi32_epi8(q);
            _mm_storeu_si128(blk.qs.as_mut_ptr().add(b_idx * 16).cast::<__m128i>(), b);
        }
    }
}
