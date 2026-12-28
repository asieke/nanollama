#![allow(dead_code)]
//! High-throughput bare-metal GEMV & GEMM kernels:
//! - Hoisted 4-row ARM64 NEON + SDOT kernels (`Q4_0`, `Q2_0`, `Q8_0`) with `vpaddq_s32` + `fcvtl`
//! - Multi-token quantized `sdot` kernels (`2 rows × 4 tokens`) for grouped MoE prefill
//! - Parallel NEON dequantization + Apple Accelerate AMX `cblas_sgemm` (~2.4 TFLOP/s) for dense prefill
//! - Zero external crate dependencies (macOS links system `Accelerate.framework`; portable fallback elsewhere)

use crate::gguf::GgmlType;
use crate::iq1s_grid::IQ1S_GRID;
use crate::pool::ThreadPool;
use crate::quant::{dequantize_row, BlockQ8K, BlockQ8_0, IQ1S_DELTA};
use crate::simd::{vec_dot_2rows, vec_dot_row, QuantInput};

// ============================================================================
// Apple Accelerate AMX SGEMM (zero external crates, ~2.4 TFLOP/s on Apple Silicon)
// ============================================================================

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

/// Compute `C[m, n] = alpha * A[m, k] * B[n, k]^T + beta * C[m, n]` (row-major).
/// Uses Apple AMX via system `Accelerate.framework` on macOS, or tiled SIMD fallback elsewhere.
#[inline]
pub fn sgemm_nt(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    beta: f32,
    c: &mut [f32],
    ldc: usize,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    #[cfg(target_os = "macos")]
    {
        const CBLAS_ROW_MAJOR: i32 = 101;
        const CBLAS_NO_TRANS: i32 = 111;
        const CBLAS_TRANS: i32 = 112;
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_TRANS,
                m as i32,
                n as i32,
                k as i32,
                alpha,
                a.as_ptr(),
                lda as i32,
                b.as_ptr(),
                ldb as i32,
                beta,
                c.as_mut_ptr(),
                ldc as i32,
            );
        }
        return;
    }
    #[cfg(not(target_os = "macos"))]
    {
        for i in 0..m {
            let a_row = &a[i * lda..i * lda + k];
            let c_row = &mut c[i * ldc..i * ldc + n];
            for j in 0..n {
                let b_row = &b[j * ldb..j * ldb + k];
                let d = crate::simd::dot_f32_slices(a_row, b_row);
                c_row[j] = if beta == 0.0 {
                    alpha * d
                } else {
                    alpha * d + beta * c_row[j]
                };
            }
        }
    }
}

/// Fast parallel batched projection `Y[n_tok, rows] = alpha * X[n_tok, cols] * W[rows, cols]^T`
/// (with `beta = 0.0` overwrite or `1.0` accumulate). Dequantizes `W` in parallel L2-friendly tiles
/// directly into `w_scratch` and multiplies on Apple AMX (`cblas_sgemm`).
#[allow(clippy::too_many_arguments)]
pub fn batched_matmul_amx(
    pool: &ThreadPool,
    ty: GgmlType,
    w_bytes: &[u8],
    rows: usize,
    cols: usize,
    row_bytes: usize,
    x: &[f32],       // [n_tok * cols]
    n_tok: usize,
    alpha: f32,
    beta: f32,
    y: &mut [f32],   // [n_tok * y_stride], writes columns [y_col_off .. y_col_off + rows]
    y_stride: usize,
    y_col_off: usize,
    w_scratch: &mut [f32],
) {
    let tile_rows = (w_scratch.len() / cols).max(1).min(rows);
    let mut r0 = 0usize;
    while r0 < rows {
        let cur_rows = (rows - r0).min(tile_rows);
        let tile = &mut w_scratch[..cur_rows * cols];
        dequantize_rows_parallel(pool, ty, w_bytes, r0, cur_rows, cols, row_bytes, tile);
        sgemm_nt(
            n_tok,
            cur_rows,
            cols,
            alpha,
            x,
            cols,
            tile,
            cols,
            beta,
            &mut y[y_col_off + r0..],
            y_stride,
        );
        r0 += cur_rows;
    }
}

/// Parallel NEON-accelerated dequantization of `n_rows` contiguous quantized rows into `dst[n_rows * cols]`.
#[allow(clippy::too_many_arguments)]
pub fn dequantize_rows_parallel(
    pool: &ThreadPool,
    ty: GgmlType,
    w_bytes: &[u8],
    start_row: usize,
    n_rows: usize,
    cols: usize,
    row_bytes: usize,
    dst: &mut [f32],
) {
    let dst_ptr = SyncMutPtr(dst.as_mut_ptr());
    let base_off = start_row * row_bytes;
    pool.parallel_for(n_rows, |rs, re| {
        for r in rs..re {
            let src = &w_bytes[base_off + r * row_bytes..base_off + (r + 1) * row_bytes];
            let out = unsafe { std::slice::from_raw_parts_mut(dst_ptr.ptr().add(r * cols), cols) };
            dequantize_row_fast(ty, src, out);
        }
    });
}

#[inline]
pub fn dequantize_row_fast(ty: GgmlType, src: &[u8], out: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        match ty {
            GgmlType::Q4_0 => {
                unsafe { dequant_q4_0_neon(src, out) };
                return;
            }
            GgmlType::Q2_0 => {
                unsafe { dequant_q2_0_neon(src, out) };
                return;
            }
            GgmlType::Q8_0 => {
                unsafe { dequant_q8_0_neon(src, out) };
                return;
            }
            GgmlType::IQ1S => {
                unsafe { dequant_iq1_s_neon(src, out) };
                return;
            }
            _ => {}
        }
    }
    let _ = dequantize_row(ty, src, out);
}

// ============================================================================
// Hoisted 4-Row SIMD Matvec (Zero per-row dispatch or feature-check overhead!)
// ============================================================================

/// Compute `out[r] = scale * dot(W[r], inp)` (or `+=` when `accumulate == true`)
/// for `r in row_start..row_end` with hoisted type + SIMD dispatch and 4-row unrolling.
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn matvec_rows_slice(
    ty: GgmlType,
    w_base: *const u8,
    row_bytes: usize,
    row_start: usize,
    row_end: usize,
    inp: QuantInput<'_>,
    out: *mut f32,
    scale: f32,
    accumulate: bool,
) {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            match ty {
                GgmlType::Q4_0 => {
                    matvec_q4_0_4rows_sdot(w_base, row_bytes, row_start, row_end, inp.q8_0, out, scale, accumulate);
                    return;
                }
                GgmlType::Q2_0 => {
                    matvec_q2_0_4rows_sdot(w_base, row_bytes, row_start, row_end, inp.q8_0, out, scale, accumulate);
                    return;
                }
                GgmlType::Q8_0 => {
                    matvec_q8_0_4rows_sdot(w_base, row_bytes, row_start, row_end, inp.q8_0, out, scale, accumulate);
                    return;
                }
                GgmlType::IQ1S => {
                    matvec_iq1_s_2rows_sdot(w_base, row_bytes, row_start, row_end, inp.q8_k, out, scale, accumulate);
                    return;
                }
                _ => {}
            }
        }
    }

    let mut r = row_start;
    while r + 1 < row_end {
        let s0 = std::slice::from_raw_parts(w_base.add(r * row_bytes), row_bytes);
        let s1 = std::slice::from_raw_parts(w_base.add((r + 1) * row_bytes), row_bytes);
        let (v0, v1) = vec_dot_2rows(ty, s0, s1, inp);
        if accumulate {
            *out.add(r) += v0 * scale;
            *out.add(r + 1) += v1 * scale;
        } else {
            *out.add(r) = v0 * scale;
            *out.add(r + 1) = v1 * scale;
        }
        r += 2;
    }
    if r < row_end {
        let s0 = std::slice::from_raw_parts(w_base.add(r * row_bytes), row_bytes);
        let v = vec_dot_row(ty, s0, inp) * scale;
        if accumulate {
            *out.add(r) += v;
        } else {
            *out.add(r) = v;
        }
    }
}

/// Multi-token quantized matmul for MoE experts:
/// Computes `out[t * rows + r] = scale * dot(W[r], x_tok[t])` for `t in 0..n_tok`, `r in 0..rows`,
/// reading each compressed weight row ONCE across batches of up to 4 tokens!
#[allow(clippy::too_many_arguments)]
pub fn matmul_expert_ntok(
    ty: GgmlType,
    w_exp: &[u8],
    rows: usize,
    row_bytes: usize,
    x_f32: &[f32],       // [n_tok * cols]
    x_q8_0: &[BlockQ8_0], // [n_tok * n_b8_0]
    n_b8_0: usize,
    x_q8_k: &[BlockQ8K], // [n_tok * n_b8_k]
    n_b8_k: usize,
    n_tok: usize,
    cols: usize,
    scale: f32,
    out: &mut [f32], // [n_tok * rows]
) {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            match ty {
                GgmlType::Q2_0 => {
                    unsafe {
                        matmul_q2_0_ntok_sdot(w_exp, rows, row_bytes, x_q8_0, n_b8_0, n_tok, scale, out);
                    }
                    return;
                }
                GgmlType::IQ1S => {
                    unsafe {
                        matmul_iq1_s_ntok_sdot(w_exp, rows, row_bytes, x_q8_k, n_b8_k, n_tok, scale, out);
                    }
                    return;
                }
                GgmlType::Q4_0 => {
                    unsafe {
                        matmul_q4_0_ntok_sdot(w_exp, rows, row_bytes, x_q8_0, n_b8_0, n_tok, scale, out);
                    }
                    return;
                }
                _ => {}
            }
        }
    }

    for t in 0..n_tok {
        let inp = QuantInput {
            f32: &x_f32[t * cols..(t + 1) * cols],
            q8_0: if n_b8_0 > 0 { &x_q8_0[t * n_b8_0..(t + 1) * n_b8_0] } else { &[] },
            q8_k: if n_b8_k > 0 { &x_q8_k[t * n_b8_k..(t + 1) * n_b8_k] } else { &[] },
        };
        unsafe {
            matvec_rows_slice(
                ty,
                w_exp.as_ptr(),
                row_bytes,
                0,
                rows,
                inp,
                out.as_mut_ptr().add(t * rows),
                scale,
                false,
            );
        }
    }
}

// ============================================================================
// ARM64 NEON + SDOT 4-Row & Multi-Token Kernels
// ============================================================================

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[inline]
unsafe fn sdot(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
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
unsafe fn f16x4_to_f32x4(h0: u16, h1: u16, h2: u16, h3: u16) -> float32x4_t {
    let arr: [u16; 4] = [h0, h1, h2, h3];
    let h = vld1_u16(arr.as_ptr());
    let h8 = vcombine_u16(h, h);
    let out: float32x4_t;
    core::arch::asm!(
        "fcvtl {out:v}.4s, {h:v}.4h",
        out = lateout(vreg) out,
        h = in(vreg) h8,
        options(pure, nomem, nostack)
    );
    out
}

/// 4-row Q4_0 × Q8_0 ARM64 SDOT kernel with vectorized horizontal reduction (`vpaddq_s32`)
/// and vectorized FP16 scale conversion (`fcvtl`) + `vfmaq_f32`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[allow(clippy::too_many_arguments)]
unsafe fn matvec_q4_0_4rows_sdot(
    w_base: *const u8,
    row_bytes: usize,
    row_start: usize,
    row_end: usize,
    x: &[BlockQ8_0],
    out: *mut f32,
    scale: f32,
    accumulate: bool,
) {
    let nb = x.len();
    let xp = x.as_ptr();
    let mask_lo = vdupq_n_u8(0x0F);
    let sub8 = vdupq_n_s8(8);
    let zero = vdupq_n_s32(0);

    let mut r = row_start;
    while r + 3 < row_end {
        let p0 = w_base.add(r * row_bytes);
        let p1 = w_base.add((r + 1) * row_bytes);
        let p2 = w_base.add((r + 2) * row_bytes);
        let p3 = w_base.add((r + 3) * row_bytes);

        let mut sums = vdupq_n_f32(0.0);

        for i in 0..nb {
            let off = i * 18;
            let b0 = p0.add(off);
            let b1 = p1.add(off);
            let b2 = p2.add(off);
            let b3 = p3.add(off);
            let xb = &*xp.add(i);

            let x_lo = vld1q_s8(xb.qs.as_ptr());
            let x_hi = vld1q_s8(xb.qs.as_ptr().add(16));

            let q0 = vld1q_u8(b0.add(2));
            let q1 = vld1q_u8(b1.add(2));
            let q2 = vld1q_u8(b2.add(2));
            let q3 = vld1q_u8(b3.add(2));

            let a0 = sdot(
                sdot(zero, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q0, mask_lo)), sub8), x_lo),
                vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), sub8),
                x_hi,
            );
            let a1 = sdot(
                sdot(zero, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q1, mask_lo)), sub8), x_lo),
                vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), sub8),
                x_hi,
            );
            let a2 = sdot(
                sdot(zero, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q2, mask_lo)), sub8), x_lo),
                vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q2, 4)), sub8),
                x_hi,
            );
            let a3 = sdot(
                sdot(zero, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q3, mask_lo)), sub8), x_lo),
                vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q3, 4)), sub8),
                x_hi,
            );

            // Reduce all 4 rows in parallel: [sum(a0), sum(a1), sum(a2), sum(a3)]
            let p01 = vpaddq_s32(a0, a1);
            let p23 = vpaddq_s32(a2, a3);
            let sum_i32 = vpaddq_s32(p01, p23);

            let d_vec = vmulq_n_f32(
                f16x4_to_f32x4(
                    u16::from_le_bytes([*b0, *b0.add(1)]),
                    u16::from_le_bytes([*b1, *b1.add(1)]),
                    u16::from_le_bytes([*b2, *b2.add(1)]),
                    u16::from_le_bytes([*b3, *b3.add(1)]),
                ),
                xb.d,
            );
            sums = vfmaq_f32(sums, d_vec, vcvtq_f32_s32(sum_i32));
        }

        if scale != 1.0 {
            sums = vmulq_n_f32(sums, scale);
        }
        if accumulate {
            let prev = vld1q_f32(out.add(r));
            vst1q_f32(out.add(r), vaddq_f32(prev, sums));
        } else {
            vst1q_f32(out.add(r), sums);
        }
        r += 4;
    }

    while r < row_end {
        let s0 = std::slice::from_raw_parts(w_base.add(r * row_bytes), row_bytes);
        let v = crate::simd::vec_dot_q4_0_q8_0(s0, x) * scale;
        if accumulate {
            *out.add(r) += v;
        } else {
            *out.add(r) = v;
        }
        r += 1;
    }
}

/// 4-row Q2_0 × Q8_0 ARM64 SDOT kernel — deinterleaves `x` ONCE per 4 rows via `vld4_s8`,
/// reduces all 4 rows with `vpaddq_s32`, and scales with a single `fcvtl`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[allow(clippy::too_many_arguments)]
unsafe fn matvec_q2_0_4rows_sdot(
    w_base: *const u8,
    row_bytes: usize,
    row_start: usize,
    row_end: usize,
    x: &[BlockQ8_0],
    out: *mut f32,
    scale: f32,
    accumulate: bool,
) {
    let n_b8 = x.len();
    let nb = n_b8 / 2;
    let xp = x.as_ptr();
    let mask2 = vdup_n_u8(0x03);
    let sub1 = vdupq_n_s8(1);
    let zero = vdupq_n_s32(0);

    // Pre-deinterleave x once onto the stack (up to 160 Q8_0 blocks = 5120 cols) so the hot
    // 4-row loop uses cheap `vld1q_s8` instead of repeating `vld4_s8` + `vcombine_s8` every 4 rows!
    let use_pre = n_b8 <= 160 && (row_end - row_start) >= 8;
    let mut x_deint = [0i8; 160 * 32];
    let mut x_d = [0.0f32; 160];
    if use_pre {
        let dp = x_deint.as_mut_ptr();
        for b in 0..n_b8 {
            let xb = &*xp.add(b);
            x_d[b] = xb.d;
            let xd = vld4_s8(xb.qs.as_ptr());
            vst1q_s8(dp.add(b * 32), vcombine_s8(xd.0, xd.1));
            vst1q_s8(dp.add(b * 32 + 16), vcombine_s8(xd.2, xd.3));
        }
    }

    let mut r = row_start;
    while r + 3 < row_end {
        let p0 = w_base.add(r * row_bytes);
        let p1 = w_base.add((r + 1) * row_bytes);
        let p2 = w_base.add((r + 2) * row_bytes);
        let p3 = w_base.add((r + 3) * row_bytes);

        let mut sums = vdupq_n_f32(0.0);

        for i in 0..nb {
            let off = i * 18;
            let b0 = p0.add(off);
            let b1 = p1.add(off);
            let b2 = p2.add(off);
            let b3 = p3.add(off);

            let (xv0, xv1, xv2, xv3, xd_lo, xd_hi) = if use_pre {
                let dp = x_deint.as_ptr().add(i * 64);
                (
                    vld1q_s8(dp),
                    vld1q_s8(dp.add(16)),
                    vld1q_s8(dp.add(32)),
                    vld1q_s8(dp.add(48)),
                    *x_d.get_unchecked(i * 2),
                    *x_d.get_unchecked(i * 2 + 1),
                )
            } else {
                let x0 = &*xp.add(i * 2);
                let x1 = &*xp.add(i * 2 + 1);
                let xd0 = vld4_s8(x0.qs.as_ptr());
                let xd1 = vld4_s8(x1.qs.as_ptr());
                (
                    vcombine_s8(xd0.0, xd0.1),
                    vcombine_s8(xd0.2, xd0.3),
                    vcombine_s8(xd1.0, xd1.1),
                    vcombine_s8(xd1.2, xd1.3),
                    x0.d,
                    x1.d,
                )
            };

            // First 32 elements across 4 rows
            let q0a = vld1_u8(b0.add(2));
            let q1a = vld1_u8(b1.add(2));
            let q2a = vld1_u8(b2.add(2));
            let q3a = vld1_u8(b3.add(2));

            let a0 = sdot(
                sdot(zero, vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(q0a, mask2), vand_u8(vshr_n_u8(q0a, 2), mask2))), sub1), xv0),
                vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(vshr_n_u8(q0a, 4), mask2), vshr_n_u8(q0a, 6))), sub1),
                xv1,
            );
            let a1 = sdot(
                sdot(zero, vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(q1a, mask2), vand_u8(vshr_n_u8(q1a, 2), mask2))), sub1), xv0),
                vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(vshr_n_u8(q1a, 4), mask2), vshr_n_u8(q1a, 6))), sub1),
                xv1,
            );
            let a2 = sdot(
                sdot(zero, vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(q2a, mask2), vand_u8(vshr_n_u8(q2a, 2), mask2))), sub1), xv0),
                vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(vshr_n_u8(q2a, 4), mask2), vshr_n_u8(q2a, 6))), sub1),
                xv1,
            );
            let a3 = sdot(
                sdot(zero, vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(q3a, mask2), vand_u8(vshr_n_u8(q3a, 2), mask2))), sub1), xv0),
                vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(vshr_n_u8(q3a, 4), mask2), vshr_n_u8(q3a, 6))), sub1),
                xv1,
            );

            // Second 32 elements across 4 rows
            let q0b = vld1_u8(b0.add(10));
            let q1b = vld1_u8(b1.add(10));
            let q2b = vld1_u8(b2.add(10));
            let q3b = vld1_u8(b3.add(10));

            let c0 = sdot(
                sdot(zero, vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(q0b, mask2), vand_u8(vshr_n_u8(q0b, 2), mask2))), sub1), xv2),
                vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(vshr_n_u8(q0b, 4), mask2), vshr_n_u8(q0b, 6))), sub1),
                xv3,
            );
            let c1 = sdot(
                sdot(zero, vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(q1b, mask2), vand_u8(vshr_n_u8(q1b, 2), mask2))), sub1), xv2),
                vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(vshr_n_u8(q1b, 4), mask2), vshr_n_u8(q1b, 6))), sub1),
                xv3,
            );
            let c2 = sdot(
                sdot(zero, vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(q2b, mask2), vand_u8(vshr_n_u8(q2b, 2), mask2))), sub1), xv2),
                vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(vshr_n_u8(q2b, 4), mask2), vshr_n_u8(q2b, 6))), sub1),
                xv3,
            );
            let c3 = sdot(
                sdot(zero, vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(q3b, mask2), vand_u8(vshr_n_u8(q3b, 2), mask2))), sub1), xv2),
                vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(vshr_n_u8(q3b, 4), mask2), vshr_n_u8(q3b, 6))), sub1),
                xv3,
            );

            let s_lo = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)));
            let s_hi = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(c0, c1), vpaddq_s32(c2, c3)));
            let d_vec = f16x4_to_f32x4(
                u16::from_le_bytes([*b0, *b0.add(1)]),
                u16::from_le_bytes([*b1, *b1.add(1)]),
                u16::from_le_bytes([*b2, *b2.add(1)]),
                u16::from_le_bytes([*b3, *b3.add(1)]),
            );
            let combined = vfmaq_n_f32(vmulq_n_f32(s_lo, xd_lo), s_hi, xd_hi);
            sums = vfmaq_f32(sums, d_vec, combined);
        }

        if scale != 1.0 {
            sums = vmulq_n_f32(sums, scale);
        }
        if accumulate {
            let prev = vld1q_f32(out.add(r));
            vst1q_f32(out.add(r), vaddq_f32(prev, sums));
        } else {
            vst1q_f32(out.add(r), sums);
        }
        r += 4;
    }

    while r < row_end {
        let s0 = std::slice::from_raw_parts(w_base.add(r * row_bytes), row_bytes);
        let v = crate::simd::vec_dot_q2_0_q8_0(s0, x) * scale;
        if accumulate {
            *out.add(r) += v;
        } else {
            *out.add(r) = v;
        }
        r += 1;
    }
}

/// 4-row Q8_0 × Q8_0 ARM64 SDOT kernel with `vpaddq_s32` + `fcvtl` + `vfmaq_f32`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[allow(clippy::too_many_arguments)]
unsafe fn matvec_q8_0_4rows_sdot(
    w_base: *const u8,
    row_bytes: usize,
    row_start: usize,
    row_end: usize,
    x: &[BlockQ8_0],
    out: *mut f32,
    scale: f32,
    accumulate: bool,
) {
    let nb = x.len();
    let xp = x.as_ptr();
    let zero = vdupq_n_s32(0);

    let mut r = row_start;
    while r + 3 < row_end {
        let p0 = w_base.add(r * row_bytes);
        let p1 = w_base.add((r + 1) * row_bytes);
        let p2 = w_base.add((r + 2) * row_bytes);
        let p3 = w_base.add((r + 3) * row_bytes);

        let mut sums = vdupq_n_f32(0.0);

        for i in 0..nb {
            let off = i * 34;
            let b0 = p0.add(off);
            let b1 = p1.add(off);
            let b2 = p2.add(off);
            let b3 = p3.add(off);
            let xb = &*xp.add(i);

            let x_lo = vld1q_s8(xb.qs.as_ptr());
            let x_hi = vld1q_s8(xb.qs.as_ptr().add(16));

            let a0 = sdot(sdot(zero, vld1q_s8(b0.add(2).cast()), x_lo), vld1q_s8(b0.add(18).cast()), x_hi);
            let a1 = sdot(sdot(zero, vld1q_s8(b1.add(2).cast()), x_lo), vld1q_s8(b1.add(18).cast()), x_hi);
            let a2 = sdot(sdot(zero, vld1q_s8(b2.add(2).cast()), x_lo), vld1q_s8(b2.add(18).cast()), x_hi);
            let a3 = sdot(sdot(zero, vld1q_s8(b3.add(2).cast()), x_lo), vld1q_s8(b3.add(18).cast()), x_hi);

            let sum_i32 = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
            let d_vec = vmulq_n_f32(
                f16x4_to_f32x4(
                    u16::from_le_bytes([*b0, *b0.add(1)]),
                    u16::from_le_bytes([*b1, *b1.add(1)]),
                    u16::from_le_bytes([*b2, *b2.add(1)]),
                    u16::from_le_bytes([*b3, *b3.add(1)]),
                ),
                xb.d,
            );
            sums = vfmaq_f32(sums, d_vec, vcvtq_f32_s32(sum_i32));
        }

        if scale != 1.0 {
            sums = vmulq_n_f32(sums, scale);
        }
        if accumulate {
            let prev = vld1q_f32(out.add(r));
            vst1q_f32(out.add(r), vaddq_f32(prev, sums));
        } else {
            vst1q_f32(out.add(r), sums);
        }
        r += 4;
    }

    while r < row_end {
        let s0 = std::slice::from_raw_parts(w_base.add(r * row_bytes), row_bytes);
        let v = crate::simd::vec_dot_q8_0_q8_0(s0, x) * scale;
        if accumulate {
            *out.add(r) += v;
        } else {
            *out.add(r) = v;
        }
        r += 1;
    }
}

/// Hoisted 2-row IQ1_S × Q8_K ARM64 SDOT kernel (zero per-row dispatch or feature checks!).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[allow(clippy::too_many_arguments)]
unsafe fn matvec_iq1_s_2rows_sdot(
    w_base: *const u8,
    row_bytes: usize,
    row_start: usize,
    row_end: usize,
    x: &[BlockQ8K],
    out: *mut f32,
    scale: f32,
    accumulate: bool,
) {
    let nb = x.len();
    let xp = x.as_ptr();
    let gp = IQ1S_GRID.as_ptr();
    let zero = vdupq_n_s32(0);

    let mut r = row_start;
    while r + 1 < row_end {
        let p0 = w_base.add(r * row_bytes);
        let p1 = w_base.add((r + 1) * row_bytes);
        let mut sum0 = 0.0f32;
        let mut sum1 = 0.0f32;

        for i in 0..nb {
            let b0 = p0.add(i * 50);
            let b1 = p1.add(i * 50);
            let d0 = crate::quant::f16_to_f32(u16::from_le_bytes([*b0, *b0.add(1)]));
            let d1 = crate::quant::f16_to_f32(u16::from_le_bytes([*b1, *b1.add(1)]));
            let qs0 = b0.add(2);
            let qs1 = b1.add(2);
            let qh0p = b0.add(34);
            let qh1p = b1.add(34);
            let xb = &*xp.add(i);

            let mut bs0 = 0.0f32;
            let mut bs1 = 0.0f32;
            for ib in 0..8 {
                let xoff = ib * 32;
                let xv0 = vld1q_s8(xb.qs.as_ptr().add(xoff));
                let xv1 = vld1q_s8(xb.qs.as_ptr().add(xoff + 16));
                let x_bsum = (xb.bsums[ib * 2] as i32 + xb.bsums[ib * 2 + 1] as i32) as f32;
                let qoff = ib * 4;

                let qh0 = u16::from_le_bytes([*qh0p.add(ib * 2), *qh0p.add(ib * 2 + 1)]);
                let dl0 = (2 * ((qh0 >> 12) & 7) + 1) as f32;
                let delta0 = if (qh0 & 0x8000) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
                let g00 = *gp.add((*qs0.add(qoff) as usize) | (((qh0 & 7) as usize) << 8));
                let g01 = *gp.add((*qs0.add(qoff + 1) as usize) | ((((qh0 >> 3) & 7) as usize) << 8));
                let g02 = *gp.add((*qs0.add(qoff + 2) as usize) | ((((qh0 >> 6) & 7) as usize) << 8));
                let g03 = *gp.add((*qs0.add(qoff + 3) as usize) | ((((qh0 >> 9) & 7) as usize) << 8));
                let a0 = sdot(
                    sdot(zero, vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(g00), vcreate_u64(g01))), xv0),
                    vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(g02), vcreate_u64(g03))),
                    xv1,
                );
                bs0 += dl0 * (vaddvq_s32(a0) as f32 + delta0 * x_bsum);

                let qh1 = u16::from_le_bytes([*qh1p.add(ib * 2), *qh1p.add(ib * 2 + 1)]);
                let dl1 = (2 * ((qh1 >> 12) & 7) + 1) as f32;
                let delta1 = if (qh1 & 0x8000) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
                let g10 = *gp.add((*qs1.add(qoff) as usize) | (((qh1 & 7) as usize) << 8));
                let g11 = *gp.add((*qs1.add(qoff + 1) as usize) | ((((qh1 >> 3) & 7) as usize) << 8));
                let g12 = *gp.add((*qs1.add(qoff + 2) as usize) | ((((qh1 >> 6) & 7) as usize) << 8));
                let g13 = *gp.add((*qs1.add(qoff + 3) as usize) | ((((qh1 >> 9) & 7) as usize) << 8));
                let a1 = sdot(
                    sdot(zero, vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(g10), vcreate_u64(g11))), xv0),
                    vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(g12), vcreate_u64(g13))),
                    xv1,
                );
                bs1 += dl1 * (vaddvq_s32(a1) as f32 + delta1 * x_bsum);
            }
            sum0 += d0 * xb.d * bs0;
            sum1 += d1 * xb.d * bs1;
        }
        let v0 = sum0 * scale;
        let v1 = sum1 * scale;
        if accumulate {
            *out.add(r) += v0;
            *out.add(r + 1) += v1;
        } else {
            *out.add(r) = v0;
            *out.add(r + 1) = v1;
        }
        r += 2;
    }

    if r < row_end {
        let s0 = std::slice::from_raw_parts(w_base.add(r * row_bytes), row_bytes);
        let v = crate::simd::vec_dot_iq1_s_q8_k(s0, x) * scale;
        if accumulate {
            *out.add(r) += v;
        } else {
            *out.add(r) = v;
        }
    }
}

/// Multi-token Q2_0 × Q8_0 ARM64 SDOT kernel: pre-deinterleaves 4 tokens ONCE onto stack
/// and computes 2 rows × 4 tokens simultaneously (8× activation/weight register reuse!).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[allow(clippy::too_many_arguments)]
unsafe fn matmul_q2_0_ntok_sdot(
    w_exp: &[u8],
    rows: usize,
    row_bytes: usize,
    x_q8_0: &[BlockQ8_0],
    n_b8_0: usize,
    n_tok: usize,
    scale: f32,
    out: &mut [f32],
) {
    let nb = n_b8_0 / 2;
    let wp = w_exp.as_ptr();
    let xp = x_q8_0.as_ptr();
    let op = out.as_mut_ptr();
    let mask2 = vdup_n_u8(0x03);
    let sub1 = vdupq_n_s8(1);
    let zero = vdupq_n_s32(0);

    // Pre-deinterleaved buffer for 4 tokens (up to 96 Q8_0 blocks = 3072 cols)
    let use_pre = n_b8_0 <= 96;
    let mut x_deint = [0i8; 4 * 96 * 32];
    let mut x_d = [0.0f32; 4 * 96];

    let mut t0 = 0usize;
    while t0 + 3 < n_tok {
        if use_pre {
            for tk in 0..4 {
                let tp = xp.add((t0 + tk) * n_b8_0);
                let dp = x_deint.as_mut_ptr().add(tk * n_b8_0 * 32);
                for b in 0..n_b8_0 {
                    let xb = &*tp.add(b);
                    x_d[tk * n_b8_0 + b] = xb.d;
                    let xd = vld4_s8(xb.qs.as_ptr());
                    vst1q_s8(dp.add(b * 32), vcombine_s8(xd.0, xd.1));
                    vst1q_s8(dp.add(b * 32 + 16), vcombine_s8(xd.2, xd.3));
                }
            }
            let d0 = x_deint.as_ptr();
            let d1 = d0.add(n_b8_0 * 32);
            let d2 = d0.add(2 * n_b8_0 * 32);
            let d3 = d0.add(3 * n_b8_0 * 32);
            let sd0 = x_d.as_ptr();
            let sd1 = sd0.add(n_b8_0);
            let sd2 = sd0.add(2 * n_b8_0);
            let sd3 = sd0.add(3 * n_b8_0);

            let mut r = 0usize;
            while r + 1 < rows {
                let rp0 = wp.add(r * row_bytes);
                let rp1 = wp.add((r + 1) * row_bytes);
                let mut sums0 = vdupq_n_f32(0.0);
                let mut sums1 = vdupq_n_f32(0.0);

                for i in 0..nb {
                    let b0 = rp0.add(i * 18);
                    let b1 = rp1.add(i * 18);
                    let sc0 = crate::quant::f16_to_f32(u16::from_le_bytes([*b0, *b0.add(1)]));
                    let sc1 = crate::quant::f16_to_f32(u16::from_le_bytes([*b1, *b1.add(1)]));

                    // Unpack row 0 & row 1 (64 weights each) ONCE for all 4 tokens
                    let qa0 = vld1_u8(b0.add(2));
                    let w00 = vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(qa0, mask2), vand_u8(vshr_n_u8(qa0, 2), mask2))), sub1);
                    let w01 = vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(vshr_n_u8(qa0, 4), mask2), vshr_n_u8(qa0, 6))), sub1);
                    let qb0 = vld1_u8(b0.add(10));
                    let w02 = vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(qb0, mask2), vand_u8(vshr_n_u8(qb0, 2), mask2))), sub1);
                    let w03 = vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(vshr_n_u8(qb0, 4), mask2), vshr_n_u8(qb0, 6))), sub1);

                    let qa1 = vld1_u8(b1.add(2));
                    let w10 = vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(qa1, mask2), vand_u8(vshr_n_u8(qa1, 2), mask2))), sub1);
                    let w11 = vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(vshr_n_u8(qa1, 4), mask2), vshr_n_u8(qa1, 6))), sub1);
                    let qb1 = vld1_u8(b1.add(10));
                    let w12 = vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(qb1, mask2), vand_u8(vshr_n_u8(qb1, 2), mask2))), sub1);
                    let w13 = vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(vshr_n_u8(qb1, 4), mask2), vshr_n_u8(qb1, 6))), sub1);

                    let xoff = i * 64;
                    let b_lo = i * 2;
                    let b_hi = i * 2 + 1;

                    // Token 0..3 low 32 elements (reused across row 0 and row 1!)
                    let x0a = vld1q_s8(d0.add(xoff));
                    let x0b = vld1q_s8(d0.add(xoff + 16));
                    let x1a = vld1q_s8(d1.add(xoff));
                    let x1b = vld1q_s8(d1.add(xoff + 16));
                    let x2a = vld1q_s8(d2.add(xoff));
                    let x2b = vld1q_s8(d2.add(xoff + 16));
                    let x3a = vld1q_s8(d3.add(xoff));
                    let x3b = vld1q_s8(d3.add(xoff + 16));

                    let lo0_0 = sdot(sdot(zero, w00, x0a), w01, x0b);
                    let lo0_1 = sdot(sdot(zero, w00, x1a), w01, x1b);
                    let lo0_2 = sdot(sdot(zero, w00, x2a), w01, x2b);
                    let lo0_3 = sdot(sdot(zero, w00, x3a), w01, x3b);

                    let lo1_0 = sdot(sdot(zero, w10, x0a), w11, x0b);
                    let lo1_1 = sdot(sdot(zero, w10, x1a), w11, x1b);
                    let lo1_2 = sdot(sdot(zero, w10, x2a), w11, x2b);
                    let lo1_3 = sdot(sdot(zero, w10, x3a), w11, x3b);

                    // Token 0..3 high 32 elements
                    let x0c = vld1q_s8(d0.add(xoff + 32));
                    let x0d = vld1q_s8(d0.add(xoff + 48));
                    let x1c = vld1q_s8(d1.add(xoff + 32));
                    let x1d = vld1q_s8(d1.add(xoff + 48));
                    let x2c = vld1q_s8(d2.add(xoff + 32));
                    let x2d = vld1q_s8(d2.add(xoff + 48));
                    let x3c = vld1q_s8(d3.add(xoff + 32));
                    let x3d = vld1q_s8(d3.add(xoff + 48));

                    let hi0_0 = sdot(sdot(zero, w02, x0c), w03, x0d);
                    let hi0_1 = sdot(sdot(zero, w02, x1c), w03, x1d);
                    let hi0_2 = sdot(sdot(zero, w02, x2c), w03, x2d);
                    let hi0_3 = sdot(sdot(zero, w02, x3c), w03, x3d);

                    let hi1_0 = sdot(sdot(zero, w12, x0c), w13, x0d);
                    let hi1_1 = sdot(sdot(zero, w12, x1c), w13, x1d);
                    let hi1_2 = sdot(sdot(zero, w12, x2c), w13, x2d);
                    let hi1_3 = sdot(sdot(zero, w12, x3c), w13, x3d);

                    let d_lo_arr = [*sd0.add(b_lo), *sd1.add(b_lo), *sd2.add(b_lo), *sd3.add(b_lo)];
                    let d_hi_arr = [*sd0.add(b_hi), *sd1.add(b_hi), *sd2.add(b_hi), *sd3.add(b_hi)];
                    let d_lo = vld1q_f32(d_lo_arr.as_ptr());
                    let d_hi = vld1q_f32(d_hi_arr.as_ptr());

                    let s0_lo = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(lo0_0, lo0_1), vpaddq_s32(lo0_2, lo0_3)));
                    let s0_hi = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(hi0_0, hi0_1), vpaddq_s32(hi0_2, hi0_3)));
                    sums0 = vfmaq_n_f32(sums0, vfmaq_f32(vmulq_f32(s0_lo, d_lo), s0_hi, d_hi), sc0);

                    let s1_lo = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(lo1_0, lo1_1), vpaddq_s32(lo1_2, lo1_3)));
                    let s1_hi = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(hi1_0, hi1_1), vpaddq_s32(hi1_2, hi1_3)));
                    sums1 = vfmaq_n_f32(sums1, vfmaq_f32(vmulq_f32(s1_lo, d_lo), s1_hi, d_hi), sc1);
                }
                let mut a0 = [0.0f32; 4];
                let mut a1 = [0.0f32; 4];
                vst1q_f32(a0.as_mut_ptr(), vmulq_n_f32(sums0, scale));
                vst1q_f32(a1.as_mut_ptr(), vmulq_n_f32(sums1, scale));
                for tk in 0..4 {
                    *op.add((t0 + tk) * rows + r) = a0[tk];
                    *op.add((t0 + tk) * rows + r + 1) = a1[tk];
                }
                r += 2;
            }
            if r < rows {
                let rp = wp.add(r * row_bytes);
                let mut sums = vdupq_n_f32(0.0);
                for i in 0..nb {
                    let b = rp.add(i * 18);
                    let d = crate::quant::f16_to_f32(u16::from_le_bytes([*b, *b.add(1)]));
                    let qa = vld1_u8(b.add(2));
                    let w0 = vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(qa, mask2), vand_u8(vshr_n_u8(qa, 2), mask2))), sub1);
                    let w1 = vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(vshr_n_u8(qa, 4), mask2), vshr_n_u8(qa, 6))), sub1);
                    let qb = vld1_u8(b.add(10));
                    let w2 = vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(qb, mask2), vand_u8(vshr_n_u8(qb, 2), mask2))), sub1);
                    let w3 = vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(vshr_n_u8(qb, 4), mask2), vshr_n_u8(qb, 6))), sub1);
                    let xoff = i * 64;
                    let b_lo = i * 2;
                    let b_hi = i * 2 + 1;
                    let lo0 = sdot(sdot(zero, w0, vld1q_s8(d0.add(xoff))), w1, vld1q_s8(d0.add(xoff + 16)));
                    let lo1 = sdot(sdot(zero, w0, vld1q_s8(d1.add(xoff))), w1, vld1q_s8(d1.add(xoff + 16)));
                    let lo2 = sdot(sdot(zero, w0, vld1q_s8(d2.add(xoff))), w1, vld1q_s8(d2.add(xoff + 16)));
                    let lo3 = sdot(sdot(zero, w0, vld1q_s8(d3.add(xoff))), w1, vld1q_s8(d3.add(xoff + 16)));
                    let hi0 = sdot(sdot(zero, w2, vld1q_s8(d0.add(xoff + 32))), w3, vld1q_s8(d0.add(xoff + 48)));
                    let hi1 = sdot(sdot(zero, w2, vld1q_s8(d1.add(xoff + 32))), w3, vld1q_s8(d1.add(xoff + 48)));
                    let hi2 = sdot(sdot(zero, w2, vld1q_s8(d2.add(xoff + 32))), w3, vld1q_s8(d2.add(xoff + 48)));
                    let hi3 = sdot(sdot(zero, w2, vld1q_s8(d3.add(xoff + 32))), w3, vld1q_s8(d3.add(xoff + 48)));
                    let d_lo = vld1q_f32([*sd0.add(b_lo), *sd1.add(b_lo), *sd2.add(b_lo), *sd3.add(b_lo)].as_ptr());
                    let d_hi = vld1q_f32([*sd0.add(b_hi), *sd1.add(b_hi), *sd2.add(b_hi), *sd3.add(b_hi)].as_ptr());
                    let s_lo = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(lo0, lo1), vpaddq_s32(lo2, lo3)));
                    let s_hi = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(hi0, hi1), vpaddq_s32(hi2, hi3)));
                    sums = vfmaq_n_f32(sums, vfmaq_f32(vmulq_f32(s_lo, d_lo), s_hi, d_hi), d);
                }
                let mut arr = [0.0f32; 4];
                vst1q_f32(arr.as_mut_ptr(), vmulq_n_f32(sums, scale));
                for tk in 0..4 {
                    *op.add((t0 + tk) * rows + r) = arr[tk];
                }
            }
        } else {
            let x0p = xp.add(t0 * n_b8_0);
            let x1p = xp.add((t0 + 1) * n_b8_0);
            let x2p = xp.add((t0 + 2) * n_b8_0);
            let x3p = xp.add((t0 + 3) * n_b8_0);
            for r in 0..rows {
                let rp = wp.add(r * row_bytes);
                let mut sums = vdupq_n_f32(0.0);
                for i in 0..nb {
                    let b = rp.add(i * 18);
                    let d = crate::quant::f16_to_f32(u16::from_le_bytes([*b, *b.add(1)]));
                    let qa = vld1_u8(b.add(2));
                    let w0 = vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(qa, mask2), vand_u8(vshr_n_u8(qa, 2), mask2))), sub1);
                    let w1 = vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(vshr_n_u8(qa, 4), mask2), vshr_n_u8(qa, 6))), sub1);
                    let qb = vld1_u8(b.add(10));
                    let w2 = vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(qb, mask2), vand_u8(vshr_n_u8(qb, 2), mask2))), sub1);
                    let w3 = vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vand_u8(vshr_n_u8(qb, 4), mask2), vshr_n_u8(qb, 6))), sub1);
                    let b_lo = i * 2;
                    let b_hi = i * 2 + 1;
                    let dot_tok = |tp: *const BlockQ8_0| -> f32 {
                        let xa = &*tp.add(b_lo);
                        let xb = &*tp.add(b_hi);
                        let da = vld4_s8(xa.qs.as_ptr());
                        let db = vld4_s8(xb.qs.as_ptr());
                        let a0 = sdot(sdot(zero, w0, vcombine_s8(da.0, da.1)), w1, vcombine_s8(da.2, da.3));
                        let a1 = sdot(sdot(zero, w2, vcombine_s8(db.0, db.1)), w3, vcombine_s8(db.2, db.3));
                        xa.d * (vaddvq_s32(a0) as f32) + xb.d * (vaddvq_s32(a1) as f32)
                    };
                    let v = [dot_tok(x0p), dot_tok(x1p), dot_tok(x2p), dot_tok(x3p)];
                    sums = vfmaq_n_f32(sums, vld1q_f32(v.as_ptr()), d);
                }
                let mut arr = [0.0f32; 4];
                vst1q_f32(arr.as_mut_ptr(), vmulq_n_f32(sums, scale));
                for tk in 0..4 {
                    *op.add((t0 + tk) * rows + r) = arr[tk];
                }
            }
        }
        t0 += 4;
    }

    while t0 < n_tok {
        let x_sl = &x_q8_0[t0 * n_b8_0..(t0 + 1) * n_b8_0];
        matvec_q2_0_4rows_sdot(wp, row_bytes, 0, rows, x_sl, op.add(t0 * rows), scale, false);
        t0 += 1;
    }
}

/// Multi-token IQ1_S × Q8_K ARM64 SDOT kernel: looks up IQ1_S codebook ONCE per 4 tokens!
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[allow(clippy::too_many_arguments)]
unsafe fn matmul_iq1_s_ntok_sdot(
    w_exp: &[u8],
    rows: usize,
    row_bytes: usize,
    x_q8_k: &[BlockQ8K],
    n_b8_k: usize,
    n_tok: usize,
    scale: f32,
    out: &mut [f32],
) {
    let wp = w_exp.as_ptr();
    let xp = x_q8_k.as_ptr();
    let op = out.as_mut_ptr();
    let gp = IQ1S_GRID.as_ptr();
    let zero = vdupq_n_s32(0);

    let mut t0 = 0usize;
    while t0 + 3 < n_tok {
        let x0p = xp.add(t0 * n_b8_k);
        let x1p = xp.add((t0 + 1) * n_b8_k);
        let x2p = xp.add((t0 + 2) * n_b8_k);
        let x3p = xp.add((t0 + 3) * n_b8_k);

        for r in 0..rows {
            let rp = wp.add(r * row_bytes);
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;

            for i in 0..n_b8_k {
                let blk = rp.add(i * 50);
                let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
                let qs = blk.add(2);
                let qhp = blk.add(34);
                let xb0 = &*x0p.add(i);
                let xb1 = &*x1p.add(i);
                let xb2 = &*x2p.add(i);
                let xb3 = &*x3p.add(i);

                let mut b0 = 0.0f32;
                let mut b1 = 0.0f32;
                let mut b2 = 0.0f32;
                let mut b3 = 0.0f32;

                for ib in 0..8 {
                    let qh = u16::from_le_bytes([*qhp.add(ib * 2), *qhp.add(ib * 2 + 1)]);
                    let dl = (2 * ((qh >> 12) & 7) + 1) as f32;
                    let delta = if (qh & 0x8000) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };

                    let qoff = ib * 4;
                    let v0 = vreinterpretq_s8_u64(vcombine_u64(
                        vcreate_u64(*gp.add((*qs.add(qoff) as usize) | (((qh & 7) as usize) << 8))),
                        vcreate_u64(*gp.add((*qs.add(qoff + 1) as usize) | ((((qh >> 3) & 7) as usize) << 8))),
                    ));
                    let v1 = vreinterpretq_s8_u64(vcombine_u64(
                        vcreate_u64(*gp.add((*qs.add(qoff + 2) as usize) | ((((qh >> 6) & 7) as usize) << 8))),
                        vcreate_u64(*gp.add((*qs.add(qoff + 3) as usize) | ((((qh >> 9) & 7) as usize) << 8))),
                    ));

                    let xoff = ib * 32;
                    let a0 = sdot(sdot(zero, v0, vld1q_s8(xb0.qs.as_ptr().add(xoff))), v1, vld1q_s8(xb0.qs.as_ptr().add(xoff + 16)));
                    let a1 = sdot(sdot(zero, v0, vld1q_s8(xb1.qs.as_ptr().add(xoff))), v1, vld1q_s8(xb1.qs.as_ptr().add(xoff + 16)));
                    let a2 = sdot(sdot(zero, v0, vld1q_s8(xb2.qs.as_ptr().add(xoff))), v1, vld1q_s8(xb2.qs.as_ptr().add(xoff + 16)));
                    let a3 = sdot(sdot(zero, v0, vld1q_s8(xb3.qs.as_ptr().add(xoff))), v1, vld1q_s8(xb3.qs.as_ptr().add(xoff + 16)));

                    b0 += dl * (vaddvq_s32(a0) as f32 + delta * (xb0.bsums[ib * 2] as i32 + xb0.bsums[ib * 2 + 1] as i32) as f32);
                    b1 += dl * (vaddvq_s32(a1) as f32 + delta * (xb1.bsums[ib * 2] as i32 + xb1.bsums[ib * 2 + 1] as i32) as f32);
                    b2 += dl * (vaddvq_s32(a2) as f32 + delta * (xb2.bsums[ib * 2] as i32 + xb2.bsums[ib * 2 + 1] as i32) as f32);
                    b3 += dl * (vaddvq_s32(a3) as f32 + delta * (xb3.bsums[ib * 2] as i32 + xb3.bsums[ib * 2 + 1] as i32) as f32);
                }
                s0 += d * xb0.d * b0;
                s1 += d * xb1.d * b1;
                s2 += d * xb2.d * b2;
                s3 += d * xb3.d * b3;
            }
            *op.add(t0 * rows + r) = s0 * scale;
            *op.add((t0 + 1) * rows + r) = s1 * scale;
            *op.add((t0 + 2) * rows + r) = s2 * scale;
            *op.add((t0 + 3) * rows + r) = s3 * scale;
        }
        t0 += 4;
    }

    while t0 < n_tok {
        let x_sl = &x_q8_k[t0 * n_b8_k..(t0 + 1) * n_b8_k];
        let inp = QuantInput {
            f32: &[],
            q8_0: &[],
            q8_k: x_sl,
        };
        matvec_rows_slice(GgmlType::IQ1S, wp, row_bytes, 0, rows, inp, op.add(t0 * rows), scale, false);
        t0 += 1;
    }
}

/// Multi-token Q4_0 × Q8_0 ARM64 SDOT kernel.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[allow(clippy::too_many_arguments)]
unsafe fn matmul_q4_0_ntok_sdot(
    w_exp: &[u8],
    rows: usize,
    row_bytes: usize,
    x_q8_0: &[BlockQ8_0],
    n_b8_0: usize,
    n_tok: usize,
    scale: f32,
    out: &mut [f32],
) {
    let wp = w_exp.as_ptr();
    let xp = x_q8_0.as_ptr();
    let op = out.as_mut_ptr();
    let mask_lo = vdupq_n_u8(0x0F);
    let sub8 = vdupq_n_s8(8);
    let zero = vdupq_n_s32(0);

    let mut t0 = 0usize;
    while t0 + 3 < n_tok {
        let x0p = xp.add(t0 * n_b8_0);
        let x1p = xp.add((t0 + 1) * n_b8_0);
        let x2p = xp.add((t0 + 2) * n_b8_0);
        let x3p = xp.add((t0 + 3) * n_b8_0);

        for r in 0..rows {
            let rp = wp.add(r * row_bytes);
            let mut sums = vdupq_n_f32(0.0);
            for i in 0..n_b8_0 {
                let b = rp.add(i * 18);
                let d = crate::quant::f16_to_f32(u16::from_le_bytes([*b, *b.add(1)]));
                let q = vld1q_u8(b.add(2));
                let w_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, mask_lo)), sub8);
                let w_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), sub8);

                let xb0 = &*x0p.add(i);
                let xb1 = &*x1p.add(i);
                let xb2 = &*x2p.add(i);
                let xb3 = &*x3p.add(i);

                let a0 = sdot(sdot(zero, w_lo, vld1q_s8(xb0.qs.as_ptr())), w_hi, vld1q_s8(xb0.qs.as_ptr().add(16)));
                let a1 = sdot(sdot(zero, w_lo, vld1q_s8(xb1.qs.as_ptr())), w_hi, vld1q_s8(xb1.qs.as_ptr().add(16)));
                let a2 = sdot(sdot(zero, w_lo, vld1q_s8(xb2.qs.as_ptr())), w_hi, vld1q_s8(xb2.qs.as_ptr().add(16)));
                let a3 = sdot(sdot(zero, w_lo, vld1q_s8(xb3.qs.as_ptr())), w_hi, vld1q_s8(xb3.qs.as_ptr().add(16)));

                let sum_i = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
                let xd = [xb0.d * d, xb1.d * d, xb2.d * d, xb3.d * d];
                sums = vfmaq_f32(sums, vld1q_f32(xd.as_ptr()), vcvtq_f32_s32(sum_i));
            }
            let s = vmulq_n_f32(sums, scale);
            let mut arr = [0.0f32; 4];
            vst1q_f32(arr.as_mut_ptr(), s);
            *op.add(t0 * rows + r) = arr[0];
            *op.add((t0 + 1) * rows + r) = arr[1];
            *op.add((t0 + 2) * rows + r) = arr[2];
            *op.add((t0 + 3) * rows + r) = arr[3];
        }
        t0 += 4;
    }

    while t0 < n_tok {
        let x_sl = &x_q8_0[t0 * n_b8_0..(t0 + 1) * n_b8_0];
        matvec_q4_0_4rows_sdot(wp, row_bytes, 0, rows, x_sl, op.add(t0 * rows), scale, false);
        t0 += 1;
    }
}

// ============================================================================
// Fast ARM64 NEON Row Dequantizers (for AMX cblas_sgemm tiles)
// ============================================================================

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dequant_q4_0_neon(src: &[u8], out: &mut [f32]) {
    let nb = out.len() / 32;
    let sp = src.as_ptr();
    let op = out.as_mut_ptr();
    let mask_lo = vdupq_n_u8(0x0F);
    let sub8 = vdupq_n_s8(8);

    for i in 0..nb {
        let b = sp.add(i * 18);
        let dv = vdupq_n_f32(crate::quant::f16_to_f32(u16::from_le_bytes([*b, *b.add(1)])));
        let q = vld1q_u8(b.add(2));
        let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, mask_lo)), sub8);
        let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), sub8);

        let dst = op.add(i * 32);
        let lo_l = vmovl_s8(vget_low_s8(lo));
        let lo_h = vmovl_s8(vget_high_s8(lo));
        vst1q_f32(dst, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_l))), dv));
        vst1q_f32(dst.add(4), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_l))), dv));
        vst1q_f32(dst.add(8), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_h))), dv));
        vst1q_f32(dst.add(12), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_h))), dv));

        let hi_l = vmovl_s8(vget_low_s8(hi));
        let hi_h = vmovl_s8(vget_high_s8(hi));
        vst1q_f32(dst.add(16), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_l))), dv));
        vst1q_f32(dst.add(20), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_l))), dv));
        vst1q_f32(dst.add(24), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_h))), dv));
        vst1q_f32(dst.add(28), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_h))), dv));
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dequant_q2_0_neon(src: &[u8], out: &mut [f32]) {
    let nb = out.len() / 64;
    let sp = src.as_ptr();
    let op = out.as_mut_ptr();
    let mask2 = vdupq_n_u8(0x03);
    let sub1 = vdupq_n_s8(1);

    for i in 0..nb {
        let b = sp.add(i * 18);
        let dv = vdupq_n_f32(crate::quant::f16_to_f32(u16::from_le_bytes([*b, *b.add(1)])));
        let q = vld1q_u8(b.add(2));
        // Interleave back into sequential order [b0_0, b0_1, b0_2, b0_3, b1_0, ...] via vst4q_s8!
        let c0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, mask2)), sub1);
        let c1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q, 2), mask2)), sub1);
        let c2 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q, 4), mask2)), sub1);
        let c3 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 6)), sub1);
        let mut tmp = [0i8; 64];
        vst4q_s8(tmp.as_mut_ptr(), int8x16x4_t(c0, c1, c2, c3));

        let dst = op.add(i * 64);
        for g in 0..4 {
            let v = vld1q_s8(tmp.as_ptr().add(g * 16));
            let vl = vmovl_s8(vget_low_s8(v));
            let vh = vmovl_s8(vget_high_s8(v));
            let d = dst.add(g * 16);
            vst1q_f32(d, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(vl))), dv));
            vst1q_f32(d.add(4), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(vl))), dv));
            vst1q_f32(d.add(8), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(vh))), dv));
            vst1q_f32(d.add(12), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(vh))), dv));
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dequant_q8_0_neon(src: &[u8], out: &mut [f32]) {
    let nb = out.len() / 32;
    let sp = src.as_ptr();
    let op = out.as_mut_ptr();

    for i in 0..nb {
        let b = sp.add(i * 34);
        let dv = vdupq_n_f32(crate::quant::f16_to_f32(u16::from_le_bytes([*b, *b.add(1)])));
        let v0 = vld1q_s8(b.add(2).cast());
        let v1 = vld1q_s8(b.add(18).cast());
        let dst = op.add(i * 32);

        let a0 = vmovl_s8(vget_low_s8(v0));
        let a1 = vmovl_s8(vget_high_s8(v0));
        vst1q_f32(dst, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a0))), dv));
        vst1q_f32(dst.add(4), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(a0))), dv));
        vst1q_f32(dst.add(8), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a1))), dv));
        vst1q_f32(dst.add(12), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(a1))), dv));

        let b0 = vmovl_s8(vget_low_s8(v1));
        let b1 = vmovl_s8(vget_high_s8(v1));
        vst1q_f32(dst.add(16), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(b0))), dv));
        vst1q_f32(dst.add(20), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(b0))), dv));
        vst1q_f32(dst.add(24), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(b1))), dv));
        vst1q_f32(dst.add(28), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(b1))), dv));
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dequant_iq1_s_neon(src: &[u8], out: &mut [f32]) {
    let nb = out.len() / 256;
    let sp = src.as_ptr();
    let op = out.as_mut_ptr();
    let gp = IQ1S_GRID.as_ptr();

    for i in 0..nb {
        let blk = sp.add(i * 50);
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let qs = blk.add(2);
        let qhp = blk.add(34);
        let base_out = op.add(i * 256);

        for ib in 0..8 {
            let qh = u16::from_le_bytes([*qhp.add(ib * 2), *qhp.add(ib * 2 + 1)]);
            let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
            let delta = if (qh & 0x8000) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
            let dl_v = vdupq_n_f32(dl);
            let off_v = vdupq_n_f32(dl * delta);
            let qoff = ib * 4;
            let v0 = vreinterpretq_s8_u64(vcombine_u64(
                vcreate_u64(*gp.add((*qs.add(qoff) as usize) | (((qh & 7) as usize) << 8))),
                vcreate_u64(*gp.add((*qs.add(qoff + 1) as usize) | ((((qh >> 3) & 7) as usize) << 8))),
            ));
            let v1 = vreinterpretq_s8_u64(vcombine_u64(
                vcreate_u64(*gp.add((*qs.add(qoff + 2) as usize) | ((((qh >> 6) & 7) as usize) << 8))),
                vcreate_u64(*gp.add((*qs.add(qoff + 3) as usize) | ((((qh >> 9) & 7) as usize) << 8))),
            ));
            let dst = base_out.add(ib * 32);
            let a0 = vmovl_s8(vget_low_s8(v0));
            let a1 = vmovl_s8(vget_high_s8(v0));
            vst1q_f32(dst, vfmaq_f32(off_v, vcvtq_f32_s32(vmovl_s16(vget_low_s16(a0))), dl_v));
            vst1q_f32(dst.add(4), vfmaq_f32(off_v, vcvtq_f32_s32(vmovl_s16(vget_high_s16(a0))), dl_v));
            vst1q_f32(dst.add(8), vfmaq_f32(off_v, vcvtq_f32_s32(vmovl_s16(vget_low_s16(a1))), dl_v));
            vst1q_f32(dst.add(12), vfmaq_f32(off_v, vcvtq_f32_s32(vmovl_s16(vget_high_s16(a1))), dl_v));
            let b0 = vmovl_s8(vget_low_s8(v1));
            let b1 = vmovl_s8(vget_high_s8(v1));
            vst1q_f32(dst.add(16), vfmaq_f32(off_v, vcvtq_f32_s32(vmovl_s16(vget_low_s16(b0))), dl_v));
            vst1q_f32(dst.add(20), vfmaq_f32(off_v, vcvtq_f32_s32(vmovl_s16(vget_high_s16(b0))), dl_v));
            vst1q_f32(dst.add(24), vfmaq_f32(off_v, vcvtq_f32_s32(vmovl_s16(vget_low_s16(b1))), dl_v));
            vst1q_f32(dst.add(28), vfmaq_f32(off_v, vcvtq_f32_s32(vmovl_s16(vget_high_s16(b1))), dl_v));
        }
    }
}

#[derive(Clone, Copy)]
struct SyncMutPtr<T>(*mut T);
unsafe impl<T> Sync for SyncMutPtr<T> {}
unsafe impl<T> Send for SyncMutPtr<T> {}

impl<T> SyncMutPtr<T> {
    #[inline(always)]
    unsafe fn ptr(self) -> *mut T {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{f32_to_f16, quantize_row_q8_0, quantize_row_q8_k, QK8_0, QK_K};

    fn pseudo_bytes(n: usize, seed: u64) -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
                (s >> 24) as u8
            })
            .collect()
    }

    fn pseudo_f32(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (((s >> 33) as f32) / (u32::MAX as f32)) * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn test_4row_ntok_and_amx_sgemm_parity() {
        let pool = ThreadPool::new(4);
        let rows = 13usize;
        let cols = 256usize;
        let n_tok = 6usize;
        let x = pseudo_f32(n_tok * cols, 77);
        let n_b8_0 = cols / QK8_0;
        let n_b8_k = cols / QK_K;
        let mut x_q8_0 = vec![BlockQ8_0::default(); n_tok * n_b8_0];
        let mut x_q8_k = vec![BlockQ8K::default(); n_tok * n_b8_k];
        for t in 0..n_tok {
            quantize_row_q8_0(&x[t * cols..(t + 1) * cols], &mut x_q8_0[t * n_b8_0..(t + 1) * n_b8_0]);
            quantize_row_q8_k(&x[t * cols..(t + 1) * cols], &mut x_q8_k[t * n_b8_k..(t + 1) * n_b8_k]);
        }

        for ty in [GgmlType::Q4_0, GgmlType::Q2_0, GgmlType::Q8_0, GgmlType::IQ1S] {
            let row_bytes = ty.row_bytes(cols);
            let mut w = pseudo_bytes(rows * row_bytes, 999);
            let scale_bits = f32_to_f16(0.05).to_le_bytes();
            let nb = cols / ty.block_size();
            for r in 0..rows {
                for b in 0..nb {
                    let off = r * row_bytes + b * ty.type_size();
                    w[off..off + 2].copy_from_slice(&scale_bits);
                }
            }

            // Reference via scalar dequantize_row + exact dot
            let mut w_f32_ref = vec![0.0f32; rows * cols];
            for r in 0..rows {
                dequantize_row(ty, &w[r * row_bytes..(r + 1) * row_bytes], &mut w_f32_ref[r * cols..(r + 1) * cols]).unwrap();
            }

            // Test NEON dequantize_rows_parallel + AMX batched_matmul_amx
            let mut w_scratch = vec![0.0f32; 8 * cols];
            let mut y_amx = vec![0.0f32; n_tok * rows];
            batched_matmul_amx(&pool, ty, &w, rows, cols, row_bytes, &x, n_tok, 0.5, 0.0, &mut y_amx, rows, 0, &mut w_scratch);

            // Test multi-token quantized kernel
            let mut y_ntok = vec![0.0f32; n_tok * rows];
            matmul_expert_ntok(ty, &w, rows, row_bytes, &x, &x_q8_0, n_b8_0, &x_q8_k, n_b8_k, n_tok, cols, 0.5, &mut y_ntok);

            // Test 4-row matvec_rows_slice on token 0
            let mut y_4r = vec![0.0f32; rows];
            let inp0 = QuantInput { f32: &x[..cols], q8_0: &x_q8_0[..n_b8_0], q8_k: &x_q8_k[..n_b8_k] };
            unsafe { matvec_rows_slice(ty, w.as_ptr(), row_bytes, 0, rows, inp0, y_4r.as_mut_ptr(), 0.5, false) };

            for t in 0..n_tok {
                let inp_t = QuantInput {
                    f32: &x[t * cols..(t + 1) * cols],
                    q8_0: &x_q8_0[t * n_b8_0..(t + 1) * n_b8_0],
                    q8_k: &x_q8_k[t * n_b8_k..(t + 1) * n_b8_k],
                };
                for r in 0..rows {
                    let exact = 0.5 * crate::simd::dot_f32_slices(&w_f32_ref[r * cols..(r + 1) * cols], inp_t.f32);
                    let qref = 0.5 * crate::simd::vec_dot_row(ty, &w[r * row_bytes..(r + 1) * row_bytes], inp_t);
                    let amx = y_amx[t * rows + r];
                    let ntok = y_ntok[t * rows + r];
                    assert!((amx - exact).abs() < 1e-3, "{ty:?} AMX mismatch t={t} r={r}: {amx} vs {exact}");
                    assert!((ntok - qref).abs() < 1e-3, "{ty:?} ntok vs vec_dot_row mismatch t={t} r={r}: {ntok} vs {qref}");
                    if t == 0 {
                        assert!((y_4r[r] - qref).abs() < 1e-3, "{ty:?} 4row vs vec_dot_row mismatch r={r}: {} vs {qref}", y_4r[r]);
                    }
                }
            }
        }
    }
}
