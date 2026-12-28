#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct block_q8_0 {
    half d;
    int8_t qs[32];
};

// ============================================================================
// Helper: Q8_0 8-element dot against two float4 activation vectors
// ============================================================================
inline float q8_dot8(const device block_q8_0* blk, uint il, float4 y0, float4 y1) {
    const device packed_char4* qp = (const device packed_char4*)(blk->qs + il * 8);
    float4 w0 = float4(qp[0]);
    float4 w1 = float4(qp[1]);
    return float(blk->d) * (dot(w0, y0) + dot(w1, y1));
}

inline float q8_dot8_h(const device block_q8_0* blk, uint il, half4 y0, half4 y1) {
    const device packed_char4* qp = (const device packed_char4*)(blk->qs + il * 8);
    half s = dot(half4(qp[0]), y0) + dot(half4(qp[1]), y1);
    return float(blk->d) * float(s);
}

inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// ============================================================================
// 1. Token Embedding Lookup (Q8_0) + RMSNorm (works for T >= 1)
// Grid: (T, 1, 1), TG: (256, 1, 1)
// ============================================================================
struct EmbedParams {
    ulong emb_off;
    ulong norm_off;
    uint n_embd;
    uint vocab_unpadded;
    float rms_eps;
};

kernel void embed_rmsnorm_q8_0(
    const device uchar* weights [[buffer(0)]],
    const device uint* tokens   [[buffer(1)]],
    device float* out_x         [[buffer(2)]],
    constant EmbedParams& p     [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]
) {
    uint tok = min(tokens[tgpig], p.vocab_unpadded - 1u);
    uint nb = p.n_embd / 32u;
    ulong row_bytes = ulong(nb) * 34ul;
    const device block_q8_0* row = (const device block_q8_0*)(weights + p.emb_off + ulong(tok) * row_bytes);
    const device float* norm_w = (const device float*)(weights + p.norm_off);
    device float* dst = out_x + ulong(tgpig) * p.n_embd;

    float ss = 0.0f;
    for (uint i = tid; i < p.n_embd; i += 256u) {
        uint ib = i >> 5;
        uint iq = i & 31u;
        float v = float(row[ib].d) * float(row[ib].qs[iq]);
        dst[i] = v;
        ss += v * v;
    }

    threadgroup float sg_sums[8];
    ss = simd_sum(ss);
    if (tiisg == 0u) sg_sums[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_ss = (tiisg < 8u) ? sg_sums[tiisg] : 0.0f;
    total_ss = simd_sum(total_ss);
    if (tid == 0u) sg_sums[0] = rsqrt(total_ss / float(p.n_embd) + p.rms_eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = sg_sums[0];
    for (uint i = tid; i < p.n_embd; i += 256u) {
        dst[i] = dst[i] * inv * norm_w[i];
    }
}

// ============================================================================
// 2. Block Attention Residual Mix (+ optional fused RMSNorm per query)
// states = [blocks[0..n_blocks], cur], each [T, n_embd]
// Grid: (T, 1, 1), TG: (256, 1, 1)
// ============================================================================
struct MixParams {
    ulong queries_off;  // [n_queries, n_embd] F32 in weights
    ulong norm0_off;    // optional F32 norm weights (0 = disabled)
    ulong norm1_off;
    ulong norm2_off;
    uint n_blocks;
    uint n_queries;
    uint n_embd;
    uint T;
    uint block_stride;  // elements per block slot (= max_T * n_embd)
    uint block_start;   // starting block slot index (0 normally, or prelude+1 for bank)
    uint apply_norm;    // 0 = none, 1 = apply norm0 to all queries, 3 = separate norm0/1/2
    float rms_eps;
};

kernel void mix_states_kernel(
    const device uchar* weights [[buffer(0)]],
    const device float* blocks  [[buffer(1)]],
    const device float* cur     [[buffer(2)]],
    device float* out           [[buffer(3)]], // [n_queries, T, n_embd]
    constant MixParams& p       [[buffer(4)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]
) {
    uint t = tgpig;
    uint n_states = p.n_blocks + 1u;
    uint n4 = p.n_embd >> 2;
    const device float4* q4 = (const device float4*)(weights + p.queries_off);

    threadgroup float sg_ss[16][8];
    threadgroup float sg_d[4][16][8];
    threadgroup float scores[4][16];
    threadgroup float sg_tmp[8];

    // Pass 1: vectorized float4 pass over ALL states with ZERO barriers inside the loop!
    for (uint s = 0u; s < n_states; ++s) {
        const device float4* st4 = (const device float4*)((s < p.n_blocks)
            ? (blocks + ulong(p.block_start + s) * p.block_stride + ulong(t) * p.n_embd)
            : (cur + ulong(t) * p.n_embd));

        float ss = 0.0f;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (uint i = tid; i < n4; i += 256u) {
            float4 v = st4[i];
            ss += dot(v, v);
            d0 += dot(v, q4[i]);
            if (p.n_queries > 1u) d1 += dot(v, q4[n4 + i]);
            if (p.n_queries > 2u) d2 += dot(v, q4[2u * n4 + i]);
            if (p.n_queries > 3u) d3 += dot(v, q4[3u * n4 + i]);
        }

        ss = simd_sum(ss);
        d0 = simd_sum(d0);
        if (p.n_queries > 1u) d1 = simd_sum(d1);
        if (p.n_queries > 2u) d2 = simd_sum(d2);
        if (p.n_queries > 3u) d3 = simd_sum(d3);

        if (tiisg == 0u) {
            sg_ss[s][sgitg] = ss;
            sg_d[0][s][sgitg] = d0;
            if (p.n_queries > 1u) sg_d[1][s][sgitg] = d1;
            if (p.n_queries > 2u) sg_d[2][s][sgitg] = d2;
            if (p.n_queries > 3u) sg_d[3][s][sgitg] = d3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Single-thread softmax over all states & queries (n_states <= 10, n_queries <= 4)
    if (tid == 0u) {
        float inv_sqrt_d = rsqrt(float(p.n_embd));
        float inv_rms[16];
        for (uint s = 0u; s < n_states; ++s) {
            float tot = sg_ss[s][0] + sg_ss[s][1] + sg_ss[s][2] + sg_ss[s][3] +
                        sg_ss[s][4] + sg_ss[s][5] + sg_ss[s][6] + sg_ss[s][7];
            inv_rms[s] = rsqrt(tot / float(p.n_embd) + 1e-6f);
        }
        for (uint q = 0u; q < p.n_queries; ++q) {
            float mx = -1e30f;
            for (uint s = 0u; s < n_states; ++s) {
                float td = sg_d[q][s][0] + sg_d[q][s][1] + sg_d[q][s][2] + sg_d[q][s][3] +
                           sg_d[q][s][4] + sg_d[q][s][5] + sg_d[q][s][6] + sg_d[q][s][7];
                float sc = td * inv_rms[s] * inv_sqrt_d;
                scores[q][s] = sc;
                mx = max(mx, sc);
            }
            float sum = 0.0f;
            for (uint s = 0u; s < n_states; ++s) {
                float e = exp(scores[q][s] - mx);
                scores[q][s] = e;
                sum += e;
            }
            float inv_sum = 1.0f / sum;
            for (uint s = 0u; s < n_states; ++s) {
                scores[q][s] *= inv_sum * inv_rms[s];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2: vectorized float4 weighted sum + optional fused RMSNorm per query
    ulong q_stride4 = ulong(p.T) * n4;
    for (uint q = 0u; q < p.n_queries; ++q) {
        device float4* dst4 = (device float4*)out + ulong(q) * q_stride4 + ulong(t) * n4;
        float ss = 0.0f;
        for (uint i = tid; i < n4; i += 256u) {
            float4 acc = float4(0.0f);
            for (uint s = 0u; s < n_states; ++s) {
                const device float4* st4 = (const device float4*)((s < p.n_blocks)
                    ? (blocks + ulong(p.block_start + s) * p.block_stride + ulong(t) * p.n_embd)
                    : (cur + ulong(t) * p.n_embd));
                acc += scores[q][s] * st4[i];
            }
            dst4[i] = acc;
            if (p.apply_norm != 0u) ss += dot(acc, acc);
        }
        if (p.apply_norm != 0u) {
            ss = simd_sum(ss);
            if (tiisg == 0u) sg_tmp[sgitg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot_ss = simd_sum((tiisg < 8u) ? sg_tmp[tiisg] : 0.0f);
            float inv = rsqrt(tot_ss / float(p.n_embd) + p.rms_eps);
            ulong noff = (p.apply_norm == 1u) ? p.norm0_off :
                         (q == 0u ? p.norm0_off : (q == 1u ? p.norm1_off : p.norm2_off));
            const device float4* nw4 = (const device float4*)(weights + noff);
            for (uint i = tid; i < n4; i += 256u) {
                dst4[i] = dst4[i] * inv * nw4[i];
            }
            if (q + 1u < p.n_queries) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

// ============================================================================
// 2b. Decode 1-Pass Register-Cached Block Attention Residual Mix (T=1, n_states <= 12, n4 <= 1024)
// Holds all n_states in registers -> 1 DRAM pass instead of 5, 1.58x faster on 115 decode calls!
// Grid: (1, 1, 1), TG: (ceil((n_embd/4)/32)*32, 1, 1)  (576 threads for n_embd=2304)
// ============================================================================
kernel void mix_states_dec_1pass(
    const device uchar* weights [[buffer(0)]],
    const device float* blocks  [[buffer(1)]],
    const device float* cur     [[buffer(2)]],
    device float* out           [[buffer(3)]],
    constant MixParams& p       [[buffer(4)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]
) {
    uint n_states = p.n_blocks + 1u;
    uint n4 = p.n_embd >> 2;
    uint n_sg = (n4 + 31u) >> 5;
    bool active = (tid < n4);

    const device float4* q4 = (const device float4*)(weights + p.queries_off);
    float4 qv0 = active ? q4[tid] : float4(0.0f);
    float4 qv1 = (active && p.n_queries > 1u) ? q4[n4 + tid] : float4(0.0f);
    float4 qv2 = (active && p.n_queries > 2u) ? q4[2u * n4 + tid] : float4(0.0f);
    float4 qv3 = (active && p.n_queries > 3u) ? q4[3u * n4 + tid] : float4(0.0f);

    float4 st_reg[12];
    threadgroup float sg_ss[12][32];
    threadgroup float sg_d[4][12][32];
    threadgroup float scores[4][12];
    threadgroup float sg_norm[4][32];

    for (uint s = 0u; s < n_states; ++s) {
        float4 v = float4(0.0f);
        if (active) {
            const device float4* st4 = (const device float4*)((s < p.n_blocks)
                ? (blocks + ulong(p.block_start + s) * p.block_stride)
                : cur);
            v = st4[tid];
        }
        st_reg[s] = v;

        float ss = simd_sum(dot(v, v));
        float d0 = simd_sum(dot(v, qv0));
        float d1 = (p.n_queries > 1u) ? simd_sum(dot(v, qv1)) : 0.0f;
        float d2 = (p.n_queries > 2u) ? simd_sum(dot(v, qv2)) : 0.0f;
        float d3 = (p.n_queries > 3u) ? simd_sum(dot(v, qv3)) : 0.0f;

        if (tiisg == 0u) {
            sg_ss[s][sgitg] = ss;
            sg_d[0][s][sgitg] = d0;
            if (p.n_queries > 1u) sg_d[1][s][sgitg] = d1;
            if (p.n_queries > 2u) sg_d[2][s][sgitg] = d2;
            if (p.n_queries > 3u) sg_d[3][s][sgitg] = d3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0u) {
        float inv_sqrt_d = rsqrt(float(p.n_embd));
        float inv_rms[12];
        for (uint s = 0u; s < n_states; ++s) {
            float tot = simd_sum((tiisg < n_sg) ? sg_ss[s][tiisg] : 0.0f);
            inv_rms[s] = rsqrt(tot / float(p.n_embd) + 1e-6f);
        }
        for (uint q = 0u; q < p.n_queries; ++q) {
            float sc[12];
            float mx = -1e30f;
            for (uint s = 0u; s < n_states; ++s) {
                float td = simd_sum((tiisg < n_sg) ? sg_d[q][s][tiisg] : 0.0f);
                sc[s] = td * inv_rms[s] * inv_sqrt_d;
                mx = max(mx, sc[s]);
            }
            if (tiisg == 0u) {
                float sum = 0.0f;
                for (uint s = 0u; s < n_states; ++s) {
                    float e = exp(sc[s] - mx);
                    sc[s] = e;
                    sum += e;
                }
                float inv_sum = 1.0f / sum;
                for (uint s = 0u; s < n_states; ++s) {
                    scores[q][s] = sc[s] * inv_sum * inv_rms[s];
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    for (uint s = 0u; s < n_states; ++s) {
        float4 v = st_reg[s];
        a0 += scores[0][s] * v;
        if (p.n_queries > 1u) a1 += scores[1][s] * v;
        if (p.n_queries > 2u) a2 += scores[2][s] * v;
        if (p.n_queries > 3u) a3 += scores[3][s] * v;
    }

    if (p.apply_norm == 0u) {
        if (active) {
            ((device float4*)out)[tid] = a0;
            if (p.n_queries > 1u) ((device float4*)out)[n4 + tid] = a1;
            if (p.n_queries > 2u) ((device float4*)out)[2u * n4 + tid] = a2;
            if (p.n_queries > 3u) ((device float4*)out)[3u * n4 + tid] = a3;
        }
    } else {
        float ss0 = simd_sum(dot(a0, a0));
        float ss1 = (p.n_queries > 1u) ? simd_sum(dot(a1, a1)) : 0.0f;
        float ss2 = (p.n_queries > 2u) ? simd_sum(dot(a2, a2)) : 0.0f;
        if (tiisg == 0u) {
            sg_norm[0][sgitg] = ss0;
            if (p.n_queries > 1u) sg_norm[1][sgitg] = ss1;
            if (p.n_queries > 2u) sg_norm[2][sgitg] = ss2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv0 = rsqrt(simd_sum((tiisg < n_sg) ? sg_norm[0][tiisg] : 0.0f) / float(p.n_embd) + p.rms_eps);
        float inv1 = (p.n_queries > 1u) ? rsqrt(simd_sum((tiisg < n_sg) ? sg_norm[1][tiisg] : 0.0f) / float(p.n_embd) + p.rms_eps) : 0.0f;
        float inv2 = (p.n_queries > 2u) ? rsqrt(simd_sum((tiisg < n_sg) ? sg_norm[2][tiisg] : 0.0f) / float(p.n_embd) + p.rms_eps) : 0.0f;
        if (active) {
            const device float4* nw0 = (const device float4*)(weights + p.norm0_off);
            ((device float4*)out)[tid] = a0 * inv0 * nw0[tid];
            if (p.n_queries > 1u) {
                const device float4* nw1 = (const device float4*)(weights + (p.apply_norm == 1u ? p.norm0_off : p.norm1_off));
                ((device float4*)out)[n4 + tid] = a1 * inv1 * nw1[tid];
            }
            if (p.n_queries > 2u) {
                const device float4* nw2 = (const device float4*)(weights + (p.apply_norm == 1u ? p.norm0_off : p.norm2_off));
                ((device float4*)out)[2u * n4 + tid] = a2 * inv2 * nw2[tid];
            }
        }
    }
}

// ============================================================================
// 3. Standalone RMSNorm (works for 1 or 3 streams, T >= 1)
// Grid: (T, n_streams, 1), TG: (256, 1, 1)
// ============================================================================
struct RmsNormParams {
    ulong norm0_off;
    ulong norm1_off;
    ulong norm2_off;
    uint n_embd;
    uint T;
    uint separate_norms; // 0 = all use norm0_off, 1 = norm0/1/2
    float rms_eps;
};

kernel void rmsnorm_multi_kernel(
    const device uchar* weights [[buffer(0)]],
    const device float* src     [[buffer(1)]],
    device float* dst           [[buffer(2)]],
    constant RmsNormParams& p   [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]],
    uint tiisg  [[thread_index_in_simdgroup]],
    uint sgitg  [[simdgroup_index_in_threadgroup]]
) {
    uint t = tgpig.x;
    uint st = tgpig.y;
    ulong off = (ulong(st) * p.T + t) * p.n_embd;
    const device float* x = src + off;
    device float* y = dst + off;
    ulong noff = (p.separate_norms == 0u) ? p.norm0_off :
                 (st == 0u ? p.norm0_off : (st == 1u ? p.norm1_off : p.norm2_off));
    const device float* nw = (const device float*)(weights + noff);

    float ss = 0.0f;
    for (uint i = tid; i < p.n_embd; i += 256u) {
        float v = x[i];
        ss += v * v;
    }
    threadgroup float sg_buf[8];
    ss = simd_sum(ss);
    if (tiisg == 0u) sg_buf[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_ss = (tiisg < 8u) ? sg_buf[tiisg] : 0.0f;
    tot_ss = simd_sum(tot_ss);
    if (tid == 0u) sg_buf[0] = rsqrt(tot_ss / float(p.n_embd) + p.rms_eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = sg_buf[0];
    for (uint i = tid; i < p.n_embd; i += 256u) {
        y[i] = x[i] * inv * nw[i];
    }
}

// ============================================================================
// 4. Loop Control Input Prep: concat([RMSNorm(cur, 1e-6), RMSNorm(msg, 1e-6)])
// Handles n_ctrl streams (3 for Q/K/V, or 1 for FFN) over T tokens
// Grid: (T, n_ctrl, 1), TG: (256, 1, 1)
// ============================================================================
struct LoopPrepParams {
    uint n_embd;
    uint T;
    uint cur_broadcast; // 1 if all 3 streams read from cur[0] (SWA), 0 if cur[c]
    uint msg_base_idx;  // 0 for Q/K/V, 3 for FFN
};

kernel void loop_ctrl_prep(
    const device float* cur_buf [[buffer(0)]], // [1 or 3, T, n_embd]
    const device float* msg_buf [[buffer(1)]], // [4, T, n_embd]
    device float* ctrl_in       [[buffer(2)]], // [n_ctrl, T, 2 * n_embd]
    device float* cur_expanded  [[buffer(3)]], // [n_ctrl, T, n_embd] (copy if cur_broadcast)
    constant LoopPrepParams& p  [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]],
    uint tiisg  [[thread_index_in_simdgroup]],
    uint sgitg  [[simdgroup_index_in_threadgroup]]
) {
    uint t = tgpig.x;
    uint c = tgpig.y;
    uint cur_slot = p.cur_broadcast ? 0u : c;
    const device float* x = cur_buf + (ulong(cur_slot) * p.T + t) * p.n_embd;
    const device float* m = msg_buf + (ulong(p.msg_base_idx + c) * p.T + t) * p.n_embd;
    device float* dst = ctrl_in + (ulong(c) * p.T + t) * (2u * p.n_embd);

    float ss_x = 0.0f;
    float ss_m = 0.0f;
    for (uint i = tid; i < p.n_embd; i += 256u) {
        float vx = x[i];
        float vm = m[i];
        ss_x += vx * vx;
        ss_m += vm * vm;
        if (p.cur_broadcast && c > 0u) {
            cur_expanded[(ulong(c) * p.T + t) * p.n_embd + i] = vx;
        }
    }

    threadgroup float sg_x[8], sg_m[8];
    ss_x = simd_sum(ss_x);
    ss_m = simd_sum(ss_m);
    if (tiisg == 0u) {
        sg_x[sgitg] = ss_x;
        sg_m[sgitg] = ss_m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tx = simd_sum((tiisg < 8u) ? sg_x[tiisg] : 0.0f);
    float tm = simd_sum((tiisg < 8u) ? sg_m[tiisg] : 0.0f);
    if (tid == 0u) {
        sg_x[0] = rsqrt(tx / float(p.n_embd) + 1e-6f);
        sg_m[0] = rsqrt(tm / float(p.n_embd) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ix = sg_x[0];
    float im = sg_m[0];
    for (uint i = tid; i < p.n_embd; i += 256u) {
        dst[i] = x[i] * ix;
        dst[p.n_embd + i] = m[i] * im;
    }
}

// ============================================================================
// 5. F32 Matvec (for Loop Controllers & Router at T=1) — 16SG/1row (512 thr, 410 GB/s!)
// Grid: (N, 1, n_ctrl), TG: (32, 16, 1)
// ============================================================================
struct F32MvMultiParams {
    ulong w_off[3];
    uint N;
    uint K;
    uint x_stride; // elements per ctrl in x
    uint y_stride; // elements per ctrl in y
};

kernel void f32_mv_multi(
    const device uchar* weights [[buffer(0)]],
    const device float* x_buf   [[buffer(1)]],
    device float* y_buf         [[buffer(2)]],
    constant F32MvMultiParams& p [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tiisg  [[thread_index_in_simdgroup]],
    uint sgitg  [[simdgroup_index_in_threadgroup]]
) {
    uint r = tgpig.x;
    uint c = tgpig.z;
    if (r >= p.N) return;

    const device float4* w4 = (const device float4*)((const device float*)(weights + p.w_off[c]) + ulong(r) * p.K);
    const device float4* x4 = (const device float4*)(x_buf + ulong(c) * p.x_stride);

    uint k4 = p.K >> 2;
    float s = 0.0f;
    uint tid = sgitg * 32u + tiisg;
    for (uint i = tid; i < k4; i += 512u) {
        s += dot(w4[i], x4[i]);
    }

    threadgroup float sh[16];
    s = simd_sum(s);
    if (tiisg == 0u) sh[sgitg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u) {
        float tot = simd_sum((tiisg < 16u) ? sh[tiisg] : 0.0f);
        if (tiisg == 0u) {
            y_buf[ulong(c) * p.y_stride + r] = tot;
        }
    }
}

// Coalesced Loop Control Apply (16 lanes/row, 2 rows/SG, 8 rows/TG -> 486 GB/s at T=1!)
// Grid: (ceil(n_embd / 8), T, n_ctrl), TG: (32, 4, 1)
struct LoopApplyParams {
    ulong gain_off[3];
    ulong forget_off[3];
    uint n_embd;
    uint rank; // 64
    uint T;
    uint msg_base_idx; // 0 for Q/K/V, 3 for FFN
};

kernel void loop_ctrl_apply_fused(
    const device uchar* weights [[buffer(0)]],
    const device float* h_buf   [[buffer(1)]], // [n_ctrl, T, rank]
    const device float* msg_buf [[buffer(2)]], // [4, T, n_embd]
    device float* cur_buf       [[buffer(3)]], // [n_ctrl, T, n_embd] in-place!
    constant LoopApplyParams& p [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tiisg  [[thread_index_in_simdgroup]],
    uint sgitg  [[simdgroup_index_in_threadgroup]]
) {
    uint row = tgpig.x * 8u + sgitg * 2u + (tiisg >> 4);
    uint lane16 = tiisg & 15u;
    uint t = tgpig.y;
    uint c = tgpig.z;
    if (row >= p.n_embd || t >= p.T) return;

    const device float4* h4 = (const device float4*)(h_buf + (ulong(c) * p.T + t) * p.rank);
    const device float4* wg4 = (const device float4*)((const device float*)(weights + p.gain_off[c]) + ulong(row) * p.rank);
    const device float4* wf4 = (const device float4*)((const device float*)(weights + p.forget_off[c]) + ulong(row) * p.rank);

    float g = 0.0f;
    float f = 0.0f;
    uint r4 = p.rank >> 2;
    for (uint k = lane16; k < r4; k += 16u) {
        float4 hv = h4[k];
        g += dot(wg4[k], hv);
        f += dot(wf4[k], hv);
    }
    g += simd_shuffle_xor(g, 8u); g += simd_shuffle_xor(g, 4u); g += simd_shuffle_xor(g, 2u); g += simd_shuffle_xor(g, 1u);
    f += simd_shuffle_xor(f, 8u); f += simd_shuffle_xor(f, 4u); f += simd_shuffle_xor(f, 2u); f += simd_shuffle_xor(f, 1u);

    if (lane16 == 0u) {
        g = tanh(g);
        f = tanh(f);
        ulong cur_idx = (ulong(c) * p.T + t) * p.n_embd + row;
        ulong msg_idx = (ulong(p.msg_base_idx + c) * p.T + t) * p.n_embd + row;
        float cv = cur_buf[cur_idx];
        cur_buf[cur_idx] = cv - f * cv + g * msg_buf[msg_idx];
    }
}

// ============================================================================
// 6. Switchless Fused Decode Attention Projections (1SG/1row, half4 dot -> 451 GB/s!)
// Writes into ONE contiguous 256B-aligned output buffer via seg.out_off!
// Grid: (ceil(total_rows / 4), 1, 1), TG: (32, 4, 1)
// ============================================================================
struct SegDesc {
    ulong w_off;
    uint row_start;
    uint row_end;
    uint inp_idx;  // 0=in_q, 1=in_k, 2=in_v
    uint out_off;  // float offset inside contiguous attn_proj buffer
};

struct FusedAttnProjParams {
    SegDesc segs[8];
    uint n_segs;
    uint n_embd;
    uint total_rows;
};

kernel void fused_attn_proj_q8_0(
    const device uchar* weights [[buffer(0)]],
    const device float* in_qkv  [[buffer(1)]], // [3, n_embd]
    device float* out_all       [[buffer(2)]], // contiguous 256B-aligned Q/K/V/Gate/Rel/Sink/Kdyn/Vdyn
    constant FusedAttnProjParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]
) {
    uint gr0 = (tgpig * 4u + sgitg) * 2u;
    if (gr0 >= p.total_rows) return;

    uint seg_i = 0u;
    for (uint s = 0u; s < p.n_segs; ++s) {
        if (gr0 >= p.segs[s].row_start && gr0 < p.segs[s].row_end) {
            seg_i = s;
            break;
        }
    }
    SegDesc seg = p.segs[seg_i];
    uint r0 = gr0 - seg.row_start;
    bool has2 = (gr0 + 1u < p.total_rows);
    bool same_seg = has2 && (gr0 + 1u < seg.row_end);

    uint nb = p.n_embd / 32u;
    ulong row_bytes = ulong(nb) * 34ul;
    const device uchar* wbase = weights + seg.w_off + ulong(r0) * row_bytes;
    const device float* x = in_qkv + ulong(seg.inp_idx) * p.n_embd;

    uint ix = tiisg >> 2;  // 0..7
    uint il = tiisg & 3u;  // 0..3

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (uint ib = ix; ib < nb; ib += 8u) {
        const device float4* xp = (const device float4*)(x + ib * 32u + il * 8u);
        half4 y0 = half4(xp[0]);
        half4 y1 = half4(xp[1]);
        ulong boff = ulong(ib) * 34ul;
        sum0 += q8_dot8_h((const device block_q8_0*)(wbase + boff), il, y0, y1);
        if (same_seg) {
            sum1 += q8_dot8_h((const device block_q8_0*)(wbase + row_bytes + boff), il, y0, y1);
        }
    }

    sum0 = simd_sum(sum0);
    if (tiisg == 0u) {
        out_all[seg.out_off + r0] = sum0;
    }
    if (same_seg) {
        sum1 = simd_sum(sum1);
        if (tiisg == 0u) {
            out_all[seg.out_off + r0 + 1u] = sum1;
        }
    } else if (has2) {
        uint gr1 = gr0 + 1u;
        uint seg_i1 = seg_i + 1u;
        for (uint s = seg_i + 1u; s < p.n_segs; ++s) {
            if (gr1 >= p.segs[s].row_start && gr1 < p.segs[s].row_end) {
                seg_i1 = s;
                break;
            }
        }
        SegDesc seg1 = p.segs[seg_i1];
        uint r1 = gr1 - seg1.row_start;
        const device uchar* w1 = weights + seg1.w_off + ulong(r1) * row_bytes;
        const device float* x1 = in_qkv + ulong(seg1.inp_idx) * p.n_embd;
        float s1 = 0.0f;
        for (uint ib = ix; ib < nb; ib += 8u) {
            const device float4* xp = (const device float4*)(x1 + ib * 32u + il * 8u);
            s1 += q8_dot8_h((const device block_q8_0*)(w1 + ulong(ib) * 34ul), il, half4(xp[0]), half4(xp[1]));
        }
        s1 = simd_sum(s1);
        if (tiisg == 0u) {
            out_all[seg1.out_off + r1] = s1;
        }
    }
}

// Fast 1-SG-per-2-rows Q8_0 Matvec (0 barriers, 0 shmem, exact K/256 iters — ideal for Wo!)
// Grid: (ceil(N / 8), 1, 1), TG: (32, 4, 1)
struct Q8MvParams {
    ulong w_off;
    uint N;
    uint K;
    float softcap; // 0 = disabled
};

kernel void q8_0_mv_1sg(
    const device uchar* weights [[buffer(0)]],
    const device float* x       [[buffer(1)]],
    device float* y             [[buffer(2)]],
    constant Q8MvParams& p      [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]
) {
    uint r0 = (tgpig * 4u + sgitg) * 2u;
    if (r0 >= p.N) return;
    uint nr = min(2u, p.N - r0);

    uint nb = p.K / 32u;
    ulong row_bytes = ulong(nb) * 34ul;
    const device uchar* wbase = weights + p.w_off + ulong(r0) * row_bytes;

    uint ix = tiisg >> 2;
    uint il = tiisg & 3u;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (uint ib = ix; ib < nb; ib += 8u) {
        const device float4* xp = (const device float4*)(x + ib * 32u + il * 8u);
        float4 y0 = xp[0];
        float4 y1 = xp[1];
        sum0 += q8_dot8((const device block_q8_0*)(wbase + ulong(ib) * 34ul), il, y0, y1);
        if (nr > 1u) {
            sum1 += q8_dot8((const device block_q8_0*)(wbase + row_bytes + ulong(ib) * 34ul), il, y0, y1);
        }
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);

    if (tiisg == 0u) {
        if (p.softcap > 0.0f) {
            sum0 = p.softcap * tanh(sum0 / p.softcap);
            sum1 = p.softcap * tanh(sum1 / p.softcap);
        }
        y[r0] = sum0;
        if (nr > 1u) y[r0 + 1u] = sum1;
    }
}

// ============================================================================
// 7. Generic 4-SG-per-4-rows Q8_0 Matvec (LM Head 200K — 2x activation reuse!)
// Grid: (ceil(N / 4), 1, 1), TG: (32, 4, 1)
// ============================================================================

kernel void q8_0_mv(
    const device uchar* weights [[buffer(0)]],
    const device float* x       [[buffer(1)]],
    device float* y             [[buffer(2)]],
    constant Q8MvParams& p      [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]
) {
    uint r0 = tgpig * 4u;
    if (r0 >= p.N) return;
    uint nr = min(4u, p.N - r0);

    uint nb = p.K / 32u;
    ulong row_bytes = ulong(nb) * 34ul;
    const device uchar* wbase = weights + p.w_off + ulong(r0) * row_bytes;

    uint ix = tiisg >> 2;
    uint il = tiisg & 3u;
    uint ib0 = sgitg * 8u + ix;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float sum3 = 0.0f;
    for (uint ib = ib0; ib < nb; ib += 32u) {
        const device float4* xp = (const device float4*)(x + ib * 32u + il * 8u);
        float4 y0 = xp[0];
        float4 y1 = xp[1];
        ulong boff = ulong(ib) * 34ul;

        sum0 += q8_dot8((const device block_q8_0*)(wbase + boff), il, y0, y1);
        if (nr > 1u) {
            sum1 += q8_dot8((const device block_q8_0*)(wbase + row_bytes + boff), il, y0, y1);
        }
        if (nr > 2u) {
            sum2 += q8_dot8((const device block_q8_0*)(wbase + 2ul * row_bytes + boff), il, y0, y1);
        }
        if (nr > 3u) {
            sum3 += q8_dot8((const device block_q8_0*)(wbase + 3ul * row_bytes + boff), il, y0, y1);
        }
    }

    threadgroup float sh[4][4];
    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    sum2 = simd_sum(sum2);
    sum3 = simd_sum(sum3);
    if (tiisg == 0u) {
        sh[0][sgitg] = sum0;
        sh[1][sgitg] = sum1;
        sh[2][sgitg] = sum2;
        sh[3][sgitg] = sum3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0u && tiisg < nr) {
        float val = sh[tiisg][0] + sh[tiisg][1] + sh[tiisg][2] + sh[tiisg][3];
        if (p.softcap > 0.0f) {
            val = p.softcap * tanh(val / p.softcap);
        }
        y[r0 + tiisg] = val;
    }
}

// ============================================================================
// 8. Fused Decode ShortConv(K,V) + L2 Clip(Q,K,R) + V RMSNorm + tau + F16 KV Store
// ONE single dispatch for all of Steps 3, 4, 5 at T = 1!
// Grid: (n_head + n_head_kv, 2, 1), TG: (128, 1, 1)
//   x < n_head_kv, y==0 -> K ShortConv + L2 clip + KV store
//   x < n_head_kv, y==1 -> V ShortConv + RMSNorm + KV store
//   x >= n_head_kv, y==0 -> Q clip + tau
//   x >= n_head_kv, y==1 -> R clip + tau
// ============================================================================
struct DecodePostQkvParams {
    ulong k_conv_off;
    ulong v_conv_off;
    ulong q_clip_off;
    ulong rel_clip_off;
    ulong kv_slot_off;     // in half elements for this slot's K/V cache
    ulong conv_hist_base;  // in floats for this slot's conv_hist
    uint kv_cap;
    uint pos;
    uint n_head;
    uint n_head_kv;
    uint head_dim;         // 128
    uint n_rel;            // 16
    uint l_cache;          // 4
    uint is_swa;
    float qk_clip;
    float rel_clip;
    float rms_eps;
    float tau;
};

kernel void decode_post_qkv_fused(
    const device uchar* weights [[buffer(0)]],
    device float* q_buf         [[buffer(1)]],
    device float* k_buf         [[buffer(2)]],
    device float* v_buf         [[buffer(3)]],
    device float* r_buf         [[buffer(4)]],
    const device float* k_dyn   [[buffer(5)]],
    const device float* v_dyn   [[buffer(6)]],
    device float* conv_hist     [[buffer(7)]],
    device half* kv_k           [[buffer(8)]],
    device half* kv_v           [[buffer(9)]],
    constant DecodePostQkvParams& p [[buffer(10)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]],
    uint tiisg  [[thread_index_in_simdgroup]],
    uint sgitg  [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sg_sum[4];
    uint kv_dim = p.n_head_kv * p.head_dim;
    uint h_len = p.l_cache - 1u; // 3

    if (tgpig.x < p.n_head_kv) {
        uint h = tgpig.x;
        uint ch = h * p.head_dim + tid;
        bool is_v = (tgpig.y == 1u);

        device float* vec = is_v ? v_buf : k_buf;
        const device float* w = (const device float*)(weights + (is_v ? p.v_conv_off : p.k_conv_off)) + ch * p.l_cache;
        device float* hist = conv_hist + p.conv_hist_base + (is_v ? ulong(kv_dim) * h_len : 0ul) + ulong(ch) * h_len;

        float x_cur = vec[ch];
        float h0 = hist[0];
        float h1 = hist[1];
        float h2 = hist[2];

        float sum = x_cur * w[3] + h0 * w[0] + h1 * w[1] + h2 * w[2];
        float scale;
        if (p.is_swa == 0u) {
            const device float* dt = (is_v ? v_dyn : k_dyn) + h * p.l_cache;
            sum += dt[0] * x_cur + dt[1] * h2 + dt[2] * h1 + dt[3] * h0;
            scale = rsqrt(float(2u * p.l_cache + 1u));
        } else {
            scale = rsqrt(float(p.l_cache + 1u));
        }

        // Shift history
        hist[0] = h1;
        hist[1] = h2;
        hist[2] = x_cur;

        float val = (x_cur + sum) * scale;

        // Reduce sum of squares across head_dim=128
        float ss = simd_sum(val * val);
        if (tiisg == 0u) sg_sum[sgitg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (tiisg < 4u) ? sg_sum[tiisg] : 0.0f;
        tot = simd_sum(tot);
        if (tid == 0u) {
            if (is_v) {
                sg_sum[0] = rsqrt(tot / float(p.head_dim) + p.rms_eps);
            } else {
                float norm = sqrt(tot);
                sg_sum[0] = (norm > p.qk_clip) ? (p.qk_clip / norm) : 1.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        val *= sg_sum[0];

        // Store directly to F16 KV cache ring slot
        uint idx = p.pos % p.kv_cap;
        ulong kv_idx = p.kv_slot_off + ulong(idx) * kv_dim + ch;
        if (is_v) {
            kv_v[kv_idx] = half(val);
        } else {
            kv_k[kv_idx] = half(val);
        }
    } else {
        uint h = tgpig.x - p.n_head_kv;
        if (tgpig.y == 0u) {
            // Q clip + tau
            uint idx = h * p.head_dim + tid;
            const device float* sc = (const device float*)(weights + p.q_clip_off);
            float val = q_buf[idx] * sc[idx];
            float ss = simd_sum(val * val);
            if (tiisg == 0u) sg_sum[sgitg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = (tiisg < 4u) ? sg_sum[tiisg] : 0.0f;
            tot = simd_sum(tot);
            if (tid == 0u) {
                float norm = sqrt(tot);
                float f = (norm > p.qk_clip) ? (p.qk_clip / norm) : 1.0f;
                sg_sum[0] = f * p.tau;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            q_buf[idx] = val * sg_sum[0];
        } else {
            // R clip + tau (n_rel = 16 -> only first 16 lanes of SG 0!)
            if (sgitg == 0u) {
                float val = 0.0f;
                uint idx = h * p.n_rel + tiisg;
                if (tiisg < p.n_rel) {
                    const device float* rsc = (const device float*)(weights + p.rel_clip_off);
                    val = r_buf[idx] * rsc[idx];
                }
                float tot = simd_sum(val * val);
                float norm = sqrt(tot);
                float f = ((norm > p.rel_clip) ? (p.rel_clip / norm) : 1.0f) * p.tau;
                if (tiisg < p.n_rel) {
                    r_buf[idx] = val * f;
                }
            }
        }
    }
}

// ============================================================================
// 9+10. Fused 2D-Parallel Batched ShortConv(K,V) + L2 Clip(Q,K,R) + V RMSNorm + KV Store
// Eliminates BOTH serial short_conv_batched dispatches on prefill!
// Grid: (n_head + n_head_kv, T, 2), TG: (128, 1, 1)
// ============================================================================
struct BatchedPostQkvParams {
    ulong k_conv_off;
    ulong v_conv_off;
    ulong q_clip_off;
    ulong rel_clip_off;
    ulong kv_slot_off;
    ulong conv_hist_base;
    uint kv_cap;
    uint pos_start;
    uint T;
    uint n_head;
    uint n_head_kv;
    uint head_dim;
    uint n_rel;
    uint l_cache;
    uint is_swa;
    float qk_clip;
    float rel_clip;
    float rms_eps;
    float log_scale_floor;
    float log_scale_alpha;
};

kernel void batched_post_qkv_fused(
    const device uchar* weights [[buffer(0)]],
    device float* q_buf         [[buffer(1)]],
    const device float* k_buf   [[buffer(2)]],
    const device float* v_buf   [[buffer(3)]],
    device float* r_buf         [[buffer(4)]],
    const device float* k_dyn   [[buffer(5)]],
    const device float* v_dyn   [[buffer(6)]],
    const device float* conv_hist [[buffer(7)]],
    device half* kv_k           [[buffer(8)]],
    device half* kv_v           [[buffer(9)]],
    constant BatchedPostQkvParams& p [[buffer(10)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]],
    uint tiisg  [[thread_index_in_simdgroup]],
    uint sgitg  [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sg_sum[4];
    uint t = tgpig.y;
    uint pos = p.pos_start + t;
    uint q_dim = p.n_head * p.head_dim;
    uint kv_dim = p.n_head_kv * p.head_dim;
    uint rel_dim = p.n_head * p.n_rel;
    uint h_len = p.l_cache - 1u;

    if (tgpig.x < p.n_head_kv) {
        uint h = tgpig.x;
        uint ch = h * p.head_dim + tid;
        bool is_v = (tgpig.z == 1u);

        const device float* vec = is_v ? v_buf : k_buf;
        const device float* w = (const device float*)(weights + (is_v ? p.v_conv_off : p.k_conv_off)) + ulong(ch) * p.l_cache;
        const device float* hist = conv_hist + p.conv_hist_base + (is_v ? ulong(kv_dim) * h_len : 0ul) + ulong(ch) * h_len;

        int it = int(t);
        float x_cur = vec[ulong(t) * kv_dim + ch];
        float xm1 = (it >= 1) ? vec[ulong(it - 1) * kv_dim + ch] : hist[it + 2];
        float xm2 = (it >= 2) ? vec[ulong(it - 2) * kv_dim + ch] : hist[it + 1];
        float xm3 = (it >= 3) ? vec[ulong(it - 3) * kv_dim + ch] : hist[it];

        float sum = x_cur * w[3] + xm3 * w[0] + xm2 * w[1] + xm1 * w[2];
        float scale;
        if (p.is_swa == 0u) {
            const device float* dt = (is_v ? v_dyn : k_dyn) + ulong(t) * (p.n_head_kv * p.l_cache) + h * p.l_cache;
            sum += dt[0] * x_cur + dt[1] * xm1 + dt[2] * xm2 + dt[3] * xm3;
            scale = rsqrt(float(2u * p.l_cache + 1u));
        } else {
            scale = rsqrt(float(p.l_cache + 1u));
        }
        float val = (x_cur + sum) * scale;

        float ss = simd_sum(val * val);
        if (tiisg == 0u) sg_sum[sgitg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = simd_sum((tiisg < 4u) ? sg_sum[tiisg] : 0.0f);
        if (tid == 0u) {
            if (is_v) {
                sg_sum[0] = rsqrt(tot / float(p.head_dim) + p.rms_eps);
            } else {
                float norm = sqrt(tot);
                sg_sum[0] = (norm > p.qk_clip) ? (p.qk_clip / norm) : 1.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        val *= sg_sum[0];

        uint slot_pos = pos % p.kv_cap;
        ulong kv_idx = p.kv_slot_off + ulong(slot_pos) * kv_dim + ch;
        if (is_v) kv_v[kv_idx] = half(val);
        else      kv_k[kv_idx] = half(val);
    } else {
        uint h = tgpig.x - p.n_head_kv;
        float tau = 1.0f;
        if (p.is_swa == 0u) {
            tau = 1.0f + p.log_scale_alpha * log(max(1.0f, float(pos + 1u) / p.log_scale_floor));
        }
        if (tgpig.z == 0u) {
            uint ch = h * p.head_dim + tid;
            const device float* sc = (const device float*)(weights + p.q_clip_off);
            ulong q_idx = ulong(t) * q_dim + ch;
            float val = q_buf[q_idx] * sc[ch];
            float ss = simd_sum(val * val);
            if (tiisg == 0u) sg_sum[sgitg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = simd_sum((tiisg < 4u) ? sg_sum[tiisg] : 0.0f);
            if (tid == 0u) {
                float norm = sqrt(tot);
                sg_sum[0] = ((norm > p.qk_clip) ? (p.qk_clip / norm) : 1.0f) * tau;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            q_buf[q_idx] = val * sg_sum[0];
        } else {
            if (sgitg == 0u) {
                uint ch = h * p.n_rel + tiisg;
                ulong r_idx = ulong(t) * rel_dim + ch;
                float val = 0.0f;
                if (tiisg < p.n_rel) {
                    const device float* rsc = (const device float*)(weights + p.rel_clip_off);
                    val = r_buf[r_idx] * rsc[ch];
                }
                float tot = simd_sum(val * val);
                float norm = sqrt(tot);
                float f = ((norm > p.rel_clip) ? (p.rel_clip / norm) : 1.0f) * tau;
                if (tiisg < p.n_rel) r_buf[r_idx] = val * f;
            }
        }
    }
}

struct UpdateHistParams {
    ulong hist_off;
    uint n_ch;
    uint T;
    uint l_cache;
    uint k_used; // used by update_moe_conv_hist
};

// Update K and V conv_hist after batched_post_qkv_fused: Grid (ceil(kv_dim/128), 2, 1), TG (128, 1, 1)
inline float read_ch_or_hist(const device float* src, uint n_ch, uint ch, float oh0, float oh1, float oh2, int tt) {
    if (tt >= 0) return src[ulong(tt) * n_ch + ch];
    return (tt == -3) ? oh0 : ((tt == -2) ? oh1 : oh2);
}

inline float read_moe_or_hist(const device float* down_unsorted, uint n_ch, uint k_used, uint ch, float oh0, float oh1, float oh2, int tt) {
    if (tt < 0) return (tt == -3) ? oh0 : ((tt == -2) ? oh1 : oh2);
    ulong base = ulong(tt) * k_used * n_ch + ch;
    float s = 0.0f;
    for (uint j = 0u; j < k_used; ++j) s += down_unsorted[base + ulong(j) * n_ch];
    return s;
}

kernel void update_kv_conv_hist(
    const device float* k_buf [[buffer(0)]],
    const device float* v_buf [[buffer(1)]],
    device float* conv_hist   [[buffer(2)]],
    constant UpdateHistParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint ch = gid.x;
    if (ch >= p.n_ch) return;
    bool is_v = (gid.y == 1u);
    uint h_len = p.l_cache - 1u;
    const device float* src = is_v ? v_buf : k_buf;
    device float* hist = conv_hist + p.hist_off + (is_v ? ulong(p.n_ch) * h_len : 0ul) + ulong(ch) * h_len;
    float oh0 = hist[0], oh1 = hist[1], oh2 = hist[2];
    int t_last = int(p.T);
    hist[0] = read_ch_or_hist(src, p.n_ch, ch, oh0, oh1, oh2, t_last - 3);
    hist[1] = read_ch_or_hist(src, p.n_ch, ch, oh0, oh1, oh2, t_last - 2);
    hist[2] = read_ch_or_hist(src, p.n_ch, ch, oh0, oh1, oh2, t_last - 1);
}

// ============================================================================
// 11. Fused Inkling-2 Online FlashAttention (RelBias + Sink + SWA + Sigmoid Gate)
// Works for BOTH Decode (T=1) and Prefill (T > 1)!
// Grid: (n_head, T, 1), TG: (32, 4, 1) -> head_dim = 128 (4 floats per lane!)
// ============================================================================
struct AttnParams {
    ulong rel_bias_off;
    ulong kv_slot_off;
    uint kv_cap;
    uint pos_start;
    uint n_head;
    uint n_head_kv;
    uint head_dim;    // 128
    uint n_rel;       // 16
    uint rel_extent;
    uint n_swa;
    uint is_swa;
    float inv_sqrt_hd;
    uint T;
};

kernel void inkling_flash_attn(
    const device uchar* weights [[buffer(0)]],
    const device float* q_buf   [[buffer(1)]], // [T, n_head * 128]
    const device float* r_buf   [[buffer(2)]], // [T, n_head * 16]
    const device float* sinks   [[buffer(3)]], // [T, n_head]
    const device float* gate    [[buffer(4)]], // [T, n_head * 128]
    const device half* kv_k     [[buffer(5)]],
    const device half* kv_v     [[buffer(6)]],
    device float* attn_out      [[buffer(7)]], // [T, n_head * 128]
    constant AttnParams& p      [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tiisg  [[thread_index_in_simdgroup]],
    uint sgitg  [[simdgroup_index_in_threadgroup]]
) {
    uint h = tgpig.x;
    uint t_idx = tgpig.y;
    uint pos = p.pos_start + t_idx;

    uint q_dim = p.n_head * p.head_dim;
    uint kv_dim = p.n_head_kv * p.head_dim;
    uint rel_dim = p.n_head * p.n_rel;
    uint kv_h = h / (p.n_head / p.n_head_kv);
    uint kv_h_off = kv_h * p.head_dim;

    const device float4* qh4 = (const device float4*)(q_buf + ulong(t_idx) * q_dim + h * p.head_dim);
    float4 qv = qh4[tiisg];

    const device float* rh = r_buf + ulong(t_idx) * rel_dim + h * p.n_rel;
    float rv = (tiisg < p.n_rel) ? rh[tiisg] : 0.0f;

    float sink_t = sinks[ulong(t_idx) * p.n_head + h];
    const device float* rel_bias = (const device float*)(weights + p.rel_bias_off);

    uint start_t = (p.is_swa != 0u && pos + 1u > p.n_swa) ? (pos + 1u - p.n_swa) : 0u;

    // Online softmax state per simdgroup (SG 0 carries the attention sink!)
    float m_i = (sgitg == 0u) ? sink_t : -INFINITY;
    float l_i = (sgitg == 0u) ? 1.0f : 0.0f;
    float4 acc = float4(0.0f);

    for (uint tk = start_t + sgitg; tk <= pos; tk += 4u) {
        uint slot_pos = tk % p.kv_cap;
        ulong base = p.kv_slot_off + ulong(slot_pos) * kv_dim + kv_h_off;
        const device half4* kh4 = (const device half4*)(kv_k + base);
        float s = simd_sum(dot(qv, float4(kh4[tiisg]))) * p.inv_sqrt_hd;

        uint dist = pos - tk;
        if (dist < p.rel_extent) {
            float rb = (tiisg < p.n_rel) ? rel_bias[ulong(dist) * p.n_rel + tiisg] * rv : 0.0f;
            s += simd_sum(rb);
        }

        float m_new = max(m_i, s);
        float alpha = (l_i > 0.0f) ? exp(m_i - m_new) : 0.0f;
        float prob = exp(s - m_new);
        l_i = l_i * alpha + prob;

        const device half4* vh4 = (const device half4*)(kv_v + base);
        acc = acc * alpha + prob * float4(vh4[tiisg]);
        m_i = m_new;
    }

    // Merge 4 simdgroups in threadgroup memory
    threadgroup float sh_m[4];
    threadgroup float sh_l[4];
    threadgroup float4 sh_acc[4][32];

    if (tiisg == 0u) {
        sh_m[sgitg] = m_i;
        sh_l[sgitg] = l_i;
    }
    sh_acc[sgitg][tiisg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0u) {
        float m0 = sh_m[0], m1 = sh_m[1], m2 = sh_m[2], m3 = sh_m[3];
        float mg = max(max(m0, m1), max(m2, m3));
        float w0 = (sh_l[0] > 0.0f) ? exp(m0 - mg) : 0.0f;
        float w1 = (sh_l[1] > 0.0f) ? exp(m1 - mg) : 0.0f;
        float w2 = (sh_l[2] > 0.0f) ? exp(m2 - mg) : 0.0f;
        float w3 = (sh_l[3] > 0.0f) ? exp(m3 - mg) : 0.0f;
        float inv_l = 1.0f / (sh_l[0] * w0 + sh_l[1] * w1 + sh_l[2] * w2 + sh_l[3] * w3);

        float4 out_v = (sh_acc[0][tiisg] * w0 + sh_acc[1][tiisg] * w1 +
                        sh_acc[2][tiisg] * w2 + sh_acc[3][tiisg] * w3) * inv_l;

        // Fused Sigmoid Attention Gate!
        const device float4* gh4 = (const device float4*)(gate + ulong(t_idx) * q_dim + h * p.head_dim);
        float4 g = gh4[tiisg];
        float4 sig = float4(sigmoid_f(g.x), sigmoid_f(g.y), sigmoid_f(g.z), sigmoid_f(g.w));
        device float4* dst4 = (device float4*)(attn_out + ulong(t_idx) * q_dim + h * p.head_dim);
        dst4[tiisg] = out_v * sig;
    }
}

// ============================================================================
// 11b. GQA-3x Grouped Split-K FlashDecoding + Reduce & Sigmoid Gate (7x-22x faster!)
// Grid (split):  (n_head_kv = 8, n_splits, 1), TG: (32, 4, 1)
// Grid (reduce): (n_head = 24, 1, 1),          TG: (32, 1, 1)
// ============================================================================
struct GqaSplitParams {
    ulong rel_bias_off;
    ulong kv_slot_off;
    uint kv_cap;
    uint pos;
    uint n_head;
    uint n_head_kv;
    uint head_dim;
    uint n_rel;
    uint rel_extent;
    uint n_swa;
    uint is_swa;
    uint n_splits;
    float inv_sqrt_hd;
};

kernel void gqa_flash_decode_split(
    const device uchar* weights [[buffer(0)]],
    const device float* q_buf   [[buffer(1)]],
    const device float* r_buf   [[buffer(2)]],
    const device float* sinks   [[buffer(3)]],
    const device half* kv_k     [[buffer(4)]],
    const device half* kv_v     [[buffer(5)]],
    device float* part_o        [[buffer(6)]], // [n_head, n_splits, 128]
    device float* part_ml       [[buffer(7)]], // [n_head, n_splits, 2]
    constant GqaSplitParams& p  [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tiisg  [[thread_index_in_simdgroup]],
    uint sgitg  [[simdgroup_index_in_threadgroup]]
) {
    uint kv_h = tgpig.x;
    uint split_id = tgpig.y;
    uint h0 = kv_h * 3u;
    uint kv_dim = p.n_head_kv * p.head_dim;
    uint kv_h_off = kv_h * p.head_dim;

    uint start_t = (p.is_swa != 0u && p.pos + 1u > p.n_swa) ? (p.pos + 1u - p.n_swa) : 0u;
    uint total_kv = p.pos - start_t + 1u;
    uint chunk = (total_kv + p.n_splits - 1u) / p.n_splits;
    uint t_beg = start_t + split_id * chunk;
    uint t_end = min(p.pos + 1u, t_beg + chunk);

    float4 q0 = ((const device float4*)(q_buf + (h0 + 0u) * 128u))[tiisg];
    float4 q1 = ((const device float4*)(q_buf + (h0 + 1u) * 128u))[tiisg];
    float4 q2 = ((const device float4*)(q_buf + (h0 + 2u) * 128u))[tiisg];
    float r0 = (tiisg < p.n_rel) ? r_buf[(h0 + 0u) * p.n_rel + tiisg] : 0.0f;
    float r1 = (tiisg < p.n_rel) ? r_buf[(h0 + 1u) * p.n_rel + tiisg] : 0.0f;
    float r2 = (tiisg < p.n_rel) ? r_buf[(h0 + 2u) * p.n_rel + tiisg] : 0.0f;

    const device float* rel_bias = (const device float*)(weights + p.rel_bias_off);

    bool carry_sink = (split_id == 0u && sgitg == 0u);
    float m0 = carry_sink ? sinks[h0 + 0u] : -1e30f, l0 = carry_sink ? 1.0f : 0.0f;
    float m1 = carry_sink ? sinks[h0 + 1u] : -1e30f, l1 = carry_sink ? 1.0f : 0.0f;
    float m2 = carry_sink ? sinks[h0 + 2u] : -1e30f, l2 = carry_sink ? 1.0f : 0.0f;
    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f);

    for (uint tk = t_beg + sgitg; tk < t_end; tk += 4u) {
        uint slot_pos = tk % p.kv_cap;
        ulong base = p.kv_slot_off + ulong(slot_pos) * kv_dim + kv_h_off;
        float4 kh = float4(((const device half4*)(kv_k + base))[tiisg]);
        float s0 = simd_sum(dot(q0, kh)) * p.inv_sqrt_hd;
        float s1 = simd_sum(dot(q1, kh)) * p.inv_sqrt_hd;
        float s2 = simd_sum(dot(q2, kh)) * p.inv_sqrt_hd;

        uint dist = p.pos - tk;
        if (dist < p.rel_extent) {
            float rb_v = (tiisg < p.n_rel) ? rel_bias[ulong(dist) * p.n_rel + tiisg] : 0.0f;
            s0 += simd_sum(rb_v * r0);
            s1 += simd_sum(rb_v * r1);
            s2 += simd_sum(rb_v * r2);
        }

        float4 vh = float4(((const device half4*)(kv_v + base))[tiisg]);

        float mn0 = max(m0, s0); float al0 = (l0 > 0.0f) ? exp(m0 - mn0) : 0.0f; float p0 = exp(s0 - mn0);
        l0 = l0 * al0 + p0; a0 = a0 * al0 + p0 * vh; m0 = mn0;

        float mn1 = max(m1, s1); float al1 = (l1 > 0.0f) ? exp(m1 - mn1) : 0.0f; float p1 = exp(s1 - mn1);
        l1 = l1 * al1 + p1; a1 = a1 * al1 + p1 * vh; m1 = mn1;

        float mn2 = max(m2, s2); float al2 = (l2 > 0.0f) ? exp(m2 - mn2) : 0.0f; float p2 = exp(s2 - mn2);
        l2 = l2 * al2 + p2; a2 = a2 * al2 + p2 * vh; m2 = mn2;
    }

    threadgroup float sh_m[3][4];
    threadgroup float sh_l[3][4];
    threadgroup float4 sh_a[3][4][32];
    if (tiisg == 0u) {
        sh_m[0][sgitg] = m0; sh_l[0][sgitg] = l0;
        sh_m[1][sgitg] = m1; sh_l[1][sgitg] = l1;
        sh_m[2][sgitg] = m2; sh_l[2][sgitg] = l2;
    }
    sh_a[0][sgitg][tiisg] = a0;
    sh_a[1][sgitg][tiisg] = a1;
    sh_a[2][sgitg][tiisg] = a2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg < 3u) {
        uint k = sgitg;
        float mg = max(max(sh_m[k][0], sh_m[k][1]), max(sh_m[k][2], sh_m[k][3]));
        float w0 = (sh_l[k][0] > 0.0f) ? exp(sh_m[k][0] - mg) : 0.0f;
        float w1 = (sh_l[k][1] > 0.0f) ? exp(sh_m[k][1] - mg) : 0.0f;
        float w2 = (sh_l[k][2] > 0.0f) ? exp(sh_m[k][2] - mg) : 0.0f;
        float w3 = (sh_l[k][3] > 0.0f) ? exp(sh_m[k][3] - mg) : 0.0f;
        float lg = sh_l[k][0] * w0 + sh_l[k][1] * w1 + sh_l[k][2] * w2 + sh_l[k][3] * w3;
        float4 ag = sh_a[k][0][tiisg] * w0 + sh_a[k][1][tiisg] * w1 +
                    sh_a[k][2][tiisg] * w2 + sh_a[k][3][tiisg] * w3;
        uint hh = h0 + k;
        ((device float4*)(part_o + (ulong(hh) * p.n_splits + split_id) * 128u))[tiisg] = ag;
        if (tiisg == 0u) {
            part_ml[(ulong(hh) * p.n_splits + split_id) * 2u] = mg;
            part_ml[(ulong(hh) * p.n_splits + split_id) * 2u + 1u] = lg;
        }
    }
}

kernel void gqa_flash_decode_reduce_gate(
    const device float* part_o  [[buffer(0)]], // [n_head, n_splits, 128]
    const device float* part_ml [[buffer(1)]], // [n_head, n_splits, 2]
    const device float* gate    [[buffer(2)]], // [n_head * 128]
    device float* attn_out      [[buffer(3)]], // [n_head * 128]
    constant uint& n_splits     [[buffer(4)]],
    uint h     [[threadgroup_position_in_grid]],
    uint tiisg [[thread_index_in_simdgroup]]
) {
    float mg = -1e30f;
    for (uint s = 0u; s < n_splits; ++s) {
        float ms = part_ml[(ulong(h) * n_splits + s) * 2u];
        float ls = part_ml[(ulong(h) * n_splits + s) * 2u + 1u];
        if (ls > 0.0f) mg = max(mg, ms);
    }
    float l_tot = 0.0f;
    float4 acc = float4(0.0f);
    for (uint s = 0u; s < n_splits; ++s) {
        float ms = part_ml[(ulong(h) * n_splits + s) * 2u];
        float ls = part_ml[(ulong(h) * n_splits + s) * 2u + 1u];
        if (ls > 0.0f) {
            float w = exp(ms - mg);
            l_tot += ls * w;
            acc += ((const device float4*)(part_o + (ulong(h) * n_splits + s) * 128u))[tiisg] * w;
        }
    }
    float4 out_v = acc * (1.0f / l_tot);
    float4 g = ((const device float4*)(gate + h * 128u))[tiisg];
    float4 sig = float4(sigmoid_f(g.x), sigmoid_f(g.y), sigmoid_f(g.z), sigmoid_f(g.w));
    ((device float4*)(attn_out + h * 128u))[tiisg] = out_v * sig;
}

// ============================================================================
// 11c. GQA-3x Prefill FlashAttention (4 Q tokens x 3 Q heads = 12 Qs reuse 1 KV tile!)
// Grid: (n_head_kv = 8, ceil(T / 4), 1), TG: (32, 4, 1) -> 1.7x faster prefill attn!
// ============================================================================
kernel void gqa_flash_prefill_4q(
    const device uchar* weights [[buffer(0)]],
    const device float* q_buf   [[buffer(1)]],
    const device float* r_buf   [[buffer(2)]],
    const device float* sinks   [[buffer(3)]],
    const device float* gate    [[buffer(4)]],
    const device half* kv_k     [[buffer(5)]],
    const device half* kv_v     [[buffer(6)]],
    device float* attn_out      [[buffer(7)]],
    constant AttnParams& p      [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tiisg  [[thread_index_in_simdgroup]],
    uint sgitg  [[simdgroup_index_in_threadgroup]]
) {
    uint kv_h = tgpig.x;
    uint t_base = tgpig.y * 4u;
    uint t_idx = t_base + sgitg;
    bool valid_t = (t_idx < p.T);
    uint pos = p.pos_start + (valid_t ? t_idx : (p.T - 1u));
    uint max_pos = p.pos_start + min(t_base + 3u, p.T - 1u);
    uint min_start = (p.is_swa != 0u && p.pos_start + t_base + 1u > p.n_swa) ? (p.pos_start + t_base + 1u - p.n_swa) : 0u;
    uint start_t = (p.is_swa != 0u && pos + 1u > p.n_swa) ? (pos + 1u - p.n_swa) : 0u;

    uint h0 = kv_h * 3u;
    uint q_dim = p.n_head * p.head_dim;
    uint kv_dim = p.n_head_kv * p.head_dim;
    uint rel_dim = p.n_head * p.n_rel;
    uint kv_h_off = kv_h * p.head_dim;

    float4 q0 = float4(0.0f), q1 = float4(0.0f), q2 = float4(0.0f);
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;
    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f;
    if (valid_t) {
        q0 = ((const device float4*)(q_buf + ulong(t_idx) * q_dim + (h0 + 0u) * 128u))[tiisg];
        q1 = ((const device float4*)(q_buf + ulong(t_idx) * q_dim + (h0 + 1u) * 128u))[tiisg];
        q2 = ((const device float4*)(q_buf + ulong(t_idx) * q_dim + (h0 + 2u) * 128u))[tiisg];
        if (tiisg < p.n_rel) {
            r0 = r_buf[ulong(t_idx) * rel_dim + (h0 + 0u) * p.n_rel + tiisg];
            r1 = r_buf[ulong(t_idx) * rel_dim + (h0 + 1u) * p.n_rel + tiisg];
            r2 = r_buf[ulong(t_idx) * rel_dim + (h0 + 2u) * p.n_rel + tiisg];
        }
        m0 = sinks[ulong(t_idx) * p.n_head + h0 + 0u];
        m1 = sinks[ulong(t_idx) * p.n_head + h0 + 1u];
        m2 = sinks[ulong(t_idx) * p.n_head + h0 + 2u];
    }
    float l0 = 1.0f, l1 = 1.0f, l2 = 1.0f;
    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f);
    const device float* rel_bias = (const device float*)(weights + p.rel_bias_off);

    threadgroup half4 sh_k[16][32];
    threadgroup half4 sh_v[16][32];

    for (uint kb = min_start; kb <= max_pos; kb += 16u) {
        uint k_cnt = min(16u, max_pos + 1u - kb);
        for (uint j = sgitg; j < k_cnt; j += 4u) {
            uint slot_pos = (kb + j) % p.kv_cap;
            ulong base = p.kv_slot_off + ulong(slot_pos) * kv_dim + kv_h_off;
            sh_k[j][tiisg] = ((const device half4*)(kv_k + base))[tiisg];
            sh_v[j][tiisg] = ((const device half4*)(kv_v + base))[tiisg];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_t) {
            for (uint j = 0u; j < k_cnt; ++j) {
                uint tk = kb + j;
                if (tk < start_t || tk > pos) continue;
                float4 kh = float4(sh_k[j][tiisg]);
                float s0 = simd_sum(dot(q0, kh)) * p.inv_sqrt_hd;
                float s1 = simd_sum(dot(q1, kh)) * p.inv_sqrt_hd;
                float s2 = simd_sum(dot(q2, kh)) * p.inv_sqrt_hd;
                uint dist = pos - tk;
                if (dist < p.rel_extent) {
                    float rb = (tiisg < p.n_rel) ? rel_bias[ulong(dist) * p.n_rel + tiisg] : 0.0f;
                    s0 += simd_sum(rb * r0);
                    s1 += simd_sum(rb * r1);
                    s2 += simd_sum(rb * r2);
                }
                float4 vh = float4(sh_v[j][tiisg]);
                float mn0 = max(m0, s0); float al0 = exp(m0 - mn0); float p0 = exp(s0 - mn0); l0 = l0 * al0 + p0; a0 = a0 * al0 + p0 * vh; m0 = mn0;
                float mn1 = max(m1, s1); float al1 = exp(m1 - mn1); float p1 = exp(s1 - mn1); l1 = l1 * al1 + p1; a1 = a1 * al1 + p1 * vh; m1 = mn1;
                float mn2 = max(m2, s2); float al2 = exp(m2 - mn2); float p2 = exp(s2 - mn2); l2 = l2 * al2 + p2; a2 = a2 * al2 + p2 * vh; m2 = mn2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_t) {
        float4 g0 = ((const device float4*)(gate + ulong(t_idx) * q_dim + (h0 + 0u) * 128u))[tiisg];
        float4 g1 = ((const device float4*)(gate + ulong(t_idx) * q_dim + (h0 + 1u) * 128u))[tiisg];
        float4 g2 = ((const device float4*)(gate + ulong(t_idx) * q_dim + (h0 + 2u) * 128u))[tiisg];
        ((device float4*)(attn_out + ulong(t_idx) * q_dim + (h0 + 0u) * 128u))[tiisg] = (a0 * (1.0f / l0)) * float4(sigmoid_f(g0.x), sigmoid_f(g0.y), sigmoid_f(g0.z), sigmoid_f(g0.w));
        ((device float4*)(attn_out + ulong(t_idx) * q_dim + (h0 + 1u) * 128u))[tiisg] = (a1 * (1.0f / l1)) * float4(sigmoid_f(g1.x), sigmoid_f(g1.y), sigmoid_f(g1.z), sigmoid_f(g1.w));
        ((device float4*)(attn_out + ulong(t_idx) * q_dim + (h0 + 2u) * 128u))[tiisg] = (a2 * (1.0f / l2)) * float4(sigmoid_f(g2.x), sigmoid_f(g2.y), sigmoid_f(g2.z), sigmoid_f(g2.w));
    }
}

// ============================================================================
// 12b. Fused Decode Wo (4SG/1row exact FP32) + Post-Attn ShortConv + Residual Boundary
// Eliminates 48 post_attn_conv_res dispatches + st.in_qkv roundtrip AND pushes Wo to 463 GB/s!
// Grid: (n_embd, 1, 1), TG: (32, 4, 1)
// ============================================================================
struct WoPostAttnDecodeParams {
    ulong w_off;
    ulong conv_w_off;
    ulong hist_off;
    uint n_embd;
    uint q_dim;
    uint l_cache;
    uint is_block_boundary;
    uint block_dst_slot;
    uint block_stride;
};

kernel void wo_post_attn_conv_res_decode(
    const device uchar* weights           [[buffer(0)]],
    const device float* attn_out          [[buffer(1)]], // [q_dim]
    device float* x_buf                   [[buffer(2)]], // [n_embd] inp_sa -> ffn_inp in-place
    device float* blocks_buf              [[buffer(3)]],
    device float* conv_hist               [[buffer(4)]],
    constant WoPostAttnDecodeParams& p    [[buffer(5)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]
) {
    uint r0 = tgpig * 4u;
    if (r0 >= p.n_embd) return;
    uint nr = min(4u, p.n_embd - r0);

    uint nb = p.q_dim / 32u;
    ulong row_bytes = ulong(nb) * 34ul;
    const device uchar* w0 = weights + p.w_off + ulong(r0) * row_bytes;

    uint ix = tiisg >> 2; // 0..7
    uint il = tiisg & 3u; // 0..3 (8 bytes/thread)

    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    float s3 = 0.0f;
    for (uint ib = sgitg * 8u + ix; ib < nb; ib += 32u) {
        const device float4* xp = (const device float4*)(attn_out + ib * 32u + il * 8u);
        float4 y0 = xp[0];
        float4 y1 = xp[1];
        ulong boff = ulong(ib) * 34ul;
        s0 += q8_dot8((const device block_q8_0*)(w0 + boff), il, y0, y1);
        if (nr > 1u) s1 += q8_dot8((const device block_q8_0*)(w0 + row_bytes + boff), il, y0, y1);
        if (nr > 2u) s2 += q8_dot8((const device block_q8_0*)(w0 + 2ul * row_bytes + boff), il, y0, y1);
        if (nr > 3u) s3 += q8_dot8((const device block_q8_0*)(w0 + 3ul * row_bytes + boff), il, y0, y1);
    }

    threadgroup float sh[4][4];
    s0 = simd_sum(s0);
    s1 = simd_sum(s1);
    s2 = simd_sum(s2);
    s3 = simd_sum(s3);
    if (tiisg == 0u) {
        sh[0][sgitg] = s0;
        sh[1][sgitg] = s1;
        sh[2][sgitg] = s2;
        sh[3][sgitg] = s3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0u && tiisg < nr) {
        uint r = r0 + tiisg;
        float x_cur = sh[tiisg][0] + sh[tiisg][1] + sh[tiisg][2] + sh[tiisg][3];
        uint h_len = p.l_cache - 1u;
        const device float* w = (const device float*)(weights + p.conv_w_off) + ulong(r) * p.l_cache;
        device float* hist = conv_hist + p.hist_off + ulong(r) * h_len;

        float h0 = hist[0], h1 = hist[1], h2 = hist[2];
        float sum = x_cur * w[3] + h0 * w[0] + h1 * w[1] + h2 * w[2];
        hist[0] = h1;
        hist[1] = h2;
        hist[2] = x_cur;

        float conv_out = (x_cur + sum) * rsqrt(float(p.l_cache + 1u));
        float sa = x_buf[r];
        if (p.is_block_boundary != 0u) {
            blocks_buf[ulong(p.block_dst_slot) * p.block_stride + r] = sa;
            x_buf[r] = conv_out;
        } else {
            x_buf[r] = conv_out + sa;
        }
    }
}

// ============================================================================
// 12. Fused Post-Attn ShortConv + Residual Boundary Update (Decode T=1 & 2D-Parallel Prefill)
// Reads wo_out (st.in_qkv) & updates x_buf (inp_sa -> ffn_inp) in-place (eliminates inp_sa copy!)
// ============================================================================
struct PostAttnResParams {
    ulong conv_w_off;
    ulong hist_off;
    uint n_embd;
    uint T;
    uint l_cache;
    uint is_block_boundary; // 1 if phys % attn_res_block_size == 0
    uint block_dst_slot;    // slot in blocks_buf if is_block_boundary
    uint block_stride;      // T * n_embd
};

// Decode T=1: single dispatch updates x_buf AND conv_hist! Grid: (ceil(n_embd/128), 1, 1), TG: (128, 1, 1)
kernel void post_attn_conv_res(
    const device uchar* weights [[buffer(0)]],
    const device float* wo_out  [[buffer(1)]], // [n_embd] (st.in_qkv)
    device float* x_buf         [[buffer(2)]], // [n_embd] inp_sa -> ffn_inp in-place!
    device float* blocks_buf    [[buffer(3)]],
    device float* conv_hist     [[buffer(4)]],
    constant PostAttnResParams& p [[buffer(5)]],
    uint ch [[thread_position_in_grid]]
) {
    if (ch >= p.n_embd) return;
    uint h_len = p.l_cache - 1u;
    const device float* w = (const device float*)(weights + p.conv_w_off) + ulong(ch) * p.l_cache;
    device float* hist = conv_hist + p.hist_off + ulong(ch) * h_len;

    float h0 = hist[0], h1 = hist[1], h2 = hist[2];
    float x_cur = wo_out[ch];
    float sum = x_cur * w[3] + h0 * w[0] + h1 * w[1] + h2 * w[2];
    hist[0] = h1;
    hist[1] = h2;
    hist[2] = x_cur;

    float conv_out = (x_cur + sum) * rsqrt(float(p.l_cache + 1u));
    float sa = x_buf[ch];
    if (p.is_block_boundary != 0u) {
        blocks_buf[ulong(p.block_dst_slot) * p.block_stride + ch] = sa;
        x_buf[ch] = conv_out;
    } else {
        x_buf[ch] = conv_out + sa;
    }
}

// Prefill T>1: 2D-Parallel! Grid: (ceil(n_embd/128), T, 1), TG: (128, 1, 1)
kernel void post_attn_conv_res_2d(
    const device uchar* weights [[buffer(0)]],
    const device float* wo_out  [[buffer(1)]], // [T, n_embd]
    device float* x_buf         [[buffer(2)]], // [T, n_embd] inp_sa -> ffn_inp
    device float* blocks_buf    [[buffer(3)]],
    const device float* conv_hist [[buffer(4)]],
    constant PostAttnResParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint ch = gid.x;
    uint t = gid.y;
    if (ch >= p.n_embd || t >= p.T) return;
    uint h_len = p.l_cache - 1u;
    const device float* w = (const device float*)(weights + p.conv_w_off) + ulong(ch) * p.l_cache;
    const device float* hist = conv_hist + p.hist_off + ulong(ch) * h_len;

    int it = int(t);
    float x_cur = wo_out[ulong(t) * p.n_embd + ch];
    float xm1 = (it >= 1) ? wo_out[ulong(it - 1) * p.n_embd + ch] : hist[it + 2];
    float xm2 = (it >= 2) ? wo_out[ulong(it - 2) * p.n_embd + ch] : hist[it + 1];
    float xm3 = (it >= 3) ? wo_out[ulong(it - 3) * p.n_embd + ch] : hist[it];

    float conv_out = (x_cur + x_cur * w[3] + xm3 * w[0] + xm2 * w[1] + xm1 * w[2]) * rsqrt(float(p.l_cache + 1u));
    ulong idx = ulong(t) * p.n_embd + ch;
    float sa = x_buf[idx];
    if (p.is_block_boundary != 0u) {
        blocks_buf[ulong(p.block_dst_slot) * p.block_stride + idx] = sa;
        x_buf[idx] = conv_out;
    } else {
        x_buf[idx] = conv_out + sa;
    }
}

// Update single-channel conv_hist after post_attn_conv_res_2d: Grid (ceil(n_embd/128), 1, 1)
kernel void update_ch_conv_hist(
    const device float* src      [[buffer(0)]],
    device float* conv_hist      [[buffer(1)]],
    constant UpdateHistParams& p [[buffer(2)]],
    uint ch [[thread_position_in_grid]]
) {
    if (ch >= p.n_ch) return;
    uint h_len = p.l_cache - 1u;
    device float* hist = conv_hist + p.hist_off + ulong(ch) * h_len;
    float oh0 = hist[0], oh1 = hist[1], oh2 = hist[2];
    int t_last = int(p.T);
    hist[0] = read_ch_or_hist(src, p.n_ch, ch, oh0, oh1, oh2, t_last - 3);
    hist[1] = read_ch_or_hist(src, p.n_ch, ch, oh0, oh1, oh2, t_last - 2);
    hist[2] = read_ch_or_hist(src, p.n_ch, ch, oh0, oh1, oh2, t_last - 1);
}

// ============================================================================
// 13. Fused MoE Expert Reduce + Post-FFN ShortConv + Residual Add (Decode & 2D-Parallel Prefill!)
// ============================================================================
struct PostFfnReduceParams {
    ulong conv_w_off;
    ulong hist_off;
    uint n_embd;
    uint T;
    uint l_cache;
    uint k_used;
};

// Decode T=1: single dispatch updates x_out AND conv_hist! Grid: (ceil(n_embd/128), 1, 1)
kernel void post_ffn_reduce_conv_add(
    const device uchar* weights       [[buffer(0)]],
    const device float* down_unsorted [[buffer(1)]], // [k_used, n_embd]
    const device float* ffn_inp       [[buffer(2)]],
    device float* x_out               [[buffer(3)]],
    device float* conv_hist           [[buffer(4)]],
    constant PostFfnReduceParams& p   [[buffer(5)]],
    uint ch [[thread_position_in_grid]]
) {
    if (ch >= p.n_embd) return;
    uint h_len = p.l_cache - 1u;
    const device float* w = (const device float*)(weights + p.conv_w_off) + ulong(ch) * p.l_cache;
    device float* hist = conv_hist + p.hist_off + ulong(ch) * h_len;

    float h0 = hist[0], h1 = hist[1], h2 = hist[2];
    float x_cur = 0.0f;
    for (uint j = 0u; j < p.k_used; ++j) {
        x_cur += down_unsorted[ulong(j) * p.n_embd + ch];
    }
    float sum = x_cur * w[3] + h0 * w[0] + h1 * w[1] + h2 * w[2];
    hist[0] = h1;
    hist[1] = h2;
    hist[2] = x_cur;
    x_out[ch] = ffn_inp[ch] + (x_cur + sum) * rsqrt(float(p.l_cache + 1u));
}

// Prefill T>1: 2D-Parallel (8.5x faster!) Grid: (ceil(n_embd/128), T, 1), TG: (128, 1, 1)
kernel void post_ffn_reduce_conv_add_2d(
    const device uchar* weights       [[buffer(0)]],
    const device float* down_unsorted [[buffer(1)]], // [T, k_used, n_embd]
    const device float* ffn_inp       [[buffer(2)]],
    device float* x_out               [[buffer(3)]],
    const device float* conv_hist     [[buffer(4)]],
    constant PostFfnReduceParams& p   [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint ch = gid.x;
    uint t = gid.y;
    if (ch >= p.n_embd || t >= p.T) return;
    uint h_len = p.l_cache - 1u;
    const device float* w = (const device float*)(weights + p.conv_w_off) + ulong(ch) * p.l_cache;
    const device float* hist = conv_hist + p.hist_off + ulong(ch) * h_len;
    float oh0 = hist[0], oh1 = hist[1], oh2 = hist[2];

    int it = int(t);
    float x_cur = read_moe_or_hist(down_unsorted, p.n_embd, p.k_used, ch, oh0, oh1, oh2, it);
    float xm1   = read_moe_or_hist(down_unsorted, p.n_embd, p.k_used, ch, oh0, oh1, oh2, it - 1);
    float xm2   = read_moe_or_hist(down_unsorted, p.n_embd, p.k_used, ch, oh0, oh1, oh2, it - 2);
    float xm3   = read_moe_or_hist(down_unsorted, p.n_embd, p.k_used, ch, oh0, oh1, oh2, it - 3);
    float conv_out = (x_cur + x_cur * w[3] + xm3 * w[0] + xm2 * w[1] + xm1 * w[2]) * rsqrt(float(p.l_cache + 1u));
    ulong idx = ulong(t) * p.n_embd + ch;
    x_out[idx] = ffn_inp[idx] + conv_out;
}

// Update post-FFN conv_hist after post_ffn_reduce_conv_add_2d: Grid (ceil(n_embd/128), 1, 1)
kernel void update_moe_conv_hist(
    const device float* down_unsorted [[buffer(0)]],
    device float* conv_hist           [[buffer(1)]],
    constant UpdateHistParams& p      [[buffer(2)]],
    uint ch [[thread_position_in_grid]]
) {
    if (ch >= p.n_ch) return;
    uint h_len = p.l_cache - 1u;
    device float* hist = conv_hist + p.hist_off + ulong(ch) * h_len;
    float oh0 = hist[0], oh1 = hist[1], oh2 = hist[2];
    int t_last = int(p.T);
    hist[0] = read_moe_or_hist(down_unsorted, p.n_ch, p.k_used, ch, oh0, oh1, oh2, t_last - 3);
    hist[1] = read_moe_or_hist(down_unsorted, p.n_ch, p.k_used, ch, oh0, oh1, oh2, t_last - 2);
    hist[2] = read_moe_or_hist(down_unsorted, p.n_ch, p.k_used, ch, oh0, oh1, oh2, t_last - 1);
}

// ============================================================================
// 14. Parallel 1-Simdgroup Router Top-K (32 threads, ZERO barriers, ZERO shmem -> 3x faster!)
// Grid: (T, 1, 1), TG: (32, 1, 1) (supports up to 256 experts)
// ============================================================================
struct RouterTopkParams {
    ulong bias_off; // 0 = none
    uint n_expert;
    uint k_used;
    float weights_scale;
};

kernel void router_topk(
    const device uchar* weights      [[buffer(0)]],
    const device float* router_logit [[buffer(1)]], // [T, n_expert]
    device uint* top_exp             [[buffer(2)]], // [T, k_used]
    device float* top_w              [[buffer(3)]], // [T, k_used]
    constant RouterTopkParams& p     [[buffer(4)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tiisg [[thread_index_in_simdgroup]]
) {
    const device float* rl = router_logit + ulong(tgpig) * p.n_expert;
    const device float* bias = (p.bias_off != 0ul) ? (const device float*)(weights + p.bias_off) : nullptr;

    float prob[8], sel[8];
    uint n_loc = (p.n_expert + 31u) >> 5;
    for (uint r = 0u; r < n_loc; ++r) {
        uint e = r * 32u + tiisg;
        if (e < p.n_expert) {
            float pr = sigmoid_f(rl[e]);
            prob[r] = pr;
            sel[r] = pr + (bias != nullptr ? bias[e] : 0.0f);
        } else {
            prob[r] = 0.0f;
            sel[r] = -1e30f;
        }
    }

    uint best_e[16];
    float best_p[16];
    for (uint j = 0u; j < p.k_used; ++j) {
        float loc_mx = -1e30f;
        uint loc_r = 0u;
        for (uint r = 0u; r < n_loc; ++r) {
            if (sel[r] > loc_mx) {
                loc_mx = sel[r];
                loc_r = r;
            }
        }
        float g_mx = simd_max(loc_mx);
        uint cand_e = (loc_mx == g_mx) ? (loc_r * 32u + tiisg) : 0xFFFFu;
        uint win_e = simd_min(cand_e);
        uint win_lane = win_e & 31u;
        uint win_r = win_e >> 5;
        float win_p = simd_broadcast(prob[win_r], win_lane);
        if (tiisg == win_lane) sel[win_r] = -1e30f;
        best_e[j] = win_e;
        best_p[j] = win_p;
    }

    if (tiisg == 0u) {
        float wsum = 0.0f;
        for (uint j = 0u; j < p.k_used; ++j) wsum += best_p[j];
        float nf = p.weights_scale / (wsum + 1e-20f);
        device uint* oe = top_exp + ulong(tgpig) * p.k_used;
        device float* ow = top_w + ulong(tgpig) * p.k_used;
        for (uint j = 0u; j < p.k_used; ++j) {
            oe[j] = best_e[j];
            ow[j] = best_p[j] * nf;
        }
    }
}

// ============================================================================
// 15. Decode Fused MoE Gate+Up + SiTU (Q8_0) — 1 SG per 2 pairs (4 rows/SG, 2x x-reuse!)
// 8 pairs per TG, ZERO barriers, ZERO shmem, 72/8 = 9 exact iterations!
// Grid: (ceil(n_ff / 8), 1, k_used), TG: (32, 4, 1)
// ============================================================================
struct MoeGateUpDecodeParams {
    ulong w_off;
    ulong scale_off; // 0 = none
    uint n_embd;
    uint n_ff;
    float situ_beta;
    float situ_inv_beta;
    float situ_lb;
    float situ_inv_lb;
};

kernel void moe_gate_up_situ_decode_q8_0(
    const device uchar* weights [[buffer(0)]],
    const device float* x       [[buffer(1)]], // [n_embd]
    const device uint* top_exp  [[buffer(2)]], // [k_used]
    device float* moe_act       [[buffer(3)]], // [k_used, n_ff]
    constant MoeGateUpDecodeParams& p [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tiisg  [[thread_index_in_simdgroup]],
    uint sgitg  [[simdgroup_index_in_threadgroup]]
) {
    uint r0 = (tgpig.x * 4u + sgitg) * 2u;
    if (r0 >= p.n_ff) return;
    uint nr = min(2u, p.n_ff - r0);
    uint j = tgpig.z;
    uint exp_id = top_exp[j];

    uint nb = p.n_embd / 32u;
    ulong row_bytes = ulong(nb) * 34ul;
    ulong exp_bytes = ulong(2u * p.n_ff) * row_bytes;
    const device uchar* exp_base = weights + p.w_off + ulong(exp_id) * exp_bytes;
    const device uchar* wg0 = exp_base + ulong(r0) * row_bytes;
    const device uchar* wu0 = exp_base + ulong(p.n_ff + r0) * row_bytes;

    uint ix = tiisg >> 2;
    uint il = tiisg & 3u;

    float g0 = 0.0f;
    float u0 = 0.0f;
    float g1 = 0.0f;
    float u1 = 0.0f;
    for (uint ib = ix; ib < nb; ib += 8u) {
        const device float4* xp = (const device float4*)(x + ib * 32u + il * 8u);
        half4 y0 = half4(xp[0]);
        half4 y1 = half4(xp[1]);
        ulong boff = ulong(ib) * 34ul;
        g0 += q8_dot8_h((const device block_q8_0*)(wg0 + boff), il, y0, y1);
        u0 += q8_dot8_h((const device block_q8_0*)(wu0 + boff), il, y0, y1);
        if (nr > 1u) {
            g1 += q8_dot8_h((const device block_q8_0*)(wg0 + row_bytes + boff), il, y0, y1);
            u1 += q8_dot8_h((const device block_q8_0*)(wu0 + row_bytes + boff), il, y0, y1);
        }
    }

    g0 = simd_sum(g0);
    u0 = simd_sum(u0);
    g1 = simd_sum(g1);
    u1 = simd_sum(u1);

    if (tiisg == 0u) {
        float sc = (p.scale_off != 0ul) ? ((const device float*)(weights + p.scale_off))[exp_id] : 1.0f;
        float gv0 = g0 * sc;
        float uv0 = u0 * sc;
        float act0 = p.situ_beta * tanh(gv0 * p.situ_inv_beta) * sigmoid_f(gv0);
        float up0 = (p.situ_lb > 0.0f) ? (p.situ_lb * tanh(uv0 * p.situ_inv_lb)) : uv0;
        moe_act[ulong(j) * p.n_ff + r0] = act0 * up0;
        if (nr > 1u) {
            float gv1 = g1 * sc;
            float uv1 = u1 * sc;
            float act1 = p.situ_beta * tanh(gv1 * p.situ_inv_beta) * sigmoid_f(gv1);
            float up1 = (p.situ_lb > 0.0f) ? (p.situ_lb * tanh(uv1 * p.situ_inv_lb)) : uv1;
            moe_act[ulong(j) * p.n_ff + r0 + 1u] = act1 * up1;
        }
    }
}

// ============================================================================
// 16. Decode Split-Expert MoE Down (Q8_0) — 1 SG per 2 rows, 8 bytes/thread (521 GB/s!)
// ZERO barriers, ZERO shmem, exact FP32 float4 accumulation -> 1.67x faster!
// Grid: (ceil(n_embd / 8), 1, k_used), TG: (32, 4, 1)
// ============================================================================
struct MoeDownDecodeParams {
    ulong w_off;
    ulong scale_off;
    uint n_embd;
    uint n_ff;
    uint k_used;
};

kernel void moe_down_split_decode_q8_0(
    const device uchar* weights   [[buffer(0)]],
    const device float* moe_act   [[buffer(1)]], // [k_used, n_ff]
    const device uint* top_exp    [[buffer(2)]], // [k_used]
    const device float* top_w     [[buffer(3)]], // [k_used]
    device float* down_unsorted   [[buffer(4)]], // [k_used, n_embd]
    constant MoeDownDecodeParams& p [[buffer(5)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tiisg  [[thread_index_in_simdgroup]],
    uint sgitg  [[simdgroup_index_in_threadgroup]]
) {
    uint r0 = (tgpig.x * 4u + sgitg) * 2u;
    if (r0 >= p.n_embd) return;
    uint nr = min(2u, p.n_embd - r0);
    uint j = tgpig.z;
    uint exp_id = top_exp[j];

    uint nb = p.n_ff / 32u; // 36
    ulong row_bytes = ulong(nb) * 34ul;
    ulong exp_bytes = ulong(p.n_embd) * row_bytes;
    const device uchar* w0 = weights + p.w_off + ulong(exp_id) * exp_bytes + ulong(r0) * row_bytes;
    const device float* x = moe_act + ulong(j) * p.n_ff;

    uint ix = tiisg >> 2; // 0..7 (8 blocks/step!)
    uint il = tiisg & 3u; // 0..3 (8 bytes/thread -> 2x bandwidth vs 4 bytes/thread!)

    float s0 = 0.0f;
    float s1 = 0.0f;
    for (uint ib = ix; ib < nb; ib += 8u) {
        const device float4* xp = (const device float4*)(x + ib * 32u + il * 8u);
        float4 y0 = xp[0];
        float4 y1 = xp[1];
        s0 += q8_dot8((const device block_q8_0*)(w0 + ulong(ib) * 34ul), il, y0, y1);
        if (nr > 1u) {
            s1 += q8_dot8((const device block_q8_0*)(w0 + row_bytes + ulong(ib) * 34ul), il, y0, y1);
        }
    }

    float sc = (p.scale_off != 0ul) ? ((const device float*)(weights + p.scale_off))[exp_id] : 1.0f;
    float w = top_w[j] * sc;
    s0 = simd_sum(s0) * w;
    s1 = simd_sum(s1) * w;

    if (tiisg == 0u) {
        ulong base = ulong(j) * p.n_embd + r0;
        down_unsorted[base] = s0;
        if (nr > 1u) down_unsorted[base + 1u] = s1;
    }
}

// ============================================================================
// 16b. Decode FUSED MoE Down (Q8_0) + Expert Reduce + ffn_post_conv + Residual Add
// 4 rows per TG, 4 SGs split k_used experts -> 4x activation reuse, 4x fewer TGs!
// Grid: (ceil(n_embd / 4), 1, 1), TG: (32, 4, 1)
// ============================================================================
struct MoeDownFusedDecodeParams {
    ulong w_off;
    ulong scale_off;
    ulong conv_w_off;
    ulong hist_off;
    uint n_embd;
    uint n_ff;
    uint k_used;
    uint l_cache;
};

kernel void moe_down_fused_conv_add_decode(
    const device uchar* weights          [[buffer(0)]],
    const device float* moe_act          [[buffer(1)]], // [k_used, n_ff]
    const device uint* top_exp           [[buffer(2)]], // [k_used]
    const device float* top_w            [[buffer(3)]], // [k_used]
    device float* x_buf                  [[buffer(4)]], // [n_embd] in-place residual add
    device float* conv_hist              [[buffer(5)]],
    constant MoeDownFusedDecodeParams& p [[buffer(6)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]
) {
    uint r0 = tgpig * 4u;
    if (r0 >= p.n_embd) return;
    uint nr = min(4u, p.n_embd - r0);

    uint nb = p.n_ff / 32u;
    ulong row_bytes = ulong(nb) * 34ul;
    ulong exp_bytes = ulong(p.n_embd) * row_bytes;
    uint ix = tiisg >> 2; // 0..7
    uint il = tiisg & 3u; // 0..3 (8 bytes/thread)

    float tot0 = 0.0f;
    float tot1 = 0.0f;
    float tot2 = 0.0f;
    float tot3 = 0.0f;
    for (uint j = sgitg; j < p.k_used; j += 4u) {
        uint exp_id = top_exp[j];
        const device uchar* w0 = weights + p.w_off + ulong(exp_id) * exp_bytes + ulong(r0) * row_bytes;
        const device float* x = moe_act + ulong(j) * p.n_ff;
        float s0 = 0.0f;
        float s1 = 0.0f;
        float s2 = 0.0f;
        float s3 = 0.0f;
        for (uint ib = ix; ib < nb; ib += 8u) {
            const device float4* xp = (const device float4*)(x + ib * 32u + il * 8u);
            float4 y0 = xp[0];
            float4 y1 = xp[1];
            ulong boff = ulong(ib) * 34ul;
            s0 += q8_dot8((const device block_q8_0*)(w0 + boff), il, y0, y1);
            if (nr > 1u) s1 += q8_dot8((const device block_q8_0*)(w0 + row_bytes + boff), il, y0, y1);
            if (nr > 2u) s2 += q8_dot8((const device block_q8_0*)(w0 + 2ul * row_bytes + boff), il, y0, y1);
            if (nr > 3u) s3 += q8_dot8((const device block_q8_0*)(w0 + 3ul * row_bytes + boff), il, y0, y1);
        }
        float sc = (p.scale_off != 0ul) ? ((const device float*)(weights + p.scale_off))[exp_id] : 1.0f;
        float w = top_w[j] * sc;
        tot0 += simd_sum(s0) * w;
        if (nr > 1u) tot1 += simd_sum(s1) * w;
        if (nr > 2u) tot2 += simd_sum(s2) * w;
        if (nr > 3u) tot3 += simd_sum(s3) * w;
    }

    threadgroup float sh[4][4];
    if (tiisg == 0u) {
        sh[0][sgitg] = tot0;
        sh[1][sgitg] = tot1;
        sh[2][sgitg] = tot2;
        sh[3][sgitg] = tot3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0u && tiisg < nr) {
        uint ch = r0 + tiisg;
        float x_cur = sh[tiisg][0] + sh[tiisg][1] + sh[tiisg][2] + sh[tiisg][3];
        uint h_len = p.l_cache - 1u;
        const device float* cw = (const device float*)(weights + p.conv_w_off) + ulong(ch) * p.l_cache;
        device float* hist = conv_hist + p.hist_off + ulong(ch) * h_len;
        float h0 = hist[0], h1 = hist[1], h2 = hist[2];
        float sum = x_cur * cw[3] + h0 * cw[0] + h1 * cw[1] + h2 * cw[2];
        hist[0] = h1;
        hist[1] = h2;
        hist[2] = x_cur;
        x_buf[ch] += (x_cur + sum) * rsqrt(float(p.l_cache + 1u));
    }
}

// ============================================================================
// 16c. Direct-Half Prefill Helpers: f32_to_f16, gather_x_to_half, situ_to_half
// ============================================================================
kernel void f32_to_f16_vec4(
    const device float4* src [[buffer(0)]],
    device half4* dst        [[buffer(1)]],
    constant uint& n_f4      [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n_f4) {
        dst[gid] = half4(src[gid]);
    }
}

struct GatherHalfParams {
    uint total_pairs;
    uint K;
    uint k_used;
    uint _pad;
};

kernel void gather_x_to_half(
    const device float* X      [[buffer(0)]],
    const device uint* hids    [[buffer(1)]],
    device half* X_half        [[buffer(2)]],
    constant GatherHalfParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col4 = gid.x * 4u;
    uint row = gid.y;
    if (row >= p.total_pairs || col4 >= p.K) return;
    uint src = hids[row] / p.k_used;
    *(device half4*)(X_half + ulong(row) * p.K + col4) =
        half4(*(const device float4*)(X + ulong(src) * p.K + col4));
}

// ============================================================================
// 17. Batched Prefill Q8_0 GEMM via simdgroup_half8x8 -> simdgroup_float8x8
// Computes Y[T, N] = X[T, K] * W[N, K]^T
// Tile: NR0 = 64 (N), NR1 = 32 (T), NK = 32 (1 block_q8_0), NSG = 4 (2x2 SGs)
// Grid: (ceil(T / 32), ceil(N / 64), 1), TG: (32, 4, 1)
// ============================================================================
struct Q8MmParams {
    ulong w_off;
    uint T;
    uint N;
    uint K;
};

kernel void q8_0_mm(
    const device uchar* weights [[buffer(0)]],
    const device float* X       [[buffer(1)]], // [T, K]
    device float* Y             [[buffer(2)]], // [T, N]
    constant Q8MmParams& p      [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tiisg  [[thread_index_in_simdgroup]],
    uint sgitg  [[simdgroup_index_in_threadgroup]]
) {
    uint t0 = tgpig.x * 32u;
    uint n0 = tgpig.y * 64u;
    if (t0 >= p.T || n0 >= p.N) return;

    uint tid = sgitg * 32u + tiisg; // 0..127
    uint nb = p.K / 32u;
    ulong row_bytes = ulong(nb) * 34ul;

    // Shared memory: sa [64 rows x 36 half] = 4608 B, sb [32 toks x 36 half] = 2304 B
    // Reused at end as sc [32 toks x 64 float] = 8192 B (union via single array)
    threadgroup float sh_union[2048]; // 8192 bytes!
    threadgroup half* sa = (threadgroup half*)sh_union;               // 2304 halfs (4608 B)
    threadgroup half* sb = ((threadgroup half*)sh_union) + 2304u;     // 1152 halfs (2304 B)

    // 2x2 SG layout: sg_m in {0,1} covers 16 tokens (2x8), sg_n in {0,1} covers 32 rows (4x8)
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    simdgroup_float8x8 mc[2][4];
    for (uint im = 0u; im < 2u; ++im) {
        for (uint in = 0u; in < 4u; ++in) {
            mc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint w_row_local = tid >> 1;    // 0..63
    uint w_half = tid & 1u;         // 0 or 1 (16 elements per thread)
    uint x_tok_local = tid >> 2;    // 0..31
    uint x_k_off = (tid & 3u) * 8u; // 0, 8, 16, 24

    uint global_w_row = n0 + w_row_local;
    const device uchar* w_row_ptr = weights + p.w_off + ulong(min(global_w_row, p.N - 1u)) * row_bytes;
    bool w_valid = (global_w_row < p.N);

    uint global_x_tok = t0 + x_tok_local;
    const device float* x_tok_ptr = X + ulong(min(global_x_tok, p.T - 1u)) * p.K;
    bool x_valid = (global_x_tok < p.T);

    for (uint ib = 0u; ib < nb; ++ib) {
        // Load & dequantize A (W tile: 64 rows x 32 K) into sa[row * 36 + k]
        threadgroup half4* sa_dst = (threadgroup half4*)(sa + w_row_local * 36u + w_half * 16u);
        if (w_valid) {
            const device block_q8_0* blk = (const device block_q8_0*)(w_row_ptr + ulong(ib) * 34ul);
            half d = blk->d;
            const device packed_char4* qp = (const device packed_char4*)(blk->qs + w_half * 16u);
            sa_dst[0] = half4(qp[0]) * d;
            sa_dst[1] = half4(qp[1]) * d;
            sa_dst[2] = half4(qp[2]) * d;
            sa_dst[3] = half4(qp[3]) * d;
        } else {
            sa_dst[0] = half4(0.0h);
            sa_dst[1] = half4(0.0h);
            sa_dst[2] = half4(0.0h);
            sa_dst[3] = half4(0.0h);
        }

        // Load B (X tile: 32 toks x 32 K) into sb[tok * 36 + k]
        threadgroup half4* sb_dst = (threadgroup half4*)(sb + x_tok_local * 36u + x_k_off);
        if (x_valid) {
            const device float4* xp = (const device float4*)(x_tok_ptr + ib * 32u + x_k_off);
            sb_dst[0] = half4(xp[0]);
            sb_dst[1] = half4(xp[1]);
        } else {
            sb_dst[0] = half4(0.0h);
            sb_dst[1] = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4 K-steps of 8
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 mb[2];
            simdgroup_half8x8 ma[4];
            for (uint im = 0u; im < 2u; ++im) {
                simdgroup_load(mb[im], sb, 36u, ulong2(ks, sg_m * 16u + im * 8u), false);
            }
            for (uint in = 0u; in < 4u; ++in) {
                // transpose=true: [8 rows x 8 k] -> [8 k x 8 rows]
                simdgroup_load(ma[in], sa, 36u, ulong2(ks, sg_n * 32u + in * 8u), true);
            }
            for (uint im = 0u; im < 2u; ++im) {
                for (uint in = 0u; in < 4u; ++in) {
                    simdgroup_multiply_accumulate(mc[im][in], mb[im], ma[in], mc[im][in]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Stage C [32 x 64] through sh_union and bounds-checked write to Y[T, N]
    for (uint im = 0u; im < 2u; ++im) {
        for (uint in = 0u; in < 4u; ++in) {
            simdgroup_store(mc[im][in], sh_union, 64u, ulong2(sg_n * 32u + in * 8u, sg_m * 16u + im * 8u), false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads cooperatively write 32 x 64 = 2048 floats (16 floats = 4 float4 per thread)
    uint out_row_base = tid >> 4; // 0..7 (step 8 -> 4 rows per thread)
    uint out_col4 = (tid & 15u) * 4u; // 0, 4, ..., 60
    for (uint rt = out_row_base; rt < 32u; rt += 8u) {
        uint gt = t0 + rt;
        if (gt < p.T) {
            uint gn = n0 + out_col4;
            if (gn + 3u < p.N) {
                *(device float4*)(Y + ulong(gt) * p.N + gn) = *(threadgroup float4*)(sh_union + rt * 64u + out_col4);
            } else {
                for (uint c = 0u; c < 4u && gn + c < p.N; ++c) {
                    Y[ulong(gt) * p.N + gn + c] = sh_union[rt * 64u + out_col4 + c];
                }
            }
        }
    }
}

// ============================================================================
// 18. Batched Prefill F32 GEMM via simdgroup_float8x8 (Router + Loop Controllers)
// Tile: NR0 = 32 (N), NR1 = 32 (T), NK = 16, NSG = 4 (2x2 SGs, each 16x16 = 2x2 of 8x8)
// Grid: (ceil(T / 32), ceil(N / 32), 1), TG: (32, 4, 1)
// ============================================================================
struct F32MmParams {
    ulong w_off;
    uint T;
    uint N;
    uint K;
};

kernel void f32_mm(
    const device uchar* weights [[buffer(0)]],
    const device float* X       [[buffer(1)]], // [T, K]
    device float* Y             [[buffer(2)]], // [T, N]
    constant F32MmParams& p     [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tiisg  [[thread_index_in_simdgroup]],
    uint sgitg  [[simdgroup_index_in_threadgroup]]
) {
    uint t0 = tgpig.x * 32u;
    uint n0 = tgpig.y * 32u;
    if (t0 >= p.T || n0 >= p.N) return;

    uint tid = sgitg * 32u + tiisg; // 0..127
    // sa: [32 x 20] floats = 2560 B, sb: [32 x 20] floats = 2560 B -> total 5120 B
    threadgroup float sh_union[1280]; // 5120 bytes (also fits sc 32x32 = 1024 floats!)
    threadgroup float* sa = sh_union;
    threadgroup float* sb = sh_union + 640u;

    uint sg_m = sgitg >> 1; // 0..1 (16 toks)
    uint sg_n = sgitg & 1u; // 0..1 (16 cols)

    simdgroup_float8x8 mc[2][2];
    for (uint im = 0u; im < 2u; ++im) {
        for (uint in = 0u; in < 2u; ++in) {
            mc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint row_local = tid >> 2;      // 0..31
    uint k_local = (tid & 3u) * 4u; // 0, 4, 8, 12

    uint gw = n0 + row_local;
    uint gt = t0 + row_local;
    const device float* w_ptr = (const device float*)(weights + p.w_off) + ulong(min(gw, p.N - 1u)) * p.K;
    const device float* x_ptr = X + ulong(min(gt, p.T - 1u)) * p.K;
    bool w_ok = (gw < p.N);
    bool x_ok = (gt < p.T);

    for (uint k0 = 0u; k0 < p.K; k0 += 16u) {
        threadgroup float4* sa_d = (threadgroup float4*)(sa + row_local * 20u + k_local);
        threadgroup float4* sb_d = (threadgroup float4*)(sb + row_local * 20u + k_local);
        sa_d[0] = (w_ok && k0 + k_local < p.K) ? *(const device float4*)(w_ptr + k0 + k_local) : float4(0.0f);
        sb_d[0] = (x_ok && k0 + k_local < p.K) ? *(const device float4*)(x_ptr + k0 + k_local) : float4(0.0f);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 16u; ks += 8u) {
            simdgroup_float8x8 mb[2], ma[2];
            for (uint im = 0u; im < 2u; ++im) {
                simdgroup_load(mb[im], sb, 20u, ulong2(ks, sg_m * 16u + im * 8u), false);
            }
            for (uint in = 0u; in < 2u; ++in) {
                simdgroup_load(ma[in], sa, 20u, ulong2(ks, sg_n * 16u + in * 8u), true);
            }
            for (uint im = 0u; im < 2u; ++im) {
                for (uint in = 0u; in < 2u; ++in) {
                    simdgroup_multiply_accumulate(mc[im][in], mb[im], ma[in], mc[im][in]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint im = 0u; im < 2u; ++im) {
        for (uint in = 0u; in < 2u; ++in) {
            simdgroup_store(mc[im][in], sh_union, 32u, ulong2(sg_n * 16u + in * 8u, sg_m * 16u + im * 8u), false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads write 32x32 = 1024 floats (2 float4 per thread)
    uint rt = tid >> 3;        // 0..15 (step 16)
    uint c4 = (tid & 7u) * 4u; // 0, 4, ..., 28
    for (uint r = rt; r < 32u; r += 16u) {
        uint g_t = t0 + r;
        if (g_t < p.T) {
            uint g_n = n0 + c4;
            if (g_n + 3u < p.N) {
                *(device float4*)(Y + ulong(g_t) * p.N + g_n) = *(threadgroup float4*)(sh_union + r * 32u + c4);
            } else {
                for (uint c = 0u; c < 4u && g_n + c < p.N; ++c) {
                    Y[ulong(g_t) * p.N + g_n + c] = sh_union[r * 32u + c4 + c];
                }
            }
        }
    }
}

// ============================================================================
// 19. Batched Token-Grouped MoE Bucketing + Tile Descriptor Builder
// Grid: (1, 1, 1), TG: (128, 1, 1) (supports n_expert <= 256)
// ============================================================================
struct MoeTileBuildParams {
    uint T;
    uint k_used;
    uint n_expert;
    uint tile_size;
    uint grid_y_gu;
    uint grid_y_dn;
};

struct MoeTileDesc {
    uint exp_id;
    uint base_idx;
    uint count;
    uint _pad;
};

kernel void moe_build_tiles(
    const device uint* top_exp    [[buffer(0)]], // [T * k_used]
    device MoeTileDesc* tiles     [[buffer(1)]],
    device uint* hids             [[buffer(2)]], // [T * k_used] packed (t * k_used + slot)
    device uint* n_tiles_out      [[buffer(3)]], // [1]
    device uint* indirect_args    [[buffer(4)]], // [8] = two MTLDispatchThreadgroupsIndirectArguments
    constant MoeTileBuildParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup uint counts[256];
    threadgroup uint offsets[256];
    threadgroup uint cursor[256];

    uint total_pairs = p.T * p.k_used;
    for (uint e = tid; e < p.n_expert; e += 128u) {
        counts[e] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < total_pairs; idx += 128u) {
        uint e = top_exp[idx];
        atomic_fetch_add_explicit((threadgroup atomic_uint*)&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint running = 0u;
        uint tile_i = 0u;
        for (uint e = 0u; e < p.n_expert; ++e) {
            uint c = counts[e];
            offsets[e] = running;
            cursor[e] = running;
            uint pos = 0u;
            while (pos < c) {
                uint chunk = min(p.tile_size, c - pos);
                tiles[tile_i] = { e, running + pos, chunk, 0u };
                tile_i++;
                pos += chunk;
            }
            running += c;
        }
        n_tiles_out[0] = tile_i;
        // Write exact indirect dispatch grids (offset 0 = Gate+Up, offset 16 = Down) -> ZERO empty TGs!
        indirect_args[0] = tile_i; indirect_args[1] = p.grid_y_gu; indirect_args[2] = 1u; indirect_args[3] = 0u;
        indirect_args[4] = tile_i; indirect_args[5] = p.grid_y_dn; indirect_args[6] = 1u; indirect_args[7] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < total_pairs; idx += 128u) {
        uint e = top_exp[idx];
        uint dst_pos = atomic_fetch_add_explicit((threadgroup atomic_uint*)&cursor[e], 1u, memory_order_relaxed);
        hids[dst_pos] = idx;
    }
}

// ============================================================================
// 20. Batched Token-Grouped MoE Q8_0 GEMM (handles BOTH Gate+Up AND Down!)
// mode == 0 (Gate+Up): gathers X[hids[idx] / k_used], writes Y_sorted[idx] * scale[exp]
// mode == 1 (Down):    reads X_sorted[idx] contiguously, scatters weighted Y_unsorted[hids[idx]]
// Grid: (max_tiles, ceil(N / 64), 1), TG: (32, 4, 1)
// ============================================================================
struct MoeMmParams {
    ulong w_off;
    ulong scale_off;
    uint N;
    uint K;
    uint k_used;
    uint mode; // 0 = gate_up (gather X, contiguous Y), 1 = down (contiguous X, weighted scatter Y)
};

kernel void moe_mm_q8_0(
    const device uchar* weights   [[buffer(0)]],
    const device float* X         [[buffer(1)]],
    device float* Y               [[buffer(2)]],
    const device MoeTileDesc* tiles [[buffer(3)]],
    const device uint* hids       [[buffer(4)]],
    const device uint* n_tiles    [[buffer(5)]],
    const device float* top_w     [[buffer(6)]], // [T * k_used] (used when mode == 1)
    constant MoeMmParams& p       [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tiisg  [[thread_index_in_simdgroup]],
    uint sgitg  [[simdgroup_index_in_threadgroup]]
) {
    uint tile_i = tgpig.x;
    if (tile_i >= n_tiles[0]) return;
    uint n0 = tgpig.y * 64u;
    if (n0 >= p.N) return;

    MoeTileDesc td = tiles[tile_i];
    uint exp_id = td.exp_id;
    uint base_idx = td.base_idx;
    uint cnt = td.count; // 1..32

    uint tid = sgitg * 32u + tiisg;
    uint nb = p.K / 32u;
    ulong row_bytes = ulong(nb) * 34ul;
    ulong exp_bytes = ulong(p.N) * row_bytes;
    const device uchar* exp_base = weights + p.w_off + ulong(exp_id) * exp_bytes;

    threadgroup float sh_union[2048]; // 8192 bytes
    threadgroup half* sa = (threadgroup half*)sh_union;
    threadgroup half* sb = ((threadgroup half*)sh_union) + 2304u;
    threadgroup uint sh_hids[32];

    if (tid < cnt) {
        sh_hids[tid] = hids[base_idx + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;
    bool sg_active = (sg_m * 16u < cnt);

    simdgroup_float8x8 mc[2][4];
    for (uint im = 0u; im < 2u; ++im) {
        for (uint in = 0u; in < 4u; ++in) {
            mc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint w_row_local = tid >> 1;
    uint w_half = tid & 1u;
    uint x_tok_local = tid >> 2;
    uint x_k_off = (tid & 3u) * 8u;

    uint gw = n0 + w_row_local;
    const device uchar* w_row_ptr = exp_base + ulong(min(gw, p.N - 1u)) * row_bytes;
    bool w_ok = (gw < p.N);

    bool x_ok = (x_tok_local < cnt);
    uint x_src_row = 0u;
    if (x_ok) {
        x_src_row = (p.mode == 0u) ? (sh_hids[x_tok_local] / p.k_used) : (base_idx + x_tok_local);
    }
    const device float* x_row_ptr = X + ulong(x_src_row) * p.K;

    for (uint ib = 0u; ib < nb; ++ib) {
        threadgroup half4* sa_dst = (threadgroup half4*)(sa + w_row_local * 36u + w_half * 16u);
        if (w_ok) {
            const device block_q8_0* blk = (const device block_q8_0*)(w_row_ptr + ulong(ib) * 34ul);
            half d = blk->d;
            const device packed_char4* qp = (const device packed_char4*)(blk->qs + w_half * 16u);
            sa_dst[0] = half4(qp[0]) * d;
            sa_dst[1] = half4(qp[1]) * d;
            sa_dst[2] = half4(qp[2]) * d;
            sa_dst[3] = half4(qp[3]) * d;
        } else {
            sa_dst[0] = half4(0.0h); sa_dst[1] = half4(0.0h);
            sa_dst[2] = half4(0.0h); sa_dst[3] = half4(0.0h);
        }

        threadgroup half4* sb_dst = (threadgroup half4*)(sb + x_tok_local * 36u + x_k_off);
        if (x_ok) {
            const device float4* xp = (const device float4*)(x_row_ptr + ib * 32u + x_k_off);
            sb_dst[0] = half4(xp[0]);
            sb_dst[1] = half4(xp[1]);
        } else {
            sb_dst[0] = half4(0.0h);
            sb_dst[1] = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 mb[2], ma[4];
                for (uint im = 0u; im < 2u; ++im) {
                    simdgroup_load(mb[im], sb, 36u, ulong2(ks, sg_m * 16u + im * 8u), false);
                }
                for (uint in = 0u; in < 4u; ++in) {
                    simdgroup_load(ma[in], sa, 36u, ulong2(ks, sg_n * 32u + in * 8u), true);
                }
                for (uint im = 0u; im < 2u; ++im) {
                    for (uint in = 0u; in < 4u; ++in) {
                        simdgroup_multiply_accumulate(mc[im][in], mb[im], ma[in], mc[im][in]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_active) {
        for (uint im = 0u; im < 2u; ++im) {
            for (uint in = 0u; in < 4u; ++in) {
                simdgroup_store(mc[im][in], sh_union, 64u, ulong2(sg_n * 32u + in * 8u, sg_m * 16u + im * 8u), false);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float exp_sc = (p.scale_off != 0ul) ? ((const device float*)(weights + p.scale_off))[exp_id] : 1.0f;

    uint out_row_base = tid >> 4;     // 0..7
    uint out_col4 = (tid & 15u) * 4u; // 0..60
    for (uint rt = out_row_base; rt < cnt; rt += 8u) {
        uint gn = n0 + out_col4;
        uint dst_row = (p.mode == 0u) ? (base_idx + rt) : sh_hids[rt];
        float mult = (p.mode == 0u) ? exp_sc : (exp_sc * top_w[sh_hids[rt]]);
        if (gn + 3u < p.N) {
            float4 v = *(threadgroup float4*)(sh_union + rt * 64u + out_col4) * mult;
            *(device float4*)(Y + ulong(dst_row) * p.N + gn) = v;
        } else {
            for (uint c = 0u; c < 4u && gn + c < p.N; ++c) {
                Y[ulong(dst_row) * p.N + gn + c] = sh_union[rt * 64u + out_col4 + c] * mult;
            }
        }
    }
}

// ============================================================================
// 21. Batched SiTU Activation on Expert-Sorted Gate+Up -> Act
// Grid: (ceil(n_ff / 128), T * k_used, 1), TG: (128, 1, 1)
// ============================================================================
struct SituBatchedParams {
    uint n_ff;
    float beta;
    float inv_beta;
    float lb;
    float inv_lb;
};

kernel void situ_batched(
    const device float* gu_sorted [[buffer(0)]], // [total_pairs, 2 * n_ff]
    device float* act_sorted      [[buffer(1)]], // [total_pairs, n_ff]
    constant SituBatchedParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint pair = gid.y;
    if (c >= p.n_ff) return;
    ulong gu_base = ulong(pair) * (2u * p.n_ff);
    float g = gu_sorted[gu_base + c];
    float u = gu_sorted[gu_base + p.n_ff + c];
    float act = p.beta * tanh(g * p.inv_beta) * sigmoid_f(g);
    float up_v = (p.lb > 0.0f) ? (p.lb * tanh(u * p.inv_lb)) : u;
    act_sorted[ulong(pair) * p.n_ff + c] = act * up_v;
}

kernel void situ_to_half(
    const device float* gu_sorted [[buffer(0)]], // [total_pairs, 2 * n_ff]
    device half* act_half         [[buffer(1)]], // [total_pairs, n_ff]
    constant SituBatchedParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c4 = gid.x * 4u;
    uint pair = gid.y;
    if (c4 >= p.n_ff) return;
    ulong gu_base = ulong(pair) * (2u * p.n_ff);
    ulong out_base = ulong(pair) * p.n_ff;
    if (c4 + 3u < p.n_ff) {
        float4 g = *(const device float4*)(gu_sorted + gu_base + c4);
        float4 u = *(const device float4*)(gu_sorted + gu_base + p.n_ff + c4);
        float4 sig = float4(sigmoid_f(g.x), sigmoid_f(g.y), sigmoid_f(g.z), sigmoid_f(g.w));
        float4 act = p.beta * tanh(g * p.inv_beta) * sig;
        float4 up_v = (p.lb > 0.0f) ? (p.lb * tanh(u * p.inv_lb)) : u;
        *(device half4*)(act_half + out_base + c4) = half4(act * up_v);
    } else {
        for (uint i = 0u; i < 4u && c4 + i < p.n_ff; ++i) {
            float g = gu_sorted[gu_base + c4 + i];
            float u = gu_sorted[gu_base + p.n_ff + c4 + i];
            float act = p.beta * tanh(g * p.inv_beta) * sigmoid_f(g);
            float up_v = (p.lb > 0.0f) ? (p.lb * tanh(u * p.inv_lb)) : u;
            act_half[out_base + c4 + i] = half(act * up_v);
        }
    }
}

// ============================================================================
// 22. GPU 2-Stage Greedy Argmax over Vocab (200K floats in ~15 us, 4-byte CPU read!)
// Tie-breaking matches CPU Sampler::sample (smallest token id wins on equal logit)
// ============================================================================
kernel void argmax_stage1(
    const device float* logits [[buffer(0)]],
    device float* part_val     [[buffer(1)]], // [256]
    device uint* part_idx      [[buffer(2)]], // [256]
    constant uint& n           [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]
) {
    float best_v = -1e38f;
    uint best_i = 0xFFFFFFFFu;
    uint stride = 256u * 256u;
    for (uint idx = tgpig * 256u + tid; idx < n; idx += stride) {
        float v = logits[idx];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    // Simdgroup reduce
    float sg_mx = simd_max(best_v);
    uint cand_i = (best_v == sg_mx) ? best_i : 0xFFFFFFFFu;
    uint sg_i = simd_min(cand_i);

    threadgroup float sh_v[8];
    threadgroup uint sh_i[8];
    if (tiisg == 0u) {
        sh_v[sgitg] = sg_mx;
        sh_i[sgitg] = sg_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0u) {
        float lv = (tiisg < 8u) ? sh_v[tiisg] : -1e38f;
        uint li = (tiisg < 8u) ? sh_i[tiisg] : 0xFFFFFFFFu;
        float mx = simd_max(lv);
        uint ci = (lv == mx) ? li : 0xFFFFFFFFu;
        uint wi = simd_min(ci);
        if (tiisg == 0u) {
            part_val[tgpig] = mx;
            part_idx[tgpig] = wi;
        }
    }
}

kernel void argmax_stage2(
    const device float* part_val [[buffer(0)]], // [256]
    const device uint* part_idx  [[buffer(1)]], // [256]
    device uint* out_tok         [[buffer(2)]], // [1]
    uint tid   [[thread_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]
) {
    float lv = part_val[tid];
    uint li = part_idx[tid];
    float sg_mx = simd_max(lv);
    uint sg_i = simd_min((lv == sg_mx) ? li : 0xFFFFFFFFu);

    threadgroup float sh_v[8];
    threadgroup uint sh_i[8];
    if (tiisg == 0u) {
        sh_v[sgitg] = sg_mx;
        sh_i[sgitg] = sg_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0u) {
        float v = (tiisg < 8u) ? sh_v[tiisg] : -1e38f;
        uint i = (tiisg < 8u) ? sh_i[tiisg] : 0xFFFFFFFFu;
        float mx = simd_max(v);
        uint wi = simd_min((v == mx) ? i : 0xFFFFFFFFu);
        if (tiisg == 0u) {
            out_tok[0] = wi;
        }
    }
}

// ============================================================================
// 23. Fast In-Encoder Buffer Copy (avoids compute->blit->compute encoder splits!)
// Grid: (ceil(n_f32 / 1024), 1, 1), TG: (256, 1, 1)
// ============================================================================
kernel void copy_f32(
    const device float4* src [[buffer(0)]],
    device float4* dst       [[buffer(1)]],
    constant uint& n_f4      [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n_f4) {
        dst[gid] = src[gid];
    }
}

// ============================================================================
// 24. GPU-Side Stochastic Sampling (temp, top_k, top_p, min_p, repeat_penalty)
// ============================================================================
struct GpuSampleParams {
    uint vocab_size;
    uint n_blocks;
    uint out_slot;
    uint top_k;
    float temperature;
    float top_p;
    float min_p;
    float repeat_penalty;
    uint repeat_last_n;
    uint rng_lo;
    uint rng_hi;
    uint _pad;
};

kernel void apply_repeat_penalty(
    device float* logits           [[buffer(0)]],
    const device uint* recent_ring [[buffer(1)]],
    constant GpuSampleParams& p    [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint len = min(recent_ring[1], min(p.repeat_last_n, 64u));
    uint head = recent_ring[0];
    uint tok = (tid < len) ? recent_ring[4u + ((head - 1u - tid) & 63u)] : 0xFFFFFFFFu;
    threadgroup uint sh_toks[64];
    sh_toks[tid] = tok;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < len && tok < p.vocab_size) {
        for (uint j = 0u; j < tid; ++j) {
            if (sh_toks[j] == tok) return;
        }
        float v = logits[tok];
        logits[tok] = (v > 0.0f) ? (v / p.repeat_penalty) : (v * p.repeat_penalty);
    }
}

kernel void sample_prep(
    const device float* partial_vals [[buffer(0)]],
    const device uint* partial_idxs  [[buffer(1)]],
    device uint* sample_meta         [[buffer(2)]],
    device uint* cand_ids            [[buffer(3)]],
    device float* cand_vals          [[buffer(4)]],
    device uint* out_tok             [[buffer(5)]],
    device uint* recent_ring         [[buffer(6)]],
    constant GpuSampleParams& p      [[buffer(7)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]
) {
    float best_v = -1e38f;
    uint best_i = 0xFFFFFFFFu;
    for (uint i = tid; i < p.n_blocks; i += 256u) {
        float v = partial_vals[i];
        uint idx = partial_idxs[i];
        if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
    }
    threadgroup float sv[8];
    threadgroup uint si[8];
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (tiisg == 0u) { sv[sgitg] = best_v; si[sgitg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u) {
        float v = (tiisg < 8u) ? sv[tiisg] : -1e38f;
        uint idx = (tiisg < 8u) ? si[tiisg] : 0xFFFFFFFFu;
        for (uint off = 4u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(v, off);
            uint oi = simd_shuffle_down(idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (tiisg == 0u) {
            if (idx == 0xFFFFFFFFu) idx = 0u;
            float cutoff = (p.min_p > 0.0f && p.min_p < 1.0f)
                ? (v + log(p.min_p) * p.temperature)
                : (v - 14.0f * max(p.temperature, 1e-5f));
            sample_meta[0] = as_type<uint>(v);
            sample_meta[1] = idx;
            sample_meta[2] = 1u;
            sample_meta[3] = as_type<uint>(cutoff);
            cand_ids[0] = idx;
            cand_vals[0] = v;
            if (p.temperature <= 1e-5f || p.top_k == 1u) {
                out_tok[p.out_slot & 3u] = idx;
                uint h = recent_ring[0];
                uint l = recent_ring[1];
                recent_ring[4u + (h & 63u)] = idx;
                recent_ring[0] = h + 1u;
                recent_ring[1] = min(l + 1u, 64u);
            }
        }
    }
}

kernel void sample_collect(
    const device float* logits       [[buffer(0)]],
    device atomic_uint* sample_meta  [[buffer(1)]],
    device uint* cand_ids            [[buffer(2)]],
    device float* cand_vals          [[buffer(3)]],
    constant GpuSampleParams& p      [[buffer(4)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint argmax_id = atomic_load_explicit(&sample_meta[1], memory_order_relaxed);
    float cutoff = as_type<float>(atomic_load_explicit(&sample_meta[3], memory_order_relaxed));
    uint base = tgpig * 1024u;
    uint end = min(base + 1024u, p.vocab_size);
    for (uint i = base + tid; i < end; i += 256u) {
        float v = logits[i];
        if (i != argmax_id && v >= cutoff && isfinite(v)) {
            uint slot = atomic_fetch_add_explicit(&sample_meta[2], 1u, memory_order_relaxed);
            if (slot < 1024u) {
                cand_ids[slot] = i;
                cand_vals[slot] = v;
            }
        }
    }
}

kernel void sample_draw(
    const device uint* sample_meta [[buffer(0)]],
    const device uint* cand_ids    [[buffer(1)]],
    const device float* cand_vals  [[buffer(2)]],
    device uint* out_tok           [[buffer(3)]],
    device uint* recent_ring       [[buffer(4)]],
    constant GpuSampleParams& p    [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sv[1024];
    threadgroup uint si[1024];
    uint raw_cnt = min(sample_meta[2], 1024u);
    sv[tid] = (tid < raw_cnt) ? cand_vals[tid] : -1e38f;
    si[tid] = (tid < raw_cnt) ? cand_ids[tid] : 0xFFFFFFFFu;
    uint t2 = tid + 512u;
    sv[t2] = (t2 < raw_cnt) ? cand_vals[t2] : -1e38f;
    si[t2] = (t2 < raw_cnt) ? cand_ids[t2] : 0xFFFFFFFFu;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (raw_cnt > 1u) {
        uint sort_n = 2u;
        while (sort_n < raw_cnt && sort_n < 1024u) sort_n <<= 1;
        uint half_n = sort_n >> 1;
        for (uint k = 2u; k <= sort_n; k <<= 1) {
            for (uint j = k >> 1; j > 0u; j >>= 1) {
                if (tid < half_n) {
                    uint low_mask = j - 1u;
                    uint i0 = ((tid & ~low_mask) << 1) | (tid & low_mask);
                    uint i1 = i0 | j;
                    float va = sv[i0], vb = sv[i1];
                    uint ia = si[i0], ib = si[i1];
                    bool a_better = (va > vb) || (va == vb && ia < ib);
                    bool want_desc = ((i0 & k) == 0u);
                    if (want_desc ? !a_better : a_better) {
                        sv[i0] = vb; si[i0] = ib;
                        sv[i1] = va; si[i1] = ia;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (tid == 0u) {
        uint n_keep = max(raw_cnt, 1u);
        if (p.top_k > 0u && p.top_k < n_keep) n_keep = p.top_k;
        float max_l = as_type<float>(sample_meta[0]);
        float inv_t = 1.0f / p.temperature;
        float sum = 0.0f;
        for (uint i = 0u; i < n_keep; ++i) {
            float ex = exp((sv[i] - max_l) * inv_t);
            sv[i] = ex;
            sum += ex;
        }
        float inv_sum = 1.0f / max(sum, 1e-30f);
        uint keep = n_keep;
        if (p.top_p > 0.0f && p.top_p < 1.0f) {
            float cum = 0.0f;
            for (uint i = 0u; i < n_keep; ++i) {
                cum += sv[i] * inv_sum;
                if (cum >= p.top_p) { keep = i + 1u; break; }
            }
        }
        float tot_p = 0.0f;
        for (uint i = 0u; i < keep; ++i) tot_p += sv[i] * inv_sum;

        ulong x = (ulong(p.rng_hi) << 32) | ulong(p.rng_lo);
        if (x == 0ul) x = 0x9E3779B97F4A7C15ul;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        ulong rv = x * 0x2545F4914F6CDD1Dul;
        float u = float(rv >> 40) / 16777216.0f;
        float r = u * tot_p;
        uint chosen = si[keep - 1u];
        float acc = 0.0f;
        for (uint i = 0u; i < keep; ++i) {
            acc += sv[i] * inv_sum;
            if (r <= acc) { chosen = si[i]; break; }
        }
        out_tok[p.out_slot & 3u] = chosen;
        uint h = recent_ring[0];
        uint l = recent_ring[1];
        recent_ring[4u + (h & 63u)] = chosen;
        recent_ring[0] = h + 1u;
        recent_ring[1] = min(l + 1u, 64u);
    }
}

