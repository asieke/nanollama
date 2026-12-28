#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Mistral 5 NemoChonk (NemoChonk-Nano-95B-A7B-Preview) Native Metal Kernels
// Zero-copy BF16 + MXFP4 (E2M1 + UE8M0) + 3-stream Wide Residual +
// Rank-3 Householder Gated DeltaProduct (GDP) + DSA Sparse NoPE MQA & Indexer
// ============================================================================

constant float E2M1_LUT[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline float e8m0_to_f32(uchar u) {
    if (u == 0u) return as_type<float>(0x00400000u); // 2^-127
    return as_type<float>(uint(u) << 23);
}

inline float nc_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float nc_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float nc_softplus(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

inline float nc_clamped_relu2(float x, float clamp_scale) {
    float t = clamp_scale * tanh(x / clamp_scale);
    float y = max(t, 0.0f);
    return y * y;
}

inline const device uchar* select_shard(
    uint shard,
    const device uchar* s0,
    const device uchar* s1,
    const device uchar* s2,
    const device uchar* s3
) {
    if (shard == 0u) return s0;
    if (shard == 1u) return s1;
    if (shard == 2u) return s2;
    return s3;
}

// ============================================================================
// 1. Embedding Lookup -> 3-Stream Wide Residual Init
// ============================================================================

struct NcEmbedParams {
    ulong emb_off;
    uint dim;
    uint vocab_size;
    uint num_streams;
    uint T;
    uint tok_slot;     // used when T == 1 and use_slot != 0
    uint use_slot;
    uint dtype;        // 0 = BF16, 1 = F32
    uint _pad;
};

kernel void nc_embed_wide_init(
    const device uchar* emb_shard [[buffer(0)]],
    const device uint* tok_buf    [[buffer(1)]],
    device float* streams         [[buffer(2)]],
    constant NcEmbedParams& p     [[buffer(3)]],
    uint2 gid                     [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.dim || t >= p.T) return;
    uint tok = (p.use_slot != 0u) ? tok_buf[p.tok_slot] : tok_buf[t];
    if (tok >= p.vocab_size) tok = p.vocab_size - 1u;
    float v;
    if (p.dtype == 0u) {
        const device ushort* emb = (const device ushort*)(emb_shard + p.emb_off);
        v = bf16_to_f32(emb[ulong(tok) * ulong(p.dim) + ulong(d)]);
    } else {
        const device float* emb = (const device float*)(emb_shard + p.emb_off);
        v = emb[ulong(tok) * ulong(p.dim) + ulong(d)];
    }
    ulong base = ulong(t) * ulong(p.num_streams) * ulong(p.dim);
    for (uint s = 0u; s < p.num_streams; ++s) {
        streams[base + ulong(s) * ulong(p.dim) + ulong(d)] = v;
    }
}

// ============================================================================
// 2. Wide Residual Write + Read + RMSNorm (Fused)
// ============================================================================

struct NcWideParams {
    uint dim;
    uint num_streams;
    uint T;
    float eps;
    float max_forget;
    uint do_write;
    uint has_extra_upd;
    uint num_reads;    // 0, 1, or 2
};

kernel void nc_wide_write_read_rmsnorm(
    device float* streams             [[buffer(0)]],
    const device float* update        [[buffer(1)]],
    const device float* extra_upd     [[buffer(2)]],
    const device float* write_logit   [[buffer(3)]],
    const device float* ret_logit     [[buffer(4)]],
    const device float* read_logit1   [[buffer(5)]],
    const device float* norm_w1       [[buffer(6)]],
    device float* out1                [[buffer(7)]],
    const device float* read_logit2   [[buffer(8)]],
    const device float* norm_w2       [[buffer(9)]],
    device float* out2                [[buffer(10)]],
    constant NcWideParams& p          [[buffer(11)]],
    uint tgpig                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sgl                          [[thread_index_in_simdgroup]],
    uint sgid                         [[simdgroup_index_in_threadgroup]]
) {
    uint t = tgpig;
    if (t >= p.T) return;
    constexpr uint TG = 256u;
    threadgroup float smem1[8];
    threadgroup float smem2[8];

    float wf[8];
    float rf[8];
    float rd1[8];
    float rd2[8];
    for (uint s = 0u; s < p.num_streams; ++s) {
        if (p.do_write != 0u) {
            wf[s] = 2.0f * nc_sigmoid(write_logit[s]);
            rf[s] = 1.0f - p.max_forget * nc_sigmoid(-ret_logit[s]);
        }
        if (p.num_reads >= 1u) rd1[s] = nc_sigmoid(read_logit1[s]);
        if (p.num_reads >= 2u) rd2[s] = nc_sigmoid(read_logit2[s]);
    }

    ulong s_base = ulong(t) * ulong(p.num_streams) * ulong(p.dim);
    ulong v_base = ulong(t) * ulong(p.dim);

    float ss1 = 0.0f;
    float ss2 = 0.0f;
    for (uint d = tid; d < p.dim; d += TG) {
        float upd = 0.0f;
        if (p.do_write != 0u) {
            upd = update[v_base + d];
            if (p.has_extra_upd != 0u) upd += extra_upd[v_base + d];
        }
        float mix1 = 0.0f;
        float mix2 = 0.0f;
        for (uint s = 0u; s < p.num_streams; ++s) {
            ulong idx = s_base + ulong(s) * ulong(p.dim) + ulong(d);
            float sv = streams[idx];
            if (p.do_write != 0u) {
                sv = sv * rf[s] + upd * wf[s];
                streams[idx] = sv;
            }
            if (p.num_reads >= 1u) mix1 += rd1[s] * sv;
            if (p.num_reads >= 2u) mix2 += rd2[s] * sv;
        }
        if (p.num_reads >= 1u) {
            out1[v_base + d] = mix1;
            ss1 += mix1 * mix1;
        }
        if (p.num_reads >= 2u) {
            out2[v_base + d] = mix2;
            ss2 += mix2 * mix2;
        }
    }

    if (p.num_reads == 0u) return;

    ss1 = simd_sum(ss1);
    ss2 = simd_sum(ss2);
    if (sgl == 0u) {
        smem1[sgid] = ss1;
        smem2[sgid] = ss2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float v1 = (sgl < 8u) ? smem1[sgl] : 0.0f;
        float v2 = (sgl < 8u) ? smem2[sgl] : 0.0f;
        v1 = simd_sum(v1);
        v2 = simd_sum(v2);
        if (sgl == 0u) {
            smem1[0] = rsqrt(v1 / float(p.dim) + p.eps);
            smem2[0] = rsqrt(v2 / float(p.dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv1 = smem1[0];
    float inv2 = smem2[0];
    for (uint d = tid; d < p.dim; d += TG) {
        if (p.num_reads >= 1u) {
            out1[v_base + d] = out1[v_base + d] * inv1 * norm_w1[d];
        }
        if (p.num_reads >= 2u) {
            out2[v_base + d] = out2[v_base + d] * inv2 * norm_w2[d];
        }
    }
}

// ============================================================================
// 3. Standard LayerNorm (for DSA Indexer q_input_norm and k_norm)
// ============================================================================

struct NcLayerNormParams {
    uint dim;
    uint T;
    uint out_row_offset; // write into dst[(out_row_offset + t) * dim]
    uint out_f16;        // 0 = float, 1 = half
    float eps;
    uint _pad;
};

kernel void nc_layernorm(
    const device float* x      [[buffer(0)]],
    const device float* w      [[buffer(1)]],
    const device float* b      [[buffer(2)]],
    device uchar* out_raw      [[buffer(3)]],
    constant NcLayerNormParams& p [[buffer(4)]],
    uint tgpig                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sgl                   [[thread_index_in_simdgroup]],
    uint sgid                  [[simdgroup_index_in_threadgroup]]
) {
    uint t = tgpig;
    if (t >= p.T) return;
    constexpr uint TG = 128u;
    threadgroup float smem[4];

    const device float* xr = x + ulong(t) * ulong(p.dim);
    float sum = 0.0f;
    for (uint d = tid; d < p.dim; d += TG) sum += xr[d];
    sum = simd_sum(sum);
    if (sgl == 0u) smem[sgid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float v = (sgl < 4u) ? smem[sgl] : 0.0f;
        v = simd_sum(v);
        if (sgl == 0u) smem[0] = v / float(p.dim);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = smem[0];

    float var = 0.0f;
    for (uint d = tid; d < p.dim; d += TG) {
        float diff = xr[d] - mean;
        var += diff * diff;
    }
    var = simd_sum(var);
    if (sgl == 0u) smem[sgid] = var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float v = (sgl < 4u) ? smem[sgl] : 0.0f;
        v = simd_sum(v);
        if (sgl == 0u) smem[0] = rsqrt(v / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = smem[0];

    ulong out_row = ulong(p.out_row_offset + t) * ulong(p.dim);
    if (p.out_f16 != 0u) {
        device half* dst = (device half*)out_raw + out_row;
        for (uint d = tid; d < p.dim; d += TG) {
            dst[d] = half((xr[d] - mean) * inv * w[d] + b[d]);
        }
    } else {
        device float* dst = (device float*)out_raw + out_row;
        for (uint d = tid; d < p.dim; d += TG) {
            dst[d] = (xr[d] - mean) * inv * w[d] + b[d];
        }
    }
}

// ============================================================================
// 4. BF16 Matvec (Decode T=1) & General Batched BF16 GEMM (Prefill Fallback)
// ============================================================================

struct NcLinearParams {
    ulong w_off;
    uint rows;
    uint cols;
    uint T;
    uint out_stride;   // row stride of y (>= rows; allows writing into packed slice)
    uint out_col_off;  // column offset inside y row
    uint add_res;
    float clamp_relu2; // > 0.0f => apply clamped_relu2(val, clamp_relu2)
    uint _pad;
};

inline float4 bf16x4_to_f32(ushort4 u) {
    return as_type<float4>(uint4(u) << 16u);
}

// Alignment-safe, full 64-bit/128-bit coalesced 2-row BF16 dot product.
// Handles arbitrary 2-byte aligned safetensors offsets (off % 8 == 0, 2, 4, 6) at full DRAM bandwidth!
inline float2 nc_bf16_dot2(
    const device uchar* w_shard,
    ulong w_off,
    uint row0,
    bool has1,
    uint cols,
    const device float* x,
    uint sgl
) {
    ulong rb = ulong(cols) * 2ul;
    ulong off0 = w_off + ulong(row0) * rb;
    ulong off1 = has1 ? (off0 + rb) : off0;
    const device float4* x4 = (const device float4*)x;
    uint c4 = cols >> 2;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (((off0 | off1) & 15ul) == 0ul && (cols & 7u) == 0u) {
        // 128-bit aligned fast path (8 BF16s per load!)
        const device uint4* p0 = (const device uint4*)(w_shard + off0);
        const device uint4* p1 = (const device uint4*)(w_shard + off1);
        uint c8 = cols >> 3;
        for (uint i = sgl; i < c8; i += 32u) {
            float4 xa = x4[i * 2u];
            float4 xb = x4[i * 2u + 1u];
            uint4 v0 = p0[i];
            ushort4 u0a = as_type<ushort4>(v0.xy);
            ushort4 u0b = as_type<ushort4>(v0.zw);
            acc0 += dot(bf16x4_to_f32(u0a), xa) + dot(bf16x4_to_f32(u0b), xb);
            if (has1) {
                uint4 v1 = p1[i];
                ushort4 u1a = as_type<ushort4>(v1.xy);
                ushort4 u1b = as_type<ushort4>(v1.zw);
                acc1 += dot(bf16x4_to_f32(u1a), xa) + dot(bf16x4_to_f32(u1b), xb);
            }
        }
    } else if (((off0 | off1) & 7ul) == 0ul) {
        // 64-bit aligned fast path (4 BF16s per load)
        const device ushort4* p0 = (const device ushort4*)(w_shard + off0);
        const device ushort4* p1 = (const device ushort4*)(w_shard + off1);
        for (uint i = sgl; i < c4; i += 32u) {
            float4 xv = x4[i];
            acc0 += dot(bf16x4_to_f32(p0[i]), xv);
            if (has1) acc1 += dot(bf16x4_to_f32(p1[i]), xv);
        }
        uint tail = c4 << 2;
        const device ushort* w0s = (const device ushort*)(w_shard + off0);
        const device ushort* w1s = (const device ushort*)(w_shard + off1);
        for (uint c = tail + sgl; c < cols; c += 32u) {
            float xv = x[c];
            acc0 += bf16_to_f32(w0s[c]) * xv;
            if (has1) acc1 += bf16_to_f32(w1s[c]) * xv;
        }
    } else if ((off0 & 7ul) == (off1 & 7ul) && off0 >= 8ul && c4 >= 33u) {
        // 2-byte/4-byte/6-byte misaligned rows (same mod-8 offset):
        // Use 100% 8-byte aligned ushort4 loads + simd_shuffle_down with zero out-of-bounds reads!
        uint mis = uint((off0 & 7ul) >> 1); // 1, 2, or 3
        const device ushort4* p0 = (const device ushort4*)(w_shard + (off0 & ~7ul));
        const device ushort4* p1 = (const device ushort4*)(w_shard + (off1 & ~7ul));
        uint full_end = (c4 - 1u) & ~31u;
        for (uint base = 0u; base < full_end; base += 32u) {
            uint i = base + sgl;
            float4 xv = x4[i];
            ushort4 a0 = p0[i];
            ushort4 sh0 = simd_shuffle_down(a0, 1u);
            ushort4 b0 = (sgl == 31u) ? p0[i + 1u] : sh0;
            ushort4 u0 = (mis == 1u) ? ushort4(a0.y, a0.z, a0.w, b0.x)
                       : (mis == 2u) ? ushort4(a0.z, a0.w, b0.x, b0.y)
                                     : ushort4(a0.w, b0.x, b0.y, b0.z);
            acc0 += dot(bf16x4_to_f32(u0), xv);
            if (has1) {
                ushort4 a1 = p1[i];
                ushort4 sh1 = simd_shuffle_down(a1, 1u);
                ushort4 b1 = (sgl == 31u) ? p1[i + 1u] : sh1;
                ushort4 u1 = (mis == 1u) ? ushort4(a1.y, a1.z, a1.w, b1.x)
                           : (mis == 2u) ? ushort4(a1.z, a1.w, b1.x, b1.y)
                                         : ushort4(a1.w, b1.x, b1.y, b1.z);
                acc1 += dot(bf16x4_to_f32(u1), xv);
            }
        }
        const device ushort* w0s = (const device ushort*)(w_shard + off0);
        const device ushort* w1s = (const device ushort*)(w_shard + off1);
        for (uint c = (full_end << 2) + sgl; c < cols; c += 32u) {
            float xv = x[c];
            acc0 += bf16_to_f32(w0s[c]) * xv;
            if (has1) acc1 += bf16_to_f32(w1s[c]) * xv;
        }
    } else {
        // Generic fallback for tiny dims
        const device ushort* w0s = (const device ushort*)(w_shard + off0);
        const device ushort* w1s = (const device ushort*)(w_shard + off1);
        for (uint c = sgl; c < cols; c += 32u) {
            float xv = x[c];
            acc0 += bf16_to_f32(w0s[c]) * xv;
            if (has1) acc1 += bf16_to_f32(w1s[c]) * xv;
        }
    }
    return float2(simd_sum(acc0), has1 ? simd_sum(acc1) : 0.0f);
}

// Bandwidth-optimal decode matvec: 4 simdgroups (128 threads) = 8 rows/TG (2 rows/simdgroup).
kernel void nc_bf16_matvec(
    const device uchar* w_shard [[buffer(0)]],
    const device float* x       [[buffer(1)]],
    device float* y             [[buffer(2)]],
    constant NcLinearParams& p  [[buffer(3)]],
    uint tgpig                  [[threadgroup_position_in_grid]],
    uint sgl                    [[thread_index_in_simdgroup]],
    uint sgid                   [[simdgroup_index_in_threadgroup]]
) {
    uint row0 = tgpig * 8u + sgid * 2u;
    if (row0 >= p.rows) return;
    bool has1 = (row0 + 1u) < p.rows;

    float2 vals = nc_bf16_dot2(w_shard, p.w_off, row0, has1, p.cols, x, sgl);
    if (sgl == 0u) {
        float acc0 = vals.x;
        float acc1 = vals.y;
        if (p.clamp_relu2 > 0.0f) {
            acc0 = nc_clamped_relu2(acc0, p.clamp_relu2);
            if (has1) acc1 = nc_clamped_relu2(acc1, p.clamp_relu2);
        }
        ulong dst0 = ulong(p.out_col_off + row0);
        if (p.add_res != 0u) {
            y[dst0] += acc0;
            if (has1) y[dst0 + 1ul] += acc1;
        } else {
            y[dst0] = acc0;
            if (has1) y[dst0 + 1ul] = acc1;
        }
    }
}

struct NcMultiSlot {
    ulong w_off;
    uint w_shard;
    uint rows;
    uint row_base;    // cumulative multiple-of-8 offset in grid row space
    uint dst_buf;     // 0..3 -> y0..y3
    uint dst_col_off;
    uint _pad;
};

struct NcMultiMatvecParams {
    uint cols;
    uint n_slots;
    uint _pad0;
    uint _pad1;
    NcMultiSlot slots[6];
};

// Fused multi-projection decode matvec: executes up to 6 BF16 projections sharing input x
// in a single GPU dispatch (eliminating serial compute encoder barriers and tiny-grid underutilization).
kernel void nc_bf16_matvec_multi(
    const device uchar* s0            [[buffer(0)]],
    const device uchar* s1            [[buffer(1)]],
    const device uchar* s2            [[buffer(2)]],
    const device uchar* s3            [[buffer(3)]],
    const device float* x             [[buffer(4)]],
    device float* y0                  [[buffer(5)]],
    device float* y1                  [[buffer(6)]],
    device float* y2                  [[buffer(7)]],
    device float* y3                  [[buffer(8)]],
    constant NcMultiMatvecParams& p   [[buffer(9)]],
    uint tgpig                        [[threadgroup_position_in_grid]],
    uint sgl                          [[thread_index_in_simdgroup]],
    uint sgid                         [[simdgroup_index_in_threadgroup]]
) {
    uint g_row0 = tgpig * 8u + sgid * 2u;
    // Locate owning slot (all row_base values are multiples of 8).
    uint slot_idx = p.n_slots;
    for (uint s = 0u; s < p.n_slots; ++s) {
        uint rb = p.slots[s].row_base;
        uint padded = (p.slots[s].rows + 7u) & ~7u;
        if (g_row0 >= rb && g_row0 < rb + padded) {
            slot_idx = s;
            break;
        }
    }
    if (slot_idx >= p.n_slots) return;
    NcMultiSlot sl = p.slots[slot_idx];
    uint row0 = g_row0 - sl.row_base;
    if (row0 >= sl.rows) return;
    bool has1 = (row0 + 1u) < sl.rows;

    const device uchar* shard = (sl.w_shard == 0u) ? s0
                              : (sl.w_shard == 1u) ? s1
                              : (sl.w_shard == 2u) ? s2 : s3;
    float2 vals = nc_bf16_dot2(shard, sl.w_off, row0, has1, p.cols, x, sgl);
    if (sgl == 0u) {
        device float* dst = (sl.dst_buf == 0u) ? y0
                          : (sl.dst_buf == 1u) ? y1
                          : (sl.dst_buf == 2u) ? y2 : y3;
        ulong idx = ulong(sl.dst_col_off + row0);
        dst[idx] = vals.x;
        if (has1) dst[idx + 1ul] = vals.y;
    }
}

// Batched BF16 GEMM (handles arbitrary T >= 1, up to 4 tokens per threadgroup reuse of W).
// Grid: (ceil(rows / 4), ceil(T / 4), 1), TG: (128, 1, 1).
kernel void nc_bf16_gemm(
    const device uchar* w_shard [[buffer(0)]],
    const device float* x       [[buffer(1)]],
    device float* y             [[buffer(2)]],
    constant NcLinearParams& p  [[buffer(3)]],
    uint2 tgpig                 [[threadgroup_position_in_grid]],
    uint sgl                    [[thread_index_in_simdgroup]],
    uint sgid                   [[simdgroup_index_in_threadgroup]]
) {
    uint row = tgpig.x * 4u + sgid;
    uint t0 = tgpig.y * 4u;
    if (row >= p.rows || t0 >= p.T) return;
    uint nt = min(4u, p.T - t0);

    const device ushort* w_row = (const device ushort*)(w_shard + p.w_off) + ulong(row) * ulong(p.cols);
    const device float4* x0 = (const device float4*)(x + ulong(t0) * ulong(p.cols));
    const device float4* x1 = (nt > 1u) ? (const device float4*)(x + ulong(t0 + 1u) * ulong(p.cols)) : x0;
    const device float4* x2 = (nt > 2u) ? (const device float4*)(x + ulong(t0 + 2u) * ulong(p.cols)) : x0;
    const device float4* x3 = (nt > 3u) ? (const device float4*)(x + ulong(t0 + 3u) * ulong(p.cols)) : x0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint c4 = p.cols >> 2;
    for (uint i = sgl; i < c4; i += 32u) {
        uint c = i << 2;
        float4 wf = float4(
            bf16_to_f32(w_row[c]),
            bf16_to_f32(w_row[c + 1u]),
            bf16_to_f32(w_row[c + 2u]),
            bf16_to_f32(w_row[c + 3u])
        );
        a0 += dot(wf, x0[i]);
        if (nt > 1u) a1 += dot(wf, x1[i]);
        if (nt > 2u) a2 += dot(wf, x2[i]);
        if (nt > 3u) a3 += dot(wf, x3[i]);
    }
    uint tail = c4 << 2;
    for (uint c = tail + sgl; c < p.cols; c += 32u) {
        float wf = bf16_to_f32(w_row[c]);
        a0 += wf * x[ulong(t0) * ulong(p.cols) + c];
        if (nt > 1u) a1 += wf * x[ulong(t0 + 1u) * ulong(p.cols) + c];
        if (nt > 2u) a2 += wf * x[ulong(t0 + 2u) * ulong(p.cols) + c];
        if (nt > 3u) a3 += wf * x[ulong(t0 + 3u) * ulong(p.cols) + c];
    }
    a0 = simd_sum(a0);
    if (nt > 1u) a1 = simd_sum(a1);
    if (nt > 2u) a2 = simd_sum(a2);
    if (nt > 3u) a3 = simd_sum(a3);

    if (sgl == 0u) {
        float vals[4] = { a0, a1, a2, a3 };
        for (uint k = 0u; k < nt; ++k) {
            float v = vals[k];
            if (p.clamp_relu2 > 0.0f) v = nc_clamped_relu2(v, p.clamp_relu2);
            ulong dst = ulong(t0 + k) * ulong(p.out_stride) + ulong(p.out_col_off + row);
            if (p.add_res != 0u) y[dst] += v;
            else y[dst] = v;
        }
    }
}

// Convert F32 matrix [T, K] to F16 [T, K] for Metal 4 matmul2d prefill.
kernel void nc_f32_to_f16(
    const device float* src [[buffer(0)]],
    device half* dst        [[buffer(1)]],
    constant uint& n        [[buffer(2)]],
    uint gid                [[thread_position_in_grid]]
) {
    if (gid < n) dst[gid] = half(src[gid]);
}

// Elementwise clamped_relu2 in place (used after Metal 4 GEMM).
struct NcActParams {
    uint n;
    float clamp_scale;
};

kernel void nc_clamped_relu2_inplace(
    device float* x          [[buffer(0)]],
    constant NcActParams& p  [[buffer(1)]],
    uint gid                 [[thread_position_in_grid]]
) {
    if (gid < p.n) x[gid] = nc_clamped_relu2(x[gid], p.clamp_scale);
}

// ============================================================================
// 5. Gated DeltaProduct (GDP) Kernels: Conv1d+SiLU, Fused Rank-3 Recurrence,
//    and RMSNormGated(norm_before_gate = False)
// ============================================================================

struct NcGdpConvParams {
    uint conv_dim;
    uint kernel_size; // 4
    uint T;
    uint _pad;
};

kernel void nc_gdp_conv1d_silu(
    device float* qkv           [[buffer(0)]], // [T, conv_dim]
    device float* conv_state    [[buffer(1)]], // [conv_dim, kernel_size - 1]
    const device float* conv_w  [[buffer(2)]], // [conv_dim, kernel_size]
    constant NcGdpConvParams& p [[buffer(3)]],
    uint c                      [[thread_position_in_grid]]
) {
    if (c >= p.conv_dim) return;
    // kernel_size == 4 -> hist == 3
    ulong s_base = ulong(c) * 3ul;
    ulong w_base = ulong(c) * 4ul;
    float s0 = conv_state[s_base + 0ul];
    float s1 = conv_state[s_base + 1ul];
    float s2 = conv_state[s_base + 2ul];
    float w0 = conv_w[w_base + 0ul];
    float w1 = conv_w[w_base + 1ul];
    float w2 = conv_w[w_base + 2ul];
    float w3 = conv_w[w_base + 3ul];

    for (uint t = 0u; t < p.T; ++t) {
        ulong idx = ulong(t) * ulong(p.conv_dim) + ulong(c);
        float xv = qkv[idx];
        float acc = s0 * w0 + s1 * w1 + s2 * w2 + xv * w3;
        qkv[idx] = nc_silu(acc);
        s0 = s1;
        s1 = s2;
        s2 = xv;
    }
    conv_state[s_base + 0ul] = s0;
    conv_state[s_base + 1ul] = s1;
    conv_state[s_base + 2ul] = s2;
}

struct NcGdpStepParams {
    uint n_heads;
    uint dk;
    uint dv;
    uint num_householder; // 3
    uint q_dim;
    uint k_dim;
    uint conv_dim;
    uint T;
    uint v_tile_size;     // <= 16
    uint has_lower_bound;
    float lower_bound;
    float _pad;
};

// Zero-barrier single-simdgroup-per-4-rows GDP recurrence (dk <= 128).
// Grid: (n_heads, ceil(dv / 16), 1), TG: (128, 1, 1) = 4 simdgroups x 4 rows/sg = 16 rows/TG.
// Each lane holds 4 k-elements across 4 v-rows (16 floats in registers), zero threadgroup barriers!
kernel void nc_gdp_recurrence(
    const device float* qkv       [[buffer(0)]], // [T, conv_dim]
    const device float* decay     [[buffer(1)]], // [T, n_heads]
    const device float* beta_log  [[buffer(2)]], // [T, n_heads * num_householder]
    const device float* a_log     [[buffer(3)]], // [n_heads]
    const device float* dt_bias   [[buffer(4)]], // [n_heads]
    device float* ssm_state       [[buffer(5)]], // [n_heads, dv, dk]
    device float* gdp_o           [[buffer(6)]], // [T, n_heads, dv]
    constant NcGdpStepParams& p   [[buffer(7)]],
    uint2 tgpig                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sgl                      [[thread_index_in_simdgroup]],
    uint sgid                     [[simdgroup_index_in_threadgroup]]
) {
    (void)tid;
    uint h = tgpig.x;
    uint r_base = tgpig.y * p.v_tile_size + sgid * 4u;
    if (h >= p.n_heads || r_base >= p.dv) return;
    uint nv = min(4u, p.dv - r_base);

    uint k0 = sgl;
    uint k1 = sgl + 32u;
    uint k2 = sgl + 64u;
    uint k3 = sgl + 96u;
    bool v0 = k0 < p.dk;
    bool v1 = k1 < p.dk;
    bool v2 = k2 < p.dk;
    bool v3 = k3 < p.dk;

    float4 s_reg[4];
    ulong state_head_base = ulong(h) * ulong(p.dv) * ulong(p.dk);
    for (uint r = 0u; r < 4u; ++r) {
        if (r < nv) {
            ulong row_off = state_head_base + ulong(r_base + r) * ulong(p.dk);
            s_reg[r] = float4(
                v0 ? ssm_state[row_off + k0] : 0.0f,
                v1 ? ssm_state[row_off + k1] : 0.0f,
                v2 ? ssm_state[row_off + k2] : 0.0f,
                v3 ? ssm_state[row_off + k3] : 0.0f
            );
        } else {
            s_reg[r] = float4(0.0f);
        }
    }

    float a_exp = exp(a_log[h]);
    float dt_b = dt_bias[h];
    float q_scale = rsqrt(float(p.dk));
    uint nh = p.num_householder;

    for (uint t = 0u; t < p.T; ++t) {
        ulong qkv_base = ulong(t) * ulong(p.conv_dim);
        float log_d = -a_exp * nc_softplus(decay[ulong(t) * ulong(p.n_heads) + ulong(h)] + dt_b);
        if (p.has_lower_bound != 0u) log_d = max(log_d, p.lower_bound);
        float alpha = exp(log_d);

        for (uint r = 0u; r < nv; ++r) {
            s_reg[r] *= alpha;
        }

        for (uint u = 0u; u < nh; ++u) {
            ulong k_base = qkv_base + ulong(p.q_dim) + ulong((h * nh + u) * p.dk);
            float4 kv = float4(
                v0 ? qkv[k_base + k0] : 0.0f,
                v1 ? qkv[k_base + k1] : 0.0f,
                v2 ? qkv[k_base + k2] : 0.0f,
                v3 ? qkv[k_base + k3] : 0.0f
            );
            float inv_k = rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);
            float4 kn = kv * inv_k;

            float beta = nc_sigmoid(beta_log[(ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(nh) + ulong(u)]);
            ulong v_base = qkv_base + ulong(p.q_dim + p.k_dim) + ulong((h * nh + u) * p.dv + r_base);

            for (uint r = 0u; r < nv; ++r) {
                float pred = simd_sum(dot(s_reg[r], kn));
                float delta = (qkv[v_base + ulong(r)] - pred) * beta;
                s_reg[r] += delta * kn;
            }
        }

        ulong q_base = qkv_base + ulong(h * p.dk);
        float4 qv = float4(
            v0 ? qkv[q_base + k0] : 0.0f,
            v1 ? qkv[q_base + k1] : 0.0f,
            v2 ? qkv[q_base + k2] : 0.0f,
            v3 ? qkv[q_base + k3] : 0.0f
        );
        float inv_q = rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * q_scale;
        float4 qn = qv * inv_q;

        ulong out_base = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(p.dv) + ulong(r_base);
        for (uint r = 0u; r < nv; ++r) {
            float o = simd_sum(dot(s_reg[r], qn));
            if (sgl == 0u) gdp_o[out_base + ulong(r)] = o;
        }
    }

    for (uint r = 0u; r < nv; ++r) {
        ulong row_off = state_head_base + ulong(r_base + r) * ulong(p.dk);
        if (v0) ssm_state[row_off + k0] = s_reg[r].x;
        if (v1) ssm_state[row_off + k1] = s_reg[r].y;
        if (v2) ssm_state[row_off + k2] = s_reg[r].z;
        if (v3) ssm_state[row_off + k3] = s_reg[r].w;
    }
}

struct NcGdpNormParams {
    uint n_heads;
    uint dv;
    uint T;
    float eps;
};

// RMSNormGated(norm_before_gate = False, group_size = dv, activation = silu):
// out = RMSNorm(gdp_o * silu(gate)) * o_norm_w
// Grid: (n_heads, T, 1), TG: (64, 1, 1).
kernel void nc_gdp_o_norm_gated(
    device float* gdp_o           [[buffer(0)]],
    const device float* gate      [[buffer(1)]],
    const device float* o_norm_w  [[buffer(2)]],
    constant NcGdpNormParams& p   [[buffer(3)]],
    uint2 tgpig                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sgl                      [[thread_index_in_simdgroup]],
    uint sgid                     [[simdgroup_index_in_threadgroup]]
) {
    uint h = tgpig.x;
    uint t = tgpig.y;
    if (h >= p.n_heads || t >= p.T) return;
    threadgroup float smem[2];

    ulong base = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(p.dv);
    float z = 0.0f;
    if (tid < p.dv) {
        z = gdp_o[base + tid] * nc_silu(gate[base + tid]);
    }
    float ss = simd_sum(z * z);
    if (sgl == 0u) smem[sgid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float tot = simd_sum((sgl < 2u) ? smem[sgl] : 0.0f);
        if (sgl == 0u) smem[0] = rsqrt(tot / float(p.dv) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.dv) {
        gdp_o[base + tid] = z * smem[0] * o_norm_w[h * p.dv + tid];
    }
}

// ============================================================================
// 6. DSA Sparse NoPE MQA & Lightning Indexer Kernels
// ============================================================================

struct NcDsaKvWriteParams {
    uint head_dim;
    uint pos_start;
    uint T;
    uint _pad;
};

kernel void nc_dsa_kv_write(
    const device float* k_in        [[buffer(0)]],
    const device float* v_in        [[buffer(1)]],
    device half* k_cache            [[buffer(2)]],
    device half* v_cache            [[buffer(3)]],
    constant NcDsaKvWriteParams& p  [[buffer(4)]],
    uint2 gid                       [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.head_dim || t >= p.T) return;
    ulong src = ulong(t) * ulong(p.head_dim) + ulong(d);
    ulong dst = ulong(p.pos_start + t) * ulong(p.head_dim) + ulong(d);
    k_cache[dst] = half(k_in[src]);
    v_cache[dst] = half(v_in[src]);
}

struct NcIndexerScoreParams {
    uint dsa_n_heads;
    uint dsa_head_dim;
    uint pos_start;
    uint T;
    uint max_keys; // pos_start + T
    float w_scale; // dsa_head_dim^-0.5 * dsa_n_heads^-0.5
    uint _pad0;
    uint _pad1;
};

// Grid: (ceil(max_keys / 4), T, 1), TG: (128, 1, 1) -> 1 simdgroup per key j.
kernel void nc_dsa_indexer_scores(
    const device float* idx_q        [[buffer(0)]], // [T, dsa_n_heads, dsa_head_dim]
    const device float* idx_w        [[buffer(1)]], // [T, dsa_n_heads]
    const device half* idx_k_cache   [[buffer(2)]], // [max_seq, dsa_head_dim]
    device float* scores_out         [[buffer(3)]], // [T, max_keys]
    constant NcIndexerScoreParams& p [[buffer(4)]],
    uint2 tgpig                      [[threadgroup_position_in_grid]],
    uint sgl                         [[thread_index_in_simdgroup]],
    uint sgid                        [[simdgroup_index_in_threadgroup]]
) {
    uint j = tgpig.x * 4u + sgid;
    uint t = tgpig.y;
    if (j >= p.max_keys || t >= p.T) return;
    uint pos_t = p.pos_start + t;
    if (j > pos_t) {
        if (sgl == 0u) scores_out[ulong(t) * ulong(p.max_keys) + ulong(j)] = -INFINITY;
        return;
    }
    const device half* kj = idx_k_cache + ulong(j) * ulong(p.dsa_head_dim);
    float total = 0.0f;
    for (uint h = 0u; h < p.dsa_n_heads; ++h) {
        const device float* qh = idx_q + (ulong(t) * ulong(p.dsa_n_heads) + ulong(h)) * ulong(p.dsa_head_dim);
        float dot_v = 0.0f;
        for (uint d = sgl; d < p.dsa_head_dim; d += 32u) {
            dot_v += qh[d] * float(kj[d]);
        }
        dot_v = simd_sum(dot_v);
        if (sgl == 0u && dot_v > 0.0f) {
            total += (idx_w[ulong(t) * ulong(p.dsa_n_heads) + ulong(h)] * p.w_scale) * dot_v;
        }
    }
    if (sgl == 0u) {
        scores_out[ulong(t) * ulong(p.max_keys) + ulong(j)] = total;
    }
}

struct NcTopkParams {
    uint pos_start;
    uint T;
    uint max_keys;
    uint topk;
};

inline uint float_to_sortable_u32(float x) {
    uint bits = as_type<uint>(x);
    return ((bits & 0x80000000u) != 0u) ? ~bits : (bits ^ 0x80000000u);
}

// Exact 4-pass 8-bit radix top-k selector per token row (zero CPU sync!).
// Grid: (T, 1, 1), TG: (256, 1, 1).
kernel void nc_dsa_indexer_topk(
    const device float* scores   [[buffer(0)]], // [T, max_keys]
    device int* topk_indices     [[buffer(1)]], // [T, topk]
    constant NcTopkParams& p     [[buffer(2)]],
    uint tgpig                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint t = tgpig;
    if (t >= p.T) return;
    uint seq_len = p.pos_start + t + 1u;
    if (seq_len <= p.topk) return; // dense causal attention path used directly

    const device float* row = scores + ulong(t) * ulong(p.max_keys);
    device int* out_row = topk_indices + ulong(t) * ulong(p.topk);

    threadgroup atomic_uint hist[256];
    threadgroup atomic_uint out_cnt;
    threadgroup uint shared_prefix;
    threadgroup uint shared_mask;
    threadgroup uint shared_rem;

    if (tid == 0u) {
        atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed);
        shared_prefix = 0u;
        shared_mask = 0u;
        shared_rem = p.topk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 4u; ++pass) {
        uint shift = 24u - pass * 8u;
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint pref = shared_prefix;
        uint mask = shared_mask;
        for (uint j = tid; j < seq_len; j += 256u) {
            uint u = float_to_sortable_u32(row[j]);
            if ((u & mask) == pref) {
                uint bucket = (u >> shift) & 0xFFu;
                atomic_fetch_add_explicit(&hist[bucket], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Thread 0 finds cutoff bucket from 255 down to 0.
        threadgroup uint cutoff_bucket;
        if (tid == 0u) {
            uint rem = shared_rem;
            uint cut = 0u;
            for (int b = 255; b >= 0; --b) {
                uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (c >= rem) {
                    cut = uint(b);
                    break;
                }
                rem -= c;
            }
            cutoff_bucket = cut;
            shared_rem = rem;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint cut = cutoff_bucket;
        // Emit all indices strictly greater than cutoff bucket in this prefix.
        for (uint j = tid; j < seq_len; j += 256u) {
            uint u = float_to_sortable_u32(row[j]);
            if ((u & mask) == pref) {
                uint bucket = (u >> shift) & 0xFFu;
                if (bucket > cut) {
                    uint slot = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                    if (slot < p.topk) out_row[slot] = int(j);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            shared_prefix = pref | (cut << shift);
            shared_mask = mask | (0xFFu << shift);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Emit ties equal to exact threshold (smallest j first via deterministic single-pass scan).
    if (tid == 0u) {
        uint target = shared_prefix;
        uint cur = atomic_load_explicit(&out_cnt, memory_order_relaxed);
        for (uint j = 0u; j < seq_len && cur < p.topk; ++j) {
            if (float_to_sortable_u32(row[j]) == target) {
                out_row[cur++] = int(j);
            }
        }
    }
}

struct NcDsaAttnParams {
    uint n_heads;
    uint head_dim;
    uint pos_start;
    uint T;
    uint dsa_topk;
    float scale; // head_dim^-0.5
    uint _pad0;
    uint _pad1;
};

// Unified NoPE MQA attention (dense causal when pos_t < dsa_topk, sparse top-k otherwise).
// Grid: (n_heads, T, 1), TG: (256, 1, 1) where tid == d (supports head_dim <= 256!).
kernel void nc_dsa_mqa_attn(
    const device float* q          [[buffer(0)]], // [T, n_heads, head_dim]
    const device half* k_cache     [[buffer(1)]], // [max_seq, head_dim]
    const device half* v_cache     [[buffer(2)]], // [max_seq, head_dim]
    const device int* topk_indices [[buffer(3)]], // [T, dsa_topk]
    device float* out              [[buffer(4)]], // [T, n_heads, head_dim]
    constant NcDsaAttnParams& p    [[buffer(5)]],
    uint2 tgpig                    [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sgl                       [[thread_index_in_simdgroup]],
    uint sgid                      [[simdgroup_index_in_threadgroup]]
) {
    uint h = tgpig.x;
    uint t = tgpig.y;
    if (h >= p.n_heads || t >= p.T) return;
    bool d_valid = (tid < p.head_dim);

    threadgroup float smem[8];
    const device float* qh = q + (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim);
    float qv = d_valid ? qh[tid] : 0.0f;

    uint seq_len = p.pos_start + t + 1u;
    bool is_sparse = (seq_len > p.dsa_topk);
    uint n_iters = is_sparse ? p.dsa_topk : seq_len;
    const device int* idx_row = topk_indices + ulong(t) * ulong(p.dsa_topk);

    float max_s = -INFINITY;
    float sum_e = 0.0f;
    float acc = 0.0f;

    for (uint m = 0u; m < n_iters; ++m) {
        int j_signed = is_sparse ? idx_row[m] : int(m);
        if (j_signed < 0) continue;
        uint j = uint(j_signed);
        ulong kv_idx = ulong(j) * ulong(p.head_dim) + ulong(tid);
        float kv = d_valid ? float(k_cache[kv_idx]) : 0.0f;
        float vv = d_valid ? float(v_cache[kv_idx]) : 0.0f;

        float dot_part = simd_sum(qv * kv);
        if (sgl == 0u) smem[sgid] = dot_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0u) {
            float dsum = simd_sum((sgl < 8u) ? smem[sgl] : 0.0f);
            if (sgl == 0u) smem[0] = dsum * p.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s = smem[0];

        if (s > max_s) {
            float rescale = exp(max_s - s);
            sum_e = sum_e * rescale + 1.0f;
            acc = acc * rescale + vv;
            max_s = s;
        } else {
            float w = exp(s - max_s);
            sum_e += w;
            acc += w * vv;
        }
    }

    if (d_valid) {
        float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        out[(ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim) + ulong(tid)] = acc * inv;
    }
}

// Split-K Decode MQA Attention (T == 1) for high M5 Max occupancy on long contexts.
// Grid: (n_heads, n_splits, 1), TG: (256, 1, 1).
struct NcDsaSplitParams {
    uint n_heads;
    uint head_dim;
    uint seq_len;
    uint dsa_topk;
    uint n_splits;
    float scale;
    uint _pad0;
    uint _pad1;
};

kernel void nc_dsa_mqa_decode_split(
    const device float* q          [[buffer(0)]], // [n_heads, head_dim]
    const device half* k_cache     [[buffer(1)]], // [max_seq, head_dim]
    const device half* v_cache     [[buffer(2)]], // [max_seq, head_dim]
    const device int* topk_indices [[buffer(3)]], // [dsa_topk]
    device float* part_o           [[buffer(4)]], // [n_heads, n_splits, head_dim]
    device float* part_m           [[buffer(5)]], // [n_heads, n_splits]
    device float* part_l           [[buffer(6)]], // [n_heads, n_splits]
    constant NcDsaSplitParams& p   [[buffer(7)]],
    uint2 tgpig                    [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sgl                       [[thread_index_in_simdgroup]],
    uint sgid                      [[simdgroup_index_in_threadgroup]]
) {
    uint h = tgpig.x;
    uint sp = tgpig.y;
    if (h >= p.n_heads || sp >= p.n_splits) return;
    bool d_valid = (tid < p.head_dim);

    bool is_sparse = (p.seq_len > p.dsa_topk);
    uint total = is_sparse ? p.dsa_topk : p.seq_len;
    uint chunk = (total + p.n_splits - 1u) / p.n_splits;
    uint start = sp * chunk;
    uint end = min(start + chunk, total);

    threadgroup float smem[8];
    float qv = d_valid ? q[ulong(h) * ulong(p.head_dim) + ulong(tid)] : 0.0f;

    float max_s = -INFINITY;
    float sum_e = 0.0f;
    float acc = 0.0f;

    for (uint m = start; m < end; ++m) {
        int j_signed = is_sparse ? topk_indices[m] : int(m);
        if (j_signed < 0) continue;
        uint j = uint(j_signed);
        ulong kv_idx = ulong(j) * ulong(p.head_dim) + ulong(tid);
        float kv = d_valid ? float(k_cache[kv_idx]) : 0.0f;
        float vv = d_valid ? float(v_cache[kv_idx]) : 0.0f;

        float dot_part = simd_sum(qv * kv);
        if (sgl == 0u) smem[sgid] = dot_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0u) {
            float dsum = simd_sum((sgl < 8u) ? smem[sgl] : 0.0f);
            if (sgl == 0u) smem[0] = dsum * p.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s = smem[0];

        if (s > max_s) {
            float rescale = exp(max_s - s);
            sum_e = sum_e * rescale + 1.0f;
            acc = acc * rescale + vv;
            max_s = s;
        } else {
            float w = exp(s - max_s);
            sum_e += w;
            acc += w * vv;
        }
    }

    if (d_valid) {
        part_o[(ulong(h) * ulong(p.n_splits) + ulong(sp)) * ulong(p.head_dim) + ulong(tid)] = acc;
    }
    if (tid == 0u) {
        part_m[ulong(h) * ulong(p.n_splits) + ulong(sp)] = max_s;
        part_l[ulong(h) * ulong(p.n_splits) + ulong(sp)] = sum_e;
    }
}

// Grid: (n_heads, 1, 1), TG: (256, 1, 1).
kernel void nc_dsa_mqa_decode_merge(
    const device float* part_o   [[buffer(0)]],
    const device float* part_m   [[buffer(1)]],
    const device float* part_l   [[buffer(2)]],
    device float* out            [[buffer(3)]],
    constant NcDsaSplitParams& p [[buffer(4)]],
    uint tgpig                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint h = tgpig;
    if (h >= p.n_heads || tid >= p.head_dim) return;
    float g_max = -INFINITY;
    for (uint sp = 0u; sp < p.n_splits; ++sp) {
        g_max = max(g_max, part_m[ulong(h) * ulong(p.n_splits) + ulong(sp)]);
    }
    float sum_e = 0.0f;
    float acc = 0.0f;
    for (uint sp = 0u; sp < p.n_splits; ++sp) {
        float l = part_l[ulong(h) * ulong(p.n_splits) + ulong(sp)];
        if (l <= 0.0f) continue;
        float m = part_m[ulong(h) * ulong(p.n_splits) + ulong(sp)];
        float sc = exp(m - g_max);
        sum_e += l * sc;
        acc += part_o[(ulong(h) * ulong(p.n_splits) + ulong(sp)) * ulong(p.head_dim) + ulong(tid)] * sc;
    }
    out[ulong(h) * ulong(p.head_dim) + ulong(tid)] = (sum_e > 0.0f) ? (acc / sum_e) : 0.0f;
}

// ============================================================================
// 7. Shortcut Latent MoE Kernels (Router + Cross-Shard MXFP4 w1/w2 + RMSNorm)
// ============================================================================

struct NcRouterParams {
    uint num_experts;
    uint top_k;
    uint T;
    float routed_scale;
};

// Grid: (T, 1, 1), TG: (256, 1, 1). Parallel 256-thread exact top-k selection (2 experts/thread).
kernel void nc_moe_router_topk(
    const device float* logits        [[buffer(0)]], // [T, num_experts]
    const device float* router_biases [[buffer(1)]], // [num_experts]
    device uint* top_ids              [[buffer(2)]], // [T, top_k]
    device float* top_weights         [[buffer(3)]], // [T, top_k]
    constant NcRouterParams& p        [[buffer(4)]],
    uint tgpig                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sgl                          [[thread_index_in_simdgroup]],
    uint sgid                         [[simdgroup_index_in_threadgroup]]
) {
    uint t = tgpig;
    if (t >= p.T) return;
    threadgroup float scores[512];
    threadgroup float keys[512];
    threadgroup float sg_val[8];
    threadgroup uint  sg_idx[8];
    threadgroup float sel_scores[32];

    const device float* lrow = logits + ulong(t) * ulong(p.num_experts);
    for (uint e = tid; e < p.num_experts; e += 256u) {
        float sc = nc_sigmoid(lrow[e]);
        scores[e] = sc;
        keys[e] = sc + router_biases[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 0u; s < p.top_k; ++s) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        for (uint e = tid; e < p.num_experts; e += 256u) {
            float k = keys[e];
            if (k > bv || (k == bv && e < bi)) {
                bv = k;
                bi = e;
            }
        }
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(bv, off);
            uint oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (sgl == 0u) {
            sg_val[sgid] = bv;
            sg_idx[sgid] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0u) {
            float v = (sgl < 8u) ? sg_val[sgl] : -INFINITY;
            uint idx = (sgl < 8u) ? sg_idx[sgl] : 0xFFFFFFFFu;
            for (uint off = 4u; off > 0u; off >>= 1u) {
                float ov = simd_shuffle_down(v, off);
                uint oi = simd_shuffle_down(idx, off);
                if (ov > v || (ov == v && oi < idx)) {
                    v = ov;
                    idx = oi;
                }
            }
            if (sgl == 0u) {
                top_ids[ulong(t) * ulong(p.top_k) + ulong(s)] = idx;
                sel_scores[s] = scores[idx];
                keys[idx] = -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float sum_sc = 0.0f;
        for (uint s = 0u; s < p.top_k; ++s) sum_sc += sel_scores[s];
        float inv = (sum_sc > 0.0f) ? (p.routed_scale / sum_sc) : 0.0f;
        for (uint s = 0u; s < p.top_k; ++s) {
            top_weights[ulong(t) * ulong(p.top_k) + ulong(s)] = sel_scores[s] * inv;
        }
    }
}

// 48-byte aligned GPU descriptor for one MXFP4 routed expert (zero weight duplication!).
struct NcMxfp4ExpertDesc {
    ulong w1_off;
    ulong s1_off;
    ulong w2_off;
    ulong s2_off;
    uint w1_shard;
    uint s1_shard;
    uint w2_shard;
    uint s2_shard;
};

struct NcMoeMxfp4Params {
    uint rows;        // exp_hidden (w1) or exp_latent (w2)
    uint cols;        // exp_latent (w1) or exp_hidden (w2)
    uint top_k;
    uint T;
    uint is_w2;       // 0 = w1 + clamped_relu2, 1 = w2
    float clamp_scale;
    uint _pad0;
    uint _pad1;
};

// Branchless, zero-LUT pure-ALU vectorized E2M1 decode (4 nibbles -> float4).
inline float4 e2m1x4_to_f32(uint4 q) {
    uint4 mag = q & 7u;
    uint4 sgn = (q & 8u) << 28u;
    uint4 norm = (mag << 22u) + 0x3F000000u;
    uint4 sub  = select(uint4(0u), uint4(0x3F000000u), mag == 1u);
    return as_type<float4>(select(norm, sub, mag < 2u) | sgn);
}

inline float nc_mxfp4_blk_dot(const device uchar* w_ptr, uchar sc_u8, float4 x0, float4 x1) {
    uint wp;
    if (((ulong)w_ptr & 3ul) == 0ul) {
        wp = *(const device uint*)w_ptr;
    } else {
        const device ushort* w16 = (const device ushort*)w_ptr;
        wp = uint(w16[0]) | (uint(w16[1]) << 16u);
    }
    uint4 q0 = uint4(wp & 0xFu, (wp >> 4) & 0xFu, (wp >> 8) & 0xFu, (wp >> 12) & 0xFu);
    uint4 q1 = uint4((wp >> 16) & 0xFu, (wp >> 20) & 0xFu, (wp >> 24) & 0xFu, wp >> 28);
    return (dot(e2m1x4_to_f32(q0), x0) + dot(e2m1x4_to_f32(q1), x1)) * e8m0_to_f32(sc_u8);
}

// Cross-shard MXFP4 (E2M1 + UE8M0) expert GEMV: 8 rows/TG (2 rows/simdgroup),
// 4 lanes per 32-elem block, zero-LUT ALU E2M1 decode + 2x x0/x1 register reuse!
// Grid: (ceil(rows / 8), top_k, T), TG: (128, 1, 1).
kernel void nc_mxfp4_moe_proj(
    const device uchar* s0                    [[buffer(0)]],
    const device uchar* s1                    [[buffer(1)]],
    const device uchar* s2                    [[buffer(2)]],
    const device uchar* s3                    [[buffer(3)]],
    const device NcMxfp4ExpertDesc* descs     [[buffer(4)]],
    const device uint* top_ids                [[buffer(5)]],
    const device float* x_in                  [[buffer(6)]],
    device float* y_out                       [[buffer(7)]],
    constant NcMoeMxfp4Params& p              [[buffer(8)]],
    uint3 tgpig                               [[threadgroup_position_in_grid]],
    uint sgl                                  [[thread_index_in_simdgroup]],
    uint sgid                                 [[simdgroup_index_in_threadgroup]]
) {
    uint row0 = tgpig.x * 8u + sgid * 2u;
    uint slot = tgpig.y;
    uint t = tgpig.z;
    if (row0 >= p.rows || slot >= p.top_k || t >= p.T) return;
    bool has1 = (row0 + 1u) < p.rows;

    uint e = top_ids[ulong(t) * ulong(p.top_k) + ulong(slot)];
    NcMxfp4ExpertDesc desc = descs[e];
    const device uchar* w_ptr = (p.is_w2 == 0u)
        ? (select_shard(desc.w1_shard, s0, s1, s2, s3) + desc.w1_off)
        : (select_shard(desc.w2_shard, s0, s1, s2, s3) + desc.w2_off);
    const device uchar* s_ptr = (p.is_w2 == 0u)
        ? (select_shard(desc.s1_shard, s0, s1, s2, s3) + desc.s1_off)
        : (select_shard(desc.s2_shard, s0, s1, s2, s3) + desc.s2_off);

    uint num_blocks = p.cols >> 5;   // cols / 32
    uint packed_cols = p.cols >> 1;  // cols / 2
    const device uchar* w_r0 = w_ptr + ulong(row0) * ulong(packed_cols);
    const device uchar* w_r1 = has1 ? (w_r0 + ulong(packed_cols)) : w_r0;
    const device uchar* s_r0 = s_ptr + ulong(row0) * ulong(num_blocks);
    const device uchar* s_r1 = has1 ? (s_r0 + ulong(num_blocks)) : s_r0;

    // For w1: x_in is [T, exp_latent]. For w2: x_in is [T, top_k, exp_hidden].
    const device float* xr = (p.is_w2 == 0u)
        ? (x_in + ulong(t) * ulong(p.cols))
        : (x_in + (ulong(t) * ulong(p.top_k) + ulong(slot)) * ulong(p.cols));

    // 4 lanes per 32-element block => 8 blocks (256 elements) per warp step!
    uint lane_in_blk = sgl & 3u;
    uint blk_off = sgl >> 2; // 0..7
    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint b0 = 0u; b0 < num_blocks; b0 += 8u) {
        uint blk = b0 + blk_off;
        if (blk < num_blocks) {
            const device float4* xp = (const device float4*)(xr + ulong(blk) * 32ul + ulong(lane_in_blk) * 8ul);
            float4 x0 = xp[0];
            float4 x1 = xp[1];
            ulong w_off = ulong(blk) * 16ul + ulong(lane_in_blk) * 4ul;

            acc0 += nc_mxfp4_blk_dot(w_r0 + w_off, s_r0[blk], x0, x1);
            if (has1) acc1 += nc_mxfp4_blk_dot(w_r1 + w_off, s_r1[blk], x0, x1);
        }
    }

    acc0 = simd_sum(acc0);
    if (has1) acc1 = simd_sum(acc1);
    if (sgl == 0u) {
        if (p.is_w2 == 0u) {
            acc0 = nc_clamped_relu2(acc0, p.clamp_scale);
            if (has1) acc1 = nc_clamped_relu2(acc1, p.clamp_scale);
        }
        ulong base_dst = (ulong(t) * ulong(p.top_k) + ulong(slot)) * ulong(p.rows) + ulong(row0);
        y_out[base_dst] = acc0;
        if (has1) y_out[base_dst + 1ul] = acc1;
    }
}

struct NcMoeReduceParams {
    uint latent_dim;
    uint top_k;
    uint T;
    float eps;
};

// Weighted sum over top_k experts + RMSNorm(routed_expert_norm_w).
// Grid: (T, 1, 1), TG: (256, 1, 1).
kernel void nc_moe_reduce_rmsnorm(
    const device float* exp_out       [[buffer(0)]], // [T, top_k, latent_dim]
    const device float* top_weights   [[buffer(1)]], // [T, top_k]
    const device float* norm_w        [[buffer(2)]], // [latent_dim]
    device float* routed_latent       [[buffer(3)]], // [T, latent_dim]
    constant NcMoeReduceParams& p     [[buffer(4)]],
    uint tgpig                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sgl                          [[thread_index_in_simdgroup]],
    uint sgid                         [[simdgroup_index_in_threadgroup]]
) {
    uint t = tgpig;
    if (t >= p.T) return;
    constexpr uint TG = 256u;
    threadgroup float smem[8];

    float ss = 0.0f;
    for (uint d = tid; d < p.latent_dim; d += TG) {
        float acc = 0.0f;
        for (uint s = 0u; s < p.top_k; ++s) {
            float w = top_weights[ulong(t) * ulong(p.top_k) + ulong(s)];
            acc += w * exp_out[(ulong(t) * ulong(p.top_k) + ulong(s)) * ulong(p.latent_dim) + ulong(d)];
        }
        routed_latent[ulong(t) * ulong(p.latent_dim) + ulong(d)] = acc;
        ss += acc * acc;
    }
    ss = simd_sum(ss);
    if (sgl == 0u) smem[sgid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float tot = simd_sum((sgl < 8u) ? smem[sgl] : 0.0f);
        if (sgl == 0u) smem[0] = rsqrt(tot / float(p.latent_dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = smem[0];
    for (uint d = tid; d < p.latent_dim; d += TG) {
        routed_latent[ulong(t) * ulong(p.latent_dim) + ulong(d)] *= inv * norm_w[d];
    }
}

// ============================================================================
// 8. On-GPU Greedy Argmax & Stochastic Sampling (Zero-Bubble Pipelining!)
// ============================================================================

struct NcArgmaxParams {
    uint n;
    uint out_slot;
};

kernel void nc_argmax_stage1(
    const device float* logits  [[buffer(0)]],
    device float* blk_vals      [[buffer(1)]],
    device uint* blk_ids        [[buffer(2)]],
    constant NcArgmaxParams& p  [[buffer(3)]],
    uint tgpig                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sgl                    [[thread_index_in_simdgroup]],
    uint sgid                   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint TG = 256u;
    uint base = tgpig * 1024u;
    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint k = 0u; k < 4u; ++k) {
        uint idx = base + k * TG + tid;
        if (idx < p.n) {
            float v = logits[idx];
            if (v > best_v || (v == best_v && idx < best_i)) {
                best_v = v;
                best_i = idx;
            }
        }
    }
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_down(best_v, off);
        uint oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    threadgroup float sv[8];
    threadgroup uint si[8];
    if (sgl == 0u) {
        sv[sgid] = best_v;
        si[sgid] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        best_v = (sgl < 8u) ? sv[sgl] : -INFINITY;
        best_i = (sgl < 8u) ? si[sgl] : 0xFFFFFFFFu;
        for (uint off = 4u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(best_v, off);
            uint oi = simd_shuffle_down(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (sgl == 0u) {
            blk_vals[tgpig] = best_v;
            blk_ids[tgpig] = best_i;
        }
    }
}

kernel void nc_argmax_stage2(
    const device float* blk_vals [[buffer(0)]],
    const device uint* blk_ids   [[buffer(1)]],
    device uint* out_toks        [[buffer(2)]],
    constant NcArgmaxParams& p   [[buffer(3)]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sgl                     [[thread_index_in_simdgroup]],
    uint sgid                    [[simdgroup_index_in_threadgroup]]
) {
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    for (uint i = tid; i < p.n; i += 256u) {
        float v = blk_vals[i];
        uint id = blk_ids[i];
        if (v > best_v || (v == best_v && id < best_i)) {
            best_v = v;
            best_i = id;
        }
    }
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_down(best_v, off);
        uint oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    threadgroup float sv[8];
    threadgroup uint si[8];
    if (sgl == 0u) {
        sv[sgid] = best_v;
        si[sgid] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        best_v = (sgl < 8u) ? sv[sgl] : -INFINITY;
        best_i = (sgl < 8u) ? si[sgl] : 0xFFFFFFFFu;
        for (uint off = 4u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(best_v, off);
            uint oi = simd_shuffle_down(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (sgl == 0u) {
            out_toks[p.out_slot & 3u] = best_i;
        }
    }
}

struct NcGpuSampleParams {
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

// Apply repeat penalty in-place over recent ring buffer before sampling.
kernel void nc_apply_repeat_penalty(
    device float* logits         [[buffer(0)]],
    const device uint* ring      [[buffer(1)]], // ring[0] = count, ring[1..=count] = recent ids
    constant NcGpuSampleParams& p [[buffer(2)]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    if (p.repeat_penalty <= 1.0f || p.repeat_last_n == 0u) return;
    uint cnt = min(ring[0], p.repeat_last_n);
    if (tid == 0u) {
        for (uint i = 0u; i < cnt; ++i) {
            uint id = ring[1u + i];
            if (id < p.vocab_size) {
                bool dup = false;
                for (uint j = 0u; j < i; ++j) {
                    if (ring[1u + j] == id) { dup = true; break; }
                }
                if (!dup) {
                    float v = logits[id];
                    logits[id] = (v > 0.0f) ? (v / p.repeat_penalty) : (v * p.repeat_penalty);
                }
            }
        }
    }
}

// Fast GPU top-k/min-p/top-p stochastic sampling via Gumbel/multinomial over block top-4 candidates.
// Stage 1: each block of 1024 tokens emits top-2 (val, id) pairs -> 256*2 = 512 candidates for 262K vocab!
kernel void nc_sample_stage1(
    const device float* logits    [[buffer(0)]],
    device float* cand_vals       [[buffer(1)]],
    device uint* cand_ids         [[buffer(2)]],
    constant NcGpuSampleParams& p [[buffer(3)]],
    uint tgpig                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sgl                      [[thread_index_in_simdgroup]],
    uint sgid                     [[simdgroup_index_in_threadgroup]]
) {
    uint base = tgpig * 1024u;
    float v0 = -INFINITY, v1 = -INFINITY;
    uint i0 = 0xFFFFFFFFu, i1 = 0xFFFFFFFFu;
    for (uint k = 0u; k < 4u; ++k) {
        uint idx = base + k * 256u + tid;
        if (idx < p.vocab_size) {
            float v = logits[idx];
            if (v > v0) {
                v1 = v0; i1 = i0;
                v0 = v;  i0 = idx;
            } else if (v > v1) {
                v1 = v;  i1 = idx;
            }
        }
    }
    threadgroup float sv[256 * 2];
    threadgroup uint si[256 * 2];
    sv[tid * 2u] = v0; si[tid * 2u] = i0;
    sv[tid * 2u + 1u] = v1; si[tid * 2u + 1u] = i1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Emit top-4 per 1024-token block (only 1024 candidates total for 262K vocab!).
    if (tid == 0u) {
        for (uint r = 0u; r < 4u; ++r) {
            float bv = -INFINITY;
            uint bi = 0xFFFFFFFFu;
            uint bpos = 0u;
            for (uint j = 0u; j < 512u; ++j) {
                if (sv[j] > bv) {
                    bv = sv[j];
                    bi = si[j];
                    bpos = j;
                }
            }
            cand_vals[tgpig * 4u + r] = bv;
            cand_ids[tgpig * 4u + r] = bi;
            sv[bpos] = -INFINITY;
        }
    }
    (void)sgl; (void)sgid;
}

kernel void nc_sample_stage2(
    const device float* cand_vals [[buffer(0)]],
    const device uint* cand_ids   [[buffer(1)]],
    device uint* out_toks         [[buffer(2)]],
    device uint* ring             [[buffer(3)]],
    constant NcGpuSampleParams& p [[buffer(4)]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    if (tid != 0u) return;
    uint nc = p.n_blocks * 4u;
    uint k_cap = (p.top_k > 0u) ? min(p.top_k, 128u) : 128u;
    k_cap = min(k_cap, nc);

    // Select top k_cap candidates on-device.
    float top_v[128];
    uint top_i[128];
    bool used[1024];
    uint scan_n = min(nc, 1024u);
    for (uint j = 0u; j < scan_n; ++j) used[j] = false;

    for (uint r = 0u; r < k_cap; ++r) {
        float bv = -INFINITY;
        uint bi = 0u;
        uint bp = 0u;
        for (uint j = 0u; j < scan_n; ++j) {
            if (!used[j]) {
                float v = cand_vals[j];
                if (v > bv) {
                    bv = v;
                    bi = cand_ids[j];
                    bp = j;
                }
            }
        }
        used[bp] = true;
        top_v[r] = bv;
        top_i[r] = bi;
    }

    uint picked = top_i[0];
    if (p.temperature > 1e-5f && k_cap > 1u) {
        float inv_t = 1.0f / p.temperature;
        float max_l = top_v[0];
        float probs[128];
        float sum_p = 0.0f;
        float p0 = 1.0f;
        float min_thresh = (p.min_p > 0.0f) ? (p.min_p * p0) : 0.0f;
        uint kept = 0u;
        for (uint r = 0u; r < k_cap; ++r) {
            float pr = exp((top_v[r] - max_l) * inv_t);
            if (r > 0u && pr < min_thresh) break;
            probs[r] = pr;
            sum_p += pr;
            kept = r + 1u;
        }
        // Apply top_p nucleus cutoff.
        if (p.top_p > 0.0f && p.top_p < 1.0f && kept > 1u) {
            float cum = 0.0f;
            float target_p = p.top_p * sum_p;
            uint nuc = 0u;
            for (uint r = 0u; r < kept; ++r) {
                cum += probs[r];
                nuc = r + 1u;
                if (cum >= target_p) break;
            }
            kept = nuc;
            sum_p = cum;
        }
        // SplitMix64 uniform [0, 1) from rng_lo/rng_hi.
        ulong z = (ulong(p.rng_hi) << 32) | ulong(p.rng_lo);
        z += 0x9E3779B97F4A7C15ul;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
        z = z ^ (z >> 31);
        float u = float(z >> 40) * (1.0f / 16777216.0f);
        float target = u * sum_p;
        float cum = 0.0f;
        picked = top_i[kept - 1u];
        for (uint r = 0u; r < kept; ++r) {
            cum += probs[r];
            if (cum >= target) {
                picked = top_i[r];
                break;
            }
        }
    }

    out_toks[p.out_slot & 3u] = picked;
    // Append picked token to ring buffer (capacity 256).
    uint cnt = ring[0];
    if (cnt < 256u) {
        ring[1u + cnt] = picked;
        ring[0] = cnt + 1u;
    } else {
        for (uint j = 0u; j < 255u; ++j) ring[1u + j] = ring[2u + j];
        ring[256u] = picked;
    }
}
