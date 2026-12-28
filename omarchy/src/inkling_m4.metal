#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

struct block_q8_0 {
    half d;
    int8_t qs[32];
};

struct Q8MmParams {
    ulong w_off;
    uint T;
    uint N;
    uint K;
};

struct F32MmMultiParams {
    ulong w_off[3];
    uint T;
    uint N;
    uint K;
    uint x_stride;
    uint y_stride;
};

struct LoopApplyParams {
    ulong gain_off[3];
    ulong forget_off[3];
    uint n_embd;
    uint rank;
    uint T;
    uint msg_base_idx;
};

struct MoeTileDesc {
    uint exp_id;
    uint base_idx;
    uint count;
    uint _pad;
};

struct MoeMmParams {
    ulong w_off;
    ulong scale_off;
    uint N;
    uint K;
    uint k_used;
    uint mode;
};

struct MoeGuSituParams {
    ulong w_off;
    ulong scale_off;
    uint n_ff;
    uint K;
    uint k_used;
    float beta;
    float inv_beta;
    float lb;
    float inv_lb;
    uint _pad;
};

struct DenseSeg {
    ulong w_off;
    uint row_start;
    uint row_end;
    uint inp_idx;
    uint out_idx;
};

struct FusedDenseMmParams {
    DenseSeg segs[8];
    uint n_segs;
    uint T;
    uint K;
    uint total_tiles_n;
};

struct AttnParams {
    ulong rel_bias_off;
    ulong kv_slot_off;
    uint kv_cap;
    uint pos_start;
    uint n_head;
    uint n_head_kv;
    uint head_dim;
    uint n_rel;
    uint rel_extent;
    uint n_swa;
    uint is_swa;
    float inv_sqrt_hd;
    uint T;
    uint _pad;
};

inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline void deq16_q8_to_tg(
    const device uchar* row_ptr,
    uint lk,
    uint wq,
    threadgroup half4* d0
) {
    const device block_q8_0* blk = (const device block_q8_0*)(row_ptr + ulong(lk >> 5) * 34ul);
    half d = blk->d;
    const device packed_char4* qp = (const device packed_char4*)(blk->qs + wq);
    d0[0] = half4(qp[0]) * d; d0[1] = half4(qp[1]) * d;
    d0[2] = half4(qp[2]) * d; d0[3] = half4(qp[3]) * d;
}

inline void deq32_q8_to_tg(
    const device uchar* row_ptr,
    uint lk,
    threadgroup half4* d0
) {
    const device block_q8_0* blk = (const device block_q8_0*)(row_ptr + ulong(lk >> 5) * 34ul);
    half d = blk->d;
    const device packed_char4* qp = (const device packed_char4*)(blk->qs);
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) d0[i] = half4(qp[i]) * d;
}

// ============================================================================
// 1. Double-Buffered NK=64 Direct-Half Dense Q8_0 GEMM on Metal 4
//    - q8_0_mm_dh64_k64_2sg (NRB=64,  NSG=2, 8 KB DB, deq32, 1 barrier/64K) for T < 128
//    - q8_0_mm_dh128_k64    (NRB=128, NSG=4, 8 KB DB, deq16, 2x weight reuse) for T >= 128
// Grid: (ceil(T / NRB), ceil(N / 32), 1), TG: (32, NSG, 1)
// ============================================================================
template<int NRB, int NSG>
kernel void q8_0_mm_dh_k64_db(
    const device uchar* weights [[buffer(0)]],
    device half* X_half         [[buffer(1)]],
    device float* Y             [[buffer(2)]],
    constant Q8MmParams& p      [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]]
) {
    constexpr int NRA = 32;
    constexpr int NK  = 64;

    const int ra = int(tgpig.y) * NRA;
    const int rb = int(tgpig.x) * NRB;
    if (ra >= int(p.N) || rb >= int(p.T)) return;

    const int K = int(p.K);
    const int M = int(p.N);
    const int N = int(p.T);
    const int tileM = min(NRA, M - ra);
    const int tileN = min(NRB, N - rb);
    const ulong row_bytes = ulong(p.K / 32u) * 34ul;

    threadgroup half sa[2][NRA * NK]; // 8192 B double-buffered -> 1 barrier/64K!
    auto tA0 = tensor(sa[0], dextents<int32_t, 2>(NK, NRA), array<int, 2>({1, NK}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, NK, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<NSG>> mm;
    device half* x_base = X_half + ulong(rb) * ulong(K);
    auto tB0 = tensor(x_base, dextents<int32_t, 2>(K, tileN), array<int, 2>({1, K}));
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB0), decltype(tA0), float>();
    for (short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    uint rl = (NSG == 2) ? (tid >> 1) : (tid >> 2);
    uint lane = (NSG == 2) ? (tid & 1u) : (tid & 3u);
    bool w_ok = (ra + int(rl) < M);
    const device uchar* w_ptr = weights + p.w_off + ulong(min(ra + int(rl), M - 1)) * row_bytes;

    uint buf = 0u;
    for (int loop_k = 0; loop_k < K; loop_k += NK) {
        threadgroup half* dst_sa = sa[buf];
        if (NSG == 2) {
            uint lk = uint(loop_k) + lane * 32u;
            threadgroup half4* d0 = (threadgroup half4*)(dst_sa + rl * NK + lane * 32u);
            if (w_ok && int(lk) < K) {
                deq32_q8_to_tg(w_ptr, lk, d0);
            } else {
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) d0[i] = 0.0h;
            }
        } else {
            uint k_off = (lane >> 1) * 32u;
            uint wq = (lane & 1u) * 16u;
            uint lk = uint(loop_k) + k_off;
            threadgroup half4* d0 = (threadgroup half4*)(dst_sa + rl * NK + k_off + wq);
            if (w_ok && int(lk) < K) {
                deq16_q8_to_tg(w_ptr, lk, wq, d0);
            } else {
                d0[0] = 0.0h; d0[1] = 0.0h; d0[2] = 0.0h; d0[3] = 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = tensor(dst_sa, dextents<int32_t, 2>(NK, NRA), array<int, 2>({1, NK}));
        auto tB = tensor(x_base + loop_k, dextents<int32_t, 2>(min(NK, K - loop_k), tileN), array<int, 2>({1, K}));
        mm.run(tB, tA, cT);
        buf ^= 1u;
    }

    device float* dstTile = Y + ulong(rb) * ulong(M) + ulong(ra);
    auto tD = tensor(dstTile, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, M}));
    cT.store(tD);
}

template [[host_name("q8_0_mm_dh64_k64_2sg")]]
kernel void q8_0_mm_dh_k64_db<64, 2>(
    const device uchar*, device half*, device float*, constant Q8MmParams&, uint2, uint
);

template [[host_name("q8_0_mm_dh128_k64")]]
kernel void q8_0_mm_dh_k64_db<128, 4>(
    const device uchar*, device half*, device float*, constant Q8MmParams&, uint2, uint
);

// ============================================================================
// 1b. Double-Buffered NK=64 Fused Dense Attention Q8_0 GEMM on Metal 4 (ALL 6-8 projs)
// Grid: (ceil(T / NRB), total_tiles_n32, 1), TG: (32, NSG, 1)
// ============================================================================
template<int NRB, int NSG>
kernel void fused_dense_dh_k64_db(
    const device uchar* weights   [[buffer(0)]],
    device half* in_qkv_h         [[buffer(1)]],
    device float* o0              [[buffer(2)]],
    device float* o1              [[buffer(3)]],
    device float* o2              [[buffer(4)]],
    device float* o3              [[buffer(5)]],
    device float* o4              [[buffer(6)]],
    device float* o5              [[buffer(7)]],
    device float* o6              [[buffer(8)]],
    device float* o7              [[buffer(9)]],
    constant FusedDenseMmParams& p [[buffer(10)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]]
) {
    constexpr int NRA = 32;
    constexpr int NK  = 64;

    const int rb = int(tgpig.x) * NRB;
    if (rb >= int(p.T)) return;

    uint tn = tgpig.y;
    uint acc_t = 0u;
    uint seg_i = 0u;
    uint local_t = 0u;
    for (uint s = 0u; s < p.n_segs; ++s) {
        uint rows = p.segs[s].row_end - p.segs[s].row_start;
        uint nt = (rows + 31u) >> 5;
        if (tn < acc_t + nt) {
            seg_i = s;
            local_t = tn - acc_t;
            break;
        }
        acc_t += nt;
    }
    DenseSeg seg = p.segs[seg_i];
    const int M = int(seg.row_end - seg.row_start);
    const int ra = int(local_t) * NRA;
    if (ra >= M) return;

    const int K = int(p.K);
    const int N = int(p.T);
    const int tileM = min(NRA, M - ra);
    const int tileN = min(NRB, N - rb);
    const ulong row_bytes = ulong(p.K / 32u) * 34ul;

    threadgroup half sa[2][NRA * NK]; // 8192 B double-buffered -> 1 barrier/64K!
    auto tA0 = tensor(sa[0], dextents<int32_t, 2>(NK, NRA), array<int, 2>({1, NK}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, NK, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<NSG>> mm;
    device half* x_base = in_qkv_h + ulong(seg.inp_idx) * ulong(N) * ulong(K) + ulong(rb) * ulong(K);
    auto tB0 = tensor(x_base, dextents<int32_t, 2>(K, tileN), array<int, 2>({1, K}));
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB0), decltype(tA0), float>();
    for (short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    uint rl = (NSG == 2) ? (tid >> 1) : (tid >> 2);
    uint lane = (NSG == 2) ? (tid & 1u) : (tid & 3u);
    bool w_ok = (ra + int(rl) < M);
    const device uchar* w_ptr = weights + seg.w_off + ulong(min(ra + int(rl), M - 1)) * row_bytes;

    uint buf = 0u;
    for (int loop_k = 0; loop_k < K; loop_k += NK) {
        threadgroup half* dst_sa = sa[buf];
        if (NSG == 2) {
            uint lk = uint(loop_k) + lane * 32u;
            threadgroup half4* d0 = (threadgroup half4*)(dst_sa + rl * NK + lane * 32u);
            if (w_ok && int(lk) < K) {
                deq32_q8_to_tg(w_ptr, lk, d0);
            } else {
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) d0[i] = 0.0h;
            }
        } else {
            uint k_off = (lane >> 1) * 32u;
            uint wq = (lane & 1u) * 16u;
            uint lk = uint(loop_k) + k_off;
            threadgroup half4* d0 = (threadgroup half4*)(dst_sa + rl * NK + k_off + wq);
            if (w_ok && int(lk) < K) {
                deq16_q8_to_tg(w_ptr, lk, wq, d0);
            } else {
                d0[0] = 0.0h; d0[1] = 0.0h; d0[2] = 0.0h; d0[3] = 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = tensor(dst_sa, dextents<int32_t, 2>(NK, NRA), array<int, 2>({1, NK}));
        auto tB = tensor(x_base + loop_k, dextents<int32_t, 2>(min(NK, K - loop_k), tileN), array<int, 2>({1, K}));
        mm.run(tB, tA, cT);
        buf ^= 1u;
    }

    device float* Y = (seg.out_idx == 0u) ? o0 : (seg.out_idx == 1u) ? o1 :
                      (seg.out_idx == 2u) ? o2 : (seg.out_idx == 3u) ? o3 :
                      (seg.out_idx == 4u) ? o4 : (seg.out_idx == 5u) ? o5 :
                      (seg.out_idx == 6u) ? o6 : o7;
    device float* dstTile = Y + ulong(rb) * ulong(M) + ulong(ra);
    auto tD = tensor(dstTile, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, M}));
    cT.store(tD);
}

template [[host_name("fused_dense_dh64_k64_2sg")]]
kernel void fused_dense_dh_k64_db<64, 2>(
    const device uchar*, device half*,
    device float*, device float*, device float*, device float*,
    device float*, device float*, device float*, device float*,
    constant FusedDenseMmParams&, uint2, uint
);

template [[host_name("fused_dense_dh128_k64")]]
kernel void fused_dense_dh_k64_db<128, 4>(
    const device uchar*, device half*,
    device float*, device float*, device float*, device float*,
    device float*, device float*, device float*, device float*,
    constant FusedDenseMmParams&, uint2, uint
);

// ============================================================================
// 2. F32 GEMM on Metal 4 Neural Accelerators (NRA=32, NRB=32, NK=64, multi-z!)
// Grid: (ceil(T / 32), ceil(N / 32), n_ctrl), TG: (32, 4, 1)
// ============================================================================
kernel void f32_mm_tensor_32x32x64(
    const device uchar* weights [[buffer(0)]],
    const device float* X       [[buffer(1)]],
    device float* Y             [[buffer(2)]],
    constant F32MmMultiParams& p [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]]
) {
    constexpr int NRA = 32;
    constexpr int NRB = 32;
    constexpr int NK  = 64;

    const int ra = int(tgpig.y) * NRA;
    const int rb = int(tgpig.x) * NRB;
    const uint c = tgpig.z;
    if (ra >= int(p.N) || rb >= int(p.T)) return;

    const int K = int(p.K);
    const int M = int(p.N);
    const int N = int(p.T);

    threadgroup half sa[NRA * NK]; // 4096 B
    threadgroup half sb[NRB * NK]; // 4096 B

    auto tA = tensor(sa, dextents<int32_t, 2>(NK, NRA), array<int, 2>({1, NK}));
    auto tB = tensor(sb, dextents<int32_t, 2>(NK, NRB), array<int, 2>({1, NK}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, NK, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    for (short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    uint row_local = tid >> 2;
    uint k_lane = (tid & 3u) * 16u;
    bool w_ok = (ra + int(row_local) < M);
    bool x_ok = (rb + int(row_local) < N);
    const device float* w_ptr = (const device float*)(weights + p.w_off[c]) + ulong(min(ra + int(row_local), M - 1)) * ulong(K);
    const device float* x_ptr = X + ulong(c) * ulong(p.x_stride) + ulong(min(rb + int(row_local), N - 1)) * ulong(K);

    for (int loop_k = 0; loop_k < K; loop_k += NK) {
        int k_off = loop_k + int(k_lane);
        threadgroup half4* dst_a = (threadgroup half4*)(sa + row_local * NK + k_lane);
        if (w_ok && k_off < K) {
            const device float4* wp = (const device float4*)(w_ptr + k_off);
            dst_a[0] = half4(wp[0]); dst_a[1] = half4(wp[1]);
            dst_a[2] = half4(wp[2]); dst_a[3] = half4(wp[3]);
        } else {
            dst_a[0] = half4(0.0h); dst_a[1] = half4(0.0h);
            dst_a[2] = half4(0.0h); dst_a[3] = half4(0.0h);
        }
        threadgroup half4* dst_b = (threadgroup half4*)(sb + row_local * NK + k_lane);
        if (x_ok && k_off < K) {
            const device float4* xp = (const device float4*)(x_ptr + k_off);
            dst_b[0] = half4(xp[0]); dst_b[1] = half4(xp[1]);
            dst_b[2] = half4(xp[2]); dst_b[3] = half4(xp[3]);
        } else {
            dst_b[0] = half4(0.0h); dst_b[1] = half4(0.0h);
            dst_b[2] = half4(0.0h); dst_b[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm.run(tB, tA, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* dstTile = Y + ulong(c) * ulong(p.y_stride) + ulong(rb) * ulong(M) + ulong(ra);
    auto tD = tensor(dstTile, dextents<int32_t, 2>(min(NRA, M - ra), min(NRB, N - rb)), array<int, 2>({1, M}));
    cT.store(tD);
}

// ============================================================================
// 3. Fused Loop Ctrl Apply (Gain + Forget + Tanh + Residual Mix) on Metal 4 (rank == 64)
// Grid: (ceil(n_embd / 64), ceil(T / 32), n_ctrl), TG: (32, 4, 1)
// ============================================================================
kernel void loop_ctrl_apply_m4(
    const device uchar* weights [[buffer(0)]],
    const device float* h_buf   [[buffer(1)]],
    const device float* msg_buf [[buffer(2)]],
    device float* cur_buf       [[buffer(3)]],
    constant LoopApplyParams& p [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]]
) {
    constexpr int NRA = 64;
    constexpr int NRB = 32;
    constexpr int NK  = 64;

    const int ra = int(tgpig.x) * NRA;
    const int rb = int(tgpig.y) * NRB;
    const uint c = tgpig.z;
    if (ra >= int(p.n_embd) || rb >= int(p.T)) return;

    const int M = int(p.n_embd);
    const int N = int(p.T);

    threadgroup float sh_mem[4096];
    threadgroup half* sa = (threadgroup half*)sh_mem;
    threadgroup half* sb = sa + NRA * NK;

    uint h_row = tid >> 2;
    uint h_k   = (tid & 3u) * 16u;
    bool h_ok  = (rb + int(h_row) < N);
    threadgroup half4* dst_b = (threadgroup half4*)(sb + h_row * 64u + h_k);
    if (h_ok) {
        const device float4* hp = (const device float4*)(h_buf + (ulong(c) * N + ulong(rb + int(h_row))) * 64ul + h_k);
        dst_b[0] = half4(hp[0]); dst_b[1] = half4(hp[1]);
        dst_b[2] = half4(hp[2]); dst_b[3] = half4(hp[3]);
    } else {
        dst_b[0] = 0.0h; dst_b[1] = 0.0h; dst_b[2] = 0.0h; dst_b[3] = 0.0h;
    }

    uint w_row = tid >> 1;
    uint w_k   = (tid & 1u) * 32u;
    bool w_ok  = (ra + int(w_row) < M);
    threadgroup half4* dst_a = (threadgroup half4*)(sa + w_row * 64u + w_k);
    if (w_ok) {
        const device float4* wp = (const device float4*)((const device float*)(weights + p.gain_off[c]) + ulong(ra + int(w_row)) * 64ul + w_k);
        for (uint q4 = 0u; q4 < 8u; ++q4) dst_a[q4] = half4(wp[q4]);
    } else {
        for (uint q4 = 0u; q4 < 8u; ++q4) dst_a[q4] = 0.0h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tA = tensor(sa, dextents<int32_t, 2>(NK, NRA), array<int, 2>({1, NK}));
    auto tB = tensor(sb, dextents<int32_t, 2>(NK, NRB), array<int, 2>({1, NK}));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, NK, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<4>> mm;

    auto cG = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    mm.run(tB, tA, cG);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (w_ok) {
        const device float4* wp = (const device float4*)((const device float*)(weights + p.forget_off[c]) + ulong(ra + int(w_row)) * 64ul + w_k);
        for (uint q4 = 0u; q4 < 8u; ++q4) dst_a[q4] = half4(wp[q4]);
    } else {
        for (uint q4 = 0u; q4 < 8u; ++q4) dst_a[q4] = 0.0h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto cF = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    mm.run(tB, tA, cF);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float* scG = sh_mem;
    threadgroup float* scF = sh_mem + 2048;
    auto tG = tensor(scG, dextents<int32_t, 2>(NRA, NRB), array<int, 2>({1, NRA}));
    auto tF = tensor(scF, dextents<int32_t, 2>(NRA, NRB), array<int, 2>({1, NRA}));
    cG.store(tG);
    cF.store(tF);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint rt0 = tid >> 4;
    uint col4 = (tid & 15u) * 4u;
    uint gm = uint(ra) + col4;
    if (gm + 3u < p.n_embd) {
        for (uint rt = rt0; rt < uint(min(NRB, N - rb)); rt += 8u) {
            uint gt = uint(rb) + rt;
            float4 gv = tanh(*(threadgroup float4*)(scG + rt * 64u + col4));
            float4 fv = tanh(*(threadgroup float4*)(scF + rt * 64u + col4));
            ulong cur_idx = (ulong(c) * p.T + gt) * p.n_embd + gm;
            ulong msg_idx = (ulong(p.msg_base_idx + c) * p.T + gt) * p.n_embd + gm;
            float4 cv = *(device float4*)(cur_buf + cur_idx);
            float4 mv = *(const device float4*)(msg_buf + msg_idx);
            *(device float4*)(cur_buf + cur_idx) = cv - fv * cv + gv * mv;
        }
    }
}

// ============================================================================
// 4. Double-Buffered NK=64 Direct-Half MoE Q8_0 GEMM (NRA=32, NK=64, NSG=2, 8 KB shmem!)
//    - moe_dh_k64_n16_sg2 (NRB=16), moe_dh_k64_n32_sg2 (NRB=32), moe_dh_k64_n64_sg2 (NRB=64)
//    - 1 barrier/64K, deq32, aliases 8 KB sa0/sa1 with cT[NRB*32] float!
//    - Handles BOTH mode=0 (Gate+Up -> moe_gu_sorted) and mode=1 (Down -> moe_down_unsorted)
// Grid: Indirect (n_tiles, ceil(N / 32), 1), TG: (32, 2, 1)
// ============================================================================
template<int NRB>
kernel void moe_dh_k64_db(
    const device uchar* weights     [[buffer(0)]],
    device half* X_half             [[buffer(1)]],
    device float* Y                 [[buffer(2)]],
    const device MoeTileDesc* tiles [[buffer(3)]],
    const device uint* hids         [[buffer(4)]],
    const device uint* n_tiles      [[buffer(5)]],
    const device float* top_w       [[buffer(6)]],
    constant MoeMmParams& p         [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]]
) {
    uint tile_i = tgpig.x;
    if (tile_i >= n_tiles[0]) return;
    constexpr int NRA = 32;
    constexpr int NK  = 64;

    const int ra = int(tgpig.y) * NRA;
    if (ra >= int(p.N)) return;

    MoeTileDesc td = tiles[tile_i];
    uint exp_id = td.exp_id;
    uint base_idx = td.base_idx;
    uint cnt = td.count; // 1..NRB

    const int K = int(p.K);
    const int M = int(p.N);
    const ulong row_bytes = ulong(p.K / 32u) * 34ul;
    const device uchar* exp_base = weights + p.w_off + ulong(exp_id) * ulong(p.N) * row_bytes;

    // 8192 B: fits BOTH double-buffered sa[2][32*64] half (8 KB) AND cT[NRB*32] float (<= 8 KB for NRB <= 64)!
    threadgroup float sh_mem[NRA * NK];
    threadgroup half* sa0 = (threadgroup half*)sh_mem;
    threadgroup half* sa1 = sa0 + NRA * NK;
    threadgroup uint sh_hids[NRB];
    if (tid < cnt) sh_hids[tid] = hids[base_idx + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tA0 = tensor(sa0, dextents<int32_t, 2>(NK, NRA), array<int, 2>({1, NK}));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, NK, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<2>> mm;
    device half* x_base = X_half + ulong(base_idx) * ulong(K);
    auto tB0 = tensor(x_base, dextents<int32_t, 2>(K, int(cnt)), array<int, 2>({1, K}));
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB0), decltype(tA0), float>();
    for (short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    uint rl = tid >> 1;          // 0..31 (64 threads -> 2 threads/row)
    uint lane = tid & 1u;        // 0 or 1 (32 weights/thread)
    bool w_ok = (ra + int(rl) < M);
    const device uchar* w_ptr = exp_base + ulong(min(ra + int(rl), M - 1)) * row_bytes;

    uint buf = 0u;
    for (int loop_k = 0; loop_k < K; loop_k += NK) {
        threadgroup half* dst_sa = (buf == 0u) ? sa0 : sa1;
        uint lk = uint(loop_k) + lane * 32u;
        threadgroup half4* d0 = (threadgroup half4*)(dst_sa + rl * NK + lane * 32u);
        if (w_ok && int(lk) < K) {
            deq32_q8_to_tg(w_ptr, lk, d0);
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) d0[i] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = tensor(dst_sa, dextents<int32_t, 2>(NK, NRA), array<int, 2>({1, NK}));
        auto tB = tensor(x_base + loop_k, dextents<int32_t, 2>(min(NK, K - loop_k), int(cnt)), array<int, 2>({1, K}));
        mm.run(tB, tA, cT);
        buf ^= 1u;
    }

    // Barrier before aliasing sh_mem for cT.store so both SGs finish reading sa0/sa1!
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* sc = sh_mem;
    auto tC = tensor(sc, dextents<int32_t, 2>(NRA, NRB), array<int, 2>({1, NRA}));
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float exp_sc = (p.scale_off != 0ul) ? ((const device float*)(weights + p.scale_off))[exp_id] : 1.0f;
    uint out_row_base = tid >> 3;    // 0..7
    uint out_col4 = (tid & 7u) * 4u; // 0, 4, ..., 28
    uint gn = uint(ra) + out_col4;
    for (uint rt = out_row_base; rt < cnt; rt += 8u) {
        uint dst_row = (p.mode == 0u) ? (base_idx + rt) : sh_hids[rt];
        float mult = (p.mode == 0u) ? exp_sc : (exp_sc * top_w[sh_hids[rt]]);
        if (gn + 3u < p.N) {
            *(device float4*)(Y + ulong(dst_row) * p.N + gn) = *(threadgroup float4*)(sc + rt * 32u + out_col4) * mult;
        } else {
            for (uint c = 0u; c < 4u && gn + c < p.N; ++c) {
                Y[ulong(dst_row) * p.N + gn + c] = sc[rt * 32u + out_col4 + c] * mult;
            }
        }
    }
}

template [[host_name("moe_dh_k64_n16_sg2")]]
kernel void moe_dh_k64_db<16>(
    const device uchar*, device half*, device float*, const device MoeTileDesc*,
    const device uint*, const device uint*, const device float*, constant MoeMmParams&, uint2, uint
);

template [[host_name("moe_dh_k64_n32_sg2")]]
kernel void moe_dh_k64_db<32>(
    const device uchar*, device half*, device float*, const device MoeTileDesc*,
    const device uint*, const device uint*, const device float*, constant MoeMmParams&, uint2, uint
);

template [[host_name("moe_dh_k64_n64_sg2")]]
kernel void moe_dh_k64_db<64>(
    const device uchar*, device half*, device float*, const device MoeTileDesc*,
    const device uint*, const device uint*, const device float*, constant MoeMmParams&, uint2, uint
);

// ============================================================================
// 5. Metal 4 TensorOps FlashAttention Prefill (BQ=16, BK=32, HD=128)
// Register-accumulated o_reg[4] (16 KB shmem vs 24 KB), exp2 online softmax, direct F16 output!
// Grid: (n_head, ceil(T / 16), 1), TG: (32, 4, 1)
// ============================================================================
kernel void flash_prefill_m4(
    const device uchar* weights [[buffer(0)]],
    const device float* q_buf   [[buffer(1)]],
    const device float* r_buf   [[buffer(2)]],
    const device float* sinks   [[buffer(3)]],
    const device float* gate    [[buffer(4)]],
    const device half* kv_k     [[buffer(5)]],
    const device half* kv_v     [[buffer(6)]],
    device half* attn_out_half  [[buffer(7)]],
    constant AttnParams& p      [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]],
    uint tiisg  [[thread_index_in_simdgroup]],
    uint sgitg  [[simdgroup_index_in_threadgroup]]
) {
    constexpr int BQ = 16;
    constexpr int BK = 32;
    constexpr int HD = 128;
    constexpr float LOG2E = 1.4426950408889634f;

    uint h = tgpig.x;
    uint q_base = tgpig.y * BQ;
    if (q_base >= p.T) return;
    uint q_cnt = min(uint(BQ), p.T - q_base);

    uint kv_h = h / (p.n_head / p.n_head_kv);
    uint q_dim = p.n_head * HD;
    uint kv_dim = p.n_head_kv * HD;
    uint rel_dim = p.n_head * p.n_rel;
    uint kv_h_off = kv_h * HD;
    float scale_log2 = p.inv_sqrt_hd * LOG2E;

    uint max_pos = p.pos_start + q_base + q_cnt - 1u;
    uint min_start = (p.is_swa != 0u && p.pos_start + q_base + 1u > p.n_swa)
        ? (p.pos_start + q_base + 1u - p.n_swa)
        : 0u;

    threadgroup half sh_q[BQ * HD];            // 4096 B
    threadgroup float sh_kv_mem[BK * HD / 2];  // 8192 B (sh_kv[32*128] half aliased with scO[16*128] float!)
    threadgroup half* sh_kv = (threadgroup half*)sh_kv_mem;
    threadgroup float sh_s[BQ * BK];           // 2048 B
    threadgroup half sh_p[BQ * BK];            // 1024 B
    threadgroup float sh_m[BQ];
    threadgroup float sh_l[BQ];
    threadgroup float sh_alpha[BQ];
    threadgroup float sh_r[BQ * 16];           // 1024 B (pre-scaled by LOG2E!)

    uint qr_o = tid >> 3;          // 0..15
    uint qc_o = (tid & 7u) * 16u;  // 0, 16, ..., 112
    float4 o_reg[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    {
        bool ok = (qr_o < q_cnt);
        threadgroup half4* dq = (threadgroup half4*)(sh_q + qr_o * HD + qc_o);
        if (ok) {
            const device float4* qp = (const device float4*)(q_buf + ulong(q_base + qr_o) * q_dim + h * HD + qc_o);
            dq[0] = half4(qp[0]); dq[1] = half4(qp[1]);
            dq[2] = half4(qp[2]); dq[3] = half4(qp[3]);
        } else {
            dq[0] = 0.0h; dq[1] = 0.0h; dq[2] = 0.0h; dq[3] = 0.0h;
        }
        if (tid < BQ) {
            sh_m[tid] = (tid < q_cnt) ? (sinks[ulong(q_base + tid) * p.n_head + h] * LOG2E) : -1e30f;
            sh_l[tid] = 1.0f;
        }
        for (uint idx = tid; idx < BQ * 16u; idx += 128u) {
            uint rr = idx >> 4;
            uint rc = idx & 15u;
            sh_r[idx] = (rr < q_cnt && rc < p.n_rel)
                ? (r_buf[ulong(q_base + rr) * rel_dim + h * p.n_rel + rc] * LOG2E)
                : 0.0f;
        }
        for (uint idx = tid; idx < BQ * BK; idx += 128u) {
            sh_p[idx] = 0.0h;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor(sh_q, dextents<int32_t, 2>(HD, BQ), array<int, 2>({1, HD}));
    auto tK = tensor(sh_kv, dextents<int32_t, 2>(HD, BK), array<int, 2>({1, HD}));
    auto tS = tensor(sh_s, dextents<int32_t, 2>(BK, BQ), array<int, 2>({1, BK}));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            BQ, BK, HD, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<4>> mm_qk;

    auto tP = tensor(sh_p, dextents<int32_t, 2>(BK, BQ), array<int, 2>({1, BK}));
    auto tV = tensor(sh_kv, dextents<int32_t, 2>(HD, BK), array<int, 2>({1, HD}));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            BQ, HD, BK, false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<4>> mm_pv;

    const device float* rel_bias = (const device float*)(weights + p.rel_bias_off);
    uint kr0 = tid >> 2;
    uint kc = (tid & 3u) * 32u;

    for (uint kb = min_start; kb <= max_pos; kb += BK) {
        uint k_cnt = min(uint(BK), max_pos + 1u - kb);
        {
            threadgroup half4* dk = (threadgroup half4*)(sh_kv + kr0 * HD + kc);
            if (kr0 < k_cnt) {
                uint sp = (kb + kr0) % p.kv_cap;
                const device half4* kp = (const device half4*)(kv_k + p.kv_slot_off + ulong(sp) * kv_dim + kv_h_off + kc);
                #pragma unroll
                for (uint q4 = 0u; q4 < 8u; ++q4) dk[q4] = kp[q4];
            } else {
                #pragma unroll
                for (uint q4 = 0u; q4 < 8u; ++q4) dk[q4] = 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cS = mm_qk.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        mm_qk.run(tQ, tK, cS);
        cS.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint qr = sgitg; qr < q_cnt; qr += 4u) {
            uint q_pos = p.pos_start + q_base + qr;
            uint start_t = (p.is_swa != 0u && q_pos + 1u > p.n_swa) ? (q_pos + 1u - p.n_swa) : 0u;
            uint tk = kb + tiisg;
            bool active = (tiisg < k_cnt && tk >= start_t && tk <= q_pos);
            float s = -INFINITY;
            if (active) {
                s = sh_s[qr * BK + tiisg] * scale_log2;
                uint dist = q_pos - tk;
                if (dist < p.rel_extent) {
                    const device float* rb = rel_bias + ulong(dist) * p.n_rel;
                    float rdot = 0.0f;
                    for (uint d = 0u; d < p.n_rel; ++d) {
                        rdot += rb[d] * sh_r[qr * 16u + d];
                    }
                    s += rdot;
                }
            }
            float m_old = sh_m[qr];
            float m_row = max(m_old, simd_max(s));
            float prob = active ? exp2(s - m_row) : 0.0f;
            float l_add = simd_sum(prob);
            float alpha = exp2(m_old - m_row);
            sh_p[qr * BK + tiisg] = half(prob);
            if (tiisg == 0u) {
                sh_m[qr] = m_row;
                sh_l[qr] = sh_l[qr] * alpha + l_add;
                sh_alpha[qr] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            threadgroup half4* dv = (threadgroup half4*)(sh_kv + kr0 * HD + kc);
            if (kr0 < k_cnt) {
                uint sp = (kb + kr0) % p.kv_cap;
                const device half4* vp = (const device half4*)(kv_v + p.kv_slot_off + ulong(sp) * kv_dim + kv_h_off + kc);
                #pragma unroll
                for (uint q4 = 0u; q4 < 8u; ++q4) dv[q4] = vp[q4];
            } else {
                #pragma unroll
                for (uint q4 = 0u; q4 < 8u; ++q4) dv[q4] = 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cO = mm_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
        mm_pv.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float* scO = sh_kv_mem;
        auto tO = tensor(scO, dextents<int32_t, 2>(HD, BQ), array<int, 2>({1, HD}));
        cO.store(tO);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (qr_o < q_cnt) {
            float al = sh_alpha[qr_o];
            threadgroup float4* src = (threadgroup float4*)(scO + qr_o * HD + qc_o);
            o_reg[0] = o_reg[0] * al + src[0];
            o_reg[1] = o_reg[1] * al + src[1];
            o_reg[2] = o_reg[2] * al + src[2];
            o_reg[3] = o_reg[3] * al + src[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (qr_o < q_cnt) {
        float inv_l = 1.0f / sh_l[qr_o];
        ulong off = ulong(q_base + qr_o) * q_dim + h * HD + qc_o;
        const device float4* gp = (const device float4*)(gate + off);
        device half4* dp = (device half4*)(attn_out_half + off);
        #pragma unroll
        for (uint q4 = 0u; q4 < 4u; ++q4) {
            float4 g = gp[q4];
            float4 sig = float4(sigmoid_f(g.x), sigmoid_f(g.y), sigmoid_f(g.z), sigmoid_f(g.w));
            dp[q4] = half4((o_reg[q4] * inv_l) * sig);
        }
    }
}
