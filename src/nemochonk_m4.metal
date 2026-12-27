#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// ============================================================================
// Mistral 5 NemoChonk Metal 4 (Apple10 / M5 Max) mpp::tensor_ops::matmul2d
// High-throughput BF16 prefill GEMM (handles arbitrary 2-byte aligned offsets!)
// ============================================================================

inline half bf16_to_half(ushort bits) {
    return half(as_type<float>(uint(bits) << 16));
}

struct NcM4GemmParams {
    ulong w_off;
    uint rows;        // M (output features)
    uint cols;        // K (input features)
    uint T;           // N (batch / tokens)
    uint out_stride;  // row stride of Y (>= rows)
    uint out_col_off; // column offset inside each Y row
    uint add_res;
    uint _pad0;
    uint _pad1;
};

// Y[t, out_col_off + r] = sum_k W_bf16[r, k] * X_half[t, k]
// Grid: (ceil(T / 64), ceil(rows / 32), 1), TG: (128, 1, 1) = 4 simdgroups.
kernel void nc_bf16_gemm_m4(
    const device uchar* w_shard [[buffer(0)]],
    device half* X_half         [[buffer(1)]],
    device float* Y             [[buffer(2)]],
    constant NcM4GemmParams& p  [[buffer(3)]],
    uint2 tgpig                 [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    constexpr int NRA = 32;
    constexpr int NRB = 64;
    constexpr int NK  = 64;

    const int ra = int(tgpig.y) * NRA;
    const int rb = int(tgpig.x) * NRB;
    if (ra >= int(p.rows) || rb >= int(p.T)) return;

    const int K = int(p.cols);
    const int M = int(p.rows);
    const int N = int(p.T);
    const int tileN = min(NRB, N - rb);
    const int tileM = min(NRA, M - ra);

    threadgroup half sa[NRA * NK];
    auto tA = tensor(sa, dextents<int32_t, 2>(NK, NRA), array<int, 2>({1, NK}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, NK, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    device half* x_base = X_half + ulong(rb) * ulong(K);
    auto tB0 = tensor(x_base, dextents<int32_t, 2>(K, tileN), array<int, 2>({1, K}));
    auto cT = mm.get_destination_cooperative_tensor<decltype(tB0), decltype(tA), float>();

    device float* dstTile = Y + ulong(rb) * ulong(p.out_stride) + ulong(p.out_col_off) + ulong(ra);
    auto tD = tensor(dstTile, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, int(p.out_stride)}));
    if (p.add_res != 0u) {
        cT.load(tD);
    } else {
        for (short i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }
    }

    // 128 threads load 32 rows x 64 cols = 2048 BF16 elements (16 elems/thread).
    // Safe 2-byte aligned ushort loads work regardless of safetensors tensor offset!
    uint rl = tid >> 2;          // 0..31 (row within tile)
    uint wq = (tid & 3u) * 8u;   // 0, 8, 16, 24
    bool ok = (ra + int(rl) < M);
    const device ushort* w_row =
        (const device ushort*)(w_shard + p.w_off) + ulong(min(ra + int(rl), M - 1)) * ulong(K);

    for (int loop_k = 0; loop_k < K; loop_k += NK) {
        threadgroup half* d0 = sa + rl * NK + wq;
        threadgroup half* d1 = sa + rl * NK + 32u + wq;
        if (ok) {
            int k0 = loop_k + int(wq);
            int k1 = loop_k + 32 + int(wq);
            if (k0 + 8 <= K) {
                ushort4 a = ushort4(*(const device packed_ushort4*)(w_row + k0));
                ushort4 b = ushort4(*(const device packed_ushort4*)(w_row + k0 + 4));
                d0[0] = bf16_to_half(a.x); d0[1] = bf16_to_half(a.y);
                d0[2] = bf16_to_half(a.z); d0[3] = bf16_to_half(a.w);
                d0[4] = bf16_to_half(b.x); d0[5] = bf16_to_half(b.y);
                d0[6] = bf16_to_half(b.z); d0[7] = bf16_to_half(b.w);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    d0[j] = (k0 + j < K) ? bf16_to_half(w_row[k0 + j]) : 0.0h;
                }
            }
            if (k1 + 8 <= K) {
                ushort4 a = ushort4(*(const device packed_ushort4*)(w_row + k1));
                ushort4 b = ushort4(*(const device packed_ushort4*)(w_row + k1 + 4));
                d1[0] = bf16_to_half(a.x); d1[1] = bf16_to_half(a.y);
                d1[2] = bf16_to_half(a.z); d1[3] = bf16_to_half(a.w);
                d1[4] = bf16_to_half(b.x); d1[5] = bf16_to_half(b.y);
                d1[6] = bf16_to_half(b.z); d1[7] = bf16_to_half(b.w);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    d1[j] = (k1 + j < K) ? bf16_to_half(w_row[k1 + j]) : 0.0h;
                }
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                d0[j] = 0.0h;
                d1[j] = 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tB = tensor(x_base + loop_k, dextents<int32_t, 2>(min(NK, K - loop_k), tileN), array<int, 2>({1, K}));
        mm.run(tB, tA, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    cT.store(tD);
}
