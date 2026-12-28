#include <metal_stdlib>
using namespace metal;

// One threadgroup per token. Project the writer output, never the residual history.
// Both MoE branches have the same projector, so we can project their sum once.
kernel void nc_edit_writer(
    device float* value [[buffer(0)]],
    const device float* extra [[buffer(1)]],
    const device packed_float3* basis [[buffer(2)]],
    constant float4& params [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint dim = 3072, threads = 256;
    threadgroup float3 partial[8];
    float3 acc = 0.0f;
    for (uint i = tid; i < dim; i += threads) {
        uint j = row * dim + i;
        float x = value[j];
        if (params.w != 0.0f) x += extra[j];
        acc += x * float3(basis[i]);
    }
    acc = simd_sum(acc);
    if (lane == 0) partial[group] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float3 dots = simd_sum(lane < 8 ? partial[lane] : float3(0.0f));
    float3 coeff = params.xyz * dots;
    for (uint i = tid; i < dim; i += threads) {
        uint j = row * dim + i;
        float x = value[j];
        if (params.w != 0.0f) x += extra[j];
        value[j] = x - dot(float3(basis[i]), coeff);
    }
}
