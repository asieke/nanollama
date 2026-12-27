#include <metal_stdlib>
using namespace metal;

struct Params {
    uint width, rows, rank, routes;
    uint half_input, grouped, gated, routed;
    float scale;
};

// A threadgroup owns one output row (token or grouped prefill slot).
// Each SIMD group computes one dot product at a time, then all threads
// add the low-rank correction before HC mixing or the expert reduction.
kernel void lora_add(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device const uchar *src [[buffer(2)]],
    device uchar *dst [[buffer(3)]],
    device const uint *ids [[buffer(4)]],
    device const float *weights [[buffer(5)]],
    device const uint *hids [[buffer(6)]],
    constant Params &p [[buffer(7)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float low[32 * 16];
    uint row = p.grouped ? hids[t] : t;
    uint count = p.routes * p.rank;
    for (uint j = sg; j < count; j += 8) {
        uint route = j / p.rank;
        uint idx = row * p.routes + route;
        uint e = p.routed ? ids[idx] : 0;
        float w = (p.routed || p.gated) ? weights[idx] : 1.0f;
        uint x = (t * p.routes + route) * p.width;
        uint base = (e * p.rank + j % p.rank) * p.width;
        float dot = 0;
        for (uint i = lane; i < p.width; i += 32) {
            float v = p.half_input ? float(((device const half*)src)[x+i])
                                   : ((device const float*)src)[x+i];
            dot = fma(a[base+i], v, dot);
        }
        dot = simd_sum(dot);
        if (lane == 0) low[j] = dot * w * p.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < p.rows; i += 256) {
        float delta = 0;
        for (uint slot = 0; slot < p.routes; ++slot) {
            uint e = p.routed ? ids[row * p.routes + slot] : 0;
            uint base = (e * p.rows + i) * p.rank;
            for (uint r = 0; r < p.rank; ++r)
                delta = fma(b[base+r], low[slot*p.rank+r], delta);
        }
        uint y = row * p.rows + i;
        if (p.grouped) {
            device half *out = (device half*)dst;
            out[y] = half(clamp(float(out[y])+delta, -65500.0f, 65500.0f));
        } else {
            ((device float*)dst)[y] += delta;
        }
    }
}
