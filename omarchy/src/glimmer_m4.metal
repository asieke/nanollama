#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// GGML Q4_K layout and SIMD dot follow the local universal engine.
struct block_q4_k {
    half d;
    half dmin;
    uchar scales[12];
    uchar qs[128];
};

// Adjacent Q4_K and Q5_K groups share three aligned pairs of scale bytes.
// Decode both in parallel so lanes on either side of group 4 stay together.
inline void get_scale_min_pair_k4(uint even, const device uchar* q,
    thread uchar& sc0, thread uchar& mn0, thread uchar& sc1, thread uchar& mn1) {
    const device ushort* pairs = (const device ushort*)q;
    uint idx = (even >> 1) & 1u;
    ushort a = pairs[idx], b = pairs[idx + 2u], c = pairs[idx + 4u];
    ushort scales = even < 4u ? (a & 0x3f3fu) : ((c & 0x0f0fu) | ((a & 0xc0c0u) >> 2));
    ushort mins = even < 4u ? (b & 0x3f3fu) : (((c & 0xf0f0u) >> 4) | ((b & 0xc0c0u) >> 2));
    sc0 = uchar(scales); sc1 = uchar(scales >> 8);
    mn0 = uchar(mins);   mn1 = uchar(mins >> 8);
}


struct Params {uint N,K,T,S;};
// Two lanes unpack one complete 64-column pair. Both halves share
// the same sixteen packed bytes, block scales and scale/min metadata.
inline void unpack(const device uchar *row, uint k, uint j, threadgroup half4 *dst) {
    const device block_q4_k &b=((const device block_q4_k*)row)[k>>8];
    uint pair=(k>>6)&3;
    uchar s0,m0,s1,m1;
    get_scale_min_pair_k4(2*pair,b.scales,s0,m0,s1,m1);
    const device uchar4 *q=(const device uchar4*)(b.qs+pair*32+j);
    for(uint i=0;i<4;i++){
        uchar4 x=q[i];
        dst[i]=half4(float4(x&15)*(float(b.d)*s0)-float(b.dmin)*m0);
        dst[i+8]=half4(float4(x>>4)*(float(b.d)*s1)-float(b.dmin)*m1);
    }
}

template<int NRB,bool BF>
inline void gemm_tile(const device uchar *weights,device half *X_half,device float *Y,
                      Params p,uint2 tgpig,uint tid,threadgroup half *scratch) {
    // One SIMD group per verify tile, two per double-buffered prefill tile.
    constexpr int NRA = NRB==16?16:32;
    constexpr int NK  = 64;

    const int ra = int(tgpig.y) * NRA;
    const int rb = int(tgpig.x/p.S) * NRB;
    const int split=int(tgpig.x%p.S);
    Y+=split*p.T*p.N;
    if (ra >= int(p.N) || rb >= int(p.T)) return;

    const int K = int(p.K);
    const int M = int(p.N);
    const int N = int(p.T);
    const int tileN = min(NRB, N - rb);
    const int tileM = min(NRA, M - ra);
    const ulong row_bytes = BF ? ulong(p.K)*2 : ulong(p.K >> 8) * 144ul;


    auto tA0 = tensor(scratch, dextents<int32_t, 2>(NK, NRA), array<int, 2>({1, NK}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, NK, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<(NRB==16?1:2)>> mm;
    device half* x_base = X_half + ulong(rb) * ulong(K);
    auto tB0 = tensor(x_base, dextents<int32_t, 2>(K, tileN), array<int, 2>({1, K}));
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB0), decltype(tA0), float>();

    device float* dstTile = Y + ulong(rb) * ulong(M) + ulong(ra);
    auto tD = tensor(dstTile, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, M}));
    for (short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    uint rl = tid >> 1;
    uint wq = (tid & 1u) * 16u;
    bool ok = (ra + int(rl) < M);
    const device uchar* w_ptr = weights + ulong(min(ra + int(rl), M - 1)) * row_bytes;

    int begin=(K/NK*split/int(p.S))*NK;
    int end=(K/NK*(split+1)/int(p.S))*NK;
    for (int loop_k = begin; loop_k < end; loop_k += NK) {
        threadgroup half* sa=scratch+(NRB==16?0:((loop_k/NK)&1)*NRA*NK);
        threadgroup half4* d0 = (threadgroup half4*)(sa + rl * NK + wq);
        threadgroup half4* d1 = (threadgroup half4*)(sa + rl * NK + 32u + wq);
        if (ok) {
            if (BF) {
                const device ushort4* b=(const device ushort4*)(w_ptr+2*(loop_k+wq));
                for(uint j=0;j<4;j++){
                    d0[j]=half4(as_type<float4>(uint4(b[j])<<16));
                    d1[j]=half4(as_type<float4>(uint4(b[8+j])<<16));
                }
            } else unpack(w_ptr,uint(loop_k),wq,d0);
        } else {
            for(uint j=0;j<4;j++) d0[j]=d1[j]=0.0h;
        }
        if (NRB==16) simdgroup_barrier(mem_flags::mem_threadgroup);
        else threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tB = tensor(x_base + loop_k, dextents<int32_t, 2>(NK, tileN), array<int, 2>({1, K}));
        auto tA = tensor(sa, dextents<int32_t, 2>(NK, NRA), array<int, 2>({1, NK}));
        mm.run(tB, tA, cT);
        if (NRB==16) simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    cT.store(tD);
}

template<int NRB,bool BF>
kernel void gemm(const device uchar *w,device half *x,device float *y,constant Params& p,
                 uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]){
    threadgroup half scratch[NRB==16?1024:4096];
    gemm_tile<NRB,BF>(w,x,y,p,g,tid,scratch);
}

// All the projections share a packed input and one split reduction buffer.
// Each matrix occupies its own [split,token,row] range in that buffer.
kernel void gemm_multi(const device uchar *w0,const device uchar *w1,
                       const device uchar *w2,const device uchar *w3,
                       device half *x,device float *y,constant uint *p,
                       uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]){
    threadgroup half scratch[1024];
    uint r=g.y*16, i=0, first=0;
    while(i<3 && r>=first+p[i]){ first+=p[i]; i++; }
    const device uchar *w=i==0?w0:i==1?w1:i==2?w2:w3;
    g.y=(r-first)/16;
    gemm_tile<16,false>(w,x,y+first*p[5]*p[6],Params{p[i],p[4],p[5],p[6]},g,tid,scratch);
}

#define GEMM(name,T,B) template [[host_name(name)]] kernel void gemm<T,B>(const device uchar*,device half*,device float*,constant Params&,uint2,uint)
GEMM("gemm_prefill",64,false);
GEMM("gemm_wide",128,false);
GEMM("gemm_verify",16,false);
GEMM("gemm_bf16",16,true);
