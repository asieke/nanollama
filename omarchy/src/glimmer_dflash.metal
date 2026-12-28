#include <metal_stdlib>
using namespace metal;

// Concatenate physical pre-attention residuals in the order of fc's input.
kernel void df_capture(const device float *src,device float *features,constant uint &tap,
                       uint2 i [[thread_position_in_grid]]) {
    features[(5*i.y+tap)*6656+i.x]=src[i.y*6656+i.x];
}

// Two depthwise causal taps. Both dynamic coefficients come from the
// current position, including the coefficient applied to the preceding row.
kernel void df_conv(const device float *src,const device float *base,const device float *coeff,
                    device float *dst,constant uint2 &p,uint2 i [[thread_position_in_grid]]) {
    uint n=p.x, groups=n/16, c=i.x, row=i.y*n+c;
    base+=2*p.y*n+c;
    coeff+=(i.y*4+2*p.y)*groups+c/16;
    float a=src[row]*(base[0]+coeff[0]);
    if(i.y) a+=src[row-n]*(base[n]+coeff[groups]);
    dst[row]=p.y?dst[row]+a:a;
}

// Each SIMD group finds the exact top 16 of 512 logits, breaking ties by id.
struct Candidate {float score; uint id;};
kernel void df_local(const device float *logits,device Candidate *lists,constant uint &vocab,
                     uint2 g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint first=g.x*512+lane;
    logits+=(g.y+1)*vocab;
    lists+=(g.y*((vocab+511)/512)+g.x)*16;
    float a[16];
    for(uint j=0;j<16;j++) a[j]=first+j*32<vocab?logits[first+j*32]:-INFINITY;
    for(uint k=0;k<16;k++){
        uint j=0;
        for(uint m=1;m<16;m++) if(a[m]>a[j]) j=m;
        float best=simd_max(a[j]);
        uint id=simd_min(a[j]==best?first+j*32:UINT_MAX);
        if(lane==0) lists[k]={best,id};
        if((id&31)==lane) a[j]=-INFINITY;
    }
}

// Merge sorted runs. At most 395 runs in the bundled vocabulary.
kernel void df_merge(const device Candidate *lists,device Candidate *out,constant uint &runs,
                     uint t [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    lists+=t*runs*16;
    uint cursor[13]={};
    for(uint k=0;k<16;k++){
        Candidate a={-INFINITY,UINT_MAX};
        uint win=0;
        for(uint j=0;j<13;j++){
            uint run=32*j+lane;
            if(run<runs){
                Candidate b=lists[run*16+cursor[j]];
                if(b.score>a.score || (b.score==a.score && b.id<a.id)){a=b;win=j;}
            }
        }
        float best=simd_max(a.score);
        uint id=simd_min(a.score==best?a.id:UINT_MAX);
        if(!lane) out[16*t+k]={best,id};
        if(a.id==id) cursor[win]++;
    }
}

inline float bf(ushort x){return as_type<float>(uint(x)<<16);}

// One SIMD group per successor. Walk only the selected predecessor's
// lattice row. The anchor is position zero, the first prediction is row one.
kernel void df_select(const device Candidate *top,const device float *gate,
                      const device ushort *pred,const device ushort *succ,
                      device uint *ids,uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scores[16];
    threadgroup uint prev;
    if(!lane && !sg) prev=ids[0];
    for(uint t=1;t<16;t++){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Candidate c=top[(t-1)*16+sg];
        if(c.id==UINT_MAX) c.id=0;
        float a=0;
        for(uint j=lane;j<256;j+=32)
            a+=bf(pred[prev*256+j])*gate[t*256+j]*bf(succ[c.id*256+j]);
        a=simd_sum(a);
        if(!lane) scores[sg]=c.score+a;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!sg){
            float x=lane<16?scores[lane]:-INFINITY;
            float best=simd_max(x);
            uint k=simd_min(x==best?lane:UINT_MAX);
            if(!lane){prev=k<16?top[(t-1)*16+k].id:0; if(prev==UINT_MAX)prev=0; ids[t]=prev;}
        }
    }
}

// One winner per 1024 columns, then one per row. Preserve first-id ties.
kernel void df_max(const device float *x,device Candidate *blocks,constant uint &n,
                    uint2 g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    float m=-INFINITY;
    uint id=UINT_MAX;
    for(uint i=g.x*1024+lane;i<min(n,(g.x+1)*1024);i+=32){
        float a=x[g.y*n+i];
        if(a>m){m=a;id=i;}
    }
    float best=simd_max(m);
    uint win=simd_min(m==best?id:UINT_MAX);
    if(!lane)blocks[g.y*((n+1023)/1024)+g.x]={best,win};
}

// The kth largest block maximum is a lower bound on the kth largest
// logit. Compact *all* scores above or equal to it, including ties.
kernel void df_cut(const device Candidate *blocks,device uint *ids,device float *cut,
                   device uint *count, constant uint2 &p,
                   uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    blocks+=row*p.x;
    Candidate a[7];
    for(uint j=0;j<7;j++) a[j]=lane+j*32<p.x?blocks[lane+j*32]:Candidate{-INFINITY,UINT_MAX};
    for(uint i=0;i<p.y;i++){
        uint j=0;
        for(uint k=1;k<7;k++) if(a[k].score>a[j].score || (a[k].score==a[j].score && a[k].id<a[j].id))j=k;
        float best=simd_max(a[j].score);
        uint id=simd_min(a[j].score==best?a[j].id:UINT_MAX);
        if(!lane && !i) ids[row]=id==UINT_MAX?0:id;
        if(!lane && i+1==p.y){cut[row]=best;count[row]=0;}
        if(a[j].id==id)a[j].score=-INFINITY;
    }
}
kernel void df_compact(const device float *x,const device float *cut,device atomic_uint *count,
                       device Candidate *out,constant uint2 &p,uint2 i [[thread_position_in_grid]]) {
    float a=x[i.y*p.x+i.x];
    if(a>=cut[i.y]){
        uint j=atomic_fetch_add_explicit(count+i.y,1u,memory_order_relaxed);
        if(j<p.y) out[i.y*p.y+j]={a,i.x};
    }
}
