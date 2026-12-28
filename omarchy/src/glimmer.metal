#include <metal_stdlib>
using namespace metal;

// GGML Q4_K layout and SIMD dot follow the local universal engine.
struct block_q4_k {
    half d;
    half dmin;
    uchar scales[12];
    uchar qs[128];
};

inline void get_scale_min_k4(uint j, const device uchar* q, thread uchar& sc, thread uchar& mn) {
    if (j < 4u) {
        sc = q[j] & 63u;
        mn = q[j + 4u] & 63u;
    } else {
        sc = (q[j + 4u] & 0x0Fu) | ((q[j - 4u] >> 6) << 4);
        mn = (q[j + 4u] >> 4) | ((q[j] >> 6) << 4);
    }
}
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


// Two consecutive superblocks per SIMD group. Each lane reuses a pair
// of 6-bit scales for sixteen weights. Accumulate in FP32 throughout.
inline float dot_row_q4_k(const device uchar* row_ptr, const device float* x, uint K, uint lane) {
    const device block_q4_k* blocks = (const device block_q4_k*)row_ptr;
    uint c=(lane>>2)&3, j=(lane&3)*8;
    float sum=0;
    for(uint ib=lane>>4; ib<(K>>8); ib+=2) {
        const device block_q4_k* b=blocks+ib;
        uchar s0,m0,s1,m1;
        get_scale_min_pair_k4(2*c,b->scales,s0,m0,s1,m1);
        const device uchar4* q=(const device uchar4*)(b->qs+c*32+j);
        const device float4* a=(const device float4*)(x+ib*256+c*64+j);
        float lo=dot(float4(q[0]&15),a[0])+dot(float4(q[1]&15),a[1]);
        float hi=dot(float4(q[0]>>4),a[8])+dot(float4(q[1]>>4),a[9]);
        float xl=dot(a[0]+a[1],float4(1.f));
        float xh=dot(a[8]+a[9],float4(1.f));
        sum+=float(b->d)*(s0*lo+s1*hi)-float(b->dmin)*(m0*xl+m1*xh);
    }
    return simd_sum(sum);
}

inline float value(const device uchar *row, uint ty, uint i) {
    if (ty==0) return ((const device float*)row)[i];
    if (ty==1) return ((const device half*)row)[i];
    if (ty==12) {
        const device block_q4_k *b = ((const device block_q4_k*)row)+(i>>8);
        uint j=(i>>5)&7;
        uchar s,m;
        get_scale_min_k4(j,b->scales,s,m);
        uint bits=b->qs[(j>>1)*32+(i&31)];
        return float(b->d)*s*((bits>>(4*(j&1)))&15)-float(b->dmin)*m;
    }
    if (ty==14) {
        const device uchar *b=row+210*(i>>8);
        uint h=(i>>7)&1, q=(i>>5)&3, l=i&31;
        int lo=(b[h*64+32*(q&1)+l]>>(4*(q>>1)))&15;
        int hi=(b[128+h*32+l]>>(2*q))&3;
        return float(*(const device half*)(b+208))*int(char(b[192+((i>>4)&15)]))*(lo+16*hi-32);
    }
    const device uchar *b=row+(ty==8?34:18)*(i>>5);
    float d=*(const device half*)b;
    if (ty==8) return d*int(char(b[2+(i&31)]));
    return d*(int((b[2+(i&15)]>>(4*((i>>4)&1)))&15)-8);
}

struct Matrix {uint n,k,stride,ty;};
kernel void embed(const device uchar *w, const device uint *ids, device float *x,
                  constant Matrix& p, uint2 i [[thread_position_in_grid]]) {
    x[i.y*p.k+i.x]=value(w+ulong(ids[i.y])*p.stride,p.ty,i.x);
}

// One SIMD group per row. Arbitrary batch, including tiny F32 reference graphs.
kernel void linear_mv(const device uchar *w, const device float *x, device float *y,
                      constant Matrix& p, uint2 group [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint row=group.x*4+sg;
    if (row>=p.n) return;
    w+=ulong(row)*p.stride;
    x+=group.y*p.k;
    float a=0;
    if (p.ty==12) a=dot_row_q4_k(w,x,p.k,lane);
    else {
        for(uint j=lane;j<p.k;j+=32) a+=value(w,p.ty,j)*x[j];
        a=simd_sum(a);
    }
    if (!lane) y[group.y*p.n+row]=a;
}

// Dispatch projections sharing an activation together (Q,K,V,gate or gate,up).
kernel void multi_q4(const device float *x,
    const device uchar *w0,const device uchar *w1,const device uchar *w2,const device uchar *w3,
    device float *y0,device float *y1,device float *y2,device float *y3,
    constant uint *p, uint group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint r=group*4+sg;
    const device uchar *w=w0;
    device float *y=y0;
    if (r>=p[0]) {
        r-=p[0];w=w1;y=y1;
        if (r>=p[1]) {
            r-=p[1];w=w2;y=y2;
            if (r>=p[2]) {r-=p[2];w=w3;y=y3;if(r>=p[3])return;}
        }
    }
    float a=dot_row_q4_k(w+ulong(r)*p[5],x,p[4],lane);
    if (!lane) y[r]=a;
}

// mode 0 = unweighted, 1 = weighted, 2 = weighted residual add, 3 = weighted half output.
// The barrier makes both in-place normalization and residual updates safe.
kernel void norm(const device float *x, const device float *w, device float *y,
                 constant uint *p, uint t [[threadgroup_position_in_grid]],
                 uint i [[thread_index_in_threadgroup]]) {
    threadgroup float sums[8];
    uint n=p[0]; x+=t*n;
    float a=0;
    for(uint j=i;j<n;j+=256) a+=x[j]*x[j];
    a=simd_sum(a);
    if (!(i&31)) sums[i>>5]=a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total=simd_sum((i&31)<8?sums[i&31]:0.f);
    float inv=rsqrt(total/float(n)+as_type<float>(p[1]));
    for(uint j=i;j<n;j+=256) {
        float z=x[j]*inv;
        if(p[2]) z*=w[j];
        if(p[2]==3) ((device half*)y)[t*n+j]=half(z);
        else y[t*n+j]=p[2]==2?y[t*n+j]+z:z;
    }
}

kernel void qk_norm(device float *x, const device float *w, constant uint *p,
                    uint2 group [[threadgroup_position_in_grid]], uint i [[thread_index_in_simdgroup]]) {
    uint d=p[0];
    x+=(group.y*p[1]+group.x)*d;
    float a=0;
    for(uint j=i;j<d;j+=32) a+=x[j]*x[j];
    float inv=rsqrt(simd_sum(a)/float(d)+as_type<float>(p[2]));
    for(uint j=i*2;j<d;j+=64) {
        uint l=p[6]?j/2:j, r=p[6]?l+d/2:j+1;
        float u=x[l]*inv*w[l],v=x[r]*inv*w[r];
        if (j<p[3]) {
            float angle=float(p[4]+group.y)*pow(as_type<float>(p[5]),-float(j)/float(p[3]));
            float c,s=sincos(angle,c);
            x[l]=c*u-s*v; x[r]=s*u+c*v;
        } else {x[j]=u;x[j+1]=v;}
    }
}

// Online stable softmax. Eight SIMD groups partition time for decode,
// one for prefill. Merge partial sums in the common maximum's scale.
template<uint WIDTH, uint PARTS>
kernel void attention(device float *q,const device half *k,const device half *v,
                      const device float *gate, constant uint *p, device float *partial,
                      uint2 group [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    uint splits=p[5];
    uint token=splits==1?group.y:0;
    uint part=splits==1?0:group.y;
    uint d=p[0],heads=p[1],kv=p[2],pos=p[3]+token;
    uint first=p[4] && pos+1>p[4]?pos+1-p[4]:0;
    uint base=(token*heads+group.x)*d;
    uint off=(group.x/(heads/kv))*d;
    float query[WIDTH],acc[WIDTH]={};
    for(uint j=0;j<WIDTH;j++) query[j]=j*32+lane<d?q[base+(WIDTH==4?lane*4+j:j*32+lane)]:0.f;
    float m=-INFINITY,z=0;
    for(uint t=first+sg+part*PARTS;t<=(p[7]?p[3]+p[7]-1:pos);t+=PARTS*splits) {
        uint idx=(p[4]?t%p[6]:t)*kv*d+off;
        float score=0;
        if(WIDTH==4) {
            float4 keys=float4(((const device half4*)(k+idx))[lane]);
            for(uint j=0;j<4;j++)score+=query[j]*keys[j];
        }else for(uint j=0;j<WIDTH;j++) if(j*32+lane<d) score+=query[j]*k[idx+j*32+lane];
        score=simd_sum(score)*rsqrt(float(d));
        float next=max(m,score),a=exp(m-next),b=exp(score-next);
        z=z*a+b;m=next;
        if(WIDTH==4) {
            float4 values=float4(((const device half4*)(v+idx))[lane]);
            for(uint j=0;j<4;j++)acc[j]=acc[j]*a+b*values[j];
        }else for(uint j=0;j<WIDTH;j++) if(j*32+lane<d) acc[j]=acc[j]*a+b*v[idx+j*32+lane];
    }
    if (PARTS>1) {
        threadgroup float stats[PARTS*2];
        threadgroup float tmp[PARTS*WIDTH*32];
        if (!lane) {stats[sg]=m;stats[PARTS+sg]=z;}
        for(uint j=0;j<WIDTH;j++)tmp[(sg*WIDTH+j)*32+lane]=acc[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(sg) return;
        for(uint i=1;i<PARTS;i++)m=max(m,stats[i]);
        z=0;
        for(uint j=0;j<WIDTH;j++)acc[j]=0;
        for(uint i=0;i<PARTS;i++){
            float a=exp(stats[i]-m);
            z+=stats[PARTS+i]*a;
            for(uint j=0;j<WIDTH;j++)acc[j]+=tmp[(i*WIDTH+j)*32+lane]*a;
        }
    }
    if (PARTS>1 && splits>1) {
        partial+=(group.x*splits+part)*130;
        if (!lane) {partial[128]=m;partial[129]=z;}
        for(uint j=0;j<4;j++)partial[lane*4+j]=acc[j];
        return;
    }
    for(uint j=0;j<WIDTH;j++) if(j*32+lane<d) {
        uint i=base+(WIDTH==4?lane*4+j:j*32+lane);
        q[i]=p[7]?acc[j]/z:(acc[j]/z)/(1.f+exp(-gate[i]));
    }
}
#define ATTN(name,W,P) template [[host_name(name)]] kernel void attention<W,P>(device float*,const device half*,const device half*,const device float*,constant uint*,device float*,uint2,uint,uint)
ATTN("attn128_decode",4,8);
ATTN("attn_general",8,1);

kernel void swiglu(device float *g,const device float *up,uint i [[thread_position_in_grid]]){
    g[i]=g[i]/(1.f+exp(-g[i]))*up[i];
}
kernel void swiglu_half(const device float *g,const device float *up,device half *packed,
                        uint i [[thread_position_in_grid]]){
    packed[i]=half(g[i]/(1.f+exp(-g[i]))*up[i]);
}
kernel void softcap(device float *x,constant float *p,uint i [[thread_position_in_grid]]){
    float y=x[i]*p[0];
    x[i]=p[1]>0?p[1]*tanh(y/p[1]):y;
}
kernel void pack_half(const device float *x,device half *y,uint i [[thread_position_in_grid]]){
    y[i]=half(x[i]);
}
kernel void capture(const device float *x,device float *y,uint i [[thread_position_in_grid]]){
    y[i]=x[i];
}

// A long decode head spans several threadgroups. Combine their numerators
// and normalizers in the same softmax scale before applying the output gate.
kernel void merge_attention(const device float *parts, const device float *gate,
                            device float *q, constant uint2 &config,
                            uint head [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint splits=config.x;
    parts+=head*splits*130;
    float m=simd_max(lane<splits?parts[130*lane+128]:-INFINITY);
    float a=lane<splits?exp(parts[130*lane+128]-m):0.f;
    float z=simd_sum(lane<splits?a*parts[130*lane+129]:0.f);
    float4 acc=0.f;
    for(uint i=0;i<splits;i++) {
        const device float *p=parts+130*i+lane;
        acc+=simd_broadcast(a,i)*float4(p[0],p[32],p[64],p[96]);
    }
    for(uint j=0;j<4;j++){
        uint idx=head*128+32*j+lane;
        q[idx]=config.y?acc[j]/z:(acc[j]/z)/(1.f+exp(-gate[idx]));
    }
}

// Stage a chunk before attention. Host limits chunks that wrap
// to the spare slots so the first query still has its complete window.
kernel void store_kv(const device float *k,const device float *v,
                     device half *kc,device half *vc,constant uint *p,
                     uint2 i [[thread_position_in_grid]]) {
    uint dst=((p[0]+i.y)%p[1])*p[2]+i.x, src=i.y*p[2]+i.x;
    kc[dst]=half(k[src]);
    vc[dst]=half(v[src]);
}

kernel void sum_k(const device float *src,device float *dst,constant uint2 &p,uint i [[thread_position_in_grid]]){
    float x=0;
    for(uint j=0;j<p.y;j++) x+=src[j*p.x+i];
    dst[i]=x;
}

// Four keys per SIMD group. Eight lanes cooperate on one 128-element
// dot product, then reduce the independent softmax accumulators.
kernel void attn_four(device float4 *q,const device half4 *k,const device half4 *v,
                      const device float4 *gate,constant uint *p,device float *partial,
                      uint2 g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint splits=p[5], part=g.y%splits;
    uint head=g.x, token=g.y/splits, pos=p[3]+token;
    uint first=p[4] && pos+1>p[4]?pos+1-p[4]:0;
    uint end=p[7]?p[3]+p[7]:pos+1;
    uint length=end-first;
    end=first+length*(part+1)/splits;
    first+=length*part/splits;
    uint col=lane%8, base=(token*p[1]+head)*32+col;
    uint off=head/(p[1]/p[2])*32+col;
    float4 query[4], acc[4]={};
    for(uint i=0;i<4;i++) query[i]=q[base+8*i];
    float m=-INFINITY,z=0;
    uint slot=first%p[6];
    for(uint t=first;t<end;t+=4) {
        uint row=slot+min(lane/8,end-1-t);
        if(row>=p[6])row-=p[6];
        uint idx=row*p[2]*32+off;
        float score=0;
        for(uint i=0;i<4;i++)score+=dot(query[i],float4(k[idx+8*i]));
        for(uint i=1;i<8;i*=2)score+=simd_shuffle_xor(score,i);
        score*=rsqrt(128.f);
        if(t+lane/8<end){
            float next=max(m,score),a=exp(m-next),b=exp(score-next);
            z=z*a+b;m=next;
            for(uint i=0;i<4;i++)acc[i]=acc[i]*a+b*float4(v[idx+8*i]);
        }
        slot+=4;
        if(slot>=p[6])slot-=p[6];
    }
    float peak=simd_max(m);
    float scale=exp(m-peak);
    z*=scale;
    for(uint j=0;j<4;j++)acc[j]*=scale;
    for(uint i=8;i<=16;i*=2){
        z+=simd_shuffle_xor(z,i);
        for(uint j=0;j<4;j++)acc[j]+=simd_shuffle_xor(acc[j],i);
    }
    if(splits>1){
        partial+=((token*p[1]+head)*splits+part)*130;
        if(!lane){partial[128]=peak;partial[129]=z;}
        if(lane<8)for(uint j=0;j<4;j++)for(uint c=0;c<4;c++)
            partial[(lane+8*j)*4+c]=acc[j][c];
        return;
    }
    if(lane<8)for(uint j=0;j<4;j++){
        uint i=base+8*j;
        q[i]=p[7]?acc[j]/z:(acc[j]/z)/(1.f+exp(-gate[i]));
    }
}
