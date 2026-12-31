#include "gmm.hpp"
#include "layout.hpp"
#include "stage_trace.hpp"
#include <simt_api/device_functions.h>
#include <simt_api/device_sync_functions.h>
#include <simt_api/asc_bf16.h>
#include <simt_api/vector_functions.h>

namespace G64 {
using namespace AscendC;
#ifdef __DAV_C310_VEC__
__aicore__ inline void copyBytes(GM_ADDR to, GM_ADDR from, uint32_t n) {
    LocalTensor<uint8_t> ub(TPosition::VECCALC,0,16384);
    GlobalTensor<uint8_t> a,b; a.SetGlobalBuffer(from); b.SetGlobalBuffer(to);
    for(uint32_t j=0;j<n;j+=16384){
        uint32_t len=n-j<16384?n-j:16384; DataCopyExtParams p{1,len,0,0,0};
        DataCopyPad(ub,a[j],p,DataCopyPadExtParams<uint8_t>{false,0,0,0});
        SetFlag<HardEvent::MTE2_MTE3>(0); WaitFlag<HardEvent::MTE2_MTE3>(0);
        DataCopyPad(b[j],ub,p);
        SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
    }
}
#endif
} // namespace G64
#include "gateway.hpp"
#include "input_gateway.hpp"
namespace G64 {
#ifdef __DAV_C310_VEC__
__aicore__ inline void rankBarrier(__gm__ uint64_t* peers, Shape c, unsigned v) {
    PipeBarrier<PIPE_ALL>(); DataSyncBarrier<MemDsbT::DDR>(); SyncAll<true>();
    auto* base=(__gm__ uint32_t*)peers[c.rank]; auto* epoch=base+(c.world+v)*16;
    auto next=ReadGmBypassDCache(epoch)+1U;
    for(unsigned p=v;p<c.world;p+=2*c.cores)
        WriteGmBypassDCache((__gm__ uint32_t*)peers[p]+16*c.rank,next);
    for(unsigned p=v;p<c.world;p+=2*c.cores)
        while(int32_t(ReadGmBypassDCache(base+16*p)-next)<0){}
    WriteGmBypassDCache(epoch,next); SyncAll<true>();
}

__simt_vf__ __aicore__ LAUNCH_BOUND(T) inline void publishRoutes(
    __gm__ int32_t* logical,__gm__ int32_t* physical,Shape c){
    for(unsigned j=Simt::GetThreadIdx<0>();j<c.bs*K;j+=T)
        asc_stcg(physical+j,physicalId(asc_ldcg(logical+j),c.rank,c.world));
    Simt::ThreadFence();
}
template<unsigned Chunks,bool Map>
__simt_vf__ __aicore__ LAUNCH_BOUND(T) inline void route(__gm__ int32_t* ids,__gm__ uint32_t* bins,
    __gm__ uint32_t* pairs,__gm__ uint32_t* inverse,__gm__ uint32_t* staged,
    __gm__ uint32_t* starts,Shape c,unsigned v) {
    auto t=Simt::GetThreadIdx<0>(),lane=t%32;
    if constexpr(Chunks>1){
        const unsigned tokens=c.world*c.bs, span=(tokens+Chunks-1)/Chunks;
        if constexpr(!Map){
            if(v>=Chunks)return;
            __ubuf__ uint32_t cursor[P];
            if(t<P)cursor[t]=0;
            Simt::ThreadBarrier();
            for(unsigned j=v*span*K+t;j<(v+1)*span*K && j<tokens*K;j+=T){
                const unsigned e=unsigned(asc_ldcg(ids+j))-c.rank*P;
                if(e<P){
                    const unsigned i=Simt::AtomicAdd(cursor+e,1U);
                    asc_stcg(staged+(v*P+e)*span+i,j);
                }
            }
            Simt::ThreadBarrier();
            if(t<P)asc_stcg(bins+v*P+t,cursor[t]);
        }else{
            // Consume the exact hits recorded by the count pass. Each bucket
            // owns a disjoint row range; atomics are not replayed to build the inverse.
            for(unsigned task=v*(T/32)+t/32;task<Chunks*P;task+=2*c.cores*(T/32)){
                const unsigned e=task%P, first=asc_ldcg(bins+task);
                const unsigned end=task+P<Chunks*P?asc_ldcg(bins+task+P):asc_ldcg(starts+e+1);
                for(unsigned row=first+lane;row<end;row+=32){
                    const unsigned j=asc_ldcg(staged+task*span+(row-first));
                    asc_stcg(pairs+2*row,j);asc_stcg(pairs+2*row+1,e);asc_stcg(inverse+j,row);
                }
            }
        }
        Simt::ThreadFence();
        return;
    }
    unsigned hits=c.world*c.bs*K, span=((hits+31)/32+Chunks-1)/Chunks*32;
    for(unsigned task=v*(T/32)+t/32;task<P*Chunks;task+=2*c.cores*(T/32)){
        unsigned e=task/Chunks, first=task%Chunks*span, count=0;
        for(unsigned base=first;base<first+span && base<hits;base+=32){
            unsigned j=base+lane; bool match=j<hits && asc_ldcg(ids+j)==int(c.rank*P+e);
            unsigned mask=Simt::WarpBallotSync(match);
            if constexpr(Map) if(match){
                unsigned row=asc_ldcg(bins+task)+count+Simt::Popc(mask&((1U<<lane)-1));
                asc_stcg(pairs+2*row,j);asc_stcg(pairs+2*row+1,e);asc_stcg(inverse+j,row);
            }
            count+=Simt::Popc(mask);
        }
        if constexpr(!Map) if(!lane) asc_stcg(bins+task,count);
    }
    Simt::ThreadFence();
}
template<unsigned Chunks>
__simt_vf__ __aicore__ LAUNCH_BOUND(T) inline void prefix(__gm__ uint32_t* bins,
    __gm__ uint32_t* starts){
    const unsigned e=Simt::GetThreadIdx<0>();
    __ubuf__ uint32_t totals[P];
    if(e<P){
        unsigned n=0;for(unsigned s=0;s<Chunks;++s)n+=asc_ldcg(bins+s*P+e);
        totals[e]=n;
    }
    Simt::ThreadBarrier();
    if(e<P){
        unsigned row=0;for(unsigned i=0;i<e;++i)row+=totals[i];
        asc_stcg(starts+e,row);
        for(unsigned s=0;s<Chunks;++s){
            const unsigned j=s*P+e,n=asc_ldcg(bins+j);asc_stcg(bins+j,row);row+=n;
        }
        if(e==P-1)asc_stcg(starts+P,row);
    }
    Simt::ThreadFence();
}
// The reference materializes the FP32 product before adding it to the ordered sum.
__simt_callee__ inline float product(float a,float b){return Simt::Fma(a,b,0.f);}
// The NPU golden's scalar divisor in Combine uses a rounded FP32 reciprocal.
// Dispatch uses tensor division and has a different scale contract.
__simt_callee__ inline float combineScale(float peak){
    return product(peak,1.f/127.f);
}
template<bool Network>
__simt_callee__ inline __gm__ int8_t* returnPacket(__gm__ uint64_t* peers,uint64_t returned,unsigned stride,Shape c,unsigned tok,__gm__ uint32_t* map){
    if constexpr(Network)if(map)return (__gm__ int8_t*)peers+asc_ldcg(map+2*tok);
    return Network?(__gm__ int8_t*)((GM_ADDR)peers+returned+
            uint64_t((tok/c.bs%16)*4+tok/c.bs/16)*stride+(tok%c.bs)*(H+64)):
            (__gm__ int8_t*)(peers[tok/c.bs]+returned+(uint64_t(c.rank)*c.capacity+tok%c.bs)*(H+64));
}
template<bool Network>
__simt_vf__ __aicore__ LAUNCH_BOUND(T) inline void combine(__gm__ uint64_t* peers,__gm__ int32_t* ids,
    __gm__ float* weights,__gm__ uint32_t* inverse,__gm__ int32_t* dots,__gm__ float* xs,
    __gm__ float* channel,uint64_t returned,unsigned stride,Shape c,unsigned v,__gm__ uint32_t* map){
    unsigned tid=Simt::GetThreadIdx<0>(),lane=tid%32;
    for(unsigned tok=v*8+tid/32;tok<c.world*c.bs;tok+=2*c.cores*8){
        unsigned slots[K],n=0;
        for(unsigned j=0;j<K;++j){int id=ids[tok*K+j];
            if(id>=int(c.rank*P)&&id<int((c.rank+1)*P)){
                unsigned z=n++; while(z && ids[tok*K+slots[z-1]]>id){slots[z]=slots[z-1];--z;} slots[z]=j;
            }
        }
        if(!n)continue;
        auto* dst=returnPacket<Network>(peers,returned,stride,c,tok,map);
        float vals[H/32],peak=0.f;
        for(unsigned j=0;j<H/32;++j){unsigned col=j*32+lane;float sum=0.f;
            for(unsigned z=0;z<n;++z){auto pos=tok*K+slots[z],r=asc_ldcg(inverse+pos),e=unsigned(ids[pos])%P;
                sum+=product(bf((float(asc_ldcg(dots+uint64_t(r)*H+col))*channel[e*H+col])*xs[r]),weights[pos]);
            }
            vals[j]=sum;peak=Simt::Max(peak,Simt::Abs(sum));
        }
        float scale=combineScale(Simt::WarpReduceMaxSync(peak));
        if(!lane)*(__gm__ float*)(dst+H)=scale;
        for(unsigned j=0;j<H/32;++j)dst[j*32+lane]=q8(quotient(vals[j],Simt::Max(scale,1.e-30f)));
    }
    Simt::ThreadFence();
}
// pairs[2*hit] is the original TopK position. Only the lowest matching TopK
// position owns the packet; summation order is separately determined by physical slot.
template<bool Network,int Half=-1>
__simt_vf__ __aicore__ LAUNCH_BOUND(T) inline void combineHits(__gm__ uint64_t* peers,__gm__ int32_t* ids,
    __gm__ float* weights,__gm__ uint32_t* inverse,__gm__ uint32_t* pairs,__gm__ int32_t* dots,
    __gm__ float* xs,__gm__ float* channel,uint64_t returned,unsigned stride,Shape c,unsigned v,unsigned nr,unsigned workers,__gm__ uint32_t* map){
    constexpr unsigned W=32, cols=H/T;
    static_assert(H%T==0 && T%W==0 && T/W<=W && K<=W);
    const unsigned t=Simt::GetThreadIdx<0>(),lane=t%W;
    __ubuf__ float warpPeak[T/W];
    for(unsigned hit=v;hit<nr;hit+=workers){
        const unsigned pos=asc_ldcg(pairs+2*hit),tok=pos/K,base=tok*K;
        if constexpr(Half>=0)if((tok>=c.world*c.bs/2)!=bool(Half))continue;
        const unsigned e=lane<K?unsigned(asc_ldcg(ids+base+lane))-c.rank*P:P;
        const unsigned mask=Simt::WarpBallotSync(e<P);
        if(mask&((1U<<(pos%K))-1))continue;

        const unsigned n=Simt::Popc(mask);
        const unsigned localRow=e<P?(n==1?hit:asc_ldcg(inverse+base+lane)):0;
        const float localScale=e<P?asc_ldcg(xs+localRow):0.f;
        const float localWeight=e<P?asc_ldcg(weights+base+lane):0.f;
        unsigned key=e<P?e*K+lane:~0U;
        float vals[cols]={};
        for(unsigned z=0;z<n;++z){
            const unsigned slot=n==1?pos%K:Simt::WarpReduceMinSync(key)%K;
            const unsigned row=Simt::WarpShflSync(localRow,slot),expert=Simt::WarpShflSync(e,slot);
            const float sf=Simt::WarpShflSync(localScale,slot),w=Simt::WarpShflSync(localWeight,slot);
            if(lane==slot)key=~0U;
            #pragma unroll
            for(unsigned cc=0;cc<4;++cc){
                const unsigned col=cc*(H/4)+t*4;
                const int4 dv=asc_ldcg((__gm__ int4*)(dots+uint64_t(row)*H+col));
                const float4 cv=*(__gm__ float4*)(channel+expert*H+col);
                vals[cc*4+0]+=product(bf((float(dv.x)*cv.x)*sf),w);
                vals[cc*4+1]+=product(bf((float(dv.y)*cv.y)*sf),w);
                vals[cc*4+2]+=product(bf((float(dv.z)*cv.z)*sf),w);
                vals[cc*4+3]+=product(bf((float(dv.w)*cv.w)*sf),w);
            }
        }
        float peak=0.f;
        #pragma unroll
        for(unsigned j=0;j<cols;++j)peak=Simt::Max(peak,Simt::Abs(vals[j]));
        peak=Simt::WarpReduceMaxSync(peak);
        Simt::ThreadBarrier(); // previous packet's readers are done with warpPeak
        if(lane==0)warpPeak[t/W]=peak;
        Simt::ThreadBarrier();
        const float scale=combineScale(Simt::WarpReduceMaxSync(lane<T/W?warpPeak[lane]:0.f));
        auto* dst=returnPacket<Network>(peers,returned,stride,c,tok,map);
        if(t==0)*(__gm__ float*)(dst+H)=scale;
        const float d=Simt::Max(scale,1.e-30f);
        #pragma unroll
        for(unsigned cc=0;cc<4;++cc){
            const unsigned col=cc*(H/4)+t*4;
            const uint32_t p0=uint32_t(uint8_t(q8(quotient(vals[cc*4+0],d))));
            const uint32_t p1=uint32_t(uint8_t(q8(quotient(vals[cc*4+1],d))));
            const uint32_t p2=uint32_t(uint8_t(q8(quotient(vals[cc*4+2],d))));
            const uint32_t p3=uint32_t(uint8_t(q8(quotient(vals[cc*4+3],d))));
            *(__gm__ uint32_t*)(dst+col)=p0|(p1<<8)|(p2<<16)|(p3<<24);
        }
    }
    Simt::ThreadFence();
}
// Directory entry = [exclusive row offset:16 | contributing local ranks:16].
// Each gateway has the original TopK list, so this prefix needs no peer counts.
__simt_vf__ __aicore__ LAUNCH_BOUND(T) inline void returnDirectory(__gm__ int32_t* ids,
    __gm__ uint32_t* dir,unsigned bs,unsigned host,__gm__ uint32_t* map,unsigned me,unsigned src,unsigned dst,bool self){
    const unsigned t=Simt::GetThreadIdx<0>(),lane=t%32,warp=t/32;
    __ubuf__ uint32_t totals[T/32];
    unsigned carry=0;
    for(unsigned first=0;first<bs;first+=T){
        const unsigned tok=first+t;unsigned mask=0;
        if(tok<bs)for(unsigned j=0;j<K;++j){
            unsigned dst=unsigned(asc_ldcg(ids+tok*K+j))/P;
            if(dst/16==host)mask|=1U<<(dst%16);
        }
        // Two independent prefixes: total host rows (low) and this sender's rows (high).
        // Each total is <= 8*512, so adding prefixes cannot carry between fields.
        const unsigned bit=1U<<me;
        const unsigned n=Simt::Popc(mask)+(map && (mask&bit)?65536U:0U);
        unsigned scan=n;
        for(unsigned step=1;step<32;step*=2){
            unsigned prev=Simt::WarpShflUpSync(scan,step);
            if(lane>=step)scan+=prev;
        }
        if(lane==31)totals[warp]=scan;
        Simt::ThreadBarrier();
        unsigned before=carry;
        for(unsigned w=0;w<T/32;++w){
            const unsigned subtotal=totals[w];
            if(w<warp)before+=subtotal;
            carry+=subtotal;
        }
        if(tok<bs){
            const unsigned prefix=before+scan-n;
            if(dir)asc_stcg(dir+tok,(prefix<<16)|mask);
            if(map){
                unsigned to=dst+((prefix&65535U)+Simt::Popc(mask&(bit-1)))*(H+64);
                unsigned from=self?to:src+(prefix>>16)*(H+64);
                asc_stcg(map+2*tok,(mask&bit)?from:~0U);
                asc_stcg(map+2*tok+1,(mask&bit)?to:~0U);
            }
        }
        Simt::ThreadBarrier();
    }
    if(!t && dir)asc_stcg(dir+bs,carry&65535U);
    Simt::ThreadFence();
}
template<bool Network>
__simt_vf__ __aicore__ LAUNCH_BOUND(T) inline void fold(GM_ADDR wire,unsigned stride,unsigned header,__gm__ int32_t* ids,
    __gm__ bfloat16_t* y,Shape c,unsigned v){
    unsigned tid=Simt::GetThreadIdx<0>();
    for(unsigned i=v*T+tid;i<c.bs*H;i+=2*c.cores*T){
        unsigned tok=i/H,col=i%H; uint64_t mask=0;
        for(unsigned j=0;j<K;++j){int e=ids[tok*K+j];if(e>=0 && e<int(c.world*P))mask|=1ULL<<(unsigned(e)/P);}
        float sum=0.f;
        while(mask){
            const unsigned lo=uint32_t(mask),bits=lo?lo:uint32_t(mask>>32);
            const unsigned r=(lo?0:32)+Simt::Popc((bits&-bits)-1U);mask&=mask-1;
            GM_ADDR p;
            if constexpr(Network){
                auto* pkt=wire+(r/16)*stride;
                unsigned entry=asc_ldcg((__gm__ uint32_t*)pkt+tok);
                unsigned row=(entry>>16)+Simt::Popc(entry&((1U<<(r%16))-1));
                p=pkt+header+row*(H+64);
            }else p=wire+uint64_t(r)*stride+tok*(H+64);
            sum+=product(float(asc_ldcg((__gm__ int8_t*)p+col)),asc_ldcg((__gm__ float*)(p+H)));
        }
        y[i]=Simt::Cast<bfloat16_t,float,RoundMode::CAST_RINT>(sum);
    }
    Simt::ThreadFence();
}
// Resolve the ordered return rows once per token. The plan lives in this AIV's UB.
template<bool Network>
__simt_vf__ __aicore__ LAUNCH_BOUND(T) inline void foldPlan(GM_ADDR wire,unsigned stride,unsigned header,__gm__ int32_t* ids,
    __gm__ bfloat16_t* y,Shape c,unsigned v,unsigned hosts){
    const unsigned t=Simt::GetThreadIdx<0>();
    __ubuf__ unsigned entries[4];
    __ubuf__ unsigned offsets[K], count[1];
    __ubuf__ float scales[K];
    for(unsigned tok=v;tok<c.bs;tok+=2*c.cores){
        if constexpr(Network){
            // Lanes 0..3 load the four host directory entries in parallel.
            if(t<4)entries[t]=(hosts&(1U<<t))?asc_ldcg((__gm__ uint32_t*)(wire+t*stride)+tok):0U;
            Simt::ThreadBarrier();
            // 64 lanes map to (host, rank bit) and resolve offset/scale in parallel.
            if(t<64){
                const unsigned h=t>>4,bit=t&15,mask=entries[h]&65535U;
                if(mask&(1U<<bit)){
                    unsigned before=0;
                    #pragma unroll
                    for(unsigned i=0;i<4;++i)if(i<h)before+=Simt::Popc(entries[i]&65535U);
                    const unsigned rank=Simt::Popc(mask&((1U<<bit)-1U));
                    const unsigned off=h*stride+header+((entries[h]>>16)+rank)*(H+64);
                    offsets[before+rank]=off;
                    scales[before+rank]=asc_ldcg((__gm__ float*)(wire+off+H));
                }
            }
            if(!t){
                unsigned n=0;
                #pragma unroll
                for(unsigned h=0;h<4;++h)n+=Simt::Popc(entries[h]&65535U);
                count[0]=n;
            }
            Simt::ThreadBarrier();
        }else{
            if(!t){
                unsigned n=0,mask=0;
                for(unsigned j=0;j<K;++j){
                    unsigned id=unsigned(asc_ldcg(ids+tok*K+j));if(id<c.world*P)mask|=1U<<(id/P);
                }
                while(mask){
                    unsigned rank=Simt::Popc((mask&-mask)-1U);mask&=mask-1;
                    unsigned off=rank*stride+tok*(H+64);
                    offsets[n]=off;scales[n++]=asc_ldcg((__gm__ float*)(wire+off+H));
                }
                count[0]=n;
            }
            Simt::ThreadBarrier();
        }
        // Each thread owns 16 contiguous output columns (32 bytes of BF16).
        float sum[H/T]={};
        for(unsigned j=0;j<count[0];++j){
            auto* row=(__gm__ uint8_t*)(wire+offsets[j]);const float sf=scales[j];
            const uint4 raw=asc_ldcg((__gm__ uint4*)(row+t*(H/T)));
            const uint32_t words[4]={raw.x,raw.y,raw.z,raw.w};
            #pragma unroll
            for(unsigned w=0;w<4;++w){
                #pragma unroll
                for(unsigned b=0;b<4;++b){
                    const unsigned k=w*4+b;
                    const int8_t v=int8_t((words[w]>>(8*b))&0xFFU);
                    sum[k]+=product(float(v),sf);
                }
            }
        }
        uint32_t packed[H/T/2];
        #pragma unroll
        for(unsigned k=0;k<H/T/2;++k){
            const uint32_t lo=uint32_t(__bfloat16_as_ushort(
                Simt::Cast<bfloat16_t,float,RoundMode::CAST_RINT>(sum[2*k])));
            const uint32_t hi=uint32_t(__bfloat16_as_ushort(
                Simt::Cast<bfloat16_t,float,RoundMode::CAST_RINT>(sum[2*k+1])));
            packed[k]=lo|(hi<<16);
        }
        auto* dst=(__gm__ uint4*)(y+tok*H+t*(H/T));
        dst[0]=make_uint4(packed[0],packed[1],packed[2],packed[3]);
        dst[1]=make_uint4(packed[4],packed[5],packed[6],packed[7]);
        Simt::ThreadBarrier(); // Previous token's readers must finish before reusing the plan.
    }
    Simt::ThreadFence();
}
// Fold exactly one token whose required hosts have all committed this epoch.
template<bool Network>
__simt_vf__ __aicore__ LAUNCH_BOUND(T) inline void foldOne(GM_ADDR wire,unsigned stride,unsigned header,__gm__ int32_t* ids,
    __gm__ bfloat16_t* y,Shape c,unsigned tok,unsigned hosts){
    const unsigned t=Simt::GetThreadIdx<0>();
    __ubuf__ unsigned entries[4];
    __ubuf__ unsigned offsets[K], count[1];
    __ubuf__ float scales[K];
    if constexpr(Network){
        if(t<4)entries[t]=(hosts&(1U<<t))?asc_ldcg((__gm__ uint32_t*)(wire+t*stride)+tok):0U;
        Simt::ThreadBarrier();
        if(t<64){
            const unsigned h=t>>4,bit=t&15,mask=entries[h]&65535U;
            if(mask&(1U<<bit)){
                unsigned before=0;
                #pragma unroll
                for(unsigned i=0;i<4;++i)if(i<h)before+=Simt::Popc(entries[i]&65535U);
                const unsigned rank=Simt::Popc(mask&((1U<<bit)-1U));
                const unsigned off=h*stride+header+((entries[h]>>16)+rank)*(H+64);
                offsets[before+rank]=off;
                scales[before+rank]=asc_ldcg((__gm__ float*)(wire+off+H));
            }
        }
        if(!t){
            unsigned n=0;
            #pragma unroll
            for(unsigned h=0;h<4;++h)n+=Simt::Popc(entries[h]&65535U);
            count[0]=n;
        }
        Simt::ThreadBarrier();
    }else{
        if(!t){
            unsigned n=0,mask=0;
            for(unsigned j=0;j<K;++j){
                unsigned id=unsigned(asc_ldcg(ids+tok*K+j));if(id<c.world*P)mask|=1U<<(id/P);
            }
            while(mask){
                unsigned rank=Simt::Popc((mask&-mask)-1U);mask&=mask-1;
                unsigned off=rank*stride+tok*(H+64);
                offsets[n]=off;scales[n++]=asc_ldcg((__gm__ float*)(wire+off+H));
            }
            count[0]=n;
        }
        Simt::ThreadBarrier();
    }
    float sum[H/T]={};
    for(unsigned j=0;j<count[0];++j){
        auto* row=(__gm__ uint8_t*)(wire+offsets[j]);const float sf=scales[j];
        const uint4 raw=asc_ldcg((__gm__ uint4*)(row+t*(H/T)));
        const uint32_t words[4]={raw.x,raw.y,raw.z,raw.w};
        #pragma unroll
        for(unsigned w=0;w<4;++w){
            #pragma unroll
            for(unsigned b=0;b<4;++b){
                const unsigned k=w*4+b;
                const int8_t v=int8_t((words[w]>>(8*b))&0xFFU);
                sum[k]+=product(float(v),sf);
            }
        }
    }
    uint32_t packed[H/T/2];
    #pragma unroll
    for(unsigned k=0;k<H/T/2;++k){
        const uint32_t lo=uint32_t(__bfloat16_as_ushort(
            Simt::Cast<bfloat16_t,float,RoundMode::CAST_RINT>(sum[2*k])));
        const uint32_t hi=uint32_t(__bfloat16_as_ushort(
            Simt::Cast<bfloat16_t,float,RoundMode::CAST_RINT>(sum[2*k+1])));
        packed[k]=lo|(hi<<16);
    }
    auto* dst=(__gm__ uint4*)(y+tok*H+t*(H/T));
    dst[0]=make_uint4(packed[0],packed[1],packed[2],packed[3]);
    dst[1]=make_uint4(packed[4],packed[5],packed[6],packed[7]);
    Simt::ThreadFence();
}
#endif
#ifdef __DAV_C310_VEC__
template<bool Traced>
__aicore__ inline void directDirectory(const Gateway& gw,__gm__ int32_t* ids,__gm__ uint32_t* map,
                                       const StageTrace<Traced>& trace){
    const Shape c=gw.c;const unsigned v=gw.v;
    trace.begin(Stage::DirectDirectory);
    for(unsigned s=v;s<c.world;s+=2*c.cores){
        const unsigned h=s/16;const bool self=s%16==c.rank%16;
        unsigned pkt=gw.l.finalPacket(h,c.rank/16);
        Simt::VF_CALL<returnDirectory>(Simt::Dim3{T},ids+s*c.bs*K,
            self?(__gm__ uint32_t*)(gw.base+pkt):nullptr,c.bs,c.rank/16,map+2*s*c.bs,
            c.rank%16,unsigned(gw.l.send+gw.l.sourceSlot(s)*gw.l.returnStride),pkt+gw.l.header,self);
    }
    trace.end(Stage::DirectDirectory);
}
// Each AIV owns tokens v, v+workers, ...; no all-AIV join is needed to read a committed segment.
template<bool Segmented,bool QuietDuringWait=false,bool Traced,class Gate>
__aicore__ inline bool foldReady(const Gate& gw,unsigned epoch,__gm__ int32_t* localIds,GM_ADDR y,
                                 const StageTrace<Traced>& trace){
    static_assert(!QuietDuringWait || Segmented);
    const Shape c=gw.c;const unsigned v=gw.v,workers=2*c.cores,stride=gw.l.packedStride;
    GM_ADDR returns=gw.base+gw.l.returns;
    // With two segments, bits 0..3 track head host commits and bits
    // 4..7 track tail host commits. Never read rows across that fence.
    const unsigned ports=Segmented?8:4,cut=gw.l.tokenCut(c.bs);
    constexpr unsigned maxFoldTokens=(512+2*28-1)/(2*28);
    unsigned need[maxFoldTokens],tokOf[maxFoldTokens],nt=0,unionMask=0;
    unsigned rowCounts[2]={},written[2]={};
    bool localRetired=false;
    trace.begin(Stage::SendFoldPlan);
    for(unsigned t=v;t<c.bs;t+=workers){
        unsigned mask=0;
        for(unsigned k=0;k<K;++k){
            unsigned id=unsigned(ReadGmBypassDCache(localIds+t*K+k));
            if(id<c.world*P)mask|=1U<<(id/(16*P));
        }
        if(Segmented && t>=cut)mask<<=4;
        if constexpr(Traced)if(Segmented)++rowCounts[t>=cut];
        need[nt]=mask;tokOf[nt]=t;nt++;unionMask|=mask;
    }
    trace.end(Stage::SendFoldPlan);
    if(nt){
        unsigned acquired=0,polled=0,pending=(1U<<nt)-1U,early=0,pollCursor=0;
        bool firstWrite=true;
        unsigned missedPorts=0;
        const auto foldStart=GetSystemCycle();
        while(pending){
            if(GetSystemCycle()-foldStart>60000000000ULL)trap();
            bool newly=false;
            unsigned port=ports;
            for(unsigned step=0;step<ports;++step){
                const unsigned cand=(pollCursor+step)&(ports-1);
                if((unionMask&(1U<<cand)) && !(acquired&(1U<<cand))){port=cand;break;}
            }
            if(port<ports){
                pollCursor=(port+1U)&(ports-1);
                const unsigned h=port&3U;
                const bool head=Segmented && port<4;
                const Stage hs=static_cast<Stage>(unsigned(head?Stage::FoldHeadHost0:Stage::FoldHost0)+h);
                if(!(polled&(1U<<port))){polled|=1U<<port;trace.begin(hs);}
                if(gw.returnCommitObserved(h,epoch,head)){
                    trace.end(hs);trace.bytes(hs,epoch);
                    acquired|=1U<<port;newly=true;
                }
            }
            if(newly)DataSyncBarrier<MemDsbT::DDR>();
            unsigned ready=0;
            for(unsigned k=0;k<nt;++k)if((pending&(1U<<k)) && !(need[k]&~acquired))ready|=1U<<k;
            if(!ready){
                if constexpr(QuietDuringWait){
                    if(!firstWrite && !localRetired && gw.ownsLocalQueue()){
                        // Retire once, after a full unsuccessful sweep since the last
                        // acquisition/write. Polls above are the ordinary Fold loads.
                        const unsigned missing=unionMask&~acquired;
                        if(newly)missedPorts=0;
                        else if(port<ports)missedPorts|=1U<<port;
                        if(missing && (missedPorts&missing)==missing){
                            gw.retireLocalQueue(trace,Stage::FoldWaitQuietUDMA);
                            trace.bytes(Stage::FoldWaitQuietUDMA,(missing<<16)|pending);
                            localRetired=true;
                        }
                    }
                }
                continue;
            }
            if constexpr(QuietDuringWait)missedPorts=0;
            const bool last=(pending&~ready)==0;
            if(firstWrite)trace.begin(Stage::FoldFirstWrite);
            if(last)trace.begin(Stage::FoldLastWrite);
            for(unsigned k=0;k<nt;++k)if(ready&(1U<<k)){
                const unsigned hosts=(need[k]|(need[k]>>4))&15U;
                const unsigned part=tokOf[k]>=cut;
                const Stage writes=part?Stage::FoldTailWrites:Stage::FoldHeadWrites;
                if constexpr(Traced)if(Segmented && !written[part])trace.begin(writes);
                Simt::VF_CALL<foldOne<true>>(Simt::Dim3{T},returns,stride,gw.l.header,localIds,(__gm__ bfloat16_t*)y,c,tokOf[k],hosts);
                if constexpr(Traced)if(Segmented && ++written[part]==rowCounts[part]){
                    trace.end(writes);trace.bytes(writes,rowCounts[part]);
                }
                if(acquired!=unionMask)early++;
            }
            if(firstWrite){trace.end(Stage::FoldFirstWrite);firstWrite=false;}
            if(last)trace.end(Stage::FoldLastWrite);
            pending&=~ready;
        }
        trace.begin(Stage::FoldSplit);
        trace.bytes(Stage::FoldSplit,(early<<16)|nt);
        trace.end(Stage::FoldSplit);
    }
    return localRetired;
}
#endif
// Source-ordered routing chunks split every expert bucket at the same source-rank boundary.
// Every contribution of a token is in one wave. No intermediate row or wire buffer is added.
template<unsigned Chunks,bool Network,bool Wave,bool Traced>
__aicore__ inline void fc2Return(GM_ADDR peersAddr,GM_ADDR tmp,GM_ADDR w2,GM_ADDR m2,GM_ADDR ch2,
    Shape c,unsigned epoch,const StageTrace<Traced>& trace,ActivationTiles flow={}){
#ifdef __NPU_DEVICE__
    Layout l(c);auto* starts=(__gm__ uint32_t*)(tmp+l.starts);
    auto* cut=(__gm__ uint32_t*)(tmp+l.bins)+(Chunks/2)*P;
    auto* dots=(__gm__ int32_t*)(tmp+l.dots);
    constexpr unsigned projectionPairs=8;
#ifdef __DAV_C310_VEC__
    const unsigned v=GetBlockIdx(),workers=2*c.cores,nr=ReadGmBypassDCache(starts+P);
    auto* peers=(__gm__ uint64_t*)peersAddr;
    auto* ids=(__gm__ int32_t*)tmp;auto* weights=(__gm__ float*)(tmp+c.world*c.bs*K*4);
    auto* inv=(__gm__ uint32_t*)(tmp+l.inverse);auto* pairs=(__gm__ uint32_t*)(tmp+l.rows);
    auto* scales=(__gm__ float*)(tmp+l.s2);auto* channels=(__gm__ float*)ch2;
    Gateway gw{Network?peersAddr:(GM_ADDR)peers[c.rank],GatewayLayout(c),c,v};
    const uint64_t ret=Network?gw.l.send:l.returns;
    auto* map=Network && c.directReturn?(__gm__ uint32_t*)(tmp+l.returnMap):nullptr;
#endif
    trace.begin(Stage::FC2);
    Project<I,H,Wave?0:-1,false,Traced>((__gm__ int8_t*)(tmp+l.a2),w2,m2,starts,dots,P,c.cores,cut,c.weights>>2,{},&trace,flow);
    trace.end(Stage::FC2);
#ifdef __DAV_C310_VEC__
    // Only Combine reads this plan; its existing WaitFC2 rendezvous publishes
    // all owners' writes. No return-directory build on the path to the first FC1.
    if constexpr(Network)if(c.directReturn && (c.schedule&FlowNet)){
        directDirectory(gw,ids,map,trace);
        PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();
    }
#endif
    PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();
    trace.begin(Stage::WaitFC2);SyncAll<false>();DataSyncBarrier<MemDsbT::DDR>();trace.end(Stage::WaitFC2);
    if constexpr(Wave){
        if(GetBlockIdx()/GetTaskRation()<projectionPairs){
            trace.begin(Stage::FC2Tail);
            Project<I,H,1,false,Traced>((__gm__ int8_t*)(tmp+l.a2),w2,m2,starts,dots,P,projectionPairs,cut,c.weights>>2,{},&trace,flow);
            trace.end(Stage::FC2Tail);
        }
#ifdef __DAV_C310_VEC__
        else{
            trace.begin(Stage::CombineQuant);
            Simt::VF_CALL<combineHits<Network,0>>(Simt::Dim3{T},peers,ids,weights,inv,pairs,dots,scales,
                channels,ret,gw.l.returnStride,c,v-2*projectionPairs,nr,workers-2*projectionPairs,map);
            trace.end(Stage::CombineQuant);
        }
        PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();
#endif
        PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();
        trace.begin(Stage::WaitFC2Tail);SyncAll<false>();DataSyncBarrier<MemDsbT::DDR>();trace.end(Stage::WaitFC2Tail);
    }
#ifdef __DAV_C310_VEC__
    if constexpr(Wave){
        // Source ranks 0..31 have completed Combine. Payloads already issued
        // on this QP are skipped after CombineTail; only that later path commits.
        if(Network && v<16)gw.earlyReturn(trace,map);
        else{
            trace.begin(Stage::CombineTail);
            Simt::VF_CALL<combineHits<Network,1>>(Simt::Dim3{T},peers,ids,weights,inv,pairs,dots,scales,
                channels,ret,gw.l.returnStride,c,Network?v-16:v,nr,Network?workers-16:workers,map);
            trace.end(Stage::CombineTail);
        }
    }else{
        trace.begin(Stage::CombineQuant);
        if constexpr(Chunks>1)
            Simt::VF_CALL<combineHits<Network>>(Simt::Dim3{T},peers,ids,weights,inv,pairs,dots,scales,
                channels,ret,gw.l.returnStride,c,v,nr,workers,map);
        else Simt::VF_CALL<combine<Network>>(Simt::Dim3{T},peers,ids,weights,inv,dots,scales,channels,ret,gw.l.returnStride,c,v,map);
        trace.end(Stage::CombineQuant);
    }
    if constexpr(Network){
        if(c.schedule&SegmentedReturn)gw.returnSegments(epoch,trace,map,Wave?2:0);
        else gw.exchange(2,epoch,trace,Wave?2:0,map);
    }
#endif
#endif
}
template<unsigned Chunks,bool Network,bool Traced=false,bool Wave=false>
__mix__(1,2) __global__ __aicore__ void mega_moe_g64(GM_ADDR peersAddr,GM_ADDR tmp,GM_ADDR x,
    GM_ADDR xs,GM_ADDR ids,GM_ADDR probs,GM_ADDR w1,GM_ADDR m1,GM_ADDR ch1,GM_ADDR w2,GM_ADDR m2,
    GM_ADDR ch2,GM_ADDR smooth,GM_ADDR y,Shape c,GM_ADDR stamps){
#ifdef __NPU_DEVICE__
    InitSocState(); Layout l(c);auto* peers=(__gm__ uint64_t*)peersAddr;
    auto* starts=(__gm__ uint32_t*)(tmp+l.starts);auto* pairs=(__gm__ uint32_t*)(tmp+l.rows);
    auto* dots=(__gm__ int32_t*)(tmp+l.dots);
    const StageTrace<Traced> trace(stamps);
    ActivationTiles flow{};
    if(c.schedule&FlowMath)flow={(__gm__ int32_t*)(tmp+l.projected),(__gm__ int32_t*)(tmp+l.activated),pairs,
        (__gm__ float*)ch1,(__gm__ float*)(tmp+l.s1),(__gm__ float*)smooth,(__gm__ float*)(tmp+l.s2),l.tileStride};
    unsigned epoch=0;
#ifdef __DAV_C310_VEC__
    unsigned v=GetBlockIdx(),workers=2*c.cores;
    auto* wire=Network?peersAddr:(GM_ADDR)peers[c.rank]; unsigned bytes=c.bs*K*4;
    Gateway gw{wire,GatewayLayout(c),c,v};
    InputGateway input{gw,tmp,l};
    if constexpr(Network){
        if(!v){
            unsigned next=ReadGmBypassDCache((__gm__ uint32_t*)wire)+1U;
            WriteGmBypassDCache((__gm__ uint32_t*)wire,next?next:1U);
        }
    }
    auto* published=(__gm__ int32_t*)(wire+(Network?gw.l.publish+c.bs*(H+4):l.ids));
    if(v<c.bs || v<3)trace.begin(Stage::Publish);
    if(v==0)Simt::VF_CALL<publishRoutes>(Simt::Dim3{T},(__gm__ int32_t*)ids,published,c);
    if constexpr(Network){
        auto* pkt=wire+gw.l.publish;
        if(v==1)copyBytes(pkt+c.bs*(H+4)+bytes,probs,bytes);
        if(v==2)copyBytes(pkt+c.bs*H,xs,c.bs*4);
        if(!(c.schedule&DeferredPut))for(unsigned t=v;t<c.bs;t+=workers)copyBytes(pkt+t*H,x+t*H,H);
    }else{
        if(v==1)copyBytes(wire+l.probs,probs,bytes);
        if constexpr(Chunks==1){
            for(unsigned tok=v;tok<c.bs;tok+=workers){
                auto* dst=wire+l.inputs+uint64_t(tok)*(H+64);
                copyBytes(dst,x+uint64_t(tok)*H,H);
                WriteGmBypassDCache((__gm__ uint32_t*)(dst+H),ReadGmBypassDCache((__gm__ uint32_t*)xs+tok));
            }
        }else{
            SyncAll<true>();
            for(unsigned j=v;j<c.bs*K;j+=workers){
                int id=ReadGmBypassDCache(published+j);if(id<0)continue;
                unsigned p=unsigned(id)/P,tok=j/K;bool first=true;
                for(unsigned k=tok*K;k<j;++k){int prior=ReadGmBypassDCache(published+k);if(prior>=0&&unsigned(prior)/P==p)first=false;}
                if(first){auto* dst=(GM_ADDR)peers[p]+l.inputs+(uint64_t(c.rank)*c.capacity+tok)*(H+64);
                    copyBytes(dst,x+uint64_t(tok)*H,H);
                    WriteGmBypassDCache((__gm__ uint32_t*)(dst+H),ReadGmBypassDCache((__gm__ uint32_t*)xs+tok));}
            }
        }
    }
    if(v<c.bs || v<3)trace.end(Stage::Publish);
    if constexpr(Network){
        if(c.schedule&(FlowNet|DeferredPut)){PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();}
        SyncAll<true>();epoch=ReadGmBypassDCache((__gm__ uint32_t*)wire);
        if(c.schedule&DeferredPut){
            input.postInputCredit(trace);
            if(v<c.bs){
                trace.begin(Stage::PackAfterCredit);
                for(unsigned t=v;t<c.bs;t+=workers)copyBytes(wire+gw.l.publish+t*H,x+t*H,H);
                trace.end(Stage::PackAfterCredit);
            }
        }
        if(c.inputMode || (c.schedule&DeferredPut))input.credit(false,epoch,trace);
        if(c.inputMode){
            input.metadata(epoch,trace);
        }
        else{gw.exchange(0,epoch,trace);gw.exchange(1,epoch,trace);}
        trace.begin(Stage::ReadMetadata);
        for(unsigned p=v;p<c.world;p+=workers){
            auto* meta=wire+(c.inputMode?input.input(p):gw.l.inputs+gw.l.sourceSlot(p)*gw.l.inputStride)+c.bs*(H+4);
            copyBytes(tmp+p*bytes,meta,bytes);copyBytes(tmp+(c.world+p)*bytes,meta+bytes,bytes);
        }
        trace.end(Stage::ReadMetadata);
    }else{
        rankBarrier(peers,c,v);
        for(unsigned p=v;p<c.world;p+=workers){copyBytes(tmp+p*bytes,(GM_ADDR)peers[p]+l.ids,bytes);
            copyBytes(tmp+(c.world+p)*bytes,(GM_ADDR)peers[p]+l.probs,bytes);}
    }
    SyncAll<true>(); auto* bins=(__gm__ uint32_t*)(tmp+l.bins);auto* inv=(__gm__ uint32_t*)(tmp+l.inverse);
    trace.begin(Stage::BuildRoutes);
    Simt::VF_CALL<route<Chunks,false>>(Simt::Dim3{T},(__gm__ int32_t*)tmp,bins,pairs,inv,(__gm__ uint32_t*)(tmp+l.staged),starts,c,v);
    SyncAll<true>();
    if(!v)Simt::VF_CALL<prefix<Chunks>>(Simt::Dim3{T},bins,starts);
    SyncAll<true>(); Simt::VF_CALL<route<Chunks,true>>(Simt::Dim3{T},(__gm__ int32_t*)tmp,bins,pairs,inv,(__gm__ uint32_t*)(tmp+l.staged),starts,c,v);
    SyncAll<true>();trace.end(Stage::BuildRoutes);
    if(flow.up)flow.reset(starts,v,workers);
    if constexpr(Network)if(c.inputMode){
        trace.begin(Stage::InputPlan);input.plan();trace.end(Stage::InputPlan);
        if(c.inputMode==4)input.tiles<true>(0,epoch,trace);
        else for(unsigned wave=0;wave<(c.inputMode>=3?2U:1U);++wave){
            if(v<16)input.payload(wave,epoch,trace);
            PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();SyncAll<true>();
        }
    }
    if constexpr(Network)if(c.directReturn && !(c.schedule&FlowNet))
        directDirectory(gw,(__gm__ int32_t*)tmp,(__gm__ uint32_t*)(tmp+l.returnMap),trace);
    unsigned nr=ReadGmBypassDCache(starts+P);
    if(!Network || c.inputMode!=4){
        trace.begin(Stage::GatherRows);
        for(unsigned r=v;r<nr;r+=workers){unsigned tok=ReadGmBypassDCache(pairs+2*r)/K;
            if constexpr(Network){
                if(c.inputMode){input.gather(r);continue;}
                const unsigned p=tok/c.bs,t=tok%c.bs;
                auto* pkt=wire+gw.l.inputs+gw.l.sourceSlot(p)*gw.l.inputStride;
                copyBytes(tmp+l.a1+uint64_t(r)*H,pkt+t*H,H);
                WriteGmBypassDCache((__gm__ uint32_t*)(tmp+l.s1)+r,ReadGmBypassDCache((__gm__ uint32_t*)(pkt+c.bs*H)+t));
                continue;
            }
            auto* src=Chunks==1?(GM_ADDR)peers[tok/c.bs]+l.inputs+uint64_t(tok%c.bs)*(H+64)
                                :wire+l.inputs+(uint64_t(tok/c.bs)*c.capacity+tok%c.bs)*(H+64);
            copyBytes(tmp+l.a1+uint64_t(r)*H,src,H);
            WriteGmBypassDCache((__gm__ uint32_t*)(tmp+l.s1)+r,ReadGmBypassDCache((__gm__ uint32_t*)(src+H)));}
        trace.end(Stage::GatherRows);
    }
#endif
    if(flow.up || (Network && c.inputMode==4)){PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();}
    trace.begin(Stage::WaitDispatch);SyncAll<false>();DataSyncBarrier<MemDsbT::DDR>();trace.end(Stage::WaitDispatch);
    if(Network && c.inputMode==4){
        if(GetBlockIdx()/GetTaskRation()<8){
#ifdef __DAV_C310_VEC__
            trace.begin(Stage::InputStream);input.stream(epoch,trace);trace.end(Stage::InputStream);
#endif
        }else{
            epoch=ReadGmBypassDCache((__gm__ uint32_t*)peersAddr);
            TileSeals seals{(__gm__ uint32_t*)(tmp+l.needs),(__gm__ uint32_t*)(tmp+l.ready),l.tileStride,epoch};
            trace.begin(Stage::RoutedFC1);
            Project<H,2*I,-1,true,Traced>((__gm__ int8_t*)(tmp+l.a1),w1,m1,starts,dots,P,c.cores-8,
                                          nullptr,c.weights&3U,seals,&trace,flow);
            trace.end(Stage::RoutedFC1);
        }
    }else{
        trace.begin(Stage::RoutedFC1);
        Project<H,2*I,-1,false,Traced>((__gm__ int8_t*)(tmp+l.a1),w1,m1,starts,dots,P,c.cores,nullptr,c.weights&3U,{},&trace,flow);
        trace.end(Stage::RoutedFC1);
    }
    if(flow.up){
        trace.begin(Stage::ProjectionJoin);nextProjection();trace.end(Stage::ProjectionJoin);
    }else{
        PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();
        trace.begin(Stage::WaitFC1);SyncAll<false>();DataSyncBarrier<MemDsbT::DDR>();trace.end(Stage::WaitFC1);
#ifdef __DAV_C310_VEC__
        trace.begin(Stage::SwiGLUQuant);
        Simt::VF_CALL<activation<2*I>>(Simt::Dim3{T},dots,pairs,(__gm__ float*)ch1,(__gm__ float*)(tmp+l.s1),
            (__gm__ float*)smooth,(__gm__ int8_t*)(tmp+l.a2),(__gm__ float*)(tmp+l.s2),nr,v,workers);
        trace.end(Stage::SwiGLUQuant);
#endif
        PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();
        trace.begin(Stage::WaitActivation);SyncAll<false>();DataSyncBarrier<MemDsbT::DDR>();trace.end(Stage::WaitActivation);
    }
    fc2Return<Chunks,Network,Wave>(peersAddr,tmp,w2,m2,ch2,c,epoch,trace,flow);
#ifdef __DAV_C310_VEC__
    if constexpr(Network){
        if(!c.directReturn){
            if(v<4){
                trace.begin(Stage::ReturnDirectory);
                const unsigned source=v*16+c.rank%16;
                auto* dir=(__gm__ uint32_t*)(wire+gw.l.packedSend+v*gw.l.packedStride);
                Simt::VF_CALL<returnDirectory>(Simt::Dim3{T},(__gm__ int32_t*)tmp+source*c.bs*K,dir,c.bs,c.rank/16,(__gm__ uint32_t*)nullptr,0U,0U,0U,false);
                trace.end(Stage::ReturnDirectory);
            }
            SyncAll<true>();
            trace.begin(Stage::PackReturn);
            for(unsigned j=v;j<4*c.bs;j+=workers){
                const unsigned h=j/c.bs,t=j%c.bs;
                auto* pkt=wire+gw.l.packedSend+h*gw.l.packedStride;
                unsigned entry=ReadGmBypassDCache((__gm__ uint32_t*)pkt+t);
                unsigned row=entry>>16,mask=entry&65535;
                for(unsigned lane=0;mask;++lane,mask>>=1)if(mask&1)
                    copyBytes(pkt+gw.l.header+(row++)*(H+64),
                        wire+gw.l.hostReturns+(h*16+lane)*gw.l.returnStride+t*(H+64),H+64);
            }
            trace.end(Stage::PackReturn);
        }
        if((c.schedule&DeferredPut) && !c.directReturn){
            PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();SyncAll<true>();
        }
        // InputCredit already established that this same peer retired the previous
        // invocation's Fold. The receive window is reserved through the current Return.
        if((c.directReturn || c.inputMode) && !(c.schedule&(FlowNet|DeferredPut)))input.credit(true,epoch,trace);
        if(!(c.schedule&SegmentedReturn))gw.exchange(3,epoch,trace);
    }else rankBarrier(peers,c,v);
    auto* localIds=(__gm__ int32_t*)tmp+c.rank*c.bs*K;
    const bool deferredFold=Network && (c.schedule&DeferredPut);
    const bool tokenFold=deferredFold && (c.schedule&EarlyFold);
    unsigned hosts=15;
    if constexpr(Network)if(deferredFold && !tokenFold)hosts=gw.foldHosts(localIds,epoch,trace);
    trace.begin(Stage::FoldBF16);
    auto* returns=wire+(Network?gw.l.returns:l.returns);
    const unsigned stride=Network?gw.l.packedStride:c.capacity*(H+64);
    bool localRetired=false;
    if constexpr(Network){
        if(tokenFold){
            if(c.schedule&FoldWaitQuiet)localRetired=foldReady<true,true>(gw,epoch,localIds,y,trace);
            else if(c.schedule&SegmentedReturn)foldReady<true>(gw,epoch,localIds,y,trace);
            else foldReady<false>(gw,epoch,localIds,y,trace);
        }else if constexpr(Chunks==1){
            // The old small-BS Fold distributes columns over all rows. The deferred reader
            // uses the row-strided Fold so its read set exactly matches its acquired hosts.
            if(deferredFold)
                Simt::VF_CALL<foldPlan<Network>>(Simt::Dim3{T},returns,stride,gw.l.header,localIds,(__gm__ bfloat16_t*)y,c,v,hosts);
            else Simt::VF_CALL<fold<Network>>(Simt::Dim3{T},returns,stride,gw.l.header,localIds,(__gm__ bfloat16_t*)y,c,v);
        }else Simt::VF_CALL<foldPlan<Network>>(Simt::Dim3{T},returns,stride,gw.l.header,localIds,(__gm__ bfloat16_t*)y,c,v,hosts);
    }else{
        if constexpr(Chunks==1)
            Simt::VF_CALL<fold<Network>>(Simt::Dim3{T},returns,stride,gw.l.header,localIds,(__gm__ bfloat16_t*)y,c,v);
        else Simt::VF_CALL<foldPlan<Network>>(Simt::Dim3{T},returns,stride,gw.l.header,localIds,(__gm__ bfloat16_t*)y,c,v,15U);
    }
    trace.end(Stage::FoldBF16);
    if constexpr(Network)if(c.schedule&DeferredPut){
        trace.bytes(Stage::FoldBF16,((c.bs+workers-1-v)/workers)<<16);
        trace.begin(Stage::FoldDrain);
        // ACK and the QP1 drain still precede slot reuse. There are no QP0
        // submissions between the segmented return's tail commit and this join.
        gw.acquireReturn(epoch,trace);input.finishReads(epoch,trace);gw.finishPuts(trace,localRetired);SyncAll<true>();
        trace.end(Stage::FoldDrain);
    }
#endif
#endif
}
}
#define G64_ARGS p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7],p[8],p[9],p[10],p[11],p[12],p[13],c
template<bool Network,bool Trace,unsigned Chunks,bool Wave=false>
static void g64_launch_chunks(void* stream,uint8_t** p,G64::Shape c,uint8_t* stamps){
    G64::mega_moe_g64<Chunks,Network,Trace,Wave><<<c.cores,nullptr,stream>>>(G64_ARGS,stamps);
}
// The Python harness uses the loaded binary's dispatch predicate before capture.
extern "C" unsigned g64_return_wave(G64::Shape c){
#ifdef G64_RETURN_OVERLAP
    return c.bs>=448 && (c.world*c.bs)%32==0 && (c.chunks==0 || c.chunks==32);
#else
    return 0;
#endif
}
template<bool Network,bool Trace>
static void g64_launch(void* stream,uint8_t** p,G64::Shape c,uint8_t* stamps){
    constexpr unsigned required=G64::FlowNet|G64::DeferredPut|G64::EarlyFold;
    if(!Network || c.bs<60 || !c.directReturn || c.inputMode!=4 || (c.schedule&required)!=required)
        c.schedule&=~G64::SegmentedReturn;
    if(!(c.schedule&G64::SegmentedReturn))c.schedule&=~G64::FoldWaitQuiet;
    const bool wave=g64_return_wave(c);
    if(!(c.schedule&G64::SegmentedReturn) || !wave)c.schedule&=~G64::EarlyTailPut;
    unsigned chunks=c.chunks?c.chunks:(c.bs<=10?8U:32U);
#ifdef G64_RETURN_OVERLAP
    if(wave){
        g64_launch_chunks<Network,Trace,32,true>(stream,p,c,stamps);return;
    }
#endif
    if constexpr(Network){
        switch(chunks){
            case 1: g64_launch_chunks<Network,Trace,1>(stream,p,c,stamps);break;
            case 4: g64_launch_chunks<Network,Trace,4>(stream,p,c,stamps);break;
            case 8: g64_launch_chunks<Network,Trace,8>(stream,p,c,stamps);break;
            case 16: g64_launch_chunks<Network,Trace,16>(stream,p,c,stamps);break;
            default: g64_launch_chunks<Network,Trace,32>(stream,p,c,stamps);break;
        }
    }else{
        if(chunks==1)g64_launch_chunks<Network,Trace,1>(stream,p,c,stamps);
        else g64_launch_chunks<Network,Trace,32>(stream,p,c,stamps);
    }
}
extern "C" void g64_forward(void* stream,uint8_t** p,G64::Shape c){
    if(c.world==64)g64_launch<true,false>(stream,p,c,nullptr);
    else g64_launch<false,false>(stream,p,c,nullptr);
}
extern "C" void g64_trace_forward(void* stream,uint8_t** p,G64::Shape c,uint8_t* stamps){
    g64_launch<true,true>(stream,p,c,stamps);
}
#undef G64_ARGS
#define G64_STAGE_NAME(s) #s " "
extern "C" unsigned g64_trace_record_words(){return G64::TraceWords;}
extern "C" const char* g64_trace_stages(){return G64_STAGE_LIST(G64_STAGE_NAME);}
#undef G64_STAGE_NAME
