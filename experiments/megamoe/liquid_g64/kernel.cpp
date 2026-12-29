#include "gmm.hpp"
#include "layout.hpp"
#include <simt_api/device_functions.h>
#include <simt_api/device_sync_functions.h>

namespace G64 {
using namespace AscendC;
#ifdef __DAV_C310_VEC__
constexpr unsigned T=256;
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

template<unsigned Chunks,bool Map>
__simt_vf__ __aicore__ LAUNCH_BOUND(T) inline void route(__gm__ int32_t* ids,__gm__ uint32_t* bins,
    __gm__ uint32_t* pairs,__gm__ uint32_t* inverse, Shape c,unsigned v) {
    auto t=Simt::GetThreadIdx<0>(),lane=t%32;
    unsigned hits=c.world*c.bs*K, span=((hits+31)/32+Chunks-1)/Chunks*32;
    for(unsigned task=v*(T/32)+t/32;task<E*Chunks;task+=2*c.cores*(T/32)){
        unsigned e=task/Chunks, first=task%Chunks*span, count=0;
        for(unsigned base=first;base<first+span && base<hits;base+=32){
            unsigned j=base+lane; bool match=j<hits && ids[j]==int(c.rank*E+e);
            unsigned mask=Simt::WarpBallotSync(match);
            if constexpr(Map) if(match){
                unsigned row=bins[task]+count+Simt::Popc(mask&((1U<<lane)-1));
                pairs[2*row]=j; pairs[2*row+1]=e; inverse[j]=row;
            }
            count+=Simt::Popc(mask);
        }
        if constexpr(!Map) if(!lane) bins[task]=count;
    }
    Simt::ThreadFence();
}
__simt_callee__ inline float bf(float x){return float(Simt::Cast<bfloat16_t,float,RoundMode::CAST_RINT>(x));}
__simt_callee__ inline int8_t q8(float x){return int8_t(Simt::Rint(Simt::Max(-127.f,Simt::Min(127.f,x))));}
__simt_vf__ __aicore__ LAUNCH_BOUND(T) inline void activation(__gm__ int32_t* dots,__gm__ uint32_t* pairs,
    __gm__ float* channel,__gm__ float* xs,__gm__ float* smooth,__gm__ int8_t* out,__gm__ float* ys,
    unsigned nr,unsigned v,unsigned workers){
    unsigned tid=Simt::GetThreadIdx<0>(),lane=tid%32;
    for(unsigned r=v*8+tid/32;r<nr;r+=workers*8){
        unsigned e=pairs[2*r+1]; float vals[I/32],peak=0.f;
        for(unsigned j=0;j<I/32;++j){unsigned i=32*j+lane;
            float gate=bf((float(dots[r*2*I+i])*channel[e*2*I+i])*xs[r]);
            float up=bf((float(dots[r*2*I+I+i])*channel[e*2*I+I+i])*xs[r]);
            vals[j]=bf((gate*(1.f/(1.f+Simt::Exp(-gate))))*up)*smooth[e*I+i];
            peak=Simt::Max(peak,Simt::Abs(vals[j]));
        }
        peak=Simt::WarpReduceMaxSync(peak); float scale=peak/127.f;
        if(!lane) ys[r]=scale;
        for(unsigned j=0;j<I/32;++j)out[r*I+32*j+lane]=q8(vals[j]*(scale>1.e-32f?127.f/peak:0.f));
    }
    Simt::ThreadFence();
}
__simt_vf__ __aicore__ LAUNCH_BOUND(T) inline void combine(__gm__ uint64_t* peers,__gm__ int32_t* ids,
    __gm__ float* weights,__gm__ uint32_t* inverse,__gm__ int32_t* dots,__gm__ float* xs,
    __gm__ float* channel,uint64_t returned,Shape c,unsigned v){
    unsigned tid=Simt::GetThreadIdx<0>(),lane=tid%32;
    for(unsigned tok=v*8+tid/32;tok<c.world*c.bs;tok+=2*c.cores*8){
        unsigned slots[K],n=0;
        for(unsigned j=0;j<K;++j){int id=ids[tok*K+j];
            if(id>=int(c.rank*E)&&id<int((c.rank+1)*E)){
                unsigned z=n++; while(z && ids[tok*K+slots[z-1]]>id){slots[z]=slots[z-1];--z;} slots[z]=j;
            }
        }
        if(!n)continue;
        auto* dst=(__gm__ int8_t*)(peers[tok/c.bs]+returned+(uint64_t(c.rank)*c.capacity+tok%c.bs)*(H+64));
        float vals[H/32],peak=0.f;
        for(unsigned j=0;j<H/32;++j){unsigned col=j*32+lane;float sum=0.f;
            for(unsigned z=0;z<n;++z){auto pos=tok*K+slots[z],r=inverse[pos],e=unsigned(ids[pos])%E;
                sum+=bf((float(dots[r*H+col])*channel[e*H+col])*xs[r])*weights[pos];
            }
            vals[j]=sum;peak=Simt::Max(peak,Simt::Abs(sum));
        }
        float scale=Simt::WarpReduceMaxSync(peak)/127.f;
        if(!lane)*(__gm__ float*)(dst+H)=scale;
        for(unsigned j=0;j<H/32;++j)dst[j*32+lane]=q8(vals[j]/Simt::Max(scale,1.e-30f));
    }
    Simt::ThreadFence();
}
__simt_vf__ __aicore__ LAUNCH_BOUND(T) inline void fold(GM_ADDR wire,__gm__ int32_t* ids,
    __gm__ bfloat16_t* y,__gm__ int32_t* sharedDot,__gm__ float* sharedSF,__gm__ float* channels,Shape c,unsigned v){
    unsigned tid=Simt::GetThreadIdx<0>();
    for(unsigned i=v*T+tid;i<c.bs*H;i+=2*c.cores*T){
        unsigned tok=i/H,col=i%H; uint64_t mask=0;
        for(unsigned j=0;j<K;++j){int e=ids[tok*K+j];if(e>=0 && e<int(c.world*E))mask|=1ULL<<(unsigned(e)/E);}
        float sum=0.f;
        for(unsigned r=0;r<c.world;++r)if((mask>>r)&1){
            auto* p=wire+(uint64_t(r)*c.capacity+tok)*(H+64);
            sum+=float(((__gm__ int8_t*)p)[col])*(*(__gm__ float*)(p+H));
        }
        sum+=bf((float(sharedDot[i])*channels[E*H+col])*sharedSF[tok]);
        y[i]=Simt::Cast<bfloat16_t,float,RoundMode::CAST_RINT>(sum);
    }
    Simt::ThreadFence();
}
#endif
template<unsigned Chunks>
__mix__(1,2) __global__ __aicore__ void mega_moe_g64(GM_ADDR peersAddr,GM_ADDR tmp,GM_ADDR x,
    GM_ADDR xs,GM_ADDR ids,GM_ADDR probs,GM_ADDR w1,GM_ADDR m1,GM_ADDR ch1,GM_ADDR w2,GM_ADDR m2,
    GM_ADDR ch2,GM_ADDR smooth,GM_ADDR y,Shape c){
#ifdef __NPU_DEVICE__
    InitSocState(); Layout l(c);auto* peers=(__gm__ uint64_t*)peersAddr;
    auto* starts=(__gm__ uint32_t*)(tmp+l.starts);auto* pairs=(__gm__ uint32_t*)(tmp+l.rows);
    auto* dots=(__gm__ int32_t*)(tmp+l.dots);
#ifdef __DAV_C310_VEC__
    unsigned v=GetBlockIdx(),workers=2*c.cores;
    auto* wire=(GM_ADDR)peers[c.rank]; unsigned bytes=c.bs*K*4;
    if(v==0)copyBytes(wire+l.ids,ids,bytes);
    if(v==1)copyBytes(wire+l.probs,probs,bytes);
    for(unsigned j=v;j<c.bs*K;j+=workers){
        int id=ReadGmBypassDCache((__gm__ int32_t*)ids+j);if(id<0||id>=int(c.world*E))continue;
        unsigned p=unsigned(id)/E,tok=j/K;bool first=true;
        for(unsigned s=tok*K;s<j;++s){int prior=ReadGmBypassDCache((__gm__ int32_t*)ids+s);if(prior>=0&&unsigned(prior)/E==p)first=false;}
        if(first){auto* dst=(GM_ADDR)peers[p]+l.inputs+(uint64_t(c.rank)*c.capacity+tok)*(H+64);
            copyBytes(dst,x+uint64_t(tok)*H,H);copyBytes(dst+H,xs+tok*4,4);}
    }
    rankBarrier(peers,c,v);
    for(unsigned p=v;p<c.world;p+=workers){copyBytes(tmp+p*bytes,(GM_ADDR)peers[p]+l.ids,bytes);
        copyBytes(tmp+(c.world+p)*bytes,(GM_ADDR)peers[p]+l.probs,bytes);}
    SyncAll<true>(); auto* bins=(__gm__ uint32_t*)(tmp+l.bins);auto* inv=(__gm__ uint32_t*)(tmp+l.inverse);
    Simt::VF_CALL<route<Chunks,false>>(Simt::Dim3{T},(__gm__ int32_t*)tmp,bins,pairs,inv,c,v);
    SyncAll<true>();
    if(!v){unsigned total=0;for(unsigned e=0;e<E;++e){WriteGmBypassDCache(starts+e,total);
        for(unsigned s=0;s<Chunks;++s){unsigned j=e*Chunks+s,n=ReadGmBypassDCache(bins+j);
            WriteGmBypassDCache(bins+j,total);total+=n;}} WriteGmBypassDCache(starts+E,total); WriteGmBypassDCache(starts+E+1,total+c.bs);}
    SyncAll<true>(); Simt::VF_CALL<route<Chunks,true>>(Simt::Dim3{T},(__gm__ int32_t*)tmp,bins,pairs,inv,c,v);
    SyncAll<true>();unsigned nr=ReadGmBypassDCache(starts+E);
    for(unsigned t=v;t<c.bs;t+=workers){
        unsigned r=nr+t; WriteGmBypassDCache(pairs+2*r+1,E);
        copyBytes(tmp+l.a1+uint64_t(r)*H,x+uint64_t(t)*H,H);
        copyBytes(tmp+l.s1+4*r,xs+4*t,4);
    }
    for(unsigned r=v;r<nr;r+=workers){unsigned tok=ReadGmBypassDCache(pairs+2*r)/K;
        auto* src=wire+l.inputs+(uint64_t(tok/c.bs)*c.capacity+tok%c.bs)*(H+64);
        copyBytes(tmp+l.a1+uint64_t(r)*H,src,H);copyBytes(tmp+l.s1+4*r,src+H,4);}
#endif
    SyncAll<false>(); Project<H,2*I>((__gm__ int8_t*)(tmp+l.a1),w1,m1,starts,dots,E+1,c.cores);
    SyncAll<false>();
#ifdef __DAV_C310_VEC__
    Simt::VF_CALL<activation>(Simt::Dim3{T},dots,pairs,(__gm__ float*)ch1,(__gm__ float*)(tmp+l.s1),
        (__gm__ float*)smooth,(__gm__ int8_t*)(tmp+l.a2),(__gm__ float*)(tmp+l.s2),nr+c.bs,v,workers);
#endif
    SyncAll<false>(); Project<I,H>((__gm__ int8_t*)(tmp+l.a2),w2,m2,starts,dots,E+1,c.cores);
    SyncAll<false>();
#ifdef __DAV_C310_VEC__
    Simt::VF_CALL<combine>(Simt::Dim3{T},peers,(__gm__ int32_t*)tmp,(__gm__ float*)(tmp+c.world*bytes),
        inv,dots,(__gm__ float*)(tmp+l.s2),(__gm__ float*)ch2,l.returns,c,v);
    rankBarrier(peers,c,v);Simt::VF_CALL<fold>(Simt::Dim3{T},wire+l.returns,(__gm__ int32_t*)ids,(__gm__ bfloat16_t*)y,dots+uint64_t(nr)*H,(__gm__ float*)(tmp+l.s2)+nr,(__gm__ float*)ch2,c,v);
#endif
#endif
}
}
extern "C" void g64_forward(void* stream,uint8_t** p,G64::Shape c){
#define ARGS p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7],p[8],p[9],p[10],p[11],p[12],p[13],c
    if(c.bs<=10)G64::mega_moe_g64<1><<<c.cores,nullptr,stream>>>(ARGS);
    else G64::mega_moe_g64<32><<<c.cores,nullptr,stream>>>(ARGS);
#undef ARGS
}
