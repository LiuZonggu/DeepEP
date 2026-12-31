#pragma once
#include "layout.hpp"
#include "stage_trace.hpp"
#include <simt_api/device_functions.h>
#include <simt_api/device_sync_functions.h>
namespace G64 {
using namespace AscendC;
#ifdef __DAV_C310_VEC__
constexpr unsigned T=256;
__simt_callee__ inline float bf(float x){return float(Simt::Cast<bfloat16_t,float,RoundMode::CAST_RINT>(x));}
// Compensate the reciprocal multiply used for FP32 tensor division at half-INT8 ties.
__simt_callee__ inline float quotient(float x,float d){
    float inv=1.f/d, q=x*inv;
    return Simt::Fma(Simt::Fma(-q,d,x),inv,q);
}
__simt_callee__ inline int8_t q8(float x){return int8_t(Simt::Rint(Simt::Max(-127.f,Simt::Min(127.f,x))));}
template<unsigned DotStride>
__simt_vf__ __aicore__ LAUNCH_BOUND(T) inline void activation(__gm__ int32_t* dots,__gm__ uint32_t* pairs,
    __gm__ float* channel,__gm__ float* xs,__gm__ float* smooth,__gm__ int8_t* out,__gm__ float* ys,
    unsigned nr,unsigned v,unsigned workers){
    unsigned tid=Simt::GetThreadIdx<0>(),lane=tid%32;
    for(unsigned r=v+(tid/32)*workers;r<nr;r+=workers*8){
        unsigned e=asc_ldcg(pairs+2*r+1); float vals[I/32],peak=0.f;
        const float xr=xs[r];
        #pragma unroll
        for(unsigned jj=0;jj<I/128;++jj){
            const unsigned i=jj*128+lane*4;
            const int4 dg=asc_ldcg((__gm__ int4*)(dots+r*DotStride+i));
            const int4 du=asc_ldcg((__gm__ int4*)(dots+r*DotStride+I+i));
            const float4 cg=*(__gm__ float4*)(channel+e*2*I+i);
            const float4 cu=*(__gm__ float4*)(channel+e*2*I+I+i);
            const float4 sm=*(__gm__ float4*)(smooth+e*I+i);
            const int32_t dv[8]={dg.x,dg.y,dg.z,dg.w,du.x,du.y,du.z,du.w};
            const float cv[8]={cg.x,cg.y,cg.z,cg.w,cu.x,cu.y,cu.z,cu.w};
            const float sv[4]={sm.x,sm.y,sm.z,sm.w};
            #pragma unroll
            for(unsigned q=0;q<4;++q){
                const float gate=bf((float(dv[q])*cv[q])*xr);
                const float up=bf((float(dv[4+q])*cv[4+q])*xr);
                const float v0=bf((gate*(1.f/(1.f+Simt::Exp(-gate))))*up)*sv[q];
                vals[jj*4+q]=v0;
                peak=Simt::Max(peak,Simt::Abs(v0));
            }
        }
        peak=Simt::WarpReduceMaxSync(peak); float scale=quotient(peak,127.f);
        if(!lane) ys[r]=scale;
        const float factor=scale>1.e-32f?quotient(127.f,peak):0.f;
        #pragma unroll
        for(unsigned jj=0;jj<I/128;++jj){
            const unsigned i=jj*128+lane*4;
            const uint32_t p0=uint32_t(uint8_t(q8(vals[jj*4+0]*factor)));
            const uint32_t p1=uint32_t(uint8_t(q8(vals[jj*4+1]*factor)));
            const uint32_t p2=uint32_t(uint8_t(q8(vals[jj*4+2]*factor)));
            const uint32_t p3=uint32_t(uint8_t(q8(vals[jj*4+3]*factor)));
            *(__gm__ uint32_t*)(out+r*I+i)=p0|(p1<<8)|(p2<<16)|(p3<<24);
        }
    }
    Simt::ThreadFence();
}
__simt_vf__ __aicore__ LAUNCH_BOUND(T) inline void resetFlowBlocks(__gm__ int32_t* up,__gm__ int32_t* down,
    __gm__ int32_t* tail,unsigned blocks){
    const unsigned t=Simt::GetThreadIdx<0>();
    for(unsigned i=t;i<blocks*(2*I/256);i+=T)asc_stcg(up+i,0);
    for(unsigned i=t;i<blocks*(2*H/256);i+=T){asc_stcg(down+i,0);asc_stcg(tail+i,0);}
    Simt::ThreadFence();
}
#endif

// The existing INT32 workspace has H columns per row. Giving FC1 that same
// pitch lets FC2 overwrite a consumed row without aliasing another row's FC1.
struct ActivationTiles {
    __gm__ int32_t *up,*down;
    __gm__ uint32_t* pairs;
    __gm__ float *channel,*inputScale,*smooth,*outputScale;
    unsigned stride;
    static constexpr unsigned upCols=2*I/256, downOwners=2*H/256;
    // One scalar writer per column/shard. No shared atomic or reset by a polling core.
    __aicore__ static void wait(__gm__ int32_t* flags,unsigned n){
        const auto start=GetSystemCycle();
        auto* pair=(__gm__ uint64_t*)flags;
        for(unsigned i=0;i<n/2;++i){
            while(ReadGmBypassDCache(pair+i)!=0x100000001ULL)
                if(GetSystemCycle()-start>60000000000ULL)trap();
        }
        if(n&1U)while(ReadGmBypassDCache(flags+n-1)!=1)
            if(GetSystemCycle()-start>60000000000ULL)trap();
        DataSyncBarrier<MemDsbT::DDR>();
    }
    __aicore__ static void columnReady(__gm__ int32_t* flag){
#ifdef __DAV_C310_CUBE__
        SetFlag<HardEvent::FIX_S>(0);WaitFlag<HardEvent::FIX_S>(0);publish(flag);
#endif
    }
    __aicore__ static void publish(__gm__ int32_t* flag){
        DataSyncBarrier<MemDsbT::DDR>();WriteGmBypassDCache(flag,1);
    }
#ifdef __DAV_C310_VEC__
    __aicore__ void reset(__gm__ uint32_t* starts,unsigned lane,unsigned lanes) const {
        for(unsigned e=lane;e<P;e+=lanes){
            unsigned n=ReadGmBypassDCache(starts+e+1)-ReadGmBypassDCache(starts+e);
            if(n)Simt::VF_CALL<resetFlowBlocks>(Simt::Dim3{T},up+e*stride*upCols,down+e*stride*downOwners,
                                                down+(P+e)*stride*downOwners,(n+255)/256);
        }
    }
    template<bool Traced>
    __aicore__ void prepare(unsigned e,unsigned expertStart,unsigned row,unsigned n,unsigned col,unsigned owners,
        __gm__ int32_t* dots,__gm__ int8_t* codes,__gm__ int32_t* complete,
        const StageTrace<Traced>* tr,Stage sample,bool& seen) const {
        const unsigned owner=2*col+get_subblockid();
        const unsigned shards=activationShards(n,owners);
        if(owner>=shards)return;
        const unsigned lo=row+n*owner/shards,hi=row+n*(owner+1)/shards;
        // A source-ordered FC2 wave may straddle two original FC1 M blocks.
        for(unsigned b=(lo-expertStart)/256;b<=(hi-1-expertStart)/256;++b)
            wait(up+(e*stride+b)*upCols,upCols);
        if constexpr(Traced)if(!seen)tr->begin(sample);
        PipeBarrier<PIPE_MTE3>();
        Simt::VF_CALL<activation<H>>(Simt::Dim3{T},dots+uint64_t(lo)*H,pairs+2*lo,channel,inputScale+lo,
                                    smooth,codes+uint64_t(lo)*I,outputScale+lo,hi-lo,0U,1U);
        // VF_CALL is issued on V. Wait on the issuing AIV before S releases
        // the codes to FC2 and permits it to overwrite these FC1 output rows.
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        if constexpr(Traced)if(!seen){tr->end(sample);seen=true;}
        publish(complete+owner);
    }
#endif
};
} // namespace G64
