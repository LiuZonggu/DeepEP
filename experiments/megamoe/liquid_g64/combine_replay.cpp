// Optional single-device replay of the actual EP64 Combine VFs. No network is started.
#include "kernel.cpp"
namespace G64 {
template<bool Live>
__mix__(0,1) __global__ __aicore__ void combine_replay(GM_ADDR dest,GM_ADDR ids,GM_ADDR weights,GM_ADDR inverse,
    GM_ADDR pairs,GM_ADDR dots,GM_ADDR xs,GM_ADDR channel,Shape c,unsigned nr){
#ifdef __DAV_C310_VEC__
    InitSocState();
    const unsigned v=GetBlockIdx(),stride=GatewayLayout(c).returnStride;
    if constexpr(Live)Simt::VF_CALL<combineHits<true>>(Simt::Dim3{T},(__gm__ uint64_t*)dest,(__gm__ int32_t*)ids,
        (__gm__ float*)weights,(__gm__ uint32_t*)inverse,(__gm__ uint32_t*)pairs,(__gm__ int32_t*)dots,
        (__gm__ float*)xs,(__gm__ float*)channel,uint64_t(0),stride,c,v,nr,2*c.cores,(__gm__ uint32_t*)nullptr);
    else Simt::VF_CALL<combine<true>>(Simt::Dim3{T},(__gm__ uint64_t*)dest,(__gm__ int32_t*)ids,
        (__gm__ float*)weights,(__gm__ uint32_t*)inverse,(__gm__ int32_t*)dots,(__gm__ float*)xs,
        (__gm__ float*)channel,uint64_t(0),stride,c,v,(__gm__ uint32_t*)nullptr);
#endif
}
}
extern "C" void g64_combine_replay(void* stream,uint8_t** p,G64::Shape c,unsigned nr,bool live){
#define REPLAY_ARGS p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7],c,nr
    if(live)G64::combine_replay<true><<<2*c.cores,nullptr,stream>>>(REPLAY_ARGS);
    else G64::combine_replay<false><<<2*c.cores,nullptr,stream>>>(REPLAY_ARGS);
#undef REPLAY_ARGS
}
