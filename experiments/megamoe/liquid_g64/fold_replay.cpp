#include "kernel.cpp"
namespace G64 {
template<bool Planned>
__mix__(0,1) __global__ __aicore__ void fold_replay(GM_ADDR wire,GM_ADDR ids,GM_ADDR y,Shape c){
#ifdef __DAV_C310_VEC__
    InitSocState();GatewayLayout g(c);
    if constexpr(Planned)Simt::VF_CALL<foldPlan<true>>(Simt::Dim3{T},wire,g.packedStride,g.header,
        (__gm__ int32_t*)ids,(__gm__ bfloat16_t*)y,c,GetBlockIdx(),15U);
    else Simt::VF_CALL<fold<true>>(Simt::Dim3{T},wire,g.packedStride,g.header,
        (__gm__ int32_t*)ids,(__gm__ bfloat16_t*)y,c,GetBlockIdx());
#endif
}
}
extern "C" void g64_fold_replay(void* stream,uint8_t* wire,uint8_t* ids,uint8_t* y,G64::Shape c,bool planned){
    if(planned)G64::fold_replay<true><<<2*c.cores,nullptr,stream>>>(wire,ids,y,c);
    else G64::fold_replay<false><<<2*c.cores,nullptr,stream>>>(wire,ids,y,c);
}
