// Physical-device regression for the ordinary (untraced) FC1 -> SwiGLUQuant -> FC2 handoff.
#include "gmm.hpp"

namespace G64 {
__mix__(1,2) __global__ __aicore__ void replayActivationHandoff(
    GM_ADDR x, GM_ADDR xs, GM_ADDR rows, GM_ADDR starts, GM_ADDR w1, GM_ADDR meta1, GM_ADDR channels,
    GM_ADDR w2, GM_ADDR meta2, GM_ADDR smooth, GM_ADDR codes, GM_ADDR scales, GM_ADDR dots,
    GM_ADDR completed, GM_ADDR inputSeals, unsigned fc1Only, unsigned weights, unsigned stride){
#ifdef __NPU_DEVICE__
    InitSocState();
    StageTrace<false> trace(nullptr);
    auto* bounds=reinterpret_cast<__gm__ uint32_t*>(starts);
    auto* flags=reinterpret_cast<__gm__ int32_t*>(completed);
    auto* accum=reinterpret_cast<__gm__ int32_t*>(dots);
    ActivationTiles flow{flags,flags+P*stride*ActivationTiles::upCols,reinterpret_cast<__gm__ uint32_t*>(rows),
        reinterpret_cast<__gm__ float*>(channels),reinterpret_cast<__gm__ float*>(xs),
        reinterpret_cast<__gm__ float*>(smooth),reinterpret_cast<__gm__ float*>(scales),stride};
    auto* needs=reinterpret_cast<__gm__ uint32_t*>(inputSeals);
    TileSeals seals{needs,needs+P*stride,stride,1};
#ifdef __DAV_C310_VEC__
    flow.reset(bounds,GetBlockIdx(),56);
    PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();
#endif
    SyncAll<false>();
    // The normal EP64 entry reserves eight groups for the input gateway.
    if(GetBlockIdx()/GetTaskRation()>=8)
        Project<H,2*I,-1,true,false>(reinterpret_cast<__gm__ int8_t*>(x),w1,meta1,bounds,accum,P,20,
                                     nullptr,weights&3,seals,&trace,flow);
    if(!fc1Only){
        nextProjection();
        Project<I,H>(reinterpret_cast<__gm__ int8_t*>(codes),w2,meta2,bounds,accum,P,28,
                     nullptr,weights>>2,{},&trace,flow);
    }
    SyncAll<false>();
#endif
}
}
extern "C" void g64_activation_replay(void* stream,uint8_t** p,unsigned fc1Only,unsigned weights,unsigned stride){
    G64::replayActivationHandoff<<<28,nullptr,stream>>>(p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7],p[8],
                                                        p[9],p[10],p[11],p[12],p[13],p[14],fc1Only,weights,stride);
}
