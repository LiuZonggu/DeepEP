#pragma once
#include <kernel_operator.h>

namespace G64 {
// One invocation per slot and hardware lane. The host obtains the ABI names
// from the same list; no tile-sized buffer and no timestamps in the normal kernel.
#define G64_STAGE_LIST(X) X(Publish) \
    X(DispatchRoCE) \
    X(DispatchUDMA) \
    X(ReturnUDMA) \
    X(ReturnRoCE) \
    X(WaitDispatchRoCE) \
    X(WaitDispatchUDMA) \
    X(WaitReturnUDMA) \
    X(WaitReturnRoCE) \
    X(ReadMetadata) \
    X(BuildRoutes) \
    X(GatherRows) \
    X(WaitDispatch) \
    X(RoutedFC1) \
    X(WaitFC1) \
    X(SwiGLUQuant) \
    X(WaitActivation) \
    X(FC2) \
    X(WaitFC2) \
    X(CombineQuant) \
    X(ReturnDirectory) \
    X(PackReturn) \
    X(FoldBF16) \
    X(FC2Tail) \
    X(WaitFC2Tail) \
    X(CombineTail) \
    X(ReturnUDMAFirst) \
    X(DirectDirectory) \
    X(InputMetaRoCE) X(WaitInputMetaRoCE) X(InputMetaUDMA) X(WaitInputMetaUDMA) \
    X(InputPlan) X(InputGrant) X(InputTailGrant) \
    X(InputTailRoCE) X(WaitInputTailRoCE) X(InputTailUDMA) X(WaitInputTailUDMA) \
    X(InputStream) X(FirstEarlySeal) X(FirstLateSeal) X(FC1FirstTile) X(InputCredit) X(ReturnCredit) X(InputNetDrain) X(LocalHeadGet) X(LocalTailGet) X(InputCreditPost) X(SendFoldPlan) X(PackAfterCredit) X(PutDrainUDMA) X(PutDrainRoCE) \
    X(ProjectionJoin) X(ActHeadBlock) X(ActTailBlock) X(DownHeadBlock) X(DownTailBlock) \
    X(FoldHost0) X(FoldHost1) X(FoldHost2) X(FoldHost3) X(FoldSplit) X(FoldFirstWrite) X(FoldLastWrite) X(FoldDrain) \
    X(ReturnUDMAHead) X(ReturnRoCEHead) X(GatewayHeadReady) X(GatewayTailReady) \
    X(FoldHeadHost0) X(FoldHeadHost1) X(FoldHeadHost2) X(FoldHeadHost3) X(FoldHeadWrites) X(FoldTailWrites) \
    X(ReturnUDMATailFirst) X(FoldWaitQuietUDMA)
#define G64_STAGE_ENUM(s) s,
enum class Stage : unsigned { G64_STAGE_LIST(G64_STAGE_ENUM) Count };
#undef G64_STAGE_ENUM

// Each slot holds start/end device cycles and (gateway transfers only) data bytes.
constexpr unsigned TraceWords=3;
template<bool Enabled>
struct StageTrace {
    __gm__ int64_t* row;
    __aicore__ explicit StageTrace(GM_ADDR base) {
        if constexpr(Enabled){
            const unsigned block=AscendC::GetBlockIdx();
#ifdef __DAV_C310_VEC__
            const unsigned lane=3*(block/AscendC::GetTaskRation())+1+AscendC::GetSubBlockIdx();
#else
            const unsigned lane=3*block;
#endif
            row=(__gm__ int64_t*)base+TraceWords*unsigned(Stage::Count)*lane;
        }
    }
    __aicore__ inline void begin(Stage s) const {
        if constexpr(Enabled)AscendC::WriteGmBypassDCache(row+TraceWords*unsigned(s),AscendC::GetSystemCycle());
    }
    __aicore__ inline void bytes(Stage s,unsigned n) const {
        if constexpr(Enabled)AscendC::WriteGmBypassDCache(row+TraceWords*unsigned(s)+2,int64_t(n));
    }
    __aicore__ inline void transfer(Stage s,unsigned bytes,unsigned puts) const {
        if constexpr(Enabled)AscendC::WriteGmBypassDCache(row+TraceWords*unsigned(s)+2,(int64_t(puts)<<32)|bytes);
    }
    __aicore__ inline void end(Stage s) const {
        if constexpr(Enabled){
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::WriteGmBypassDCache(row+TraceWords*unsigned(s)+1,AscendC::GetSystemCycle());
        }
    }
};
}
