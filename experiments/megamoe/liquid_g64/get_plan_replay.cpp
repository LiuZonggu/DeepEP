// Device A/B of route planning plus both input waves. Capture the exact GET
// arguments locally so all 64 logical ranks can be checked on a single NPU.
#include "kernel.cpp"
namespace G64 {
#ifdef __DAV_C310_VEC__
struct RecordGet {
    __gm__ uint32_t* out;
    unsigned* count;
    __aicore__ void operator()(unsigned t,unsigned pos,unsigned rows) const {
        WriteGmBypassDCache(out+1+(*count)++,(rows<<20)|(pos<<10)|t);
    }
};
#endif
template<bool Masks>
__mix__(1,2) __global__ __aicore__ void replayGetPlan(GM_ADDR ids,GM_ADDR work,GM_ADDR records,GM_ADDR stamps,Shape c){
#ifdef __DAV_C310_VEC__
    InitSocState();
    const unsigned v=GetBlockIdx();
    Layout l(c);l.inputMap=0;l.inputCount=align(64*c.capacity*4);l.getMasks=l.inputCount+512;
    InputGateway input{{nullptr,GatewayLayout(c),c,v},work,l};
    auto* ticks=(__gm__ int64_t*)stamps+4*v;
    SyncAll<true>();WriteGmBypassDCache(ticks,GetSystemCycle());
    for(unsigned source=v;source<64;source+=2*c.cores)
        input.planOrder<false,Masks>(source,c.rank/16,(__gm__ int32_t*)ids+source*c.bs*K);
    PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();SyncAll<true>();
    WriteGmBypassDCache(ticks+1,GetSystemCycle());
    if(v<16 && v!=c.rank%16){
        for(unsigned wave=0;wave<2;++wave)for(unsigned j=0;j<4;++j){
            unsigned h=(c.rank/16+j)%4,source=16*h+v;
            auto* out=(__gm__ uint32_t*)records+(source*2+wave)*(c.capacity+1);
            unsigned n=0;
            const RecordGet emit{out,&n};
            if constexpr(Masks)input.maskedGets(source,wave,emit);
            else input.scannedGets(source,wave,emit);
            WriteGmBypassDCache(out,n);
        }
    }
    WriteGmBypassDCache(ticks+2,GetSystemCycle());
    SyncAll<true>();
#endif
    SyncAll<false>();
}
}
extern "C" void g64_get_plan_replay(void* stream,uint8_t* ids,uint8_t* tmp,uint8_t* records,uint8_t* stamps,G64::Shape c,bool masks){
    if(masks)G64::replayGetPlan<true><<<c.cores,nullptr,stream>>>(ids,tmp,records,stamps,c);
    else G64::replayGetPlan<false><<<c.cores,nullptr,stream>>>(ids,tmp,records,stamps,c);
}
