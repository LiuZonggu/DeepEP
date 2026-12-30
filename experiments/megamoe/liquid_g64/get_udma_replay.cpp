// One 16-peer node replays the original source positions from all four EP64 hosts.
#include "kernel.cpp"
namespace G64 {
template<bool Masks>
__mix__(1,2) __global__ __aicore__ void replayInputUDMA(GM_ADDR heap,GM_ADDR scratch,GM_ADDR ids,GM_ADDR stamps,Shape c){
#ifdef __DAV_C310_VEC__
    InitSocState();
    const unsigned v=GetBlockIdx(),me=c.rank%16,m=2*c.cores;
    Layout work(c);work.inputMap=0;work.inputCount=align(64*c.capacity*4);work.getMasks=work.inputCount+512;
    GatewayLayout layout(c);
    InputGateway input{{heap,layout,c,v},scratch,work};
    auto* tick=(__gm__ int64_t*)stamps+4*v;
    SyncAll<true>();WriteGmBypassDCache(tick,GetSystemCycle());
    for(unsigned source=v;source<64;source+=m)
        input.planOrder<false,Masks>(source,c.rank/16,(__gm__ int32_t*)ids+source*c.bs*K);
    PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();SyncAll<true>();
    WriteGmBypassDCache(tick+1,GetSystemCycle());
    if(v<16 && v!=me)for(unsigned wave=0;wave<2;++wave){
        input.issueGets(c.rank/16,v,wave,Masks);
        for(unsigned h=0;h<4;++h)if(h!=c.rank/16)input.issueGets(h,v,wave,Masks);
        aclshmemx_udma_qp_quiet(v,0);
    }
    WriteGmBypassDCache(tick+2,GetSystemCycle());
    SyncAll<true>();
#endif
    SyncAll<false>();
}
}
extern "C" void g64_local_get_replay(void* stream,uint8_t* heap,uint8_t* tmp,uint8_t* ids,uint8_t* ticks,G64::Shape shape,bool masks){
    if(masks)G64::replayInputUDMA<true><<<shape.cores,nullptr,stream>>>(heap,tmp,ids,ticks,shape);
    else G64::replayInputUDMA<false><<<shape.cores,nullptr,stream>>>(heap,tmp,ids,ticks,shape);
}

#ifndef __NPU_DEVICE__
extern "C" void g64_get_window(G64::Shape c,uint64_t* fields){
    G64::GatewayLayout g(c);
    fields[0]=g.publish;fields[1]=g.hostInputs;fields[2]=g.inputs;
}
#endif
