// Replay the production FC2 -> Combine -> ReturnUDMA window on one 16-peer host.
// The packets still represent all four EP64 source hosts; no RoCE is simulated.
#include "kernel.cpp"
namespace G64 {
template<bool Wave,bool Trace>
__mix__(1,2) __global__ __aicore__ void mega_moe_g64_tail_replay(GM_ADDR heap,GM_ADDR tmp,GM_ADDR w,GM_ADDR m,
    GM_ADDR ch,GM_ADDR marks,GM_ADDR window,Shape c,unsigned epoch){
#ifdef __NPU_DEVICE__
    InitSocState();const StageTrace<Trace> trace(marks);const unsigned block=GetBlockIdx();
#ifdef __DAV_C310_VEC__
    const unsigned lane=3*(block/GetTaskRation())+1+GetSubBlockIdx();
    if(!block)WriteGmBypassDCache((__gm__ uint32_t*)heap,epoch);
    PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();SyncAll<true>();
    if(block<16 && block!=c.rank){
        auto* flag=heap+512+c.rank*512;
        aclshmemx_udma_qp_put_nbi<uint8_t,PIPE_S,ACLSHMEMX_UDMA_OP_CONFIG_SO>(flag,heap,nullptr,32,block,0);
        aclshmemx_udma_qp_quiet(block,0);
        auto* ready=(__gm__ uint32_t*)(heap+512+block*512);const auto start=GetSystemCycle();
        while(ReadGmBypassDCache(ready)!=epoch){if(GetSystemCycle()-start>20000000000ULL)trap();}
    }
#else
    const unsigned lane=3*block;
#endif
    SyncAll<false>();
    auto* stamp=(__gm__ int64_t*)window+2*lane;WriteGmBypassDCache(stamp,GetSystemCycle());
    fc2Return<32,true,Wave>(heap,tmp,w,m,ch,c,epoch,trace);
    SyncAll<false>();WriteGmBypassDCache(stamp+1,GetSystemCycle());
#endif
}
}
#ifndef __NPU_DEVICE__
extern "C" void g64_tail_layout(G64::Shape c,uint64_t* size){
    G64::Layout l(c);G64::GatewayLayout g(c);
    uint64_t s[]={l.scratch,g.hostReturns+64*g.returnStride,l.bins,l.starts,l.rows,l.inverse,l.a2,l.s2,l.dots,
        g.send,g.hostReturns,g.returnStride};for(unsigned i=0;i<12;++i)size[i]=s[i];
}
#endif
extern "C" void g64_tail_launch(void* st,uint8_t** p,G64::Shape c,unsigned epoch,bool wave,bool trace){
#define TAIL_ARGS p[0],p[1],p[2],p[3],p[4],p[5],p[6],c,epoch
    if(wave){
        if(trace)G64::mega_moe_g64_tail_replay<true,true><<<c.cores,nullptr,st>>>(TAIL_ARGS);
        else G64::mega_moe_g64_tail_replay<true,false><<<c.cores,nullptr,st>>>(TAIL_ARGS);
    }else{
        if(trace)G64::mega_moe_g64_tail_replay<false,true><<<c.cores,nullptr,st>>>(TAIL_ARGS);
        else G64::mega_moe_g64_tail_replay<false,false><<<c.cores,nullptr,st>>>(TAIL_ARGS);
    }
#undef TAIL_ARGS
}
