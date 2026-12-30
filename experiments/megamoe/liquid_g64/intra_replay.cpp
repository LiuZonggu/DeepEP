// Transport-only diagnostic. All offsets refer to registered symmetric memory.
#include "kernel.cpp"
namespace G64 {
#ifdef __DAV_C310_VEC__
__aicore__ inline void signalPeer(GM_ADDR base,unsigned slot,unsigned me,unsigned peer){
    aclshmemx_udma_qp_put_nbi<uint8_t,PIPE_S,ACLSHMEMX_UDMA_OP_CONFIG_SO>(
        base+512*(1+slot*16+me),base,nullptr,32,peer,0);
    aclshmemx_udma_qp_quiet(peer,0);
}
__aicore__ inline void waitPeer(GM_ADDR base,unsigned slot,unsigned peer,unsigned epoch){
    auto* flag=(__gm__ uint32_t*)(base+512*(1+slot*16+peer));
    const uint64_t start=GetSystemCycle();
    while(ReadGmBypassDCache(flag)!=epoch){if(GetSystemCycle()-start>20000000000ULL)trap();}
}
__simt_vf__ __aicore__ LAUNCH_BOUND(T) inline void verifyRows(GM_ADDR dst,__gm__ uint32_t* spec,unsigned count,
    __gm__ uint32_t* errors,unsigned v){
    unsigned t=Simt::GetThreadIdx<0>(),bad=0;
    for(unsigned i=v;i<count;i+=56){
        auto* p=spec+4*i;auto* data=(__gm__ uint32_t*)(dst+p[1]);
        const unsigned tag=(p[3]<<25)+p[0]/4;
        for(unsigned j=t;j<p[2]/4;j+=T)bad+=asc_ldcg(data+j)!=tag+j;
    }
    bad=Simt::WarpReduceAddSync(bad);if(t%32==0)asc_stcg(errors+v*8+t/32,bad);
    Simt::ThreadFence();
}
#endif
// mode 0/1: fixed/packed return; mode 2/3: full dispatch PUT / metadata PUT then selective GET.
__mix__(0,1) __global__ __aicore__ void local_exchange(GM_ADDR base,GM_ADDR ptr,GM_ADDR tasks,GM_ADDR pack,
    GM_ADDR marks,unsigned nrPack,unsigned region,unsigned me,unsigned mode,unsigned epoch){
#ifdef __DAV_C310_VEC__
    InitSocState();unsigned v=GetBlockIdx();auto* time=(__gm__ int64_t*)marks+v*8;
    auto* offsets=(__gm__ uint32_t*)ptr;auto* cmd=(__gm__ uint32_t*)tasks;
    auto* src=base+32768;auto* dst=src+region;
    if(!v)WriteGmBypassDCache((__gm__ uint32_t*)base,epoch);
    PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();SyncAll<true>();
    if(v<16 && v!=me){signalPeer(base,0,me,v);waitPeer(base,0,v,epoch);}
    SyncAll<true>();WriteGmBypassDCache(time,GetSystemCycle());
    for(unsigned step=0;step<(mode==3?2U:1U);++step){
        if(step)WriteGmBypassDCache(time+7,GetSystemCycle());
        if(v<16 && v!=me){
            auto begin=offsets[step*17+v],end=offsets[step*17+v+1];
            for(unsigned i=begin;i<end;++i){
                auto* p=cmd+3*i;unsigned from=p[0],to=p[1],size=p[2];
                if(step)aclshmemx_udma_qp_get_nbi<uint8_t,PIPE_S,relaxed>(dst+to,src+from,nullptr,size,v,0);
                else aclshmemx_udma_qp_put_nbi<uint8_t,PIPE_S,relaxed>(dst+to,src+from,nullptr,size,v,0);
            }
            if(step)aclshmemx_udma_qp_quiet(v,0); // GET data must be ready before acknowledging reuse
            signalPeer(base,step+1,me,v);WriteGmBypassDCache(time+1+2*step,GetSystemCycle());
            waitPeer(base,step+1,v,epoch);WriteGmBypassDCache(time+2+2*step,GetSystemCycle());
        }
        SyncAll<true>();
    }
    WriteGmBypassDCache(time+5,GetSystemCycle());
    if(mode==0){
        auto* list=(__gm__ uint32_t*)pack;
        for(unsigned j=v;j<nrPack;j+=56)copyBytes(dst+list[2*j+1],dst+list[2*j],H+64);
    }
    PipeBarrier<PIPE_ALL>();WriteGmBypassDCache(time+6,GetSystemCycle());
#endif
}
__mix__(0,1) __global__ __aicore__ void local_check(GM_ADDR dst,GM_ADDR spec,GM_ADDR errors,unsigned count){
#ifdef __DAV_C310_VEC__
    InitSocState();Simt::VF_CALL<verifyRows>(Simt::Dim3{T},dst,(__gm__ uint32_t*)spec,count,(__gm__ uint32_t*)errors,GetBlockIdx());
#endif
}
}
extern "C" void local_exchange_launch(void* st,uint8_t** p,unsigned n,unsigned region,unsigned me,unsigned mode,unsigned epoch){
    G64::local_exchange<<<56,nullptr,st>>>(p[0],p[1],p[2],p[3],p[4],n,region,me,mode,epoch);
}
extern "C" void local_check_launch(void* st,uint8_t* dst,uint8_t* spec,uint8_t* errors,unsigned count){
    G64::local_check<<<56,nullptr,st>>>(dst,spec,errors,count);
}
