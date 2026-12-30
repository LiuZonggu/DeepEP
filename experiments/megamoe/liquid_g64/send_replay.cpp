// Transport-only real-UDMA test. Each sending AIV folds a local token, then checks the peer's write.
#include "kernel.cpp"
namespace G64 {
#ifdef __DAV_C310_VEC__
__simt_callee__ inline uint32_t wordTag(unsigned from,unsigned to,unsigned epoch,unsigned word){
    return 0x51ab31U*epoch+0x173405U*from+0x24a51U*to+17U*word;
}
template<bool Init>
__simt_vf__ __aicore__ LAUNCH_BOUND(T) inline void sendCheckWords(__gm__ uint32_t* src,__gm__ uint32_t* dst,
    __gm__ uint32_t* errors,unsigned me,unsigned peer,unsigned epoch,unsigned words,bool live){
    unsigned t=Simt::GetThreadIdx<0>(),bad=0;
    for(unsigned j=t;j<words;j+=T){
        if constexpr(Init){asc_stcg(src+j,wordTag(me,peer,epoch,j));asc_stcg(dst+j,0xd15ea5edU);}
        else bad+=asc_ldcg(dst+j)!=(live?wordTag(peer,me,epoch,j):0xd15ea5edU);
    }
    if constexpr(!Init){bad=Simt::WarpReduceAddSync(bad);if(t%32==0)asc_stcg(errors+t/32,bad);}
    Simt::ThreadFence();
}
#endif
__mix__(0,1) __global__ __aicore__ void sendWorkReplay(GM_ADDR heap,GM_ADDR wire,GM_ADDR ids,GM_ADDR y,GM_ADDR marks,
    GM_ADDR errors,unsigned me,unsigned epoch,unsigned bytes,unsigned maxBytes,bool deferred){
#ifdef __DAV_C310_VEC__
    InitSocState();const unsigned v=GetBlockIdx();
    Shape c{64,me,16,16,8};GatewayLayout l(c);Gateway gw{heap,l,c,v};
    auto* rec=(__gm__ int64_t*)marks+10*v;
    auto* src=heap+32768+uint64_t(v)*maxBytes;
    auto* recv=heap+32768+(16U+v)*uint64_t(maxBytes);
    auto* remote=heap+32768+(16U+me)*uint64_t(maxBytes);
    auto* err=(__gm__ uint32_t*)errors+v*8;
    const bool live=(me+v+(epoch-1)/2)%7!=0;
    if(!v)WriteGmBypassDCache((__gm__ uint32_t*)heap,epoch);
    Simt::VF_CALL<sendCheckWords<true>>(Simt::Dim3{T},(__gm__ uint32_t*)src,(__gm__ uint32_t*)recv,
                                        err,me,v,epoch,bytes/4,live);
    PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();SyncAll<true>();
    auto flag=[&](unsigned bank,unsigned lane) __aicore__ {return heap+4096+bank*8192+lane*512;};
    if(v!=me){
        gw.postEpoch(true,flag(0,me),v);gw.acquireEpoch(flag(0,v),epoch);
        WriteGmBypassDCache(rec,GetSystemCycle());
        if(live)aclshmemx_udma_qp_put_nbi<uint8_t,PIPE_S,relaxed>(remote,src,nullptr,bytes,v,0);
        gw.postEpoch(true,flag(1,me),v);
        WriteGmBypassDCache(rec+1,GetSystemCycle());
        if(!deferred){
            WriteGmBypassDCache(rec+2,GetSystemCycle());gw.drainQueue(true,v);WriteGmBypassDCache(rec+3,GetSystemCycle());
        }
    }
    WriteGmBypassDCache(rec+4,GetSystemCycle());
    Simt::VF_CALL<foldPlan<true>>(Simt::Dim3{T},wire,l.packedStride,l.header,(__gm__ int32_t*)ids,(__gm__ bfloat16_t*)y,c,v,15U);
    PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();WriteGmBypassDCache(rec+5,GetSystemCycle());
    if(v!=me){
        gw.acquireEpoch(flag(1,v),epoch);
        Simt::VF_CALL<sendCheckWords<false>>(Simt::Dim3{T},(__gm__ uint32_t*)src,(__gm__ uint32_t*)recv,
                                             err,me,v,epoch,bytes/4,live);
        PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();
        WriteGmBypassDCache(rec+6,GetSystemCycle());gw.postEpoch(true,flag(2,me),v);
        gw.acquireEpoch(flag(2,v),epoch);WriteGmBypassDCache(rec+7,GetSystemCycle());
        WriteGmBypassDCache(rec+8,GetSystemCycle());gw.drainQueue(true,v);WriteGmBypassDCache(rec+9,GetSystemCycle());
    }
#endif
}
}
extern "C" void send_work_replay(void* stream,uint8_t** p,unsigned rank,unsigned epoch,unsigned bytes,unsigned cap,bool deferred){
    G64::sendWorkReplay<<<16,nullptr,stream>>>(p[0],p[1],p[2],p[3],p[4],p[5],rank,epoch,bytes,cap,deferred);
}
