#pragma once
#include "layout.hpp"
#ifdef __DAV_C310_VEC__
#include "shmem.h"
namespace G64 {
// Case4 topology: one gateway per device index. Peers translate symmetric
// offsets in the SDK; a single AIV owns each QP until its commit completes.
static_assert(ACLSHMEM_UDMA_SUPPORTED && !ACLSHMEM_RELAY_SUPPORTED,"EP64 requires direct intra-host UDMA");
inline constexpr aclshmemx_udma_op_config_t relaxed{1U,0U,0U,ACLSHMEMX_UDMA_ODR_RO};
struct Gateway {
    GM_ADDR base;
    GatewayLayout l;
    Shape c;
    unsigned v;
    template<bool Traced>
    __aicore__ void earlyReturn(const StageTrace<Traced>& trace) const {
        const unsigned peer=l.peer(2,c.rank,v);
        trace.begin(Stage::ReturnUDMAFirst);unsigned bytes=0;
        for(unsigned h=0;h<2;++h){
            auto part=l.transfer(2,c.rank,v,h,c.bs,0);
            if(peer==c.rank)copyBytes(base+part.dst,base+part.src,part.len);
            else aclshmemx_udma_qp_put_nbi<uint8_t,PIPE_S,relaxed>(
                base+part.dst,base+part.src,nullptr,part.len,peer,0);
            bytes+=part.len;
        }
        if(peer!=c.rank)aclshmemx_udma_qp_quiet(peer,0);
        trace.end(Stage::ReturnUDMAFirst);trace.bytes(Stage::ReturnUDMAFirst,bytes);
    }
    template<bool Traced>
    __aicore__ void exchange(unsigned phase,unsigned epoch,const StageTrace<Traced>& trace,unsigned first=0) const {
        using namespace AscendC;
        PipeBarrier<PIPE_ALL>(); DataSyncBarrier<MemDsbT::DDR>(); SyncAll<true>();
        const bool local=l.local(phase);
        const unsigned me=local?c.rank%16:c.rank/16;
        if(v<(local?16:4)){
            const auto transfer=Stage(unsigned(Stage::DispatchRoCE)+phase);
            const auto wait=Stage(unsigned(Stage::WaitDispatchRoCE)+phase);
            trace.begin(transfer);
            const unsigned peer=l.peer(phase,c.rank,v);
            auto* ub=reinterpret_cast<__ubuf__ uint8_t*>(1024);
            unsigned dataBytes=0;
            for(unsigned h=first;h<(phase==2?4U:1U);++h){
                const unsigned live=phase==3?ReadGmBypassDCache((__gm__ uint32_t*)(base+l.send+v*l.packedStride)+c.bs):0;
                const auto part=l.transfer(phase,c.rank,v,h,c.bs,live);
                if constexpr(Traced)dataBytes+=part.len;
                if(v==me)copyBytes(base+part.dst,base+part.src,part.len);
                else if(local)aclshmemx_udma_qp_put_nbi<uint8_t,PIPE_S,relaxed>(
                    base+part.dst,base+part.src,nullptr,part.len,peer,0);
                else aclshmemx_roce_qp_put_nbi<uint8_t>(base+part.dst,base+part.src,ub,part.len,peer,1,7);
            }
            if(v!=me){
                auto* sig=base+l.flags+(phase*16+me)*512;
                if(local){
                    aclshmemx_udma_qp_put_nbi<uint8_t,PIPE_S,ACLSHMEMX_UDMA_OP_CONFIG_SO>(
                        sig,base,nullptr,32,peer,0);
                    aclshmemx_udma_qp_quiet(peer,0);
                }else{
                    aclshmemx_roce_qp_put_nbi<uint8_t>(sig,base,ub,4,peer,1,7);
                    aclshmemx_roce_qp_quiet<uint8_t>(peer,1,ub,7);
                }
                trace.end(transfer);
                trace.begin(wait);
                auto* flag=(__gm__ uint32_t*)(base+l.flags+(phase*16+v)*512);
                const uint64_t start=GetSystemCycle();
                while(ReadGmBypassDCache(flag)!=epoch){if(GetSystemCycle()-start>60000000000ULL)trap();}
                trace.end(wait);
            }else trace.end(transfer);
            trace.bytes(transfer,dataBytes);
        }
        SyncAll<true>();
    }
};
}
#endif
