#pragma once
#include "layout.hpp"
#ifdef __DAV_C310_VEC__
#include "shmem.h"
namespace G64 {
// Case4 topology: one gateway per device index. Peers translate symmetric
// offsets in the SDK; a single AIV owns each QP until its commit completes.
inline constexpr aclshmemx_udma_op_config_t relaxed{1U,0U,0U,ACLSHMEMX_UDMA_ODR_RO};
struct Gateway {
    GM_ADDR base;
    GatewayLayout l;
    Shape c;
    unsigned v;
    __aicore__ void exchange(unsigned phase,unsigned epoch) const {
        using namespace AscendC;
        PipeBarrier<PIPE_ALL>(); DataSyncBarrier<MemDsbT::DDR>(); SyncAll<true>();
        const bool local=phase==1||phase==2;
        const unsigned me=local?c.rank%16:c.rank/16;
        if(v<(local?16:4)){
            const unsigned peer=local?16*(c.rank/16)+v:16*v+c.rank%16;
            const unsigned stride=phase<2?l.inputStride:l.returnStride;
            auto* ub=reinterpret_cast<__ubuf__ uint8_t*>(1024);
            for(unsigned h=0;h<(phase==2?4U:1U);++h){
                const uint64_t src=phase==0?l.publish:phase==1?l.hostInputs:
                    phase==2?l.send+(v*4+h)*stride:l.hostReturns+v*16*stride;
                const uint64_t dst=phase==0?l.hostInputs+me*stride:phase==1?l.inputs+me*4*stride:
                    phase==2?l.hostReturns+(h*16+me)*stride:l.returns+me*16*stride;
                const unsigned len=phase==0?l.packet(c.bs):phase==1?4*stride:
                    phase==2?c.bs*(H+64):16*stride;
                if(v==me)copyBytes(base+dst,base+src,len);
                else if(local)aclshmemx_udma_qp_put_nbi<uint8_t,PIPE_S,relaxed>(
                    base+dst,base+src,nullptr,len,peer,0);
                else aclshmemx_roce_qp_put_nbi<uint8_t>(base+dst,base+src,ub,len,peer,1,7);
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
                auto* flag=(__gm__ uint32_t*)(base+l.flags+(phase*16+v)*512);
                const uint64_t start=GetSystemCycle();
                while(ReadGmBypassDCache(flag)!=epoch){if(GetSystemCycle()-start>60000000000ULL)trap();}
            }
        }
        SyncAll<true>();
    }
};
}
#endif
