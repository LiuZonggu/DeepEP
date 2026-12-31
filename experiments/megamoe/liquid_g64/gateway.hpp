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
    __aicore__ uint64_t returnThird() const {
        return c.directReturn?l.finalPacket(v,c.rank/16):l.packedSend+v*l.packedStride;
    }
    __aicore__ unsigned putLive(__gm__ uint32_t* map,unsigned peer,unsigned h,unsigned begin,unsigned end,unsigned* puts=nullptr) const {
        if(peer==c.rank)return 0; // Combine wrote directly into this gateway's outgoing packet.
        auto* slots=map+2*(16*h+v)*c.bs;
        unsigned bytes=0,from=0,to=0,len=0;
        for(unsigned t=begin;t<=end;++t){
            unsigned src=t<end?AscendC::ReadGmBypassDCache(slots+2*t):~0U;
            if(src==~0U && t<end)continue;
            unsigned dst=t<end?AscendC::ReadGmBypassDCache(slots+2*t+1):0;
            if(len && (src!=from+len || dst!=to+len || t==end)){
                aclshmemx_udma_qp_put_nbi<uint8_t,PIPE_S,relaxed>(base+to,base+from,nullptr,len,peer,0);
                if(puts)++*puts;
                bytes+=len;len=0;
            }
            if(t<end){if(!len){from=src;to=dst;}len+=H+64;}
        }
        return bytes;
    }
    // HNS_1825 orders the trailing epoch WQE after the payload on this very QP.
    // UDMA uses an SO marker after the RO writes. A return from post is not a CQE.
    __aicore__ void postEpoch(bool local,GM_ADDR dst,unsigned peer) const {
        if(local)aclshmemx_udma_qp_put_nbi<uint8_t,PIPE_S,ACLSHMEMX_UDMA_OP_CONFIG_SO>(dst,base,nullptr,32,peer,0);
        else aclshmemx_roce_qp_put_nbi<uint8_t>(dst,base,reinterpret_cast<__ubuf__ uint8_t*>(1024),4,peer,1,7);
    }
    __aicore__ void drainQueue(bool local,unsigned peer) const {
        if(local)aclshmemx_udma_qp_quiet(peer,0);
        else aclshmemx_roce_qp_quiet<uint8_t>(peer,1,reinterpret_cast<__ubuf__ uint8_t*>(1024),7);
    }
    __aicore__ void waitEpoch(GM_ADDR addr,unsigned epoch) const {
        const auto t=AscendC::GetSystemCycle();
        while(AscendC::ReadGmBypassDCache((__gm__ uint32_t*)addr)!=epoch)
            if(AscendC::GetSystemCycle()-t>60000000000ULL)trap();
    }
    __aicore__ void acquireEpoch(GM_ADDR addr,unsigned epoch) const {
        waitEpoch(addr,epoch);
        AscendC::DataSyncBarrier<MemDsbT::DDR>();
    }
    // Non-blocking observation of a host's return commit; the caller issues the
    // DDR visibility barrier once per newly observed host before reading rows.
    __aicore__ bool returnCommitObserved(unsigned h,unsigned epoch,bool head=false) const {
        return AscendC::ReadGmBypassDCache((__gm__ uint32_t*)(base+l.returnCommit(h,head)))==epoch;
    }
    template<bool Traced>
    __aicore__ void acquireReturn(unsigned epoch,const StageTrace<Traced>& tr) const {
        if(v>=4 || v==c.rank/16)return;
        tr.begin(Stage::WaitReturnRoCE);acquireEpoch(base+l.returnCommit(v),epoch);tr.end(Stage::WaitReturnRoCE);
    }
    // Build the actual directory-read set on the issuing AIV after the PUT.
    // No network buffer is read until every required inbound epoch is visible.
    template<bool Traced>
    __aicore__ unsigned foldHosts(__gm__ int32_t* ids,unsigned epoch,const StageTrace<Traced>& tr) const {
        unsigned hosts=0;
        tr.begin(Stage::SendFoldPlan);
        for(unsigned t=v;t<c.bs;t+=2*c.cores){
            for(unsigned k=0;k<K;++k){
                unsigned id=unsigned(AscendC::ReadGmBypassDCache(ids+t*K+k));
                if(id<c.world*P)hosts|=1U<<(id/(16*P));
            }
        }
        tr.end(Stage::SendFoldPlan);
        for(unsigned left=hosts;left;left&=left-1){
            unsigned h=__builtin_ctz(left);
            acquireEpoch(base+l.returnCommit(h),epoch);
        }
        return hosts;
    }
    __aicore__ bool ownsLocalQueue() const {return v<16 && v!=c.rank%16;}
    template<bool Traced>
    __aicore__ void retireLocalQueue(const StageTrace<Traced>& tr,Stage stage) const {
        tr.begin(stage);drainQueue(true,l.peer(2,c.rank,v));tr.end(stage);
    }
    template<bool Traced>
    __aicore__ void finishPuts(const StageTrace<Traced>& tr,bool localRetired=false) const {
        // Every non-self QP posted at least its protocol commit, including empty payloads.
        if(ownsLocalQueue() && !localRetired)retireLocalQueue(tr,Stage::PutDrainUDMA);
        if(v<4 && v!=c.rank/16){
            tr.begin(Stage::PutDrainRoCE);drainQueue(false,l.peer(3,c.rank,v));tr.end(Stage::PutDrainRoCE);
        }
    }
    template<bool Traced>
    __aicore__ void earlyReturn(const StageTrace<Traced>& trace,__gm__ uint32_t* map) const {
        const unsigned peer=l.peer(2,c.rank,v);
        trace.begin(Stage::ReturnUDMAFirst);unsigned bytes=0,puts=0;
        for(unsigned h=0;h<2;++h){
            if(map){
                bytes+=putLive(map,peer,h,0,c.schedule&SegmentedReturn?l.tokenCut(c.bs):c.bs,
                               Traced && (c.schedule&SegmentedReturn)?&puts:nullptr);
                continue;
            }
            auto part=l.transfer(2,c.rank,v,h,c.bs,0);
            if(peer==c.rank)copyBytes(base+part.dst,base+part.src,part.len);
            else aclshmemx_udma_qp_put_nbi<uint8_t,PIPE_S,relaxed>(
                base+part.dst,base+part.src,nullptr,part.len,peer,0);
            bytes+=part.len;
        }
        // Both halves use this same SQ, disjoint immutable source records, and a
        // final ordered commit+quiet. The first half needs no local completion yet.
        if(peer!=c.rank && !(c.schedule&(FlowNet|DeferredPut)))aclshmemx_udma_qp_quiet(peer,0);
        trace.end(Stage::ReturnUDMAFirst);
        if(c.schedule&SegmentedReturn)trace.transfer(Stage::ReturnUDMAFirst,bytes,puts);
        else trace.bytes(Stage::ReturnUDMAFirst,bytes);
        if(c.schedule&EarlyTailPut){
            // WaitFC2Tail already published both token halves of source hosts
            // 0 and 1. Only those rows may be read while CombineTail writes 2 and 3.
            trace.begin(Stage::ReturnUDMATailFirst);
            unsigned tailBytes=0,tailPuts=0;
            for(unsigned h=0;h<l.prepostedHosts(2,false,c.schedule);++h)
                tailBytes+=putLive(map,peer,h,l.tokenCut(c.bs),c.bs,Traced?&tailPuts:nullptr);
            trace.end(Stage::ReturnUDMATailFirst);
            trace.transfer(Stage::ReturnUDMATailFirst,tailBytes,tailPuts);
        }
    }
    // All Combine writers join before entering. The first RoCE PUT includes
    // the immutable full directory; only the rows covered by its epoch may be
    // read. A zero-row tail still publishes its own ordered completion.
    template<bool Traced>
    __aicore__ void returnSegments(unsigned epoch,const StageTrace<Traced>& trace,
                                   __gm__ uint32_t* map,unsigned earlyHosts) const {
        using namespace AscendC;
        PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();SyncAll<true>();
        if(v>=16)return; // These lanes can already poll Fold's per-token dependencies.
        const unsigned cut=l.tokenCut(c.bs), localLane=c.rank%16, host=c.rank/16;
        const unsigned gateway=l.peer(2,c.rank,v);
        for(unsigned segment=0;segment<2;++segment){
            const bool head=segment==0;
            const Stage local=head?Stage::ReturnUDMAHead:Stage::ReturnUDMA;
            trace.begin(local);
            unsigned bytes=0,puts=0;
            if(v!=localLane){
                for(unsigned h=l.prepostedHosts(earlyHosts,head,c.schedule);h<4;++h)
                    bytes+=putLive(map,gateway,h,head?0:cut,head?cut:c.bs,Traced?&puts:nullptr);
                postEpoch(true,base+l.localReturnCommit(localLane,head),gateway);
            }
            trace.end(local);trace.transfer(local,bytes,puts);
            if(v>=4)continue;

            // Each RoCE owner waits for the writers into its gateway's packet.
            // All QP0 owners issue this segment before waiting. No QP is shared.
            const Stage ready=head?Stage::GatewayHeadReady:Stage::GatewayTailReady;
            trace.begin(ready);
            for(unsigned lane=0;lane<16;++lane)if(lane!=localLane)
                waitEpoch(base+l.localReturnCommit(lane,head),epoch);
            DataSyncBarrier<MemDsbT::DDR>(); // one acquire covers every observed writer
            trace.end(ready);trace.bytes(ready,epoch);
            const Stage net=head?Stage::ReturnRoCEHead:Stage::ReturnRoCE;
            trace.begin(net);
            unsigned sent=0;
            if(v!=host){
                const unsigned peer=l.peer(3,c.rank,v);
                auto* dir=(__gm__ uint32_t*)(base+returnThird());
                const auto part=l.returnPart(c.rank,v,ReadGmBypassDCache(dir+cut)>>16,
                                             ReadGmBypassDCache(dir+c.bs),head);
                if(part.len)aclshmemx_roce_qp_put_nbi<uint8_t>(base+part.dst,base+part.src,
                    reinterpret_cast<__ubuf__ uint8_t*>(1024),part.len,peer,1,7);
                postEpoch(false,base+l.returnCommit(host,head),peer);
                sent=part.len;
            }else{
                DataSyncBarrier<MemDsbT::DDR>();
                WriteGmBypassDCache((__gm__ uint32_t*)(base+l.returnCommit(host,head)),epoch);
            }
            trace.end(net);trace.transfer(net,sent,sent?1:0);
        }
    }
    template<bool Traced>
    __aicore__ void exchange(unsigned phase,unsigned epoch,const StageTrace<Traced>& trace,unsigned first=0,__gm__ uint32_t* map=nullptr) const {
        using namespace AscendC;
        const bool splitReturn=phase==3 && (c.schedule&DeferredPut);
        if(!splitReturn && !(phase==3 && c.directReturn && (c.schedule&FlowNet))){
            PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();SyncAll<true>();
        }else DataSyncBarrier<MemDsbT::DDR>(); // the caller has already joined the packet writers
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
                if(phase==2 && map){dataBytes+=putLive(map,peer,h,0,c.bs);continue;}
                const auto packet=phase==3?returnThird():0;
                const unsigned live=phase==3?ReadGmBypassDCache((__gm__ uint32_t*)(base+packet)+c.bs):0;
                auto part=l.transfer(phase,c.rank,v,h,c.bs,live);
                if(phase==3 && c.directReturn){if(v==me)continue;part.src=packet;}
                if constexpr(Traced)dataBytes+=part.len;
                if(v==me)copyBytes(base+part.dst,base+part.src,part.len);
                else if(local)aclshmemx_udma_qp_put_nbi<uint8_t,PIPE_S,relaxed>(
                    base+part.dst,base+part.src,nullptr,part.len,peer,0);
                else aclshmemx_roce_qp_put_nbi<uint8_t>(base+part.dst,base+part.src,ub,part.len,peer,1,7);
            }
            if(v!=me){
                auto* sig=base+(phase==3?l.returnCommit(me):l.flags+(phase*16+me)*512);
                postEpoch(local,sig,peer);
                const bool deferred=c.schedule&DeferredPut;
                if(!deferred)drainQueue(local,peer);
                trace.end(transfer);
                // Token-dependent Fold can run on this submitting AIV before it
                // acquires unrelated peers and retires its own work requests.
                if(!splitReturn){
                    trace.begin(wait);
                    acquireEpoch(base+(phase==3?l.returnCommit(v):l.flags+(phase*16+v)*512),epoch);
                    trace.end(wait);
                }
            }else{
                if(splitReturn){
                    // Direct returns already occupy their final addresses; dense returns
                    // arrive by local copy. Publish the self epoch only after either is visible.
                    PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();
                    WriteGmBypassDCache((__gm__ uint32_t*)(base+l.returnCommit(v)),epoch);
                }
                trace.end(transfer);
            }
            trace.bytes(transfer,dataBytes);
        }
        if(!splitReturn)SyncAll<true>(); // consumers join the QP owners after Fold
    }
};
}
#endif
