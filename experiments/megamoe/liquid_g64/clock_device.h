// Same four-timestamp mailbox protocol and AIV release as DeepGEMM.
#pragma once
#include <kernel_operator.h>
#include <cstdint>

namespace SpotClock {
#if defined(__NPU_DEVICE__)
__aicore__ inline uint64_t Now() { return AscendC::GetSystemCycle(); }
__aicore__ inline uint64_t Read(__gm__ uint64_t* p) {
    return AscendC::ReadGmBypassDCache(p);
}
__aicore__ inline void Write(__gm__ uint64_t* p, uint64_t value) {
    AscendC::WriteGmBypassDCache(p, value);
}
__aicore__ inline uint64_t Poll(
    __gm__ uint64_t* p, uint64_t previous, uint64_t start, uint64_t timeout) {
    do {
        const auto value = Read(p);
        if (value > previous) return value;
    } while (Now() - start < timeout);
    return 0;
}
#endif

__mix__(0,1) __global__ __aicore__ void Sample(
    GM_ADDR table, GM_ADDR result, uint32_t rank, uint32_t world, uint64_t timeout) {
    AscendC::InitSocState();
#if defined(__NPU_DEVICE__)
    auto* peers = reinterpret_cast<__gm__ uint64_t*>(table);
    auto* local = reinterpret_cast<__gm__ uint64_t*>(Read(peers + rank));
    auto* output = reinterpret_cast<__gm__ uint64_t*>(result);
    uint64_t requests[64] = {};
    uint64_t previous1 = 0, previous2 = 0, start = Now();
    for (uint32_t round = 0; round < 72; ++round) {
        uint64_t t0, t1, t2, t3;
        if (rank == 0) {
            for (uint32_t peer = 1; peer < world; ++peer) {
                auto* remote = reinterpret_cast<__gm__ uint64_t*>(Read(peers + peer)) + peer * 64;
                Write(remote, round + 1);
                const auto request = Poll(local + peer * 64 + 1, requests[peer], start, timeout);
                if (request == 0) return;
                t1 = Now();
                requests[peer] = request;
                Write(remote + 2, t1);
                Write(remote + 3, Now());
            }
            t0 = t1 = t2 = t3 = Now();
        } else {
            auto* own = local + rank * 64;
            auto* remote = reinterpret_cast<__gm__ uint64_t*>(Read(peers)) + rank * 64;
            if (Poll(own, round, start, timeout) == 0) return;
            t0 = Now();
            Write(remote + 1, t0);
            t2 = Poll(own + 3, previous2, start, timeout);
            t3 = Now();
            t1 = Poll(own + 2, previous1, start, timeout);
            if (t1 == 0 || t2 == 0) return;
            previous1 = t1;
            previous2 = t2;
        }
        if (round >= 8) {
            auto* row = output + (round - 8) * 4;
            Write(row, t0); Write(row + 1, t1);
            Write(row + 2, t2); Write(row + 3, t3);
        }
    }
#endif
}

__mix__(0,1) __global__ __aicore__ void SleepUntil(GM_ADDR result, uint64_t target, uint64_t timeout, GM_ADDR deadline) {
    AscendC::InitSocState();
#if defined(__NPU_DEVICE__)
    if (deadline) target = Read(reinterpret_cast<__gm__ uint64_t*>(deadline));
    const auto entered = Now();
    auto now = entered;
    if (target > entered && target - entered <= timeout)
        while (now < target) now = Now();
    auto* output = reinterpret_cast<__gm__ uint64_t*>(result);
    Write(output, entered);
    Write(output + 1, now);
#endif
}
}

extern "C" int32_t spot_clock_sample(
    uint64_t peers, uint64_t output, uint32_t rank, uint32_t world,
    uint64_t timeout, uint64_t stream) {
    SpotClock::Sample<<<1, nullptr, reinterpret_cast<void*>(stream)>>>(
        reinterpret_cast<uint8_t*>(peers), reinterpret_cast<uint8_t*>(output), rank, world, timeout);
    return 0;
}

extern "C" int32_t spot_clock_sleep_until(
    uint64_t target, uint64_t output, uint64_t timeout, uint64_t stream) {
    SpotClock::SleepUntil<<<1, nullptr, reinterpret_cast<void*>(stream)>>>(
        reinterpret_cast<uint8_t*>(output), target, timeout, nullptr);
    return 0;
}

// Graph captures the address; the host supplies a fresh deadline before replay.
extern "C" void g64_graph_sleep(uint64_t deadline, uint64_t output, uint64_t timeout, uint64_t stream) {
    SpotClock::SleepUntil<<<1, nullptr, reinterpret_cast<void*>(stream)>>>(
        reinterpret_cast<uint8_t*>(output), 0, timeout, reinterpret_cast<uint8_t*>(deadline));
}

#ifdef __DAV_C310_VEC__
#include "shmem.h"
#endif
namespace SpotClock {
#ifdef __DAV_C310_VEC__
// Dedicated mailbox, disjoint from the operator heap. Only host leaders use
// RoCE, so a clock sample never assumes off-host direct memory access.
__aicore__ inline void sendStamp(GM_ADDR base,unsigned slot,unsigned field,uint64_t value,
                                  unsigned peer,bool inter){
    auto* tmp=base+64*512;
    Write((__gm__ uint64_t*)tmp,value);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    auto* dst=base+slot*512+field*64;
    if(inter){
        auto* ub=reinterpret_cast<__ubuf__ uint8_t*>(1024);
        aclshmemx_roce_qp_put_nbi<uint8_t>(dst,tmp,ub,32,peer,1,7);
        aclshmemx_roce_qp_quiet<uint8_t>(peer,1,ub,7);
    }else{
        aclshmemx_udma_qp_put_nbi<uint8_t,PIPE_S,ACLSHMEMX_UDMA_OP_CONFIG_SO>(dst,tmp,nullptr,32,peer,0);
        aclshmemx_udma_qp_quiet(peer,0);
    }
}
#endif
__mix__(0,1) __global__ __aicore__ void GatewaySample(GM_ADDR base,GM_ADDR result,unsigned rank,bool inter,uint64_t timeout){
#ifdef __DAV_C310_VEC__
    AscendC::InitSocState();
    const unsigned idx=inter?rank/16:rank%16,leader=inter?0:rank/16*16,world=inter?4:16;
    auto* buf=(__gm__ uint64_t*)base;
    auto* out=(__gm__ uint64_t*)result;
    const auto start=Now();uint64_t prev[16]={},last1=0,last2=0;
    for(unsigned round=0;round<72;++round){
        uint64_t t0,t1,t2,t3;
        if(!idx){
            for(unsigned p=1;p<world;++p){
                const unsigned dst=inter?p*16:leader+p;
                sendStamp(base,p,0,round+1,dst,inter);
                const auto req=Poll(buf+p*64+8,prev[p],start,timeout);
                if(!req)return;
                prev[p]=req;t1=Now();sendStamp(base,p,2,t1,dst,inter);
                sendStamp(base,p,3,Now(),dst,inter);
            }
            t0=t1=t2=t3=Now();
        }else{
            auto* own=buf+idx*64;
            if(!Poll(own,round,start,timeout))return;
            t0=Now();sendStamp(base,idx,1,t0,leader,inter);
            t2=Poll(own+24,last2,start,timeout);t3=Now();
            t1=Poll(own+16,last1,start,timeout);
            if(!t1||!t2)return;
            last1=t1;last2=t2;
        }
        if(round>=8){
            auto* row=out+(round-8)*4;
            Write(row,t0);Write(row+1,t1);Write(row+2,t2);Write(row+3,t3);
        }
    }
#endif
}
}
extern "C" int g64_gateway_sample(uint64_t base,uint64_t out,uint32_t rank,uint32_t inter,uint64_t timeout,uint64_t stream){
    SpotClock::GatewaySample<<<1,nullptr,reinterpret_cast<void*>(stream)>>>(reinterpret_cast<uint8_t*>(base),
        reinterpret_cast<uint8_t*>(out),rank,inter!=0,timeout);
    return 0;
}
