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

__mix__(0,1) __global__ __aicore__ void SleepUntil(GM_ADDR result, uint64_t target, uint64_t timeout) {
    AscendC::InitSocState();
#if defined(__NPU_DEVICE__)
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
        reinterpret_cast<uint8_t*>(output), target, timeout);
    return 0;
}
