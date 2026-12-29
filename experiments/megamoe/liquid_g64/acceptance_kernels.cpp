// Test-only device tasks for MegaMoE_test.md; not part of the fused operator.
#include <kernel_operator.h>
#include <cstdint>
#include "clock_device.h"

namespace Acceptance {
#if defined(__NPU_DEVICE__)
__aicore__ inline void Write(__gm__ uint64_t* p, uint64_t v) { AscendC::WriteGmBypassDCache(p,v); }
#endif

// All Cube and Vector cores execute 64 KiB of scalar NOP instructions.
__mix__(1,2) __global__ __aicore__ void FlushICache() {
#if defined(__NPU_DEVICE__)
    AscendC::InitSocState();
    __asm__ __volatile__(".rept 16384\nnop\n.endr\n");
#endif
}

// Cover each cache line with reads from unrelated data, using every AIV.
__mix__(0,1) __global__ __aicore__ void ReadL2(GM_ADDR source, GM_ADDR sink, uint64_t bytes) {
#ifdef __DAV_C310_VEC__
    AscendC::InitSocState();
    AscendC::LocalTensor<uint8_t> ub(AscendC::TPosition::VECCALC, 0, 16384);
    AscendC::GlobalTensor<uint8_t> input;
    input.SetGlobalBuffer(source);
    const uint32_t worker = AscendC::GetBlockIdx(), workers = AscendC::GetBlockNum();
    uint64_t sum = 0;
    for (uint64_t offset = uint64_t(worker)*16384; offset < bytes; offset += uint64_t(workers)*16384) {
        uint32_t count = bytes - offset < 16384 ? bytes - offset : 16384;
        AscendC::DataCopy(ub,input[offset],count);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
        sum += ub.GetValue(0);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
    }
    Write(reinterpret_cast<__gm__ uint64_t*>(sink) + worker, sum);
#endif
}
} // namespace Acceptance

extern "C" void megamoe_test_icache(uint32_t blocks, void* stream) {
    Acceptance::FlushICache<<<blocks,nullptr,stream>>>();
}

extern "C" void megamoe_test_read_l2(uint32_t blocks, void* stream, uint8_t* source,
                                    uint8_t* sink, uint64_t bytes) {
    Acceptance::ReadL2<<<blocks,nullptr,stream>>>(source,sink,bytes);
}
