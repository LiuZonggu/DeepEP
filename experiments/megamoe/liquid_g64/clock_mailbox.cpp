// Test-only HCCL registration, matching DeepGEMM's HCCLSymmetricBuffer.
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>
#include <acl/acl.h>
#include <hccl/hccl.h>
#include <hccl/hccl_comm.h>
#include <hccl/hccl_rank_graph.h>
#include <hccl/hccl_res.h>
#include <hcomm/hcomm_res.h>

#define CLOCK_CHECK(call) do { auto rc = (call); if (rc != 0) return rc; } while (0)

namespace {
struct Mailbox {
    void* buffer = nullptr;
    HcclMemHandle memory = nullptr;
    std::vector<HcclChannelDesc> descriptors;
    std::vector<ChannelHandle> channels;
};
}

extern "C" int32_t g64_window_create(
    const char* name, uint32_t rank, uint32_t world, uint64_t* pointers, uint64_t bytes) {
    if (!name || !pointers || world == 0 || world > 64 || rank >= world) return -1;
    HcclComm comm = nullptr;
    CLOCK_CHECK(HcclCommGetHandleWithName(name, &comm));
    // HCCL has no matching unregister API. The allocation, registration and
    // channel descriptors must remain alive until process exit.
    auto* mailbox = new Mailbox;
    CLOCK_CHECK(aclrtMalloc(&mailbox->buffer, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CLOCK_CHECK(aclrtMemset(mailbox->buffer, bytes, 0, bytes));
    CommMem memory{};
    memory.type = COMM_MEM_TYPE_DEVICE;
    memory.addr = mailbox->buffer;
    memory.size = bytes;
    static std::atomic<uint32_t> next_tag{0};
    const auto tag = "liquid_g64_" + std::to_string(next_tag.fetch_add(1));
    CLOCK_CHECK(HcclCommMemReg(comm, tag.c_str(), &memory, &mailbox->memory));
    pointers[rank] = reinterpret_cast<uint64_t>(mailbox->buffer);
    if (world == 1) return 0;
    uint32_t* layers = nullptr;
    uint32_t count = 0;
    CLOCK_CHECK(HcclRankGraphGetLayers(comm, &layers, &count));
    if (count == 0) return -2;
    mailbox->descriptors.reserve(world - 1);
    for (uint32_t peer = 0; peer < world; ++peer) {
        if (peer == rank) continue;
        bool found = false;
        // Single-host EP16 can expose only layer 0. Select the actual UBMEM
        // link, retaining the reference protocol instead of assuming layer 1.
        for (uint32_t layer_idx = count; layer_idx > 0 && !found; --layer_idx) {
            CommLink* links = nullptr;
            uint32_t link_count = 0;
            CLOCK_CHECK(HcclRankGraphGetLinks(
                comm, layers[layer_idx - 1], rank, peer, &links, &link_count));
            for (uint32_t i = 0; i < link_count; ++i) {
                const auto& link = links[i];
                if (link.linkAttr.linkProtocol != COMM_PROTOCOL_UB_MEM) continue;
                HcclChannelDesc descriptor;
                CLOCK_CHECK(HcclChannelDescInit(&descriptor, 1));
                descriptor.remoteRank = peer;
                descriptor.channelProtocol = link.linkAttr.linkProtocol;
                descriptor.localEndpoint.protocol = link.srcEndpointDesc.protocol;
                descriptor.localEndpoint.commAddr = link.srcEndpointDesc.commAddr;
                descriptor.localEndpoint.loc = link.srcEndpointDesc.loc;
                descriptor.remoteEndpoint.protocol = link.dstEndpointDesc.protocol;
                descriptor.remoteEndpoint.commAddr = link.dstEndpointDesc.commAddr;
                descriptor.remoteEndpoint.loc = link.dstEndpointDesc.loc;
                descriptor.notifyNum = 3;
                descriptor.memHandles = &mailbox->memory;
                descriptor.memHandleNum = 1;
                mailbox->descriptors.push_back(descriptor);
                if (rank == 0 && peer == 1)
                    std::fprintf(stderr, "[CLOCK-MAILBOX] layers=%u UBMEM layer=%u\n",
                                 count, layers[layer_idx - 1]);
                found = true;
                break;
            }
        }
        if (!found) return -3;
    }
    mailbox->channels.resize(world - 1);
    CLOCK_CHECK(HcclChannelAcquire(comm, CommEngine::COMM_ENGINE_AIV,
        mailbox->descriptors.data(), world - 1, mailbox->channels.data()));
    for (uint32_t i = 0; i < world - 1; ++i) {
        uint32_t remote_count = 0;
        CommMem* memories = nullptr;
        char** tags = nullptr;
        CLOCK_CHECK(HcclChannelGetRemoteMems(
            comm, mailbox->channels[i], &remote_count, &memories, &tags));
        bool found = false;
        for (uint32_t j = 0; j < remote_count; ++j) {
            if (!tags[j] || tag != tags[j]) continue;
            if (memories[j].size != bytes) return -4;
            pointers[mailbox->descriptors[i].remoteRank] =
                reinterpret_cast<uint64_t>(memories[j].addr);
            found = true;
            break;
        }
        if (!found) return -5;
    }
    return 0;
}

extern "C" int32_t spot_clock_mailbox_create(const char* name, uint32_t rank, uint32_t world, uint64_t* pointers) {
    return g64_window_create(name, rank, world, pointers, world * 512ULL);
}

#include "layout.hpp"
extern "C" void g64_sizes(G64::Shape c,uint64_t* wire,uint64_t* scratch){G64::Layout l(c);*wire=l.wire;*scratch=l.scratch;}

// Off the timed path: the acceptance runner reads the actual GMM bucket boundaries.
extern "C" uint64_t g64_starts_offset(G64::Shape c){return G64::Layout(c).starts;}

// Off-device layout query for the diagnostic reader. Source IDs and probabilities
// occupy adjacent active-size arrays; all capacity-sized offsets come from Layout.
extern "C" void g64_stage_offsets(G64::Shape c,uint64_t* offsets){
    const G64::Layout l(c);
    const uint64_t values[]={0,l.rows,l.a1,l.s1,l.a2,l.s2,l.dots,l.inverse};
    for(unsigned i=0;i<8;++i)offsets[i]=values[i];
}

extern "C" void g64_return_view(G64::Shape c,uint64_t* fields){
    const G64::GatewayLayout g(c);
    fields[0]=g.returns;fields[1]=g.packedStride;fields[2]=g.header;
}
extern "C" int g64_readback(void* dest, const void* source, size_t bytes){
    return aclrtMemcpy(dest,bytes,source,bytes,ACL_MEMCPY_DEVICE_TO_HOST);
}
