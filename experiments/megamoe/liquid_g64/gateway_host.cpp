#include "layout.hpp"
#include <acl/acl.h>
#include "host/init/shmem_host_init.h"
#include "host/mem/shmem_host_heap.h"
#include "host_device/shmem_common_types.h"
#include <cstdio>
extern "C" aclshmem_device_host_state_t g_state;
#define CHECK(expr) do {int r=(expr); if(r)return r;} while(0)
extern "C" unsigned g64_uid_bytes(){return sizeof(aclshmemx_uniqueid_t);}
extern "C" int g64_uid(aclshmemx_uniqueid_t* uid){return aclshmemx_get_uniqueid(uid);}
extern "C" int g64_gateway_create(G64::Shape c,aclshmemx_uniqueid_t* uid,uint64_t* addr,uint64_t* mailbox){
    if(c.world!=64)return -1;
    G64::GatewayLayout l(c);
    aclshmemx_init_attr_t a{};
    const uint64_t total=l.bytes+64*512+512;
    constexpr uint64_t granule=2ULL<<20;
    CHECK(aclshmemx_set_attr_uniqueid_args(c.rank,c.world,(total+2*granule-1)&~(granule-1),uid,&a));
    a.option_attr.data_op_engine_type=static_cast<data_op_engine_type_t>(ACLSHMEM_DATA_OP_MTE|ACLSHMEM_DATA_OP_UDMA|ACLSHMEM_DATA_OP_ROCE);
    a.runtime_config.udma_shared_jetty=ACLSHMEM_CONFIG_DISABLED;
    CHECK(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_ROCE,2));
    CHECK(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA,1));
    CHECK(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_UNIQUEID,&a));
    if(g_state.mype!=static_cast<int>(c.rank)||g_state.npes!=64)return -3;
    for(unsigned h=0;h<4;++h){
        const unsigned peer=16*h+c.rank%16;
        if(h!=c.rank/16 && !(g_state.topo_list[peer]&ACLSHMEM_TRANSPORT_ROCE)){
            std::fprintf(stderr,"EP64: no RoCE route from rank %u to gateway %u\n",c.rank,peer);
            return -4;
        }
    }
    auto* p=aclshmem_align(512,total);
    if(!p)return -2;
    *addr=reinterpret_cast<uint64_t>(p);
    *mailbox=*addr+l.bytes;
    CHECK(aclrtMemset(p,total,0,total));
    for(unsigned lane=0;lane<16;++lane){
        unsigned peer=c.rank/16*16+lane;
        if(peer==c.rank)continue;
        aclshmemx_net_layer_t layer{};
        CHECK(aclshmemx_get_qp_net_layer(ACLSHMEM_DATA_OP_UDMA,peer,0,&layer));
    }
    return 0;
}
extern "C" int g64_gateway_close(uint64_t addr){
    aclshmem_free(reinterpret_cast<void*>(addr)); return aclshmem_finalize();
}
