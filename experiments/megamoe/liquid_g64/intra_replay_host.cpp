// Single-host diagnostic setup, using the same independent direct UDMA QP 0 as EP64.
#include <acl/acl.h>
#include "host/init/shmem_host_init.h"
#include "host/mem/shmem_host_heap.h"
extern "C" int local_qp_open(unsigned rank,aclshmemx_uniqueid_t* uid,uint64_t bytes,uint64_t* base,int* layers){
    aclshmemx_init_attr_t a{};const uint64_t align=2ULL<<20;
    int rc=aclshmemx_set_attr_uniqueid_args(rank,16,(bytes+2*align-1)/align*align,uid,&a);
    if(rc)return rc;
    a.option_attr.data_op_engine_type=static_cast<data_op_engine_type_t>(ACLSHMEM_DATA_OP_MTE|ACLSHMEM_DATA_OP_UDMA);
    a.runtime_config.udma_shared_jetty=ACLSHMEM_CONFIG_DISABLED;
    if((rc=aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA,1)))return rc;
    if((rc=aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_UNIQUEID,&a)))return rc;
    for(unsigned pe=0;pe<16;++pe)if(pe!=rank){
        aclshmemx_net_layer_t layer{};
        if((rc=aclshmemx_get_qp_net_layer(ACLSHMEM_DATA_OP_UDMA,pe,0,&layer)))return rc;
        layers[pe]=int(layer);
    }
    auto* p=aclshmem_align(512,bytes);if(!p)return -2;
    *base=reinterpret_cast<uint64_t>(p);return aclrtMemset(p,32768,0,32768);
}
