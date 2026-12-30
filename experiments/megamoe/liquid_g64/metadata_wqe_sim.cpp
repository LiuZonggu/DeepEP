// Run the HNS metadata WQE writer on the instruction model. The bytes land in
// an ordinary local capture buffer; the fixture never opens a transport queue.
#include "kernel.cpp"
#ifndef __NPU_DEVICE__
#include <acl/acl.h>
#include <array>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <vector>
#endif

namespace G64 {
enum class WqeTest : unsigned { Reference, Unfenced, Gateway, SeparateStorage };

#ifdef __DAV_C310_VEC__
__aicore__ inline void captureWqe(GM_ADDR out, GM_ADDR src, GM_ADDR dst, unsigned bytes,
                                  unsigned head, unsigned ubOffset) {
    LocalTensor<uint32_t> ub(TPosition::VECOUT, ubOffset, 16);
    aclshmemi_rdma_send_wr wr{};
    wr.remote_addr=dst;wr.local_addr=src;wr.message_len=bytes;
    wr.rkey=0x74657374;wr.lkey=0x7061636b;
    auto* task=aclshmemi_roce_hns_1825_fill_wqe_ctrl_seg(ub,head,256);
    auto* data=aclshmemi_roce_hns_1825_fill_wqe_task_seg(task,wr,
        aclshmemi_hns_1825_msg_type_t::ACLSHMEMI_HNS_1825_MSG_OPCODE_RDMA_WRITE);
    aclshmemi_roce_hns_1825_fill_wqe_data_seg(data,wr);
    aclshmemi_roce_write_ub_to_gm_with_sync(uint64_t(out),ub,64,7);
}
#endif

__mix__(1,2) __global__ __aicore__ void metadataWqeModel(GM_ADDR x, GM_ADDR wire, GM_ADDR captured, Shape c, WqeTest mode) {
#ifdef __DAV_C310_VEC__
    InitSocState();
    const unsigned lane=GetBlockIdx(),host=c.rank/16;
    const GatewayLayout layout(c);
    GM_ADDR packet=wire+layout.publish;
    PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();SyncAll<true>();
    if(mode!=WqeTest::Reference)
        for(unsigned t=lane;t<c.bs;t+=2*c.cores)copyBytes(packet+t*H,x+t*H,H);
    if(lane<4 && lane!=host){
        InputGateway input{{wire,layout,c,lane},nullptr,Layout(c)};
        if(mode==WqeTest::Gateway)input.acquireMetadataScratch();
        unsigned offset=mode==WqeTest::SeparateStorage?16384:1024;
        auto* record=captured+128*lane;
        captureWqe(record,packet+c.bs*H,wire+layout.hostInputs+host*layout.inputStride+c.bs*H,
                   c.bs*(4+2*K*4),lane,offset);
        captureWqe(record+64,wire,input.ctl(InputGateway::MetaNet,host),4,lane+1,offset);
    }
    PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();SyncAll<true>();
#endif
    SyncAll<false>();
}
}

#ifndef __NPU_DEVICE__
#define ACL_CHECK(call) do { int rc=(call); if(rc){std::fprintf(stderr,"%s: %d\n",#call,rc);return 2;} } while(0)
int main() {
    using namespace G64;
    Dl_info info{};
    if(!dladdr(dlsym(RTLD_DEFAULT,"aclrtSetDeviceImpl"),&info) ||
       !std::strstr(info.dli_fname,"libruntime_camodel.so"))return 3;
    ACL_CHECK(aclInit(nullptr));ACL_CHECK(aclrtSetDevice(0));
    aclrtStream stream;ACL_CHECK(aclrtCreateStream(&stream));
    G64::Shape c{64,1,448,512,28,15,1,4,FlowNet|FlowMath|DeferredPut|EarlyDispatch};
    GatewayLayout layout(c);
    std::vector<uint32_t> labels(c.capacity*H/4);
    for(unsigned t=0;t<c.capacity;++t)for(unsigned j=0;j<H/4;++j)
        labels[t*H/4+j]=(t<<20)|(j*31+3);
    void *x=nullptr,*wire=nullptr,*capture=nullptr;
    ACL_CHECK(aclrtMalloc(&x,labels.size()*4,ACL_MEM_MALLOC_NORMAL_ONLY));
    ACL_CHECK(aclrtMalloc(&wire,layout.inputs,ACL_MEM_MALLOC_NORMAL_ONLY));
    ACL_CHECK(aclrtMalloc(&capture,512,ACL_MEM_MALLOC_NORMAL_ONLY));
    ACL_CHECK(aclrtMemcpy(x,labels.size()*4,labels.data(),labels.size()*4,ACL_MEMCPY_HOST_TO_DEVICE));
    bool pass=true;
    for(unsigned bs:{448U,512U}){
        c.bs=bs;
        std::array<uint8_t,512> reference{},actual{};
        for(auto mode:{WqeTest::Reference,WqeTest::Unfenced,WqeTest::Gateway,WqeTest::SeparateStorage}){
            ACL_CHECK(aclrtMemset(capture,512,0xa5,512));
            metadataWqeModel<<<2,nullptr,stream>>>((uint8_t*)x,(uint8_t*)wire,(uint8_t*)capture,c,mode);
            ACL_CHECK(aclrtSynchronizeStream(stream));
            ACL_CHECK(aclrtMemcpy(actual.data(),actual.size(),capture,actual.size(),ACL_MEMCPY_DEVICE_TO_HOST));
            if(mode==WqeTest::Reference){
                reference=actual;
                for(unsigned lane=0;lane<4;++lane){
                    const auto* rec=actual.data()+lane*128;
                    if(lane==c.rank/16){
                        for(unsigned j=0;j<128;++j)pass&=rec[j]==0xa5;
                    }else{
                        // HNS task.data_len sits at byte 20 in both 64-byte descriptors.
                        for(unsigned seq=0;seq<2;++seq){
                            const auto* len=rec+64*seq+20;
                            unsigned bytes=(unsigned(len[0])<<24)|(unsigned(len[1])<<16)|(unsigned(len[2])<<8)|len[3];
                            pass&=bytes==(seq?4U:bs*(4+2*K*4));
                        }
                    }
                }
            }
            unsigned bad=0;for(size_t j=0;j<actual.size();++j)bad+=actual[j]!=reference[j];
            if(mode==WqeTest::Gateway || mode==WqeTest::SeparateStorage)pass&=bad==0;
            std::printf("BS%u mode=%u descriptor byte differences=%u\n",bs,unsigned(mode),bad);
            std::fflush(stdout);
        }
    }
    ACL_CHECK(aclrtFree(capture));ACL_CHECK(aclrtFree(wire));ACL_CHECK(aclrtFree(x));
    ACL_CHECK(aclrtDestroyStream(stream));ACL_CHECK(aclrtResetDevice(0));ACL_CHECK(aclFinalize());
    return pass?0:1;
}
#endif
