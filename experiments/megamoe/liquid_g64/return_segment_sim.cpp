// A producer withholds a tail commit until the real Fold writes a head token.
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
__mix__(0,1) __global__ __aicore__ void segmentModel(GM_ADDR wire,GM_ADDR ids,GM_ADDR y,Shape c,unsigned epoch){
#ifdef __DAV_C310_VEC__
    InitSocState();
    Gateway gw{wire,GatewayLayout(c),c,static_cast<unsigned>(GetBlockIdx())};
    if(gw.v==0){
        foldReady<true>(gw,epoch,(__gm__ int32_t*)ids,y,StageTrace<false>(nullptr));
    }else if(gw.v==1){
        gw.acquireEpoch(y,0x40e040e0U); // token 0 = BF16(1 + 6)
        auto* tail=wire+gw.l.returns+gw.l.header+(H+64);
        copyBytes(tail,wire+gw.l.publish,H+64); // replace host 0's stale tail
        PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();
        WriteGmBypassDCache((__gm__ uint32_t*)(wire+gw.l.returnCommit(0)),epoch);
    }
#endif
}
}
#ifndef __NPU_DEVICE__
#define CHECK(call) do {int rc=(call);if(rc){std::fprintf(stderr,"%s: %d\n",#call,rc);return 2;}} while(0)
int main(){
    using namespace G64;
    Dl_info info{};
    if(!dladdr(dlsym(RTLD_DEFAULT,"aclrtSetDeviceImpl"),&info)||!std::strstr(info.dli_fname,"libruntime_camodel.so"))return 4;
    CHECK(aclInit(nullptr));CHECK(aclrtSetDevice(0));aclrtStream stream;CHECK(aclrtCreateStream(&stream));
    G64::Shape c{64,0,4,4,1,0,1,4,FlowNet|DeferredPut|EarlyFold|SegmentedReturn};
    GatewayLayout g(c);std::vector<uint8_t> heap(g.bytes);
    std::vector<int> ids(c.bs*K,-1);
    for(unsigned t:{0U,2U}){ids[t*K]=16*P+3;ids[t*K+1]=0;ids[t*K+2]=16*P+4;}
    std::vector<uint16_t> out(c.bs*H);
    const size_t bytes[]={heap.size(),ids.size()*sizeof(int),out.size()*sizeof(uint16_t)};
    std::array<uint8_t*,3> ptrs{};
    for(unsigned i=0;i<3;++i){void* p;CHECK(aclrtMalloc(&p,bytes[i],ACL_MEM_MALLOC_NORMAL_ONLY));ptrs[i]=(uint8_t*)p;}
    auto row=[](uint8_t* p,int code){std::memset(p,code,H);float scale=1.f;std::memcpy(p+H,&scale,4);};
    row(heap.data()+g.publish,-2);
    for(unsigned epoch:{5U,6U,7U}){
        for(unsigned h=0;h<2;++h){
            auto* pkt=heap.data()+g.returns+h*g.packedStride;
            uint32_t dir[]={1,1U<<16,(1U<<16)|1,2U<<16,2};
            std::memcpy(pkt,dir,sizeof(dir));row(pkt+g.header,h?6:1);row(pkt+g.header+H+64,h?8:101);
            std::memcpy(heap.data()+g.returnCommit(h,true),&epoch,4);
            unsigned tail=h?epoch:epoch-1;std::memcpy(heap.data()+g.returnCommit(h),&tail,4);
        }
        CHECK(aclrtMemcpy(ptrs[0],bytes[0],heap.data(),bytes[0],ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK(aclrtMemcpy(ptrs[1],bytes[1],ids.data(),bytes[1],ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK(aclrtMemset(ptrs[2],bytes[2],0xa5,bytes[2]));
        segmentModel<<<2,nullptr,stream>>>(ptrs[0],ptrs[1],ptrs[2],c,epoch);
        CHECK(aclrtSynchronizeStream(stream));
        CHECK(aclrtMemcpy(out.data(),bytes[2],ptrs[2],bytes[2],ACL_MEMCPY_DEVICE_TO_HOST));
        for(unsigned i=0;i<out.size();++i){
            unsigned want=i/H==0?0x40e0:(i/H==2?0x40c0:0xa5a5);
            if(out[i]!=want){std::fprintf(stderr,"epoch %u, column %u: %04x != %04x\n",epoch,i,out[i],want);return 1;}
        }
        std::printf("epoch %u: head written before tail release, all %zu BF16 words matched\n",epoch,out.size());
    }
    for(auto p:ptrs)CHECK(aclrtFree(p));
    CHECK(aclrtDestroyStream(stream));CHECK(aclrtResetDevice(0));CHECK(aclFinalize());return 0;
}
#endif
