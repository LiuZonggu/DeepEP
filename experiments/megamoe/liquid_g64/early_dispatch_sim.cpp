// Exercise the production outbound plan without an EP64 NIC or incoming route metadata.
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
__mix__(1,2) __global__ __aicore__ void earlyDispatchModel(GM_ADDR wire,GM_ADDR scratch,GM_ADDR logical,Shape c,
                                                         unsigned groups){
#ifdef __DAV_C310_VEC__
    InitSocState();
    const unsigned modelLane=GetBlockIdx(),modelLanes=2*groups;
    // Only publish, tx, inputMap and inputCount are accessed in these two stages.
    // Rebase the regions into the fixture buffers. Only the locally published
    // physical TopK is available when the outgoing order is built.
    GatewayLayout gw(c);gw.publish=0;gw.tx=align(gw.packet(c.capacity));
    Layout work(c);work.inputMap=0;work.inputCount=align(68*c.capacity*4);
    auto* ids=(__gm__ int32_t*)(wire+c.bs*(H+4));
    if(modelLane==0)Simt::VF_CALL<publishRoutes>(Simt::Dim3{T},(__gm__ int32_t*)logical,ids,c);
    PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();SyncAll<true>();
    for(unsigned step=0;step<2;++step){
        for(unsigned lane=modelLane;lane<2*c.cores;lane+=modelLanes){
            InputGateway input{{wire,gw,c,lane},scratch,work};
            input.prepareOutgoing(step!=0);
        }
        PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();SyncAll<true>();
    }
#endif
    SyncAll<false>();
}
}
// Same vector path at full production width for the one-NPU regression.
extern "C" void g64_replay_early_dispatch(void* stream,uint8_t* wire,uint8_t* scratch,uint8_t* ids,G64::Shape c){
    G64::earlyDispatchModel<<<c.cores,nullptr,stream>>>(wire,scratch,ids,c,c.cores);
}
#if !defined(__NPU_DEVICE__) && !defined(G64_HARDWARE_REPLAY)
#define CHECK(x) do{int rc=(x);if(rc){std::fprintf(stderr,"%s: %d\n",#x,rc);return false;}}while(0)
static bool checkBatch(aclrtStream stream,unsigned bs,unsigned rank){
    using namespace G64;
    G64::Shape c{64,rank,bs,bs,28,0,1,4,FlowNet|FlowMath|DeferredPut|EarlyDispatch};
    const size_t tx=align(GatewayLayout::packet(bs)),counts=align(68*bs*4);
    constexpr uint8_t poison=0xa5;
    std::vector<uint8_t> wire(tx+4*size_t(bs)*H+64,poison);
    std::vector<int32_t> ids(bs*K,-1);
    std::array<std::vector<unsigned>,4> head,tail;
    const unsigned self=rank/16;
    for(unsigned t=0;t<bs;++t){
        for(unsigned j=0;j<H;++j)wire[t*H+j]=uint8_t(t*37+(t>>8)+j*11);
        auto* row=ids.data()+t*K;
        const unsigned peer=16*((self+1)%4)+(t%16),other=16*((self+2)%4);
        row[0]=(rank^1U)*E; // local replica
        if(t%4!=0){row[1]=peer*E+1;row[2]=peer*E+2;if(t%3==0)row[3]=peer*E;}
        if(t%3!=0)row[4]=other*E+1; // this peer has only tail rows; the fourth host is empty
        for(unsigned h=0;h<4;++h){
            bool live=false,priority=false;
            for(unsigned k=0;k<K;++k){
                int id=row[k];if(id<0)continue;
                unsigned exec=unsigned(id)/E,slot=unsigned(id)%E;
                if(unsigned(id)==(rank^1U)*E){exec=rank;slot=E;}
                if(exec/16==h){live=true;priority|=slot==0;}
            }
            if(live)(priority?head[h]:tail[h]).push_back(t);
        }
    }
    auto expected=wire;
    for(unsigned h=0;h<4;++h)if(h!=self){
        unsigned index=0;
        for(auto* wave:{&head[h],&tail[h]})for(auto t:*wave){
            std::memcpy(expected.data()+tx+(size_t(h)*bs+index)*H,wire.data()+t*H,H);++index;
        }
    }
    void *w=nullptr,*s=nullptr,*r=nullptr;const size_t scratch=counts+68*4;
    CHECK(aclrtMalloc(&w,wire.size(),ACL_MEM_MALLOC_NORMAL_ONLY));
    CHECK(aclrtMalloc(&s,scratch,ACL_MEM_MALLOC_NORMAL_ONLY));
    CHECK(aclrtMalloc(&r,ids.size()*4,ACL_MEM_MALLOC_NORMAL_ONLY));
    CHECK(aclrtMemcpy(w,wire.size(),wire.data(),wire.size(),ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemset(s,scratch,poison,scratch));
    CHECK(aclrtMemcpy(r,ids.size()*4,ids.data(),ids.size()*4,ACL_MEMCPY_HOST_TO_DEVICE));
    earlyDispatchModel<<<2,nullptr,stream>>>((uint8_t*)w,(uint8_t*)s,(uint8_t*)r,c,2);
    CHECK(aclrtSynchronizeStream(stream));
    CHECK(aclrtMemcpy(wire.data(),wire.size(),w,wire.size(),ACL_MEMCPY_DEVICE_TO_HOST));
    std::array<uint32_t,4> actual{};
    CHECK(aclrtMemcpy(actual.data(),sizeof(actual),(uint8_t*)s+counts+64*4,sizeof(actual),ACL_MEMCPY_DEVICE_TO_HOST));
    bool pass=true;
    for(unsigned h=0;h<4;++h)pass&=actual[h]==(head[h].size()|(tail[h].size()<<16));
    pass&=!std::memcmp(wire.data()+tx,expected.data()+tx,wire.size()-tx);
    std::printf("BS%u rank%u: %zu TX bytes, 4 head/tail counts, unused slots and guard: %s\n",
                bs,rank,wire.size()-tx-64,pass?"PASS":"FAIL");
    CHECK(aclrtFree(r));CHECK(aclrtFree(s));CHECK(aclrtFree(w));return pass;
}
static bool run(){
    CHECK(aclInit(nullptr));CHECK(aclrtSetDevice(0));aclrtStream stream;CHECK(aclrtCreateStream(&stream));
    bool ok=true;unsigned host=0;
    for(unsigned bs:{4U,10U,60U,448U,512U}){ok=checkBatch(stream,bs,16*(host%4)+1)&&ok;++host;}
    CHECK(aclrtDestroyStream(stream));CHECK(aclrtResetDevice(0));CHECK(aclFinalize());return ok;
}
int main(){
    Dl_info info{};
    if(!dladdr(dlsym(RTLD_DEFAULT,"aclrtSetDeviceImpl"),&info)||!std::strstr(info.dli_fname,"libruntime_camodel.so"))return 4;
    return run()?0:1;
}
#endif
