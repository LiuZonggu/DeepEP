// Causal model test: the unrelated host cannot commit until this owner writes its output.
#include "kernel.cpp"
#ifndef __NPU_DEVICE__
#include <acl/acl.h>
#include <array>
#include <vector>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#endif
namespace G64 {
__mix__(0,1) __global__ __aicore__ void ownerModel(GM_ADDR b,GM_ADDR id,GM_ADDR y,GM_ADDR timer,Shape c,unsigned epoch){
#ifdef __DAV_C310_VEC__
    InitSocState();unsigned v=GetBlockIdx();GatewayLayout l(c);
    Gateway g{b,l,c,v};StageTrace<false> trace(nullptr);auto* ticks=(__gm__ int64_t*)timer;
    if(v==1){
        WriteGmBypassDCache(ticks,GetSystemCycle());
        auto* ids=(__gm__ int32_t*)id;
        unsigned hosts=g.foldHosts(ids,epoch,trace);
        Simt::VF_CALL<foldPlan<true>>(Simt::Dim3{T},b+l.returns,l.packedStride,l.header,ids,(__gm__ bfloat16_t*)y,c,v,hosts);
        PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();WriteGmBypassDCache(ticks+1,GetSystemCycle());
        WriteGmBypassDCache((__gm__ uint32_t*)(b+256),epoch);
        g.acquireEpoch(b+l.returnCommit(1),epoch);WriteGmBypassDCache(ticks+2,GetSystemCycle());
    }else if(v==0){
        g.acquireEpoch(b+256,epoch);
        WriteGmBypassDCache((__gm__ uint32_t*)(b+l.returnCommit(1)),epoch);
    }
#endif
}
}
#ifndef __NPU_DEVICE__
#define OK(x) do{int rc=(x);if(rc){std::fprintf(stderr,"%s: %d\n",#x,rc);return 2;}}while(0)
int main(){
    Dl_info info{};if(!dladdr(dlsym(RTLD_DEFAULT,"aclrtSetDeviceImpl"),&info)||!strstr(info.dli_fname,"libruntime_camodel.so"))return 4;
    OK(aclInit(nullptr));OK(aclrtSetDevice(0));aclrtStream st;OK(aclrtCreateStream(&st));
    G64::Shape c{64,0,2,2,1,0,0,0,G64::DeferredPut};G64::GatewayLayout g(c);
    std::vector<uint8_t> heap(g.bytes);std::vector<int> ids(16,-1);ids[8]=0;ids[9]=1;
    size_t n[]={heap.size(),ids.size()*4,2*G64::H*2,3*8};std::array<uint8_t*,4> p{};
    for(unsigned i=0;i<4;++i){void* addr;OK(aclrtMalloc(&addr,n[i],ACL_MEM_MALLOC_NORMAL_ONLY));p[i]=(uint8_t*)addr;}
    for(unsigned epoch:{5U,6U,7U}){
        for(unsigned h=0;h<4;++h){
            *(uint32_t*)(heap.data()+g.returnCommit(h))=h?epoch-1:epoch;
            auto* pkt=heap.data()+g.returns+h*g.packedStride;auto* dir=(uint32_t*)pkt;dir[0]=0;dir[1]=dir[2]=1;
            auto* row=pkt+g.header;std::memset(row,h?101:7,G64::H);float sf=1;std::memcpy(row+G64::H,&sf,4);
        }
        OK(aclrtMemcpy(p[0],n[0],heap.data(),n[0],ACL_MEMCPY_HOST_TO_DEVICE));OK(aclrtMemcpy(p[1],n[1],ids.data(),n[1],ACL_MEMCPY_HOST_TO_DEVICE));
        OK(aclrtMemset(p[2],n[2],165,n[2]));OK(aclrtMemset(p[3],n[3],0,n[3]));
        G64::ownerModel<<<2,nullptr,st>>>(p[0],p[1],p[2],p[3],c,epoch);
        OK(aclrtSynchronizeStream(st));std::array<uint16_t,2*G64::H> out;std::array<int64_t,3> t;
        OK(aclrtMemcpy(out.data(),sizeof(out),p[2],n[2],ACL_MEMCPY_DEVICE_TO_HOST));OK(aclrtMemcpy(t.data(),sizeof(t),p[3],n[3],ACL_MEMCPY_DEVICE_TO_HOST));
        unsigned bad=0;for(unsigned j=0;j<G64::H;++j)bad+=(out[j]!=0xa5a5)+(out[G64::H+j]!=0x40e0);
        std::printf("epoch=%u wrong=%u/%u before=%lld folded=%lld peer_acquired=%lld\n",epoch,bad,G64::H,(long long)t[0],(long long)t[1],(long long)t[2]);
        if(bad || !(0<t[0] && t[0]<t[1] && t[1]<=t[2]))return 1;
    }
    for(auto* addr:p)OK(aclrtFree(addr));
    OK(aclrtDestroyStream(st));OK(aclrtResetDevice(0));OK(aclFinalize());return 0;
}
#endif
