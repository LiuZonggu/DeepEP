// Reduced-K/N model replay of the real FC1 -> activation -> FC2 device code.
// One expert is empty, both nonempty experts have a non-aligned source split.
#include "gmm.hpp"
#ifndef __NPU_DEVICE__
#include <acl/acl.h>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <vector>
#endif
namespace G64 {
namespace CheckFlow {
constexpr unsigned UK=256,UN=2*I,DN=512,Rows=9,Experts=3,Cores=3;
struct Buffers {
    uint32_t starts[P+1],cut[P],pairs[Rows*2];
    alignas(64) int32_t up[P*ActivationTiles::upCols];
    alignas(64) int32_t down[2*P*ActivationTiles::downOwners];
    float channel[Experts*UN],xs[Rows],smooth[Experts*I],ys[Rows];
    alignas(512) int8_t x[Rows*UK],codes[Rows*I];
    alignas(512) uint8_t w1[Experts*UK*UN/2],m1[Experts*UK*UN/32];
    alignas(512) uint8_t w2[Experts*I*DN/2],m2[Experts*I*DN/32];
    alignas(512) int32_t dots[Rows*H],final[Rows*DN];
    int64_t trace[3*Cores*unsigned(Stage::Count)*TraceWords];
};
static_assert(__builtin_offsetof(Buffers,up)%8==0 && __builtin_offsetof(Buffers,down)%8==0);
template<bool Pipe>
__aicore__ inline void run(__gm__ Buffers* b){
#ifdef __NPU_DEVICE__
    InitSocState();StageTrace<true> tr((GM_ADDR)b->trace);
    ActivationTiles f{};
    if constexpr(Pipe)f={b->up,b->down,b->pairs,b->channel,b->xs,b->smooth,b->ys,1U};
#ifdef __DAV_C310_VEC__
    unsigned v=GetBlockIdx();
    if constexpr(Pipe)f.reset(b->starts,v,2*Cores);
    PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();
#endif
    SyncAll<false>();
    tr.begin(Stage::RoutedFC1);
    Project<UK,UN,-1,false,true>(b->x,b->w1,b->m1,b->starts,b->dots,Experts,Cores,nullptr,2,{},&tr,f);
    tr.end(Stage::RoutedFC1);
    if constexpr(Pipe){tr.begin(Stage::ProjectionJoin);nextProjection();tr.end(Stage::ProjectionJoin);}
    else{
        SyncAll<false>();
#ifdef __DAV_C310_VEC__
        Simt::VF_CALL<activation<UN>>(Simt::Dim3{T},b->dots,b->pairs,b->channel,b->xs,b->smooth,
                                     b->codes,b->ys,Rows,v,2*Cores);
#endif
        SyncAll<false>();
    }
    // DN is reduced for simulation. Use H pitch for output too, as in production.
    // The snapshot below extracts only the DN computed columns.
    tr.begin(Stage::FC2);
    Project<I,DN,0,false,true>(b->codes,b->w2,b->m2,b->starts,b->dots,Experts,Cores,b->cut,2,{},&tr,f);
    tr.end(Stage::FC2);
    SyncAll<false>();
    tr.begin(Stage::FC2Tail);
    Project<I,DN,1,false,true>(b->codes,b->w2,b->m2,b->starts,b->dots,Experts,Cores,b->cut,2,{},&tr,f);
    tr.end(Stage::FC2Tail);
    SyncAll<false>();
#ifdef __DAV_C310_VEC__
    for(unsigned i=v;i<Rows*DN;i+=2*Cores)
        WriteGmBypassDCache(b->final+i,ReadGmBypassDCache(b->dots+(Pipe?(i/DN)*H+(i%DN):i)));
#endif
#endif
}
__mix__(1,2) __global__ __aicore__ void check(__gm__ Buffers* b,bool pipeline){
    if(pipeline)run<true>(b);else run<false>(b);
}
// Exercise the same local handoff without assuming simultaneous rank progress in a model.
__mix__(1,2) __global__ __aicore__ void localCheck(__gm__ Buffers* b,bool pipe){
#ifdef __NPU_DEVICE__
    InitSocState();StageTrace<false> tr(nullptr);
    ActivationTiles f{b->up,b->down,b->pairs,b->channel,b->xs,b->smooth,b->ys,1U};
    const unsigned block=GetBlockIdx(),v=block;
#ifdef __DAV_C310_VEC__
    if(pipe)f.reset(b->starts,v,2);
#endif
    SyncAll<false>();
    if(pipe){
        nextProjection();
#ifdef __DAV_C310_CUBE__
        for(unsigned e=0;e<Experts;++e)for(unsigned col=0;col<f.upCols;++col)
            ActivationTiles::columnReady(f.up+e*f.upCols+col);
        for(unsigned pass=0;pass<2;++pass)for(unsigned e=0;e<Experts;++e)
            if(e!=1)ActivationTiles::wait(f.down+(pass*P+e)*f.downOwners,1);
#elif defined(__DAV_C310_VEC__)
        bool seen=false;
        for(unsigned pass=0;pass<2;++pass)for(unsigned e=0;e<Experts;++e){
            unsigned lo=pass?b->cut[e]:b->starts[e],hi=pass?b->starts[e+1]:b->cut[e];
            if(hi>lo)f.prepare(e,b->starts[e],lo,hi-lo,0,1,b->dots,b->codes,
                              f.down+(pass*P+e)*f.downOwners,&tr,Stage::ActHeadBlock,seen);
        }
#endif
    }else{
#ifdef __DAV_C310_VEC__
        Simt::VF_CALL<activation<H>>(Simt::Dim3{T},b->dots,b->pairs,b->channel,b->xs,b->smooth,
                                    b->codes,b->ys,Rows,v,2U);
#endif
    }
    SyncAll<false>();
#endif
}
} // namespace CheckFlow
} // namespace G64
#ifndef __NPU_DEVICE__
#define CHECK(call) do{int rc=(call);if(rc){std::fprintf(stderr,"%s: %d\n",#call,rc);return 2;}}while(0)
int main(int argc,char** argv){
    const bool local=argc==2 && std::strcmp(argv[1],"--handoff")==0;
    using namespace G64;using namespace CheckFlow;
    Dl_info info{};if(!dladdr(dlsym(RTLD_DEFAULT,"aclrtSetDeviceImpl"),&info) ||
        !std::strstr(info.dli_fname,"libruntime_camodel.so"))return 4;
    CHECK(aclInit(nullptr));CHECK(aclrtSetDevice(0));aclrtStream st;CHECK(aclrtCreateStream(&st));
    auto* seed=new Buffers{};auto* ref=new Buffers;auto* got=new Buffers;
    for(unsigned i=0;i<=P;++i)seed->starts[i]=i==0?0:i<=2?5:Rows;
    seed->cut[0]=2;seed->cut[1]=5;seed->cut[2]=7;
    for(unsigned i=0;i<Rows;++i){seed->pairs[2*i+1]=i<5?0:2;seed->xs[i]=.03f+.002f*i;}
    for(unsigned i=0;i<Experts*UN;++i)seed->channel[i]=.007f+.0003f*(i%7);
    for(unsigned i=0;i<Experts*I;++i)seed->smooth[i]=.7f+.04f*(i%9);
    for(unsigned i=0;i<Rows*UK;++i)seed->x[i]=int(i*11%37)-18;
    for(unsigned i=0;i<sizeof(seed->w1);++i)seed->w1[i]=uint8_t(i*39+11);
    for(unsigned i=0;i<sizeof(seed->w2);++i)seed->w2[i]=uint8_t(i*17+7);
    for(unsigned i=0;i<sizeof(seed->m1);i+=2){seed->m1[i]=1+i/2%4;seed->m1[i+1]=103+i/2%24;}
    for(unsigned i=0;i<sizeof(seed->m2);i+=2){seed->m2[i]=1+i/2%7;seed->m2[i+1]=97+i/2%29;}
    void* ptr;CHECK(aclrtMalloc(&ptr,sizeof(Buffers),ACL_MEM_MALLOC_NORMAL_ONLY));auto* b=(Buffers*)ptr;
    for(unsigned run=0;run<2;++run){
        // A stale completion value of one must not let a consumer through early.
        std::fill_n(seed->up,sizeof(seed->up)/4,1);std::fill_n(seed->down,sizeof(seed->down)/4,1);
        std::memset(seed->codes,run?0x8e:0x71,sizeof(seed->codes));std::memset(seed->dots,run?0x8e:0x71,sizeof(seed->dots));
        if(local)for(unsigned i=0;i<Rows*H;++i)seed->dots[i]=int(i*37%65003)-31111;
        CHECK(aclrtMemcpy(ptr,sizeof(Buffers),seed,sizeof(Buffers),ACL_MEMCPY_HOST_TO_DEVICE));
        if(local)localCheck<<<1,nullptr,st>>>(b,bool(run));else check<<<Cores,nullptr,st>>>(b,bool(run));
        CHECK(aclrtSynchronizeStream(st));CHECK(aclrtMemcpy(run?got:ref,sizeof(Buffers),ptr,sizeof(Buffers),ACL_MEMCPY_DEVICE_TO_HOST));
    }
    unsigned badCodes=0,badScales=0,badOutput=0,nonzero=0;
    for(unsigned i=0;i<Rows*I;++i)badCodes+=got->codes[i]!=ref->codes[i];
    for(unsigned i=0;i<Rows;++i)badScales+=std::memcmp(got->ys+i,ref->ys+i,4)!=0;
    for(unsigned i=0;i<Rows*DN;++i){badOutput+=got->final[i]!=ref->final[i];nonzero+=ref->final[i]!=0;}
    std::printf("%s: codes=%u different=%u; FP32 scales=%u different=%u",local?"handoff":"two projections",
                Rows*I,badCodes,Rows,badScales);
    if(!local)std::printf("; FC2 INT32=%u different=%u nonzero=%u",Rows*DN,badOutput,nonzero);
    std::puts("");
    for(unsigned lane=0;lane<3*Cores;++lane)for(auto s:{Stage::RoutedFC1,Stage::ActHeadBlock,Stage::ActTailBlock,Stage::DownHeadBlock,Stage::DownTailBlock}){
        auto* v=got->trace+(lane*unsigned(Stage::Count)+unsigned(s))*TraceWords;
        if(v[0])std::printf("model_cycles lane=%u stage=%u begin=%lld end=%lld\n",lane,unsigned(s),(long long)v[0],(long long)v[1]);
    }
    CHECK(aclrtFree(ptr));CHECK(aclrtDestroyStream(st));CHECK(aclrtResetDevice(0));CHECK(aclFinalize());
    delete seed;delete ref;delete got;
    return badCodes||badScales||(!local && (badOutput||!nonzero));
}
#endif
