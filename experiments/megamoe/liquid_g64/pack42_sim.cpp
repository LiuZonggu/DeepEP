// Run the production VFs on the dav_3510 instruction model, without opening an NPU.
#include "kernel.cpp"
#ifndef __NPU_DEVICE__
#include <acl/acl.h>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <vector>
#endif

namespace G64 {
__mix__(0,1) __global__ __aicore__ void verifyPack42(GM_ADDR x,GM_ADDR out,GM_ADDR gmIds,GM_ADDR gmOrder,
    GM_ADDR gmCount,GM_ADDR gmMap,GM_ADDR gmDir,GM_ADDR gmRows,GM_ADDR gmNeeds){
#ifdef __DAV_C310_VEC__
    InitSocState();
    unsigned v=GetBlockIdx();constexpr unsigned bs=257;
    if(v==0){
        LocalTensor<uint8_t> buf(TPosition::VECCALC,0,17408), dst(TPosition::VECCALC,17408,32768);
        GlobalTensor<uint8_t> input,res;input.SetGlobalBuffer(x);res.SetGlobalBuffer(out);
        DataCopy(buf,input,17408);
        SetFlag<HardEvent::MTE2_V>(0);WaitFlag<HardEvent::MTE2_V>(0);
        asc_vf_call<splitAdd>((__ubuf__ uint8_t*)buf.GetPhyAddr(),(__ubuf__ uint8_t*)dst.GetPhyAddr());
        SetFlag<HardEvent::V_MTE3>(0);WaitFlag<HardEvent::V_MTE3>(0);DataCopy(res,dst,32768);
    }else{
        auto* ids=(__gm__ int32_t*)gmIds;auto* order=(__gm__ uint32_t*)gmOrder;
        Simt::VF_CALL<inputOrder>(Simt::Dim3{T},ids,order,(__gm__ uint32_t*)gmCount,bs,1U,17U,true);
        Simt::VF_CALL<returnDirectory>(Simt::Dim3{T},ids,(__gm__ uint32_t*)gmDir,bs,1U,
            (__gm__ uint32_t*)gmMap,1U,4096U,8192U,false);
        Simt::VF_CALL<tileNeeds>(Simt::Dim3{T},(__gm__ uint32_t*)gmRows,order,
            (__gm__ uint32_t*)gmNeeds,(__gm__ uint32_t*)gmNeeds+1,0U,256U,bs);
    }
    PipeBarrier<PIPE_ALL>();
#endif
}
}
#ifndef __NPU_DEVICE__
#define CHECK_OK(expr) do{auto rc=(expr);if(rc){std::fprintf(stderr,"%s: %d\n",#expr,int(rc));return 2;}}while(0)
int main(){
    Dl_info info{};if(!dladdr(dlsym(RTLD_DEFAULT,"aclrtSetDeviceImpl"),&info) ||
        !std::strstr(info.dli_fname,"libruntime_camodel.so"))return 4;
    CHECK_OK(aclInit(nullptr));CHECK_OK(aclrtSetDevice(0));aclrtStream st;CHECK_OK(aclrtCreateStream(&st));
    using U=uint32_t;constexpr U bs=257;
    std::vector<uint8_t> frame(17408),ref(32768);
    for(U g=0;g<2;++g)for(U col=0;col<256;++col){
        unsigned off=16384+g*512+2*col,step=(col+g)%18,b=(col*13+g*91)&255;
        frame[off]=step;frame[off+1]=b;
        for(U j=0;j<32;++j){
            U i=col*32+j;uint8_t val=uint8_t(29*i+83*g);frame[g*8192+i]=val;
            ref[2*g*8192+i]=uint8_t((val&15)*step+b)^128;
            ref[(2*g+1)*8192+i]=uint8_t((val>>4)*step+b)^128;
        }
    }
    std::vector<int> ids(bs*8,-1);std::vector<U> order(bs),dir(bs+1),map(bs*2),rows(512);
    U head=0,tail=0,host=0,mine=0,need=0;
    for(U t=0;t<bs;++t){
        auto* id=ids.data()+8*t;
        if(t%4==0){id[0]=17*11;id[1]=17*11+2;id[2]=18*11+1;}
        else if(t%4==1){id[0]=17*11+5;id[1]=16*11+7;}
        else if(t%4==2)id[0]=33*11;
        else id[0]=18*11+6;
        U mask=0;bool early=false;for(U k=0;k<8;++k)if(id[k]>=0 && id[k]/11/16==1){
            mask|=1U<<(id[k]/11%16);early|=id[k]%11==0;
        }
        bool owned=mask&2;
        order[t]=(!mask?0U:(early?head++:tail++)|(1U<<18)|(early?(1U<<16):0)|(owned?(1U<<17):0));
        dir[t]=(host<<16)|mask;
        map[2*t]=owned?4096+mine*4160:~0U;
        map[2*t+1]=owned?8192+(host+(mask&1))*4160:~0U;
        mine+=owned;host+=__builtin_popcount(mask);
        if(!mask)order[t]=tail; // unused map position is the preceding late prefix
    }
    dir[bs]=host;
    for(U r=0;r<256;++r){U t=r%2?1:0;rows[2*r]=t*8;need|=1U<<(t?16:0);}
    std::vector<U> counts{head|(tail<<16)},needs{need,0};
    std::vector<uint8_t*> p;
    auto alloc=[&](const auto& data,bool write){
        size_t n=data.size()*sizeof(data[0]);void* x=nullptr;
        if(aclrtMalloc(&x,n,ACL_MEM_MALLOC_NORMAL_ONLY))return false;
        p.push_back((uint8_t*)x);
        return (write?aclrtMemcpy(x,n,data.data(),n,ACL_MEMCPY_HOST_TO_DEVICE):aclrtMemset(x,n,0x9b,n))==0;
    };
    if(!alloc(frame,true)||!alloc(ref,false)||!alloc(ids,true)||!alloc(order,false)||!alloc(counts,false)||
       !alloc(map,false)||!alloc(dir,false)||!alloc(rows,true)||!alloc(needs,false))return 2;
    G64::verifyPack42<<<2,nullptr,st>>>(p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7],p[8]);
    CHECK_OK(aclrtSynchronizeStream(st));bool pass=true;
    auto check=[&](unsigned k,const auto& expected){
        auto actual=expected;size_t bytes=actual.size()*sizeof(actual[0]);
        if(aclrtMemcpy(actual.data(),bytes,p[k],bytes,ACL_MEMCPY_DEVICE_TO_HOST))return false;
        for(size_t i=0;i<actual.size();++i)if(actual[i]!=expected[i]){
            std::fprintf(stderr,"buffer %u index %zu: %u expected %u\n",k,i,unsigned(actual[i]),unsigned(expected[i]));return false;
        }
        return true;
    };
    for(unsigned t=0;t<8;++t){U observed[1];CHECK_OK(aclrtMemcpy(observed,4,p[3]+t*4,4,ACL_MEMCPY_DEVICE_TO_HOST));
        if(observed[0]!=order[t])std::fprintf(stderr,"token %u: got %08x expected %08x\\n",t,observed[0],order[t]);}
    pass=check(1,ref);pass&=check(3,order);pass&=check(4,counts);pass&=check(5,map);pass&=check(6,dir);pass&=check(8,needs);
    for(auto* x:p)CHECK_OK(aclrtFree(x));
    CHECK_OK(aclrtDestroyStream(st));CHECK_OK(aclrtResetDevice(0));CHECK_OK(aclFinalize());
    if(pass)std::puts("PASS: 32768 decoded bytes; 257 tokens: priority prefixes, compact addresses, final return directory and tile dependency mask");
    return pass?0:1;
}
#endif

