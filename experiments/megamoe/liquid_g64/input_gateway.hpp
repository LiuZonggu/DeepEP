#pragma once
// One rank per lane bridges the four hosts. Only receiver-local, generation-tagged
// flags are polled. Grants for reading a gateway and acknowledgements for reuse differ.
#ifdef __DAV_C310_VEC__
namespace G64 {
constexpr unsigned InputEarly=1U<<16,InputMine=1U<<17,InputLive=1U<<18;
__simt_vf__ __aicore__ LAUNCH_BOUND(T) inline void inputOrder(__gm__ int32_t* ids,__gm__ uint32_t* map,
    __gm__ uint32_t* count,unsigned bs,unsigned host,unsigned rank,bool split){
    unsigned t=Simt::GetThreadIdx<0>(),lane=t%32,warp=t/32,carry=0;
    __ubuf__ unsigned totals[T/32];
    for(unsigned base=0;base<bs;base+=T){
        unsigned tok=base+t,tag=0;
        if(tok<bs)for(unsigned k=0;k<K;++k){
            unsigned id=unsigned(asc_ldcg(ids+tok*K+k)),r=id/P;
            if(r/16!=host)continue;
            tag|=InputLive;
            if(!split || id%P==0)tag|=InputEarly;
            if(r==rank)tag|=InputMine;
        }
        unsigned add=(tag&InputEarly)?1U:(tag?65536U:0U),sum=add;
        for(unsigned s=1;s<32;s*=2){unsigned x=Simt::WarpShflUpSync(sum,s);if(lane>=s)sum+=x;}
        if(lane==31)totals[warp]=sum;
        Simt::ThreadBarrier();
        unsigned before=carry+sum-add;
        for(unsigned w=0;w<T/32;++w){unsigned n=totals[w];if(w<warp)before+=n;carry+=n;}
        if(tok<bs)asc_stcg(map+tok,tag|((tag&InputEarly)?before&65535U:before>>16));
        Simt::ThreadBarrier();
    }
    if(!t)asc_stcg(count,carry);
    Simt::ThreadFence();
}

struct InputGateway : Gateway {
    GM_ADDR tmp;
    Layout work;
    enum Control : unsigned { MetaNet,MetaLocal,Net0,Net1,Offer0,Offer1,Ack0,Ack1,NetDone0,NetDone1,Got0,Got1 };
    __aicore__ __gm__ uint32_t* order(unsigned s) const {
        return (__gm__ uint32_t*)(tmp+work.inputMap)+s*c.bs;
    }
    __aicore__ unsigned count(unsigned s) const {
        return ReadGmBypassDCache((__gm__ uint32_t*)(tmp+work.inputCount)+s);
    }
    __aicore__ GM_ADDR ctl(unsigned tag,unsigned lane) const {return base+l.control+(tag*16+lane)*512;}
    __aicore__ void wait(unsigned tag,unsigned lane,unsigned epoch) const {
        const auto start=GetSystemCycle();
        while(ReadGmBypassDCache((__gm__ uint32_t*)ctl(tag,lane))!=epoch)
            if(GetSystemCycle()-start>60000000000ULL)trap();
        DataSyncBarrier<MemDsbT::DDR>();
    }
    __aicore__ void mark(unsigned tag,unsigned lane,unsigned epoch) const {
        PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();
        WriteGmBypassDCache((__gm__ uint32_t*)ctl(tag,lane),epoch);
    }
    __aicore__ void flag(bool local,unsigned tag,unsigned me,unsigned peer) const {
        GM_ADDR to=ctl(tag,me);
        if(local){
            aclshmemx_udma_qp_put_nbi<uint8_t,PIPE_S,ACLSHMEMX_UDMA_OP_CONFIG_SO>(to,base,nullptr,32,peer,0);
            aclshmemx_udma_qp_quiet(peer,0);
        }else{
            auto* ub=reinterpret_cast<__ubuf__ uint8_t*>(1024);
            aclshmemx_roce_qp_put_nbi<uint8_t>(to,base,ub,4,peer,1,7);
            aclshmemx_roce_qp_quiet<uint8_t>(peer,1,ub,7);
        }
    }
    __aicore__ uint64_t input(unsigned source) const {
        if(source==c.rank)return l.publish;
        if(source%16==c.rank%16)return l.hostInputs+(source/16)*l.inputStride;
        return l.inputs+l.sourceSlot(source)*l.inputStride;
    }
    template<bool Traced>
    __aicore__ void metadata(unsigned epoch,const StageTrace<Traced>& tr) const {
        PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();SyncAll<true>();
        for(unsigned step=0;step<2;++step){
            const bool local=step!=0;const unsigned me=local?c.rank%16:c.rank/16;
            const unsigned tag=local?MetaLocal:MetaNet;
            Stage st=local?Stage::InputMetaUDMA:Stage::InputMetaRoCE;
            Stage wt=local?Stage::WaitInputMetaUDMA:Stage::WaitInputMetaRoCE;
            if(v<(local?16U:4U)){
                const unsigned peer=l.peer(local?1:0,c.rank,v);
                unsigned bytes=0;tr.begin(st);
                if(peer!=c.rank){
                    auto* ub=reinterpret_cast<__ubuf__ uint8_t*>(1024);
                    for(unsigned h=0;h<(local?4U:1U);++h){
                        unsigned len=c.bs*(4+2*K*4);
                        uint64_t from=local?input(16*h+c.rank%16):l.publish;
                        uint64_t to=local?l.inputs+(4*me+h)*l.inputStride:l.hostInputs+me*l.inputStride;
                        if(local)aclshmemx_udma_qp_put_nbi<uint8_t,PIPE_S,relaxed>(
                            base+to+c.bs*H,base+from+c.bs*H,nullptr,len,peer,0);
                        else aclshmemx_roce_qp_put_nbi<uint8_t>(base+to+c.bs*H,base+from+c.bs*H,ub,len,peer,1,7);
                        bytes+=len;
                    }
                    flag(local,tag,me,peer);
                }
                tr.end(st);tr.bytes(st,bytes);
                if(peer!=c.rank){tr.begin(wt);wait(tag,v,epoch);tr.end(wt);}
            }
            PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();SyncAll<true>();
        }
    }
    __aicore__ void plan() const {
        for(unsigned i=v;i<68;i+=2*c.cores){
            unsigned s=i<64?i:c.rank,h=i<64?c.rank/16:i-64;
            Simt::VF_CALL<inputOrder>(Simt::Dim3{T},(__gm__ int32_t*)tmp+s*c.bs*K,order(i),
                (__gm__ uint32_t*)(tmp+work.inputCount)+i,c.bs,h,c.rank,c.inputMode>=3);
        }
        PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();SyncAll<true>();
        if(c.inputMode>=2)for(unsigned j=v;j<4*c.bs;j+=2*c.cores){
            unsigned h=j/c.bs,t=j%c.bs;
            if(h==c.rank/16)continue;
            unsigned x=ReadGmBypassDCache(order(64+h)+t);
            if(!(x&InputLive))continue;
            unsigned pos=(x&65535U)+((x&InputEarly)?0:count(64+h)&65535U);
            copyBytes(base+l.tx+(uint64_t(h)*c.bs+pos)*H,base+l.publish+t*H,H);
        }
        PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();SyncAll<true>();
    }
    __aicore__ unsigned gets(unsigned h,unsigned peer,unsigned wave) const {
        unsigned s=16*h+v,head=count(s)&65535U,first=0,src=0,n=0,bytes=0;
        uint64_t origin=h==c.rank/16?l.publish:l.hostInputs+h*l.inputStride;
        uint64_t dest=l.inputs+l.sourceSlot(s)*l.inputStride;
        for(unsigned t=0;t<=c.bs;++t){
            const unsigned x=t<c.bs?ReadGmBypassDCache(order(s)+t):0U;
            bool take=(x&InputMine) && ((x&InputEarly)!=0)==(wave==0);
            if(!take && t<c.bs)continue;
            unsigned pos=(c.inputMode==1 || h==c.rank/16)?t:(x&65535U)+(wave?head:0);
            if(n && (t!=first+n || pos!=src+n || !take)){
                aclshmemx_udma_qp_get_nbi<uint8_t,PIPE_S,relaxed>(base+dest+first*H,base+origin+src*H,nullptr,n*H,peer,0);
                bytes+=n*H;n=0;
            }
            if(take){if(!n){first=t;src=pos;}++n;}
        }
        return bytes;
    }
    // Only AIVs 0..15 enter. No whole-core barrier in this path: compute groups may be running.
    template<bool Traced>
    __aicore__ void payload(unsigned wave,unsigned epoch,const StageTrace<Traced>& tr) const {
        unsigned me=c.rank/16;
        Stage st=wave?Stage::InputTailRoCE:Stage::DispatchRoCE;
        Stage wt=wave?Stage::WaitInputTailRoCE:Stage::WaitDispatchRoCE;
        if(v<4){
            unsigned peer=l.peer(0,c.rank,v),bytes=0;
            tr.begin(st);
            if(peer!=c.rank){
                unsigned n=count(64+v),first=wave?(n&65535U):0;
                unsigned rows=c.inputMode==1?c.bs:(wave?n>>16:n&65535U);
                if(rows){
                    auto from=c.inputMode==1?l.publish:l.tx+(uint64_t(v)*c.bs+first)*H;
                    auto to=l.hostInputs+me*l.inputStride+first*H;
                    aclshmemx_roce_qp_put_nbi<uint8_t>(base+to,base+from,reinterpret_cast<__ubuf__ uint8_t*>(1024),rows*H,peer,1,7);
                    bytes=rows*H;
                }
                flag(false,Net0+wave,me,peer);
            }
            tr.end(st);tr.bytes(st,bytes);
            if(peer!=c.rank){tr.begin(wt);wait(Net0+wave,v,epoch);tr.end(wt);}
            mark(NetDone0+wave,v,epoch);
        }
        for(unsigned i=0;i<4;++i)wait(NetDone0+wave,i,epoch);
        me=c.rank%16;unsigned peer=l.peer(1,c.rank,v),bytes=0;
        st=wave?Stage::InputTailUDMA:Stage::DispatchUDMA;
        wt=wave?Stage::WaitInputTailUDMA:Stage::WaitDispatchUDMA;
        if(peer!=c.rank){
            // A gateway advertises its own four source slices, before either peer reads them.
            Stage offer=wave?Stage::InputTailGrant:Stage::InputGrant;
            tr.begin(offer);flag(true,Offer0+wave,me,peer);wait(Offer0+wave,v,epoch);tr.end(offer);
        }
        tr.begin(st);
        if(peer!=c.rank){
            for(unsigned h=0;h<4;++h)bytes+=gets(h,peer,wave);
            aclshmemx_udma_qp_quiet(peer,0); // local destinations visible before ACK permits reuse
            flag(true,Ack0+wave,me,peer);
        }
        tr.end(st);tr.bytes(st,bytes);
        if(peer!=c.rank){tr.begin(wt);wait(Ack0+wave,v,epoch);tr.end(wt);}
    }
    __aicore__ void gather(unsigned r) const {
        auto* pairs=(__gm__ uint32_t*)(tmp+work.rows);
        unsigned tok=ReadGmBypassDCache(pairs+2*r)/K,s=tok/c.bs,t=tok%c.bs,pos=t;
        if(s%16==c.rank%16 && s!=c.rank && c.inputMode>=2){
            unsigned x=ReadGmBypassDCache(order(s)+t);
            pos=(x&65535U)+((x&InputEarly)?0:count(s)&65535U);
        }
        GM_ADDR pkt=base+input(s);
        copyBytes(tmp+work.a1+uint64_t(r)*H,pkt+pos*H,H);
        WriteGmBypassDCache((__gm__ uint32_t*)(tmp+work.s1)+r,ReadGmBypassDCache((__gm__ uint32_t*)(pkt+c.bs*H)+t));
    }
};
}
#endif

