#pragma once
// One rank per lane bridges the four hosts. Only receiver-local, generation-tagged
// flags are polled. Grants for reading a gateway and acknowledgements for reuse differ.
#ifdef __DAV_C310_VEC__
namespace G64 {
constexpr unsigned InputEarly=1U<<16,InputMine=1U<<17,InputLive=1U<<18;
template<bool Inverse, bool Masks=false>
__simt_vf__ __aicore__ LAUNCH_BOUND(T) inline void inputOrder(__gm__ int32_t* ids,__gm__ uint32_t* map,
    __gm__ uint32_t* count,unsigned bs,unsigned host,unsigned rank,bool split,__gm__ uint32_t* masks){
    unsigned t=Simt::GetThreadIdx<0>(),lane=t%32,warp=t/32,carry=0;
    __ubuf__ unsigned totals[T/32];
    for(unsigned base=0;base<bs;base+=T){
        unsigned tok=base+t,head=0,mine=0,live=0;
        if(tok<bs)for(unsigned k=0;k<K;++k){
            unsigned id=unsigned(asc_ldcg(ids+tok*K+k)),r=id/P;
            if(r/16!=host)continue;
            live=1U;
            head|=unsigned(!split || id==r*P);
            mine|=unsigned(r==rank);
        }
        if constexpr(Masks){
            // Both waves use the same source order; each warp publishes the
            // original token positions selected by this execution rank.
            unsigned early=Simt::WarpBallotSync(mine && head);
            unsigned late=Simt::WarpBallotSync(mine && !head);
            if(!lane && base+t<bs){
                asc_stcg(masks+2*((base+t)/32),early);
                asc_stcg(masks+2*((base+t)/32)+1,late);
            }
        }
        const unsigned tag=(live<<18)|(mine<<17)|(head<<16);
        unsigned add=head?1U:(live?65536U:0U),sum=add;
        for(unsigned s=1;s<32;s*=2){unsigned x=Simt::WarpShflUpSync(sum,s);if(lane>=s)sum+=x;}
        if(lane==31)totals[warp]=sum;
        Simt::ThreadBarrier();
        unsigned before=carry+sum-add;
        for(unsigned w=0;w<T/32;++w){unsigned n=totals[w];if(w<warp)before+=n;carry+=n;}
        if(tok<bs){
            if constexpr(Inverse){
                // Head tokens occupy the front; tail tokens grow backward from
                // the end. Their counts sum to at most bs, including empty waves.
                if(live)asc_stcg(map+(head?(before&65535U):bs-1-(before>>16)),tok);
            }else asc_stcg(map+tok,tag|(head?(before&65535U):(before>>16)));
        }
        Simt::ThreadBarrier();
    }
    if(!t)asc_stcg(count,carry);
    Simt::ThreadFence();
}

// For each real M block, record which gateway lanes owe first- or second-phase rows.
__simt_vf__ __aicore__ LAUNCH_BOUND(T) inline void tileNeeds(__gm__ uint32_t* pairs,__gm__ uint32_t* maps,
    __gm__ uint32_t* needs,__gm__ uint32_t* ready,unsigned row,unsigned n,unsigned bs){
    unsigned t=Simt::GetThreadIdx<0>(),mask=0;
    if(t<n){
        unsigned tok=asc_ldcg(pairs+2*(row+t))/K;
        bool late=!(asc_ldcg(maps+tok)&InputEarly);
        mask=1U<<((tok/bs)%16+(late?16U:0U));
    }
    for(unsigned d=16;d;d>>=1)mask|=Simt::WarpShflXorSync(mask,d);
    __ubuf__ unsigned warps[T/32];
    if(t%32==0)warps[t/32]=mask;
    Simt::ThreadBarrier();
    if(!t){mask=0;for(unsigned j=0;j<T/32;++j)mask|=warps[j];asc_stcg(needs,mask);asc_stcg(ready,0U);}
    Simt::ThreadFence();
}

struct InputGateway : Gateway {
    GM_ADDR tmp;
    Layout work;
    enum Control : unsigned { MetaNet,MetaLocal,Net0,Net1,Offer0,Offer1,Ack0,Ack1,NetDone0,NetDone1,Got0,Got1,ReturnCredit,InputCredit };
    __aicore__ __gm__ uint32_t* order(unsigned s) const {
        return (__gm__ uint32_t*)(tmp+work.inputMap)+s*c.bs;
    }
    __aicore__ unsigned count(unsigned s) const {
        return ReadGmBypassDCache((__gm__ uint32_t*)(tmp+work.inputCount)+s);
    }
    __aicore__ GM_ADDR ctl(unsigned tag,unsigned lane) const {return base+l.control+(tag*16+lane)*512;}
    __aicore__ void wait(unsigned tag,unsigned lane,unsigned epoch) const {
        const auto start=GetSystemCycle();
        auto* flag=(__gm__ uint32_t*)ctl(tag,lane);
        while(ReadGmBypassDCache(flag)!=epoch){
            if(GetSystemCycle()-start>60000000000ULL){
                if(tag==MetaNet || tag==MetaLocal){
                    const bool local=tag==MetaLocal;
                    const unsigned peer=l.peer(local?1:0,c.rank,lane);
                    AscendC::printf("G64_META_TIMEOUT rank=%u lane=%u peer=%u qp=%u expected=%u observed=%u\n",
                        c.rank,v,peer,local?0U:1U,epoch,ReadGmBypassDCache(flag));
                }
                trap();
            }
        }
        DataSyncBarrier<MemDsbT::DDR>();
    }
    __aicore__ void mark(unsigned tag,unsigned lane,unsigned epoch) const {
        PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();
        WriteGmBypassDCache((__gm__ uint32_t*)ctl(tag,lane),epoch);
    }
    __aicore__ void flag(bool local,unsigned tag,unsigned me,unsigned peer,bool drain=true) const {
        postEpoch(local,ctl(tag,me),peer);
        if(drain && !(c.schedule&DeferredPut))drainQueue(local,peer);
    }
    template<bool Traced>
    __aicore__ void postInputCredit(const StageTrace<Traced>& tr) const {
        if(v<4 && v!=c.rank/16){
            tr.begin(Stage::InputCreditPost);flag(false,InputCredit,c.rank/16,l.peer(0,c.rank,v),false);tr.end(Stage::InputCreditPost);
        }
    }
    template<bool Traced>
    __aicore__ void finishReads(unsigned epoch,const StageTrace<Traced>& tr) const {
        if(!c.inputMode || v>=16 || v==c.rank%16)return;
        // Ordinary waves acquire the ACK at their existing per-wave boundary.
        // FlowNet's final ACK covers both disjoint, immutable source segments.
        if(c.schedule&FlowNet){
            tr.begin(Stage::WaitInputTailUDMA);wait(Ack1,v,epoch);tr.end(Stage::WaitInputTailUDMA);
        }
    }
    // A received credit certifies entry after the peer retired its previous readers.
    // Do not touch incoming storage until that receiver has explicitly entered this generation.
    template<bool Traced>
    __aicore__ void credit(bool returns,unsigned epoch,const StageTrace<Traced>& tr) const {
        if(v>=4)return;
        const unsigned me=c.rank/16,peer=l.peer(0,c.rank,v);
        if(peer==c.rank)return;
        Stage s=returns?Stage::ReturnCredit:Stage::InputCredit;
        tr.begin(s);
        unsigned tag=returns?ReturnCredit:InputCredit;
        if(!(c.schedule&DeferredPut))flag(false,tag,me,peer);
        wait(tag,v,epoch);
        tr.end(s);
    }
    __aicore__ uint64_t input(unsigned source) const {
        if(source==c.rank)return l.publish;
        if(source%16==c.rank%16)return l.hostInputs+(source/16)*l.inputStride;
        return l.inputs+l.sourceSlot(source)*l.inputStride;
    }
    __aicore__ void acquireMetadataScratch() const {
        // copyBytes leaves the last activation in flight on MTE2/MTE3. The
        // first HNS metadata WQE is built by scalar stores at UB offset 1024,
        // inside that 4 KiB copy. Acquire the staging area on its three owners.
        if((c.schedule&(FlowNet|DeferredPut))==(FlowNet|DeferredPut) &&
           v<4 && v!=c.rank/16 && v<c.bs){
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }
    }
    template<bool Traced>
    __aicore__ void metadata(unsigned epoch,const StageTrace<Traced>& tr) const {
        // The same lane grants credit and submits metadata on its own QP. Other
        // lanes need not finish their credit exchange before this one can send.
        if(!(c.schedule&FlowNet)){PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();SyncAll<true>();}
        acquireMetadataScratch();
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
            if(c.schedule&EarlyDispatch)prepareOutgoing(local);
            PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();SyncAll<true>();
        }
        if((c.schedule&EarlyDispatch) && v<4){
            // This peer granted this epoch's input credit before its metadata PUT.
            // Head and tail occupy only [0, bs*H); metadata starts at bs*H.
            postNet(0,epoch,tr,false);
            postNet(1,epoch,tr,false);
        }
    }
    __aicore__ __gm__ uint32_t* getMasks(unsigned source) const {
        return (__gm__ uint32_t*)(tmp+work.getMasks)+source*2*((c.capacity+31)/32);
    }
    template<bool Inverse=false,bool Masks=false>
    __aicore__ void planOrder(unsigned index,unsigned host,__gm__ int32_t* ids) const {
        Simt::VF_CALL<inputOrder<Inverse,Masks>>(Simt::Dim3{T},ids,order(index),
            (__gm__ uint32_t*)(tmp+work.inputCount)+index,c.bs,host,c.rank,c.inputMode>=3,Masks?getMasks(index):nullptr);
    }
    __aicore__ void packOutgoing(unsigned lane,unsigned lanes) const {
        for(unsigned j=lane;j<4*c.bs;j+=lanes){
            unsigned h=j/c.bs,t=j%c.bs;
            if(h==c.rank/16)continue;
            unsigned x=ReadGmBypassDCache(order(64+h)+t);
            if(!(x&InputLive))continue;
            unsigned pos=(x&65535U)+((x&InputEarly)?0:count(64+h)&65535U);
            copyBytes(base+l.tx+(uint64_t(h)*c.bs+pos)*H,base+l.publish+t*H,H);
        }
    }
    // A worker owns fixed output rows in each host's BS-row window. Its route
    // entry chooses only the source row; no map entry contributes to a store address.
    __aicore__ void packOutputRows(unsigned lane,unsigned lanes) const {
        for(unsigned host=0;host<4;++host){
            if(host==c.rank/16)continue;
            const unsigned lengths=count(64+host);
            const unsigned head=lengths&65535U,tail=lengths>>16,rows=head+tail;
            if(rows>c.bs)trap();
            auto* sourceRows=order(64+host);
            auto* dest=base+l.tx+uint64_t(host)*c.bs*H;
            for(unsigned p=lane;p<rows;p+=lanes){
                const unsigned slot=p<head?p:c.bs-1-(p-head);
                const unsigned token=ReadGmBypassDCache(sourceRows+slot);
                if(token>=c.bs)trap();
                copyBytes(dest+uint64_t(p)*H,base+l.publish+uint64_t(token)*H,H);
            }
        }
    }
    // The local, already-remapped TopK is published before the first input credit.
    // Lanes 16+ can work while lanes 0..15 own the metadata QPs. The two existing
    // metadata barriers publish the four orders first, then the packed TX rows.
    __aicore__ void prepareOutgoing(bool local) const {
        if(v<16)return;
        const unsigned lane=v-16;
        if(!local){
            if(lane>=4)return;
            // copyBytes ends with an MTE3 -> MTE2 wait. Hand the low UB used by
            // the deferred activation copies to the VF before it sets warp totals.
            if((c.schedule&DeferredPut) && v<c.bs){
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }
            auto* ids=(__gm__ int32_t*)(base+l.publish+c.bs*(H+4));
            if(c.bs>=448){
                planOrder<true>(64+lane,lane,ids);
                SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
            }else planOrder(64+lane,lane,ids);
        }else if(c.bs>=448){
            packOutputRows(lane,2*c.cores-16);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }else packOutgoing(lane,2*c.cores-16);
    }
    __aicore__ void plan() const {
        const bool early=c.schedule&EarlyDispatch;
        for(unsigned i=v;i<(early?64U:68U);i+=2*c.cores){
            const unsigned source=i<64?i:c.rank,host=i<64?c.rank/16:i-64;
            auto* ids=(__gm__ int32_t*)tmp+source*c.bs*K;
            if(early && c.bs>=448)planOrder<false,true>(i,host,ids);
            else planOrder(i,host,ids);
        }
        // In the early schedule only this lane's receiver order is produced here.
        // tileNeeds reads other lanes' orders, so the map publication is still collective.
        PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();SyncAll<true>();
        if(!early && c.inputMode>=2)packOutgoing(v,2*c.cores);
        if(!(c.schedule&FlowNet)){PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();SyncAll<true>();}
    }
    // Visit only this rank's tokens, ordered by their original source index.
    // A contiguous token run within one wave also occupies contiguous packet
    // rows. Carry the pending run across word boundaries.
    template<class Submit>
    __aicore__ unsigned maskedGets(unsigned source,unsigned wave,const Submit& submit) const {
        auto* masks=getMasks(source);
        auto* positions=order(source);
        const bool compact=c.inputMode>=2 && source/16!=c.rank/16;
        const unsigned head=compact && wave?(count(source)&65535U):0U;
        unsigned first=0,pos=0,n=0,bytes=0;
        for(unsigned w=0;w<(c.bs+31)/32;++w){
            unsigned bits=ReadGmBypassDCache(masks+2*w+wave);
            while(bits){
                const unsigned offset=__builtin_ctz(bits);
                const unsigned shifted=bits>>offset;
                const unsigned len=shifted==~0U?32U:unsigned(__builtin_ctz(~shifted));
                const unsigned token=32*w+offset;
                if(n && first+n!=token){
                    submit(first,pos,n);n=0;
                }
                if(!n){
                    first=token;
                    pos=compact?(ReadGmBypassDCache(positions+token)&65535U)+head:token;
                }
                n+=len;bytes+=len*H;
                const unsigned end=offset+len;
                bits=end==32?0U:bits&(~0U<<end);
            }
        }
        if(n)submit(first,pos,n);
        return bytes;
    }
    template<class Submit>
    __aicore__ unsigned scannedGets(unsigned source,unsigned wave,const Submit& submit) const {
        unsigned head=count(source)&65535U,first=0,src=0,n=0,bytes=0;
        for(unsigned t=0;t<=c.bs;++t){
            const unsigned x=t<c.bs?ReadGmBypassDCache(order(source)+t):0U;
            bool take=(x&InputMine) && ((x&InputEarly)!=0)==(wave==0);
            if(!take && t<c.bs)continue;
            unsigned pos=(c.inputMode==1 || source/16==c.rank/16)?t:(x&65535U)+(wave?head:0);
            if(n && (t!=first+n || pos!=src+n || !take)){
                submit(first,src,n);
                bytes+=n*H;n=0;
            }
            if(take){if(!n){first=t;src=pos;}++n;}
        }
        return bytes;
    }
    struct InputGet {
        GM_ADDR dest;
        GM_ADDR origin;
        unsigned peer;
        __aicore__ void operator()(unsigned t,unsigned pos,unsigned rows) const {
            aclshmemx_udma_qp_get_nbi<uint8_t,PIPE_S,relaxed>(
                dest+uint64_t(t)*H,origin+uint64_t(pos)*H,nullptr,rows*H,peer,0);
        }
    };
    __aicore__ unsigned issueGets(unsigned h,unsigned peer,unsigned wave,bool useMasks) const {
        const unsigned source=16*h+v;
        const uint64_t origin=h==c.rank/16?l.publish:l.hostInputs+h*l.inputStride;
        const uint64_t dest=l.inputs+l.sourceSlot(source)*l.inputStride;
        const InputGet submit{base+dest,base+origin,peer};
        if(useMasks)return maskedGets(source,wave,submit);
        return scannedGets(source,wave,submit);
    }
    __aicore__ unsigned gets(unsigned h,unsigned peer,unsigned wave) const {
        return issueGets(h,peer,wave,(c.schedule&EarlyDispatch) && c.bs>=448);
    }
    template<bool Traced>
    __aicore__ void postNet(unsigned wave,unsigned epoch,const StageTrace<Traced>& tr,bool drain) const {
        const unsigned me=c.rank/16,peer=l.peer(0,c.rank,v);
        const Stage st=wave?Stage::InputTailRoCE:Stage::DispatchRoCE;
        unsigned bytes=0;tr.begin(st);
        if(peer!=c.rank){
            unsigned n=count(64+v),first=wave?(n&65535U):0;
            unsigned rows=c.inputMode==1?c.bs:(wave?n>>16:n&65535U);
            if(rows){
                auto from=c.inputMode==1?l.publish:l.tx+(uint64_t(v)*c.bs+first)*H;
                auto to=l.hostInputs+me*l.inputStride+first*H;
                aclshmemx_roce_qp_put_nbi<uint8_t>(base+to,base+from,reinterpret_cast<__ubuf__ uint8_t*>(1024),rows*H,peer,1,7);
                bytes=rows*H;
            }
            flag(false,Net0+wave,me,peer,drain);
        }
        tr.end(st);tr.bytes(st,bytes);
    }
    // Only AIVs 0..15 enter; these owners are independent of the FC1 compute group.
    template<bool Traced>
    __aicore__ void payload(unsigned wave,unsigned epoch,const StageTrace<Traced>& tr) const {
        const bool ahead=c.schedule&FlowNet;
        unsigned me=c.rank/16;
        Stage wt=wave?Stage::WaitInputTailRoCE:Stage::WaitDispatchRoCE;
        if(ahead && v!=c.rank%16){
            // MetaLocal[v] already certified this peer's immutable publish area.
            // Queue the same-host source without waiting for three unrelated RoCE arrivals.
            const Stage pre=wave?Stage::LocalTailGet:Stage::LocalHeadGet;
            tr.begin(pre);
            unsigned bytes=gets(c.rank/16,l.peer(1,c.rank,v),wave);
            tr.end(pre);tr.bytes(pre,bytes);
        }
        if(v<4){
            const unsigned peer=l.peer(0,c.rank,v);
            if(!ahead)postNet(wave,epoch,tr,true);
            if(peer!=c.rank){tr.begin(wt);wait(Net0+wave,v,epoch);tr.end(wt);}
            mark(NetDone0+wave,v,epoch);
        }
        for(unsigned i=0;i<4;++i)wait(NetDone0+wave,i,epoch);
        me=c.rank%16;unsigned peer=l.peer(1,c.rank,v),bytes=0;
        Stage st=wave?Stage::InputTailUDMA:Stage::DispatchUDMA;
        wt=wave?Stage::WaitInputTailUDMA:Stage::WaitDispatchUDMA;
        if(peer!=c.rank){
            // A gateway advertises its own four source slices, before either peer reads them.
            Stage offer=wave?Stage::InputTailGrant:Stage::InputGrant;
            tr.begin(offer);flag(true,Offer0+wave,me,peer);wait(Offer0+wave,v,epoch);tr.end(offer);
        }
        tr.begin(st);
        if(peer!=c.rank){
            for(unsigned h=0;h<4;++h)if(!ahead || h!=c.rank/16)bytes+=gets(h,peer,wave);
            aclshmemx_udma_qp_quiet(peer,0); // local destinations visible before ACK permits reuse
            // Both source segments remain immutable through the second wave.
            // The final ACK covers both GET drains. Local input consumers do not need its round trip.
            if(!ahead || wave)flag(true,Ack0+wave,me,peer,!ahead);
        }
        tr.end(st);tr.bytes(st,bytes);
        if(peer!=c.rank && !ahead){tr.begin(wt);wait(Ack0+wave,v,epoch);tr.end(wt);}
    }
    // Map construction and publication use identical ownership. No tile is shared by two AIVs.
    template<bool Build,bool Traced>
    __aicore__ void tiles(unsigned wave,unsigned epoch,const StageTrace<Traced>& tr) const {
        auto* starts=(__gm__ uint32_t*)(tmp+work.starts);
        auto* needs=(__gm__ uint32_t*)(tmp+work.needs);
        auto* seals=(__gm__ uint32_t*)(tmp+work.ready);
        unsigned serial=0;bool first=true;
        for(unsigned e=0;e<P;++e){
            unsigned begin=ReadGmBypassDCache(starts+e),end=ReadGmBypassDCache(starts+e+1),nb=(end-begin+255)/256;
            const unsigned owners=Build?2*c.cores:16U;
            for(unsigned b=(v+owners-serial%owners)%owners;b<nb;b+=owners){
                unsigned index=e*work.tileStride+b,row=begin+256*b,n=end-row<256?end-row:256;
                if constexpr(Build){
                    Simt::VF_CALL<tileNeeds>(Simt::Dim3{T},(__gm__ uint32_t*)(tmp+work.rows),order(0),
                                             needs+index,seals+index,row,n,c.bs);
                }else{
                    unsigned mask=ReadGmBypassDCache(needs+index);
                    if(bool(mask>>16)!=bool(wave))continue;
                    while(mask){
                        unsigned bit=__builtin_ctz(mask);mask&=mask-1;
                        wait(Got0+bit/16,bit%16,epoch);
                    }
                    if(first)tr.begin(wave?Stage::FirstLateSeal:Stage::FirstEarlySeal);
                    gatherRows(row,n);
                    PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();
                    WriteGmBypassDCache(seals+index,epoch);
                    if(first)tr.end(wave?Stage::FirstLateSeal:Stage::FirstEarlySeal);
                    first=false;
                }
            }
            serial+=nb;
        }
    }
    template<bool Traced>
    __aicore__ void stream(unsigned epoch,const StageTrace<Traced>& tr) const {
        if((c.schedule&FlowNet) && !(c.schedule&EarlyDispatch) && v<4){
            postNet(0,epoch,tr,false);
            postNet(1,epoch,tr,false);
        }
        for(unsigned wave=0;wave<2;++wave){
            payload(wave,epoch,tr);mark(Got0+wave,v,epoch);
            tiles<false>(wave,epoch,tr);
        }
        if((c.schedule&FlowNet) && !(c.schedule&DeferredPut)){
            unsigned peer=l.peer(1,c.rank,v);
            if(peer!=c.rank){
                tr.begin(Stage::WaitInputTailUDMA);
                aclshmemx_udma_qp_quiet(peer,0);wait(Ack1,v,epoch);
                tr.end(Stage::WaitInputTailUDMA);
            }
            if(v<4 && v!=c.rank/16){
                tr.begin(Stage::InputNetDrain);
                aclshmemx_roce_qp_quiet<uint8_t>(l.peer(0,c.rank,v),1,reinterpret_cast<__ubuf__ uint8_t*>(1024),7);
                tr.end(Stage::InputNetDrain);
            }
        }
    }
    __aicore__ void gather(unsigned r) const {
        GM_ADDR src;
        GM_ADDR sc;
        gatherSource(r,src,sc);
        copyBytes(tmp+work.a1+uint64_t(r)*H,src,H);
        WriteGmBypassDCache((__gm__ uint32_t*)(tmp+work.s1)+r,ReadGmBypassDCache((__gm__ uint32_t*)sc));
    }
    __aicore__ void gatherSource(unsigned r,GM_ADDR& src,GM_ADDR& sc) const {
        auto* pairs=(__gm__ uint32_t*)(tmp+work.rows);
        unsigned tok=ReadGmBypassDCache(pairs+2*r)/K,s=tok/c.bs,t=tok%c.bs,pos=t;
        if(s%16==c.rank%16 && s!=c.rank && c.inputMode>=2){
            unsigned x=ReadGmBypassDCache(order(s)+t);
            pos=(x&65535U)+((x&InputEarly)?0:count(s)&65535U);
        }
        GM_ADDR pkt=base+input(s);
        src=pkt+uint64_t(pos)*H;
        sc=pkt+uint64_t(c.bs)*H+uint64_t(t)*4;
    }
    __aicore__ void loadGatherRow(unsigned r,unsigned bank) const {
        GM_ADDR src;
        GM_ADDR sc;
        gatherSource(r,src,sc);
        AscendC::GlobalTensor<uint8_t> g; g.SetGlobalBuffer(src);
        AscendC::LocalTensor<uint8_t> ub(AscendC::TPosition::VECCALC,16384U+bank*H,H);
        AscendC::DataCopyExtParams p{1,H,0,0,0};
        AscendC::DataCopyPad(ub,g,p,AscendC::DataCopyPadExtParams<uint8_t>{false,0,0,0});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(bank);
        WriteGmBypassDCache((__gm__ uint32_t*)(tmp+work.s1)+r,ReadGmBypassDCache((__gm__ uint32_t*)sc));
    }
    __aicore__ void storeGatherRow(unsigned r,unsigned bank) const {
        AscendC::GlobalTensor<uint8_t> g; g.SetGlobalBuffer(tmp+work.a1+uint64_t(r)*H);
        AscendC::LocalTensor<uint8_t> ub(AscendC::TPosition::VECCALC,16384U+bank*H,H);
        AscendC::DataCopyExtParams p{1,H,0,0,0};
        AscendC::DataCopyPad(g,ub,p);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(bank);
    }
    // Two-bank row pipeline: next row's MTE2 load overlaps the previous MTE3 store.
    __aicore__ void gatherRows(unsigned row,unsigned n) const {
        if(!n)return;
        loadGatherRow(row,0);
        for(unsigned i=0;i<n;++i){
            const unsigned bank=i&1;
            if(i+1<n){
                const unsigned next=(i+1)&1;
                if(i+1>=2)AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(next);
                loadGatherRow(row+i+1,next);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(bank);
            storeGatherRow(row+i,bank);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>((n-1)&1);
        if(n>=2)AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>((n-2)&1);
    }
};
}
#endif

