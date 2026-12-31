// Run the device transfer descriptors against labelled first/last bytes without an NPU.
#include "layout.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <map>
#include <set>

using namespace G64;
using Memory=std::array<std::map<uint64_t,unsigned>,64>;
static void testReturnSegments(){
    for(unsigned bs:{60U,61U,448U,511U,512U}){
        Shape c{64,0,bs,512,28,0,1,4,FlowNet|DeferredPut|EarlyFold};GatewayLayout whole(c);
        c.schedule|=SegmentedReturn;GatewayLayout g(c);
        assert(g.bytes==whole.bytes && g.returns==whole.returns && g.header==whole.header);
        std::set<uint64_t> flags;
        for(bool head:{true,false}){
            for(unsigned lane=0;lane<16;++lane){
                auto at=g.localReturnCommit(lane,head);assert(at%32==0 && flags.insert(at/32).second);
            }
            for(unsigned h=0;h<4;++h){
                auto at=g.returnCommit(h,head);assert(at%32==0 && at+4<=g.control && flags.insert(at/32).second);
            }
        }
        const unsigned cut=g.tokenCut(bs);
        assert(cut+(bs/2)==bs);
        for(unsigned rank=0;rank<64;++rank)for(unsigned host=0;host<4;++host){
            for(unsigned a:{0U,1U,cut*K})for(unsigned b:{0U,1U,(bs-cut)*K}){
                auto head=g.returnPart(rank,host,a,a+b,true),tail=g.returnPart(rank,host,a,a+b,false);
                assert(head.src==g.finalPacket(host,rank/16) && head.dst==g.returns+(rank/16)*g.packedStride);
                assert(tail.src==head.src+head.len && tail.dst==head.dst+head.len);
                assert(head.len==g.header+a*(H+64) && tail.len==b*(H+64));
                assert(tail.src+tail.len<=head.src+g.packedStride && tail.dst+tail.len<=head.dst+g.packedStride);
            }
        }
    }
}
static void testFirstWaveOwnership(){
    constexpr unsigned two=FlowNet|DeferredPut|EarlyFold|SegmentedReturn;
    for(unsigned wave:{0U,2U})for(unsigned flags:{two,two|EarlyTailPut}){
        for(bool head:{true,false}){
            const unsigned pre=GatewayLayout::prepostedHosts(wave,head,flags);
            // Each segment is visited once per source host. A row can be
            // preposted only when its whole source rank has finished Combine.
            for(unsigned src=0;src<64;++src){
                bool beforeJoin=src<32 && wave==2 && (head || (flags&EarlyTailPut));
                assert((unsigned(beforeJoin)+unsigned(src/16>=pre))==1);
            }
        }
    }
}
int main(){
    testReturnSegments();
    testFirstWaveOwnership();
    for(unsigned src=0;src<64;++src)for(int id=0;id<int(64*E);++id){
        int dst=physicalId(id,src,64);
        unsigned rank=dst/P,slot=dst%P;
        unsigned logical=slot==E?(rank^1U)*E:rank*E+slot;
        assert(logical==unsigned(id));
        assert((slot==E)==(unsigned(id)==(src^1U)*E));
        assert(slot!=E || rank==src);
    }
    for(unsigned cores:{1U,3U,8U,16U,20U,28U})for(unsigned m=1;m<=256;++m){
        const unsigned owners=cores<16?cores:16,shards=activationShards(m,owners);
        assert(shards && shards<=2*owners);
        unsigned next=0;for(unsigned a=0;a<shards;++a){
            unsigned lo=m*a/shards,hi=m*(a+1)/shards;assert(lo==next && lo<hi);next=hi;
        }
        assert(next==m);
    }
    for(unsigned bs:{4U,10U,60U,448U,512U}){
        Shape shape{64,0,bs,512,28};Layout work(shape);GatewayLayout g(shape);
        assert(work.tileStride>=(64*bs+255)/256);
        assert(work.needs+P*work.tileStride*4<=work.ready && work.ready+P*work.tileStride*4<=work.projected);
        assert(work.projected+P*work.tileStride*12*4<=work.activated);
        assert(work.activated+2*P*work.tileStride*32*4<=work.scratch);
        assert(g.finalPacket(2,2)==g.returns+2*g.packedStride);
        assert(g.finalPacket(0,2)==g.hostReturns && g.finalPacket(3,2)+g.packedStride<=g.returns);
        assert(g.tx+4*uint64_t(bs)*H<=g.bytes && g.control+14*16*512<=g.publish);
        shape.schedule=FlowNet;GatewayLayout flow(shape);shape.bs=shape.capacity;GatewayLayout full(shape);
        assert(flow.publish==full.publish && flow.hostInputs==full.hostInputs && flow.inputs==full.inputs);
        assert(flow.send==full.send && flow.hostReturns==full.hostReturns && flow.returns==full.returns);
        assert(flow.packedStride==full.packedStride && flow.bytes==full.bytes);
        assert(flow.header==align((bs+1)*4) && flow.header+bs*K*(H+64)<=flow.packedStride);
        for(unsigned cap:{bs,512U})for(unsigned input:{0U,1U,2U,4U})for(unsigned direct:{0U,1U}){
            Shape x{64,0,bs,cap,28,0,direct,input,DeferredPut|(input==4?FlowNet:0U)};
            GatewayLayout live(x);x.bs=cap;GatewayLayout allocation(x);
            assert(live.bytes<=allocation.bytes);
            assert(live.publish==allocation.publish && live.hostInputs==allocation.hostInputs);
            assert(live.inputs==allocation.inputs && live.send==allocation.send);
            assert(live.hostReturns==allocation.hostReturns && live.returns==allocation.returns && live.tx==allocation.tx);
            assert(live.hostInputs+4*live.inputStride<=live.inputs && live.inputs+64*live.inputStride<=live.send);
            assert(live.send+64*live.returnStride<=live.hostReturns && live.hostReturns+64*live.returnStride<=live.returns);
            if(!direct){
                assert(live.packedSend>=live.tx+(input>=2?uint64_t(4)*bs*H:0));
                assert(live.packedSend+4*live.packedStride<=live.bytes);
                for(unsigned h=0;h<4;++h)assert(live.transfer(3,0,h,0,bs,bs*K).src==live.packedSend+h*live.packedStride);
            }else{
                assert(live.finalPacket(1,0)+live.packedStride<=live.returns);
                assert(live.finalPacket(0,0)+live.packedStride<=live.tx);
            }
        }
        GatewayLayout l({64,0,bs,512,28});
        Memory memory;
        auto mark=[&](unsigned r,uint64_t at,unsigned size,unsigned tag){
            memory[r][at]=tag;memory[r][at+size-1]=tag;
        };
        auto expect=[&](unsigned r,uint64_t at,unsigned size,unsigned tag){
            assert(memory[r].at(at)==tag && memory[r].at(at+size-1)==tag);
        };
        unsigned live[64][4]={};
        auto phase=[&](unsigned n){
            for(unsigned r=0;r<64;++r)for(unsigned v=0;v<(l.local(n)?16U:4U);++v){
                unsigned p=l.peer(n,r,v);
                if(l.local(n))assert(p/16==r/16);
                else assert(p%16==r%16);
                for(unsigned h=0;h<(n==2?4U:1U);++h){
                    auto a=l.transfer(n,r,v,h,bs,live[r][v%4]);
                    assert(a.src+a.len<=l.bytes && a.dst+a.len<=l.bytes);
                    for(auto it=memory[r].lower_bound(a.src);it!=memory[r].end() && it->first<a.src+a.len;++it){
                        bool fresh=memory[p].emplace(a.dst+it->first-a.src,it->second).second;
                        assert(fresh); // An overlapping destination would lose a peer's data.
                    }
                }
            }
        };
        for(unsigned source=0;source<64;++source)mark(source,l.publish,l.packet(bs),source);
        phase(0);phase(1);
        for(unsigned e=0;e<64;++e)for(unsigned source=0;source<64;++source){
            unsigned slot=l.sourceSlot(source);
            expect(e,l.inputs+slot*l.inputStride,l.packet(bs),source);
            mark(e,l.send+slot*l.returnStride,bs*(H+64),source*64+e);
        }
        phase(2);
        for(unsigned gw=0;gw<64;++gw){
            memory[gw].erase(memory[gw].lower_bound(l.send),memory[gw].lower_bound(l.hostReturns));
            for(unsigned h=0;h<4;++h){
                unsigned source=h*16+gw%16;
                // Mark every expert at the gateway after UDMA, then send variable-sized RoCE packets.
                for(unsigned lane=0;lane<16;++lane)
                    expect(gw,l.hostReturns+(h*16+lane)*l.returnStride,bs*(H+64),source*64+gw/16*16+lane);
                unsigned rows=live[gw][h]=(gw*3+h)%(bs*K+1);
                auto packet=l.send+h*l.packedStride;
                mark(gw,packet,l.header,source*64+gw/16);
                if(rows)mark(gw,packet+l.header,rows*(H+64),source*64+gw/16+4096);
            }
        }
        phase(3);
        for(unsigned source=0;source<64;++source)for(unsigned h=0;h<4;++h){
            auto packet=l.returns+h*l.packedStride;
            unsigned rows=live[h*16+source%16][source/16];
            expect(source,packet,l.header,source*64+h);
            if(rows)expect(source,packet+l.header,rows*(H+64),source*64+h+4096);
            assert(memory[source].count(packet+l.header+rows*(H+64))==0 ||
                   packet+l.header+rows*(H+64)==packet+l.packedStride);
        }
        std::printf("EP64 BS%u: 4096 ordered source/expert pairs passed\n",bs);
    }
}
