// Run the device transfer descriptors against labelled first/last bytes without an NPU.
#include "layout.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <map>

using namespace G64;
using Memory=std::array<std::map<uint64_t,unsigned>,64>;
int main(){
    for(unsigned bs:{4U,10U,60U,448U,512U}){
        GatewayLayout l({64,0,bs,512,28});
        Memory memory;
        auto mark=[&](unsigned r,uint64_t at,unsigned size,unsigned tag){
            memory[r][at]=tag;memory[r][at+size-1]=tag;
        };
        auto expect=[&](unsigned r,uint64_t at,unsigned size,unsigned tag){
            assert(memory[r].at(at)==tag && memory[r].at(at+size-1)==tag);
        };
        auto phase=[&](unsigned n){
            for(unsigned r=0;r<64;++r)for(unsigned v=0;v<(l.local(n)?16U:4U);++v){
                unsigned p=l.peer(n,r,v);
                if(l.local(n))assert(p/16==r/16);
                else assert(p%16==r%16);
                for(unsigned h=0;h<(n==2?4U:1U);++h){
                    auto a=l.transfer(n,r,v,h,bs);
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
        phase(2);phase(3);
        for(unsigned source=0;source<64;++source)for(unsigned e=0;e<64;++e)
            expect(source,l.returns+e*l.returnStride,bs*(H+64),source*64+e);
        std::printf("EP64 BS%u: 4096 ordered source/expert pairs passed\n",bs);
    }
}
