#pragma once
#include <cstdint>
namespace G64 {
constexpr unsigned H=4096, I=1536, K=8, E=10, P=E+1;
// Slot E duplicates the paired rank's logical slot zero. Publish exactly one
// destination per hit. The original TopK position and probability never change.
#ifdef __DAV_C310_VEC__
__simt_callee__
#endif
inline int physicalId(int logical,unsigned source,unsigned world){
    if(unsigned(logical)>=world*E)return -1;
    if(unsigned(logical)==(source^1U)*E)return source*P+E;
    return (unsigned(logical)/E)*P+unsigned(logical)%E;
}
enum Schedule : unsigned { FlowNet=1U, FlowMath=2U, DeferredPut=8U, EarlyDispatch=16U, EarlyFold=32U,
                           SegmentedReturn=64U, EarlyTailPut=128U, FoldWaitQuiet=256U };
struct Shape { uint32_t world, rank, bs, capacity, cores, weights, directReturn, inputMode, schedule, chunks; };
#ifdef __NPU_DEVICE__
#define G64_HD __aicore__ inline
#else
#define G64_HD inline
#endif
G64_HD unsigned activationShards(unsigned rows,unsigned pairs){
    const unsigned batches=(rows+7)/8; // eight SIMT warps process eight independent rows
    return batches<2*pairs?batches:2*pairs;
}
G64_HD uint64_t align(uint64_t v) { return (v+511)/512*512; }
struct Layout {
    uint64_t ids, probs, inputs, returns, wire, bins, starts, rows, inverse, a1, s1, a2, s2, dots, staged, returnMap, inputMap, inputCount, needs, ready, projected, activated, getMasks, scratch;
    unsigned tileStride;
    G64_HD explicit Layout(Shape c) {
        uint64_t tokens=uint64_t(c.world)*c.capacity, hits=tokens*K;
        ids=align((c.world+2*c.cores)*64); probs=ids+align(c.capacity*K*4);
        inputs=probs+align(c.capacity*K*4); returns=inputs+tokens*(H+64);
        wire=align(returns+tokens*(H+64));
        bins=align(tokens*K*8); starts=bins+align(P*32*4); rows=starts+512;
        inverse=rows+align(hits*8); a1=inverse+align(hits*4); s1=a1+hits*H;
        a2=s1+align(hits*4); s2=a2+hits*I; dots=s2+align(hits*4);
        staged=dots+hits*H*4;
        // A token can hit a given expert only once in its distinct TopK.
        returnMap=staged+P*((tokens+31)/32)*32*sizeof(uint32_t);
        inputMap=align(returnMap+2*tokens*sizeof(uint32_t));
        inputCount=inputMap+align((c.world+4)*c.capacity*4);
        tileStride=(tokens+255)/256; // worst case: every source token chooses this expert once
        needs=inputCount+512;ready=needs+align(P*tileStride*4);
        projected=ready+align(P*tileStride*4);activated=projected+align(P*tileStride*(2*I/256)*4);
        getMasks=activated+align(2*P*tileStride*(2*H/256)*4);
        scratch=getMasks+(c.world==64 && c.capacity>=448?align(c.world*2*((c.capacity+31)/32)*4):0);
    }
};
struct GatewayLayout {
    static constexpr unsigned flagStride=512;
    // Reuse the unused second half of each mailbox for the head epoch. The
    // tail uses the original completion word, including at final retirement.
    G64_HD uint64_t localReturnCommit(unsigned lane,bool head) const {
        return flags+(2*16+lane)*flagStride+(head?flagStride/2:0);
    }
    G64_HD uint64_t returnCommit(unsigned h,bool head=false) const {
        return flags+(3*16+h)*flagStride+(head?flagStride/2:0);
    }
    G64_HD static unsigned tokenCut(unsigned bs){return (bs+1)/2;}
    // Completed source hosts form a prefix of the FC2 wave. Their payloads
    // are issued before the CombineTail join; the segment commit stays after it.
    G64_HD static unsigned prepostedHosts(unsigned waveHosts,bool head,unsigned schedule){
        return (head || (schedule&EarlyTailPut))?waveHosts:0;
    }
    struct Transfer { uint64_t src,dst; unsigned len; };
    G64_HD Transfer returnPart(unsigned rank,unsigned host,unsigned headRows,unsigned totalRows,bool head) const {
        const unsigned split=header+headRows*(H+64);
        const unsigned offset=head?0:split;
        return {finalPacket(host,rank/16)+offset,returns+(rank/16)*packedStride+offset,
                head?split:(totalRows-headRows)*(H+64)};
    }
    G64_HD static bool local(unsigned phase){return phase==1||phase==2;}
    G64_HD static unsigned sourceSlot(unsigned r){return r%16*4+r/16;}
    G64_HD static unsigned peer(unsigned phase,unsigned r,unsigned v){return local(phase)?r/16*16+v:v*16+r%16;}
    G64_HD Transfer transfer(unsigned phase,unsigned r,unsigned v,unsigned h,unsigned bs,unsigned live) const {
        const unsigned me=local(phase)?r%16:r/16;
        if(phase==0)return {publish,hostInputs+me*inputStride,packet(bs)};
        if(phase==1)return {hostInputs,inputs+me*4*inputStride,4*inputStride};
        if(phase==2)return {send+(v*4+h)*returnStride,hostReturns+(h*16+me)*returnStride,bs*(H+64)};
        return {packedSend+v*packedStride,returns+me*packedStride,header+live*(H+64)};
    }
    G64_HD uint64_t finalPacket(unsigned h,unsigned host) const {
        return (h==host?returns:hostReturns)+h*packedStride;
    }
    uint64_t flags,control,publish,hostInputs,inputs,send,hostReturns,returns,tx,packedSend,bytes;
    uint32_t inputStride,returnStride,header,packedStride;
    G64_HD static uint32_t packet(uint32_t bs){return bs*(H+4+2*K*4);}
    G64_HD explicit GatewayLayout(Shape c){
        // When cross-epoch credit is shared, keep incoming metadata from aliasing
        // an earlier invocation's final output, even if consecutive BS values differ.
        const uint32_t cap=c.schedule&FlowNet?c.capacity:c.bs;
        inputStride=align(packet(cap));returnStride=align(cap*(H+64));
        header=align((c.bs+1)*4);packedStride=align(align((cap+1)*4)+K*cap*(H+64));
        // Keep peer-written areas disjoint across generations even when the active strides change.
        const bool deferred=c.schedule&DeferredPut;
        const uint64_t inArea=deferred?align(packet(c.capacity)):inputStride;
        const uint64_t retArea=deferred?align(c.capacity*(H+64)):returnStride;
        flags=512;control=flags+4*16*512;publish=control+14*16*512;hostInputs=publish+inArea;
        inputs=hostInputs+4*inArea;send=inputs+64*inArea;
        hostReturns=send+64*retArea;returns=hostReturns+64*retArea;
        tx=returns+4*(deferred?align(align((c.capacity+1)*4)+K*c.capacity*(H+64)):packedStride);
        bytes=tx+4*uint64_t(cap)*H;
        // Fixed UDMA return sources in send must survive until their owner's final drain.
        // Dense dispatch never writes tx; compact dispatch still owns its tx source too.
        packedSend=send;
        if(deferred && !c.directReturn){
            packedSend=c.inputMode>=2?bytes:tx;
            bytes=packedSend+4*packedStride;
        }
    }
};
#undef G64_HD
}
