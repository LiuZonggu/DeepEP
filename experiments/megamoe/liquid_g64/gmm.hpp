// Copyright (c) 2026, Lu Lu
// G64 tile pipeline adapted from DeepEP f45c539866862a2d858983bfd5ee2030e10e8277.
#pragma once
#include <kernel_operator.h>
#include <c_api/asc_simd.h>
#include "activation_flow.hpp"
namespace G64 {
constexpr uint32_t tile = 256;
constexpr uint32_t tileBytes = tile * tile;
constexpr uint32_t halfBytes = tileBytes / 2;
constexpr uint32_t packedBytes = halfBytes / 2;
constexpr uint32_t metaBytes = tile * 4;
constexpr uint32_t inputBytes = packedBytes + metaBytes;
constexpr uint32_t stages = 3;
constexpr uint32_t emptyFlag = 4;
static_assert(2 * stages * tileBytes <= 512 * 1024);
static_assert(2 * (inputBytes + halfBytes) <= 248 * 1024);
static_assert(tileBytes * sizeof(int32_t) <= 256 * 1024);

// Each AIV owns four contiguous K32 planes of [K32, N256, 32].
// Bit 4 selects the producer on the Cube side of an intra-block event.
__aicore__ inline uint32_t PeerFlag(uint32_t producer, uint32_t id)
{
    return (producer << 4) | id;
}

#ifdef __DAV_C310_VEC__

using namespace AscendC::Reg;

// Each packed K64 group stores low k=j / high k=j+32, matching golden G64.
// Decode in Vector registers so UB remains available to the MTE3 pipeline.
template <uint16_t plane>
__simd_callee__ inline void ExpandPlane(
    __ubuf__ uint8_t* input, __ubuf__ uint8_t* output, AddrReg& src, AddrReg& dst,
    RegTensor<uint16_t>& step, RegTensor<uint16_t>& offset,
    RegTensor<uint8_t>& nibbles, RegTensor<uint16_t>& signBits,
    RegTensor<uint16_t>& byteMask, RegTensor<uint16_t>& highMask,
    RegTensor<uint16_t>& lowOffset, MaskReg& bytes, MaskReg& pairs)
{
    RegTensor<uint8_t> packed;
    RegTensor<uint16_t> value, carry;
    LoadAlign<uint8_t, LoadDist::DIST_NORM>(packed, input + (plane / 2) * tile * 32, src);
    if constexpr (plane % 2 != 0)
        ShiftRights(packed, packed, static_cast<int16_t>(4), bytes);
    And(packed, packed, nibbles, bytes);
    Mul(value, reinterpret_cast<RegTensor<uint16_t>&>(packed), step, pairs);
    Add(value, value, offset, pairs);
    // Each byte wraps independently in the golden W4G64 decoder. Remove
    // the carry from the low byte before interpreting the adjacent weight.
    And(carry, reinterpret_cast<RegTensor<uint16_t>&>(packed), byteMask, pairs);
    Mul(carry, carry, step, pairs);
    Add(carry, carry, lowOffset, pairs);
    And(carry, carry, highMask, pairs);
    Sub(value, value, carry, pairs);
    Xor(value, value, signBits, pairs);
    StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(output + plane * tile * 32,
        reinterpret_cast<RegTensor<uint8_t>&>(value), dst, bytes);
}

__simd_vf__ inline void ExpandK128(__ubuf__ uint8_t* input, __ubuf__ uint8_t* output, bool valid)
{
    auto bytes = CreateMask<uint8_t, MaskPattern::ALL>();
    if (!valid) {
        RegTensor<uint8_t> zero;
        Duplicate<uint8_t, MaskMergeMode::ZEROING>(zero, 0, bytes);
        for (uint16_t i = 0; i < halfBytes / 256; ++i)
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(output + i * 256, zero, bytes);
        return;
    }
    auto pairs = CreateMask<uint16_t, MaskPattern::ALL>();
    auto* params = reinterpret_cast<__ubuf__ uint16_t*>(input + packedBytes);
    RegTensor<uint8_t> nibbles;
    RegTensor<uint16_t> meta, step, offset, byteMask, highMask, lowOffset, signBits;
    Duplicate<uint8_t, MaskMergeMode::ZEROING>(nibbles, 15, bytes);
    Duplicate<uint16_t, MaskMergeMode::ZEROING>(byteMask, 255, pairs);
    Duplicate<uint16_t, MaskMergeMode::ZEROING>(highMask, 0xff00, pairs);
    Duplicate<uint16_t, MaskMergeMode::ZEROING>(signBits, 0x8080, pairs);
    for (uint16_t i = 0; i < tile / 8; ++i) {
        auto metadata = CreateAddrReg<uint16_t>(i, 8);
        auto src = CreateAddrReg<uint8_t>(i, 256);
        auto dst = CreateAddrReg<uint8_t>(i, 256);
        LoadAlign<uint16_t, LoadDist::DIST_E2B_B16>(meta, params, metadata);
        And(step, meta, byteMask, pairs);
        ShiftRights(lowOffset, meta, static_cast<int16_t>(8), pairs);
        Muls(offset, lowOffset, static_cast<uint16_t>(257), pairs);
        ExpandPlane<0>(input, output, src, dst, step, offset, nibbles, signBits, byteMask, highMask, lowOffset, bytes, pairs);
        ExpandPlane<1>(input, output, src, dst, step, offset, nibbles, signBits, byteMask, highMask, lowOffset, bytes, pairs);
        LoadAlign<uint16_t, LoadDist::DIST_E2B_B16>(meta, params + tile, metadata);
        And(step, meta, byteMask, pairs);
        ShiftRights(lowOffset, meta, static_cast<int16_t>(8), pairs);
        Muls(offset, lowOffset, static_cast<uint16_t>(257), pairs);
        ExpandPlane<2>(input, output, src, dst, step, offset, nibbles, signBits, byteMask, highMask, lowOffset, bytes, pairs);
        ExpandPlane<3>(input, output, src, dst, step, offset, nibbles, signBits, byteMask, highMask, lowOffset, bytes, pairs);
    }
}
// Input is already in G64's [step,bias] format, two successive K64 groups.
__simd_vf__ inline void splitAdd(__ubuf__ uint8_t* x,__ubuf__ uint8_t* y) {
    auto lanes=asc_create_mask_b8(PAT_ALL); auto pairs=asc_create_mask_b16(PAT_ALL);
    vector_uint8_t nib; vector_uint16_t bytemask,sign;
    asc_duplicate_scalar(nib,uint8_t(15)); asc_duplicate_scalar(bytemask,uint16_t(255));
    asc_duplicate_scalar(sign,uint16_t(0x8080));
    auto* meta=reinterpret_cast<__ubuf__ uint16_t*>(x+16384);
    for(uint16_t i=0;i<32;++i){
        #pragma unroll
        for(unsigned g=0;g<2;++g){
            vector_uint16_t sb,step,bias,lp,hp;
            vector_uint8_t packed,lo,hi;
            asc_loadalign_brc_elem2datablock(sb,meta+256*g+i*8);
            asc_and(step,sb,bytemask,pairs);
            asc_shiftright_scalar(bias,sb,int16_t(8),pairs);
            asc_mul_scalar(bias,bias,uint16_t(257),pairs);
            asc_xor(bias,bias,sign,pairs);
            asc_loadalign(packed,x+g*8192+i*256);
            asc_and(lo,packed,nib,lanes);
            asc_shiftright_scalar(hi,packed,int16_t(4),lanes);
            asc_mul(lp,reinterpret_cast<vector_uint16_t&>(lo),step,pairs);
            asc_mul(hp,reinterpret_cast<vector_uint16_t&>(hi),step,pairs);
            asc_add(lo,reinterpret_cast<vector_uint8_t&>(lp),reinterpret_cast<vector_uint8_t&>(bias),lanes);
            asc_add(hi,reinterpret_cast<vector_uint8_t&>(hp),reinterpret_cast<vector_uint8_t&>(bias),lanes);
            asc_storealign(y+2*g*8192+i*256,lo,lanes);
            asc_storealign(y+(2*g+1)*8192+i*256,hi,lanes);
        }
    }
}

__aicore__ inline void Produce(__gm__ uint8_t* packed, __gm__ uint8_t* params,
                               uint32_t group, uint32_t sequence, bool valid, bool streamWeight,unsigned mode)
{
    const uint32_t producer = get_subblockid();
    const uint32_t bank = sequence % 2;
    const uint32_t slot = sequence % stages;
    auto* input = reinterpret_cast<__ubuf__ uint8_t*>(bank * inputBytes);
    auto* output = reinterpret_cast<__ubuf__ uint8_t*>(2 * inputBytes + bank * halfBytes);
    auto* l1 = reinterpret_cast<__cbuf__ uint8_t*>(slot * tileBytes + producer * halfBytes);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(bank);
    if (valid && (mode&1U)) {
        copy_gm_to_ubuf_align_v2(input,packed+uint64_t(group/2)*inputBytes,
            0,1,inputBytes,0,0,false,streamWeight?uint8_t(asc_load_l2_cache_mode::NOTALLOC_KEEP):0,0,0);
    } else if (valid) {
        copy_gm_to_ubuf_align_v2(input, packed + uint64_t(group) * tile * 32,
                                 0, 1, packedBytes, 0, 0, false,
                                 streamWeight ? uint8_t(asc_load_l2_cache_mode::NOTALLOC_KEEP) : 0, 0, 0);
        copy_gm_to_ubuf_align_v2(input + packedBytes, params + uint64_t(group) * tile * 2,
                                 0, 1, metaBytes, 0, 0, false, 0, 0, 0);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(bank);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(bank);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(bank);
    if(valid && (mode&2U))asc_vf_call<splitAdd>(input,output);
    else ExpandK128(input, output, valid);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(bank);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(bank);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(bank);
    asc_sync_intra_wait(PIPE_MTE3, emptyFlag + slot);
    copy_ubuf_to_cbuf(l1, output, 0, 1, halfBytes / 32, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(bank);
    asc_sync_intra_arrive(PIPE_MTE3, PeerFlag(producer, slot));
}
#endif

#ifdef __DAV_C310_CUBE__
__aicore__ inline void Consume(__gm__ int8_t* x, uint32_t k, uint32_t m, uint32_t sequence, bool first, bool last)
{
    const uint32_t slot = sequence % stages;
    const uint32_t mBlocks = (m + 15) / 16;
    auto* a = reinterpret_cast<__cbuf__ int8_t*>((stages+slot)*tileBytes);
    auto* b = reinterpret_cast<__cbuf__ int8_t*>(slot * tileBytes);
    auto* acc = reinterpret_cast<__cc__ int32_t*>(0);
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
        asc_set_gm2l1_nz_para(1, 1, mBlocks * 16, 0);
        asc_copy_gm2l1_nd2nz(a, x, k, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, m, tile, 0, false);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
    }
    for (uint32_t part = 0; part < 2; ++part) {
        auto* left = reinterpret_cast<__ca__ int8_t*>(part * halfBytes);
        auto* right = reinterpret_cast<__cb__ int8_t*>(part * halfBytes);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(part);
        asc_copy_l12l0a(left, a, 0, part * 4, mBlocks, 4, mBlocks, mBlocks);
        asc_sync_intra_wait(PIPE_MTE1, PeerFlag(part, slot));
        asc_copy_l12l0b(right, b, 0, part * 4, 16, 4, 16, 16);
        asc_sync_intra_arrive(PIPE_MTE1, PeerFlag(part, emptyFlag + slot));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(part);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(part);
        const auto flag = last && part == 1 ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP;
        asc_mmad(acc, left, right, m, 128, tile, flag, true, false, first && part == 0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(part);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
}
#endif

// Only the local Cube must wait for its two weight producers to retire the
// previous L1 ring credits. Event 7 is disjoint from data 0..2 and credits 4..6.
__aicore__ inline void nextProjection(){
#ifdef __DAV_C310_VEC__
    asc_sync_intra_arrive(PIPE_MTE3,PeerFlag(get_subblockid(),7));
#elif defined(__DAV_C310_CUBE__)
    for(unsigned p=0;p<2;++p)asc_sync_intra_wait(PIPE_MTE1,PeerFlag(p,7));
#endif
}
struct TileSeals {
    __gm__ uint32_t* needs;
    __gm__ uint32_t* ready;
    unsigned stride,epoch;
};
template<unsigned K, unsigned N,int Half=-1,bool Stream=false,bool Traced=false>
__aicore__ inline void Project(__gm__ int8_t* x, GM_ADDR w, GM_ADDR meta, __gm__ uint32_t* starts,
                               __gm__ int32_t* dots, uint32_t experts, uint32_t cores,__gm__ uint32_t* cut=nullptr,unsigned weightMode=0,
                               TileSeals seals={},const StageTrace<Traced>* tr=nullptr,ActivationTiles flow={}) {
#if defined(__DAV_C310_VEC__) || defined(__DAV_C310_CUBE__)
    using namespace AscendC;
#ifdef __DAV_C310_CUBE__
    for (uint32_t s=0; s<stages; ++s) {
        SetFlag<HardEvent::MTE1_MTE2>(s);
        for (uint32_t p=0; p<2; ++p) asc_sync_intra_arrive(PIPE_MTE1, PeerFlag(p,emptyFlag+s));
    }
    for (uint32_t p=0; p<2; ++p) SetFlag<HardEvent::M_MTE1>(p);
    asc_set_l0c_copy_nz_para(1,0,0);
#else
    for (uint32_t b=0; b<2; ++b) { SetFlag<HardEvent::V_MTE2>(b); SetFlag<HardEvent::MTE3_V>(b); }
#endif
    uint32_t sequence=0;
    bool firstTile=true,sampled=false;
    const unsigned dstStride=flow.up?H:N;
    constexpr uint32_t columns=N/tile;
    for(unsigned pass=0;pass<(Stream?2U:1U);++pass){
        uint32_t task=GetBlockIdx()/GetTaskRation()-(Stream?8U:0U),begin=0;
        for (uint32_t e=0; e<experts; ++e) {
            if constexpr(Half==0)begin=ReadGmBypassDCache(starts+e);
            if constexpr(Half==1)begin=ReadGmBypassDCache(cut+e);
            const uint32_t end=Half==0?ReadGmBypassDCache(cut+e):ReadGmBypassDCache(starts+e+1);
            const uint32_t tasks=((end-begin+tile-1)/tile)*columns;
            for (;task<tasks;task+=cores) {
                const uint32_t row=begin+task/columns*tile, col=task%columns;
                const uint32_t m=end-row<tile?end-row:tile;
                if constexpr(Stream){
                    const unsigned index=e*seals.stride+task/columns;
                    if(bool(ReadGmBypassDCache(seals.needs+index)>>16)!=bool(pass))continue;
#ifdef __DAV_C310_CUBE__
                    const auto started=GetSystemCycle();
                    while(ReadGmBypassDCache(seals.ready+index)!=seals.epoch)
                        if(GetSystemCycle()-started>60000000000ULL)trap();
                    DataSyncBarrier<MemDsbT::DDR>();
                    if(firstTile)tr->begin(Stage::FC1FirstTile);
#endif
                }
                if constexpr(K==I)if(flow.up){
                    const unsigned owners=cores<columns?cores:columns;
                    // A pair may own more than one N column on the 8-pair tail.
                    // Prepare every shard once, before sending any weights for this M block.
                    if(col<owners){
                        auto* done=flow.down+(((Half==1?P:0)+e)*flow.stride+task/columns)*flow.downOwners;
#ifdef __DAV_C310_VEC__
                        flow.prepare(e,ReadGmBypassDCache(starts+e),row,m,col,owners,dots,x,done,tr,
                                     Half==1?Stage::ActTailBlock:Stage::ActHeadBlock,sampled);
#else
                        ActivationTiles::wait(done,activationShards(m,owners));
                        if constexpr(Traced)if(!sampled)tr->begin(Half==1?Stage::DownTailBlock:Stage::DownHeadBlock);
#endif
                    }
                }
                for (uint32_t g=0;g<K/tile;++g,++sequence) {
#ifdef __DAV_C310_VEC__
                    Produce(w,meta,((e*columns+col)*(K/64)+g*4+get_subblockid()*2),
                            sequence,true,end-begin<=tile,weightMode);
#else
                    Consume(x+uint64_t(row)*K+g*tile,K,m,sequence,g==0,g+1==K/tile);
#endif
                }
#ifdef __DAV_C310_CUBE__
                asc_copy_l0c2gm(dots+uint64_t(row)*dstStride+col*tile,reinterpret_cast<__cc__ int32_t*>(0),
                    tile,m,dstStride,(m+15)/16*16,asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                    asc_unit_flag_mode::ENABLE_UPDATE,QuantMode_t::NoQuant,asc_relu_pre_mode::NONE,false,true,false,false);
                if constexpr(N==2*I)if(flow.up){
                    ActivationTiles::columnReady(flow.up+(e*flow.stride+task/columns)*flow.upCols+col);
                }
                if constexpr(K==I && Traced)if(flow.up && !sampled){
                    tr->end(Half==1?Stage::DownTailBlock:Stage::DownHeadBlock);sampled=true;
                }
                if constexpr(Stream)if(firstTile){tr->end(Stage::FC1FirstTile);firstTile=false;}
#endif
            }
            task-=tasks; begin=end;
        }
    }
#ifdef __DAV_C310_CUBE__
    SetFlag<HardEvent::FIX_S>(0); WaitFlag<HardEvent::FIX_S>(0);
    for (uint32_t b=0;b<2;++b) WaitFlag<HardEvent::M_MTE1>(b);
    for (uint32_t s=0;s<stages;++s) WaitFlag<HardEvent::MTE1_MTE2>(s);
#else
    for (uint32_t b=0;b<2;++b) { WaitFlag<HardEvent::V_MTE2>(b); WaitFlag<HardEvent::MTE3_V>(b); }
    for (uint32_t s=0;s<stages;++s) asc_sync_intra_wait(PIPE_MTE3,emptyFlag+s);
#endif
#endif
}
} // namespace G64
