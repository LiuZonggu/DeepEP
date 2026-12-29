"""Independent rank-local reference using the supplied W4A8-G64 primitives."""
import sys
from pathlib import Path
import torch
import torch.distributed as dist

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"golden"))
import w4a8_g64_op_golden as g
from runtime import E,H,I,K,pack_weights,exchange_partner


def make_pack(k,n,rank,device,seed):
    # Each expert/channel has independent codes, affine metadata and FP32 channel scales.
    gen=torch.Generator().manual_seed(seed+rank)
    def byte(shape,low,high):
        return torch.randint(low,high,shape,generator=gen,dtype=torch.uint8).to(device)
    packed=byte((E,n,k//2),0,256).view(torch.int8)
    steps=byte((E,k//64,n),1,14)
    zero=byte(tuple(steps.shape),5,11)
    bias=(128-zero.to(torch.int32)*steps.to(torch.int32)).to(torch.uint8)
    channel=(.0002+.0002*torch.rand((E,n),generator=gen)).to(device)
    raw=g.G64Int4WeightPack(packed,steps,bias,channel)
    return raw,pack_weights(raw)


def all_inputs(bs,ids,rank,device):
    w=len(ids); gen=torch.Generator().manual_seed(749+bs)
    x=torch.randn((w,bs,H),generator=gen).bfloat16()
    smooth1=.5+torch.arange(H).remainder(13).float()/16
    codes,sf=g.quantize_per_token_int8(x,smooth1,mode="dispatch")
    probs=torch.softmax(torch.randn(w,bs,K,generator=gen),dim=-1)
    return (codes.to(device),sf.to(device),torch.from_numpy(ids).to(device),probs.to(device))


def expected(inputs,raw1,raw2,smooth,rank):
    q,sf,ids,probs=inputs; w,bs,k=ids.shape; dev=q.device
    # Compute every hit on its canonical owner with the original weights; the
    # reference does not use the device remap, physical replica or inverse table.
    ids_cpu=ids.cpu().reshape(-1,k)
    hits=[(ids_cpu==rank*E+e).nonzero() for e in range(E)]
    lengths=[len(a) for a in hits]
    starts=torch.tensor(lengths).cumsum(0).tolist()
    routed=torch.cat(hits)
    tokens=routed[:,0].to(dev)
    counts=torch.tensor(lengths)
    q1=q.reshape(-1,H).index_select(0,tokens)
    s1=sf.reshape(-1,1).index_select(0,tokens)
    y1=g.w4a8_g64_grouped_gemm_from_quantized(q1,s1,counts,raw1)
    gate,up=y1.float().chunk(2,1)
    act=((gate*torch.sigmoid(gate))*up).bfloat16()
    experts=torch.repeat_interleave(torch.arange(E),counts).to(dev)
    q2,s2=g.quantize_per_token_int8(act,smooth.index_select(0,experts),mode="dispatch")
    y2=g.w4a8_g64_grouped_gemm_from_quantized(q2,s2,counts,raw2)
    # Golden orders each destination's contributions by local expert before quantization.
    local=torch.zeros((w*bs,H),dtype=torch.float32,device=dev)
    for e,idx in enumerate(hits):
        if len(idx):
            t=idx[:,0].to(dev); slot=idx[:,1].to(dev)
            prev=starts[e]-lengths[e]
            weighted=y2[prev:starts[e]].float()*probs.reshape(-1,k)[t,slot,None]
            local.index_copy_(0,t,local.index_select(0,t)+weighted)
        if e==0:
            # Only hits from our partner move to its replica. Save their weighted
            # output, then exclude them here before any other expert accumulates.
            moved=local.view(w,bs,H)[rank^1].clone()
            local.view(w,bs,H)[rank^1].zero_()
    local.view(w,bs,H)[rank].add_(exchange_partner(moved))  # physical slot 10 is last
    code,scale=g.quantize_per_token_int8(local,mode="combine")
    recv=torch.empty_like(code);recv_scale=torch.empty_like(scale)
    dist.all_to_all_single(recv,code);dist.all_to_all_single(recv_scale,scale)
    vals=g.dequantize_per_token_int8(recv,recv_scale).reshape(w,bs,H)
    fold=torch.zeros_like(vals[0])
    for peer in range(w):
        fold=fold+vals[peer]
    return fold.bfloat16()
