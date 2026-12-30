"""Replay the untraced EP64 compute group on one idle NPU. No network or latency measurement."""
import argparse
import ctypes as C
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch_npu

from check import all_inputs, g, make_pack
from routes import generate, physical_ids, P
from runtime import H, I, projection_weights


def raw_dots(codes, weights, counts):
    blocks = []
    for slot, chunk in enumerate(torch.split(codes.cpu(), counts)):
        if len(chunk):
            weight, _ = g.dequant_w4_g64(weights.fused_weight[slot], weights.group_scale[slot],
                                         weights.group_bias[slot])
            blocks.append(chunk.int() @ weight.cpu())
    return torch.cat(blocks)


def replay(args):
    torch.npu.set_device(args.device)
    device = torch.device("npu", args.device)
    rank, bs, stride = 0, 4, 128  # Field rank 0, BS4 balanced, plan capacity 512.
    ids = generate(64, bs, "balanced")
    phys = physical_ids(ids)
    positions = [np.flatnonzero(phys.ravel() == rank*P+slot) for slot in range(P)]
    counts = [len(p) for p in positions]
    if counts[-1] != 0:
        raise ValueError("This field fixture expects an empty replica on rank 0")
    pos = torch.from_numpy(np.concatenate(positions))
    slots = torch.repeat_interleave(torch.arange(P),torch.tensor(counts))
    rows = torch.stack((pos,slots),dim=1).int().to(device)
    bounds = torch.tensor([0,*np.cumsum(counts)],dtype=torch.int32,device=device)
    q, scale, _, _ = all_inputs(bs,ids,rank,device)
    tokens = (pos//8).to(device)
    x, xs = q.reshape(-1,H)[tokens], scale.reshape(-1,1)[tokens]
    # Only data of the ten canonical experts are read in this route.
    with patch("runtime.with_replica",side_effect=lambda t:torch.cat((t,t[:1]))):
        raw1, packed1 = make_pack(H,2*I,rank,device,4177)
        raw2, packed2 = make_pack(I,H,rank,device,6521)
    w1, mode1 = projection_weights(packed1,True,True)
    w2, mode2 = projection_weights(packed2,True,True)
    smooth = (.5+(torch.arange(P)[:,None]*3+torch.arange(I)[None,:]+rank).remainder(23).float()/24).to(device)
    up = raw_dots(x,raw1,counts)
    channel = w1[2][slots.to(device)]
    gate,value = ((up.to(device).float()*channel)*xs).bfloat16().float().chunk(2,dim=1)
    ref_codes,ref_scale = g.quantize_per_token_int8((gate*torch.sigmoid(gate)*value).bfloat16(),
                                                   smooth[slots.to(device)],mode="dispatch")
    ref_dots = raw_dots(ref_codes,raw2,counts)
    needs = np.zeros(P*stride,dtype=np.uint32)
    for e, positions_e in enumerate(positions):
        for row, j in enumerate(positions_e):
            source,t = divmod(int(j)//8,bs)
            dest = phys[source,t]
            early = np.any((dest//(16*P)==rank//16) & (dest%P==0))
            needs[e*stride+row//256] |= np.uint32(1 << (source%16+16*int(not early)))
    seals = torch.from_numpy(np.concatenate((needs,np.ones_like(needs))).view(np.int32)).to(device)
    flags = torch.empty(P*stride*(12+2*32),device=device,dtype=torch.int32)
    codes = torch.empty_like(ref_codes)
    sf = torch.empty_like(ref_scale)
    dots = torch.empty((len(pos),H),device=device,dtype=torch.int32)
    tensors = (x,xs,rows,bounds,*w1,w2[0],w2[1],smooth,codes,sf,dots,flags,seals)
    pointers = (C.c_void_p*len(tensors))(*(t.data_ptr() for t in tensors))
    launch = C.CDLL(str(args.library.resolve(strict=True))).g64_activation_replay
    launch.argtypes = [C.c_void_p,C.POINTER(C.c_void_p),C.c_uint32,C.c_uint32,C.c_uint32]
    launch.restype = None
    result = {}
    for fc1_only in (True,False):
        flags.fill_(1);codes.fill_(74);sf.fill_(-1);dots.fill_(0xbadbeef)
        torch.npu.synchronize()
        launch(torch.npu.current_stream().npu_stream,pointers,int(fc1_only),mode1|(mode2<<2),stride)
        torch.npu.synchronize()
        if fc1_only:
            result["fc1_int32"] = int((dots[:,:2*I].cpu()!=up).sum())
        else:
            result["swiglu_int8"] = int((codes!=ref_codes).sum())
            result["swiglu_scale_bits"] = int((sf.cpu().view(torch.int32)!=ref_scale.cpu().view(torch.int32)).sum())
            result["fc2_int32"] = int((dots.cpu()!=ref_dots).sum())
            result["fc2_on_actual_input"] = int((dots.cpu()!=raw_dots(codes,raw2,counts)).sum())
    return dict(rank=rank,bs=bs,routed_rows=len(pos),slot_rows=counts,different=result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library",type=Path,required=True)
    parser.add_argument("--device",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    data=replay(args)
    (args.out/"results.json").write_text(json.dumps(data,indent=2))
    print(data,flush=True)
    raise SystemExit(int(any(data["different"].values())))
