"""Replay actual EP64 routes on one idle NPU, comparing only the local Combine stage."""
import argparse
import csv
import ctypes as C
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch_npu
from torch_npu import profiler
from check import g
from routes import physical_ids,measure
from runtime import Shape,H,K,E


def check_half_code(lib):
    # Rank 37, slot 2 of the BS512/P99 field case: peak=9/512 with a
    # half-peak column. The NPU scalar-divisor golden rounds that column to 64.
    dev=torch.device("npu",torch.npu.current_device())
    shape=Shape(64,37,1,1,28)
    ids=torch.full((64*K,),-1,dtype=torch.int32,device=dev);ids[0]=37*(E+1)+2
    weights=torch.zeros(64*K,dtype=torch.float32,device=dev);weights[0]=1
    dots=torch.zeros((1,H),dtype=torch.int32,device=dev);dots[0,0]=-18;dots[0,1]=9
    sf=torch.ones(1,device=dev);channel=torch.full((E+1,H),1/1024,device=dev)
    inv=torch.zeros_like(ids);pair=torch.tensor([0,2],dtype=torch.int32,device=dev)
    dest=torch.empty(64*4608,dtype=torch.uint8,device=dev)
    buffers=[dest,ids,weights,inv,pair,dots,sf,channel]
    ptrs=(C.c_void_p*len(buffers))(*(t.data_ptr() for t in buffers))
    codes,scale=g.quantize_per_token_int8(dots[0].float()/1024,mode="combine")
    assert int(codes[1])==64
    for live in (False,True):
        dest.fill_(165);torch.npu.synchronize()
        lib.g64_combine_replay(torch.npu.current_stream().npu_stream,ptrs,shape,1,live)
        torch.npu.synchronize()
        assert torch.equal(dest[:H].view(torch.int8),codes)
        assert torch.equal(dest[H:H+4].view(torch.int32),scale.view(torch.int32))


def replay(lib,ids,rank,out,profile):
    shape=Shape(64,rank,ids.shape[1],ids.shape[1],28)
    stride=(shape.bs*(H+64)+511)//512*512
    flat=physical_ids(ids).ravel()
    hits=np.flatnonzero(flat//(E+1)==rank)
    rng=np.random.default_rng(7631)
    rng.shuffle(hits)
    hits=hits[np.argsort(flat[hits],kind="stable")]
    inverse=np.zeros(len(flat),np.int32)
    inverse[hits]=np.arange(len(hits))
    pairs=np.stack((hits,flat[hits]%(E+1)),axis=1).astype(np.int32)
    gen=torch.Generator().manual_seed(7216)
    dev=torch.device("npu",torch.npu.current_device())
    put=lambda a:torch.from_numpy(a).to(dev)
    dots=torch.randint(-524288,524289,(len(hits),H),dtype=torch.int32,generator=gen)
    # Include zero-scale rows, BF16 ties and negative values; keep support and order from real routes.
    dots[::71].zero_()
    weights=torch.softmax(torch.randn(ids.shape,generator=gen),-1)
    xs=.001+.009*torch.rand(len(hits),generator=gen)
    channels=.0002+.0002*torch.rand(E+1,H,generator=gen)
    dest=torch.full((64*stride,),165,device=dev,dtype=torch.uint8)
    buffers=[dest,put(flat),weights.to(dev),put(inverse),put(pairs),dots.to(dev),xs.to(dev),channels.to(dev)]
    ptrs=(C.c_void_p*8)(*(v.data_ptr() for v in buffers))
    def launch(live):
        lib.g64_combine_replay(torch.npu.current_stream().npu_stream,ptrs,shape,len(hits),live)
    torch.npu.synchronize()
    launch(False);torch.npu.synchronize();ref=dest.clone()
    dest.fill_(165);torch.npu.synchronize();launch(True);torch.npu.synchronize()
    if not torch.equal(dest,ref):
        raise AssertionError(f"{int((dest!=ref).sum())} bytes differ (including FP32 scales / empty packets)")
    # Independently check a row from each observed multiplicity, including its raw token-scale bits.
    owned=(flat.reshape(-1,K)//(E+1)==rank)
    counts=owned.sum(1); packet=dest.cpu().numpy()
    for n in np.unique(counts):
        tok=int(np.flatnonzero(counts==n)[0]);source,t=divmod(tok,shape.bs)
        off=(source%16*4+source//16)*stride+t*(H+64)
        if not n:
            assert np.all(packet[off:off+H+64]==165);continue
        positions=np.flatnonzero(owned[tok])+tok*K
        summed=torch.zeros(H)
        for j in positions[np.argsort(flat[positions])]:
            row=inverse[j];e=flat[j]%(E+1)
            fc2=((dots[row].float()*channels[e])*xs[row]).bfloat16()
            summed+=fc2.float()*weights.reshape(-1)[j]
        code,scale=g.quantize_per_token_int8(summed.to(dev),mode="combine")
        expected_scale=scale.cpu().numpy().reshape(-1).view(np.uint32)[0]
        assert packet[off+H:off+H+4].view(np.uint32)[0]==expected_scale
        np.testing.assert_array_equal(packet[off:off+H].view(np.int8),code.cpu().numpy())
    result=dict(rank=rank,bs=shape.bs,hits=len(hits),packets=int((counts>0).sum()),max_hits=int(counts.max()),
                different_bytes=0,route_sha256=hashlib.sha256(ids.astype("<i4").tobytes()).hexdigest())
    if profile:
        # Use the same input/output addresses and the same eviction before each VF.
        flush=torch.ones(256<<20,dtype=torch.uint8,device=dev);sink=torch.empty((),dtype=torch.uint8,device=dev)
        torch.npu.synchronize()
        with profiler.profile(activities=[profiler.ProfilerActivity.NPU],
            experimental_config=profiler._ExperimentalConfig(profiler_level=profiler.ProfilerLevel.Level0,data_simplification=False),
            on_trace_ready=profiler.tensorboard_trace_handler(str(out/"profile"))) as prof:
            for live in (False,True):
                torch.amax(flush,dim=0,out=sink);torch.npu.synchronize();launch(live)
            torch.npu.synchronize();prof.step()
        table,=(out/"profile").rglob("kernel_details.csv")
        with table.open() as f:
            rows=sorted((r for r in csv.DictReader(f) if "combine_replay" in r["Name"]),key=lambda r:float(r["Start Time(us)"]))
        if len(rows)!=2 or rows[0]["Name"]==rows[1]["Name"]:raise ValueError(f"Expected old/new replay: {rows}")
        result.update(dense_us=float(rows[0]["Duration(us)"]),hits_us=float(rows[1]["Duration(us)"]))
    print(json.dumps(result),flush=True)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    p.add_argument("--routes",required=True,type=Path);p.add_argument("--rank",type=int,choices=range(64),default=1)
    p.add_argument("--device",type=int,default=0)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    ids=np.load(a.routes,allow_pickle=False)
    if ids.dtype!=np.int32 or ids.shape!=(64,448,8):raise ValueError("Expected saved int32 EP64 BS448 TopK8 routes")
    measure(ids)
    torch.npu.set_device(a.device);lib=C.CDLL(str(a.library.resolve(strict=True)))
    lib.g64_combine_replay.argtypes=[C.c_void_p,C.POINTER(C.c_void_p),Shape,C.c_uint32,C.c_bool]
    lib.g64_combine_replay.restype=None
    check_half_code(lib)
    measured=replay(lib,ids,a.rank,a.out,True)
    # All eight hits in reverse physical expert order, plus a completely empty rank.
    stress=np.tile((a.rank*E+np.arange(8,0,-1,dtype=np.int32)),(64,1,1))
    edge=[replay(lib,stress,r,a.out,False) for r in (a.rank,a.rank^1)]
    (a.out/"results.json").write_text(json.dumps([measured,*edge],indent=2))
