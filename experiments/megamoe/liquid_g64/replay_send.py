"""A/B a real local UDMA SQ owner performing a BF16 Fold between PUT and explicit CQ retirement."""
import argparse
import ctypes as C
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch_npu
from runtime import H,K


def run(args):
    rank=dist.get_rank()
    if dist.get_world_size()!=16 or rank!=int(os.environ["LOCAL_RANK"]):
        raise ValueError("requires all 16 local devices, one rank per device")
    torch.npu.set_device(rank);dev=torch.device("npu",rank)
    lib=C.CDLL(str(args.library.resolve(strict=True)));ptr=C.c_void_p;u=C.c_uint32
    lib.local_qp_open.argtypes=[u,ptr,C.c_uint64,C.POINTER(C.c_uint64),C.POINTER(C.c_int)]
    lib.g64_uid.argtypes=[ptr];lib.g64_gateway_close.argtypes=[C.c_uint64]
    lib.send_work_replay.argtypes=[ptr,C.POINTER(ptr),u,u,u,u,C.c_bool];lib.send_work_replay.restype=None
    cap=448*(H+64);space=32768+32*cap
    base=C.c_uint64();layers=(C.c_int*16)(*([-1]*16))
    desc=C.create_string_buffer(lib.g64_uid_bytes());ticket=[None]
    if not rank:
        if lib.g64_uid(desc):raise RuntimeError("SHMEM unique ID")
        ticket[0]=desc.raw
    dist.broadcast_object_list(ticket);desc.raw=ticket[0]
    rc=lib.local_qp_open(rank,desc,space,C.byref(base),layers)
    if rc:raise RuntimeError(f"UDMA init rank {rank}: {rc}")
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    try:
        b=16;hdr=512;stride=(hdr+K*b*(H+64)+511)//512*512
        wire=np.zeros((4,stride),np.uint8);ref=np.zeros((b,H),np.float32)
        for host in range(4):
            for tok in range(b):
                wire[host,tok*4:tok*4+4].view(np.uint32)[0]=(tok<<16)|1
                row=wire[host,hdr+tok*(H+64):hdr+(tok+1)*(H+64)]
                codes=((np.arange(H)*3+tok*7+host*19)%219-108).astype(np.int8)
                row[:H]=codes.view(np.uint8);sf=np.float32(2.**(-3+host))
                row[H:H+4].view(np.float32)[0]=sf;ref[tok]+=codes.astype(np.float32)*sf
            wire[host,b*4:b*4+4].view(np.uint32)[0]=b
        ids=torch.tensor([0,176,352,528,-1,-1,-1,-1],dtype=torch.int32).repeat(b,1).to(dev)
        expected=torch.from_numpy(ref).bfloat16()
        data=torch.from_numpy(wire).to(dev);y=torch.empty((b,H),device=dev,dtype=torch.bfloat16)
        stamps=torch.empty((16,10),device=dev,dtype=torch.int64);errors=torch.zeros((16,8),device=dev,dtype=torch.int32)
        p=(ptr*6)(base.value,*(t.data_ptr() for t in (data,ids,y,stamps,errors)))
        epoch=0;rows=[];runs=[]
        for n in (4*(H+64),cap):
            for pair in range(3):
                for deferred in ((False,True) if pair%2==0 else (True,False)):
                    epoch+=1;stamps.zero_();errors.zero_();y.fill_(float("nan"));torch.npu.synchronize();dist.barrier()
                    lib.send_work_replay(torch.npu.current_stream().npu_stream,p,rank,epoch,n,cap,deferred)
                    torch.npu.synchronize()
                    times=stamps.cpu().numpy();bad=int(errors.sum().item());diff=int(torch.count_nonzero(expected!=y.cpu()))
                    good=True
                    for peer,t in enumerate(times):
                        if peer==rank:continue
                        post0,post1,imm0,imm1,fold0,fold1,checked,ack,drain0,drain1=map(int,t)
                        ok=0<post0<=post1<=fold0<fold1<=checked<=ack<=drain0<=drain1
                        ok &= ((imm0==imm1==0) if deferred else post1<=imm0<=imm1<=fold0)
                        good &= ok
                        rows.append([rank,peer,epoch,n,int(deferred),int((rank+peer+(epoch-1)//2)%7!=0),*map(int,t)])
                    result=dict(rank=rank,epoch=epoch,bytes=n,deferred=deferred,bf16_diff=diff,bad_words=bad,order_ok=good)
                    peers=[None]*16;dist.all_gather_object(peers,result)
                    if not all(r["order_ok"] and r["bad_words"]==r["bf16_diff"]==0 for r in peers):
                        raise ValueError(str(peers))
                    if not rank:runs.extend(peers)
        with (out/f"rank{rank:02d}.csv").open("w",newline="") as f:
            writer=csv.writer(f);writer.writerow(("rank","peer","epoch","bytes","deferred","live","post_begin","post_end",
                "immediate_drain_begin","immediate_drain_end","fold_begin","fold_end","incoming_verified","peer_verification_ack",
                "final_drain_begin","final_drain_end"));writer.writerows(rows)
        if not rank:(out/"results.json").write_text(json.dumps(runs,indent=2))
    finally:
        dist.barrier();rc=lib.g64_gateway_close(base.value)
        if rc:raise RuntimeError(f"SHMEM close {rc}")


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--library",type=Path,required=True);parser.add_argument("--out",type=Path,required=True)
    options=parser.parse_args();dist.init_process_group("gloo")
    try:run(options)
    finally:dist.destroy_process_group()
