"""Two CPU ranks: verify real replica bytes and the owner-based golden with forced hits."""
from datetime import timedelta
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import check
from routes import physical_ids
from runtime import with_replica


def unpack_checked(rank,raw,packed):
    codes,meta,channels=packed
    e,blocks,groups,_,_=codes.shape
    meta=meta.transpose(1,2).contiguous().reshape(e,groups,blocks*256,2)
    decoded=check.g.G64Int4WeightPack(codes.transpose(1,2).contiguous().view(torch.int8).reshape(e,blocks*256,groups*32),
                                      meta[...,0],meta[...,1],channels)
    for key in ("fused_weight","group_scale","group_bias","channel_scale"):
        primary=getattr(raw,key)
        got=getattr(decoded,key)
        owners=[torch.empty_like(primary[0]) for _ in range(2)]
        dist.all_gather(owners,primary[0])
        assert torch.equal(got[:-1],primary)
        assert torch.equal(got[-1],owners[rank^1]),key
    return decoded


def worker(rank,store):
    torch.set_num_threads(1)
    dist.init_process_group("gloo",init_method=store,rank=rank,world_size=2,timeout=timedelta(seconds=45))
    try:
        check.H=check.I=256
        r1,w1=check.make_pack(256,512,rank,"cpu",4177)
        r2,w2=check.make_pack(256,256,rank,"cpu",6521)
        p1,p2=unpack_checked(rank,r1,w1),unpack_checked(rank,r2,w2)
        smooth=torch.rand(10,256,generator=torch.Generator().manual_seed(rank+91))+.5
        physical_smooth=with_replica(smooth)
        originals=[torch.empty_like(smooth[0]) for _ in range(2)]
        dist.all_gather(originals,smooth[0])
        assert torch.equal(physical_smooth[-1],originals[rank^1])
        # First token has both replicated logical IDs; second never uses a replica.
        ids=np.tile(np.array([[10,0,3,5,11,12,7,18],[15,4,3,5,11,12,7,18]],np.int32),(2,1,1))
        ins=check.all_inputs(2,ids,rank,"cpu")
        expected=check.expected(ins,r1,r2,smooth,rank)
        q,s,_,probs=ins
        phys=torch.from_numpy(physical_ids(ids))
        rows=[(phys.reshape(-1,8)==rank*11+e).nonzero()[:,0] for e in range(11)]
        counts=torch.tensor([len(i) for i in rows]);tokens=torch.cat(rows)
        assert counts[-1]==1 and counts.sum()==16
        y1=check.g.w4a8_g64_grouped_gemm_from_quantized(q.reshape(-1,256)[tokens],s.reshape(-1,1)[tokens],counts,p1)
        gate,up=y1.float().chunk(2,1)
        act=(gate*torch.sigmoid(gate)*up).bfloat16()
        q2,s2=check.g.quantize_per_token_int8(act,physical_smooth.repeat_interleave(counts,dim=0))
        y2=check.g.w4a8_g64_grouped_gemm_from_quantized(q2,s2,counts,p2)
        parts=[torch.empty_like(y2) for _ in range(2)]
        dist.all_gather(parts,y2)
        actual=check.g.ep_combine_fold_golden(parts,phys,probs,"int8",num_experts=22).output[rank]
        assert expected.abs().max()>0 and torch.equal(actual,expected)
        # Corrupt the replica only. The hit must change, and the non-hit must not.
        parts[rank][-1].zero_()
        bad=check.g.ep_combine_fold_golden(parts,phys,probs,"int8",num_experts=22).output[rank]
        assert not torch.equal(bad[0],expected[0]) and torch.equal(bad[1],expected[1])
    finally:
        dist.destroy_process_group()


class ReplicaNumerics(unittest.TestCase):
    def test_owner_vs_physical_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(worker,args=((Path(directory)/"store").as_uri(),),nprocs=2,join=True)
