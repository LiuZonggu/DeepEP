"""Exercise the snapshot comparison and corrupt one actual boundary at a time."""
import ctypes as C
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from check import g
from routes import E, P, physical_ids
from stage_check import diagnose, check_received_partials


class StageCheck(unittest.TestCase):
    def test_reordered_scratch_and_first_failure(self):
        world, bs, k, n, inner = 2, 2, 8, 64, 64
        ids = np.array([[[0,1,10,13,14,15,16,17],[2,3,4,11,12,13,14,15]],
                        [[0,1,2,10,11,12,13,14],[7,8,9,15,16,17,18,19]]], dtype=np.int32)
        phys = torch.from_numpy(physical_ids(ids))
        loc = [(phys.reshape(-1) == slot).nonzero().flatten().flip((0,)) for slot in range(P)]
        counts = [len(x) for x in loc]
        pos = torch.cat(loc)
        slots = torch.repeat_interleave(torch.arange(P), torch.tensor(counts))
        self.assertGreater(counts[-1],0)
        gen = torch.Generator().manual_seed(81)
        def pack(dim, outputs):
            return g.G64Int4WeightPack(torch.randint(-128,128,(E,outputs,dim//2),generator=gen,dtype=torch.int8),
                                      torch.randint(1,10,(E,dim//64,outputs),generator=gen,dtype=torch.uint8),
                                      torch.full((E,dim//64,outputs),114,dtype=torch.uint8),
                                      torch.full((E,outputs),0.0009))
        w1,w2 = pack(n,2*inner),pack(inner,n)
        def replica(x):
            return torch.cat((x,x[:1]))
        def full(w):
            return g.G64Int4WeightPack(*(replica(getattr(w,f)) for f in
                                       ("fused_weight","group_scale","group_bias","channel_scale")))
        up,down = full(w1),full(w2)
        q = torch.randint(-32,33,(world,bs,n),generator=gen,dtype=torch.int8)
        sf = torch.linspace(0.01,0.04,world*bs).reshape(world,bs,1)
        prob = torch.randn((world,bs,k),generator=gen).softmax(-1)
        smooth = torch.rand((P,inner),generator=gen)+0.5
        tokens = pos//k
        x,s = q.reshape(-1,n)[tokens],sf.reshape(-1,1)[tokens]
        fc1=g.w4a8_g64_grouped_gemm_from_quantized(x,s,torch.tensor(counts),up)
        gate,v=fc1.float().chunk(2,dim=1)
        a,scale=g.quantize_per_token_int8((gate*torch.sigmoid(gate)*v).bfloat16(),smooth[slots])
        dots=[]
        for slot,rows in enumerate(loc):
            weight,_=g.dequant_w4_g64(down.fused_weight[slot],down.group_scale[slot],down.group_bias[slot])
            dots.append(a[slots==slot].int()@weight)
        inverse=torch.full((ids.size,),-1,dtype=torch.int32)
        inverse[pos]=torch.arange(len(pos),dtype=torch.int32)
        buffers=[torch.cat((phys.view(torch.uint8).flatten(),prob.view(torch.uint8).flatten())),
                 torch.stack((pos,slots),dim=1).int(),x,s,a,scale,torch.cat(dots),inverse]
        offsets=[];start=0
        for b in buffers:
            offsets.append(start);start=(start+b.numel()*b.element_size()+63)//64*64
        scratch=torch.zeros(start,dtype=torch.uint8)
        for off,b in zip(offsets,buffers):
            bits=b.contiguous().view(torch.uint8).flatten();scratch[off:off+len(bits)]=bits
        def export(shape, target):
            for i,off in enumerate(offsets):target[i]=off
        plan=SimpleNamespace(rank=0,lib=SimpleNamespace(g64_stage_offsets=export),shape=lambda _:C.c_uint32(0),scratch=scratch)
        y=torch.ones((bs,n),dtype=torch.bfloat16)
        def read():
            return diagnose(plan,(q,sf,torch.from_numpy(ids),prob),ids,counts,w1,w2,smooth,y,y.clone())
        with patch("stage_check.with_replica",side_effect=replica), \
             patch("stage_check.dist.all_gather_object",side_effect=lambda out,v: out.__setitem__(slice(None),[v]*world)), \
             patch("stage_check.dist.all_to_all_single",side_effect=lambda out,v:out.copy_(v)), \
             patch("stage_check.check_received_partials",return_value={}):
            self.assertIsNone(read()["first_failed"])
            for i,stage in ((2,"dispatch_int8"),(4,"swiglu_int8"),(6,"fc2_int32"),(1,"hit_positions")):
                scratch[offsets[i]]^=1
                row=read()
                self.assertEqual(row["first_failed"],stage)
                if i==4:
                    self.assertEqual(row["checks"]["fc2_int32"]["different"],0)
                    self.assertGreater(row["checks"]["fc2_on_actual_input"]["different"],0)
                scratch[offsets[i]]^=1

    def test_return_packet_reader_handles_partial_ranks_and_empty_hosts(self):
        from runtime import Shape
        world,bs,hidden=64,2,64
        header,stride=512,1536
        buf=torch.full((4,stride),0xa5,dtype=torch.uint8)
        codes=torch.arange(world*bs*hidden).reshape(world,bs,hidden).to(torch.int8)
        scales=torch.arange(world*bs).reshape(world,bs,1).float()+0.25
        phys=np.zeros((world,bs,8),np.int32)
        # Source 0: t0 -> r0,r2,r35; t1 -> r16,r35. Host 3 is empty.
        phys[0,0]=np.array([0,2,35,2,0,35,0,2])*P
        phys[0,1]=np.array([16,35,16,35,16,35,16,35])*P
        expected=[([5,2<<16,2],[(0,0),(2,0)]),
                  ([0,1,1],[(16,1)]),([8,(1<<16)|8,2],[(35,0),(35,1)]),([0,0,0],[])]
        for h,(directory,active) in enumerate(expected):
            buf[h,:12].view(torch.int32).copy_(torch.tensor(directory,dtype=torch.int32))
            for j,(r,t) in enumerate(active):
                off=header+j*128
                buf[h,off:off+hidden].copy_(codes[r,t].view(torch.uint8))
                buf[h,off+hidden:off+hidden+4].view(torch.float32).copy_(scales[r,t])
        def layout(shape,out):
            for i,x in enumerate((0,stride,header)):out[i]=x
        def copy(dst,src,size):
            C.memmove(dst,src,size);return 0
        plan=SimpleNamespace(lib=SimpleNamespace(g64_return_view=layout,g64_readback=copy),
            shape=lambda bs:Shape(64,0,bs,512,28),gateway=buf.data_ptr(),direct_return=True,input_mode=4,schedule=27)
        def read():return check_received_partials(plan,0,bs,phys,codes,scales)
        self.assertTrue(all(not x["different"] for x in read().values()))
        buf[2,header+128+5]^=1
        bad=read()["return_h2_int8"]
        self.assertEqual((bad["different"],bad["execution_rank"],bad["token"]),(1,35,1))
        buf[2,:4].view(torch.int32).fill_(-1)
        report=read()
        self.assertEqual(report["return_h2_directory"]["different"],1)
        self.assertNotIn("return_h2_int8",report)
