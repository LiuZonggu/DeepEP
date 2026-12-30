"""Single-NPU A/B of the EP64 packed Fold: both launches include their address lookup."""
import argparse,ctypes as C,csv,json
from pathlib import Path
import numpy as np
import torch,torch_npu
from torch_npu import profiler
from routes import physical_ids,measure
from runtime import Shape,H
from routes import P


def packets(ids,rank):
    phys=physical_ids(ids)[rank];bs=len(phys);header=(4*(bs+1)+511)//512*512
    stride=(header+8*bs*(H+64)+511)//512*512
    wire=np.full((4,stride),165,np.uint8);expected=np.zeros((bs,H),np.float32)
    rng=np.random.default_rng(6345);total=0
    for host,buf in enumerate(wire):
        directory=buf[:4*(bs+1)].view(np.uint32);pos=0
        for t,row in enumerate(phys):
            ranks=np.unique(row//P);local=ranks[ranks//16==host]%16
            directory[t]=(pos<<16)|sum(1<<int(i) for i in local)
            for _ in local:
                rec=buf[header+pos*(H+64):][:H+4]
                code=rng.integers(-127,128,H,dtype=np.int8)
                sf=np.float32(rng.uniform(.0001,.05) if t%31 else 0)
                rec[:H]=code.view(np.uint8);rec[H:].view(np.float32)[0]=sf
                expected[t]+=code.astype(np.float32)*sf
                pos+=1
        directory[bs]=pos;total+=pos
    return wire,phys,torch.from_numpy(expected).bfloat16(),total


def run(a):
    ids=np.load(a.routes,allow_pickle=False);metric=measure(ids)
    if ids.shape!=(64,448,8) or ids.dtype!=np.int32:raise ValueError("Requires original EP64 BS448 routes")
    wire,phys,expected,rows=packets(ids,a.rank)
    torch.npu.set_device(a.device);dev=torch.device('npu',a.device)
    wire=torch.from_numpy(wire).to(dev);idx=torch.from_numpy(phys).to(dev)
    y=torch.empty(expected.shape,dtype=torch.bfloat16,device=dev)
    lib=C.CDLL(str(a.library.resolve(strict=True)));launch=lib.g64_fold_replay
    launch.argtypes=[C.c_void_p]*4+[Shape,C.c_bool];launch.restype=None
    shape=Shape(64,a.rank,448,448,28)
    def call(planned):launch(torch.npu.current_stream().npu_stream,wire.data_ptr(),idx.data_ptr(),y.data_ptr(),shape,planned)
    for planned in (False,True):
        y.fill_(float('nan'));call(planned)
        actual=y.cpu()
        if not torch.equal(actual,expected):raise AssertionError(f"planned={planned}: {int((actual!=expected).sum())} BF16 differences")
    evict=torch.ones(256<<20,dtype=torch.uint8,device=dev);sink=torch.empty((),dtype=torch.uint8,device=dev)
    torch.npu.synchronize()
    with profiler.profile(activities=[profiler.ProfilerActivity.NPU],
        experimental_config=profiler._ExperimentalConfig(profiler_level=profiler.ProfilerLevel.Level0,data_simplification=False),
        on_trace_ready=profiler.tensorboard_trace_handler(str(a.out/'profile'))) as prof:
        for planned in (False,True):
            torch.amax(evict,dim=0,out=sink);call(planned)
        torch.npu.synchronize();prof.step()
    table,=(a.out/'profile').rglob('kernel_details.csv')
    with table.open() as f:raw=sorted((r for r in csv.DictReader(f) if 'fold_replay' in r['Name']),key=lambda r:float(r['Start Time(us)']))
    if len(raw)!=2 or any(f'ILb{i}E' not in r['Name'] for i,r in enumerate(raw)):raise ValueError(raw)
    result=dict(rank=a.rank,device=a.device,route_sha256=metric['route_sha256'],rows=rows,elements=y.numel(),different=0,
                old_us=float(raw[0]['Duration(us)']),plan_us=float(raw[1]['Duration(us)']))
    (a.out/'results.json').write_text(json.dumps(result,indent=2));print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--library',type=Path,required=True)
    p.add_argument('--routes',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',type=int,required=True);p.add_argument('--rank',type=int,default=1,choices=range(64))
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);run(a)
