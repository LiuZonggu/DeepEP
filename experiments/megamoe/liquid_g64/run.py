import argparse
import csv
import ctypes as C
import json
import math
import os
from pathlib import Path
import torch
import torch.distributed as dist
import torch_npu
from runtime import Plan,E,H,I
from routes import TARGET,generate,measure
from check import make_pack,all_inputs,expected


def timing(plan,graph,stream,x,s,out):
    from reference_clock import ClockAlign
    from torch_npu import profiler
    clock=plan.clock
    data,dst,cmo,sink=plan.flush_buffers
    acl=clock.acl; lib=plan.lib
    stream.wait_stream(torch.npu.current_stream()); clockdata=[]
    out.mkdir(parents=True,exist_ok=False)
    with torch.npu.stream(stream),profiler.profile(activities=[profiler.ProfilerActivity.NPU],
        experimental_config=profiler._ExperimentalConfig(profiler_level=profiler.ProfilerLevel.Level0,data_simplification=False),
        on_trace_ready=profiler.tensorboard_trace_handler(str(out))) as prof:
        for j in range(6):
            h=stream.npu_stream
            lib.megamoe_test_read_l2(2*plan.cores,h,data.data_ptr(),sink.data_ptr(),data.numel())
            clock._checked(acl.aclrtMemcpyAsync(dst.data_ptr(),dst.numel(),data.data_ptr(),data.numel(),3,h))
            for a in (cmo,x,s):
                clock._checked(acl.aclrtCmoAsync(a.data_ptr(),a.numel()*a.element_size(),0,h))
            lib.megamoe_test_icache(plan.cores,h)
            with clock.launch("g64") as (info,release):
                release(); graph.replay()
            clockdata.append([info["reference_cycle"],info["release_skew_cycles"]])
        prof.step()
    tables=list(out.rglob("kernel_details.csv"))
    if len(tables)!=1: raise RuntimeError(f"Expected one native kernel table, got {tables}")
    with tables[0].open() as f:
        rows=sorted((r for r in csv.DictReader(f) if "mega_moe_g64" in r["Name"]),key=lambda r:float(r["Start Time(us)"]))
    samples=[float(r["Duration(us)"]) for r in rows]
    if len(samples)!=6 or not all(t>0 and math.isfinite(t) for t in samples):
        raise RuntimeError(f"Expected six full fused calls: {samples}")
    return dict(us=samples,clock=clockdata)


def init_timing(plan,a):
    from reference_clock import ClockAlign
    plan.clock=ClockAlign(a.library,group=plan.group)
    lib,acl=plan.lib,plan.clock.acl
    lib.megamoe_test_read_l2.argtypes=[C.c_uint32,C.c_void_p,C.c_void_p,C.c_void_p,C.c_uint64]
    lib.megamoe_test_icache.argtypes=[C.c_uint32,C.c_void_p]
    acl.aclrtCmoAsync.argtypes=[C.c_void_p,C.c_size_t,C.c_int,C.c_void_p]
    acl.aclrtMemcpyAsync.argtypes=[C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t,C.c_int,C.c_void_p]
    acl.aclrtGetDeviceInfo.argtypes=[C.c_uint32,C.c_int,C.POINTER(C.c_int64)]
    cache=C.c_int64();plan.clock._checked(acl.aclrtGetDeviceInfo(plan.device.index,302,C.byref(cache)))
    if cache.value<=0:raise RuntimeError("Unknown L2 size")
    plan.flush_buffers=[torch.ones(cache.value,dtype=torch.uint8,device=plan.device) for _ in range(3)]
    plan.flush_buffers.append(torch.empty(plan.cores*2,dtype=torch.int64,device=plan.device))


def run(args):
    rank=dist.get_rank(); w=dist.get_world_size()
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    plan=Plan(args.library,max(args.bs));dev=plan.device
    if rank==0:print("Peer windows ready",flush=True)
    torch.npu.matmul.allow_hf32=False
    r1,w1=make_pack(H,2*I,rank,dev,4177)
    r2,w2=make_pack(I,H,rank,dev,6521)
    smooth=(.5+(torch.arange(E+1)[:,None]*3+torch.arange(I)[None,:]+rank).remainder(23).float()/24).to(dev)
    stream=torch.npu.Stream()
    if not args.accuracy_only:init_timing(plan,args)
    results=[]
    for bs in args.bs:
        for name in args.loads:
            ids=generate(w,bs,name) if not (args.routes and name=="p99") else __import__('numpy').load(args.routes/f"ep{w}-bs{bs}.npy",allow_pickle=False)
            if ids.shape!=(w,bs,8):raise ValueError(f"Unexpected routing shape {ids.shape}")
            metrics=measure(ids)
            inputs=all_inputs(bs,ids.astype('int32'),rank,dev)
            x,s,idx,probs=(v[rank].contiguous() for v in inputs)
            y=torch.empty((bs,H),dtype=torch.bfloat16,device=dev)
            forward=plan.prepare(x,s,idx,probs,w1,w2,smooth,y)
            ref=expected(inputs,r1,r2,smooth,rank)
            dist.barrier()
            if rank==0:print(f"Golden ready: BS{bs} {name}",flush=True)
            forward();torch.npu.synchronize()
            graph=torch.npu.NPUGraph()
            with torch.npu.graph(graph,stream=stream):forward()
            y.fill_(float('nan'));torch.npu.synchronize();graph.replay();torch.npu.synchronize()
            delta=y.float()-ref.float()
            per=dict(rank=rank,different=int((y!=ref).sum()),max_abs=float(delta.abs().max()),
                     rel_rmse=float(delta.norm()/ref.float().norm().clamp_min(1e-30)),
                     finite=bool(y.isfinite().all() and ref.isfinite().all()))
            if not args.accuracy_only:
                per.update(timing(plan,graph,stream,x,s,out/f"bs{bs}-{name}"/f"rank{rank:02d}"))
            details=[None]*w;dist.all_gather_object(details,per);graph.reset()
            acc=all(p["finite"] and p["different"]==0 for p in details)
            result=dict(ep=w,bs=bs,load=name,target_us=TARGET[bs],accuracy=acc,
                        different=sum(p["different"] for p in details),routing=metrics,ranks=details)
            if not args.accuracy_only:
                times=[max(p["us"][j] for p in details) for j in range(6)]
                result.update(max_rank_us=times,mean_us=sum(times[3:])/3)
            result['passed']=acc and (name!='p99' or not metrics['outside_bounds']) and (args.accuracy_only or result['mean_us']<=TARGET[bs])
            results.append(result)
            if not rank:
                (out/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False))
                print({k:v for k,v in result.items() if k not in ('ranks','routing')},flush=True)
    return all(r['passed'] for r in results)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--library',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--bs',type=int,nargs='+',choices=TARGET,default=list(TARGET))
    p.add_argument('--loads',nargs='+',choices=['balanced','p99'],default=['balanced','p99'])
    p.add_argument('--routes',type=Path);p.add_argument('--accuracy-only',action='store_true')
    a=p.parse_args();torch.npu.set_device(int(os.environ['LOCAL_RANK']));dist.init_process_group('hccl')
    try: ok=run(a)
    finally: dist.destroy_process_group()
    raise SystemExit(0 if ok else 1)
