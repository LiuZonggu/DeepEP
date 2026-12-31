from contextlib import nullcontext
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
from runtime import Plan,E,H,I,with_replica,prepare_projections,EARLY_FOLD,SEGMENTED_RETURN,EARLY_TAIL_PUT,FOLD_WAIT_QUIET
from routes import TARGET,generate,measure
from check import make_pack,all_inputs,expected


def prepared_graph(plan,forward,stream,x,s,count):
    clock=plan.clock
    data,dst,cmo,sink=plan.flush_buffers
    acl=clock.acl; lib=plan.lib
    deadlines=torch.zeros(count,dtype=torch.int64,device=plan.device)
    stamps=torch.empty((count,2),dtype=torch.int64,device=plan.device)
    graph=torch.npu.NPUGraph()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.graph(graph,stream=stream):
        h=stream.npu_stream
        for j in range(count):
            lib.megamoe_test_read_l2(2*plan.cores,h,data.data_ptr(),sink.data_ptr(),data.numel())
            clock._checked(acl.aclrtMemcpyAsync(dst.data_ptr(),dst.numel(),data.data_ptr(),data.numel(),3,h))
            for a in (cmo,x,s):
                clock._checked(acl.aclrtCmoAsync(a.data_ptr(),a.numel()*a.element_size(),0,h))
            lib.megamoe_test_icache(plan.cores,h)
            lib.g64_graph_sleep(deadlines.data_ptr()+8*j,stamps.data_ptr()+16*j,clock.timeout_cycles,h)
            forward()
    return graph,deadlines,stamps


def aligned_replay(clock,graph,deadlines,stream):
    reference=clock.replay_deadlines(deadlines.numel())
    deadlines.copy_(torch.tensor([d-clock.offset_cycles for d in reference],dtype=torch.int64))
    graph.replay()
    stream.synchronize()
    return reference


def timing(plan,forward,stream,x,s,out):
    from torch_npu import profiler
    clock=plan.clock
    graph,deadlines,stamps=prepared_graph(plan,forward,stream,x,s,6)
    out.mkdir(parents=True,exist_ok=False)
    with torch.npu.stream(stream),profiler.profile(activities=[profiler.ProfilerActivity.NPU],
        experimental_config=profiler._ExperimentalConfig(profiler_level=profiler.ProfilerLevel.Level0,data_simplification=False),
        on_trace_ready=profiler.tensorboard_trace_handler(str(out))) as prof:
        reference=aligned_replay(clock,graph,deadlines,stream)
        prof.step()
    local_releases=stamps.cpu().tolist()
    skews=clock.release_skews(reference,local_releases)
    graph.reset()
    tables=list(out.rglob("kernel_details.csv"))
    if len(tables)!=1: raise RuntimeError(f"Expected one native kernel table, got {tables}")
    with tables[0].open() as f:
        rows=sorted((r for r in csv.DictReader(f) if "mega_moe_g64" in r["Name"]),key=lambda r:float(r["Start Time(us)"]))
    samples=[float(r["Duration(us)"]) for r in rows]
    if len(samples)!=6 or not all(t>0 and math.isfinite(t) for t in samples):
        raise RuntimeError(f"Expected six full fused calls: {samples}")
    return dict(us=samples,native_kernel=rows[0]["Name"],native_kernel_table=str(tables[0].relative_to(out.parent.parent)),
                l2_flush_bytes=plan.flush_buffers[0].numel(),cycles_per_us=clock.cycles_per_us,clock=list(zip(reference,skews)),release_delay_us=[
        (pair[1]+clock.offset_cycles-ref)/clock.cycles_per_us for pair,ref in zip(local_releases,reference)])


def pipeline(plan,stream,x,s,idx,probs,w1,w2,smooth,y,out,load,pmu,schedule=None,projections=None):
    from pipeline_trace import write_trace
    clock=plan.clock
    sched=plan.schedule if schedule is None else schedule
    plan.lib.g64_trace_stages.restype=C.c_char_p
    names=plan.lib.g64_trace_stages().decode().split()
    markers=torch.zeros((plan.cores*3,len(names),plan.lib.g64_trace_record_words()),dtype=torch.int64,device=plan.device)
    traced_y=torch.empty_like(y)
    launch=plan.prepare(x,s,idx,probs,w1,w2,smooth,traced_y,stamps=markers,schedule=sched,projections=projections)
    graph,deadlines,stamps=prepared_graph(plan,launch,stream,x,s,1)
    profile=nullcontext()
    if pmu:
        from torch_npu import profiler
        profile=profiler.profile(activities=[profiler.ProfilerActivity.NPU],
            experimental_config=profiler._ExperimentalConfig(profiler_level=profiler.ProfilerLevel.Level1,
                aic_metrics=getattr(profiler.AiCMetrics,pmu),data_simplification=False),
            on_trace_ready=profiler.tensorboard_trace_handler(str(out/f"pmu-{pmu}"/f"rank{plan.rank:02d}")))
    with torch.npu.stream(stream),profile as prof:
        markers.zero_();traced_y.fill_(float('nan'))
        reference=aligned_replay(clock,graph,deadlines,stream)
        if pmu:prof.step()
    released=stamps.cpu().tolist()
    skew=clock.release_skews(reference,released)[0]
    matches=torch.equal(traced_y,y)
    header=torch.tensor([clock.offset_cycles,clock.error_bound_cycles,*released[0],int(matches)],
                        device=plan.device,dtype=torch.int64)
    local=torch.cat((header,markers.flatten()))
    ranks=torch.empty(plan.world*local.numel(),device=plan.device,dtype=torch.int64)
    dist.all_gather_into_tensor(ranks,local)
    graph.reset()
    if not plan.rank:
        raw=ranks.cpu().numpy().reshape(plan.world,-1)
        write_trace(out,names,raw[:,5:].reshape(plan.world,*markers.shape),raw[:,:5],
                    bs=len(x),load=load,schedule=sched,cycles_per_us=clock.cycles_per_us,reference=reference[0],release_skew=skew)
    return matches


def init_timing(plan,a):
    from reference_clock import ClockAlign
    plan.clock=ClockAlign(a.library,group=plan.group,mailbox=plan.mailbox)
    ok=plan.clock.calibrate()
    if not all(row[0] for row in plan.clock._gather((int(ok),))):
        raise RuntimeError("A5 clock calibration failed")
    lib,acl=plan.lib,plan.clock.acl
    lib.g64_graph_sleep.argtypes=[C.c_uint64]*4
    lib.g64_graph_sleep.restype=None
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
    capacity=args.capacity if args.capacity is not None else max(args.bs)
    plan=Plan(args.library,capacity);dev=plan.device
    if w==64:
        from optimization import node_info
        nodes=[None]*w
        dist.all_gather_object(nodes,node_info(args.library) if rank%16==0 else None)
    arms=[(None,plan.schedule)]
    if args.fold_quiet_ab:
        base=(plan.schedule|EARLY_FOLD|SEGMENTED_RETURN|EARLY_TAIL_PUT)&~FOLD_WAIT_QUIET
        arms=[("A",base),("B",base|FOLD_WAIT_QUIET)]
    elif args.early_tail_ab:
        base=(plan.schedule|EARLY_FOLD|SEGMENTED_RETURN)&~EARLY_TAIL_PUT
        arms=[("A",base),("B",base|EARLY_TAIL_PUT)]
    elif args.return_segment_ab:
        base=(plan.schedule|EARLY_FOLD)&~SEGMENTED_RETURN
        arms=[("A",base),("B",base|SEGMENTED_RETURN)]
    elif args.fold_ab:
        arms=[("A",plan.schedule & ~EARLY_FOLD),("B",plan.schedule | EARLY_FOLD)]
    for _,sched in arms:
        for bs in args.bs:plan.check_schedule(bs,sched)
    if len(arms)==2 and os.getenv("G64_FOLD_AB_ORDER","AB")=="BA":arms.reverse()
    arm_dirs={name or "": (out if name is None else out/name) for name,_ in arms}
    for name,sched in arms:
        d=arm_dirs[name or ""];d.mkdir(parents=True,exist_ok=True)
        if w==64 and rank==0:
            settings={key:os.environ.get(key,"0") for key in
                ("G64_WEIGHT_FRAME","G64_SPLIT_DECODE","G64_RETURN_OVERLAP","G64_CHUNKS","G64_NO_FLOW_MATH","G64_EARLY_FOLD")}
            settings["G64_EARLY_FOLD"]="1" if sched&EARLY_FOLD else "0"
            settings["G64_RETURN_SEGMENTS"]="2" if sched&SEGMENTED_RETURN else "1"
            settings["G64_EARLY_TAIL_PUT"]="1" if sched&EARLY_TAIL_PUT else "0"
            settings["G64_FOLD_WAIT_QUIET"]="1" if sched&FOLD_WAIT_QUIET else "0"
            manifest=dict(nodes=[n for n in nodes if n],bs=args.bs,loads=args.loads,ep=w,direct_return=plan.direct_return,input_mode=plan.input_mode,schedule=sched,
                H=H,I=I,topk=8,cores=plan.cores,defer_send=bool(sched&8),accuracy_only=args.accuracy_only,pmu_requested=args.pmu,
                ab=args.ab,capacity=capacity,stage_check=args.stage_check,chunks=getattr(plan,"chunks",0),fold_ab=args.fold_ab,fold_arm=name if args.fold_ab else None,
                return_segment_ab=args.return_segment_ab,arm_order=[arm for arm,_ in arms],return_segments=int(settings["G64_RETURN_SEGMENTS"]),
                early_tail_ab=args.early_tail_ab,early_tail_put=bool(sched&EARLY_TAIL_PUT),
                fold_quiet_ab=args.fold_quiet_ab,fold_wait_quiet=bool(sched&FOLD_WAIT_QUIET),
                early_fold=bool(sched&EARLY_FOLD),settings=settings,
                calls_per_replay=0 if args.accuracy_only else 6,retained_calls=[] if args.accuracy_only else [4,5,6],routes=str(args.routes) if args.routes else "synthetic:20261229")
            (d/"run_manifest.json").write_text(json.dumps(manifest,indent=2))
    if rank==0:print("Peer windows ready",flush=True)
    torch.npu.matmul.allow_hf32=False
    r1,w1=make_pack(H,2*I,rank,dev,4177)
    r2,w2=make_pack(I,H,rank,dev,6521)
    projections=prepare_projections(w1,w2)
    primary_smooth=(.5+(torch.arange(E)[:,None]*3+torch.arange(I)[None,:]+rank).remainder(23).float()/24).to(dev)
    smooth=with_replica(primary_smooth)
    stream=torch.npu.Stream()
    if not args.accuracy_only or args.stage_check:init_timing(plan,args)
    results={name or "":[] for name,_ in arms};overviews={name or "":[] for name,_ in arms}
    for bs in args.bs:
        for name in args.loads:
            ids=generate(w,bs,name) if not (args.routes and name=="p99") else __import__('numpy').load(args.routes/f"ep{w}-bs{bs}.npy",allow_pickle=False)
            if ids.shape!=(w,bs,8) or ids.dtype.name!="int32":
                raise ValueError(f"Expected int32 [{w},{bs},8] routes, got {ids.dtype} {ids.shape}")
            metrics=measure(ids)
            fingerprints=[None]*w
            dist.all_gather_object(fingerprints,metrics['route_sha256'])
            if len(set(fingerprints))!=1:raise ValueError("Route files differ across ranks")
            inputs=all_inputs(bs,ids,rank,dev)
            x,s,idx,probs=(v[rank].contiguous() for v in inputs)
            y=torch.empty((bs,H),dtype=torch.bfloat16,device=dev)
            ref=expected(inputs,r1,r2,primary_smooth,rank)
            dist.barrier()
            if rank==0:print(f"Golden ready: BS{bs} {name}",flush=True)
            addresses=None
            saved_probs=probs.clone() if args.return_segment_ab or args.early_tail_ab or args.fold_quiet_ab else None
            for arm_name,sched in arms:
                key=arm_name or ""; d=arm_dirs[key]
                forward=plan.prepare(x,s,idx,probs,w1,w2,smooth,y,schedule=sched,projections=projections)
                if addresses is not None and forward.buffer_addresses!=addresses:
                    raise RuntimeError("Paired normal kernels received different buffer addresses")
                addresses=forward.buffer_addresses
                # Reusing identical rows could mask an early read of the previous
                # epoch. Change its contents on the same addresses, outside timing.
                if saved_probs is not None:probs.zero_()
                forward();torch.npu.synchronize()
                if saved_probs is not None:
                    zero_epoch_ok=bool((y==0).all())
                    probs.copy_(saved_probs)
                    torch.npu.synchronize()
                graph=torch.npu.NPUGraph()
                with torch.npu.graph(graph,stream=stream):forward()
                y.fill_(float('nan'));torch.npu.synchronize();graph.replay();torch.npu.synchronize()
                starts=plan.slot_starts.cpu().tolist()
                slot_rows=[end-start for start,end in zip(starts,starts[1:])]
                delta=y.float()-ref.float()
                per=dict(rank=rank,slot_rows=slot_rows,rows_match=starts[0]==0 and slot_rows==metrics["expert_received_rows"][rank],
                         different=int((y!=ref).sum()),max_abs=float(delta.abs().max()),
                         rel_rmse=float(delta.norm()/ref.float().norm().clamp_min(1e-30)),
                         finite=bool(y.isfinite().all() and ref.isfinite().all()))
                if len(arms)==2:per["forward_buffer_addresses"]=addresses
                if saved_probs is not None:per["previous_epoch_zero_output"]=zero_epoch_ok
                if per["different"]:
                    index = int(torch.nonzero((y != ref).reshape(-1), as_tuple=False)[0, 0])
                    token, channel = divmod(index, H)
                    per["first_output_difference"] = {
                        "token": token, "channel": channel,
                        "actual_bf16_bits": int(y[token, channel].view(torch.int16)) & 65535,
                        "golden_bf16_bits": int(ref[token, channel].view(torch.int16)) & 65535,
                    }
                if args.stage_check:
                    per["max_abs"] = per["max_abs"] if math.isfinite(per["max_abs"]) else None
                    per["rel_rmse"] = per["rel_rmse"] if math.isfinite(per["rel_rmse"]) else None
                    from stage_check import diagnose
                    per["stage_check"] = diagnose(plan, inputs, ids, metrics["expert_received_rows"][rank],
                                                   r1, r2, smooth, y, ref)
                if not args.accuracy_only:
                    per.update(timing(plan,forward,stream,x,s,d/f"bs{bs}-{name}"/f"rank{rank:02d}"))
                    if w==64:
                        per['trace_matches_plain']=pipeline(plan,stream,x,s,idx,probs,w1,w2,smooth,y,
                                                           d/f"bs{bs}-{name}",name,args.pmu,schedule=sched,projections=projections)
                        if args.pmu:
                            pmu_dir=d/f"bs{bs}-{name}"/f"pmu-{args.pmu}"/f"rank{rank:02d}"
                            per["pmu_native_tables"]=[str(t.relative_to(d)) for pat in ("kernel_details.csv","op_summary*.csv")
                                                      for t in sorted(pmu_dir.rglob(pat))]
                details=[None]*w;dist.all_gather_object(details,per);graph.reset()
                acc=all(p["finite"] and p["different"]==0 for p in details)
                result=dict(ep=w,bs=bs,load=name,direct_return=plan.direct_return,input_mode=plan.input_mode,schedule=sched,chunks=getattr(plan,"chunks",0),target_us=TARGET[bs],accuracy=acc,
                            different=sum(p["different"] for p in details),routing=metrics,ranks=details)
                if args.fold_ab:
                    result["fold_arm"]=arm_name;result["early_fold"]=bool(sched&EARLY_FOLD)
                if sched&SEGMENTED_RETURN or args.return_segment_ab:
                    result.update(return_segments=2 if sched&SEGMENTED_RETURN else 1,
                                  segment_arm=arm_name,early_fold=bool(sched&EARLY_FOLD))
                if saved_probs is not None:
                    result["previous_epoch_matches"]=all(p["previous_epoch_zero_output"] for p in details)
                if args.early_tail_ab or sched&EARLY_TAIL_PUT:result["early_tail_put"]=bool(sched&EARLY_TAIL_PUT)
                if args.fold_quiet_ab or sched&FOLD_WAIT_QUIET:result["fold_wait_quiet"]=bool(sched&FOLD_WAIT_QUIET)
                if not args.accuracy_only:
                    times=[max(p["us"][j] for p in details) for j in range(6)]
                    result.update(max_rank_us=times,mean_us=sum(times[3:])/3)
                    if not rank:
                        for j,t in enumerate(times):
                            print(f"EP{w} BS{bs} {name}{' '+arm_name if arm_name else ''} call {j+1}: max_rank={t:.3f} us "
                                  f"({'retained' if j>=3 else 'warmup'})",flush=True)
                result["expert_rows"]=sum(sum(p["slot_rows"]) for p in details)
                result["replica_rows"]=sum(p["slot_rows"][-1] for p in details)
                result["routing_matches_device"]=all(p["rows_match"] for p in details) and result["expert_rows"]==w*bs*8
                result['target_met']=(result['mean_us']<=TARGET[bs]) if w==64 and not args.accuracy_only else None
                result['passed']=acc and result['routing_matches_device'] and (name!='p99' or not metrics['outside_bounds']) and result['target_met'] is not False
                result['passed'] &= result.get("previous_epoch_matches",True)
                if 'trace_matches_plain' in per:
                    result['pipeline_trace']=f"bs{bs}-{name}/pipeline.json"
                    result['pipeline_overview']=f"bs{bs}-{name}/pipeline.svg"
                    result['trace_matches_plain']=all(p['trace_matches_plain'] for p in details)
                    result['passed'] &= result['trace_matches_plain']
                if w==64 and not args.accuracy_only and rank==0:
                    import numpy as np
                    from optimization import write_case,write_table
                    case=d/f"bs{bs}-{name}"
                    np.save(case/"routes.npy",ids,allow_pickle=False)
                    result["native_calls"],row=write_case(case,result)
                    if args.pmu:result["pmu_requested"]=args.pmu
                    result["gateway_bytes_match"]=row["请求字节吻合"]
                    result['passed'] &= result["gateway_bytes_match"]
                    result['passed'] &= result.get("return_segment_observations_match",True)
                    overviews[key].append(row);write_table(d/"optimization.csv",overviews[key])
                if args.stage_check:
                    result["stages_match"] = all(p["stage_check"]["first_failed"] is None for p in details)
                    from collections import Counter
                    result["first_failed_by_rank_count"] = dict(Counter(p["stage_check"]["first_failed"] or "pass"
                                                                       for p in details))
                    result["passed"] &= result["stages_match"]
                results[key].append(result)
                if not rank:
                    (d/'results.json').write_text(json.dumps(results[key],indent=2,allow_nan=False))
                    print({k:v for k,v in result.items() if k not in ('ranks','routing','native_calls')},flush=True)
                if args.stage_check and not result["passed"]:
                    plan.close()
                    return False
    plan.close()
    def accept(r):
        if not args.ab:return r["passed"]
        return (r["accuracy"] and r["routing_matches_device"] and
                (r["load"]!="p99" or not r["routing"]["outside_bounds"]) and
                r.get("trace_matches_plain",True) and r.get("gateway_bytes_match",True) and
                r.get("return_segment_observations_match",True) and r.get("previous_epoch_matches",True)
                and r.get("stages_match",True))
    flags=[all(map(accept,[r for lst in results.values() for r in lst]))]
    dist.broadcast_object_list(flags,src=0)
    return flags[0]

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--library',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--bs',type=int,nargs='+',choices=TARGET,default=list(TARGET))
    p.add_argument('--loads',nargs='+',choices=['balanced','p99'],default=['balanced','p99'])
    p.add_argument("--ab",action="store_true",help="Keep target misses in results, but only fail the A/B process for correctness, protocol, or execution errors")
    pair=p.add_mutually_exclusive_group()
    pair.add_argument('--fold-ab',action='store_true',help='Run paired A/B in one process/Plan/stream: A disables EarlyFold, B enables it, outputs under A/ and B/')
    pair.add_argument('--return-segment-ab',action='store_true',help='Keep EarlyFold on; compare whole vs two consecutive source-token return segments in one Plan')
    pair.add_argument('--early-tail-ab',action='store_true',help='Keep two return segments; B posts ready first-wave tail rows during CombineTail')
    pair.add_argument('--fold-quiet-ab',action='store_true',help='Keep early-tail two-segment returns; B retires QP0 in a Fold wait after its first ready batch')
    p.add_argument('--routes',type=Path);p.add_argument('--accuracy-only',action='store_true')
    p.add_argument('--pmu',choices=['PipeUtilization','Memory','L2Cache'],help="One native PMU group on EP64 diagnostic replay only")
    p.add_argument("--stage-check",action="store_true",help="Compare completed replay scratch against an independent stage golden; use with --accuracy-only")
    p.add_argument("--capacity",type=int,help="Keep the plan allocation of an earlier run when selecting a subset of BS")
    a=p.parse_args()
    if a.capacity is not None and not max(a.bs)<=a.capacity<=512:
        p.error("--capacity must cover every selected BS and be at most 512")
    if (a.fold_ab or a.return_segment_ab or a.early_tail_ab or a.fold_quiet_ab) and int(os.environ.get('WORLD_SIZE',0))!=64:
        p.error('Paired return experiments require EP64')
    if a.return_segment_ab and min(a.bs)<60:p.error('--return-segment-ab requires BS >= 60')
    if (a.early_tail_ab or a.fold_quiet_ab) and min(a.bs)<448:p.error('Early-tail paired schedules require BS448 or BS512')
    if a.stage_check and (not a.accuracy_only or int(os.environ.get("WORLD_SIZE",0))!=64):
        p.error("--stage-check requires --accuracy-only and EP64")
    if a.pmu and (a.accuracy_only or int(os.environ['WORLD_SIZE'])!=64):
        p.error("--pmu requires an EP64 performance run")
    torch.npu.set_device(int(os.environ['LOCAL_RANK']));dist.init_process_group('hccl')
    try: ok=run(a)
    finally: dist.destroy_process_group()
    raise SystemExit(0 if ok else 1)
