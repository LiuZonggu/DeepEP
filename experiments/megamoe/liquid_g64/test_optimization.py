"""CPU fixtures for post-processing; no NPU timings or profiles are fabricated in run_all."""
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from optimization import traffic_counts,link_load,write_case
from pipeline_trace import GATEWAYS


def fixture(out,bs):
    # Every token hits ranks 16,17,32, with five duplicate destination-rank hits.
    ids=np.tile(np.array([160,161,162,163,170,171,320,321],np.int32),(64,bs,1))
    np.save(out/"routes.npy",ids)
    links,hosts=traffic_counts(ids)
    events=[];ranks=[]
    for rank in range(64):
        def event(stage,kind,group,begin,dur,cat,**extra):
            events.append(dict(ph="X",ts=begin,dur=dur,name=stage,cat=cat,
                args=dict(stage=stage,rank=rank,engine=kind,group=group,**extra)))
        event("RoutedFC1","AIC",0,1,6,"计算");event("RoutedFC1","AIC",1,3,5,"计算")
        event("FC2","AIC",1,40,1,"计算");event("FoldBF16","AIV0",0,50,1+rank,"计算")
        for i,(stage,(_,local)) in enumerate(GATEWAYS.items()):
            for v in range(16 if local else 4):
                peer=rank//16*16+v if local else v*16+rank%16
                if peer==rank:continue
                size=link_load(stage,rank,peer,bs,links,hosts)[2]
                trans="UDMA" if local else "RoCE"
                args=dict(peer_rank=peer,qp=0 if local else 1,transport=trans)
                kind="AIV1" if v%2 else "AIV0"
                event(stage,kind,v//2,4+i*8,3,trans,data_bytes=size,**args)
                event("Wait"+stage,kind,v//2,7+i*8,1,"等待对端",**args)
        ranks.append(dict(rank=rank,us=[10.,11.,12.,20. if rank in (0,2) else 10.,
                                        18. if rank==0 else 12.,17. if rank==1 else 10.],
                          slot_rows=[bs]*10+[0],clock=[[1000,30]]*6))
    meta=dict(cycles_per_us=1000,release_skew_us=.03,clocks=[{"error_bound_cycles":20}]*64)
    (out/"pipeline.json").write_text(json.dumps(dict(traceEvents=events,otherData=meta)))
    return dict(bs=bs,load="balanced",target_us=70,mean_us=55/3,accuracy=True,routing_matches_device=True,
                trace_matches_plain=True,max_rank_us=[10.,11.,12.,20.,18.,17.],ranks=ranks,
                routing=dict(route_sha256=hashlib.sha256(ids.astype("<i4").tobytes()).hexdigest()))


class Optimization(unittest.TestCase):
    def test_segment_oracle_counts_empty_tail_and_breaks_a_contiguous_put(self):
        from optimization import segment_return_loads,segment_observations_match
        ids=np.full((64,5,8),-1,np.int32)
        ids[0,2,:2]=[12,13];ids[0,3,0]=12  # adjacent in the same rank's compact return buffer
        ids[0,2,2]=160                     # host 1 has a head row but an empty tail
        loads=segment_return_loads(ids)
        self.assertEqual(loads["ReturnUDMA",1,0,0],(1,4160,1))
        self.assertEqual(loads["ReturnUDMA",1,0,1],(1,4160,1))
        self.assertEqual(loads["ReturnRoCE",16,0,0],(1,512+4160,1))
        self.assertEqual(loads["ReturnRoCE",16,0,1],(0,0,0))
        self.assertEqual(loads["ReturnRoCE",48,0,0],(0,512,1))
        grouped={r:[{"args":{"stage":"GatewayHeadReady","epoch":3}}] for r in range(64)}
        for aiv,segment,host in ((2,0,0),(2,0,1),(3,1,0)):
            grouped[0].append({"args":dict(stage=f"Fold{'Head' if segment==0 else ''}Host{host}",
                engine="AIV1" if aiv%2 else "AIV0",group=aiv//2,segment=segment,peer_host=host,epoch=3)})
        self.assertTrue(segment_observations_match(ids,grouped))
        grouped[0][-1]["args"]["segment"]=0
        self.assertFalse(segment_observations_match(ids,grouped))

    def test_segment_link_combines_early_host_wave_with_token_head_once(self):
        from optimization import rank_trace,segment_return_loads
        ids=np.full((64,4,8),-1,np.int32)
        ids[:,0,0]=12;ids[:32,2,0]=12
        loads=segment_return_loads(ids);links,hosts=traffic_counts(ids)
        trace=[]
        def emit(stage,begin,n):
            args=dict(stage=stage,rank=1,engine="AIV0",group=0,transport="UDMA",peer_rank=0,qp=0,
                      data_puts=n,data_bytes=4160*n)
            trace.append(dict(name=stage,cat="UDMA",ts=begin,dur=1,args=args))
        emit("ReturnUDMAFirst",1,2);emit("ReturnUDMAHead",4,2);emit("ReturnUDMA",6,2)
        row=rank_trace(1,trace,4,links,hosts,schedule=64,segments=loads)[1][0]
        self.assertEqual((row["段0设备B"],row["段0推导B"],row["段0设备PUT"],row["段0推导PUT"]),(16640,16640,4,4))
        self.assertEqual((row["段1设备B"],row["段1推导B"],row["数据请求B(设备)"],row["提交标志B(协议)"]),(8320,8320,24960,64))
        self.assertIsNone(row["等对端提交us"])

    def test_early_tail_only_charges_ready_sources_and_keeps_commits(self):
        from optimization import early_tail_loads,segment_return_loads,rank_trace
        ids=np.full((64,5,8),-1,np.int32)
        ids[0,3,:2]=[12,13];ids[0,4,0]=14    # both tokens in a contiguous run, duplicated rank in token 3
        ids[16,4,0]=12;ids[32,3,0]=12        # source 32 must wait for CombineTail
        ids[48,2,0]=12                       # odd BS: token 2 belongs to the head
        loads=segment_return_loads(ids);early=early_tail_loads(ids)
        self.assertEqual(early[1,0],(3*4160,2))
        self.assertEqual(early[2,0],(0,0))
        self.assertEqual(loads["ReturnUDMA",1,0,1],(4,4*4160,3))
        links,hosts=traffic_counts(ids);trace=[]
        def emit(stage,ts,rows,puts):
            trace.append(dict(name=stage,cat="UDMA",ts=ts,dur=1,args=dict(stage=stage,rank=1,
                group=0,engine="AIV0",transport="UDMA",peer_rank=0,qp=0,data_puts=puts,data_bytes=rows*4160)))
        emit("ReturnUDMAFirst",1,0,0);emit("ReturnUDMATailFirst",2,3,2)
        emit("ReturnUDMAHead",4,1,1);emit("ReturnUDMA",5,1,1)
        row=rank_trace(1,trace,5,links,hosts,schedule=64|128,segments=loads,early_tail=early)[1][0]
        self.assertEqual((row["提前尾段设备PUT"],row["提前尾段推导PUT"],row["段1设备PUT"],row["段1推导PUT"]),(2,2,3,3))
        self.assertEqual((row["数据请求B(设备)"],row["数据请求B(推导)"],row["提交标志B(协议)"]),(5*4160,5*4160,64))
        del trace[1]
        with self.assertRaisesRegex(ValueError,"Missing early tail"):
            rank_trace(1,trace,5,links,hosts,schedule=64|128,segments=loads,early_tail=early)

    def test_early_dispatch_requires_complete_posts_to_all_three_peers(self):
        from optimization import early_dispatch_lead
        rank = 17
        peers = (1, 33, 49)
        stages = ("InputCredit", "InputMetaRoCE", "DispatchRoCE", "InputTailRoCE")
        events = [{"ts": 20., "args": {"stage": "BuildRoutes"}}]
        by_stage = {(st, peer): {"ts": float(2*j), "dur": 1.} for j, st in enumerate(stages) for peer in peers}
        self.assertEqual(early_dispatch_lead(rank, events, by_stage), 13.)
        tail = by_stage["InputTailRoCE", 49]
        tail["ts"] = 21.
        with self.assertRaisesRegex(ValueError,"after route build"):
            early_dispatch_lead(rank, events, by_stage)
        tail["ts"] = 4.
        with self.assertRaisesRegex(ValueError,"Out-of-order"):
            early_dispatch_lead(rank, events, by_stage)
        del by_stage["InputTailRoCE", 49]
        with self.assertRaisesRegex(ValueError,"Missing early dispatch"):
            early_dispatch_lead(rank, events, by_stage)

    def test_distinct_token_rank_vs_distinct_token_host(self):
        bs=4
        x=np.tile(np.array([160,161,162,163,170,171,320,321],np.int32),(64,bs,1))
        links,hosts=traffic_counts(x)
        self.assertEqual((int(links[0,16]),int(links[0,17]),int(hosts[0,1])),(bs,bs,bs))
        self.assertEqual(link_load("DispatchUDMA",16,17,bs,links,hosts)[0],4*bs)
        self.assertEqual(link_load("ReturnRoCE",16,0,bs,links,hosts),(2*bs,2*bs,512+2*bs*4160,1))
        self.assertEqual(link_load("ReturnRoCE",48,0,bs,links,hosts),(0,0,512,1))

    def test_direct_return_coalesces_different_tokens_in_host_rank_order(self):
        from optimization import direct_return_counts
        # Source lane 0 alternates between an exclusive contributor and two contributors.
        ids=np.full((64,4,8),-1,np.int32)
        ids[0,0,:2]=[12,13];ids[0,1,0]=30;ids[0,2,:2]=[11,22];ids[0,3,0]=12
        # Host 0 directory rows: [r1, r3, r1,r2, r1]. r1's three sends are disjoint.
        counts=direct_return_counts(ids)
        self.assertEqual((counts[1,0],counts[2,0],counts[3,0]),(3,1,1))
        ids[0,1,:]=-1
        self.assertEqual(direct_return_counts(ids)[1,0],2)

    def test_wave_charges_all_bytes_and_only_real_overlap(self):
        from optimization import rank_trace
        bs=4; ids=np.tile(np.arange(8,dtype=np.int32)+160,(64,bs,1));links,hosts=traffic_counts(ids)
        trace=[]
        def emit(stage,lane,a,b,cat,**meta):
            trace.append(dict(name=stage,ts=a,dur=b-a,cat=cat,args=dict(stage=stage,rank=0,
                engine="AIC" if lane%3==0 else "AIV0",group=lane//3,**meta)))
        args=dict(peer_rank=1,qp=0,transport="UDMA")
        byte_count=4*bs*4160
        emit("FC2Tail",0,1,9,"计算");emit("CombineQuant",31,5,12,"计算")
        emit("ReturnUDMAFirst",2,15,21,"UDMA",data_bytes=byte_count//2,**args)
        emit("CombineTail",31,17,30,"计算")
        emit("ReturnUDMA",2,35,42,"UDMA",data_bytes=byte_count//2,**args)
        emit("WaitReturnUDMA",2,42,47,"等待对端",**args)
        _,tr,r=rank_trace(0,trace,bs,links,hosts)
        self.assertEqual((r["后半FC2与前半Combine交集us"],r["前半UDMA与后半Combine交集us"]),(4,4))
        self.assertEqual((len(tr),tr[0]["数据请求B(设备)"],tr[0]["数据请求B(推导)"],tr[0]["数据PUT数"]),(1,byte_count,byte_count,4))
        self.assertEqual((tr[0]["发送及quiet耗时us"],tr[0]["等对端提交us"]),(13,5))

    def test_input_protocol_deduplicates_and_distinguishes_pull_from_push(self):
        from optimization import input_counts
        ids=np.tile(np.array([161,162,163,164,165,166,167,168],np.int32),(64,4,1))
        ids[0,1]=[170,171,172,173,174,175,176,177]
        ids[0,2]=[200,201,202,203,204,205,206,207]
        # Source 0's first-priority rows to host 1 are t1(slot0 rank17) and t2(slot0 rank20).
        a=input_counts(ids,3)
        self.assertEqual(a["DispatchRoCE",0,16],(2,2,8192,1,0,4))
        self.assertEqual(a["InputTailRoCE",0,16],(2,2,8192,1,0,4))
        self.assertEqual(a["InputMetaUDMA",16,17],(16,16,1088,4,0,32))
        self.assertEqual(a["DispatchUDMA",17,16],(1,1,4096,0,1,64))
        self.assertEqual(a["DispatchRoCE",0,32],(0,0,0,0,0,4))
        self.assertEqual(input_counts(ids,1)["DispatchRoCE",0,32],(0,4,16384,1,0,4))

    def test_split_get_readiness_precedes_release_and_wire_sizes_are_unchanged(self):
        from optimization import input_counts,rank_trace
        ids=np.tile(np.array([10,11,12,13,14,15,16,17],np.int32),(64,4,1))
        before=input_counts(ids,4);after=input_counts(ids,4,1)
        for key in before:
            self.assertEqual(before[key][:5],after[key][:5])
        self.assertEqual(sum(v[-1]-after[k][-1] for k,v in before.items()),64*15*32)
        args=dict(stage="DispatchUDMA",peer_rank=1,rank=0,qp=0,group=0,engine="AIV1",transport="UDMA",
                  data_bytes=after["DispatchUDMA",0,1][2])
        pre=after["LocalHeadGet",0,1]
        data=[dict(args={**args,"data_bytes":args["data_bytes"]-pre},ts=3,dur=2,name="GET ready",cat="UDMA"),
              dict(args={**args,"stage":"LocalHeadGet","data_bytes":pre},ts=0,dur=1,name="local prefetch",cat="UDMA")]
        links,hosts=traffic_counts(ids)
        row=rank_trace(0,data,4,links,hosts,inputs=after,schedule=1)[1][0]
        self.assertEqual((row["等对端提交us"],row["提交标志B(协议)"]),(0,32))
        with self.assertRaisesRegex(ValueError,"Missing wait"):
            rank_trace(0,data[:1],4,links,hosts,inputs=before)

    def test_compute_overlap_uses_only_post_acquire_tile_samples(self):
        from optimization import rank_trace
        def event(stage,engine,a,b):
            return dict(name=stage,cat="计算",ts=a,dur=b-a,args=dict(stage=stage,engine=engine,group=0,rank=0))
        events=[event("FC2","AIC",1,31),event("ActHeadBlock","AIV1",3,19),
                event("DownHeadBlock","AIC",11,22),event("ActTailBlock","AIV0",33,40),
                event("DownTailBlock","AIC",42,49)]
        _,_,metrics=rank_trace(0,events,4,None,None,schedule=2)
        self.assertEqual(metrics["SwiGLU与已放行FC2样本交集us"],8)

    def test_local_prefetch_accounted_on_issuer_with_empty_destination(self):
        from optimization import input_counts
        ids=np.full((64,4,8),-1,np.int32)
        ids[0,0,0]=10;ids[0,0,1]=12 # slot zero moves to source 0; slot 2 still executes at rank 1.
        ids[16,2,0]=10
        totals=input_counts(ids,4,1)
        self.assertEqual(totals["LocalHeadGet",1,0]+totals["LocalTailGet",1,0],4096)
        self.assertEqual(totals["LocalHeadGet",1,2]+totals["LocalTailGet",1,2],0)
        self.assertEqual(totals["DispatchUDMA",1,0][2]+totals["InputTailUDMA",1,0][2],8192)

    def test_send_owner_computes_before_final_retirement(self):
        from optimization import rank_trace
        ids=np.tile(np.arange(8,dtype=np.int32)+10,(64,4,1));links,hosts=traffic_counts(ids)
        events=[]
        def event(stage,peer,group,engine,t,dur,cat,**extra):
            args=dict(stage=stage,rank=0,group=group,engine=engine,**extra)
            if peer is not None:args.update(peer_rank=peer,transport="RoCE" if peer>=16 else "UDMA",qp=int(peer>=16))
            e=dict(name=stage,ts=t,dur=dur,cat=cat,args=args);events.append(e);return e
        for lane in (1,2,3):
            peer=16*lane;g=lane//2;v="AIV1" if lane%2 else "AIV0"
            event("InputCreditPost",peer,g,v,1,1,"RoCE")
            event("PackAfterCredit",None,g,v,2,2,"准备")
            event("InputCredit",peer,g,v,4,1,"等待对端")
            event("ReturnRoCE",peer,g,v,12,1,"RoCE",data_bytes=link_load("ReturnRoCE",0,peer,4,links,hosts)[2])
            event("FoldBF16",None,g,v,13,3,"计算",tokens_done=1)
            event("WaitReturnRoCE",peer,g,v,16,1,"等待对端")
            end=event("PutDrainRoCE",peer,g,v,18,2,"等待本地队列")
        _,tr,stats=rank_trace(0,events,4,links,hosts,schedule=8)
        self.assertTrue(all(row["发送及quiet耗时us"] is None and row["该队列整轮最终回收us"]==2 for row in tr))
        self.assertEqual(stats["三个RoCE发送核回收前完成Fold的token"],3)
        end["ts"]=14
        with self.assertRaisesRegex(ValueError,"outside post-to-drain"):
            rank_trace(0,events,4,links,hosts,schedule=8)

    def test_qp0_quiet_once_in_wait_or_after_ack(self):
        from optimization import qp0_retirements
        def event(stage,v,start,stop,**fields):
            return dict(ts=start,dur=stop-start,args=dict(stage=stage,group=v//2,
                        engine="AIV1" if v%2 else "AIV0",**fields))
        events=[]
        for v in range(1,16):  # rank 0's unique non-self QP0 owners
            events.extend((event("ReturnUDMA",v,1,2),event("FoldFirstWrite",v,6,7),
                           event("FoldLastWrite",v,20,22),event("FoldDrain",v,22,40),
                           event("WaitInputTailUDMA",v,23,24)))
            if v<4:
                events.extend((event("ReturnRoCE",v,3,4),event("PutDrainRoCE",v,31,32)))
            if v!=14:events.append(event("PutDrainUDMA",v,25,29,peer_rank=v,qp=0))
        early=event("FoldWaitQuietUDMA",14,12,17,peer_rank=14,qp=0,missing_port_mask=32,pending_token_mask=0xfc)
        late=event("PutDrainUDMA",14,25,29,peer_rank=14,qp=0)
        rows=qp0_retirements(0,events+[early],448,505)
        self.assertEqual((len(rows),sum(r["position"]=="fold_wait" for r in rows)),(15,1))
        self.assertTrue(all(r["position"]=="exit" for r in qp0_retirements(0,events+[late],448,505)))
        for malformed in ([],[early,late],[early,early]):
            with self.assertRaises(ValueError):qp0_retirements(0,events+malformed,448,505)
        with self.assertRaisesRegex(ValueError,"Fold-wait quiet"):qp0_retirements(0,events+[early],448,249)
        for change in (dict(ts=4),dict(dur=12),dict(args={**early["args"],"pending_token_mask":0xff}),
                       dict(args={**early["args"],"peer_rank":13})):
            with self.assertRaises(ValueError):qp0_retirements(0,events+[{**early,**change}],448,505)

    def test_one_case_tables_and_independent_replays(self):
        bs=4
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);r=fixture(out,bs)
            calls,summary=write_case(out,r)
            self.assertEqual(calls[3]["slowest_ranks"],[0,2])
            self.assertEqual(sum(c["retained"] for c in calls),3)
            self.assertEqual(summary["保留均值最慢rank"],0);self.assertEqual(summary["打点末出最晚rank"],63)
            def read(name):
                with (out/name).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
            ranks=read("ranks.csv");links=read("links.csv")
            self.assertEqual((len(ranks),len(links)),(64,64*36))
            self.assertEqual(float(ranks[0]["AIC投影区间us"]),8)
            self.assertEqual(float(ranks[0]["通信区间us"]),12)
            self.assertEqual(float(ranks[0]["投影通信重叠us"]),3)
            self.assertEqual(float(ranks[0]["未被投影覆盖通信us"]),9)
            self.assertTrue(summary["请求字节吻合"])
            doc=json.loads((out/"pipeline.json").read_text())
            next(e for e in doc["traceEvents"] if e["args"]["stage"]=="ReturnRoCE")["args"]["data_bytes"]+=32
            (out/"pipeline.json").write_text(json.dumps(doc))
            self.assertFalse(write_case(out,r)[1]["请求字节吻合"])
            r["routing"]["route_sha256"]="wrong"
            with self.assertRaisesRegex(ValueError,"logical routes"):write_case(out,r)
