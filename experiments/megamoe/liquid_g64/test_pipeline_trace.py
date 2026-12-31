import json
import csv
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from pipeline_trace import describe, write_trace


class PipelineTrace(unittest.TestCase):
    def test_segment_trace_decodes_payload_counts_and_both_host_commits(self):
        names=["RoutedFC1","FC2","DirectDirectory","FoldBF16","FoldHeadWrites","FoldTailWrites",
               "ReturnUDMAHead","ReturnUDMA","GatewayHeadReady","GatewayTailReady","ReturnRoCEHead","ReturnRoCE",
               "FoldHeadHost0","FoldHost0","FoldWaitQuietUDMA"]
        stamps=np.zeros((1,84,len(names),3),np.int64)
        def stamp(lane,stage,words=0):
            i=names.index(stage);stamps[0,lane,i]=(120+2*i,121+2*i,words)
        for lane in range(84):
            stamp(lane,"FC2");stamp(lane,"RoutedFC1")
        stamp(1,"DirectDirectory")
        for v in range(56):
            lane=3*(v//2)+1+v%2
            tokens=list(range(v,60,56));stamp(lane,"FoldBF16",len(tokens)<<16)
            for stage,n in (("FoldHeadWrites",sum(t<30 for t in tokens)),("FoldTailWrites",sum(t>=30 for t in tokens))):
                if n:stamp(lane,stage,n)
            if v<16:
                for stage in ("ReturnUDMAHead","ReturnUDMA"):stamp(lane,stage,(2<<32)|8320 if v else 0)
            if v<4:
                for stage in ("ReturnRoCEHead","ReturnRoCE"):stamp(lane,stage,(1<<32)|512 if v else 0)
                for stage in ("GatewayHeadReady","GatewayTailReady"):stamp(lane,stage,7)
        stamp(1,"FoldHeadHost0",7);stamp(1,"FoldHost0",7)
        with tempfile.TemporaryDirectory() as folder:
            args=dict(bs=60,load="balanced",schedule=121,cycles_per_us=1,reference=100,release_skew=0)
            clocks=np.array([[0,0,90,105,1]])
            write_trace(folder,names,stamps,clocks,**args)
            events=json.loads((Path(folder)/"pipeline.json").read_text())["traceEvents"]
            descriptor=next(e["args"] for e in events if e.get("args",{}).get("stage")=="ReturnUDMAHead" and e["args"]["peer_rank"]==1)
            self.assertEqual((descriptor["segment"],descriptor["data_puts"],descriptor["data_bytes"]),(0,2,8320))
            with (Path(folder)/"fold_observations.csv").open() as f:
                self.assertEqual([(r["segment"],r["epoch"]) for r in csv.DictReader(f)],[("0","7"),("1","7")])
            stamps[0,1,names.index("FoldHeadWrites"),2]=0
            with self.assertRaisesRegex(ValueError,"coverage"):write_trace(folder,names,stamps,clocks,**args)
            stamp(1,"FoldHeadWrites",1)
            q=names.index("FoldWaitQuietUDMA")
            stamp(2,"FoldWaitQuietUDMA",(32<<16)|2)
            with self.assertRaisesRegex(ValueError,"control schedule"):write_trace(folder,names,stamps,clocks,**args)
            args["schedule"]|=256
            write_trace(folder,names,stamps,clocks,**args)
            events=json.loads((Path(folder)/"pipeline.json").read_text())["traceEvents"]
            rec=next(e["args"] for e in events if e["args"].get("stage")=="FoldWaitQuietUDMA")
            self.assertEqual((rec["qp"],rec["peer_rank"],rec["missing_port_mask"],rec["pending_token_mask"]),(0,1,32,2))
            stamps[0,2,q]=0
            write_trace(folder,names,stamps,clocks,**args)  # all owners may take the exit path

    def test_early_tail_prepost_checks_lane_coverage_and_order_in_both_arms(self):
        names=["FC2","RoutedFC1","FC2Tail","ReturnUDMAFirst","ReturnUDMATailFirst","ReturnUDMAHead",
               "ReturnUDMA","GatewayHeadReady","GatewayTailReady","ReturnRoCEHead","ReturnRoCE",
               "FoldBF16","FoldHeadWrites","FoldTailWrites","DirectDirectory"]
        stamps=np.zeros((1,84,len(names),3),np.int64)
        def mark(lanes,stage,value=0):
            i=names.index(stage);stamps[0,lanes,i]=(110+2*i,111+2*i,value)
        mark(slice(None),"FC2");mark(slice(None),"RoutedFC1");mark(0,"FC2Tail")
        qp0=[3*(v//2)+1+v%2 for v in range(16)]
        folds=[3*(v//2)+1+v%2 for v in range(56)]
        for stage in ("FoldHeadWrites","FoldTailWrites"):mark(folds,stage,4)
        mark(folds,"FoldBF16",8<<16)
        for stage in ("ReturnUDMAFirst","ReturnUDMATailFirst","ReturnUDMAHead","ReturnUDMA"):
            mark(qp0,stage,(1<<32)+4160)
        stamps[0,qp0[0],names.index("ReturnUDMATailFirst"),2]=0
        for stage in ("GatewayHeadReady","GatewayTailReady","ReturnRoCEHead","ReturnRoCE"):
            mark(qp0[:4],stage,(1<<32)+4160 if stage.startswith("Return") else 5)
        mark(1,"DirectDirectory")
        with tempfile.TemporaryDirectory() as folder:
            args=dict(bs=448,load="balanced",cycles_per_us=1,reference=100,release_skew=0)
            clocks=np.array([[0,0,90,105,1]])
            write_trace(folder,names,stamps,clocks,schedule=249,**args)
            with self.assertRaisesRegex(ValueError,"control schedule"):write_trace(folder,names,stamps,clocks,schedule=121,**args)
            i=names.index("ReturnUDMATailFirst")
            stamps[0,qp0[1],i,1]+=10
            with self.assertRaisesRegex(ValueError,"interval"):write_trace(folder,names,stamps,clocks,schedule=249,**args)
            stamps[0,qp0[1],i]=0
            with self.assertRaisesRegex(ValueError,"coverage"):write_trace(folder,names,stamps,clocks,schedule=249,**args)

    def test_shared_clock_and_actual_lanes(self):
        # Synthetic device counters only for testing the exporter. Rank 1 starts
        # two us late; normalizing each rank to its own first event would erase it.
        names=["WaitDispatch","Publish","RoutedFC1","FC2","DispatchRoCE","WaitDispatchRoCE"]
        stamps=np.zeros((2,84,len(names),3),np.int64)
        clocks=np.zeros((2,5),np.int64)
        ref=10**16  # Subtract as integers before converting to viewer microseconds.
        for r,offset in enumerate((7000,-3100)):
            base=ref-offset+10+2000*r
            clocks[r]=(offset,12,ref-offset-100,ref-offset+1,1)
            stamps[r,0,0,:2]=[base,base+1000]
            stamps[r,19,1,:2]=[base+100,base+800]
            stamps[r,:,2,:2]=[base+4100,base+5100]
            stamps[r,:,3,:2]=[base+5600,base+6100+500*r]
            stamps[r,2,4,:2]=[base+1010,base+2000] # AIV1 of group 0 -> gateway on host 1.
            stamps[r,2,4,2]=16656
            stamps[r,2,5,:2]=[base+2001,base+2100]
        with tempfile.TemporaryDirectory() as folder:
            slow=write_trace(folder,names,stamps,clocks,bs=4,load="balanced",
                             cycles_per_us=1000,reference=ref,release_skew=0)
            self.assertEqual(slow,1)
            doc=json.loads((Path(folder)/"pipeline.json").read_text())
            events=[e for e in doc["traceEvents"] if e["ph"]=="X"]
            def pick(rank,stage,lane):
                return next(e for e in events if (e["args"]["rank"],e["args"]["stage"],e["tid"])==(rank,stage,lane+1))
            self.assertAlmostEqual(pick(1,"WaitDispatch",0)["ts"]-pick(0,"WaitDispatch",0)["ts"],2)
            self.assertLess(pick(0,"Publish",19)["ts"],pick(0,"WaitDispatch",0)["ts"]+1)
            self.assertEqual(pick(1,"DispatchRoCE",2)["args"]["peer_rank"],17)
            self.assertEqual(pick(1,"DispatchRoCE",2)["args"]["data_bytes"],16656)
            self.assertEqual(pick(1,"WaitDispatchRoCE",2)["cat"],"等待对端")
            self.assertEqual(pick(0,"RoutedFC1",0)["dur"],1)
            self.assertEqual(ET.parse(Path(folder)/"pipeline.svg").getroot().tag,"{http://www.w3.org/2000/svg}svg")
            stamps[1,0,2,1]=0
            with self.assertRaisesRegex(ValueError,"timestamp pair"):
                write_trace(folder,names,stamps,clocks,bs=4,load="balanced",cycles_per_us=1000,reference=ref,release_skew=0)

    def test_deferred_puts_and_final_retirement_have_distinct_events(self):
        for st in ("DispatchRoCE","InputMetaUDMA","ReturnUDMA","ReturnRoCE"):
            label,_,a=describe(st,0,2,False,8)
            self.assertIn("投递",label);self.assertIn("peer_rank",a)
        for st,peer,qp in (("PutDrainUDMA",1,0),("PutDrainRoCE",16,1),("InputCreditPost",16,1)):
            _,_,args=describe(st,0,2,schedule=8)
            self.assertEqual((args["peer_rank"],args["qp"]),(peer,qp))
        self.assertIn("GET",describe("DispatchUDMA",0,2,True,8)[0])
        with self.assertRaisesRegex(ValueError,"owner"):describe("PutDrainUDMA",0,1,schedule=8)

    def test_self_copy_is_not_network_activity(self):
        self.assertEqual(describe("ReturnRoCE",17,2)[1],"本卡复制")
        self.assertEqual(describe("ReturnUDMA",17,1)[2]["peer_rank"],16)
        with self.assertRaisesRegex(ValueError,"Self copy"):
            describe("WaitReturnRoCE",17,2)
