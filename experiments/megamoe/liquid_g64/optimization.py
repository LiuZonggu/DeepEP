"""Post-process one EP64 case. Only device timestamps and PUT descriptors count as measurements."""
from collections import defaultdict
import csv
import hashlib
import json

import numpy as np

from pipeline_trace import GATEWAYS,INPUT_NET
from routes import physical_ids, P


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as out:
        writer=csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def union(intervals):
    result=[]
    for a,b in sorted(intervals):
        if not result or a>result[-1][1]:
            result.append([a,b])
        else:
            result[-1][1]=max(b,result[-1][1])
    return result


def length(intervals):
    return sum(b-a for a,b in union(intervals))


def traffic_counts(ids):
    # links[source, expert rank] counts each token only once at that destination.
    dst=physical_ids(ids)//P
    seen=np.zeros((64,ids.shape[1],64),dtype=bool)
    seen[np.arange(64)[:,None,None],np.arange(ids.shape[1])[None,:,None],dst]=True
    return seen.sum(1),seen.reshape(64,ids.shape[1],4,16).any(3).sum(1)


def link_load(stage,rank,peer,bs,links,hosts):
    # Compare the observed descriptor bytes with the independent route. Headers
    # and 512-byte rounding follow GatewayLayout; one return record is H+64.
    align=lambda n:(n+511)//512*512
    packet=bs*(4096+4+2*8*4); record=4096+64
    if stage=="DispatchRoCE":return int(hosts[rank,peer//16]),bs,packet,1
    if stage=="DispatchUDMA":return int(links[rank%16::16,peer].sum()),4*bs,4*align(packet),1
    if stage=="ReturnUDMA":return int(links[peer%16::16,rank].sum()),4*bs,4*bs*record,4
    live=int(links[peer,16*(rank//16):16*(rank//16+1)].sum())
    return live,live,align((bs+1)*4)+record*live,1


def direct_return_counts(ids):
    dst=physical_ids(ids)//P
    counts=np.zeros((64,64),dtype=np.int64)
    for host in range(4):
        ranks=np.arange(host*16,(host+1)*16)
        contributes=(dst[...,None]==ranks).any(2)  # [source,token,executing lane]
        n=contributes.sum(2); before=n.cumsum(1)-n
        positions=before[...,None]+contributes.cumsum(2)-contributes
        for src in range(64):
            gateway=host*16+src%16
            for lane in range(16):
                rows=positions[src,contributes[src,:,lane],lane]
                counts[ranks[lane],gateway]+=int(bool(len(rows)))+np.count_nonzero(np.diff(rows)!=1)
    return counts


def input_counts(ids,mode,schedule=0):
    """Independent route oracle: issuing rank, physical peer and actual data PUT/GET direction."""
    phy=physical_ids(ids);dst=phy//P;bs=ids.shape[1];out={}
    for host in range(4):
        group=dst//16==host
        live=group.any(2)
        early=((phy%P==0)&group).any(2) if mode>=3 else live
        masks=[early,live&~early] if mode>=3 else [early]
        for wave,mask in enumerate(masks):
            net="InputTailRoCE" if wave else "DispatchRoCE"
            local="InputTailUDMA" if wave else "DispatchUDMA"
            for source in range(64):
                g=16*host+source%16;n=int(mask[source].sum())
                if source!=g:
                    wire_rows=bs if mode==1 else n
                    out[net,source,g]=(n,wire_rows,wire_rows*4096,int(wire_rows>0),0,4)
                    out["InputMetaRoCE",source,g]=(bs,bs,bs*68,1,0,8) # receive credit + metadata commit
            for r in range(16*host,16*host+16):
                selected=(dst==r).any(2)&mask
                for lane in range(16):
                    peer=16*host+lane
                    if peer==r:continue
                    rows=runs=pre_rows=0
                    for source in range(lane,64,16):
                        tokens=np.flatnonzero(selected[source])
                        rows+=len(tokens)
                        if source//16==host:pre_rows=len(tokens)
                        if len(tokens):
                            # The local scatter writes original token positions. Consecutive
                            # selected tokens in the same phase also lie consecutively in compact source.
                            runs+=1+int(np.count_nonzero(np.diff(tokens)!=1))
                    out[local,r,peer]=(rows,rows,rows*4096,0,runs,32 if schedule&1 and not wave else 64)
                    if schedule&1:out["LocalTailGet" if wave else "LocalHeadGet",r,peer]=pre_rows*4096
                    out["InputMetaUDMA",r,peer]=(4*bs,4*bs,4*bs*68,4,0,32)
    return out


def early_dispatch_lead(rank, events, by_stage):
    """Time from the last outgoing post to the first local route build, on one device."""
    route_start = min((e["ts"] for e in events if e["args"]["stage"] == "BuildRoutes"), default=None)
    if route_start is None:
        raise ValueError(f"Missing BuildRoutes on rank {rank}")
    last_posts = []
    for host in range(4):
        peer = host * 16 + rank % 16
        if peer == rank:
            continue
        stages = ("InputCredit", "InputMetaRoCE", "DispatchRoCE", "InputTailRoCE")
        ordered = [by_stage.get((stage, peer)) for stage in stages]
        if any(e is None for e in ordered):
            raise ValueError(f"Missing early dispatch evidence: rank {rank} -> {peer}")
        for a, b in zip(ordered, ordered[1:]):
            if a["ts"] + a["dur"] > b["ts"] + 1e-8:
                raise ValueError(f"Out-of-order early dispatch: rank {rank} -> {peer}")
        last_posts.append(ordered[-1]["ts"] + ordered[-1]["dur"])
    lead = route_start - max(last_posts)
    if lead < -1e-8:
        raise ValueError(f"Early dispatch posted after route build began on rank {rank}")
    return lead


def rank_trace(rank,events,bs,links,hosts,direct=None,inputs=None,schedule=0):
    groups=defaultdict(list); by_stage={}
    cube=[]; net=[]; peer_wait=[]; barrier=[]; cube_tail=[]; early_net=[]; first_combine=[]; tail_combine=[]
    for e in events:
        a=e["args"]; stage=a["stage"]; engine=a["engine"]
        interval=(e["ts"],e["ts"]+e["dur"])
        groups[(e["name"],engine)].append(e)
        if stage in ("RoutedFC1","FC2","FC2Tail") and engine=="AIC":cube.append(interval)
        if stage=="FC2Tail" and engine=="AIC":cube_tail.append(interval)
        if stage=="ReturnUDMAFirst" and e["cat"]=="UDMA":early_net.append(interval)
        if stage=="CombineQuant":first_combine.append(interval)
        if stage=="CombineTail":tail_combine.append(interval)
        if e["cat"] in ("UDMA","RoCE"):net.append(interval)
        if e["cat"]=="等待对端":peer_wait.append(interval)
        if e["cat"]=="核间屏障":barrier.append(interval)
        if "peer_rank" in a:by_stage[(stage,a["peer_rank"])]=e
    stages=[]
    for (name,engine),rows in groups.items():
        slow=max(rows,key=lambda e:e["ts"]+e["dur"])
        ends=[e["ts"]+e["dur"] for e in rows]
        begin=min(e["ts"] for e in rows);end=max(ends)
        stages.append({"rank":rank,"阶段":name,"阶段ID":slow["args"]["stage"],"引擎":engine,"轨道数":len(rows),
            "首入us":begin,"末出us":end,"阶段跨度us":end-begin,
            "单核耗时P50us":float(np.median([e["dur"] for e in rows])),"单核耗时Maxus":max(e["dur"] for e in rows),
            "区间并集us":length((e["ts"],e["ts"]+e["dur"]) for e in rows),
            "最晚结束核组":slow["args"]["group"],"结束拖尾(max-p50)us":end-float(np.median(ends))})
    transfers=[]
    for (stage,peer),e in by_stage.items():
        if (stage not in GATEWAYS and stage not in INPUT_NET) or rank==peer:continue
        a=e["args"]; size=a["data_bytes"]; dur=e["dur"]
        early=by_stage.get(("ReturnUDMAFirst",peer)) if stage=="ReturnUDMA" else None
        early_bytes=early["args"]["data_bytes"] if early else 0
        early_us=early["dur"] if early else 0
        size+=early_bytes;dur+=early_us
        get_stage={"DispatchUDMA":"LocalHeadGet","InputTailUDMA":"LocalTailGet"}.get(stage)
        pre=by_stage.get((get_stage,peer))
        if schedule&1 and get_stage and pre is None:raise ValueError(f"Missing {get_stage} for {rank}->{peer}")
        if pre:size+=pre["args"]["data_bytes"];dur+=pre["dur"]
        if inputs is not None and (stage,rank,peer) in inputs:
            live,slots,predicted,requests,gets,flags=inputs[stage,rank,peer]
        else:
            live,slots,predicted,requests=link_load(stage,rank,peer,bs,links,hosts)
            gets=0;flags=32 if a["transport"]=="UDMA" else 4
        if direct is not None and stage=="ReturnUDMA":
            slots=live;predicted=live*4160;requests=int(direct[rank,peer])
        input_credit=stage=="InputMetaRoCE" or (schedule&8 and stage=="DispatchRoCE" and inputs is None)
        reuse=by_stage.get(("InputCredit" if input_credit else "ReturnCredit",peer)) if input_credit or stage=="ReturnRoCE" else None
        if input_credit and stage=="DispatchRoCE" and reuse:flags+=4
        if stage=="ReturnRoCE" and reuse:flags+=4
        wait=by_stage.get(("Wait"+stage,peer))
        if wait is None and not (stage=="DispatchUDMA" and schedule&1):
            raise ValueError(f"Missing wait for {stage}, rank {rank}, peer {peer}")
        drain=by_stage.get(("InputNetDrain",peer)) if stage=="InputTailRoCE" else None
        posted=bool(schedule&8 and (stage in ("DispatchRoCE","InputTailRoCE","InputMetaRoCE","InputMetaUDMA","ReturnUDMA","ReturnRoCE")
                                       or (stage=="DispatchUDMA" and inputs is None)))
        final=by_stage.get(("PutDrain"+a["transport"],peer)) if schedule&8 and stage in ("ReturnUDMA","ReturnRoCE") else None
        if schedule&8 and stage in ("ReturnUDMA","ReturnRoCE") and final is None:
            raise ValueError(f"Missing final {a['transport']} drain by issuing rank {rank}, peer {peer}")
        if final and (final["args"]["engine"],final["args"]["group"])!=(a["engine"],a["group"]):
            raise ValueError("Final drain changed physical queue owner")
        if posted and final and e["ts"]+e["dur"]>final["ts"]+1.e-8:
            raise ValueError("Out-of-order send retirement")
        transfers.append({"发送rank":rank,"对端rank":peer,"阶段":stage,"传输":a["transport"],"QP":a["qp"],
            "发起及quiet核组":a["group"],"AIV":a["engine"],"数据PUT数":requests,"数据GET数":gets,"数据请求B(设备)":size,
            "对端缓冲复用交接us":reuse["dur"] if reuse else 0,"前半UDMA字节":early_bytes,"前半UDMA时间us":early_us,"前半UDMA提交至quiet_us":None if early and schedule&(1|8) else early_us,
            "提交标志B(协议)":flags,"数据请求B(推导)":predicted,
            "有效行(路由)":live,"发送行槽(协议)":slots,
            "发送及quiet耗时us":None if posted else dur+(drain["dur"] if drain else 0),
            "提交区间us":dur if posted else None,"该队列整轮最终回收us":final["dur"] if final else None,"发送计时范围":
            ("仅提交；整轮回收另列" if posted else "仅提交" if schedule&1 and stage=="DispatchRoCE" else "提交与分离回收" if drain or (early and schedule&1) else "提交和本地完成"),
            "本机源预取GET字节":pre["args"]["data_bytes"] if pre else 0,"本机源预取推导B":inputs[get_stage,rank,peer] if pre else 0,"本机源预取提交us":pre["dur"] if pre else 0,
            "最终回收us":drain["dur"] if drain else 0,"等对端提交us":wait["dur"] if wait else 0,
            "请求字节/提交及quiet GB/s":None if posted or not dur or (schedule&1 and (stage in ("DispatchRoCE","InputTailRoCE") or early)) else size/(1000*dur)})
    # These intervals share this rank's time axis. Do not sum parallel core times.
    c,n=length(cube),length(net)
    overlap=max(0.,min(c,n,c+n-length(cube+net)))
    first=min(e["ts"] for e in events);last=max(e["ts"]+e["dur"] for e in events)
    def overlap_us(a,b):return max(0.,length(a)+length(b)-length(a+b))
    first_tiles=[e for e in events if e["args"]["stage"]=="FC1FirstTile"]
    first_issue=min((e["ts"] for e in first_tiles),default=None)
    act_samples=[(e["ts"],e["ts"]+e["dur"]) for e in events if e["args"]["stage"] in ("ActHeadBlock","ActTailBlock")]
    down_samples=[(e["ts"],e["ts"]+e["dur"]) for e in events if e["args"]["stage"] in ("DownHeadBlock","DownTailBlock")]
    pair_join=[(e["ts"],e["ts"]+e["dur"]) for e in events if e["args"]["stage"]=="ProjectionJoin"]
    prefetch=[(e["ts"],e["ts"]+e["dur"]) for e in events if e["args"]["stage"] in ("LocalHeadGet","LocalTailGet")]
    netwait=[(e["ts"],e["ts"]+e["dur"]) for e in events if e["args"]["stage"] in ("WaitDispatchRoCE","WaitInputTailRoCE")]
    late_posts=[(e["ts"],e["ts"]+e["dur"]) for e in events if e["args"]["stage"]=="InputTailRoCE" and e["cat"]=="RoCE"]
    head_gets=[(e["ts"],e["ts"]+e["dur"]) for e in events if e["args"]["stage"] in ("DispatchUDMA","LocalHeadGet") and e["cat"]=="UDMA"]
    # Compare the same issuing lane's actual token writes with its explicit drain,
    # rather than treating a posted descriptor or its outstanding lifetime as NIC busy time.
    owner_tokens=0;owner_sample_us=[]
    if schedule&8:
        for lane in range(4):
            if lane==rank//16:continue
            peer=16*lane+rank%16
            issue=by_stage.get(("InputCreditPost",peer));acq=by_stage.get(("InputCredit",peer))
            if issue is None or acq is None:raise ValueError("Missing input credit issue or acquire")
            packs=[x for x in events if x["args"]["stage"]=="PackAfterCredit" and
                (x["args"]["group"],x["args"]["engine"])==(issue["args"]["group"],issue["args"]["engine"])]
            if lane<bs and (len(packs)!=1 or not (issue["ts"]+issue["dur"]<=packs[0]["ts"]+1.e-8 and
                                                 packs[0]["ts"]+packs[0]["dur"]<=acq["ts"]+1.e-8)):
                raise ValueError("No same-owner packing between credit submit and peer acquire")
        for ev in events:
            a=ev["args"]
            if a["stage"]!="FoldBF16":continue
            lane=2*a["group"]+int(a["engine"]=="AIV1")
            if lane>=4 or lane==rank//16:continue
            peer=16*lane+rank%16
            post=by_stage["ReturnRoCE",peer];end=by_stage["PutDrainRoCE",peer]
            if a["tokens_done"] and not (post["ts"]+post["dur"]<=ev["ts"]+1.e-8 and
                                         ev["ts"]+ev["dur"]<=end["ts"]+1.e-8):
                raise ValueError("Send owner's Fold is outside post-to-drain interval")
            owner_tokens+=a["tokens_done"]
            owner_sample_us.extend(x["dur"] for x in events if x["args"]["stage"]=="FoldBF16" and
                (x["args"]["engine"],x["args"]["group"])==(a["engine"],a["group"]))
    return stages,transfers,{"三个RoCE发送核回收前完成Fold的token":owner_tokens if schedule&8 else None,
        "三个RoCE发送核回收前Fold样本合计us":sum(owner_sample_us) if schedule&8 else None,"本核组权重环交接并集us":length(pair_join),"后段RoCE提交与首段GET阶段交集us":overlap_us(late_posts,head_gets),
        "本机源GET提交与跨机到达等待交集us":overlap_us(prefetch,netwait),"SwiGLU与已放行FC2样本交集us":overlap_us(act_samples,down_samples),
        "跨机两段投递领先本卡建表us":early_dispatch_lead(rank,events,by_stage) if schedule&16 else None,
        "首个已就绪FC1块开始us":first_issue,
        "已就绪首块与通信交集us":overlap_us([(e["ts"],e["ts"]+e["dur"]) for e in first_tiles],net),
        "后半FC2与前半Combine交集us":overlap_us(cube_tail,first_combine),
        "前半UDMA与后半Combine交集us":overlap_us(early_net,tail_combine),"打点首入us":first,"打点末出us":last,"打点跨度us":last-first,
        "AIC投影区间us":c,"通信区间us":n,"投影通信重叠us":overlap,"未被投影覆盖通信us":n-overlap,
        "等对端并集us":length(peer_wait),"混合核屏障并集us":length(barrier)}


def write_case(folder,result):
    bs=result["bs"]
    ids=np.load(folder/"routes.npy",allow_pickle=False)
    if ids.shape!=(64,bs,8) or hashlib.sha256(np.ascontiguousarray(ids,dtype="<i4").tobytes()).hexdigest()!=result["routing"]["route_sha256"]:
        raise ValueError("Saved logical routes do not match the measured case")
    links,hosts=traffic_counts(ids)
    mode=result.get('input_mode',0)
    schedule=result.get('schedule',0)
    inputs=input_counts(ids,mode,schedule) if mode else None
    direct=direct_return_counts(ids) if result.get("direct_return") else None
    doc=json.loads((folder/"pipeline.json").read_text())
    meta=doc["otherData"]; grouped=defaultdict(list)
    for e in doc["traceEvents"]:
        if e["ph"]=="X":grouped[e["args"]["rank"]].append(e)
    details=sorted(result["ranks"],key=lambda p:p["rank"])
    us=np.asarray([p["us"] for p in details]); maxima=us.max(0)
    if us.shape!=(64,6) or not np.array_equal(maxima,result["max_rank_us"]):
        raise ValueError("Native samples disagree with acceptance")
    calls=[{"call":j+1,"retained":j>=3,"slowest_ranks":np.flatnonzero(us[:,j]==maxima[j]).tolist(),
            "max_us":float(maxima[j]),"p50_us":float(np.median(us[:,j])),
            "p95_us":float(np.percentile(us[:,j],95)),
            "release_skew_us":details[0]["clock"][j][1]/meta["cycles_per_us"]} for j in range(6)]
    wave=any(e["args"]["stage"]=="FC2Tail" for e in grouped[0])
    phys=physical_ids(ids)
    halves=([phys[:32],phys[32:]] if wave else [phys])
    slotloads=[np.bincount(x.ravel(),minlength=64*P).reshape(64,P) for x in halves]
    ranks=[]; stages=[]; transfers=[]
    for rank,p in enumerate(details):
        st,tr,t=rank_trace(rank,grouped[rank],bs,links,hosts,direct,inputs,schedule)
        expected=36+18*(int(mode>0)+int(mode>=3))
        if len(tr)!=expected:raise ValueError(f"EP64 rank {rank}: expected {expected} non-self gateway phases, got {len(tr)}")
        stages.extend(st); transfers.extend(tr)
        rows=p["slot_rows"]; mtiles=sum((x+255)//256 for x in rows)
        dm=sum(int(((b[rank]+255)//256).sum()) for b in slotloads)
        shards=sum(int((np.minimum((b[rank]%256+7)//8,limit)+(b[rank]//256)*limit).sum())
                   for b,limit in zip(slotloads,(32,16))) if schedule&2 else 0
        ranks.append({"rank":rank,"节点":rank//16,"卡":rank%16,
            **{f"正式调用{j+1}us":x for j,x in enumerate(p["us"])},
            "保留三次均值us":float(us[rank,3:].mean()),"实际专家行":sum(rows),
            "活跃物理槽":sum(x>0 for x in rows),"最热槽行数":max(rows),"副本行":rows[-1],
            "M块数(推导)":mtiles,"M块行填充率":sum(rows)/(256*mtiles) if mtiles else None,
            "FC1输出块数(推导)":12*mtiles,"FC2输出块数(推导)":16*dm,"FC1列就绪标志(推导)":12*mtiles if schedule&2 else 0,
            "非空激活分片标志(推导)":shards,
            "对时误差界us":meta["clocks"][rank]["error_bound_cycles"]/meta["cycles_per_us"],**t})
    write_table(folder/"ranks.csv",ranks)
    write_table(folder/"stages.csv",stages)
    write_table(folder/"links.csv",transfers)
    bulk=lambda transport:sum(row["数据请求B(设备)"] for row in transfers if row["传输"]==transport)
    byte_ok=all(x["数据请求B(设备)"]==x["数据请求B(推导)"] and x["本机源预取GET字节"]==x["本机源预取推导B"] for x in transfers)
    tail=max(ranks,key=lambda r:r["保留三次均值us"])
    hotspot=max((s for s in stages if s["rank"]==tail["rank"] and not s["阶段ID"].startswith("Wait")),
                key=lambda s:s["区间并集us"])
    waiting=max((x for x in transfers if x["发送rank"]==tail["rank"]),key=lambda x:x["等对端提交us"])
    summary={"BS":bs,"负载":result["load"],"明细目录":folder.name,"目标us":result["target_us"],"验收均值us":result["mean_us"],
        "超目标us(负值为余量)":result["mean_us"]-result["target_us"],
        "正式第4/5/6次最慢rank":" / ".join(",".join(map(str,c["slowest_ranks"])) for c in calls[3:]),
        "保留均值最慢rank":tail["rank"],"该卡实际专家行":tail["实际专家行"],
        "该正式慢卡最长非等待阶段":hotspot["阶段"]+"/"+hotspot["引擎"],"该阶段并集us":hotspot["区间并集us"],
        "该正式慢卡最长对端等待":f"{waiting['阶段']}→rank{waiting['对端rank']}","该等待us":waiting["等对端提交us"],
        "打点末出最晚rank":max(ranks,key=lambda r:r["打点末出us"])["rank"],
        "该正式慢卡打点通信us":tail["通信区间us"],"该正式慢卡打点重叠us":tail["投影通信重叠us"],
        "RoCE数据请求总MiB":bulk("RoCE")/2**20,"UDMA数据请求总MiB":bulk("UDMA")/2**20,
        "打点放行偏差us":meta["release_skew_us"],"请求字节吻合":byte_ok,
        "精度及路由有效":result["accuracy"] and result["routing_matches_device"] and result["trace_matches_plain"]
                       and (result["load"]!="p99" or not result["routing"]["outside_bounds"])}
    return calls,summary

def node_info(library):
    """One small provenance record per host, outside capture and profiling."""
    import os
    import platform
    import subprocess
    import sysconfig
    from pathlib import Path
    from importlib.metadata import version

    def values(path):
        if not path.is_file():return {}
        return dict(line.split("=",1) for line in path.read_text().splitlines() if "=" in line)
    root=Path(__file__).resolve().parents[3]
    def git(*args):
        proc=subprocess.run(["git","-C",str(root),*args],capture_output=True,text=True)
        return proc.stdout.strip() if proc.returncode==0 else None
    cann=Path(os.environ.get("ASCEND_HOME_PATH","/usr/local/Ascend/cann"))
    toolkit=values(cann/(platform.machine()+"-linux")/"ascend_toolkit_install.info")
    driver=values(Path("/usr/local/Ascend/driver/version.info"))
    sdk=os.environ.get("SHMEM_ROOT")
    pkg=Path(sysconfig.get_path("purelib"))/"deep_ep"
    meta=Path(sdk)/"deepep-sdk.json" if sdk else pkg/"_build_info.json"
    shmem=json.loads(meta.read_text()) if meta.is_file() else {}
    if not sdk:shmem=shmem.get("shmem",{})
    lib=(Path(sdk)/"lib" if sdk else pkg/".libs")/"libshmem.so"
    return dict(host=platform.node(),rank_start=int(os.environ.get("RANK",0)),
                git_commit=git("rev-parse","HEAD"),git_changes=git("status","--porcelain","--untracked-files=normal"),
                fusion_library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
                torch=version("torch"),torch_npu=version("torch-npu"),cann=toolkit.get("version"),
                cann_build=toolkit.get("innerversion"),driver=driver.get("Version"),
                shmem_revision=shmem.get("revision"),shmem_build=shmem.get("build"),
                shmem_library_sha256=hashlib.sha256(lib.read_bytes()).hexdigest() if lib.is_file() else None,
                environment={k:os.environ.get(k) for k in ("ASCEND_RT_VISIBLE_DEVICES","HCCL_NPU_SOCKET_PORT_RANGE",
                    "HCCL_HOST_SOCKET_PORT_RANGE","HCCL_OP_EXPANSION_MODE")})

def write_flow_ab(root):
    """Compare the same logical inputs and fail closed on missing evidence, not on a target miss."""
    profiles=("all","flow-net","flow-math","flow-full")
    rows=[];baseline={};fold_mode=None
    for mode,profile in enumerate(profiles):
        cases=json.loads((root/profile/"results.json").read_text())
        if not cases:raise ValueError(f"Empty flow profile {profile}")
        seen=set()
        for case in cases:
            key=(case["bs"],case["load"]);route=case["routing"]["route_sha256"]
            if fold_mode is None:fold_mode=case["schedule"]&8
            if key in seen or case["schedule"]!=(mode|fold_mode) or case["input_mode"]!=4 or not case["direct_return"]:
                raise ValueError(f"Inconsistent flow profile {profile}: {key}")
            seen.add(key)
            if "mean_us" not in case:continue  # an accuracy-only suite has no timings to compare
            if not (case["accuracy"] and case["routing_matches_device"] and case["trace_matches_plain"] and case["gateway_bytes_match"]):
                raise ValueError(f"Incomplete validation: {profile} {key}")
            t=case["mean_us"]
            if not mode:baseline[key]=(route,t)
            if key not in baseline or baseline[key][0]!=route:raise ValueError(f"Different routes: {profile} {key}")
            with (root/profile/f"bs{key[0]}-{key[1]}"/"ranks.csv").open(encoding="utf-8-sig") as f:ranks=list(csv.DictReader(f))
            if sorted(int(x["rank"]) for x in ranks)!=list(range(64)):raise ValueError("Missing EP64 ranks")
            gain=baseline[key][1]-t
            row={"BS":key[0],"负载":key[1],"调度":profile,"原生三次最大卡均值us":t,"相对all节省us":gain,
                 "相对all降幅%":100*gain/baseline[key][1],"目标达标":case["target_met"]}
            for metric in ("混合核屏障并集us","本核组权重环交接并集us","本机源GET提交与跨机到达等待交集us","SwiGLU与已放行FC2样本交集us"):
                row[metric+"(64卡中位)"]=float(np.median([float(x[metric]) for x in ranks]))
            rows.append(row)
        if baseline and seen!=set(baseline):raise ValueError(f"Different flow case set: {profile}")
    if rows:write_table(root/"flow-comparison.csv",rows)
