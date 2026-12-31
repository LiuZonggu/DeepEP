"""Export one instrumented G64 replay in the clock domain of rank 0."""
import json
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

# Gateway fields: dispatch/return, and the actual transport used by the owning AIV.
GATEWAYS = {"DispatchRoCE": ("Dispatch", False), "DispatchUDMA": ("Dispatch", True),
            "ReturnUDMA": ("Combine", True), "ReturnRoCE": ("Combine", False)}
INPUT_NET={"InputMetaRoCE":("输入元数据",False),"InputMetaUDMA":("输入元数据",True),
           "InputTailRoCE":("后段输入",False),"InputTailUDMA":("后段输入",True)}
RETURN_HEAD={"ReturnUDMAHead":("首段回传",True),"ReturnRoCEHead":("首段回传",False)}
WAVE_PUTS={"ReturnUDMAFirst":("首波源卡回传",True),"ReturnUDMATailFirst":("首波源卡尾段预投",True)}
SEGMENT_TRANSFERS={*WAVE_PUTS,"ReturnUDMAHead","ReturnUDMA","ReturnRoCEHead","ReturnRoCE"}
WAVE_STAGES={"ReturnUDMAFirst","FC2Tail","WaitFC2Tail","CombineTail"}
FLOW_SAMPLES={"ActHeadBlock","ActTailBlock","DownHeadBlock","DownTailBlock"}
LABELS = {"SendFoldPlan":"发送后建立本核 Fold 目录读取集合","PackAfterCredit":"投递信用后的本卡激活打包","ProjectionJoin":"本核组权重环交接","ActHeadBlock":"已就绪的 SwiGLU 分片（首例）",
          "ActTailBlock":"后波 SwiGLU 分片（首例）","DownHeadBlock":"已放行 FC2 输出块（首例）",
          "DownTailBlock":"已放行后波 FC2 输出块（首例）","InputStream":"输入生产核","FirstEarlySeal":"首个完整早段 M 块","FirstLateSeal":"首个完整后段 M 块",
          "FC1FirstTile":"FC1 首个已就绪的输出块","InputPlan":"输入分桶和紧凑打包","InputGrant":"发布并等待首段读授权","InputTailGrant":"发布并等待后段读授权","DirectDirectory":"有效回包目录与地址","FC2Tail":"后半批 FC2","WaitFC2Tail":"等待两波任务交接","CombineTail":"后半批卡内加权 + INT8 量化","Publish":"Dispatch 输入打包", "ReadMetadata":"读取路由元数据",
          "BuildRoutes":"路由计数 / 前缀和 / 建表", "GatherRows":"收集专家输入行", "RoutedFC1":"路由专家 FC1",
          "SwiGLUQuant":"SwiGLU + INT8 量化", "FC2":"FC2", "CombineQuant":"卡内加权 + INT8 量化",
          "ReturnDirectory":"回传目录", "PackReturn":"回传行打包", "FoldBF16":"按执行 rank 归并 → BF16",
          "WaitDispatch":"等待 Dispatch 就绪", "WaitFC1":"等待 FC1 完成",
          "WaitActivation":"等待激活完成", "WaitFC2":"等待 FC2 完成"}
COLORS = {"计算":"#126c87", "路由与搬运":"#778596", "RoCE":"#db7720", "UDMA":"#36966e",
          "核组内交接":"#887aa7","等待本地队列":"#a6874b","本卡复制":"#8d76ac", "等待对端":"#c35668", "核间屏障":"#bac3c9"}


def describe(stage, rank, lane, selective=False, schedule=0):
    group, sub = divmod(lane, 3)
    gate = stage.removeprefix("Wait")
    portals={**GATEWAYS,**INPUT_NET,**RETURN_HEAD,**WAVE_PUTS}
    if gate in portals:
        phase,local=portals[gate]
        v = group*2+sub-1
        if sub==0 or not 0<=v<(16 if local else 4):
            raise ValueError(f"{stage} on invalid lane {lane} at rank {rank}")
        peer = rank//16*16+v if local else v*16+rank%16
        transport = "本卡复制" if peer==rank else ("UDMA" if local else "RoCE")
        if stage!=gate and peer==rank:raise ValueError("Self copy cannot wait on a remote peer")
        op = "等对端提交" if stage!=gate else ("复制" if peer==rank else "发送及本地完成")
        if stage==gate and peer==rank and selective and stage in ("DispatchUDMA","InputTailUDMA","DispatchRoCE","InputTailRoCE") and schedule&1:
            op="复用本地缓冲"
        if selective and stage in ("DispatchUDMA","InputTailUDMA") and peer!=rank:op="按需 GET 及本地完成"
        issued_only=bool(schedule&8 and stage==gate and
            (stage in SEGMENT_TRANSFERS or stage in ("DispatchRoCE","InputTailRoCE","InputMetaRoCE","InputMetaUDMA") or
             (stage=="DispatchUDMA" and not selective)))
        if issued_only and peer!=rank:op="投递 payload/commit"
        if schedule&1 and stage in ("DispatchRoCE","InputTailRoCE","ReturnUDMAFirst") and peer!=rank:
            op="提交（完成确认延后）"
        if stage=="ReturnUDMATailFirst" and peer!=rank:op="仅投递数据"
        args = {"peer_rank":peer,"transport":transport}
        if schedule&64 and stage in SEGMENT_TRANSFERS:
            args["segment"]=int(stage in ("ReturnUDMA","ReturnRoCE","ReturnUDMATailFirst"))
        if peer!=rank:args["qp"]=0 if local else 1
        return f"{phase} · {transport} · {op}", "等待对端" if stage!=gate else transport, args
    if stage in ("LocalHeadGet","LocalTailGet"):
        v=group*2+sub-1
        if not sub or not 0<=v<16 or v==rank%16:raise ValueError("Invalid local-source GET lane")
        return ("首段" if stage=="LocalHeadGet" else "后段")+" · 本机源 GET 提交","UDMA",{
            "peer_rank":16*(rank//16)+v,"qp":0,"transport":"UDMA"}
    if stage in ("PutDrainUDMA","FoldWaitQuietUDMA","PutDrainRoCE","InputCreditPost"):
        local=stage in ("PutDrainUDMA","FoldWaitQuietUDMA");v=group*2+sub-1
        peer=rank//16*16+v if local else v*16+rank%16
        if not sub or not 0<=v<(16 if local else 4) or peer==rank:raise ValueError("Invalid send-owner lane")
        if stage=="InputCreditPost":return "投递下一代输入信用","RoCE",{"peer_rank":peer,"qp":1,"transport":"RoCE"}
        label="Fold 等回包时回收 QP0" if stage=="FoldWaitQuietUDMA" else "同一 owner 的最终队列回收"
        return label,"等待本地队列",{"peer_rank":peer,"qp":0 if local else 1,"transport":"UDMA" if local else "RoCE"}
    if stage=="InputNetDrain":
        host=group*2+sub-1
        if not sub or not 0<=host<4 or host==rank//16:raise ValueError("Invalid RoCE drain lane")
        return "输入 RoCE 队列最终回收","等待本地队列",{"peer_rank":16*host+rank%16,"qp":1,"transport":"RoCE"}
    if stage in ("InputCredit","ReturnCredit"):
        v=group*2+sub-1
        if sub==0 or not 0<=v<4:raise ValueError("Invalid credit lane")
        return ("等待对端允许复用输入缓冲" if stage=="InputCredit" else "等待对端允许复用输出缓冲"),"等待对端",{
            "peer_rank":v*16+rank%16,"transport":"RoCE","qp":1}
    if stage in ("GatewayHeadReady","GatewayTailReady"):
        v=group*2+sub-1
        if not sub or not 0<=v<4:raise ValueError("Invalid outgoing return gateway owner")
        return "网关等本段全部机内贡献","等待对端",{"source_rank":16*v+rank%16,"segment":int(stage=="GatewayTailReady")}
    if stage in ("FoldHeadWrites","FoldTailWrites"):
        return "本段首个至末个 BF16 写回","计算",{"segment":int(stage=="FoldTailWrites")}
    if stage.startswith(("FoldHost","FoldHeadHost")):
        h=int(stage[-1]);peer=16*h+rank%16
        return (f"Fold 等 host {h} 返回提交","等待对端",{
            "peer_host":h,"peer_rank":peer,"transport":"本卡复制" if peer==rank else "RoCE","qp":0 if peer==rank else 1,
            "segment":int(bool(schedule&64) and stage.startswith("FoldHost"))})
    if stage in ("FoldSplit","FoldFirstWrite","FoldLastWrite","FoldDrain"):
        label={"FoldSplit":"Fold 已齐/挂起分片","FoldFirstWrite":"Fold 首个就绪 token 写回",
               "FoldLastWrite":"Fold 最后 token 写回","FoldDrain":"Fold 后最终 drain/quiet"}[stage]
        return label,("等待本地队列" if stage=="FoldDrain" else "计算"),{}
    name=LABELS[stage]
    if stage in ("RoutedFC1","FC2","FC2Tail"):
        return name+(" · Cube" if sub==0 else " · W4 解码 / 供数"),"计算",{}
    if stage=="ProjectionJoin":return name,"核组内交接",{}
    if stage.startswith("Wait"):return name,"核间屏障",{}
    if stage in FLOW_SAMPLES:return name,"计算",{}
    return name,("计算" if stage in ("SwiGLUQuant","CombineQuant","CombineTail","FoldBF16") else "路由与搬运"),{}


def write_trace(folder, names, stamps, clocks, *, bs, load, cycles_per_us, reference, release_skew, schedule=0):
    # stamps=[rank, lane, stage, begin/end/data bytes], clocks=[rank, offset/error/entered/released/matches_plain].
    n=len(clocks)
    if stamps.shape!=(n,84,len(names),3) or clocks.shape!=(n,5) or cycles_per_us<=0:
        raise ValueError("Invalid G64 trace geometry or device frequency")
    valid=stamps[...,0]!=0
    if np.any(valid!=(stamps[...,1]!=0)) or np.any(stamps[...,1]<stamps[...,0]):
        raise ValueError("Incomplete or reversed device timestamp pair")
    streaming="InputStream" in names and valid[:,:,names.index("InputStream")].any()
    for stage in ("RoutedFC1","FC2"):
        coverage=valid[:,:,names.index(stage)]
        if streaming and stage=="RoutedFC1":coverage=coverage[:,24:] # eight communication pairs
        if not coverage.all():raise ValueError(f"Missing {stage} on a compute core")
    wave=any(s in names and valid[:,:,names.index(s)].any() for s in WAVE_STAGES)
    direct="DirectDirectory" in names and valid[:,:,names.index("DirectDirectory")].any()
    skip=(set() if wave else WAVE_STAGES) | ({"PackReturn","ReturnDirectory"} if direct else {"DirectDirectory"})
    def present(s):return s in names and valid[:,:,names.index(s)].any()
    # Either position may have zero hits on a rank. Per-QP coverage and
    # causality for both positions are checked from this replay in write_case.
    skip.add("FoldWaitQuietUDMA")
    if schedule&256:
        if "FoldWaitQuietUDMA" not in names or not schedule&64:raise ValueError("Missing segmented Fold quiet trace ABI")
        skip.add("PutDrainUDMA")
    elif present("FoldWaitQuietUDMA"):
        raise ValueError("Unexpected Fold-wait quiet in the control schedule")
    tail_prepost="ReturnUDMATailFirst"
    if schedule&128:
        lanes=[3*(v//2)+1+v%2 for v in range(16)]
        if not (schedule&64 and present("FC2Tail") and present("ReturnUDMAFirst") and tail_prepost in names):
            raise ValueError("Early tail PUT requires a traced FC2 wave and two return segments")
        coverage=valid[:,:,names.index(tail_prepost)]
        if not coverage[:,lanes].all() or int(coverage.sum())!=n*16:
            raise ValueError("Early tail PUT has incorrect QP0 owner coverage")
        for stage in ("ReturnUDMAFirst","ReturnUDMAHead"):
            if stage not in names or not valid[:,lanes,names.index(stage)].all():
                raise ValueError(f"Missing adjacent QP0 stage: {stage}")
        scan=stamps[:,lanes,names.index(tail_prepost)]
        if (scan[:,:,0]<stamps[:,lanes,names.index("ReturnUDMAFirst"),1]).any() or (
            scan[:,:,1]>stamps[:,lanes,names.index("ReturnUDMAHead"),0]).any():
            raise ValueError("Early tail PUT is outside its issuing lane's first-wave interval")
        for rank in range(n):
            if scan[rank,rank%16,2]!=0:raise ValueError("Self gateway issued an early tail transfer")
    else:
        if present(tail_prepost):raise ValueError("Unexpected early tail PUT on the control schedule")
        skip.add(tail_prepost)
    selective=present("InputMetaRoCE")
    if not selective:skip.update(("InputMetaRoCE","WaitInputMetaRoCE","InputMetaUDMA","WaitInputMetaUDMA","InputGrant","InputPlan"))
    if not present("InputTailRoCE"):skip.update(("InputTailRoCE","WaitInputTailRoCE","InputTailUDMA","WaitInputTailUDMA","InputTailGrant"))
    if not selective and not schedule&8:skip.add("InputCredit")
    if not (direct or selective) or schedule&(1|8):skip.add("ReturnCredit")
    if schedule&1:skip.add("WaitDispatchUDMA")
    else:skip.update(("InputNetDrain","LocalHeadGet","LocalTailGet"))
    if schedule&8:skip.add("InputNetDrain")
    else:skip.update(("PutDrainUDMA","PutDrainRoCE","PackAfterCredit","InputCreditPost"))
    if not schedule&8:skip.add("SendFoldPlan")
    skip.update(("FoldHost0","FoldHost1","FoldHost2","FoldHost3","FoldSplit","FoldFirstWrite","FoldLastWrite","FoldDrain"))
    skip.update(f"FoldHeadHost{h}" for h in range(4))
    if schedule&64:
        skip.add("WaitReturnUDMA")  # The four RoCE owners each acquire all incoming QP0 commits.
        for stage,owners in (("ReturnUDMAHead",16),("ReturnUDMA",16),("GatewayHeadReady",4),
                             ("GatewayTailReady",4),("ReturnRoCEHead",4),("ReturnRoCE",4)):
            lanes=[3*(v//2)+1+v%2 for v in range(owners)]
            if stage not in names or not valid[:,lanes,names.index(stage)].all():
                raise ValueError(f"Missing segment owner: {stage}")
        for segment,stage in enumerate(("FoldHeadWrites","FoldTailWrites")):
            cut=(bs+1)//2
            counts=np.bincount(np.arange(0,cut) % 56 if segment==0 else np.arange(cut,bs) % 56,minlength=56)
            lanes=[3*(v//2)+1+v%2 for v in range(56)]
            if np.any(stamps[:,lanes,names.index(stage),2]!=counts):
                raise ValueError(f"Fold segment coverage disagrees with BS: {stage}")
    else:skip.update((*RETURN_HEAD,"GatewayHeadReady","GatewayTailReady","FoldHeadWrites","FoldTailWrites"))
    skip.update(FLOW_SAMPLES) # optional samples on the first nonempty shard per lane/pass
    if schedule&2:skip.update(("WaitFC1","WaitActivation","SwiGLUQuant"))
    else:skip.add("ProjectionJoin")
    # Empty experts / empty early or late subsets need not publish a tile.
    skip.update(("FirstEarlySeal","FirstLateSeal","FC1FirstTile"))
    skip.add("GatherRows" if streaming else "InputStream")
    if schedule&8 and not schedule&4:
        # Only AIVs fold: rank-local token v, v+56, ... must all be accounted exactly once.
        token_counts=stamps[:,:,names.index("FoldBF16"),2]>>16
        for lane in range(84):
            group,sub=divmod(lane,3);v=2*group+sub-1
            expected=(bs+55-v)//56 if sub else 0
            if np.any(token_counts[:,lane]!=expected):raise ValueError("Sending-lane Fold ownership disagrees with BS")
    required=[i for i,s in enumerate(names) if s not in skip]
    if not valid[:,:,required].any(axis=1).all():raise ValueError("Missing device stage on a rank")
    events=[]; spans=[]
    def meta(key,pid,tid,**args):
        events.append(dict(ph="M",name=key,pid=pid,tid=tid,args=args))
    for rank,(offset,bound,entered,released,match) in enumerate(clocks.tolist()):
        pid=rank+1; host,device=divmod(rank,16)
        if bound<0 or not entered+offset<reference<=released+offset:
            raise ValueError(f"Invalid clock calibration or missed release on rank {rank}")
        meta("process_name",pid,0,name=f"Host {host} / NPU {device:02d} / Rank {rank:02d}")
        for lane in range(84):
            group,sub=divmod(lane,3); tid=lane+1; kind=("AIC","AIV0","AIV1")[sub]
            meta("thread_name",pid,tid,name=f"{group:02d} · {kind}")
            meta("thread_sort_index",pid,tid,sort_index=lane)
            for i in np.flatnonzero(valid[rank,lane]):
                start,end,data_bytes=map(int,stamps[rank,lane,i]); stage=names[i]
                label,category,extra=describe(stage,rank,lane,selective,schedule)
                if schedule&64 and stage in SEGMENT_TRANSFERS:
                    extra["data_puts"]=data_bytes>>32
                    data_bytes&=0xffffffff
                if stage in GATEWAYS or stage in INPUT_NET or stage in RETURN_HEAD or stage in WAVE_PUTS or stage in ("LocalHeadGet","LocalTailGet"):
                    if data_bytes<0 or (not (direct or selective) and data_bytes==0):raise ValueError(f"Missing gateway byte count: rank {rank}, lane {lane}, {stage}")
                    extra["data_bytes"]=data_bytes  # sum of actual transfer descriptors; excludes commit
                if stage=="FoldBF16" and schedule&8:extra["tokens_done"]=data_bytes>>16
                if stage.startswith(("FoldHost","FoldHeadHost")) or stage in ("GatewayHeadReady","GatewayTailReady"):
                    extra["epoch"]=int(data_bytes)
                if stage in ("FoldHeadWrites","FoldTailWrites"):extra["tokens_done"]=data_bytes
                if stage=="FoldWaitQuietUDMA":
                    extra.update(missing_port_mask=data_bytes>>16,pending_token_mask=data_bytes&65535)
                if stage=="FoldSplit":
                    extra["early_tokens"]=int(data_bytes)>>16
                    extra["total_tokens"]=int(data_bytes)&65535
                events.append(dict(ph="X",pid=pid,tid=tid,name=label,cat=category,
                    ts=(start+offset-reference)/cycles_per_us,dur=(end-start)/cycles_per_us,
                    args=dict(stage=stage,rank=rank,group=group,engine=kind,
                              start_cycle=str(start),end_cycle=str(end),**extra)))
        lo=int(stamps[rank,:,:,0][valid[rank]].min()); hi=int(stamps[rank,:,:,1].max())
        spans.append(hi-lo)
    slow=int(np.argmax(spans))
    info=dict(ep=n,bs=bs,load=load,schedule=schedule,unit="us",cycles_per_us=cycles_per_us,reference_cycle=str(reference),
              release_skew_us=release_skew/cycles_per_us,overview_rank=slow,
              clocks=[dict(rank=r,offset_cycles=o,error_bound_cycles=b,entered_cycle=str(a),
                           released_cycle=str(z),matches_plain=bool(m)) for r,(o,b,a,z,m) in enumerate(clocks.tolist())])
    folder=Path(folder);folder.mkdir(exist_ok=True,parents=True)
    with (folder/"pipeline.json").open("w",encoding="utf-8") as f:
        json.dump(dict(traceEvents=events,displayTimeUnit="ns",otherData=info),f,ensure_ascii=False,separators=(",",":"))
    _overview(folder/"pipeline.svg",info,[e for e in events if e['ph']=='X' and e['pid']==slow+1])
    fold_rows=[]
    split_rows=[]
    for rank,(offset,bound,entered,released,match) in enumerate(clocks.tolist()):
        for lane in range(84):
            group,sub=divmod(lane,3);v=2*group+sub-1
            if sub==0:continue
            for port in range(8 if schedule&64 else 4):
                h=port%4
                stage=f"FoldHeadHost{h}" if schedule&64 and port<4 else f"FoldHost{h}"
                if stage not in names:continue
                i=names.index(stage)
                if not valid[rank,lane,i]:continue
                start,end,data=map(int,stamps[rank,lane,i])
                fold_rows.append(dict(rank=rank,aiv=v,peer_host=h,peer_rank=16*h+rank%16,segment=port//4,
                    epoch=data,poll_start_us=round((start+offset-reference)/cycles_per_us,3),
                    observed_us=round((end+offset-reference)/cycles_per_us,3),
                    wait_us=round((end-start)/cycles_per_us,3)))
            if "FoldSplit" in names:
                i=names.index("FoldSplit")
                if valid[rank,lane,i]:
                    start,end,data=map(int,stamps[rank,lane,i])
                    early=data>>16;total=data&65535
                    split_rows.append(dict(rank=rank,aiv=v,early_tokens=early,total_tokens=total,
                        early_rows=early,suspended_rows=total-early,
                        start_us=round((start+offset-reference)/cycles_per_us,3),
                        end_us=round((end+offset-reference)/cycles_per_us,3)))
    if fold_rows:
        import csv
        with (folder/"fold_observations.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(fold_rows[0].keys()));w.writeheader();w.writerows(fold_rows)
    if split_rows:
        import csv
        with (folder/"fold_split.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(split_rows[0].keys()));w.writeheader();w.writerows(split_rows)
    return slow


def _overview(path, info, events):
    lo=min(e['ts'] for e in events); hi=max(e['ts']+e['dur'] for e in events)
    left=95; width=1230; factor=width/max(hi-lo,1.e-6)
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1360" height="1440" viewBox="0 0 1360 1440">',
         '<rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" fill="#243342">',
         f'<text x="20" y="29" font-size="19">EP{info["ep"]} · BS{info["bs"]} · {info["load"]} · Rank {info["overview_rank"]} 核内流水</text>',
         '<text x="20" y="53" font-size="12">显示打点跨度最长的 rank；横轴是相对 rank 0 放行时刻的 µs。悬停查看阶段、对端和时长。</text>']
    for j,(label,color) in enumerate(COLORS.items()):
        x=20+int(1300*j/len(COLORS))
        svg += [f'<rect x="{x}" y="67" width="14" height="10" fill="{color}"/>',
                f'<text x="{x+19}" y="77" font-size="12">{label}</text>']
    for j in range(9):
        x=left+width*j/8
        svg += [f'<path d="M{x} 105 V1410" stroke="#e4eaee"/>',
                f'<text x="{x}" y="99" font-size="12" text-anchor="middle">{lo+(hi-lo)*j/8:.2f}</text>']
    for lane in range(84):
        group,sub=divmod(lane,3);kind=("AIC","AIV0","AIV1")[sub]
        svg.append(f'<text x="14" y="{117+lane*15.4:.1f}" font-size="11">{group:02d} / {kind}</text>')
    for e in events:
        lane=e['tid']-1;args=e['args'];peer=f' · 对端 {args["peer_rank"]}' if "peer_rank" in args else ""
        title=escape(f'{e["name"]}{peer}：{e["ts"]:.3f}–{e["ts"]+e["dur"]:.3f} µs（{e["dur"]:.3f} µs）')
        svg.append(f'<rect x="{left+(e["ts"]-lo)*factor:.3f}" y="{107+lane*15.4:.1f}" '
                   f'width="{max(.15,e["dur"]*factor):.3f}" height="10" fill="{COLORS[e["cat"]]}"><title>{title}</title></rect>')
    path.write_text("\n".join(svg+['</g></svg>']),encoding="utf-8")
