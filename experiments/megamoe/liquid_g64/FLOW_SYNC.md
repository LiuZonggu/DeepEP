# BS448：提前分发与 FC1 → 激活 → FC2 块级交接

比较基线为 Pack42 全开 `all`（原 `78b9bd1` 的调度）。旧四机 BS448 采样来自 `fd8af91`，未运行这个新调度；旧图只能用于选优化点。当时首次 FC1 距同步放行为 939.1 / 935.9 µs，AIC 投影与非自拷通信中位交集约为零。WaitActivation 中位 218.0 / 208.4 µs，与 SwiGLUQuant 的 217.7 / 208.1 µs 基本重合，两者不能相加，也不能把等待视为可全部省下的成本。

| 项目 | 原全开调度 | 流水候选 |
|---|---|---|
| 跨机首段 → 后段 | 每段提交、quiet、等来包、机内拉取和封口后再进下一段 | 同一 RoCE QP 顺序提交两段及两个独立 epoch，源缓冲保持不变；在输入流水末尾一次 quiet。到达某段的同 QP 标志后才能读取该段。 |
| 同机来源 GET | 等本机四个源主机区都就绪，再按 peer 拉整个波次 | 本机来源已有 MetaLocal 提交证据，先 GET；外机来源仍须等网关 Offer。所有 GET 在本地 quiet 后才准消费。 |
| 允许算 / 允许复用 | 每段都提交 ACK 并阻塞等待对端 | 不同 BS 共用按 capacity 分开的输入、回包和 Fold 区域，实际只发送本次 BS 的目录和行。两段数据地址不重叠，整个窗口在两段结束前不可改写。首段 GET 完成就能算；最后才发 ACK 并等双方读完。提前进入本轮的 InputCredit 已证明同一外机 peer 上一轮 Fold 结束，不再于回包前重复交换 ReturnCredit。 |
| 双波回传与目录 | 前两个 UDMA 段单独 quiet；回包目录在 FC1 之前建 | 同一 owner、同一 SQ、两半源不可改写、最终 SO 提交后统一 quiet；回包目录改由 FC2 供数结束的 AIV 建，在已有 WaitFC2 屏障前发布。 |
| FC1 / SwiGLU / FC2 | 全卡等 FC1，全部 AIV 做激活，再全卡等激活 | FC1 只有在 FIX 写出完成才发布该 M 块的对应 N 列。FC2 对应的 AIV 等齐所需的全部 12 列，用原公式只激活负责的行；AIC 等本块非空分片就绪即可算 FC2。20 个 FC1 核组和全部 FC2 核组可分别进度。 |
| 工作区和环形缓冲 | 两层点积各按自己的 N 作行距，依赖全卡屏障才能复用 | FC1 与 FC2 点积使用同一 H 行距，不另分配完整的点积张量。每个核组先等两条本地 AIV 权重环的上一代 credit 都收回，再初始化下一投影。跨源切片的 FC2 块按交集等一或两个 FC1 块；不同执行 rank 的量化和 fold 顺序不变。 |

**净减少什么。** 对四机全开、BS448/512，源码路径上少 3 次全 AIV rendezvous（输入元数据前、TX 打包后、回传 RoCE 前）、2 次全 AIC+AIV rendezvous（FC1 和激活结束）。本地设备内存可见性、GET quiet、最终回包提交和跨轮复用保护保留。每卡少 15 个 32 B 的机内 ACK 和 3 个 4 B 的跨机信用，共 492 B；主要针对交接而不是字节。执行路径合计少 45 次显式 QP quiet（其中早段 UDMA 15 次仅在两波回传启用时才有）。数据 PUT/GET 总量和 TopK 语义均不变。

**新增成本也要计入。** 十组路由合计 1,058,816 个实际专家行、2,215 个跨块边界。用单写者标志让消费者只等真实依赖：每个完整 FC1 M 块有 12 个列标志，FC2 每个非空激活分片一个标志。每个 VF 可同时做 8 行，小块最多开 ceil(M/8) 个分片。现场 BS448 的两份路由全组各 229,376 行：均衡 / P99 的 FC1 块数 1,344 / 1,407；FC2 的跨 FC1 边界块 640 / 422；FC1 标志发布 16,128 / 16,884，激活分片发布 24,910 / 23,595。这些是路径和路由计数，不是 PMU 指令数或时间。两种路由每卡可先拉取本机源约 3.251 / 2.653 MiB，占有效机内激活约 24.8% / 25.0%。

四台同时执行（先检查 16 张卡均空闲，设置相同 MASTER_ADDR、MASTER_PORT、RUN_ID 和各自的 NODE_RANK）：

```bash
D=/root/workspace/DeepEP-roce-support/experiments/megamoe/liquid_g64
bash "$D/run_pack42_ab.sh" flow-suite "/root/workspace/megamoe-runs/$RUN_ID" --bs 448 --loads balanced p99
```

节点 0 在根目录写出 flow-comparison.csv，列出正式耗时、相对 all 的节省/回退及同轴交集；仅精度模式不写性能比较。四组按 `all` → `flow-net` → `flow-math` → `flow-full`，权重布局、量化、输入路由、双波开关完全相同。对比正式后三次最大 rank 时延；变更只在实验档开启。分开关注：本机源 GET 提交是否与 RoCE 等待重叠；首个已封口 FC1 块、首个实际激活分片和已放行的 FC2 块；P99 热 rank 是否因 flag 轮询变慢。样本交集只取打点的首个非空片段，不推算硬件利用率。延后 quiet 的条目按提交或分离回收标注，没有从提交时长反推带宽。A/B 中 BF16、专家计数、路由、打点核和非打点核及流量一致均为硬性约束，目标时延未达仍保留原始值。

无硬件时，可用 `python3.11 audit_flow_routes.py --routes <现场 node0> --out <输出.csv>` 复核 5 个 BS × 2 路由的行覆盖，或用 `bash verify_pack42_sim.sh <新目录> --flow` 对比多核模型的真实串行/流水权重解码、两次点积、激活和 FP32 scale。模型测试采用缩小的 FC1 K / FC2 N、非空/空专家和不整齐的源切点，使用生产的设备函数；不含跨机网络，不能替代 EP64 验收。

**2026-12-30 验证。** T101 的 dav_3510 模型上，3 个 AIC 核组、9 行（含空专家和非对齐源切点）的串行与流水对照：13,824 个 INT8 激活、9 个 FP32 scale 和 4,608 个非零 FC2 INT32 点积均逐位相同。各核各波首个非空样本的 SwiGLU 与已放行 FC2 块交集为 881 个模型周期；与其余 AIC 的 FC1 阶段样本交集为 0。该小夹具不能验证四机网络性能。单核组的局部信用交接另测，也逐位相同。15 项 CPU 测试通过，串行及双波共享库都构建成功；旧版真实四机两份 BS448 trace 共 4,608 条链路的字节重新核对无差异。EP16 空闲窗口在启动前被另一作业占用，没有提交物理作业。新 EP64 端到端时延待验收。

## 四机提前投递跨机激活（flow-early-dispatch）

`flow-full` 在本卡收到 64 个源的元数据、完成专家分桶和输入计划后，才提交本卡给三个外机网关的两段 INT8 激活。发端只需要本地已改派的 TopK、INT8 输入和本轮对端信用。历史 `78b9bd1` 四机 BS448 的密集配置中，均衡/P99 两种路由的正式耗时分别为 3358.774/3532.974 µs。均衡 trace 中各卡首个 FC1 时刻的中位数为放行后 941.181 µs。

`flow-early-dispatch` 把发端工作放到已有的两个元数据交换阶段：跨机交换时，空闲的 AIV 16–19 只读本卡物理 TopK，给四个目的主机建首段/尾段目录；机内交换时，AIV 16–55 按目录打包。第二次已有的核间同步发布 TX 后，三个跨机 QP owner 各自在原 QP1 提交首段、首段 epoch、尾段、尾段 epoch，随后开始本卡专家建表。目的缓冲的前 `BS × 4096` 字节容纳压紧数据，其后是 scale、ID、概率；每段即使为空也提交 epoch。机内 GET 继续等对应分段到达、网关授权和本地 quiet。发端源缓冲仍在既有队列回收和跨轮信用下复用。[DeepGEMM low-latency Dispatch](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/mega_moe.hpp#L851-L928) · [case4 同号网关的发布与接收](https://github.com/yunxing520/DeepEP/blob/e0939aa363526ae50bdf5ac125bcfd66a49b0327/experiments/megamoe/csrc/kernels/mega_moe_ep64/transport.hpp#L84-L160)

按验收的固定种子路由去重，BS4 均衡有 58/192 条有向跨机链路整包为空。BS448 均衡首段/尾段为 11,816/9,706 行，P99 为 9,090/67,133 行，对应四机合计 88,154,112/312,209,408 B 跨机 INT8 激活。两项均为按路由推导的应用层数据量，不含元数据和 epoch。

四机按 README 设置 `NODE_RANK`、`MASTER_ADDR`、`MASTER_PORT` 和新 `RUN_ID` 后，同时执行：

```bash
G64_DEFER_SEND=1 bash /root/workspace/DeepEP-roce-support/experiments/megamoe/liquid_g64/run_pack42_ab.sh \
  flow-early-dispatch "/root/workspace/megamoe-runs/${RUN_ID:?}" --bs 4 10 60 448 512 --loads balanced p99
```

同提交的单变量对照为 `flow-full`。正式判定看每组 `results.json` 的 `target_met` 和 `passed`。独立 trace 的 `ranks.csv` 新列“跨机两段投递领先本卡建表us”取本卡首个 BuildRoutes 开始时间，减去三个外机对端中最后一次尾段投递的结束时间，并逐对端校验信用、元数据、首段、尾段顺序。它度量投递顺序；实际端到端收益由未打点的四机调用给出。可用 `bash verify_pack42_sim.sh <新的绝对目录> --early-dispatch` 在指令模型逐字节复核五档 BS 的压紧发送区、空槽、尾部保护区和四个主机的分段计数。


### 四机回包 acd2ef8：优先复核 BS4 精度

现场 4×16、CANN 9.2.T103、schedule=27、Plan capacity=512。四台融合库 SHA-256 一致。BS4/10/60 × 均衡/P99 六组的 64 卡逐槽计数与请求字节均吻合，每组 64 卡的普通/打点 BF16 均不一致。BS4 均衡已有 1,047,659 / 1,048,576 个 BF16 与 Golden 不同。BS448 均衡在第一次普通 forward 的同步报 507015；现场同一 ELF 的 AIV PC 命中 InputGateway::metadata 内的等待/同步（亦有打包循环），AIC PC 是进入 FC1 前的混合核同步。BS448 和 BS512 均没有完整性能样本。

单独复核最小失败用例时，保留同一 SDK、负载、权重、调度和原申请容量。四台各自设置 NODE_RANK，使用相同 MASTER_ADDR、MASTER_PORT、RUN_ID，同时启动：

```bash
G64_DEFER_SEND=1 bash /root/workspace/DeepEP-roce-support/experiments/megamoe/liquid_g64/run_pack42_ab.sh \
  flow-early-dispatch "/root/workspace/megamoe-runs/${RUN_ID:?}" \
  --bs 4 --loads balanced --capacity 512 --accuracy-only --stage-check
```

沿用正式流程的 A5 对时校准，以保留首个 case 的通信队列初始使用方式。从普通图回放完成后的现有缓冲读出路由、概率、命中位置、逆映射、Dispatch INT8/scale、SwiGLUQuant INT8/scale、FC2 INT32，以及源卡收到的每个主机的目录、执行 rank 的 INT8 行/scale 和最终 BF16。FP32 scale 逐位对照。FC2 额外用实际 SwiGLU INT8 输入计算独立的 CPU 整数点积，可区分上游误差传播。FC1 点积与 FC2 复用同一缓冲，因此该诊断首次在 SwiGLU 输出发现差异时，候选范围包括 FC1、解码与激活。每个 rank 的 results.json → ranks[].stage_check 保存各项的元素数、差异数及首个不匹配的位置和值；根级 first_failed_by_rank_count 汇总最早可见差异。精度诊断失败返回非零且已写出结果。本方式额外的读取、CPU 参考和通信都在核外，结果没有计时用途。

### BS4：SwiGLUQuant 发布完成前等待向量管线

四机 `d6c36ce` 的 BS4 均衡、capacity=512 回包中，64 卡 Dispatch INT8 共 8,388,608 个元素、2,048 个 scale、路由和逆映射均逐项正确。64 卡首个失配项均为 SwiGLU INT8（2,394,515 / 3,145,728）；用实际 INT8 激活在 CPU 重算 FC2，仍有 7,443,461 / 8,388,608 个 INT32 不同。该回包只测精度。

在单张 Ascend950PR 上按现场 rank 0 重放 32 条专家行，FC1 使用 20 个计算核组、FC2 使用 28 个，权重使用 G64 K128 帧和分离解码，沿用原先的共享 INT32 工作区。原普通核的标量发布者在发出激活 VF 后就能置完成位，FC2 可能在向量管线读完 FC1、写完 INT8 之前消费激活并覆盖 FC1。将两层点积写到不同地址的诊断恢复了激活精度，FC2 对实际输入仍有错误。只在 FC1 结束处增加全核同步也未消除错误。

修复在每个非空激活分片的本 AIV 上执行 `SetFlag<V_S>` / `WaitFlag<V_S>`，随后发布已有完成位。它覆盖普通核和打点核、FC2 首波与尾波。同一进程、同一缓冲、同一完整输入的普通核对照如下；点积用独立 CPU INT32 检查：

| rank 0 的 BS4 检查项 | 原版不同数 | 修复后不同数 | 元素数 |
|---|---:|---:|---:|
| FC1 INT32（单独截在 FC1 结束） | 0 | 0 | 98,304 |
| SwiGLU INT8 | 43,415 | 0 | 49,152 |
| SwiGLU FP32 scale | 32 | 0 | 32 |
| FC2 INT32（Golden 输入） | 131,072 | 0 | 131,072 |
| FC2 INT32（实际输入） | 117,248 | 0 | 131,072 |

物理单卡复跑：在常规 CANN/SHMEM 动态库环境中，设置 `D=/root/workspace/DeepEP-roce-support/experiments/megamoe/liquid_g64`、`OUT` 为新的绝对路径，`DEVICE` 为当前空闲卡号。执行：

```bash
bash "$D/build.sh" "$OUT/build" --activation-replay
OMP_NUM_THREADS=4 python3.11 "$D/replay_activation.py" --library "$OUT/build/libliquid_g64.so" \
  --device "${DEVICE:?}" --out "$OUT/check"
```

单卡回放从已经分桶的输入开始。

**四机复核（2026-12-30 18:00，BS4 均衡）。** 原提交 `d6c36ce` 和修复提交 `f2187c4` 使用同一份逻辑路由（SHA-256：`30edef7ce15489256913eed8316e05dc752aad354344f9a6c1507b3c46c9c2e2`）、CANN 9.2.T103、schedule=27 和 capacity=512。四机实际构建的融合库散列一致。逐卡重算 64 个 rank 的 11 槽行数，与独立路由统计完全一致；2,048 条专家行中有 4 条在冗余槽执行。64 卡全部分段检查通过，最终 BF16 最大绝对误差为 0。

| 四机检查项 | 原版差异数 | 修复后差异数 | 核对元素数 |
|---|---:|---:|---:|
| SwiGLU INT8 | 2,394,515 | 0 | 3,145,728 |
| SwiGLU FP32 scale | 1,578 | 0 | 2,048 |
| FC2 INT32（按实际激活独立重算） | 7,443,461 | 0 | 8,388,608 |
| 四主机回包 INT8 | 8,229,518 | 0 | 8,388,608 |
| 最终 BF16 | 1,047,637 | 0 | 1,048,576 |

回包 `ep64_stage-check_20261230_180032.tar.gz` 的 SHA-256 为 `bba74b350edfd74cb5a239e5b6e229db57a44c018efb1c0618d4acc66eccf9cd`。本批采用 `--accuracy-only --stage-check`，正式时延样本为 0，70 µs 目标待测。此前 BS448 的元数据交换停止仍待独立验证。

### 四机正式采集：2026-12-30 18:22，BS4～60

提交 `69a1fae1271e41c60653c1c3ef0c40045f678071`。四节点构建库相同。以下均为未打点融合调用，每次取 64 卡最大值，保留第 4～6 次的全部样本。六组 BF16 均与 Golden 逐元素一致，打点核输出、11 槽路由行数和链路请求字节也全部通过。

| BS | 路由 | 第4次 µs | 第5次 µs | 第6次 µs | 均值 µs | 目标 µs |
|---:|---|---:|---:|---:|---:|---:|
| 4 | balanced | 479.597 | 662.130 | 480.432 | 540.720 | 70 |
| 4 | p99 | 1164.773 | 536.992 | 537.796 | 746.520 | 70 |
| 10 | balanced | 670.541 | 672.423 | 708.256 | 683.740 | 130 |
| 10 | p99 | 769.608 | 760.001 | 761.649 | 763.753 | 130 |
| 60 | balanced | 768.890 | 773.719 | 773.144 | 771.918 | 150 |
| 60 | p99 | 1125.118 | 1128.358 | 1649.536 | 1301.004 | 150 |

BS4 均衡与 P99 的独立打点回放中，64 卡“首个已就绪 FC1 块开始”相对放行的中位数分别为 150.874、168.273 µs。端到端 70 µs 目标同时涉及 FC1 之前的调度和通信。六组均未达各自时延目标。

**BS448 首错。** 均衡路由在首次普通 forward 报 507015；BS448 两组和 BS512 两组均未采得完整时延。运行时 plog 最先将 rank 40、7、61 分类为 `AIX_LINK_ERROR(8)`。这三卡的 118 条非零 AIV 错误码 95 均由 IDEDD 修正到 ELF `0x11b64`，对应 `InputGateway::metadata+0x1594` 中本卡 TX 压紧包的 `MOV_UB_TO_OUT_ALIGN_V2` 写入。设备解释为 GM 地址无效或跨设备访问超时。其余 61 卡约 60 秒后报 `AIX_S_ERROR(4)`，其中 124 条错误码 286 对应超时 `TRAP`。硬件日志未提供该失败写入的有效目的地址。

**大批量候选。** 对 `flow-early-dispatch` 的 BS≥448，排序 VF 为各目的主机生成“压紧行→源 token”目录：首段从前往后填，尾段从后往前填。每个打包核在对应目的主机的 BS 行窗口内按固定步长分配输出行，路由表仅选择输入 token。先校验首尾段长度之和与源 token 边界，再做原生 4 KiB 整行搬运。原有每段的压紧顺序、一个数据 PUT（非空时）、epoch 和 queue owner 均保持同一口径。生成目录的 AIV 在跨核同步前等待 V→S；打包的 AIV 在跨核同步前等待 MTE3→S。旧实现在单卡回放三个首错 rank 时也能生成正确数据，因此四机故障机理和新版四机时延仍需实测。

单张 Ascend950PR 对七组发端回放逐字节核验，共检查 47,120,384 B 发送区；有效行、空槽、后方保护区和四个目的主机的分段计数均吻合。BS448 包含首错 rank 7、40、61 的均衡路由及 rank 7 的 P99；BS512 含均衡和 P99。该回放未执行跨机传输。参考命令（CANN/SHMEM 环境，DEVICE 为空闲卡，OUT 为新的绝对目录）：

```bash
D=/root/workspace/DeepEP-roce-support/experiments/megamoe/liquid_g64
bash "$D/build.sh" "$OUT/build" --early-dispatch-replay
OMP_NUM_THREADS=1 python3.11 "$D/replay_early_dispatch.py" --library "$OUT/build/libliquid_g64.so" \
  --device "${DEVICE:?}" --out "$OUT/check"
```

单卡局部初筛：每组先核对原、新窗口，再在同进程、同缓冲、同路由上逐一用原生 profiler 各采一次，保留顺序为原版→候选。Ascend950PR 设备 15 有其他作业；每次调用前用独立 256 MiB 缓冲执行 amax，采样只含本卡目录与打包回放。

| BS / 逻辑 rank | 路由 | 原版 µs | 固定输出行 µs |
|---|---|---:|---:|
| 448 / 7 | balanced | 30.092 | 25.113 |
| 448 / 7 | p99 | 37.132 | 34.449 |
| 512 / 40 | balanced | 29.701 | 27.249 |
| 512 / 40 | p99 | 43.170 | 36.603 |

四机补测只选 BS448、512，固定 capacity=512、原均衡/P99 路由和普通未打点六次计时。若再次出现 507015，需保存新融合库及对应各节点 debug/plog 中的错误码、fixedPCOffset、rank/device 和首个失败调用。

### 19:12 四机回包：发端目录复用 UB

四机均为 `223d229c00ca3dcb19330500a22d54ca437d5763`、CANN 9.2.T103、schedule=27、capacity=512。四份融合库 SHA-256 相同：`ccdb41b1f65449fd33ea5e6304b986c55268fef627c6e4e413430fd9a959cfc1`。BS448 均衡在第一次普通 forward 报 507015；其余三组尚未执行。此次没有正式大 BS 时延。

64 份 debug plog 中，56 个 rank 先报 `AIX_HW_L_ERROR(2)`。54 个 rank 留下 102 条非零 AIV 错误码 334，修正 PC 全为 `0x47810`：`inputOrder<true>+0x478` 将源 token 写入逆目录的 `STG.NC.NMFV.b32`。约 60 秒后，另 8 个 rank 报超时，其中 20 条非零 AIV 错误码 286 落在 `0x11af4` 的等待超时指令。

发端 AIV 16～19 先在 UB 偏移 0 搬运本卡激活，随后目录 VF 又在这块 UB 的前 32 字节暂存八个 warp 的前缀和。最后一次 copy 的 MTE3→MTE2 事件约束了下一次搬运；向量流水还需要等 MTE2 交还这块 UB。

**单卡受控对照。** Ascend950PR、CANN 9.2.T101；同一设备、同一路由、相同输入字节。探针按 token 固定地址记录候选槽号，允许回读非法候选值。真实布局下 `inputMap` 距 scratch 基址 5,780,408,320 B。83 例包含 BS448 均衡全部 64 个源 rank，以及 BS448 P99、BS512 均衡/P99 的选定源 rank。

| 激活和目录的执行顺序 | 用例 | 目录或计数出错用例 | 错误槽号 | 其中越界 |
|---|---:|---:|---:|---:|
| 跳过激活搬运，真实布局 | 26 | 0 | 0 | 0 |
| 真实搬运，真实布局 | 83 | 21 | 9,505 | 7,733 |
| 真实搬运，增加 MTE2→V，真实布局 | 83 | 0 | 0 | 0 |
| 真实搬运，目录偏移重置为 0 | 26 | 12 | 3,444 | 2,563 |

两种偏移下共 33 个出错用例，每例读回的第一个错误槽号都能用对应 AIV 最后一次搬运的激活字替代部分 warp 计数精确还原。例：BS448 均衡，rank 1 发往主机 1 的 token 96 应写槽 433，未同步时得到 4,294,961,192。该例的正确尾段前缀是 1+6+7=14；最后搬运的 token 409 在探针中的激活字高 16 位是 6,544。用它替换第三个 warp 的计数 7，得到前缀 6,551，正好重建读回的异常槽号。修复在实际执行了延迟激活搬运的目录 AIV 上，于启动目录 VF 前发出并等待 MTE2→V。普通核和打点核的设备 ELF 均可看到该对事件。此证据定位了本卡可复现的失效机制；修复后的四机执行结果和 338/348 µs 时延仍需实测。

### 19:41 四机回包：元数据通知超时

`09871669044c095c6e126a7b44f3bd97a32298db`，四节点 CANN 9.2.T103、schedule=27、capacity=512；实际融合库 SHA-256 均为 `8c17863e7556b58e7911932248c68d5bec6c97057c46a69db9c3e6cc4b7c139a`。BS448 均衡首次普通 forward 报 507015，四组正式计时均未采得。

按进程 PID 匹配各节点的 device 日志与 debug plog，再用 IDEDD 修正 PC 对照本次设备 ELF。64 卡全部报 `AIX_S_ERROR(4)`；167 条非零 AIV 错误均为 286，PC `0x11ae4` 是元数据接收通知的超时 `TRAP`。本轮错误码 334、95 均为零。另有 27 条 AIV 记录在同一等待循环，3,390 条在元数据跨核屏障，1,792 条 AIC 记录在混合核屏障。跨机和机内两轮共用超时指令；rank 2、3、7、41、59 在该循环各有 13～15 条 AIV 记录，超过每卡三个跨机对端，证明至少这五卡已进入机内轮。

跨机发送与目录计算的 UB 所有者不同。延迟打包的 `copyBytes` 使用本核 UB 的前 4 KiB；HNS_1825 SDK 使用偏移 1,024 处的 64 B 构造第一条元数据 WRITE 描述符。生产路径现在给实际做过本批搬运的三个跨机发送核增加 MTE2→S 交接，再构造描述符。超时路径输出 `G64_META_TIMEOUT rank=… lane=… peer=… qp=… expected=… observed=…`，QP1 是跨机 RoCE，QP0 是机内 UDMA。远端通知和四机端到端精度、时延仍以新版四机实测为准。

独立描述符回归复用 HNS_1825 SDK 的 64 B WQE 编码和写出代码，将元数据和 epoch 两条 WQE 捕获在本地 GM 中。三条非自拷链路合计比较 384 B。CANN 9.2.T101 的 dav_3510 指令模型上，BS448、BS512 原顺序各有 192 B 差异；生产 MTE2→S 交接与独立 UB 对照两档均为零差异。此回归覆盖本卡的描述符构造。复测命令：

```bash
bash experiments/megamoe/liquid_g64/verify_pack42_sim.sh "$OUT" --metadata-wqe
```

### 20:09 四机验收与机内 GET 优化

四节点均为 `3714e2ef76590f73e971096e3e696e1bfec59a39`，CANN 9.2.T103，schedule=27，capacity=512；四份融合库 SHA-256 均为 `c46f09a314d6b708a53abde2c7de32276d947d4f9d44bdfd6014df259fdd3d8c`。四组均完成。以下结果按 256 张原生表的 1,536 个融合核样本复算，保留第 4～6 次，每次先取 64 卡最大值。

| BS / 路由 | 第4次 µs | 第5次 µs | 第6次 µs | 均值 µs | 目标 µs | 专家行 / 副本行 | BF16 差异 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 448 / balanced | 3529.902 | 3705.079 | 4758.318 | 3997.766 | 338 | 229376 / 380 | 0 |
| 448 / p99 | 4930.093 | 4423.154 | 4560.560 | 4637.936 | 338 | 229376 / 204 | 0 |
| 512 / balanced | 4685.633 | 3837.352 | 3840.006 | 4120.997 | 348 | 262144 / 444 | 0 |
| 512 / p99 | 5194.977 | 5040.426 | 5021.975 | 5085.793 | 348 | 262144 / 211 | 1 |

逐源重算四份 routes.npy，所有卡的 11 槽计数、18,432 条链路阶段记录中的设备/推导字节都一致，四组打点输出均与普通核一致。四组首个可执行 FC1 块的跨卡中位时刻依次为 586.299、380.925、645.469、444.158 µs。BS512 均衡时，每卡对非本卡 peer 的首、尾两波 DispatchUDMA 单 owner 时间先在卡内取中位数、再跨卡取中位数，分别为 271.331、222.456 µs，包含提交及 quiet。

**大 BS 接收端。** 每个目的 rank 在已有的接收目录 VF 内用 warp ballot 写两组位图，每位对应一个源 token，分别记录首波与尾波。QP owner 只枚举置位的连续段，跨 32 token 边界继续合并。稀疏来源的压紧起点仅在开启新请求时读取；同机来源直接使用 token 行。capacity=512 时每卡增加 8 KiB scratch。四组现场路由的标量目录读取（逐 token 目录、位图及压紧起点）推导分别少 92.49%、93.42%、92.49%、93.43%。在单卡回放中，每一条 GET 的源行、目的行和长度均与逐 token 参考一致，共 768,320 条。

**16 张 Ascend950PR，CANN 9.2.T101。** 逐一重放原 EP64 的四个主机切片。每个模式逐字校验接收行和未命中位置；每个切片做六对交替顺序的调用。计时包含目录构建、两波真实 UDMA GET 和两次 quiet。每次先取 16 卡最大耗时，每个切片取六次中位数，表中列出四个切片的最大中位数。跨机 RoCE、FC1/FC2 和回传不在这个计时窗口内。

| BS / 路由 | 原扫描 µs | 位图 µs | 降幅 |
|---|---:|---:|---:|
| 448 / balanced | 565.598 | 301.355 | 46.7% |
| 448 / p99 | 640.625 | 389.855 | 39.1% |
| 512 / balanced | 671.693 | 362.227 | 46.1% |
| 512 / p99 | 747.865 | 440.990 | 41.0% |

**唯一精度差异。** 现场报告为源 rank 7，1 个 BF16，最大绝对差 0.000244140625，未保存坐标。用现场路由、同一输入及权重种子恢复该源的 4,096 条命中，在一张 NPU 上按原物理槽顺序回放激活、Combine 和 Fold，与 NPU golden 比较，复现出同一误差数、幅度和输出范数。回放坐标为 token 94、通道 2441，执行 rank 37 的物理槽 2。峰值 9/512；生产 Combine 的 scale 位型为 0x39112245，golden 的标量除法得到 0x39112244，半峰值列分别量化为 63 和 64。Combine 改为乘以与 NPU 标量除法一致的 FP32 倒数。修复后同一源 rank 的 2,097,152 个 BF16 与 NPU golden 逐元素一致，64 个执行 rank 的回包 INT8 与 FP32 scale 位型也全部一致。空专家、同一 token 命中八个逆序物理槽及半峰值用例通过。今后正式精度回放遇到差异会记录首个坐标及 BF16 原始位。

复现命令（ROUTES 指向含四个 bs*/routes.npy 的现场节点 0 结果目录）：

```bash
D=experiments/megamoe/liquid_g64
bash "$D/build.sh" "$OUT/planner" --get-plan-replay
python3.11 "$D/replay_get_plan.py" --library "$OUT/planner/libliquid_g64.so" --routes "$ROUTES" --device "$DEVICE" --out "$OUT/plan-check"
bash "$D/build.sh" "$OUT/udma" --get-udma-replay
torchrun --standalone --nproc-per-node=16 "$D/replay_get_udma.py" --library "$OUT/udma/libliquid_g64.so" --routes "$ROUTES" --out "$OUT/transfer-check"
```
