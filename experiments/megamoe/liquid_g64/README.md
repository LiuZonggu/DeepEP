# EP64 LiquidGEMM MegaMoE 验收

目标为四机 950UBX，每机 16 个连续 rank。EP64 在同一静态融合核内使用机内 UDMA 和同号卡间 HNS_1825 RoCE；EP16 冒烟走 HCCL UBMEM。每个 rank 处理 BS 个 token，TopK=8、H=4096、I=1536。EP64 有 640 个逻辑专家（ID 0～639）、704 个物理槽。每个 token 的 8 个逻辑专家各执行一次，沿用原 TopK 位置及权重。卡内按实际执行槽顺序以 FP32 加权预归并，发送 INT8 和 perToken FP32 scale，源卡按执行 rank 升序还原并归并为 BF16。

**Pack42 优化 A/B。** [生产候选、使用条件、四机一键对照与验证范围](PACK42_EP64.md)。默认路径不变，四机全开可用 `bash run_pack42_ab.sh all <新结果根目录>`。

**发送后计算。** EP64 默认在提交后继续做本地工作，由同一 owner 在退出前回收。见[参考协议、真机 UDMA 验证和四机 A/B](DEFERRED_SEND.md)。

**副本放置。** 每卡的槽 0～9 是本卡的原件；槽 10 从同机相邻卡（`rank ^ 1`）复制其槽 0，包括 FC1/FC2 的 W4 权重、G64 scale/bias、通道 scale 和 FC2 Smooth。FC1 Smooth 仍全专家共享。副本只在源卡本地命中时替代原件：例如逻辑专家 10 的原件是 rank 1 的槽 0，rank 0 的 token 命中它时只执行 rank 0 的槽 10，其他来源只执行原件。外部路由文件始终填逻辑 ID；逻辑到物理槽的选择在融合核 Dispatch 内完成。

| 每卡 BS | 4 | 10 | 60 | 448 | 512 |
|---|---:|---:|---:|---:|---:|
| EP64 完整融合调用目标（µs） | 70 | 130 | 150 | 338 | 348 |

小 BS（4、10）用独立模板，按专家扫描并直接建立逆映射；BS60、448、512 按源 token 切成 32 片，一次统计并保留每条命中的原始位置。两种模板的 FC1/FC2 都只处理实际命中行，未命中的副本不参与计算。EP64 输入由同号卡跨机交换，再在机内分发；回传先汇集到同号网关，保留各专家 rank 的 INT8 数据和 FP32 scale，没有在网关提前做跨 rank 加法。机内回传先写固定槽，跨机回传按实际命中的目的 rank 去重，每个 token 附一项含行偏移和 rank 位图的目录，仅发送有效 INT8 行和 FP32 scale。最坏每台源网关每个 token 有 8 条返回行，未命中的主机只需目录。实际耗时须在四机实测。

**大 BS 的卡内 Combine。** `BS > 10` 复用路由分桶的命中行和逆映射。每条本地命中参与选取写入者：同一 token 只由最早的本地 TopK 位置写一次包，多命中的 FP32 加权仍按物理专家槽升序。一个 AIV 的 256 个 SIMT 线程共同处理完整 H4096 行，再做整行峰值归约，使用原量化公式写 INT8 和 FP32 scale。小 BS 沿用原模板。此改动不改变跨机和机内的传输布局。

四机对照 2026-12-29 的 BS448 基线时，保留原现场的 2 MiB 堆对齐和 SHMEM XML 补丁、SDK 和环境，只切换此分支的 Combine 实现。四台各自在原 `run_all.sh` 命令后使用新结果目录并追加 `--bs 448 --loads balanced p99`；默认路由与该现场包逐字节相同，仍应对比两次的 `route_sha256`。先要求 `different=0`、逐槽和报文字节匹配；看 `stages.csv` 的 CombineQuant、P99 热卡和对端等待，再比较正式第 4～6 次最大 rank 耗时。

只需验证单卡阶段时，先 `npu-smi info` 选空闲卡；设 `D=/root/workspace/DeepEP-roce-support/experiments/megamoe/liquid_g64`，`OUT` 为新的绝对路径，`ROUTE` 指向现场的一份 `bs448-{balanced,p99}/routes.npy`，`DEVICE` 是空闲卡号。在与正式运行相同的 CANN/SHMEM 动态库环境中执行：

```bash
bash "$D/build.sh" "$OUT/build" --combine-replay
python3.11 "$D/replay_combine.py" --library "$OUT/build/libliquid_g64.so" --routes "$ROUTE" \
  --rank 1 --device "$DEVICE" --out "$OUT/run"
```

阶段回放使用真实路由、合成 FC2 数据，只对比旧/新本地回包（含原始 scale 字节、空槽、逆序八命中和空 rank）。原生 profiler 的一次同进程 A/B 用于初筛；这个耗时不含跨卡传输，不能替代四机验收。 [2026-12-30 实验记录](COMBINE_BS448_20261230.md)。

**BS448/512 双波候选。** 构建时设置 `G64_RETURN_OVERLAP=1` 开启，默认仍用串行调度。见[两波调度、EP16 实测及四机对照方法](RETURN_OVERLAP.md)。

**单机验证四机中的机内阶段。** [BS448 实测结果：Fold、ReturnUDMA、Dispatch](INTRA_BS448_20261230.md)。先用 `npu-smi info` 检查空闲。设 `D=/root/workspace/DeepEP-roce-support/experiments/megamoe/liquid_g64`，`ROUTES` 为包含现场 `bs448-balanced/routes.npy` 和 `bs448-p99/routes.npy` 的绝对目录，`OUT` 为新的绝对结果目录。两次构建须使用与相应运行相同的 CANN/SHMEM 库；若不设置 `SHMEM_ROOT`，运行时将已装 wheel 的 `deep_ep/.libs` 加入 `LD_LIBRARY_PATH`，与 `run_all.sh` 保持一致。

```bash
bash "$D/build.sh" "$OUT/fold-build" --fold-replay
for load in balanced p99; do
  python3.11 "$D/replay_fold.py" --device "${DEVICE:?空闲卡号}" --rank 1 \
    --library "$OUT/fold-build/libliquid_g64.so" --routes "$ROUTES/bs448-$load/routes.npy" --out "$OUT/fold-$load"
done
# 以下命令需要同机 16 卡均空闲
bash "$D/build.sh" "$OUT/udma-build" --intra-replay
OMP_NUM_THREADS=1 torchrun --standalone --nproc-per-node=16 "$D/replay_intra.py" \
  --library "$OUT/udma-build/libliquid_g64.so" --routes "$ROUTES" --out "$OUT/udma"
```

Fold 的旧、新 VF 使用相同 EP64 四份目录、合成 INT8 回包、scale 和输出地址，均与独立的 rank 升序 BF16 参考逐元素比较。新 VF 在计时内为每个 token 建表。EP16 整核精度另外用 `run_all.sh ... --bs 60 448 512 --accuracy-only` 检查，不能将这条路径的 UBMEM 耗时当作四机 UDMA。

UDMA 专用回放保留 EP64 路由和副本，将四个逻辑主机切片依次映射到同一台的 16 卡；每张卡与 15 个非自身对端使用真实独立的 UDMA QP 0。回传比较固定槽 PUT + 接收重排和按连续地址合并的有效行直写；分发比较全量 PUT 和元数据 PUT + 去重的激活/scale GET。两者互不捆绑，未改生产网关。预先生成的目录和描述符、RoCE、计算及自拷均不计入通信实验；每种方案先预热一次，再采一个样本。空数据链路仍提交标志并确认。对每个逻辑切片分别取 16 卡的最大本地跨度（数据开始前已双向集合），不能把四个切片的时间相加估算 EP64。结果保存每卡数据校验、原始设备周期、每条链路字节/请求数、提交及 quiet 用时、等待对端用时和提交/轮询所在 AIV；物理 SQ/CQ 位置、网卡线速未采集。

参考：[DeepGEMM low-latency 调度](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d/deep_gemm/include/deep_gemm/mega_moe.hpp)；[EP64 case4 网关协议](https://github.com/yunxing520/DeepEP/blob/3871871bb7bbe06fe6acdc88157c7981ce1eacab/experiments/megamoe/EP64_PIPELINE.md)。两者没有替代本用例的 G64 权重解码或黄金数值顺序。

**运行。** 四台机器的 `test_megamoe` 容器使用相同提交、CANN、torch 和 torch_npu；每台 16 张卡，先运行 `npu-smi info` 检查空闲。使用 Python 3.11 和带 HNS_1825、直连 UDMA、固定设备元数据的 SHMEM SDK（默认复用已安装 DeepEP wheel 中的 SDK，也可指定相同版本的 `SHMEM_ROOT`）。SDK 以 HCCL 广播的唯一 ID 初始化。启动时检查四个不同 Linux 主机、每机连续 16 个 rank、15 个机内 UDMA 对端及 3 个跨机 RoCE 网关；检查失败即退出，不回退为跨机 UBMEM。构建时会离线验证五个 BS 的全部 64×64 对源卡和专家卡的分发、回传地址。启动前在四台设置相同的 `MASTER_ADDR`（第 0 台可达地址）、`MASTER_PORT`、`RUN_ID`（新的结果目录名），各台分别设置 `NODE_RANK=0/1/2/3`。然后各台同时执行同一条命令：

```bash
: "${NODE_RANK:?请设置节点序号 0 至 3}" "${MASTER_ADDR:?请设置主节点地址}" "${MASTER_PORT:?请设置汇合端口}" "${RUN_ID:?请设置本轮目录名}"
NNODES=4 NODE_RANK="$NODE_RANK" MASTER_ADDR="$MASTER_ADDR" MASTER_PORT="$MASTER_PORT" \
  bash /root/workspace/DeepEP-roce-support/experiments/megamoe/liquid_g64/run_all.sh \
  "/root/workspace/megamoe-runs/$RUN_ID"
```

脚本在节点内编译，所有 rank 共同跑完五个 BS × 均衡/P99，十组依次使用同一组卡。默认合成路由固定种子；也可用 `--routes 路径` 为每个 BS 提供 `ep64-bs4.npy` 等 INT32 数组（形状 `[64, BS, 8]`）。P99 验收按改派后的 11 个物理槽和实际目的 rank 重新统计十项指标。只做精度检查可加 `--accuracy-only`。没有 EP64 时，在本目录执行 `python3.11 -m unittest test_routes`，可用 NumPy 检查十组路由。单机 16 卡可用 `NNODES=1` 冒烟，结果不用于裁决 EP64 性能。

**精度与计时。** [golden](../../../golden/w4a8_g64_op_golden.py) 负责两层 G64 权重解码、GMM 和 perToken 量化；FC1 共享的 Smooth scale 在生成 INT8 输入时使用，FC2 按专家选择 Smooth scale。独立参考只用 10 份原件权重计算，再将改派命中的加权结果交给实际执行卡，在该卡预归并及量化。跨卡改派可能改变舍入，因此按实际执行卡对照 BF16，要求所有 rank 有限且逐元素相等。路由分桶内的行序不参与规约顺序；每条命中按逆映射找到自己的 FC2 行。

性能图在同一 stream 上重复六次“无关数据填满 L2 → 预取 INT8 激活及 FP32 scale → 64 KiB NOP → A5 时钟放行 → 单次静态融合核”。先用设备端 ping-pong 校准各卡时钟（四机先校准机内 16 卡，再校准四台的首卡，将偏移换算到全局 rank 0），replay 前更新设备上的六个 deadline，并检查每次是否按时放行。用原生 profiler 的融合核时长，逐次取 64 个 rank 的最大值，舍弃同一 replay 的前三次，后三次取算术平均。不会从计时中扣除融合核内部的通信或全卡屏障。

rank 0 写 `results.json`：`ranks[].us` 为逐卡原始值，`max_rank_us` 为逐次最大值，`mean_us` 对照目标；`different` 是全组不一致元素数，`routing` 含十项指标及路由摘要。另存每卡从设备读回的 11 槽 GMM 行数（`ranks[].slot_rows`）、全组 `expert_rows` 与 `replica_rows`；逐槽须与独立路由统计相同，全组须恰为 `EP × BS × 8`。用 `python3.11 -m unittest test_replica` 可在 CPU 两进程上检验权重拷贝、强制改派和未命中时的结果。各节点还有构建日志、控制台日志，以及每个 case、rank 的原生 profiling 目录。EP64 任一精度、P99 路由或性能门限未过，脚本最终返回非零。

**EP64 核内流水 trace。** 默认性能测试每组做完原生 profiler 的六次调用后，用同一组输入、同样的清缓存和定时放行再做一次带打点的 aclGraph 回放。十组 case 分别出图，不用额外参数。`--accuracy-only` 和 EP16 冒烟不采流水。打点回放的 BF16 输出与普通核逐元素比较（`trace_matches_plain`），其耗时不计入 `mean_us` 或目标判定。

- 在 **rank 0 所在机器** 打开 `<结果目录>/bs4-balanced/pipeline.svg`：无需工具，默认展示打点跨度最长的 rank；每组三行是 AIC、AIV0、AIV1，悬停可读时长。其他 BS、P99 在各自的 case 目录。
- 将同目录 `pipeline.json` 拖入 [Perfetto](https://ui.perfetto.dev/)（Chrome Trace Event 格式），展开对应主机和 rank，可查看 64 个 rank × 84 条核轨道。无需汇集四机文件。每个网络区间带 `peer_rank`、传输类型及 QP，自拷单列；可对照 Dispatch、实际路由的两层 GMM 和 Combine 的先后与等待。
- 时间戳来自每个核的设备计数器。所有 rank 共用 rank 0 的放行时刻为零点，保留启动偏差；`otherData.clocks` 记录各卡偏移和校准误差界，`release_skew_us` 为实测放行偏差。跨卡差异接近校准误差时不宜判断先后。
- 颜色表示所处阶段：GMM 的 AIC 轨道含矩阵计算及其依赖，AIV 轨道含解码供数；通信段含提交与本地完成，等对端标志、四处混合核屏障单独标记。阶段时长包含内部等待，空白表示未打点区间；这张图不等同于网卡传输或 Cube 指令级利用率。

**用于优化的数据（EP64 默认采集）。** 四台使用上面的同一条 `run_all.sh` 命令。rank 0 随每个 case 更新 `optimization.csv`，先看差目标多少、后三次谁拖尾、精度与路由是否有效、数据请求字节是否吻合，再进入对应 `bs*-balanced/` 或 `bs*-p99/` 查明细。正式耗时取未打点核，其他阶段耗时来自另外一次打点回放，两者的慢卡可以不同。

| 要定位的问题 | 文件和口径 |
|---|---|
| 哪张卡慢，还是放行不齐？ | `results.json → native_calls` 保留六次的全部并列最慢 rank、max/P50/P95 和跨卡放行偏差。每卡 `release_delay_us` 是从同一时钟截止点到实际放行的差值；慢样本不删除。逐卡保留实际使用的 L2 刷新字节数、时钟频率和原生 kernel 表相对路径。 |
| 负载、分块还是等待？ | `ranks.csv` 将每卡六次耗时与实测专家行数、副本行数、活跃槽、最热槽行数对齐；11 槽明细仍在 `results.json`。M 块数按每槽向上取整到 256 行，填充率和 FC1/FC2 输出块数是调度推导值，不是 Cube 利用率。 |
| 核间拖尾与通信重叠？ | `stages.csv` 按 rank、阶段、引擎列出首入/末出、区间并集、最后结束的核组、结束拖尾（max−P50）。`ranks.csv` 的重叠是同一卡 AIC 的 FC1/FC2 区间并集，与非自拷的 RoCE/UDMA 发送至本地完成区间并集的交集；对端等待和混合核屏障单列。阶段内部仍可能含依赖等待，各列不能简单相加。 |
| 是流量、提交，还是等对端？ | `links.csv` 每行一条有向链路的一个阶段，记录 rank/peer、QP、执行 PUT/quiet 的 AIV 核组、设备观察到的数据请求字节、提交标志字节及按协议推导的 PUT 数、有效路由行和发送行槽、传输及等对端耗时。每组 2,304 行，自拷不计网络。稀疏 RoCE 回传即使没有有效行仍有目录。请求字节/时间是应用层速率，**不是 NIC 线速**；网卡重传、拥塞计数和物理 SQ/CQ 落核未采集。 |
| 能否复现同一负载和构建？ | `routes.npy` 保存本次实际逻辑 TopK 输入并与 SHA-256 核对。`run_manifest.json` 保存四机 commit、工作树状态、二进制摘要、CANN/驱动/torch/SHMEM 版本、运行参数。各节点的 `npu-<节点>-before/after.log` 保留设备与占用快照；原生 profiler 文件仍在各自节点。 |

默认不采 PMU。如阶段表指向计算核，可只选一个 case，在原命令结果目录后追加 `--bs 60 --loads p99 --pmu PipeUtilization`（使用新的结果目录）。也可单选 `Memory` 或 `L2Cache`。所选组经 torch_npu 原生 profiler Level1 仅采独立诊断回放，原始文件放在各节点 `bs60-p99/pmu-<组>/rankNN/`；各 rank 的 `pmu_native_tables` 列出发现的原生任务表，空列表表示未得到对应表。以目标设备实际导出的列为准，不把整核 PMU 拆算为各阶段指标。正式六次计时仍为 Level0。
