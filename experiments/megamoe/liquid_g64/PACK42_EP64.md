# EP64：Pack42 方法的可选实现与 A/B

目标拓扑仍是四机 × 16 卡、机内直连 UDMA、跨机仅三个同号卡 RoCE。沿用 10 个原件 + 1 个相邻副本、TopK8、H4096/I1536。常规 `run_all.sh` 默认保持串行协议，以下选项是已接入融合核、可独立编译或运行的候选，不代表新四机性能已验收。

**减少同步的四组对照。** [输入流水、按块连接 FC1/SwiGLU/FC2、计数与运行方式](FLOW_SYNC.md)。使用 `flow-suite` 与原全开档作同条件比较。

| 对照 | 改动 | 审计重点 |
|---|---|---|
| baseline → frame / decode / weights | K128 的 16,384 B 权重和 1024 B step/bias 离线合成一次 GM→UB；原元数据排序不变。decode 先做 u16 乘、再按字节加 bias，step>17 的整个投影回退原 VF。可分别打开。 | 两层解码与 golden；物理副本同样进入预处理；准备权重在图外。 |
| baseline → direct | 设备端对每一源 token 按执行 host/rank 建目标目录和紧凑暂存地址。Combine 直接写本卡的最终位置，跨卡合并双端连续的有效行后 PUT，跳过空行和统一的末尾重排。可用于 FC2 双波。 | 仍是逐执行卡 FP32 物理槽序预归并、独立量化，最后按 rank 升序；目录与计算并无 208 行上限。 |
| baseline → get | 一条数据 QP/外机对端。scale+ids+probs（68 B/token）先发；跨机此档仍发送全量激活以隔离机内变化。按每个执行 rank 去重，机内 GET 只读连续激活，4 B scale 不再单独发 GET。本机/本卡网关已有的数据直接寻址。 | 单独列元数据 PUT 和数据 GET；接收端本地 quiet 后才发完成确认，源缓冲不提前复用。 |
| get → compact → priority | compact 只发命中目标主机的 token，单段。priority 保持同一打包格式，先发该目的主机至少一个物理槽 0 命中的 token，再发其余。两个阶段分别确认，空段依然交接。 | 观察热负载的净收益；三外机对端各用已有 QP1，避免直接复制 EP32 八 QP 扇出。 |
| priority → overlap | 相同的两段数据，在原生核内用 8 个核组（16 个 AIV）供数，其余 20 个核组进行 FC1。每专家按实到行数划为最多 256 行的块；按本块的源 lane 和阶段掩码等待，仅在所有行及 scale 写完后用 epoch 封口。早块优先，非空后块继续推进。 | 首封口、首个**通过就绪检查**的 AIC 输出块、FC1 区间和跨机等待分别打点。不应把整个 RoutedFC1 阶段都当作矩阵指令执行时间。 |
| baseline → tail；all | tail 是已有的可选两波 FC2/Combine/ReturnUDMA。all 接上前述所有候选。 | 全开是验收组；不能用于替代上述单变量对照。 |

四台先检查 `npu-smi info`，使用相同提交和 SDK。保留现场 SHMEM XML 对三台同号对端的配置；2 MiB 堆对齐现已内置。设置不同的 `NODE_RANK=0/1/2/3`，相同的 `MASTER_ADDR`、`MASTER_PORT` 和未用过的结果根目录。四台同时执行，例如：

```bash
D=/root/workspace/DeepEP-roce-support/experiments/megamoe/liquid_g64
bash "$D/run_pack42_ab.sh" suite "/root/workspace/megamoe-runs/$RUN_ID" --bs 448 --loads balanced p99
# 只验全开版；默认全部 BS 与两种负载。另取未使用的 RUN_ID。
bash "$D/run_pack42_ab.sh" all "/root/workspace/megamoe-runs/$RUN_ID"
```

每个 profile 记录六次原生计时、后 3 次最大 rank 均值、11 槽实际行数、BF16 和完整回包检查，配独立 trace。A/B 模式只允许“性能尚未达标”继续下一组，结果中的 `passed` 与 `target_met` 仍如实标记；任何精度、路由、打点、协议字节或运行失败均停止。正式裁决沿用普通 `run_all.sh` 的退出语义。links.csv 的“发送rank”是提交者；按需 UDMA 是该 rank 从对端 GET。输入/输出缓冲信用单列时间，零 payload 和自返零拷贝不是丢失测量。

**可复核验证。** 在有 CANN 的机器编译，`bash verify_pack42_sim.sh /tmp/<新目录>` 可运行 dav_3510 指令模型，启动前强制核对模型运行库，包含生产解码（32,768 字节）、跨越第 256 行的有效/空/重复路由、两段前缀、最终回包和 M 块依赖掩码。CPU 的 `test_weight_frames` 穷举 1,179,648 组合，`test_gateway.cpp` 覆盖五个 BS 的全 4096 对地址，`test_optimization` 独立推导请求与字节。2026-12-30 两份 BS448 真实路由重放：有效非自拷返回 214,584 / 174,241 行；元数据携带 scale 后，机内数据请求均值 2990.31 / 2482.52。上述均不是新 EP64 硬件耗时。目标端到端时延仍需用四机裁决。

四机与两机的 numerical contract 不同，本实现没有采用 EP32 的固定 208 行 pitch、每源专家最多 16 行、每 token 目标 rank 互异、跨执行卡先做主机级加法或改变 BF16 舍入的 FIX 校准。机内使用现有受支持的 UDMA 接口，未依赖现场 SDK 未导出的手工 WQE 批量提交扩展。

