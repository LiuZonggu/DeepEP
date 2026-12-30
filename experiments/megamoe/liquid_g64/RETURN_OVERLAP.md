# BS448：两波 FC2、CombineQuant 与机内 UDMA

此候选基于 `fd8af91811486b66fa0567ef1360549d385f5129`。默认编译走原串行调度；仅 `G64_RETURN_OVERLAP=1` 且 BS≥448、32 个源分片可整分时启用。不切换稀疏回传、Dispatch、RoCE QP 数或最终 Fold。

1. 在每个物理专家内，分桶表的第 16 个分片前缀就是前半源 rank 的结束行。先用全部 28 个核组做前半 FC2，再以混合核屏障确认完整行就绪。
2. 核组 0～7 的 8 个 AIC 和 16 个供数 AIV 做后半 FC2。同时，核组 8～27 的 40 个 AIV 对前半实际命中做归并及整行量化。同一 token 的 8 路不会跨波，沿用物理槽加权和 rank 归并顺序。
3. 等计算结果可见后，原有的 16 个网关 AIV 各自发送前两个主机段并在原 QP 上 quiet。其余 40 个 AIV 处理后半 CombineQuant。最终仍由原 owner 发最后两个段，在同一 QP 发布唯一的 epoch/commit，确定全包就绪后才进入目录/打包/RoCE。每个机内非自拷对端仍是 4 个数据 PUT，额外开销包括一次 early quiet、分波尾块和混合核屏障。EP16 的 UBMEM 整核可验证并行算术；它不会调用 EP64 网关。

**复测。** 单机实验用原始四机 BS448 路由的逻辑主机 0（P99 热主机），同时跑 16 个真实 SHMEM 对端 QP 0。输入为合成 INT8 激活及 W4 权重，同进程、同缓冲串/并 A/B，读取无关数据清缓存，并核对所有收到的四主机段回包。以 rendezvous 后、核内实测的本卡开始/结束为主，保留原生 kernel 表（含 rendezvous），另做带打点回放；不含跨机 RoCE。每个负载一次，不能估计测量波动。

```bash
# 容器内，D 指向本副本的 experiments/megamoe/liquid_g64，OUT 必须是新目录。
# ROUTES 含 bs448-balanced/routes.npy、bs448-p99/routes.npy。先 npu-smi info，16 卡均需空闲。
source /usr/local/Ascend/cann/set_env.sh
pkg=$(python3.11 -c 'import sysconfig;print(sysconfig.get_path("purelib")+"/deep_ep/.libs")')
export LD_LIBRARY_PATH="${SHMEM_ROOT:+$SHMEM_ROOT/lib:}$pkg:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}"
G64_RETURN_OVERLAP=1 bash "$D/build.sh" "$OUT/build" --tail-replay
OMP_NUM_THREADS=1 torchrun --standalone --nproc-per-node=16 "$D/replay_tail.py" \
  --library "$OUT/build/libliquid_g64.so" --routes "$ROUTES" --out "$OUT/slice"
```

四机复测用同一提交、现场 2 MiB 堆对齐与 SHMEM XML 补丁、相同路由、全新结果目录。分别不设该开关和设置 `G64_RETURN_OVERLAP=1`，按原 `run_all.sh ... --bs 448 --loads balanced p99` 运行。四机验收以未打点的正式第 4～6 次最大 rank 耗时为准，另看全组 BF16、回包字节和 trace 的两个独立交集。不要把通信测试库的 Return 直写收益算入这个候选。

**已验证的结果（EP16，BS448，逻辑主机 0）。** 下表是 FC2 → CombineQuant → 机内回传的同批次最慢卡窗口，不含跨机 RoCE。

| 路由 | 串行 µs | 双波 µs | 窗口缩短 | 回包差异 |
|---|---:|---:|---:|---:|
| 均衡 | 1,042.383 | 901.042 | 13.6% | 0 字节 |
| P99 | 1,260.552 | 1,194.465 | 5.2% | 0 字节 |

EP16 BS448/512 × 均衡/P99 四组整核输出与 golden 一致，逐槽专家行数均匹配。双波候选的四机端到端收益仍待验证。
