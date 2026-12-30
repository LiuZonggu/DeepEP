# EP64：发送核投递后计算，kernel 退出前回收

EP64 普通 forward 与 trace forward 默认 `G64_DEFER_SEND=1`。HNS_1825 RoCE 的 payload 和 epoch 依次发到同一 QP；直连 UDMA 数据为 RO，最后一条 32 B epoch 为 SO。接收端观察**自己的收件标志**后执行 acquire，再读取已提交的目录和数据。每个 (peer, QP) 只有一个提交与回收 owner。源数据和 epoch 在显式最终回收前保持不变。

**参考实现。** [Pack42 HNS_1825 RocePublishCommit / RoceFinishOutstanding](https://github.com/liyang1384/DeepEP/blob/12998bc80524d0e81313fdde02a48918bdce5793/experiments/megamoe/csrc/kernels/mega_moe_ep32/common/mega_moe_roce.hpp#L168-L237) 在热路径提交 commit 并返回，随后才完成 CQ 回收。[Pack42 UDMA 的同一生产者](https://github.com/liyang1384/DeepEP/blob/12998bc80524d0e81313fdde02a48918bdce5793/experiments/megamoe/csrc/kernels/mega_moe_ep32/stage/mega_moe_balanced_exchange.hpp#L645-L663) 先调用 send(g) 做独立回传，再 quiet 该 UDMA QP。HNS 其他后端不能无条件套用这一远端有序提交契约。SDK 在 SQ 快满时会按容量约束处理完成项；接口返回表示请求已投递，不能把它当作网卡传输完成时间。

| 路径 | 同一发起 AIV 接下来做什么 | 仍然有效的依赖 |
|---|---|---|
| 输入信用、元数据与分发 | 先投递信用，再打包本卡 INT8 激活；提交元数据或数据后按依赖消费对端 epoch。原半批通信与计算重叠继续工作。 | 对端进入本代后才可写其输入区。按需 GET 在读本地目的或通知供数方复用前必须 quiet；一次 GET quiet 也可能顺带回收该 QP 上更早的 PUT。 |
| 机内回传 | 前后两波数据提交后不单独 quiet。可继续建立目录、准备跨机包和 Fold。 | 密集返回的旧发送源与跨机打包目标不再重叠；关闭直写时，若 compact 输入还在用 tx，则单独预留打包区。对端写入的区域在同一 Plan 的不同 BS 之间也互不别名。 |
| 最终 RoCE 回包 | 原发送核投递数据和 commit 后，读取自己的本地路由，找出实际 Fold 行所依赖的主机，完成 FP32 规约和 BF16 写回。所有 56 个 AIV 均有资格做 Fold。 | 只读取已 acquire 的主机。原三个非自拷网关仍各自确认全部本代 peer commit；最后由原 owner 分别 quiet 其 UDMA QP0 和 RoCE QP1，再结束调用。不同 QP 的接收通知不替代本地回收。 |

**跟踪与四机对照。** `InputCreditPost → PackAfterCredit → InputCredit` 是同一网关；`ReturnRoCE → SendFoldPlan → FoldBF16 → PutDrainRoCE` 是同一 RoCE 发送核。links.csv 分开记录提交、等对端、最终队列回收；一次回收覆盖整轮，不在每个提交阶段重复计入。ranks.csv 的“三个RoCE发送核回收前完成Fold的token”只统计同一发送轨在提交后和回收前实际写出的行；在等待收包或回收的区间内不推算 NIC 利用率。BS 很小时，某些 owner 可能没有分配到行。`G64_DEFER_SEND=0` 可恢复原提交/回收时点；原 baseline 等单项档保留历史基线；all / flow-* 默认用延迟回收，设置 G64_DEFER_SEND=0 可复现旧全开档。四机同一 RUN_ID、不同 NODE_RANK、相同 MASTER_ADDR/PORT，一起执行：

```bash
D=experiments/megamoe/liquid_g64
bash "$D/run_pack42_ab.sh" send-suite "/root/workspace/megamoe-runs/$RUN_ID" --bs 448 --loads balanced p99
```

**已运行的验证（不含跨机 RoCE）。** 16 张 950PR，所有 240 个非自拷 UDMA QP，各跑 12 轮（16,640 B / 1,863,680 B，立即 / 延迟，每档三次，交替先后）。包含空消息、前一轮不同数据、每轮 epoch、独立 4096 列 BF16 Fold。在延迟档，发送核先投递数据及同 QP 的 SO 标志，再 Fold 并核对对端载荷；互收到“已逐字核对”回执后，才第一次显式 quiet。1,440 条延迟记录全部满足该顺序，1,162,037,760 B 有效载荷零错误字。两档共 12,582,912 个 BF16 元素全部与 CPU 参考一致。有效载荷记录的“提交返回→Fold 开始”中位数，16,640 B **7,249.5 → 15** 设备周期，1,863,680 B **117,454.5 → 12** 设备周期。这个间隔是同一 AIV 的启动间隔，不是链路物理耗时，也不是足以判断四机提速的端到端结果。大包三轮中最慢链路的诊断窗口在两档范围相近。

```bash
source /usr/local/Ascend/cann/set_env.sh
D=/root/workspace/DeepEP-roce-support/experiments/megamoe/liquid_g64
bash "$D/build.sh" "$OUT/build" --send-replay
pkg=$(python3.11 -c 'import sysconfig;print(sysconfig.get_path("purelib")+"/deep_ep/.libs")')
export LD_LIBRARY_PATH="${SHMEM_ROOT:+$SHMEM_ROOT/lib:}$pkg:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}"
# 运行前确认所有 16 卡空闲。结果目录须是新的。
OMP_NUM_THREADS=1 torchrun --standalone --nproc-per-node=16 "$D/replay_send.py" --library "$OUT/build/libliquid_g64.so" --out "$OUT/data"
bash "$D/verify_pack42_sim.sh" "$OUT/model" --send-owner
```

指令模型以原 owner 的真实 BF16 写出作为发布无关主机 epoch 的前置条件，并用脏目录和过期 epoch 检查读依赖。三代 5/6/7 各 4096 个 BF16 零差异；后到主机的最终确认在本地 Fold 之后。没有用模型模拟 RoCE 网卡。四机验收以未打点第 4–6 次逐次最大 rank 的均值、每卡 11 个专家槽、BF16、数据字节和 trace/普通核一致为准。
