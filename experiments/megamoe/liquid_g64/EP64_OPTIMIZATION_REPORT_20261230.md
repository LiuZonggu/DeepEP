# EP64 MegaMoE 五档性能达标实验报告（2026-12-30）

- 现场：4 机 × 16 卡 Ascend 950PR/UBX（EP64），容器 `ephi`，CANN 9.2.T103，SHMEM HNS_1825，`torch 2.12.0+cpu / torch_npu 2.12.0.post3.dev20261111`
- 主仓库/分支：`/root/workspace/DeepEP-roce-support`，`feat/ep64-megamoe-liquidgemm-a8w4`
- 正确性起点：`af591db269e14c233fcbb642a38f0660c1a24c00`
- 本轮代码提交（隔离 worktree `/root/workspace/DeepEP-ep64-opt`）：
  - `57f9ea84663160364797072a1988033f84352f27`：可配置 `G64_CHUNKS` 路由分片 + 输入 Gather 2-bank 行流水
  - `fa01c424523cf1457a08980089528a7d1b733f72`：BS≤10 默认 `G64_CHUNKS=8`、Gather UB 缓冲区上移到偏移 16 KiB 以避开 HNS 描述符
- 远端 push 状态：现场无 GitHub 凭据（`git push --dry-run` 报 `could not read Username for 'https://github.com'`），提交已保存在四节点 worktree，并生成 bundle `/Users/bytedance/Documents/EP/ep64-opt2.bundle`（含 `af591db..fa01c42`）；主工作树保持干净未改动。
- 目标：BS4/10/60/448/512 的均衡与 P99 十格分别达到 70/130/150/338/348 µs；边界为一次完整融合调用（INT8 Dispatch 输入 → BF16 输出）。

## 1. 核心结论

1. **基线复核**：af591db 历史/现场结果与任务书一致：小 BS 六格约 485～1137 µs（2135/2145 复测；BS60/P99 在 2135 出现偶发精度失败，2145 与 `--accuracy-only` 通过）；大 BS 四格 3819.746 / 4173.351 / 3926.954 / 5028.111 µs（210019）。大 BS 相对目标仍差 11.3～14.4 倍。
2. **本轮验证有效的优化**：
   - **输入 Gather 行流水（E03）**：`57f9ea8` 把逐行串行 `copyBytes` 改为 2-bank MTE2/MTE3 重叠。在 `G64_CHUNKS=0`（保持旧路由/Combine 路径）隔离下，BS448/512 四格输入生产核并集从 796/649/990/669 µs 降到 549/484/607/522 µs（最大 1138→673 µs 等），FC1 Cube 并集从 977/812/1180/832 降到 690/666/750/700 µs，正式均值 BS448 均衡 3819.7→2949.5 µs（-22.8%）、BS512 均衡 3927.0→3431.6 µs（-12.6%）、BS512 P99 5028.1→4589.6 µs（-8.7%）；BS448 P99 4134.4 µs（-1.0%，落在噪声带）。四组 BF16 零差异、路由/字节/打点一致。
   - **路由/Combine 路径切换（E02）**：BS≤10 从 Chunks=1 的 `route<1>`+`combine` 切到多 chunk 的 `route<Chunks>`+`combineHits`。BuildRoutes 从 43.5/96.3 µs 降到 20～21 µs（c32）或 10～13 µs（c8）；Combine 量化从 82/122/147 µs 降到 14～27 µs；正式均值（有效且协议通过的格）BS4 均衡 c32 400.95 µs（相对 2135 -17.4%）、BS4 P99 c4 383.1 / c8 449.2 / c32 481.1 µs、BS10 均衡 c8 488.6 µs、BS10 P99 c4 457.0 / c8 460.2 / c32 517.6 µs。综合稳定性和精度通过率，BS≤10 默认冻结 `G64_CHUNKS=8`（`fa01c42`），c4 保留为候选。
   - **PMU（E01，BS448 均衡，fa01c42 等价路径）**：融合核 2706.7 µs 诊断回放中，Cube MAC 仅占 427.9 µs（15.8%），AIC 标量等待 1557.3 µs（57.5%），AIV 向量 30.1% / 标量 30.2%，MTE 很低；说明当前瓶颈是等待/同步与标量轮询，而非 MAC 或 MTE 吞吐；BS448 均衡 MAC 活跃时间 427.9 µs 已高于 338 µs 总目标，必须同时减少等待与提高 MAC 效率/减少填充。
3. **发现并定位了 af591db 已存在的非确定性精度缺陷**：
   - `--accuracy-only --stage-check` 在未修改 af591db 上捕获 BS60/P99 失败（`ep64-af591db-bs60p99-sc2-20261230-2224`）：61 卡通过，rank41 首错 `swiglu_int8`（624/574,464 不同，`swiglu_scale` 3/374 不同，`fc2_int32` 12,273 不同，`fc2_on_actual_input` 一致，`dispatch_int8/scale` 一致），rank2/3 首错为 `return_h2_int8`；失败命中为 source rank2 token50 topk3 physical_slot7（rank41 槽7 有 181 行）。同一失败在 BS4 均衡也复现（`ep64-opt-c8-sc-20261230-2226`，rank43 槽7 仅 3 行，`swiglu_int8` 306/49,152 不同）。说明错误在 FC1→SwiGLU 的激活交接/可见性，FC2 对错误激活的计算正确。
   - 性能运行中该缺陷表现为 BS60/P99 多次 BF16 差异或 `trace_matches_plain=False`（2135、B、C、D、S2、S3、c4 等），BS4 均衡也出现 trace 不一致；按硬门槛所有失败格作废。
4. **FlowNet 路径输入损坏**：在 `57f9ea8`/`fa01c42` 的 `flow-net` 验证中，多个格出现 `dispatch_int8` 少量元素错误（如 channel 224～248 被零化）及后续 BF16 差异。已把 Gather UB 从偏移 0/4096 上移到 16 KiB/20 KiB（`fa01c42`），但 V3 stage-check（`ep64-fa01c42-net-sc-20261230-2257`）仍在 BS60/P99 捕获 rank59 `dispatch_int8` 16/1,527,808 不同（index [44,248]，actual 0 / expected 10，source rank9 token44），说明除 UB 重叠外 FlowNet/无 EarlyDispatch 的投递路径仍有输入损坏问题；`flow-net` 目前不能作为已知正确回退。
5. **最终候选 `fa01c42` 复核（batch4）**：
   - V1 `ep64-fa01c42-net-all-20261230-2248`（flow-net，默认 chunks）：BS4 均衡 308.78 µs、BS4 P99 426.71 µs、BS10 均衡 822.93 µs、BS10 P99 410.88 µs、BS448 均衡 3296.53 µs 有效；BS60 均衡/P99、BS448 P99（trace）、BS512 均衡/P99 共 5 格失败（diff 4,035～88,855 或 trace False）。
   - V2 `ep64-fa01c42-early-all-20261230-2252`（flow-early-dispatch，默认 chunks）：8/10 有效；BS10 均衡 713.0、P99 693.7，BS60 均衡 748.7，BS448 均衡 3486.4、P99 4050.5，BS512 均衡 3323.3、P99 4606.7，BS4 P99 557.6；失败格为 BS4 均衡（trace False）与 BS60 P99（diff 19,647，rank2 token15，与 gather-only 失败相同）。
   - V3 stage-check：BS60/P99 失败后提前退出（BS448 未执行）；失败模式见第 4 点。
6. **小 BS 的新观察**：V1 flow-net 在 BS4/10 四格全部有效，BS4 均衡 308.78 µs（六次 305.5～339.0）比 flow-early-dispatch c8 的 375/449 更快；BS10 P99 410.88 µs 也是本轮最佳之一。关闭 FlowMath/EarlyDispatch 在小 BS 有明确潜力，但需先修复 FlowNet 输入损坏并在大 BS 复测。

## 2. 十格结果（截至本报告，含失败格说明）

“有效最佳”只统计精度/路由/字节/打点全过的格；失败格保留原始数据但不参与排名。

| BS | 目标 µs | 历史基线 均衡/P99 µs | af591db 现场 均衡/P99 µs | 有效最佳 均衡/P99 µs（来源） | 有效最佳相对目标 | 当前状态 |
|---:|---:|---:|---:|---|---|---|
| 4 | 70 | 540.720 / 746.520 | 485.315 / 553.697（2135）；1002.406 / 696.518（2145） | 400.95（c32）/ 383.1（c4） | 5.73× / 5.47× | 未达标；flow-net 308/318 待修复后确认 |
| 10 | 130 | 683.740 / 763.753 | 671.572 / 751.284（2135）；729.860 / 951.310（2145） | 488.6（c8）/ 457.0（c4） | 3.76× / 3.52× | 未达标 |
| 60 | 150 | 771.918 / 1301.004 | 1031.691 / 1135.440（2135，P99 精度失败）；863.905 / 1136.706（2145） | 757.5（c4）/ 1136.7（2145 基线；所有补丁 P99 格均失败） | 5.05× / 7.58× | 未达标；P99 被 FlowMath/交接竞态阻塞 |
| 448 | 338 | 3997.766 / 4637.936 | 3819.746 / 4173.351（210019） | 2949.5（gather-only）/ 4050.5（V2 fa01c42） | 8.73× / 11.98× | 未达标；PMU 显示等待为主 |
| 512 | 348 | 4120.997 / 5085.793 | 3926.954 / 5028.111（210019） | 3323.3（V2 fa01c42）/ 4589.6（gather-only） | 9.55× / 13.19× | 未达标 |

- A/A 噪声：同 SHA af591db 小 BS 单次均值可漂移 -16%～+106%（BS4 均衡 2135 485.3 vs 2145 1002.4，含 1797.9 µs 单点），大 BS -11%～+5%；因此单次 <10% 改善不能宣称胜出，后续必须按配对块/中位数裁决。
- 各格详细保留样本、最慢 rank、副本行、路由指纹见各 `results.json`、`optimization.csv`、`ranks.csv`、`stages.csv`、`links.csv` 与 `pipeline.json/svg`。

## 3. 实验清单与产物路径

| 实验 | 运行 ID / 路径（四机 node0 容器 `/root/workspace/megamoe-runs/`） | 配置 | 结果摘要 |
|---|---|---|---|
| 小 BS 基线首轮 | `ep64-af591db-small-20261230-2135` | af591db，flow-early-dispatch，bs 4 10 60，cap 512 | BS4 485.3/553.7，BS10 671.6/751.3，BS60 1031.7/1135.4；BS60/P99 2 卡 23,142 BF16 差异（作废） |
| 小 BS 基线复测 | `ep64-af591db-small-20261230-2145` | 同上 | 1002.4/696.5，729.9/951.3，863.9/1136.7；全部零差异 |
| 大 BS A/A | `ep64-af591db-large-aa-20261230-2150` | af591db，bs 448 512，cap 512 | 3661.3/4210.1/3496.3/5281.3；全部零差异；相对 210019 -4.1%/+0.9%/-11.0%/+5.0% |
| E03 Gather 行流水 | `ep64-opt-gather-20261230-2152` | 57f9ea8，`G64_CHUNKS=0`，全十格 | 九格零差异；BS448/512 显著下降；BS60/P99 19,647 差异（作废） |
| E02 Chunks=32 | `ep64-opt-c32-20261230-2155` | 57f9ea8，`G64_CHUNKS=32`，bs 4 10 60 | BS4/10 显著改善；BS60/P99 31,134 差异（作废） |
| E02 Chunks=8 | `ep64-opt-c8-20261230-2157` | 57f9ea8，`G64_CHUNKS=8`，bs 4 10 60 | BS4 375.4/449.2，BS10 488.6/460.2；BS4 均衡 trace False、BS60/P99 trace False（作废） |
| E02 Chunks=4 | `ep64-opt-c4-20261230-2230` | 57f9ea8，`G64_CHUNKS=4`，bs 4 10 60 | BS4 P99 383.1，BS10 P99 457.0；BS4 均衡 13,193 差异、BS60/P99 6,756 差异（作废） |
| E20 竞态定位 | `ep64-af591db-bs60p99-sc-20261230-2222` / `...sc2-20261230-2224` / `ep64-opt-c8-sc-20261230-2226` | stage-check | S1 通过；S2 捕获 rank41 `swiglu_int8`；S3 BS4 捕获 rank43 `swiglu_int8` |
| E01 PMU | `ep64-opt-c8-pmu448-20261230-2228` | 57f9ea8，`G64_CHUNKS=8`，bs448 balanced，PipeUtilization | 2825.2 µs，精度全过；MAC 427.9 µs/15.8%，AIC scalar 1557.3 µs/57.5% |
| FlowNet 旧 UB | `ep64-opt-c8-net-bs60p99-sc-20261230-2235` / `sc2-...2237` / `ep64-opt-c8-net-all-20261230-2239` | 57f9ea8，flow-net，G64_CHUNKS=8 | 捕获 `dispatch_int8` 少量错误（UB 冲突假设）；时延参考值见上 |
| 最终候选复核 | `ep64-fa01c42-net-all-20261230-2248` / `ep64-fa01c42-early-all-20261230-2252` / `ep64-fa01c42-net-sc-20261230-2257` | fa01c42，flow-net/flow-early-dispatch，默认 chunks，全十格/stage-check | V1 5/10 有效（BS4 308.8/426.7、BS10 822.9/410.9、BS448 3296.5）；V2 8/10 有效（BS448 3486.4/4050.5、BS512 3323.3/4606.7、BS60 均衡 748.7）；V3 捕获 BS60/P99 dispatch_int8 16 元素损坏 |

## 4. 正确性与协议状态

- 本轮通过的硬检查：BF16 `different=0`（除列出的失败格）、11 槽行数与独立路由直方图一致、两层总行数 `64×BS×8`、`routing_matches_device`、`trace_matches_plain`（通过格）、`gateway_bytes_match`（请求字节吻合）。
- 本轮失败记录（全部保留原始包，不删除）：
  - BS60/P99：2135 diff 23,142；B diff 19,647；C diff 31,134；D trace False；S2 diff 11,487（stage-check rank41 swiglu_int8）；c4 diff 6,756；flow-net diff 3,986。
  - BS4 均衡：D trace False；S3 stage-check diff 7,868（rank43 swiglu_int8）；c4 diff 13,193。
  - BS448/512/60 P99 的 flow-net 旧 UB 运行：diff 3,085 / 76,011 / 115,592（UB 冲突假设，待 fa01c42 复核）。
- 修复状态：Gather UB 上移已提交 `fa01c42`，待 batch4 验证；FlowMath 激活交接竞态尚未修复，已定位到 `ActivationTiles::columnReady/publish/prepare` 与 FC1→SwiGLU 可见性，作为下一轮最高优先级阻塞项。

## 5. 下一步

1. 修复 FlowMath/FC1→SwiGLU 交接竞态（S2/S3：rank41/rank43 `swiglu_int8` 错误而 `fc2_on_actual_input` 一致）：在 `ActivationTiles::columnReady/publish/prepare` 上补齐 FIX 完成、DDR 可见性、`V_S` 与 flag 发布顺序的严格证明，并用 `--accuracy-only --stage-check` 多次覆盖 BS60/P99、BS4 均衡、BS512 P99。
2. 修复 FlowNet/无 EarlyDispatch 的输入损坏（V3 rank59 `dispatch_int8` 16 元素，source rank9 token44）：逐 peer/QP 对比源/目的行与请求字节，检查 `packOutgoing`/`postNet`/`payload` 与 Gather 的 UB/队列生命周期，并用新协议字节 oracle 复核；在修复前 flow-net 不能作为回退。
3. 在正确性通过后，继续毫秒级候选：输入 GET/尾段重叠（E08/E09）、FC1/FC2 等待与标量轮询削减（PMU 显示 AIC scalar 57.5%）、Combine/Fold/P99 热点排程（E13/E14）、权重解码/供数（E04/E10）；并补 `G64_CHUNKS=16`、`--pmu Memory/L2Cache`、配对块 AB/BA/ABBA 与 6 个独立成对块决赛。
4. 结论：本轮无版本十格全过；`fa01c42` 的 Gather 行流水与 BS≤10 chunks=8 默认值已在可验证的格上带来明确阶段/端到端收益，但需先清除上述两条正确性阻塞，才能进入最终验收排名。

## 6. 复现命令（四节点同时执行）

```bash
export SHMEM_ROOT=/root/workspace/DeepEP-liquidgemm-a8w4/third-party/shmem/install/shmem
export MASTER_ADDR=2605:340:cd51:8c00:0:3225:9880:6ae2
export MASTER_PORT=<空闲端口> RUN_ID=<新目录名> NNODES=4
export NODE_RANK=0  # 其余节点 1/2/3
D=/root/workspace/DeepEP-ep64-opt/experiments/megamoe/liquid_g64   # fa01c42 隔离工作树
OUT=/root/workspace/megamoe-runs/$RUN_ID
# 默认候选（flow-early-dispatch，BS<=10 chunks=8，BS>=60 chunks=32）
G64_DEFER_SEND=1 bash "$D/run_pack42_ab.sh" flow-early-dispatch "$OUT" \
  --bs 4 10 60 448 512 --loads balanced p99 --capacity 512
# 已知回退候选（关闭 FlowMath/EarlyDispatch 的 flow-net）
G64_DEFER_SEND=1 bash "$D/run_pack42_ab.sh" flow-net "$OUT-net" \
  --bs 4 10 60 448 512 --loads balanced p99 --capacity 512
# 精度诊断（BS60/P99 与 BS448/P99）
G64_DEFER_SEND=1 bash "$D/run_pack42_ab.sh" flow-net "$OUT-sc" \
  --bs 60 448 --loads p99 --capacity 512 --accuracy-only --stage-check
```
