# 跨清单选样和严格训练集

[严格清单](strict.json) 与 ContactFrames 使用同一批示范，按源去重，只收录训练分区。清单复用各 HUMANO v2.2 数据包里的视频和 Parquet，保留包内编号、原数据哈希、复验目录与审计哈希。训练前先运行核对，任何材料变化都应重建后再读。

```bash
HF_HUB_OFFLINE=1 ./go tools/strict_index.py --check
HF_HUB_OFFLINE=1 ./go tools/check_contact_quality.py
```

```python
from tools.dataset import TrainingFrames

data = TrainingFrames("strict.json")
for row in data.rows:
    sample = data[row["start"]]
    print(row["source_id"], row["frames"], sample["action.motion_token"].shape)
```

行内 start 包含、stop 不含，均为全局帧号。faucet_timing 只对水龙头任务有值，first_native_tick 是首次手柄角度绝对值超过 0.7 rad 的控制帧号，source_stop_exclusive 是源窗口结束后的第一帧。若要求在演示时窗内完成转动，可只取 during_source 为真的水龙头条目。收尾阶段仍执行 SONIC 和手令，沿用物理及动作门槛。索引重建通过 `./flywheel index`，严格视图单独重建用 `./go tools/strict_index.py`。后者验证已存在的训练索引、逐侧运动和接触记录以及逐条回放证据，不会启动物理。

## 选样

```bash
./go tools/expand.py --count 4 simple:balanced O03 H01 I04 grail:bottle simple:faucet
./go tools/expand.py --count 4 O03 --run
```

第一行只列出候选。第二行执行下一批，重复执行会继续取后续示范。每类最多取 count 条，按参数顺序分配重叠源，保留各自清单原始排名。每段连续排名独立冻结，使用原任务的重定向和验收流程。沿用 ranked 的串行提交锁。已通过执行审核的批次无论成败均保留在历史中，已冻结却未完成审核的源暂时跳过。技术错误须查原记录，不能按普通失败计数。若明确要在同一来源做配对实验，使用原有 `flywheel run` 入口。

范围为工作区中带 experiment.json 的 humano_replay 批次，身份按源文件 SHA-256 判定。不同编码的相同动作仍可能漏重。直接 run 入口不共享选样锁，避免并发提交相同源。新入口在冻结时再查历史，写入 first_exposure，逐条核对排名、选择器、源哈希和本批控制输入。选样基于运动相似度，结果不能用于估算全库成功率。GRAIL 当前排序清单已试完，继续扩充需要新输入。

## 20261214_0712_humano_replay

[实验记录](../../experiments/2026-12/14/20261214_0712_humano_replay/REPORT.md) · [导出包](../../exports/flywheel_v22_20261214_0712/train/external/G1WholebodyOpenFaucetTeleop/) · [第 550 条对比视频](../../experiments/2026-12/14/20261214_0712_humano_replay/20261214_0712_第550条转水龙头原动作与SONIC对比.mp4) · [视频来源和哈希](../../experiments/2026-12/14/20261214_0712_humano_replay/comparison_video_sources.json)

先用原有 ranked 入口执行 SIMPLE-Teleop 的 balanced 排名 17–28，核对过 12 条均未在先前审核记录中出现。固定 [0520 自动腕位方法](FAUCET_CENTER.md)，读取示范姿态和手令做重定向。用离线 IK 调整右臂参考，HUMANO G1 Dex3、SONIC 1.0 CPU mode0 在线编码，原始全身 token 复制、混合均为 0 帧。50 Hz 控制，200 Hz 物理。G 用实测轨迹投影，只改机器人初始 XY，保留当次编码和手令。153 次执行中 18 次完成任务、22 次基础动作合格、2 次同时通过并独立认证。第 572 条另有一个重叠初态未执行。第 569、572 条合计 9 次完成物理任务，均未同时通过动作验收。

|示范|包内编号|帧数|手柄末角 rad|手指接触期间净转角 rad|右腕 P95 cm|右手关节 P95 rad|首次过阈值 / 源结束帧（不含）|
|---|---:|---:|---:|---:|---:|---:|---|
|550|0|408|0.961|0.846|4.59|0.272|369 / 373|
|556|1|329|0.791|0.791|3.96|0.277|298 / 294|

两条均有活动件受力，几何检查未发现其他机器人部位代为推动。末 15 帧转角绝对值均大于 0.7 rad。第 550 条机器人起点相对源重建位置移动 +13.4、+12.3 cm，全程根部路径误差 P95 为 25.36 cm，适用于操作学习，使用绝对路径时保留偏移。第 556 条在保持段第 5 帧达标，时序敏感训练可按上述字段排除。两者均通过导出后真初态精确回放。批量命令的外层会话返回 143，日志已写出 contact audit 和目录汇总。事后单独核验已完成的实验合同、导出复验、严格清单及样本读取。

2026-12-14 UTC+08:00。20261214_0712_humano_replay 起止 07:12:41.226–07:16:26.562，准备及冻结 40.849 秒，模拟及复核 184.486 秒，批内渲染 0 秒，总计 225.335 秒。20261214_0716_replay_v22_check 起止 07:16:34.914–07:16:43.820，规划 0 秒，预检 4.130 秒，仿真 2.457 秒，渲染 0 秒，总计 8.906 秒。另行制作第 550 条对比视频，07:16:43.307–07:16:53.335，渲染及校验合计 10.028 秒，分项未知。与复验有重叠。

## 20261214_0718_humano_replay

使用新入口选出 O03 排名 5–8 的第 37、22、35、26 条，[冻结记录](../../experiments/2026-12/14/20261214_0718_humano_replay/experiment.json) 包含 first_exposure。沿用第 7 条的 [gentle 抓笔方法](DOJO_TRANSFER.md)。以各自源姿态和手令重定向，沿用 30% 初段减力、握持及抬升参考。每条先执行原位，再根据实测轨迹只调整笔的 XY，保持本条新编码的命令。56 次试位全部完成，28 次通过基础动作检查。全部试位均未满足末段连续 25 帧离桌 3 cm 并持有的要求。

- 第 37 和 22 条原位手指对桌面冲击分别达到 10.12 和 78.23 N，各 14 次全部超过外部碰撞门槛。只移动笔无法消除早期桌面接触。
- 第 35 和 26 条各 14 次动作检查通过，未形成抬升。第 35 条单次最多有 20 帧接触，第 26 条全部零接触。无认证、无导出。

[实验报告](../../experiments/2026-12/14/20261214_0718_humano_replay/REPORT.md) 起止 2026-12-14 07:18:53.667–07:20:40.316 UTC+08:00。准备及冻结 8.364 秒，仿真及复核 98.285 秒，渲染 0 秒，总计 106.649 秒。

[两批逐条证据](expansion_0712_0718.json) 可用下列命令重新生成。统计包含实际执行、初态重叠排除、物理达标、基础动作通过、当次同时通过、认证和当前清单状态。重新选取同源版本后，按最新清单报告。

```bash
python3 -B tools/expansion_report.py ../../experiments/2026-12/14/20261214_{0712,0718}_humano_replay
```
