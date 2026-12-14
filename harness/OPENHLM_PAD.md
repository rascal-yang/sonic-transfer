# OpenHLM 第 32 条红罐搬放与返程

[红罐落垫与 HIW 入桶复核](PROXY_CLEARANCE.md) 汇总两个通过独立回放的红罐版本和九次入桶后的质量否决。

全部使用同一条 HLM-12 实机示范，按原始文件去重。HUMANO G1 Dex3，SONIC 1.0 CPU，50 Hz，mode0。允许读取源关节姿态做轨迹重定向，未复制或混入原始全身 token。V2 腿部规划从第 1270 帧开始。双指开度映射到 Dex3，桌面和罐子由局部重建得到。没有可比的源 Dex3 手指数据，所有结果仅供复核。

## 结果

[20261214_0607_humano_replay 真机与 SONIC 1.0 对比](../../experiments/2026-12/14/20261214_0607_humano_replay/20261214_0607_红罐搬放真机与SONIC对比.mp4) · [复核包](../../exports/review_v22_20261214_0607/index.json) · [导出复验](../../experiments/2026-12/14/20261214_0608_replay_v22_check/REPORT.md)

10 个配置共 114 次物理尝试，另计独立回放和导出复验。12 次达到任务判据，10 次碰撞等指标超限。edge30、edge34 在各自的第一次执行通过，独立复验与导出复验均为 2/2。两个版本按同一源文件去重，新增训练示范 0 条。视频选 edge30，其返程终点距起点 15.1 cm，edge34 为 20.8 cm。相对历史 route115 原位的 8.1 cm 更远。末段最小垫边余量由 2.53 cm 减至 0.95 cm。跨阶段结果有多项差异，不能归因于某一个参数。

[逐帧接触检查](openhlm_pad_contact.json) 显示 edge30 和 edge34 都在第 984 帧首次触垫，第 1168 帧发出松手命令。中间含首尾 185 帧，184 帧有垫面接触。在相邻帧均接触时累计罐心 XY 路程为 6.80 cm，初触至松手净位移 5.15 cm，route115 分别为 4.03 和 3.62 cm。罐心变化可能包含转动，无法单凭这一项区分滑动和滚动。松手 45 帧后至终态共 460 帧均稳定，未再接触机器人。搬运中抬高的 240 帧均有对指几何接触，整段右腕偏航连杆接触罐体 183 帧。缺少实机罐体真值，不能推断源动作具有相同的物体运动和受力。

## 原位与试位

原位结果和同一命令的 G 试位分开统计。下表前五个数值列取原位执行。右腕误差使用原示范完整有效帧、骨盆系、P95。晚接触从松手后第 45 帧起按右手对罐子接触力超过 0.1 N 的控制帧计。首批只记录合并判据，结合末次对指时刻和垫内对指帧数推断下限。末段余量为最后 50 帧中包含倾斜投影的最小余量。最后两列含 G。

| 实验 ID | 配置 | 右腕 cm | 垫内对指帧 | 晚接触帧 | 余量 cm | 外部碰撞峰值 N | 任务通过/执行 | 独立认证 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 20261214_0600_humano_replay_03 | [pad75](../../experiments/2026-12/14/20261214_0600_humano_replay_03/cases/openhlm_redcan-32-pad75/try00/result.json) | 6.286 | 40 | 0 | -5.57 | 469.5 | 0/14 | 无 |
| 20261214_0600_humano_replay_03 | [pad85](../../experiments/2026-12/14/20261214_0600_humano_replay_03/cases/openhlm_redcan-32-pad85/try00/result.json) | 7.302 | 39 | >=1 | 0.66 | 0.0 | 0/14 | 无 |
| 20261214_0602_humano_replay | [pad88](../../experiments/2026-12/14/20261214_0602_humano_replay/cases/openhlm_redcan-32-pad88/try00/result.json) | 7.544 | 37 | 9 | 1.56 | 198.3 | 0/14 | 无 |
| 20261214_0602_humano_replay | [pad90](../../experiments/2026-12/14/20261214_0602_humano_replay/cases/openhlm_redcan-32-pad90/try00/result.json) | 7.637 | 37 | 7 | 1.66 | 220.6 | 0/14 | 无 |
| 20261214_0604_humano_replay | [clear18](../../experiments/2026-12/14/20261214_0604_humano_replay/cases/openhlm_redcan-32-clear18/try00/result.json) | 7.377 | 39 | 8 | -33.23 | 175.5 | 0/14 | 无 |
| 20261214_0604_humano_replay | [clear32](../../experiments/2026-12/14/20261214_0604_humano_replay/cases/openhlm_redcan-32-clear32/try00/result.json) | 7.4 | 39 | 6 | 0.79 | 199.5 | 0/14 | 无 |
| 20261214_0606_humano_replay | [out18](../../experiments/2026-12/14/20261214_0606_humano_replay/cases/openhlm_redcan-32-out18/try00/result.json) | 7.265 | 39 | 0 | -8.17 | 328.3 | 0/14 | 无 |
| 20261214_0606_humano_replay | [out32](../../experiments/2026-12/14/20261214_0606_humano_replay/cases/openhlm_redcan-32-out32/try00/result.json) | 7.263 | 38 | 0 | 0.95 | 194.2 | 10/14 | 无 |
| 20261214_0607_humano_replay | [edge30](../../experiments/2026-12/14/20261214_0607_humano_replay/cases/openhlm_redcan-32-edge30/try00/result.json) | 7.263 | 38 | 0 | 0.95 | 0.0 | 1/1 | [try00](../../experiments/2026-12/14/20261214_0607_humano_replay/cases/openhlm_redcan-32-edge30/try00/replay.json) |
| 20261214_0607_humano_replay | [edge34](../../experiments/2026-12/14/20261214_0607_humano_replay/cases/openhlm_redcan-32-edge34/try00/result.json) | 7.263 | 38 | 0 | 0.95 | 0.0 | 1/1 | [try00](../../experiments/2026-12/14/20261214_0607_humano_replay/cases/openhlm_redcan-32-edge34/try00/replay.json) |

## 配对关系与验收

1. pad 组配对 20261214_0305_humano_replay 的 route115 原位认证版本。保持高度、旋转和返程参数，只缩放右腕朝垫中心的平移。基线右腕 P95 为 8.99 cm，超过 8 cm 的严格门槛。
2. clear 和 out 分别以 20261214_0600_humano_replay_03 的 pad85 为对照。只在松手后第 5 至 97 帧对右腕参考新增平滑偏移。clear 沿世界 Z，out 沿水平单位向量 (0.8, −0.6)，数值为毫米。执行器可预览未来参考，实际状态可能提前分化。
3. edge 以 20261214_0606_humano_replay 的 out32 为对照。保持原始输入、手令、场景和重置不变，调整返程规划的目标离桌边距离，单位为厘米。对照为 26 cm。

每个版本都检查原位，失败后固定实际生成的完整 token 和手令，仅试位罐子的初始 XY。任务通过包括抓起、搬运、释放、稳定支撑、返程和终速。还须通过碰撞与动作质量检查、双侧腕位和转角及臂部误差门槛，再从真实初态独立精确重放。通过物理任务不能替代这些条件。

[逐配置指标](openhlm_pad_results.json) · [只读复核脚本](tools/pad_stats.py) · [动作门槛](tools/precision.py)

## 运行记录

- [20261214_0305_humano_replay](../../experiments/2026-12/14/20261214_0305_humano_replay/REPORT.md)　2026-12-14T03:05:12.830+08:00 至 2026-12-14T03:06:40.325+08:00。准备和冻结 7.34 秒，模拟和复验 80.16 秒，渲染 0 秒，总计 87.50 秒。
- [20261214_0600_humano_replay_03](../../experiments/2026-12/14/20261214_0600_humano_replay_03/REPORT.md)　2026-12-14T06:00:50.908+08:00 至 2026-12-14T06:02:31.640+08:00。准备和冻结 8.59 秒，模拟和复验 92.14 秒，渲染 0 秒，总计 100.73 秒。
- [20261214_0602_humano_replay](../../experiments/2026-12/14/20261214_0602_humano_replay/REPORT.md)　2026-12-14T06:02:39.546+08:00 至 2026-12-14T06:04:20.316+08:00。准备和冻结 8.59 秒，模拟和复验 92.18 秒，渲染 0 秒，总计 100.77 秒。
- [20261214_0604_humano_replay](../../experiments/2026-12/14/20261214_0604_humano_replay/REPORT.md)　2026-12-14T06:04:36.008+08:00 至 2026-12-14T06:06:15.621+08:00。准备和冻结 7.42 秒，模拟和复验 92.19 秒，渲染 0 秒，总计 99.61 秒。
- [20261214_0606_humano_replay](../../experiments/2026-12/14/20261214_0606_humano_replay/REPORT.md)　2026-12-14T06:06:16.521+08:00 至 2026-12-14T06:07:58.925+08:00。准备和冻结 7.45 秒，模拟和复验 94.96 秒，渲染 0 秒，总计 102.40 秒。
- [20261214_0607_humano_replay](../../experiments/2026-12/14/20261214_0607_humano_replay/REPORT.md)　2026-12-14T06:07:59.819+08:00 至 2026-12-14T06:08:34.375+08:00。准备和冻结 7.45 秒，模拟和复验 27.10 秒，渲染 0 秒，总计 34.56 秒。
- [20261214_0600_humano_replay](../../experiments/2026-12/14/20261214_0600_humano_replay/technical_error.json)　2026-12-14T06:00:04.426+08:00 至 2026-12-14T06:00:09.791+08:00。跨批次引用的哈希来源定位错误，冻结前停止，准备与总计 5.365 秒，模拟和渲染 0 秒。已修复，未计作任务失败。
- [20261214_0600_humano_replay_02](../../experiments/2026-12/14/20261214_0600_humano_replay_02/technical_error.json)　2026-12-14T06:00:32.764+08:00 至 2026-12-14T06:00:38.032+08:00。数组相等比较得到非标量，冻结前停止，准备与总计 5.268 秒，模拟和渲染 0 秒。已修复，未计作任务失败。

- [20261214_0608_replay_v22_check](../../experiments/2026-12/14/20261214_0608_replay_v22_check/REPORT.md)　2026-12-14T06:08:48.229+08:00 至 2026-12-14T06:09:05.438+08:00。预检 4.21 秒，模拟 10.85 秒，规划与渲染 0 秒，总计 17.21 秒。
- [20261214_0607_humano_replay 对比视频索引](../../experiments/2026-12/14/20261214_0607_humano_replay/comparison_video_sources.json)　2026-12-14T06:08:41.247+08:00 至 2026-12-14T06:09:18.686+08:00。对比渲染和验证共 37.44 秒，无规划和模拟。H.264，1600×900，50 fps，1672 帧，33.44 秒，12,082,693 字节。原片按名义时钟取帧，准备和收尾分别定格 65 和 35 帧。
- [离线接触检查](tools/pad_contact.py)　2026-12-14T06:10:03.796+08:00 至 2026-12-14T06:10:05.534+08:00。总计 1.738 秒，无规划、模拟或渲染。

## 复核方式

在本目录执行以下命令，读取已有记录，不启动物理试验。

```bash
./go tools/pad_contact.py
python3 -B tools/pad_stats.py ../../experiments/2026-12/14/20261214_0607_humano_replay
./go tests/test_openhlm_pad.py
```

新回放沿用统一入口，例如 `./flywheel run openhlm:redcan-32-edge30 openhlm:redcan-32-edge34`。此处的参数仅适用于第 32 条已配准的示范。其他示范需要按接触位置重新估算放置修正和撤手方向。
