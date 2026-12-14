# SONIC 1.0 跨数据集转换效率

[20261214_110317_64a355e2 批次报告](queues/20261214_110317_64a355e2/REPORT.md)记录本次实测。该批次的调度变更和交付分析单独存放。所有命令均以 sonic-transfer/harness 为工作目录。

## 新批次的默认入库规则

`autoqueue.py campaign` 默认使用 `physical_v1`，支持提篮、抓笔、开门、抱箱、转水龙头、抓瓶、抓罐和关盖再开。找到第一条完整通过原生物理任务的动作后即停止搜索，保存命令并从真实初态独立精确回放，再从导出的 HUMANO v2.2 文件复验。两次复验都须在时限内通过。近似场景、动作不完整、命令或状态不一致的记录不能入库。

额外的动作偏差、力和接触复核结果保留在 `quality`、`flags`、`strict_precheck` 和各任务明细中，告警本身不再阻止入库。报告中 `physical` 表示至少一次通过原生物理任务，`admitted` 表示实际入库。首批从原严格库继承已验证记录，随后从上次的 `physical.json` 继续。切换规则不会自动补录历史候选。

以下命令只预检或执行离线测试。集成测试使用本机已有的抓瓶记录，缺少该记录时跳过。

```bash
HF_HUB_OFFLINE=1 ./go autoqueue.py campaign
HF_HUB_OFFLINE=1 ./go autoqueue.py campaign --admission strict
HF_HUB_OFFLINE=1 ./go -m unittest discover -s tests -p 'test_physical*.py'
```

`--admission strict` 可为新批次启用旧规则。恢复批次沿用原配置，未声明策略的历史记录按严格模式处理。单任务入口保持原判据。

新批次结束后，`./go tools/finish_efficiency.py "$NEW_QUEUE"` 生成报告和增量包。全库用 `TrainingFrames("physical.json")` 显式读取，批次新增部分用 `TrainingFrames("$NEW_QUEUE/new_physical.json")` 读取，路径中的变量需先展开。解压增量包后在包目录中运行 `python3 prepare_index.py`，生成只指向包内记录的 `physical.json`。

## 查看历史严格批次的结果

```bash
Q=queues/20261214_110317_64a355e2
(cd "$Q" && sha256sum -c SHA256SUMS)
HF_HUB_OFFLINE=1 ./go -c 'from tools.dataset import TrainingFrames; import sys; d=TrainingFrames(sys.argv[1]); print(len(d.rows),len(d))' "$Q/new_strict.json"
```

- strict.json 使用全库绝对路径，new_strict.json 仅选中本批新增条目。二者都用旁边的 catalog.json 校验。打包数据只含新增的合格轨迹，解压后在包目录中运行 `python3 prepare_index.py` 生成适用于当前路径的 strict.json。
- trajectories.csv 的一行对应输入的一条源示范。raw_sha 用原文件字节去重。root 指向冻结实验，selected 指向入选试位，verification 指向独立文件复验，package 指向 HUMANO v2.2 发布目录。实验目录内保留控制接口、场景、来源、合同、运行时和审计证据。
- 对比视频和第一视角视频的原文件、实验目录浅层副本及哈希见 video_sources.json。training 只读严格索引。近似场景保存在独立复核分区。
- 失败分类反映搜索时观察到的现象，用于选择有限的候选调整。类别本身不能证明因果关系。GRAIL 放宽阈值的离线复算不参与训练选择。

## 调度与计时

执行 `./go autoqueue.py campaign` 只预检初始清单。加 `--run` 后才启动新批次，写入独立的 queues 目录。每批使用同一系统启动周期的单调时钟。总时限 10,800 秒，最后 900 秒停止派发并等待复验和全库索引。每条 600 秒包含初始化、搜索、独立回放、打包和文件复验，余下 60 秒时不再发起新尝试。准备和渲染时间分别统计。索引完成时间和额外交付时间分别见 finished.json 和 delivery.json。

新批次补充来源的入口为 tools/fetch_efficiency.py、tools/fetch_loco_more.py、tools/bottle_inventory.py 和 tools/normalize_campaign.py。已有冻结输入应复用原文件及哈希。tools/bulk_sources.py 构建输入，tools/bulk_screen.py 在隔离目录中预检，tools/extend_campaign.py 去重和排序。对新批次目录执行以下命令可在初始队列运行时加入一次补充清单并封存。

```bash
./go tools/bulk_screen.py "$NEW_QUEUE" mp grail loco
./go tools/extend_campaign.py "$NEW_QUEUE" --submit
```

常规批次可用 `./go autoqueue.py campaign --run --resume "$NEW_QUEUE"` 继承原时限和已用输入。以单条 result.json 作为结局，current.json 表示仍在处理，暂停时调度器会等待现有作业结束。已开始的中断案例单独记录。20261214_110317_64a355e2 有一次用户授权的来源调整，按 stop_grail.json 和 dispatch_amendment.json 只续派 SIMPLE-MP 与 LocoManiLab，保留已派发的全部作业及原时钟。此批已关闭后不再恢复。tools/continue_campaign.py 专用于该次变更。

## 验收和统计

SONIC 根据当次源姿态参考和实测根姿态编码动作。抓罐使用既有手臂修正和接触模板。这些是轨迹重定向。没有用示范全身 token 作为连续前缀或残差基底。每个新动作先在请求位生成，G 固定该动作的原精度 token 与手令。瓶、罐和笔改变物体 XY，其余任务调整机器人初始 XY。初次摆位最多 13 个点。局部修复最多 4 种参考，各自从原位重新生成和投影，每种最多 9 个摆位。单源至多 54 次，时间不足时提前结束。

进度可用 `./go tools/efficiency_report.py "$NEW_QUEUE"` 查看。运行期间 verified 仅代表已独立复验且文件回放通过。新模式在队列关闭时校验复验证据并生成 physical.json。旧模式集中执行 flywheel index、coverage 和 strict_index.py --check 后，`./go tools/efficiency_report.py "$NEW_QUEUE" --final` 从历史基线和当前严格索引计算增量，要求来源、回放轨迹、发布目录、时钟、模型和校验信息一致。每个来源的物理及严格成功率分母为该来源已结束的示范，包含超时和技术错误。吞吐量按本批实际索引完成时间及完整三小时预算分别报告。

本次的离线报告、归档和解包抽查由 tools/finish_efficiency.py 完成，报告源码见同批次 report_sources。打包后使用解压目录中的训练索引逐条读取首、中、末帧，并校验图像和动作维度。已交付目录不重复打包。
