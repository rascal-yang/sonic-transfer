# 多任务数据迁移与 HUMANO v2.2 导出

工作区使用 `sonic-transfer/multi/go`，复用上一级控制器与 CPU 运行环境。已交付的 [数据说明](../../exports/sonic_transfer_v22_20261213_1651/README.md) 包括训练目录、帧数、来源与验收限制。

|入口|职责|
|---|---|
|sources.py、inspect_inputs.py|从 SIMPLE Teleop、LocoManiLab 与 OpenHLM 已核对的参考生成初态和关节姿态。MP 仍用上一级 v1。|
|campaign.py、physics.py|20261213_1651_multi_sonic_humano 首批冻结、姿态在线编码、固定命令试位、接触审核、独立回放。|
|recovery.py|20261213_1652_teleop_hand_xy 复用相同输入、场景和质量门槛，单独测试右手幅度，随后搜索机器人 XY。|
|vision.py|按 pre-control 状态渲染，调用 FFmpeg 和 ffprobe 核验实际视频。camera.py 为归档的早期镜头检查脚本。|
|export_v22.py|按任务、资格分目录，写入 Parquet、LeRobot 元数据、SONIC 快照、视频和可移动场景。|
|check_v22.py、validate_export.py|前者 native 子命令验证标准读取，后者为物理审计建立独立冻结记录。|
|audit_delivery.py|汇总每次尝试、视频来源和导出验证证据。|

在当前目录做只读输入核对可用 `./go inspect_inputs.py`。按相同流程重新导出到新路径时，先使用已生成的两个批次，运行下列命令。不会重跑轨迹搜索。

```bash
day=../../experiments/2026-12/13
out="$(mktemp -d)/humano_v22"
./go export_v22.py "$out" "$(realpath "$day/20261213_1651_multi_sonic_humano")" "$(realpath "$day/20261213_1652_teleop_hand_xy")"
HF_HUB_OFFLINE=1 ./go check_v22.py "$out" native
```

真正的物理复验使用 `./go validate_export.py "$out"`，会建立新实验。该实现按本工作区冻结的来源追溯，依赖原始证据及模型。新增任务需要在 sources.py 编写适配，明确物体关节含义和目标判据，按 physics.py 的任务分支加入接触与持续时间检查，更新冻结配置及导出映射。不得把能回放的失败样本直接计入训练。
