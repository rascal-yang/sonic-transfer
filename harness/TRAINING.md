# 从回放证据到训练读取

[严格训练清单与跨清单选样](EXPAND.md) 提供可直接读取的 strict.json、按源去重的扩充入口和第 550 条对比视频。

[单手重定向与同源示范选择](WASHER_SELECTION.md) 收录 3 条通过严格检查的替换版本、配对证据与第 0 条视频。

[接触复核与第 43 条提篮迁移](CONTACT_QUALITY.md) 包含本轮新增的训练示范、近似滑移与晚接触检查。推荐用 [ContactFrames](tools/contact_quality.py) 读取。

[training.json](training.json) 的 `train` 数组是按源去重、完成动作复查的训练入口，`excluded` 列出复查未通过的轨迹和重复轨迹。仅从 `train` 枚举。它合并了 [20261213_1651_multi_sonic_humano 的导出包](../../exports/sonic_transfer_v22_20261213_1651/index.json) 和 [后续各批索引](catalog.json)。保留每条的原始根目录和局部编号，不用复制大文件。复核区、纯运动、未认证和缺少导出复验的数据都不进入训练。记录中虽有源姿态和手令，执行属于重定向，不能当作从任务指令自主生成的证据。

## 按单侧动作偏差筛选

普通读取使用 TrainingFrames。精细操作可选择 [PrecisionFrames](tools/precision.py)，只从基础训练索引已通过的整条示范中筛选。新增导出、更新 training.json 或修改筛选脚本后重新运行以下离线检查。输入来源、轨迹、复验或索引哈希异常会中止生成。筛选使用固定版本的本地文件。

```bash
./flywheel precision
HF_HUB_OFFLINE=1 ./go tools/check_precision.py
```

```python
from tools.precision import PrecisionFrames

frames = PrecisionFrames()
example = frames[0]
```

[逐条结果](motion_audit.json) 包含所有基础训练条目和单独的复核分区。train 中 flags 为空才会进入 PrecisionFrames，不能直接枚举整个数组当作严格子集。使用 frames.rows 中的新 start、stop 和 flywheel_episode，原包与包内编号保留。源已被去重的其他成功版本不参与这个子集。review 不参与训练，缺少可比手部关节角时显示 hand_rad.unavailable。

在 65 帧准备后的源时窗逐帧比较，不作时间拉伸。按左右两侧分别计算骨盆坐标系中腕部位置、腕姿旋转角、7 个手臂关节及 7 个手指关节的帧内 RMS。两侧均须通过。额外限制是本次为精细任务选取的保守筛选参数，不改变原物理或训练验收。

| 指标 | P95 上限 | 峰值上限 |
|---|---:|---:|
| 腕部位置误差 | 8 cm | 16 cm |
| 腕姿误差 | 25° | 45° |
| 单臂关节 RMS | 0.20 rad | 沿用原始检查 |
| 单手关节 RMS | 0.40 rad | 沿用原始检查 |

抓瓶另外要求回放末 50 帧相对源末姿的瓶轴最大夹角不超过 15°，瓶心高度最大误差不超过 5 cm。按原始 25 Hz 时间戳对应的离散帧另算全窗轴向误差、绝对位置误差与扣除初始偏移后的位置误差作为诊断。目标轴向无法约束绕轴转动，不能据此认定适合精确倾倒。购物篮在基础集准入时已检查篮体倾角，因旧版物理复验曾通过而被重新排除的样本见 [RETAIL.md](RETAIL.md)。

截至 20261214_0552_replay_v22_check，基础集 43 条、26573 帧。31 条通过单侧检查，其中 4 条因抓瓶末姿误差被筛掉。严格子集 27 条、18011 帧，包含 HumanoidDojo 14 条（含[提购物篮](RETAIL.md) 1 条）、[SIMPLE-Teleop](FAUCET_CENTER.md) 6 条、LocoManiLab 3 条、[GRAIL](RECOVERY.md) 2 条和 [SIMPLE-MP 抓罐](MP_CAN.md) 2 条。两个索引均已逐条读取首、中、末帧，严格子集 81 个位置的图像、token、帧号及包内编号逐项匹配。6 个真机复核版本均隔离。

## 使用

在本目录执行以下命令。索引重建、读取回归和测试文件都不推进物理时间。

```bash
./flywheel index
HF_HUB_OFFLINE=1 ./go tools/dataset.py
./go tests/test_intake.py
./go tests/test_lifts.py
./go tests/test_marker_transfer.py
./go tests/test_harness.py
./go tests/test_carry.py
./go tests/test_carton.py
./go tests/test_cycle.py
./go tests/test_warehouse.py
./go tests/test_openhlm.py
./go tests/test_carton_support.py
./go tests/test_dojo_batch.py
./go tests/test_grail_batch.py
./go tests/test_simple_turn.py
./go tests/test_ranked.py
./go tests/test_recovery.py
```

用 [TrainingFrames](tools/dataset.py) 获取训练帧。环境需要工作区 HUMANO 的 LeRobot 和 PyAV。用根目录和单任务数据集路径定位原包，用包内 episode 和 frame_index 选取具体行。保留原始索引，在输出中额外提供连续的 flywheel_index 与 flywheel_episode。采样时间窗口时始终限制在本条记录的半开区间 `[start, stop)`。不要跨示范取连续动作。

```python
from tools.dataset import TrainingFrames

data = TrainingFrames()
for episode in data.rows:
    first = data[episode["start"]]
    assert first["action.motion_token"].shape == (64,)
    assert first["observation.images.ego_view"].shape == (3, 360, 640)
```

## 准入和适用范围

- [训练复核程序](tools/training.py) 读取原实验契约、场景和独立认证，关联导出物理复验的积分哈希。校验 Parquet 和 MP4 摘要，逐帧对照控制前状态。按最初的源 Parquet SHA-256 和积分轨迹双重去重。旧版部分任务指向控制带，程序继续回溯原始示范。同源抓罐优先保留通过逐侧严格门槛的版本，水龙头优先保留源时窗内达标者，其他条件相同时按发布顺序选取。重复数据不会增加权重。
- 旧版物理成功仍以当时的任务规则为准。新复查只加严源姿态保真度，无重模拟，不修改原实验记录。使用 [gates.py](gates.py) 以同一时钟、同一 65 帧准备段计算全身 29 关节、手指 14 关节、骨盆姿态、局部腕部及水平路径的误差。路径从源窗口首帧起算，整体站位偏移不在路径误差内。根部由足部里程计、腕部正运动学或固定站位估计，未获得真机世界定位。腕部只测位置。渲染使用重建几何，未做图像域一致性验证。
- 对 LocoManiLab 数据，核对 [记录格式版本](../../experiments/2026-12/13/20261213_1158_external_sonic10_transfer/g1_backend/g1_bridge/recording/features.py) 和 [STATE43_JOINT_NAMES](../../experiments/2026-12/13/20261213_1158_external_sonic10_transfer/g1_backend/g1_bridge/recording/g1_fk.py)。只读已核验版本 7、8、9。按关节名取 observation.state 的实测左右手，逐帧检查 29 个身体关节与原始参考一致。早期复验没有测这部分误差，本次补算可供训练筛选。
- [20261213_1702_humano_v22_roundtrip](../../experiments/2026-12/13/20261213_1702_humano_v22_roundtrip/) 证明此前导出的 7 条训练数据可独立执行。按当前误差门槛，HEFT 接近坐便器的关节 RMS 的 P95 为 0.227 rad，超过 0.19 rad，排除。原批次保留 3 条 SIMPLE MP 抓罐、1 条 SIMPLE Teleop 开烤箱和 LocoManiLab 的 SONIC 开盖。ALMI 先关后开由复核过铰链参数的新版替代。
- [开门复核](tools/review_washer.py) 用初态和导出轨迹复算门角及末秒稳定性。对接触力出现前的门体运动、达到开门角前缺少手部几何接触、其他身体部位碰门做额外筛查。有疑点的条目不供训练。按 50 Hz 做静态碰撞检测，无法穷尽 200 Hz 子步之间的接触，也不把几何接触比例当作开门力的贡献率。原物理验收仍使用四个子步的实际接触力。
- 输入数据变化或清单校验失败会停止读取。新增导出后重新建立索引，避免单独扫描 `exports` 目录时混入代理环境、超限样本和重复数据。使用示范仍需遵守各个来源的授权条件。
- [马克笔复核](tools/review_marker.py) 检查认证状态哈希、末段净空、物体与环境的接触和末帧拇指与其他指的同时接触。末 25 帧净空低于 3 厘米、出现非手部接触或末帧缺少上述夹持接触均排除。保留 `marker` 字段中的相对腕部位移和笔轴转角。它们是筛选精细任务的诊断值。当前 [20261214_0046_humano_replay](LIFTS.md) 只核验抓起。


### 抓笔样本的位置与握持

[抓笔补试](DOJO_TRANSFER.md) 后训练清单记录每条笔的 `marker.reset_delta_xy_m`、`reset_distance_m` 和 `original_local_xy`。核对实际首帧与冻结初态，仅允许笔的 XY 变化。需要保持重建初态时，只选 `r["marker"]["original_local_xy"]` 为真的抓笔条目。该标记不保证与原示范的房间布局一致。末半秒的相对腕部位移和轴向变化保存在 `final_0_5s_wrist_relative_COM_delta_m` 与 `final_0_5s_wrist_relative_axis_delta_deg`。加载时校验审核脚本版本，版本变化后用 `./flywheel index` 复查再读取。

### 纸箱支撑与倾角

[H01 实验记录](CARTON.md) 中的第 7 条进入训练清单。第 3 条独立复验成功，但最后一秒仍有上臂碰箱，训练入口排除。读取时核对每条纸箱记录的 carton.support、最大倾角和审核脚本哈希。只从训练清单枚举，避免误读保留的历史导出。

### 关盖再开

[铰链配置与视频](CYCLE.md) 列出了合格版本。关盖任务训练入口按编译后的铰链阻尼 0.5 和摩擦损失 0.6 检查，排除只用了原始 XML 默认值的历史轨迹。训练清单中的 cycle 包含来源分支、复验摘要、关盖起始帧、末段最低开度和接触证据。源内容相同而物理配置经过纠正时，先排除旧版再去重。catalog.json 的 new 与 duplicates 只用于追溯导出次序。

## 开门进仓库

[开门进仓库](WAREHOUSE.md) 的 warehouse 字段包含过门证据、手指接触帧和门角变化。使用 training.json 的 train 数组，排除手指闭合前已推开门且闭指时没有把手接触的历史导出。

## OpenHLM 复核

[红罐搬放与返回](OPENHLM.md) 的两个返程增益都通过了从导出数据重新执行的检查。它们来自同一条真机示范，仅保留在 review_catalog.json，geometry 字段包含额外接触和放置后稳定性。两个版本均缺少实测 Dex3 手指参考与实物场景参数，不参与训练。

## 抓瓶

[GRAIL 记录](GRAIL_RECOVERY.md) 中的瓶子 XY、起点 Y、右肘和右肩准备改动保存在每条记录的 `bottle` 字段。入库时独立核对末段对握、支撑、姿态与高度。需要原始摆位时按 `reset_xy_m` 和 `start_y_m` 筛选。

## 转水龙头

[SIMPLE 转水龙头](FAUCET.md) 在 `faucet` 字段记录实际接触、初始站位、腕部参考修正、达标时刻与角速度。对同一源示范的多个合格版本，优先选取示范窗内达标的版本，未通过复查的版本始终排除。
