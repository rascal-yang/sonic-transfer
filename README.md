# SONIC 1.0 跨数据集轨迹重定向

新批次默认采用 `physical_v1`。完整动作通过原生物理任务判据、独立精确回放和导出文件复验后即可入库。额外质量告警保留供筛选。预检、旧版模式和索引读取方法见[批量转换说明](harness/EFFICIENCY.md)。

此版本提供源码。运行依赖同一工作区的 cap-sim、HUMANO、模型、场景、原始示范、清单和既有索引。数据和实验记录单独保存。

## SIMPLE MP 单任务入口 v1.0.0

把 SIMPLE MP 的 G1 全身实测关节和 Dex3 手令转换为可在 MuJoCo 中执行并独立复验的 SONIC 1.0 动作。当前适配 **50 Hz、G1 29 自由度、双 Dex3、右手桌面抓 chips_can**。代码读取示范姿态和手令，没有训练或转换源控制器的网络权重。场景中保留桌子和干扰物，允许改变罐子的初始 XY。

## 使用

在本工作区执行下列命令。前三条只做检查或准备，不推进仿真。

```bash
cd sonic-transfer
./run.sh verify
./run.sh test
./run.sh prepare --episodes 215 216 --out "$(mktemp -d)/prepared"
```

完整迁移会新建实验目录，先冻结配置和依赖，再执行物理仿真、独立回放和审计。指定一个或多个编号，缺省为 215 和 216。

```bash
./run.sh run --episodes 215 216
./run.sh verify --archive ../experiments/2026-12/13/20261213_1417_simple_transfer_v1
```

使用新数据时运行 `./run.sh run --inputs /path/to/inputs --episodes 300 --rounds 3`，将路径和编号换成真实输入。目录下应有 `info.json`、`300.json` 和 `episode_000300.parquet`。单条 JSON 需保留原始 `length` 及字符串格式的 `environment_config`，内含 MP 任务标识、布局、机器人复位和物体资产。只支持目标为第一个自由物体、qpos 起始列 50、速度起始列 49 的该类场景。未适配的新任务会被拒绝。DLS 可选 1 至 3 轮，默认 216 为 2 轮，其余为 3 轮。新示范的参数没有经过验证。

### 依赖和数据边界

- 使用工作区的 `cap-sim/scripts/humano_python.sh`、`cap-sim/runtime/humano-cpu.json` 和 `HUMANO/src`。Python 3.10、MuJoCo 3.3.6、ORT 1.23.2、TensorRT 10.13.0.35、gear_sonic 0.1.0，另需 NumPy、SciPy、PyArrow。SONIC 模型版本为 1.0。三个 ONNX 会话均检查 CPU 提供方，运动生成用 encoder 和 decoder，不调用速度 planner。
- `SONIC_WORKSPACE` 默认是本目录的上一级。模型和机器人 XML 由 `CAP_SIM_HUMANO_ROOT` 指定，SIMPLE 碰撞网格由 `SIMPLE_ROOT` 指定，后者默认在工作区同级的 `Psi0/third_party/SIMPLE`。
- 原始数据为 [SIMPLE-decoupled-wbc-MP 固定版本](https://huggingface.co/datasets/USC-PSI-Lab/SIMPLE-decoupled-wbc-MP/tree/1f337278c9e8753c98c3c09cdb2bf16ad9d699a6)。缺省输入来自 [1317 原实验](../experiments/2026-12/13/20261213_1317_simple_left_clearance/QUALITY.md) 的 inputs。指定新输入后，执行不读取历史实验的轨迹、脚本或命令。默认 verify 和测试需要原实验记录。
- 源码包包含历史回归指纹和指标，未打包原数据、模型、网格、视频和仿真轨迹。解压到其他目录时设置 `SONIC_WORKSPACE` 指向现有工作区。

## 从示范到动作

|阶段|实现|关键约束|
|---|---|---|
|读取与建场景|[source.py](sonic_transfer/source.py)|按关节名重排 14 维手令并与实测手指核对。身体采用 29 维观测。MP 的 action 第 34 列按零起始计，是标志位。根部由支撑足里程计和复位朝向估计，假定骨盆横滚、俯仰为零。|
|姿态准备|[source.py](sonic_transfer/source.py)|高斯平滑身体关节，前置 65 帧，校准末端保持 50 帧。用右手命令范数首次超过 2.45 的时刻标记闭合。|
|在线控制|[encoding.py](sonic_transfer/encoding.py)、[simulation.py](sonic_transfer/simulation.py)|每 20 ms 用实测根部四元数及 10 个参考采样构造 mode0 输入，编码出 64 维 token。每帧执行 4 个 5 ms 物理步，手部 PD 为 1.5 和 0.1。|
|误差校准|[planning.py](sonic_transfer/planning.py)|按拇指、食指、中指的 0.5、0.25、0.25 权重估计指间中心。用实测雅可比做阻尼最小二乘校正，更新下一轮右臂参考。取闭合后第 11 帧附近 7 帧的中位数加上 XY 偏移 −1、+1 cm 得到 G6 校准位。|
|手型和避让|[planning.py](sonic_transfer/planning.py)|第一次闭合从闭合标记前 13 帧至后 12 帧。用实测腕轨迹建立模板。再于标记后 8 至 31 帧收紧，末端总保持 150 帧。左肩外展依次尝试 0.36、0.21、0.49 rad。|
|G 摆位|[pipeline.py](sonic_transfer/pipeline.py)|每个肩角先在线执行。完整动作未通过时，将模板中的罐心转换到当前实测腕坐标，取 12 帧投影的 XY 中位数。依次试中心、源位置、8 个 1 cm 邻位。只改罐子 XY，保持该轮 token 和手令原精度不变。|
|认证与读取|[quality.py](sonic_transfer/quality.py)、[evidence.py](sonic_transfer/evidence.py)|通过后另启进程，从真实初态重新初始化控制器与仿真器。比对指令、逐步积分状态、电机命令、轨迹、接触力和步数。首条认证通过即停止该示范。|

校准沿用 20261213_1307 和 20261213_1313 已选参数，省略此前的调参搜索。两次伸手即使只改变罐位，在线编码也可能因反馈产生不同 token。因此 G 和独立回放直接解码本轮产生的命令。源示范没有 SONIC token。

## 验收和复用

原示范末帧抬升至少 18 mm。额外观察 3 秒，最后 2 秒须持续抬升至少 20 mm、右手承力且罐体脱离支撑。最后 1 秒至少 40/50 帧拇指和对指承力，腕坐标系内罐心最大位移不超过 7.5 mm。末 300 ms 线速度和角速度峰值不超过 0.04 m/s 和 0.5 rad/s。左手不得出现计入统计的目标接触。单接触点不超过 0.1 N 时忽略。允许有限的右手碰桌，额外接触力上限 10 N。速度、加速度、脚滑、夹持峰值与自碰阈值见 `quality.LIMITS`。这些是当前项目筛选指标。

`run` 将结果保存在 `experiments/YYYY-MM/DD/YYYYMMDD_HHMM_simple_transfer_v1[_序号]/`。看 `REPORT.md` 和 `execution_audit.json` 检查回归，再看 `certified.json` 确认入库数量。进程正常结束只代表流程执行完成。自定义输入没有历史指纹时，回归差异为空不代表动作通过。失败保留摘要，技术异常单列。认证动作保留原精度命令和复验证据。

在同一 Python 环境使用扩增读取器。返回姿态、手令、腕指和物体轨迹、分组接触力与质量指标。原精度 token 只供独立复验，读取器不返回 token。

```python
from pathlib import Path
from sonic_transfer.evidence import load_accepted

run = Path("../experiments/2026-12/13/20261213_1417_simple_transfer_v1")
sample = load_accepted(run, 215)
print(sample["body_reference"].shape, sample["finger_targets"].shape)
print(sample["shift_m"], sample["settling"])
```

身体参考为 (T+1, 36)，每帧依次是世界坐标 xyz、wxyz、29 个身体关节角。手令为 (T, 14)，左手在前。实测状态为 T 个控制步后状态。源动作在控制序列中的区间为左闭右开 [65, T−150)。接触采样为 200 Hz。新数据集接入应核对采样率、观测语义、手指顺序、场景装配和任务判据，再决定是否沿用该抓罐校准过程。

## v1 回归记录

[20261213_1417_simple_transfer_v1](../experiments/2026-12/13/20261213_1417_simple_transfer_v1/REPORT.md) 于 2026-12-13T14:17:36.267+08:00 至 14:18:55.851+08:00 执行。墙钟 79.584 s，源参考准备 0.979 s，在线规划耗时未知，仿真计算 69.492 s，未渲染。两条示范的 32 次正式试位均与 20261213_1317_simple_left_clearance 的 [回归指纹](sonic_transfer/baseline.json) 一致。校准与独立复验另计。早期 1307 的地面接触分类存在错误，校准沿用修正后的分类，不复现旧评分。

|示范|校准轮数|通过项|相对源位置 XY 偏移 mm|末帧抬升 mm|末秒最大滑移 mm|
|---|---:|---|---:|---:|---:|
|215|3|s1_G03|−17.36，−1.87|57.28|6.984|
|216|2|s1_G03|−16.11，+4.48|57.36|7.077|

两条都在 G 调整后通过，源位置对应的 s1_G01 均没有通过。末段滑移接近 7.5 mm 上限。结果不能说明换物体、延长持握、行走搬运或实机执行也能通过。

## 多任务与 HUMANO 格式

后续的 [多任务迁移代码](multi/README.md) 和 [HUMANO v2.2 数据目录](../exports/sonic_transfer_v22_20261213_1651/README.md) 单独维护。上文 v1 抓罐回归的配置和结论保持原范围。
