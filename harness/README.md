# HUMANO 跨数据源回放

新批次默认按物理任务成功入库，详见[批量转换说明](EFFICIENCY.md)。独立回放和文件复验仍须通过。新库使用 `physical.json`，历史批次沿用冻结的判据和索引。

[提篮批量迁移与扶瓶分段复核](BASKET_RANK.md) 包含 R02 按源去重入口及本轮 128 次试位的排除依据。

[开门第 49 条与扶瓶滑移](SURFACE_DRIFT.md) 记录固定命令后 3 毫米试位的对照、原片视频与扶瓶排除证据。

[扶正洗手液瓶的首次独立回放及同步视频](SOAP_TRANSFER.md) 记录成功复验及台面滑移超限的分段证据。

[Dojo 扶正洗手液瓶](SOAP.md) 记录原台面承重判据、两条示范和碰撞超限的排除证据。

[第 591 条转水龙头与跨示范复核](FAUCET_TRANSFER.md) 收录接近动作迁移、手指修正与原片对比。

[开门进仓库第 21 条与水龙头第 581 条](TRANSFER_0845.md) 包含两条新示范、握把接触分解和准备段修正。

[HIW-500 抓瓶入桶与跨夹爪时序复核](HIW_ALIGNMENT.md) 记录配对实验、真机对比视频和训练排除原因。

[抓袋投放与左臂误差复核](BAG_ARM.md) 记录 84 次试位、稳定性与贴壁判据。

运行 `./flywheel coverage` 重新核对[各来源覆盖与排除原因](coverage.json)。统计包括去重后的基础候选，以及复核区所有版本。复核区同一原始文件的不同版本单独保留，sources 按原始文件哈希去重。通过 `./go tools/flywheel_coverage.py --check` 识别过期快照。旧版严格流程读取 [strict.json](strict.json)。

[GRAIL 闭指时长与持握力度](GRAIL_CLOSURE.md) 收录新增的啤酒瓶示范、全身对比视频和其余候选的排除证据。

[GRAIL 抓瓶接触点迁移](GRAIL_SURFACE.md) 记录五条示范的 70 次执行、持瓶帧数和滑落证据。

[抓笔接触窗口、下探修正与末帧复核](MARKER_RECOVERY.md) 收录第 26 条成功示范和第 35 条排除证据。

[严格训练清单与跨清单选样](EXPAND.md) 提供可直接读取的 strict.json、按源去重的扩充入口和第 550 条对比视频。

[开门进仓库扩充与两条对比视频](WAREHOUSE_TRANSFER.md) 记录右手重定向、异例验证和入库结果。

[单手重定向与同源示范选择](WASHER_SELECTION.md) 收录 3 条通过严格检查的替换版本、配对证据与第 0 条视频。

[HIW-500 抓瓶入桶与松手时机](HIW_TIMING.md) 包含动作和物理同时达标的回放、同步视频、接触警告及复核包。

[红罐落垫与 HIW 入桶复核](PROXY_CLEARANCE.md) 汇总两个通过独立回放的红罐版本和九次入桶后的质量否决。

[接触复核与第 43 条提篮迁移](CONTACT_QUALITY.md) 包含本轮新增的训练示范、近似滑移与晚接触检查。推荐用 [ContactFrames](tools/contact_quality.py) 读取。

[OpenHLM 红罐搬放与返程复核](OPENHLM_PAD.md) 记录第 32 条示范的新版本、对比视频和接触位移。两种返程设置通过独立复验，保留在复核区。

[HumanoidDojo R02 提购物篮](RETAIL.md) 收录第 48 条，附第 34 条倾角超限的排除证据和两段同步对比。

[水龙头动作保真与新示范复验](FAUCET_CENTER.md) 包含手腕起点选择、右手对照与第 554 条对比视频。精细操作训练推荐使用 [PrecisionFrames](TRAINING.md)。

[HumanoidDojo H01 第 5–12 名和接触分流](CARTON_BATCH.md) 记录 8 条新示范、210 次试位和未入库原因。

[抓罐 215 和 217 原动作对比](MP_CAN.md) 包含单侧动作筛选、物理复验和 216 的失败原因。

[按失败证据调整站位与物体姿态](RECOVERY.md) 包含固定初态对照、预读检查和两段原动作对比。训练可选 [逐侧严格筛选](TRAINING.md)。

[统一批量入口与两批新示范](RANKED.md) 覆盖 HumanoidDojo、SIMPLE 水龙头和 GRAIL 抓瓶，附原动作对比、动作偏差与筛选记录。

[SIMPLE 转水龙头与原片对比](FAUCET.md) 记录了按活动件预测站位、右腕横移与手掌网格复核。两版通过，按示范去重后新增一条。

[GRAIL 抓瓶与四条原动作对比](GRAIL_RECOVERY.md) 记录了按碰撞部位调整准备动作、固定命令试位和末秒对握复核。

[第 47 条抱箱补试与对照视频](CARTON_SUPPORT.md) 记录了两版精确回放、末段支撑与姿态核查。按源去重后新增一条。

输入是带时间戳的 G1 示范、物理场景和明确的任务判据。输出是从训练文件重新执行过的 HUMANO v2.2 数据，以及逐次尝试的证据。方法属于**轨迹重定向**。程序可以看示范姿态和手指命令，不能据此宣称学会了任务策略。

[抓袋投放复核与视频](CARRY.md) 记录了同一示范不同版本的任务结果、袋口方向和额外接触。复核区不参与训练。

[双手抬箱与视频](CARTON.md) 说明 H01 的相位对齐、试位和支撑接触检查。使用 `dojo:H01-<编号>-transfer` 迁移其他 H01 示范。

[关盖再开与原片对比](CYCLE.md) 记录了 LocoManiLab 的运行时铰链参数、碰撞处理与独立复验。仅从训练清单读取合格版本。

[开门进仓库与原片对比](WAREHOUSE.md) 记录了 HumanoidDojo I04 的实测闭指时序、全身通过和末段站稳检查。

[OpenHLM 红罐搬放与返回](OPENHLM.md) 包含实机头部、腕部与 SONIC 对比视频，记录夹爪到 Dex3、放置和返程的控制。只进入复核分区。

[按接触阶段批量迁移](DOJO_BATCH.md) 提供抓笔、抱箱和进仓库的示范排序、冻结、物理回放与逐条核查入口。

## 训练读取

使用 [training.json](training.json) 的 train 数组或 [TrainingFrames](tools/dataset.py)。[统一训练说明](TRAINING.md) 包含历史认证、实测手指复核、跨批次去重和加载用法。`catalog.json` 保留各批的导出审核信息，用于追溯新增和重复来源。训练清单还要经过跨版本动作复查。复核区单独存放。

## 工作区入口

在本目录执行。当前依赖工作区的 HUMANO、原始数据缓存和历史基线。可移植的是导出的训练数据。以下第一、二条命令不积分物理，后两条分别启动新批次和单独的导出验证。

```bash
./go tests/test_harness.py
./flywheel index
./flywheel run dojo:H04-2 dojo:H04-5
./flywheel publish "$ABSOLUTE_EXPERIMENT_PATH"
```

运行命令会冻结新批次、生成控制、测量任务和动作、独立复验、渲染、导出、读取并用导出文件复跑。没有合格记录时不会创建训练包。最后一条适用于已经完成物理认证、还没有导出过的批次。执行时保持冻结的入口文件不变，源代码或输入漂移会阻止执行。历史实现见对应实验的 snapshot。

| 输入选择器 | 已实现的转换 | 局限 |
|---|---|---|
| `mp:can-215-roll11-p10`、`mp:can-217-roll11-p15` | 复用已校准姿态与手令，重新在线编码，按接触试位 | 仅支持 215 至 217，216 未通过严格筛选 |
| `dojo:R02-<编号>-bar`、`dojo:R02-48-opening` | 提购物篮。公开 R02 对应运行时 R03，局部柜台和带铰链提手的 R08 篮体 | 复核右手指受力、整篮净空、持稳、运动和倾角。按源去重 |
| `dojo:H04-0` 至 `dojo:H04-49` | 洗衣机门，主数据公开 H04 对应运行时 H07 | 从重力估计俯仰与横滚，从脚底里程计估计航向和位移。使用官方局部碰撞场景，没有逐示范完整重置或全部房间装饰 |
| `dojo:O03-0` 至 `dojo:O03-15` 已实测不同版本 | 从桌面抓马克笔，公开 O03 对应运行时 O02 | 仅导入 O01 桌子和 O11 马克笔，检查两个碰撞盒底部超过桌面 3 厘米、无其他支撑、末段持续 25 帧手指接触 |
| `dojo:H01-0`、7、11、14 已实测 | 双臂抱起纸箱 | 同上，纸箱和桌面来自场景 XML，机器人出生位为几何估计 |
| `loco:almi-stable`、`loco:sonic-stable`、`loco:heft-stable` | 马桶盖先关后开，姿态和手指目标从相应版本读取 | 该任务以站立操作为主，根部参考 XY 固定，训练复核按记录版本和关节名读取实测手指 |
| `grail:alcohol_0__001` 等 | 25 Hz GRAIL pickup_table，插值到 50 Hz，使用源闭指事件居中的 12 帧三次曲线和 75% 右手幅度。USD 凸包与运行时 0.1 kg 质量 | 核验了 alcohol_0、alcohol_7、bottled_water_1、beer_6 四种瓶型。只支持右手一次闭指，左手持续打开 |
| `grail:alcohol_0__002-g73` | 从 75% 改到 73%，不调整闭指时刻 | 对照 20261213_2037_humano_replay |
| `grail:alcohol_0__001-y03` | 向桌外移动机器人起点和参考路径 3 cm，手令不变 | 另加 `-g80` 时与 20261213_2046_humano_replay 的同起点比较，只变闭指幅度 |
| `sample:trash` 或 `sample:trash_wbc` | mncai 的 1.1 实机示范 0，重新编码身体，分别使用 teleop 或按关节名读取 action.wbc 并裁剪手指目标 | 实物袋子与垃圾桶缺少几何标定，使用刚体近似场景。禁止直接导入训练 |
| `sample:hiw` | HIW-500 Picking-Trash-To-Rubbish-Bin 第 8 条，从 MCAP 读实测 29 关节、IMU、里程计，按时间插值，实测 Dex1 开度映射为左 Dex3 开合 | 末端和场景均为近似。禁止直接导入训练 |
| `openhlm:redcan-32-route115` | 实机红罐搬到橙垫后转身走回。按原始姿态重定向，放置用腕部 IK，返程用 V2 规划与 mode0 编码 | 仅复核。支持 1、32、36 的基础转换，第 32 条已核对完整修正链 |
| `dojo:I04-0-reset` | 用手开门进入仓库，公开 I04 对应运行时 I06 | 通过整身过门和抓握相位复核的版本才进入训练 |
| RoboHome | 暂无官方 G1 示范可核对，入口拒绝将场景生成结果当轨迹 | 需要原始指令列定义、手部开度标定、场景重置、物体状态和任务谓词。不要根据论文的 40 维总数猜列顺序 |

### 回放与准入

1. `runner.py` 在上海时区建立独立实验目录。冻结运行时会话和模型哈希、PD、场景、物体和动作输入、判据、脚本、预算及相对历史基线的变化。HUMANO 统一启动器使用 SONIC 1.0 CPU、ORT 1.23.2 和 TRT 10.13.0.35，运行时不调用 TensorRT 推理。
2. `adapters.py`、`external.py` 对齐根部、关节和手。Main 的 action 尾部按控制器 API 使用拇指、食指、中指，观测根据关节名重排。40 条第 0 条示范的核对见 hand_audit.json。三个控制帧的滞后仅用于诊断，不改变控制时刻。姿态前后分别加 65 帧准备和 35 帧保持。
3. `dynamics.py` 每 20 ms 用实测根部四元数在线编码 mode0，4 个 5 ms 步执行 PD。源全身 token 不复制、不混合。首轮失败后，仅对完整命令带使用固定 token 和手令试位。瓶子、马克笔及垃圾只改物体初始 XY，门和纸箱按局部任务适配机器人出生 XY。实际坐标见 plan.json，重叠候选记录为 invalid，不算实际尝试。
4. `gates.py` 评估真实接触和持续终态。门在手接触后持续打开至少 0.65 rad，最后 1 s 角速度峰值至多 0.15 rad/s。抱箱必须持续有双侧接触和离桌净空。抓瓶需要拇指与其他手指共同接触、末段保持、接近参考终态高度和朝向。扔垃圾还必须移送、释放和稳定留在桶内。只抬起后掉落不能通过。
5. 质量检查沿用前一批关节、手腕、滑脚、受力门槛。额外按示范原时间窗比较 29 关节帧内 RMS 的 P95、根部相对转角 P95、根部位移误差 P95、骨盆坐标下较差手腕位置误差 P95 及峰值，分别限制为 0.19 rad、0.38 rad、0.35 m、0.16 m 和 0.30 m。手部实测可用时另限手指 RMS 的 P95 为 0.4 rad。阈值是研究筛选设置，未经真机验证。没有进行动态时间扭曲。
6. 首次通过的控制带在新进程从真实初态复验。比较所有积分步和电机命令、关节、速度、力、手令、token、WBC 和验收。只有完整匹配才保存为认证记录。失败尝试保留摘要和稀疏诊断，源数据不变。
7. `delivery/package.py` 复用 multi 的 v2.2 导出器，写控制前状态、无损命令、场景、快照和 50 Hz 第一视角，要求 FFprobe 与原生加载器通过。独立的 `delivery/verify.py` 冻结后只用序列化命令执行，核对逐帧状态、终态、全步积分哈希和形变判据。验证后才将包发布到 exports。原场景材质未完整还原，视觉训练应单独评估。
8. `catalog.json` 记录各来源导出次序和重复项。训练从 `training.json` 的 train 枚举，按 root、dataset、episode 定位。先复核所有导出，再按原始示范 SHA-256 与积分摘要去重，允许新版替换未通过复核的旧版。

### 输入准备

`../intake` 留存 Hugging Face 版本与样本。另有 `fetch_public.py`、`unpack.py` 和 `normalize_external.py`。后者仅从指定 HIW MCAP 提取数值，依赖独立安装的 mcap、mcap-ros2-support、joblib、numpy、scipy 和 usd-core。禁止对未核验的网络 pickle 使用 joblib。物理进程只读已转换数值。Dojo 资产下载按 SHA-256 校验，使用原仓库文件和版本映射。未纳入本批的 SIMPLE 对照与 OpenHLM 运动检查仍在 ../multi 下。


文件准备脚本使用 Python 3.12。先运行 `mkdir -p assets`，用 `python3 fetch_public.py` 下载官方分卷和源码，再用 `python3 unpack.py` 和 `python3 tools/inputs.py --install-code` 提取。已有首条示范和任务元数据的任务可用 `python3 tools/inputs.py --code H04 10 11` 补充第 10 和第 11 条。批次完成后 `python3 tools/report.py` 生成 cases.csv，分列真实执行数、重置无效数、任务通过数、动作通过数及独立认证。两项通过数可能来自不同尝试，只有同次尝试两项都通过且复验成功才算认证。首批数据见 [阶段结果](PROGRESS.md)，四元数纠正与后续结果见 [复验报告](FOLLOWUP.md)。

### GRAIL 接入

新源使用 `tools/grail_samples.py` 按固定版本下载，`tools/normalize_pickup.py` 只解析约定的数值数组，核对哈希、米制网格、表面高度和初始轴向，逐帧比较局部坐标变换前后的全部世界顶点。物体是 WXYZ，机器人和桌面是 XYZW。旧的 `assets/grail.npz` 缺少这些检查，入口拒绝加载。既有实验的旧参数可在各自快照中查阅。

下例的前两行用于尚未缓存的新样本，已转换的样本从第三行开始。源文件和转换器同样需要保留用于审核。物理回放不从源文件读取全身 token。

```bash
python3 -B tools/grail_samples.py alcohol_0__001
PYTHONPATH=assets/graillib python3 -B tools/normalize_pickup.py assets/grail/alcohol_0__001
./go tools/check_pickup.py grail:alcohol_0__001
./flywheel run grail:alcohol_0__001
```

新样本默认按 75% 闭指试位。位置修正和闭指幅度的实验选项只用于已有冻结对照的源。运行 `./go tools/compare_grasp.py "$CERTIFIED_TRY_PATH"` 按相同相机和时间窗渲染单条已认证抓瓶示范，左侧为姿态插值，右侧为实测回放。已生成过的同名对比视频不会覆盖。

### HIW 的双目场景

查看 [新示范与对照结果](HIW.md)。复用现有缓存时可用 `./go tools/check_hiws.py hiw:8-11-lift-g78` 做静态检查。运行 `./flywheel run hiw:8-11-lift-g78` 会新建物理实验。可选 `8-11-clear-g78`、`8-11-swing145-g78`、`8-11-route68-g78`、`8-11-withdraw-g78` 分别用于准备段、步幅、速度规划和右臂收回诊断。不同改动分批运行。HIW 与其他训练候选混合提交时入口先独立拆分代理场景。用 `python3 tools/hiw_summary.py` 生成分阶段统计。

双目处理入口依次是 tools/hiw_cal.py、tools/real_unpack.py、tools/stereo.py 和 tools/real_geometry.py。最后一步通过手选腕部和桶沿像素拟合，只验证了场景 8 第 11 条，不能把相同像素坐标用于其他示范。旧版 HIW 第 8 条地面桶与视频不符，保留作历史诊断。

### 带物体移动与独立审核

[HIW 成功回放、对比视频及复验记录](MOBILE.md)。`./flywheel index` 校验已发布文件，分别生成 [训练索引](catalog.json) 与 [审核索引](review_catalog.json)。跨版本纠正可能从 duplicates 中重新选出合格版本，训练增量以 training.json 的 train 为准。代理场景认证后使用 review 分区，保留原精度命令、同构 Parquet、第一视角和真实初态复验，禁止直接用于训练。

新物理实验入口为 `./flywheel run hiw:8-11-avoid05-g78 hiw:8-11-avoid07-g78`。混合提交会按基线和控制变量拆分批次。复用已认证结果时直接读审核包，避免重复仿真。阶段消融选择器依次有 step42、mobile115、blend35、full175、bend18 和 avoid05。前两段路线和相机标定基于这一条示范，换源前需重新检查。移动接口在 mobile.py，运动学检查与落脚、桶内几何复核在 step_path.py。可用 `python3 tools/detour_review.py <实验目录>` 查看实测碰撞和松手位置。

### G1 Dex3 地面垃圾袋

[七批单因素实验及几何复核](BAG.md)。已测试 `bag:squat40`、`bag:walk115`、`bag:dip12`、`bag:curl80` 等选择器。原始姿态、物体高度和桶均固定，运行入口按基线及修改因素拆批。以逐次冻结记录为准。新增的 `grip_review.geometry` 为末 20 帧的桶壁、桶底和桶沿间隙诊断，验收沿用原冻结判据。所有实机场景重建仅可进入复核区。

### 事件对齐的 G1 Dex3 Trash 回放

[第 46 条首次通过独立回放](BAG_CERTIFIED.md) · [前期跨示范回放报告](PHASE_BAG.md) · [静态预检](trash_screen.json) · [冻结实验汇总](cases.csv)

`./flywheel run bag:episode21 bag:episode46` 会启动新实验。从本地固定版本 Parquet 重建场景并根据各示范的不同闭手、转身、投放时刻对齐控制。不同人物操作速度不做统一拉伸。新样本需通过 [phase_bag.py](phase_bag.py) 的预检条件，目前仅支持五阶段、左手单次抓放、带 WBC 边沿和完整时钟的示范。已测试变体通过冻结父批次继承控制设置，见 bag.py。不同源之间只报告覆盖，不做因果比较。

复核历史结果时用 `python3 tools/phase_summary.py`。另有 `./go tools/phase_scores.py <实验目录>` 逐摆位查看主要力峰、抓放时刻和质量。导出额外检查按时投放，见 [placement_review.py](delivery/placement_review.py)。连续 20 帧的条件有意保守，只适用这条垃圾袋代理场景。它不会把旧实验的物理拒收改为通过。

**20261213_2346_humano_replay** 的 `bag:land60` 用松手和落稳误差先后修正左腕参考，独立认证通过。[20261213_2348_replay_v22_check](../../experiments/2026-12/13/20261213_2348_replay_v22_check/) 也通过导出复验。索引时由 [review_bag.py](tools/review_bag.py) 复核物体姿态。刚体袋口低于水平 6.96 秒，这条数据仅存于 [复核索引](review_catalog.json)，不参与训练。


### 洗衣机开门的批量验证

Humanoid Dojo 公开 H04 共 50 条。已用原配置测试 6 条，余下 44 条整批固定配置执行。见 [批次与手指补试](WASHER.md) 和 [逐示范数据](washer_cases.csv)。源示范和自动试位分开计数。

`./go tools/washer.py` 只根据 20261214_0002_humano_replay 的审计结果列出适合手指补试的源。`--run` 会启动新的物理批次，重查匹配基线。已完成的结果可从报告直接读取。控制变体如 `dojo:H04-13-h50` 只修改示范时间窗内的右手命令。与常规示范一起提交时自动分批。补试 H04 的基线逐条固定，不对其他任务使用同一组试位。


### 抓马克笔与双臂抱箱

[接触与末段保持报告](LIFTS.md) 含 20261214_0046_humano_replay 的原片对照和独立复验。按源示范去重。H50 入口如 `dojo:O03-2-h50` 或 `dojo:H01-14-h50`。已认证的 `dojo:O03-2-rise7-hold55-axial` 依赖已冻结的前序实验，检查重建命令后续试 XY。纸箱 `dojo:H01-14-in2` 单改两腕内收。以上变体都限定基线与源编号。已有结果可离线核验，无需重新启动。


[跨示范迁移与逐批报告](DOJO_TRANSFER.md) 覆盖第 4 至 15 号补试。用 `python3 -B tools/transfer_summary.py` 复查。入口 `dojo:O03-4-transfer` 采用第 2 号成功方案，`dojo:O03-7-soft30` 只减缓闭指，`dojo:O03-9-gentle` 将第 7 号方案用于新示范，`dojo:O03-9-impact9` 在实测撞桌时刻校正腕高。后者依赖匹配的失败证据。各版本都用同一控制和验收流程。新示范默认可通过 `dojo:O03-<编号>-gentle` 选择已缓存的 8 号及以后示范，须有唯一闭指提示和足够长的抬升段。
