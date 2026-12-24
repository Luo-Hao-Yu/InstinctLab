# G1 23DoF 浅沟木板专项

训练任务 `Instinct-Parkour-Target-Amp-G1-23dof-ShallowGap-v0` 和播放任务 `Instinct-Parkour-Target-Amp-G1-23dof-ShallowGap-Play-v0` 复用十平台的延迟 PD、足部网格、CNN、MoE、PPO/AMP 和原始深度链路。单独写入 `logs/instinct_rl/g1_23dof_shallow_gap`。原十平台与混合任务仍用各自入口。

## 物理场景与深度

按 MuJoCo 的半尺寸还原物理布局。顶面 Z=0，沟底及侧面低地 Z=−0.05 m。16 块平板沿 +X 排列，每块 0.60 × 0.90 m，15 道沟均宽 0.20 m。起步台长 4 m，终点台长 2 m，总长 18.6 m。首板与起步台、末板与终点台分别合为一个连续顶面，计数只覆盖 15 个真实间隙。[部署物理 XML](https://github.com/Luo-Hao-Yu/RoboMimicDeploy_G1/blob/41b086999b3482fa6b97c4f1ccbb0257fe676b9f/outputs/g1_gap_demo/planks.xml#L16-L34)

训练地块 20 × 2 m，横向分辨率 0.025 m，纵向高度分辨率 0.001 m，坡度阈值 1.0。高度场只保留平面边界和相邻网格线，垂直校正后映射回米制坐标。相对部署坐标沿 X 平移 −7.30 m，原点 Z=0，首尾目标中心为 −7.3 和 +8.3 m。起终点各带 ±2.5 cm 水平扰动。根部离开路线半宽 0.45 m 或首尾端即越界。70% 木板、20% 普通行走、10% 站立。各等级木板保持同样的平整表面、沟深与沟宽。保留原有摩擦和重置随机化。目标指令前进上限在 0.35–0.65 m/s 之间，15.6 m 名义直线行程约 24–44.6 秒，回合 60 秒，目标 65 秒才重采样。

![木板俯视图及侧面剖面](shallow_geometry.png)

部署目录的增强深度 XML 将低地降到 −0.60 m，沟两侧各内缩 0.04 m，形成 0.28 m 视觉间隙。MuJoCo 入口会查找同名的 `_depth_local.xml`。做原始视觉对照时请核对实际加载路径，参考该版本的 `g1_description/g1_23dof_parkour/scene.xml`。[增强几何](https://github.com/Luo-Hao-Yu/RoboMimicDeploy_G1/blob/41b086999b3482fa6b97c4f1ccbb0257fe676b9f/outputs/g1_gap_demo/planks_depth_local.xml#L17-L35) · [加载逻辑](https://github.com/Luo-Hao-Yu/RoboMimicDeploy_G1/blob/41b086999b3482fa6b97c4f1ccbb0257fe676b9f/deploy_mujoco/deploy_mujoco_env.py#L1490-L1496) · [物理对照场景](https://github.com/Luo-Hao-Yu/RoboMimicDeploy_G1/blob/41b086999b3482fa6b97c4f1ccbb0257fe676b9f/g1_description/g1_23dof_parkour/scene.xml#L14-L32)

Isaac 中相机和碰撞使用同一份 5 cm 网格。保留 64×36 原始轴向深度，裁去上 18 行、左右各 16 列，经 3×3 高斯滤波、0–2.5 m 归一化，37 帧缓存每隔 5 帧取 8 帧，训练延迟 0/1 帧。策略 50 Hz，输入 5232、动作 23、AMP 550。图右上为校验用反投影，底部为真实卷积输入。色标只用于显示。[部署参数](https://github.com/Luo-Hao-Yu/RoboMimicDeploy_G1/blob/41b086999b3482fa6b97c4f1ccbb0257fe676b9f/config/g1_23dof/parkour/params/deploy.yaml#L260-L285) · [原始深度处理](https://github.com/Luo-Hao-Yu/RoboMimicDeploy_G1/blob/41b086999b3482fa6b97c4f1ccbb0257fe676b9f/deploy_real/depth_source.py#L102-L132)

![原始深度、反投影及实际 CNN 八帧输入](shallow_depth.png)

## 接触和奖励

论文 §3.2–3.4、§4.2 和附录 A.3、A.8、A.10 提供了深度历史、目标跟踪、二面角边缘检测、贪心合并、虚拟圆柱、动态体积穿入、支撑面积评价及专项续训依据。浅沟逐点判据、落脚去抖、进度脉冲与以下权重为本项目实验设计。[Hiking in the Wild](https://arxiv.org/pdf/2601.07718v2)

十平台原有的 6 cm 顶面容差及最低球底低于 −6 cm 且整脚无顶面支撑的条件，会漏掉 5 cm 浅沟和混合接触。浅沟任务通过两个独立 PhysX 过滤视图读取每只脚与地面网格的逐点法向力、位置。匹配四个半径 5 mm 的球，使用实际脚姿旋转到地块坐标。板面与沟底高度带各 ±15 mm，检查接触点位置、球底高度和力方向。沟内向上分力累计至少 5 N 且连续 2 个控制步才确认，允许另一端同时支撑板面。水平主导的侧壁力、两侧低地分别处理。连续 2 帧脱离判定为离开。初始 0.2 秒忽略出生过渡，初始站立不算落脚。

- 仅有整脚受力且低球接近沟底、缺少满足规则的逐点力时记疑似。真值限于每个控制步末的 PhysX 接触报告；过短的冲击、接触点分配及接触带阈值可能产生漏检或误判。每脚每帧最多取 16 个点，监控溢出。
- 足底范围 X=[−0.062,0.138]、Y=±0.038、Z=−0.035 m，宽度与脚踝偏置为估计。沿用 3 cm 余量和 90% 最小投影面积，投影覆盖率按同一支撑板统计。真实承载力分布需额外测量。
- 终止检查阶段采样一次，奖励复用当帧结果，课程在重置前读取，之后只清除结束环境。接触历史在回合内锁存，踩沟本身允许恢复。所有地面真值只在训练与评估侧使用。

| 项 | 权重 | 单步贡献，dt=0.02 s |
| --- | ---: | --- |
| `volume_points_penetration` | −4 | 原速度加权动态穿入 |
| `foothold_margin` | −1 | 每只有效板面支撑脚 0 至 −0.08 |
| `gap_contact` | −10 | −0.2 × 当帧已确认踩沟脚数，持续受力持续扣分 |
| `safe_gap_progress` | +25 | 安全跨到下一板的一次脉冲 +0.5，最多 15 次 |

原速度跟踪每项上限 +0.04，存活 +0.06，停滞有 `dont_wait`。AMP 的二次判别器奖励在 PPO 内另乘 0.25，范围 0–0.25。仅环境奖励管理器乘一次 dt。每道沟分别锁存污染记录，前脚在下一板确认支撑、两脚碰撞球均越过沟沿后结算。结算时须在目标板安全支撑，已踩过的沟失分，后续沟仍可得分。站定和返回上一板不会重复给分。训练时同时监控速度、跨越数及停滞以发现消极站立。

## Max-Plus 步态时序奖励

仅 ShallowGap 使用。以起步台与木板区的真实接触事件为时钟，策略仍接收原有本体感知和深度历史。左右脚均可先起步。LO、LC、RO、RC 依次表示左离地、左落地、右离地、右落地。每次只预测下一事件，按**先评分、再用实际时刻更新**的顺序递推。对脚 $i$ 及对侧脚 $j$：

$$
\hat t_{i,O}=\max(t_{j,C}+T_{ds},\ t_{i,C}+T_{st}),\qquad
\hat t_{i,C}=t_{i,O}+T_{sw}.
$$

右端取最近一次有效实测事件时刻。未知的同侧落地历史用 $-\infty$ 表示，首个离地只同步。落地确认后下一脚离地必须同时考虑同侧支撑和异侧双支撑约束。同帧换脚先处理落地再处理离地。确认和释放各沿用两帧去抖，误差按确认帧计算。时间参数是软参考，策略仍可提前或延后动作。

- 固定模式 `fixed` 取摆动 0.44 s、支撑 0.56 s、双支撑 0.06 s。速度模式 `speed` 给前两项加 $0.6(0.5-\mathrm{clip}(v_x^{cmd},0.35,0.65))$ 秒。
- 默认 `adaptive` 在速度模式上，从根部到达第一道沟前 0.25 m 起，再给前两项加 0.04 s。路段标签来自训练场景几何，属于奖励侧先验。当前只区分起步段与木板段。参数在前驱事件发生时采样，已发出的预测固定到下一事件。
- 仅在有效木板路线、出生过渡结束、前进命令大于 0.15 m/s、尚未跨完 15 沟时启用。确认踩沟、低地或侧壁接触、停止命令会解除同步。正向分只在机身前向速度超过 0.10 m/s 时给出。重新启用需等合法离地。单个环境重置时清除它的历史。

每控制步分数 $S=0.50r_e+0.10r_c-0.25r_v-0.15r_m$。

1. $r_e$ 为当帧匹配事件的 $\exp(-e^2/(2\sigma^2))$ 均值，$e=t-\hat t$，$\sigma=0.08$ s。无匹配为零。
2. $r_c$ 表示左右脚去抖接触模式和当前预测的单双支撑模式一致。
3. $r_v$ 为各匹配事件提前秒数之和除以 0.08 s 并截断到 1，错序取 1。
4. $r_m$ 在超出预测时刻 0.16 s 或事件错序时取 1。每个待发生事件只罚一次，抑制当帧正奖励并重新同步。首次同步之前没有漏事件计分。

奖励管理器按 $0.01\times0.02\times S$ 加入任务奖励。默认每步贡献在 [−0.00008,+0.00012]，随后由原有 PPO 合入 AMP。调小权重有助于控制扰动，实际优化效果应由多种子试验测量。

### 日志和对照

`MaxPlus/` 按每个 PPO 日志窗口汇总。用 `active_frames` 加权 `contact_match` 和 `mean_score`，用 `matched_events` 加权 `event_mae_s`。分母为零的窗口在汇总时排除。`early_events`、`order_errors`、`missed_events` 是计数，后两者有重叠。四个分项 `event`、`contact`、`violation`、`miss` 是有效帧上的均值，包含速度与错序门控。奖励贡献见 `Episode_Reward/rewards_max_plus_timing/timestep`。

在训练命令末尾使用下列 Hydra 参数做单因素对照。对照组共享起始权重、优化器、场景和训练预算，每组单独指定 `--logroot`。

| 组别 | 参数 |
| --- | --- |
| 原奖励，保留时序监测 | `env.rewards.rewards.max_plus_timing.weight=0.0` |
| 固定时序 | `env.max_plus.mode=fixed` |
| 速度自适应 | `env.max_plus.mode=speed` |
| 速度和路段自适应 | `env.max_plus.mode=adaptive` |

训练后使用相同的参考调度器复测所有检查点，避免更换评分标尺。联合比较时序误差、漏事件、踩沟率、严格安全成功率、通行速度和走停稳定性。原 55000 轮模型可作为初始化，加入该项之后重新训练的模型才可作为方法组。固定周期相位奖励可另作独立论文对照。

### 标定与复现

以下参数来自一次短回放。使用种子 42、80 个环境、850 个控制步，在 56 条木板路线的首回合中统计去抖后的板面接触。1633 次完整摆动中位数为 0.48 s，支撑、双支撑、同脚周期中位数分别为 0.60、0.06、1.10 s。木板段的低速组（前进指令 <0.45 m/s）和高速组（≥0.55 m/s）摆动中位数分别为 0.56 和 0.42 s。速度修正为初始近似，泛化评估应另选种子与场景。

可用下列命令复现小规模续训。零权重对照另设日志根目录，并在命令末尾追加 `env.rewards.rewards.max_plus_timing.weight=0.0`。既有浅沟训练命令也会默认启用新奖励。

```bash
./scripts/env.sh scripts/instinct_rl/train.py \
  --task=Instinct-Parkour-Target-Amp-G1-23dof-ShallowGap-v0 \
  --headless --livestream=0 --resume --num_envs=128 --max_iterations=8 \
  --load_run=/workspace/instinctlab/logs/instinct_rl/g1_23dof_shallow_gap/20261220_180653_from20261216_195312 \
  --checkpoint=model_55000.pt --logroot=logs/instinct_rl/g1_23dof_shallow_gap_maxplus \
  env.max_plus.mode=adaptive env.rewards.rewards.max_plus_timing.weight=0.01
```

## TensorBoard

查看 `Foothold/`，仅按已结束的木板回合汇总。跨窗口按对应分母加权。无分母的比率跳过。

| 指标 | 定义 |
| --- | --- |
| `crossing_success` | 从起步台出发，按序跨完 15 沟，距目标 <0.15 m，终点双脚有效支撑、直立、根高 >0.5 m、水平速度 <0.25 m/s 持续 1 s，至回合结束无失败 |
| `no_gap_contact_success` | 普通完成且无确认踩沟，另排除确认踩上两侧低地绕行 |
| `safe_crossing_success` | 再要求各板有安全支撑、全程无持续踩边和支撑违规、终点双脚均安全 |
| `gap_contact_count` / `gap_contact_duration_s` | 窗口内独立踩沟脚次 / 每路线平均累计脚秒，确认时回计去抖帧 |
| `gap_contact_rate` / `all_landing_count` | 踩沟脚次占全部有效落脚的比例 / 含沟底的落脚总数，板面滚到沟底只计一次 |
| `gap_violation` / `safe_gaps_crossed` | 至少一次确认踩沟的路线比例 / 每路线平均安全得分沟数 |
| `foothold_margin_mean` / `foothold_margin_min` | 确认板面支撑脚帧的平均和最小有符号余量，单位 m |
| `edge_step_rate` / `partial_support_rate` / `foot_landing_area_fraction` | 板面落脚中踩边和覆盖不足比例、逐落脚等权平均覆盖率 |
| `suspect_foot_frames` / `side_foot_frames` / `overflow_foot_frames` | 疑似踩沟、侧面低地及接触缓冲截断的脚帧计数 |
| `route_count` / `landing_count` / `support_frames` | 路线回合数、板面落脚数、板面支撑脚帧数 |

原 `Episode/Metrics/base_velocity/gaps_crossed`、`crossing_success` 仍是混合地形日志。木板按无踩沟完成晋级，低等级也允许普通完成且安全得分沟数至少为等级加一时晋级。最高等级要求无踩沟完成。板高和沟宽固定，等级只改变晋级判据及地块采样。其他地形沿用跟踪课程。


## 从 45000 轮继续训练

在仓库根目录执行。正式命令恢复优化器，追加 10000 次迭代。实际完成后，在新的时间戳目录检查 `model_50000.pt` 与 `model_55000.pt`。

```bash
./scripts/env.sh scripts/instinct_rl/train.py \
  --task=Instinct-Parkour-Target-Amp-G1-23dof-ShallowGap-v0 \
  --headless --livestream=0 --num_envs=4096 --resume \
  --load_run=/workspace/instinctlab/logs/instinct_rl/g1_23dof_gaps_foothold/20261216_195312_from20261019_210434 \
  --checkpoint=model_45000.pt --max_iterations=10000 \
  --logroot=logs/instinct_rl/g1_23dof_shallow_gap
```

## WebRTC、导出与数值验证

将 `新运行目录` 替换为浅沟训练实际生成的目录名。下列命令中的路径均以容器挂载点为准。播放窗口退出后再单独执行导出。导出和校验均写入指定新运行的 `exported/`，不同检查点请各用独立的目录以免覆盖。

```bash
run=/workspace/instinctlab/logs/instinct_rl/g1_23dof_shallow_gap/新运行目录
play=source/instinctlab/instinctlab/tasks/parkour/scripts/play.py
task=Instinct-Parkour-Target-Amp-G1-23dof-ShallowGap-Play-v0

./scripts/env.sh "$play" --task="$task" \
  --load_run="$run" --checkpoint=model_55000.pt --num_envs=1 --livestream=2

./scripts/env.sh "$play" --task="$task" \
  --load_run="$run" --checkpoint=model_55000.pt --num_envs=1 \
  --headless --livestream=0 --exportonnx --export_only

./scripts/env.sh scripts/check_parkour_onnx.py \
  --run-dir="$run" --checkpoint=model_55000.pt --samples=20
```

最后一条生成 `exported/verification.json`，验证深度编码器、actor 和对应 PyTorch 检查点。

## 验证与基线复现

```bash
./scripts/env.sh scripts/check_shallow_gap.py \
  --checkpoint=logs/instinct_rl/g1_23dof_gaps_foothold/20261216_195312_from20261019_210434/model_45000.pt \
  --num_envs=160 --seed=42 --headless --livestream=0 --baseline \
  --output=.environment/shallow-gap-review/repeat-45000
```

去掉 `--baseline` 可仅跑接触、场景、视图与短回放检查。对照新检查点时为每次评估指定不同输出目录，保留相同的任务、速度分布、执行器延迟、初态与种子。比较多个种子时将独立落脚分子分母相加，再算比率。训练和评估均为固定 20 cm 沟宽。

2026-12-20 验证时，4096 组 GPU 合成状态覆盖静态踩沟、混合接触、墙壁、侧向低地、短暂抖动、恢复与重置。实际网格、30 条沟顶边、129 条 PhysX 射线和接缝检查通过。原始 64×36 图像在裁剪区内检测到 46 个第一道沟底像素，反投影沟底 Z 为 −0.0499996 m，首层卷积输入与处理管线重算的对应帧最大误差为 0。原十平台和混合地形回归通过。4096 为批量计算测试规模，实际仿真和 PPO 用 160 个环境。单卡短训 16 次 PPO 更新，梯度、观测、动作、奖励、损失和 TensorBoard 151 个已记录标签均有限。短训导出 `model_45016.pt` 的 20 组 ONNX 动作最大绝对误差为 2.67×10⁻⁵。

固定种子 42，按训练版初态、摩擦和观测随机化，关闭课程升降，确定性策略，每环境只计第一次回合。统计 160 个环境中的 112 条木板路线。以下数值是原 45000 轮模型的浅沟基线。

| 指标 | 实测 |
| --- | ---: |
| 按顺序跨完 15 沟 | 84/112（75.00%） |
| 普通完成 | 17/112（15.18%） |
| 全程无踩沟完成 / 严格安全完成 | 0/112 / 0/112 |
| 平均跨越数 / 平均安全得分沟数 | 12.86 / 1.58 |
| 发生确认踩沟的路线 | 109/112（97.32%） |
| 踩沟脚次 / 全部落脚 | 1282/10295（12.45%） |
| 平均踩沟脚秒 / 路线 | 5.01 |
| 板面落脚平均投影面积 / 支撑脚帧平均余量 | 92.30% / 17.86 cm |
| 板面踩边率 / 部分支撑率 | 23.23% / 16.34% |
| 成功路线首次站稳平均用时 | 41.06 s |
| 跌倒 / 越界 | 5/112（4.46%） / 24/112（21.43%） |
| 疑似踩沟脚帧 / 两侧低地脚帧 / 逐脚缓冲截断 | 9816 / 511 / 0 |

所有板面数据包含起步和终点台的有效支撑，长时间停留可能拉高按帧统计的平均余量。几何疑似帧不加入确认踩沟计数。跌倒按根部过低、身体倾倒或躯干触地的并集计算。终点站稳时间包含 1 秒确认期，只对普通完成样本求平均。动作随机性与重置差异会影响重复试验。

原策略回放的每步平均贡献为速度跟踪 +0.03699、存活 +0.05999、踩沟 −0.01979、进度 +0.00033、足底余量 −0.01403、动态穿入 −0.00448、动作变化 −0.000036。训练短测的判别器原始奖励均值范围 0.614–0.735，乘 0.25 后约 +0.153 至 +0.184。评估与训练的数据分布有差别。短训只验证学习链路，正式效果需在相同浅沟场景复测。
