# Dex5s 冻结转笔实验 · 数据字典

## 先确定样本单位

每个 `job` 表示一组固定的仿真设置。一个 `arm` 是该设置下的一种控制方式。同一个 `job` 内，各组使用相同世界，不能当独立样本。`clip` 按公开动作编号取 001、002、004、005、006、007、008、009、010、011，缺号 003 源于发布数据。`row` 从零开始，是该动作内的环境编号。`world = 动作在上述列表中的下标 × per_clip + row`。

试验行的唯一键为 `(job, arm, seed, clip, row)`。跨条件配对先按试验设计选好成对的 job，再按 `(seed, clip, row)` 对齐。请先核对 `tables/pairing.csv` 和 `tables/jobs.csv`。种子相同、但背景或控制条件不同的整个目录不能自动拼成一个对照。三个主组的底层关节位置伺服一直开启。

| 入口 | 内容 |
|---|---|
| `tables/jobs.csv`、`matrix.csv` | 本次模拟的设置、阶段、随机种子、实际控制组及其顺序、运行设备、参数 |
| `tables/outcomes.csv` | 全部首回合的精简记录。可独立重建三组完成率、失败计数和逐点配对区间 |
| `tables/trials.csv` | 完整版中的逐回合扩展表。另有分时段误差、接触数、饱和率、运动量等 |
| `tables/background_domain.csv` | 对 11 个背景设置核对实际几何、质心、摩擦与求解器字段。bg 同时放开几何、质心、两种滑动摩擦。torsion 只改变扭转摩擦，640 个世界有 608 个落在低扭转分支。各背景跨质量复用同一组抽样 |
| `tables/background_family.csv` | 在线组 11 个同种子配对变化和 9 个再扣除各自 35 g 变化的差中差。value 为比例，乘 100 得百分点。family_lo 和 family_hi 是 50,000 次分层配对重采样、20 项 Bonferroni 校正的探索性区间。modified_lo 和 modified_hi 仅为改动后完成率的逐点 Wilson 95% 区间 |
| `tables/background_clips.csv` | 11 个背景对比的 110 行逐动作描述。low_n 按改变后是否进入低扭转分支确定。original_low_rows 和 modified_low_rows 为同一批行改前和改后的成功数，改前仍使用标准扭转。better 和 worse 分别为仅改后成功和仅改前成功。失败标志可能重叠 |
| `tables/shadow_worlds.csv` | 官方停步与替代停步按同一段仿真逐帧重建。ever_touch 指指定时长内至少一个物理子步的笔地间距非正。no_touch 为仅保留高度等其他规则并要求全程没有该事件。min_detected_mm 是时长内约束记录的最小间距，始终未触发 10 mm 检测带则为空。max_efc 是最大约束响应绝对值。200 Hz 采样不能排除两子步之间的触地。无地面判分保留原有地面动力学 |
| `tables/reset_inputs.csv` | 每个设置和组实存 state、obs0、pen 数组的 SHA-256 摘要。按 NumPy C 顺序对未压缩的数组内容计算。slot 从 1 起，标记同一进程内控制组的重置次序 |
| `tables/reset_pairs.csv` | within 比较同设置各组，mass 比较同组和同种子的质量档与标准点，switch 比较不同启用时刻和 L、S，sham 比较受力与无外力。rows_equal 是三个数组逐字节相同的行数，array_equal 是所有行均相同。pos_max_m 为笔中心三坐标中最大绝对差，单位 m。quat_max 是姿态四元数单分量最大绝对差 |
| `tables/reset_prior.csv`、`strict_rates.csv`、`strict_effects.csv`、`strict_clips.csv` | 两批原质量确认按种子单列的三臂差和 20771 的独立复核。原批次 lo/hi 为逐点区间。新批次八项 family_lo/hi 为 50,000 次配对重采样的同时校正区间。discordance_upper 是仅左成功及仅右成功合计概率的单侧二项上界，单项显著性预算 0.05/8。动作异质时该上界用作二项参照。退化区间不代表真实误差为零 |
| `tables/data_index.csv` | 每个设置和组实际收录的样本、轨迹、稀疏特征和时序步数 |
| `tables/trajectory_index.csv` | 每条有完整时间序列的首回合所对应的相对文件、列号、控制步数与截止帧 |
| `tables/recorded.json` | 各批次的实存覆盖。全体、在线 C、确认质量和密集条件的记录有重叠 |
| `tables/curves.csv`、`contrasts.csv` | 主图所有点的三组完成率、配对差和区间。标准点为绘图在各轴重复出现，统计样本只能算一次 |
| `tables/*_vs_base.csv` | 相对同一标准点各组的变化，以及 `(C−B)条件 − (C−B)标准` |
| `tables/*_clips.csv`、`*_clip_pairs.csv` | 动作内的结果。配对差是左组减右组，better 和 worse 分别是只有左组、只有右组完成 |
| `tables/audit.csv`、`frozen_audit.csv` | 初态、动作、滤波、伺服目标、传感时钟和离线重算核查。n 可能按有效控制步计 |
| `prior/` | 本次直接复用的上一轮表格，按上一轮的分母解释 |
| `bank/` 与 `results/bank/tapes/` | 本次独立标准笔录制与上一轮录制。不能在测试世界里重挑示范 |
| `meta/` | 解析配置、两套软件环境、锁定的源文件和轨迹、简化显示网格与上游许可证 |

配对表的 `better` 和 `worse` 是两个方向的独有成功数。`exact_p` 是给定不一致对数时双侧精确二项检验的 p 值，仅为描述，不代替预设的多重校正区间。少数值小于双精度浮点的表示范围，CSV 保留科学计数法字符串，读入可指定字符串或用 `neg_log10_p` 列。`degenerate` 表示重采样区间退化。

`n_live` 计入终止步。`last_tick` 是零基控制步，`end_frame = last_tick − 49`。20 ms 一步，0 至 48 为保持，49 开始走参考帧 0。一次决策对应四次物理步。`success = clip_completed and not terminated`，其中数值异常已计入 terminated。`timeout` 含完成标志。末帧同时越界仍算失败。`survival` 成功记 1，失败按 `max(end_frame, 0) / length_frames` 计算。它不同于完成率。

位置限值 55 mm，笔轴夹角限值 65°。`pen_pos_limit`、`pen_tilt_limit`、`dropped`、`unstable` 是首次结束时同一步上的布尔值，可能重叠。`dropped` 合并了相对掌心下落和连续三步地面标志。仿真碰撞预留间隙可产生无反力的约束记录。`overflow` 是缓冲区异常。`end_pos`、`avg_pos_cm` 以厘米计，`end_tilt`、`avg_tilt_deg` 以度计。`hold_failure` 为转动前结束。

## 从交互图追到原始设置

曲线页打开“逐世界查看成败”，每列固定同一行的手和传感随机化。点击或用方向键定位，显示首个终止步与帧号。行号在单个动作内从零计，世界编号则包含动作的偏移。卡片同时给出任务名。用任务名、种子、组、动作号、行号可直接关联 `outcomes.csv`。批次选择中的“当前曲线”跟随上方变量、实验批次与选中动作，另可单独选择质量加密、重端复测、受力或未受力的接管时间对照。

“重置复核”展示种子 20771 的 A、B、C、M 四组。切换配对可以直接看到两种固定录制方式与在线策略的差异。每次导出包含四组和两档质量。R 只在研究表中保留。“物理背景”和“扭转摩擦”比较同一质量下改前、改后的 C。每个世界导出两行，使用 job 区分两种条件，改后为 bg 或 torsion 前缀，改前为 s 前缀。

主曲线 CSV 为图中估计及配对区间。“导出该动作的逐世界 CSV”导出的是当前动作与种子的所有组及所有档位。接管对照的同一个 S 会在不同时间重复显示，`eligible` 为是否在原分支共同在险集合中。热图右侧按该段全体世界汇总。交互图导出的 `delay_ms` 与 `enable_ms` 用毫秒。终止位保留多标记同时触发，在图内呈现为并列原因。

## 不启动模拟器，核对重置与成败

两种包都含有 `tables/strict_records.npz`。其中 state、obs0、pen 原精度保存，不含首次动作之后的轨迹。success、last_tick 和 terminal_bits 分别是首回合成绩、结束控制步与按高位优先打包的六项终止标志，顺序为动作完成、超时、中心越界、倾角越界、掉笔、失稳。各数组前三维依次是质量 35/150 g、组 A/B/C/M/R 和 640 个世界。动作和行号按 world_clip、row 检索。R 是每档最先运行的另一种固定回放，单独拿出来检查首次重置。每个数组快照都能追溯至 `reset_inputs.csv` 内的散列。

```python
import numpy as np

with np.load("tables/strict_records.npz", allow_pickle=False) as z:
    for key in ["state", "obs0", "pen"]:
        start = z[key]
        assert all(start[m, g].tobytes() == start[0, 0].tobytes()
                   for m in range(2) for g in range(4))
    print(z["arms"], z["success"].sum(axis=-1))
    b, c, mean = z["success"][0, 1:4]
    print("35 g, only C vs M", (c & ~mean).sum(), "only M", (~c & mean).sum())
```

## 控制器和物理干预

| 名称 | 解释 |
|---|---|
| A / B / C | 残差置零 / 各动作固定的一条标准成功原始残差 / 冻结策略当前输出。均经相同缩放、滤波、偏置和伺服 |
| R / M / Old | 16 条不同成功录制均衡指派 / 逐帧成功指令均值 / 上一轮的固定录制。M 是诊断用合成序列 |
| F / D | 只改策略的 91 维参考输入时钟 / 只改伺服基准。后缀为帧偏移或 hold。任务目标不动 |
| T | 同一条成功录制按新相位重采样，再进原滤波器。用于整段一致变速和折返 |
| S / X / Y / Z | 同世界 35 g 回放 / 用原手部 44 维替换 / 用原笔视觉 6 维替换 / 用原前次动作 22 维替换 |
| U / V | 用当前参考笔姿 / 静止起始参考笔姿作为相机源。保留相机噪声、偏移、延迟与丢帧 |
| branch 下的 S / L / X / Y | 先共用无外力时录制的指令到施力首步结束，随后保持回放 / 切到完整在线 / 用原手部输入 / 用原视觉输入。与从头切换的同名臂分开看 |
| onset 下的 G2、G3、G5、G10、G20、G30 | 回放同世界无外力指令，首次在线步为施力起点加对应步数。每步 20 ms，G5 代表 +100 ms。与 L（+20 ms）和 S（只回放）比较 |
| edge / repeat | 19621 的重端 80% 定位 / 相同 185 g 重跑一次。重复行只进数值分叉诊断 |
| split / lift / clear | 分开改变平动质量、等效载荷或横向惯量 / 抬高安装座 250 mm / 改初始握姿消除显著穿透 |
| strict | 种子 20771 单独复核。每档首组 R 用均衡替代录制，其余 A、B、C、M 才是严格起点对照。四组之间和两档间分别核对第一次动作前的外显数组，未检验物理引擎所有内部缓存 |
| shadow | 同一物理过程上变更离线终止判据。不会消除地面的实际作用 |

`dose` 量纲随 `factor`。质量 g、直径和长度 mm、质心轴向偏移 mm、初始沿轴位移 mm、拇指角度 °、滑动摩擦系数无量纲、固定视觉延迟为控制步、外力峰值为重量倍数。`factor=base` 的 dose 为占位，参数读各列或 `worlds.npz`。多出的单独诊断设置可能仍标为 base。`delay_ticks × 20` 得到固定毫秒数。离线曲线网页和 `delay_pair.csv` 用 ms。`retiming` 为一致变速幅度，`fork_offset_frames` 是分岔相对中点的偏移，`speed_after_fork` 是分岔后速度倍率。方向为负表示折返。参考相位的实际轨迹由 `retime_support.py`、`turn_math.py`、`signed_math.py` 和 `path_phase.py` 固定。

## 原始文件

以下路径相对于 `runs/<job>/`。除特殊历史核对 `cross` 外，文件布局一致。W 是环境总数，T 是运行的最长控制步数，K 是被记录完整时间序列的列数。常用设置 T = 929。原始数据由 `np.load(..., allow_pickle=False)` 读取。`meta.json` 提供关节名、接触连杆顺序、组名、检查点、设置与脚本校验和。`complete.json` 包含运行前后权重摘要和各组审计。`<arm>_audit.json` 为输入时钟与命令检查。

| 文件 | 结构与注意事项 |
|---|---|
| `worlds.npz` | 第一维 W。`mass_g`、`diameter_mm`、`length_mm`、`com_mm`，`mu` 两列分别为硅胶和金属。`pad` 为指垫离散档，`sol` 为发布环境的接触参数向量 |
| 同文件中的手部 | `encoder_bias`、`kp`、`kd`、`armature`、`friction_static`、`friction_dynamic`、`torque_limit`，以及各连杆 `hand_mass` 和 `hand_inertia`。角度 rad，手部质量 kg，惯量 kg·m² |
| 求解器实值 | `solver_mass` 为 kg，`solver_size` 中前两维为半径和半长 m，`solver_com` 为 m，`solver_inertia` 是主惯量。原始 `pen_inertia` 是 3×3 矩阵，比较特征值时排序。`solver_hand_friction` 为 44 个碰撞几何的滑动、扭转、滚动参数 |
| `<arm>_initial.npz` | W×64 的 `state` 依次为关节角 22、角速度 22、世界系笔位姿 7、世界系线角速度 6、视觉位置偏置 3、旋转偏置 4。另存 W×163 的 `obs0` 和掌坐标系笔姿 `pen` |
| `reference.npz` | T×10×91 的 `command` 和 T×10×7 的 `pen_pose`。第二维按动作编号列表下标索引，不按世界行号。每段各自的结束长度不同 |
| `camera.npz` | T×W 的 `age` 和 `dropped`。这里 dropped 指丢帧，非掉笔。年龄为控制步。完整随机时钟包含终止后段，离线学习必须按各臂的 last_tick 截断 |
| `<arm>_trials.npz` | W 条首次终止、轨迹汇总和诊断。`overall_*`、`hold_*`、`motion_*` 和 `pre_*` 的定义见 `gen/run.py` 里的 stats |
| `<arm>_series.npz` | 部分设置的全世界半精度时间序列，T×W。`pos` cm，`tilt` °，`contacts` 接触连杆数，`sat` 力矩饱和比例，`omega` rad/s，`v` m/s。精确评分使用原模拟值 |
| `pulse.npz` | `onset_tick` 和 `onset_frame` 相差 49。`direction` 为三维世界系单位向量。峰值为 `magnitude × mass_kg × gravity`，15 步内按 `0.02^(i/15)` 衰减。只施加线力 |
| `path_pose.npz` | 改变分岔点的附加实验保存所有世界执行后实际笔姿 `after[T,W,7]`，终止后置 NaN |
| `shadow.npz` | 各步打包的终止标志、物理步最小间距、约束反力及地面标志。用同目录 `shadow.json` 定义解码 |
| `<arm>_deviation.npz` | 冲击分支记录与无外力录制指令的最大原始差、滤后差和覆盖量，供检查切换点。无外力录制失败后的命令不能视为成功指令 |


## 表征数据

### 完整记录

`<arm>_trace.npz` 存在时，按 `world` 查列号。`last` 是这一列对应回合的最后有效控制步。每段预先从第 0 行起顺序取指定数量，未按成败筛选。对 18119 和 18541 的密集条件，各自的 C 全部世界都被记录。对大部分扫描，只记录少量示例或仅记录结果。以索引中的实测覆盖为准。

| 变量 | 每个有效时刻的形状 | 定义 |
|---|---|---|
| `obs` | 163 | 本步动作前输入，尚未做网络的 RunningNorm。替换通道的世界保存实际供网络读取的组合。开环臂保存同一时刻可见的环境观测 |
| `natural_obs` | 163 | 部分替换试验另存自然观测。它和实际策略输入不能互换 |
| `action` | 22 | 本步原始 tanh 残差。开环臂对应回放的原始数值 |
| `eff` | 22 | 经过裁剪、缩放和一阶滤波的关节增量，rad |
| `target` | 22 | 实际关节位置伺服目标，rad，见 `gen/protocol.py` |
| `h3` | 128 | 末层 ELU，半精度。实时计算的臂每步记录，开环臂不虚构网络激活 |
| `h1`、`h2` | 512、256 | 第 1 和 2 隐层 ELU，半精度，第一维为 `hidden_ticks`，每 5 步一次 |
| `before`、`after` | 57 | 执行前与执行后仿真真值。注意这两组均含策略拿不到的信息 |
| `contact` | 23 | 物理步后手部连杆和笔的接触标志，顺序见 `meta.json`。零表示该采样没有检出，不能从中推断步内接触力峰值 |
| `age`、`dropped` | 各 1 | 本次相机观测的年龄及是否丢帧。仅作核对，发布策略没有直接读取标志 |

位置目标由参考角加 eff 再扣编码器偏置。常规 d0 下 `eff[t] = 0.7 eff[t−1] + 0.3 clip(0.5 action[t], −0.6, 0.6)`，初值为零。动作组的输入列是 **0 起算、右端不含** 的 Python 切片。

| obs 列 | 维数 | 信息 |
|---|---|---|
| `0:22` | 22 | 参考关节 |
| `22:28` | 6 | 参考笔中心编码与有向轴 |
| `28:91` | 63 | 参考连杆点 |
| `91:113` | 22 | 关节位置观测 |
| `113:135` | 22 | 关节速度观测 |
| `135:141` | 6 | 实际送入网络的视觉笔观测，前三维为经过 0.25·tanh(p / 0.25) 编码的掌系中心，后三维为笔局部 +X 方向 |
| `141:163` | 22 | 上一步原始动作 |

`before`、`after` 的前 44 列是 22 个真实关节位置和 22 个速度，`44:47` 是几何中心在掌坐标系下的位置 m，`47:51` 是掌系姿态四元数 xyzw，`51:54` 和 `54:57` 为世界系线速度 m/s 和角速度 rad/s。质心被移动时不要混淆几何中心、局部质心偏置与质心世界速度。直接用速度与掌系中心做积分之前先统一坐标，分析例见 `gen/temporal.py`。

### 稀疏记录、历史与专属回放

- `probe.npz` 在 0、1、5、10、20、28、36、40、44、48、49、53、58、68、98、148、248、398 步记录 C 的全部世界。`input72` 还原非参考输入，拼上 `reference.npz` 中同一步该动作的 91 列即为完整 obs。`valid` 控制每个样本的有效性。只要跨条件比较，检查被比较条件的共同存活。
- `history.npz` 提供五个锚点各自的 11 步因果历史。锚点编号、历史时标和有效掩码是文件内的 `tick`、`window`、`valid`。它与 `probe` 同属确认批次，不能另计一组独立世界。
- `factual.npz` 保存标准条件的 raw、eff、joint、pen。它供同世界重放使用，包含仿真在首次终止后为了完整回放而继续缓存的指令。**必须按源臂 C 的 last_tick 截断**。源失败的缓存不属于成功示范。`gen/read_dataset.py` 的 factual 已做截断。
- 完整轨迹后缀用 NaN 填充数值，接触为零，年龄为 −1，掉帧为假。`series`、`probe`、`history`、`factual` 的掩码规则各异。不能把填零、缺失或可用长度当作部署特征。

### 读取示例

在包根目录执行。精简包附有 `s10131_mass150` 样本。完整版可用 `tables/trajectory_index.csv` 里的 job 路径替换。

```python
import sys
from pathlib import Path
sys.path.insert(0, "gen")
from read_dataset import episode, actor, samples
from training_windows import batches

run = Path("runs/s10131_mass150")
e = episode(run, clip=1, row=0, arm="C")
recomputed = actor(Path("actor.npz"), e["obs"])
print(e["physical"]["mass_g"], e["outcome"]["success"])
print(abs(recomputed["action"] - e["action"]).max())
s = samples(run, clip=1, row=0)
print(s["tick"], s["h3"].shape)
visible, targets, extra = next(batches(run, past=10, horizon=5))
print(visible["obs"].shape, targets["center_change_mm"].shape)
```

`visible` 的最后一帧是时刻 t，当步动作已经选定。位移真值是 `after[t+horizon−1] − before[t]` 在中心坐标上的差。若要预测动作本身，请去掉该时刻的动作、eff 以及其他会泄露目标的信息。targets、extra 只供标注和审计。切分先按完整动作，再按世界与物理条件，不随机拆分相邻帧。不同 seed 中相同的动作仍为相同动作。

## 表征分数与统计

1. `mass_readout*` 用 ID 质量拟合线性读出。留动作分割同时隔离物理世界。负 R² 表示在该口径下弱于常数基线。位置准确率、质量排序和绝对克数预测是不同问题。
2. `forward_*` 与 `history_*` 是稀疏时刻的诊断。`sampling_*` 只改变取样时刻分布或数量。`temporal_*` 遍历密集试验内等间隔锚点，分开看中心与轴向变化，步长为 20、100、200 ms。
3. `paired_motion_*` 先独立预测两条轨迹，再取预测之差，与真实位移之差比较。`negative_*` 是等宽特征负对照。`skill = 1 − SSE / SSE零差`，可为负。误差按三维向量平方范数计算，方向目标使用单位向量的弦差，不能当角度。
4. `event_*` 用有限的训练范围质量数据读出脉冲事件。`impulse_*` 在新种子的其他动作上做同步的离线校准，验证 6 倍到 12 倍强度转移。`impulse_+020ms.npz` 包含按世界的损失和各输入块对动作差的单步 Shapley 分解。各向量求模前可加，取均方根和中位数后不能加。
5. `lo, hi` 通常是逐点 95% 区间。`family_lo, family_hi` 用各实验族说明的同时校正。负对照双项用 `pair_lo, pair_hi`。配对区间固定动作并在每个种子、动作内重采完整世界。表征区间以当前已拟合的诊断器为条件。不要把 50 Hz 连续帧或两个卡型当作大量独立重复。



## 后续加入的诊断表

- `edge_rates.csv`、`edge_limits.csv` 与 `edge_pairs.csv` 对应 19621 的八档独立确认及一次同世界复测。`edge_worlds.csv` 中的 sequence 从 170 到 200 g 递增，前缀 s 后每位表示成败，second_185 单列。`edge_reversals.csv` 的 clip=0 是总计。
- `prefix_outcomes.csv` 首次确定共同在险世界，选择不读取后续接管分支。`onset_effects.csv` 中 gain 为当前接管相对全程回放，early 为首步接管相对当前接管，均另报扣基准效应。ms=−1 表示不接管，family 记录校正族的大小。偏差序列 `G*_deviation.npz` 保存指令切换前后误差、未覆盖的候选动作对源的均方根差和门控步，索引止于该分支 `last_tick`。
- `rescue_scores.csv` 把 18541 的独立在线 C 的预测误差按另一次同世界干预的成败分层。saved 为 S 败且 L 成，both_fail 为两组都败。标题中的救回是配对成败方向。两条模拟历史可能有数值分叉。`rescue_overlap.csv` 按实际位移量级、量级与动作的交叉分层作描述性重加权。ess 为归一化权重平方和的倒数。该分析用到了事后信息，不可用于策略输入。

## 按跟踪精度重算

`precision_worlds.csv` 保存两批确认、五档质量的全部控制组的全程峰值，`max_cm` 是厘米，`max_deg` 是度。原本失败的世界数据止于初次失败。`precision_grid.csv` 逐格列出门槛与通过数上下界，`precision_pairs.csv` 列出配对差上下界。`precision_duration_worlds.csv` 对 25 mm、30° 给出持续时间，A 从未完成所以不再计算持续性。`peak_run_lower` 只计确实超限的连续长度，`peak_run_upper` 连可能超限的步也计入，步数乘 20 得控制周期毫秒数。`first` 是可能超限首步，−1 表示没有。`precision_duration.csv` 把原本失败一律保留，再施加连续超限标准。`precision_matched.csv` 中 passes 估计的分母为 1,280 对，峰值与运动段均值等连续量只看双方原本都成功的样本。详见 `gen/tolerance.md`。

`edge_repeat_inputs.csv` 比较 185 g 原始设置及重复设置中的 32 个数组，按 C 顺序读取内存字节并计算 SHA256，分别列出形状、类型和两次摘要。`edge_repeat_trace.csv` 对照各动作第 0 行、两边同期有效的帧，`first_*` 为逐元素首次出现差异的零基控制步，−1 为未出现。`raw_over_01` 是任一原始输出绝对差首次大于 0.01 的步，`target_over_01rad` 对实际位置目标用 0.01 rad。初态与第一步指令相同不能保证以后观测相同。这里只检查仿真数值重复性，没有识别底层线程、接触算法各自的贡献。

`grip_direction.csv`、`grip_time.csv` 和 `grip_effects.csv` 只重用 C 组，按种子比较起点在笔局部 X 上等距正向与负向偏移。差值为负向减正向。`clip=0` 表示十段总体。`elapsed_ms` 从重置起算，`motion_ms` 以转动起点为零。曲线统计在相应时刻仍未失败的世界数，分母从未改变。`first1s_motion_fail` 和 `first3s_motion_fail` 包含保持期失败。时段与动作细分都是事后检查，预先指定的整段对比另见 `independent_tests.csv`。

`factorial_effects.csv` 在 350 g 的四个条件下分析 C，interaction 为降载后减横向惯量的效应再减去原载荷下减惯量的效应。按批次、动作对齐世界。两批合并为描述性对照，与第二批预设的七项检查区分。


## 精简版也能直接读取的配对窗口

`tables/paired_examples.npz` 取种子 18119 十种条件在十段动作内的第 0 行。抽样未参考成功与否。用同一世界 12 倍线力设置中的施力时刻作为所有条件的共同对齐点。相对步为 −1、0、1、2、3、5、10、15、20、30。除该外力设置外，其他条件不施力。为方便定位预先知道了事件时刻，连续部署时没有这个先验。这个样本用于开发读出流程，不宜视为独立重复或总体估计。

- 前三维按条件、动作和相对时刻排列。表征历史的末帧是当前决策 t，历史长 11 帧，跨度 200 ms。`obs`、`action`、`eff`、`h3` 可用作控制发出后的预测输入。`visible` 表示历史有效。`target` 是实际伺服目标，可能含编码器偏置，保留在审计区。
- `horizon` 依次为 1、5、10 步。`state_after`、`future_contact` 的第四维为这些跨度。`available` 同时检查目标是否在本回合内，不能跨越首次终止。无效浮点样本为 NaN，离散缺失用零占位。`state_before`、`prior_contact` 第四维长度 1。`physical_*` 是每个条件、动作的实际物理数组。`peak` 为峰值重量倍数，`delay` 用控制步，`unit_direction` 为线力方向。
- 读取函数 `aligned` 返回两份彼此隔离的策略输入、两份真实运动标签以及审计信息。只保留两边都观测得到的窗口。示例内 35 与 150 g 在三个预测跨度均可取 100 对，整份样本共有 984 个有效输入时刻。不要把同世界两侧同时输入部署预测器。若要比较干预额外运动，先分别预测再做差。

```python
from pathlib import Path
import sys
sys.path.insert(0, "gen")
from paired_example import load, aligned

sample = load(Path("tables/paired_examples.npz"))
(x0, x1), (y0, y1), info = aligned(sample, "base", "mass150", horizon=5)
print(x1["obs"].shape, x1["h3"].shape, info["tick"].shape)
change = y1["center_change_mm"] - y0["center_change_mm"]
print(change.shape)
```

`tables/future_folds.csv` 是后续研究可选的动作隔离方案。这里**没有使用该方案重新拟合或优化策略**。它覆盖密集动态与独立脉冲两批共 4,160 条完整 C 轨迹。每轮将一个完整动作分给独立评估，下一个动作只以基础条件做校准，其余八段只在指定基础条件拟合诊断器。其他样本一律标为 unused。基础条件是种子 18119 的 20、35、55、75 g，以及种子 18541 的无外力和 1.5 倍峰值。指定的条件混合不等于还原训练分布。按 held_out 选择一轮后，再按 job、clip、seed 关联 `trajectory_index.csv`，所有行、相邻时间和反事实条件随动作隔离。不要在不同折之间选择最好的模型、档位或成绩。十段动作已列入原始策略的发布配方，任何这样的留出都只能针对后续诊断器。

