# 字段与试验设计

## 计分单位

一行对应某一控制器在一个仿真环境中的首回合。主实验的单行主键是 d、seed、clip、row、group。配对时只去掉 group，比较扰动强度时也去掉 d。world 为该批次内的环境号，等于动作序号（从 0 起）乘以每动作环境数，再加 row。不同批次不能仅按 world 合并。每个 seed 的十个动作使用不同的物理环境，不把同一环境重复当成新的独立样本。

| 字段 | 定义 |
|---|---|
| phase | main 主实验，mechanism 传感器与回放选择，pulse 脉冲，gate 起步切换，mass 质量控制，sensitivity 求解器检查，stress 单次施力强度 |
| d | 0 为无额外扰动，1 为训练扰动。两者都含物理随机化与观测噪声 |
| seed、reset_seed | 启动随机化种子和每组开局前复位的随机种子 |
| clip、length | 官方动作标识、运动段帧数。动作编号中没有 003 |
| row、world | 动作内行号、批次内全局环境号，均从 0 开始 |
| donor_row | 对应录制批次该动作的行号。−1 表示未指定单一跨环境来源。脉冲 S、Y 使用本环境 O 的记录 |
| mass_g、diameter_mm、length_mm | 仿真笔质量、直径、全长，单位由后缀给出 |
| com_x_mm | 沿笔身局部 x 轴的质心偏移量 |
| mu_silicone、mu_metal | 两类接触材料的滑动摩擦参数 |
| success | 到达最后一帧且没有触发 terminated 或 unstable |
| clip_completed、time_out | 达到参考末帧、触发最大时长。timeout 为二者逻辑或 |
| terminated | pen_pos_limit、pen_tilt_limit、dropped、unstable 四者逻辑或 |
| unstable | 官方数值稳定性判据。主实验汇总时剔除，配对差值按整对剔除，原始行仍保留。stress 的主要口径另见下文 |
| pen_pos_limit、pen_tilt_limit | 首次结束帧的笔中心误差与轴向角误差是否触发阈值。可同时为真 |
| dropped | 首次结束帧是否触发掉笔判据，包括低于手掌与持续触地 |
| hold_failure | 在负编号参考帧内终止 |
| last_tick、end_frame | 第一帧控制输入的 tick 为 0，官方参考帧号为 −49。两者满足 last_tick = end_frame + 49 |
| survival | 成功时为 1，失败时为 max(0, end_frame) / length |
| pos_end_cm、tilt_end_deg | 终止时笔中心误差（厘米）与轴向夹角（度） |
| avg_pos_cm、avg_tilt_deg | 从保持开始到首次结束帧（含）逐控制步平均。各组有效时长不同，不能用它单独判断谁最好 |
| rms_resid_rad | 22 维滤波后关节残差在有效时间和维度上的均方根，单位弧度 |
| quarter、onset_frame、fx_dir、fy_dir、fz_dir | 脉冲实验的动作相位分子（分母 4）、开始施力的参考帧、世界系单位方向 |
| eligible | 脉冲试验中 O 成功且全部所需分支在施力前没有先行失败。pulse 排除不稳定配对，stress 另列稳定对照 |
| peak_g、mode | 强度试验的峰值与笔重力之比、策略类型。峰值为 0 的 O 是原始计划，另有 S0、L0、Y0 三种假扰动 |
| target_g | 质量控制实验中指定的质量。与实测 mass_g 分开保存 |

## 指标与配对区间

- full、byclip、byseed 三类汇总分别在条件和控制组内进一步按动作或种子拆分。trials 为稳定回合数，n 含全部回合。rate 与 all_rate 分别使用这两个分母。wilson_low 和 wilson_high 是单组率的描述性 Wilson 95% 区间。
- pairs 表的 contrast 总是前组减后组。better、worse 为只有前组和只有后组完成的数量，both_success、both_fail 为两组一致的数量。net 为成功率差，lo、hi 为 95% 配对百分位区间。survival_net 及其上下限针对平均存活比例。CSV 中比率与差值均按 0 到 1 的比例量纲保存，差值可为负，转成百分点需乘 100。
- 区间使用固定随机种子 20261228，在测试种子与动作组合内按完整配对环境有放回重采样 10,000 次。每个环境的全部控制器共同被抽取。程序使用全局种子、分层标识和层内样本量产生独立 PCG64 随机流，以整数行号抽样。这样各项对照共享可复核的重采样权重。抽样目标限于当前权重、录制库、固定动作集合和仿真条件。附加比较为探索性，没有多重比较校正。
- 主分析以全程成功为准。按是否越过保持期再筛选会选择不同的样本，entered.csv 仅供描述。pulse_eligible.csv 按同环境可行计划筛选，同时给出 pulse_all_worlds.csv 检查筛选影响。
- residual_energy.csv 只统计 C 的成功轨迹，排除负帧。每个动作、每个扰动级别先合并三个种子的前两阶矩，再计算 22 维各关节的时间均值平方（offset_share）、逐帧均值相对该关节时间均值的平均平方（phase_share）、各帧在环境间的平均方差（variable_share），均除以总均方。mean_share = offset_share + phase_share。报告对十个动作的各比例等权平均。
- physics_bins.csv 将指定参数的官方区间等宽分为三个组。浮点外端点稍外扩以容纳边界。在主实验中按参数分层只给出关联。mass_changes.csv 对应另外的受控比较。
- pulse_eligible.csv 的 Scost 等于 S0 减 S1，LS_interaction 等于 (L1 − S1) − (L0 − S0)。正数表示 L 在冲击下比 S 少损失成功率。pulse_responses.csv 对仍在共同风险集的样本，统计相对 O 的逐关节残差差异均方根，再取试验均值。各时点分母不同。

## 初始化姿态

initial_offsets.csv 是从主实验保存的世界位姿还原的 d1 对 d0 初态差，每个物理环境一行。沿用 A 的初态，复核 B 和 C 的对应数值。把笔中心位移旋转回 d0 的笔局部坐标系，取 x 为轴向位移 slide_mm，取 y、z 的模为横向距离 lateral_mm。用相对四元数的短弧表示计算绕轴扭转 twist_deg 和笔轴偏角 swing_deg。四者的单位是毫米或度。使用 seed、clip、row 和 world 与主试验配对。

initial_profile.csv 只统计 d1，按位移或扭转角分层。signed 为真时使用带符号偏移，为假时使用绝对值。区间右闭，第一档也包含左端点。分档为描述性的事后分析，外力、关节冻结和其他物理随机化同时存在。两个偏移均在官方评测范围内，轴向扭转不改变理想圆柱的轴线方向。

## B 的逐关节序列

fixed_sequences.csv 每行是一条 B 记录的一个关节在一个控制步上的数据，按 clip、tick、joint_index 排列。原始数据在 results/bank/tapes。tick 从 0 开始，frame 从 −49 开始，time_s 等于 frame 除以 50，0 秒是运动段的第一个控制步。joint_index 是官方 22 维输出的下标，从 0 开始。joint 是相应的关节全名。

- ref_rad 为参考关节角。raw_action 为录制时的原始输出，B 将它送入原动作处理器。filtered_rad 是该帧实际的滤波残差，初始值从零开始递推。
- mean_filtered_rad 是在独立建库批次上对所有成功记录的缩放限幅指令求均值后重建的滤波残差，双精度复算。对应 M 的目标模式，用于比较。
- donor_target_rad 是建库环境中的实际目标角，已经包含该环境自己的编码器偏置。其他环境的 B 会重新施加当地偏置和冻结过程。不要把 donor_target_rad 当作其他试验的输入，也不要重复滤波 filtered_rad。
- 所有带 rad 后缀的列均以弧度计。序列按仿真器接口定义，仅用于该仿真实验。

## 固定记录与实时指令的差异

sequence_similarity.csv 按动作与扰动条件，计算独立建库的 B 和 M 序列与主实验 C 成功记录之间的角度差。每个动作先合并各测试种子的运动阶段，剔除保持期。用每帧各关节在成功环境间的总体方差，加上该帧 C 均值与固定记录的差的平方，得到均方差。以成功次数为权重合并，再对参考帧和关节取平均、开平方，换算为度。sequence_similarity_by_joint.csv 保留 22 个关节各自的结果。

C_rms_deg 是 C 与零残差的均方根差。C_minus_B_rms_deg 和 C_minus_M_rms_deg 是相对于 B 与 M 的均方根差。B_fractional_mse_reduction 是以零残差作基准，替换为 B 后的相对均方误差降幅，M 同理。均比较高层滤波残差，和手指实际达到的关节角不同。即使某个 B 回合提前失败，完整固定序列依然存在。本表仅衡量指令相似度，不能解释为成功率贡献。报告按十个动作等权平均。

## 补充组与时间窗

- gate 的 B 和 C 独立重复主实验。BC 使用 B 的保持期，进入运动段后转为 C。CB 使用本环境 C 的保持记录，运动段转为 B。H、Z、Lag 都以 B 起步，分别保持末帧残差、输入零残差、延迟 5 个控制步回放。术语中的保持期是连续 49 个负帧，时长约 1 秒。
- mechanism 的 P 只替换 6 维笔观测，J 只替换 44 维关节观测，均取所选跨环境示范的同帧值。R 在 16 条其他成功记录中均衡分配。M 先缩放并裁剪所有成功记录，再取均值、逆缩放并送入原滤波器。
- pulse 和 stress 中的 O 是本环境自己的闭环无外力记录。各分支至施力第一步结束前都采用 O 的原始指令。之后 S 继续回放，L 执行实时策略，Y 的笔观测取 O 同帧值，其余输入实时更新。pulse 的尾号 0 和 1 表示零外力和 1.5 倍笔重力。stress 的数值尾号除以 10 得峰值倍数。例如 L15 的峰值为 1.5 倍，S120 为 12 倍。
- stress_eligible.csv 的 L、S、Y 是各组成功率。LS_raw 是 L 减 S，LS_adjusted 再减去零外力时的 L 减 S，LY 与 YS 同理。n 为配对总数，count 为成功次数或有符号差值之和。主要口径中不稳定回合计作未完成，stress_stable.csv 另将不稳定环境整对剔除，stress_all_worlds.csv 不筛选原计划成功及施力前状态。stress_discordance.csv 将每个力度与样本口径下的结果拆成双方成功、仅前者成功、仅后者成功、双方失败。net_count 为未校正的净成功次数，adjusted_count 再扣除相同环境在假扰动时的净差。
- response_window_trials.csv 与 response_window.csv 汇总脉冲试验中以首个受力步完成时的读数为零点，第 5 至 25 个控制步的平均值，含两端。每个种子只比较 O 与零外力、1.5 倍两个强度的 S/Y/L，一共 7 个分支。对所有分支在窗口结束时仍有记录的共同环境做描述，提前结束可能引入选择偏差。pos_cm 单位是厘米，报告换算为毫米。tilt_deg 为度。rms_delta_rad 为该步相对 O 的滤波残差差异在 22 个关节上的均方根。
- L_change 为 L 受力值减对应的假扰动值。LS_error_reduction 等于 S_change 减 L_change，LY_error_reduction 等于 Y_change 减 L_change。正值表示 L 在受力后比对照少增加了误差，零不代表绝对误差为零。

## 原始数组

NPZ 可用 numpy.load(path, allow_pickle=False) 读取。每个主实验批次在 results/main/s种子_d条件/ 下。其他实验按相同结构存放。

- worlds.npz 是环境参数。各组的初态在组名加 _initial.npz 中，审计结果在 _audit.json 中。pairs.json、complete.json 保存组间匹配结果。时间序列的外力、冻结和帧号只保留摘要哈希，未逐样本全部存盘。
- clip_XXX/组名/trials.npz 保存逐回合字段和两张时间矩阵 pos_cm、tilt_deg。维度为控制步 × 环境。首次结束后的读数为 NaN。取指定回合时用 last_tick + 1 作为切片上界。
- trace.npz 仅保存该批次各动作的头几行示例，包括动作输入 action、滤波残差 eff、关节目标 cmd、实测关节角 q、观测 pen_obs、掌心坐标系的笔位姿 pen、参考 qref 与 ref_pen。为配对保持仿真批次等长，在终止后仍有未计分的数组尾部，务必按 last_tick 截断。
- poses.npz 保存种子 42 下每个动作第 0 行的实际连杆世界位姿和相对手掌的笔位姿。四元数按 xyzw 排列。三维回放以连杆实测位姿为准，显示时位置量化步长为 0.02 mm。手部外观简化只用于显示。
- C/residual_stats.npz 保存每帧成功回合的滤波残差均值和总体标准差。不是每个回合完整的全关节记录。
- bank/tapes/clip_XXX.npz 保存 B 的完整 raw、filtered、参考、传感读数、原记录行号和候选距离。bank/alternates/ 保留 R 用的其他序列。bank/donors/ 中的 C 与 S 分别为录制和同环境回放，self.json 为信号核对结果。没有为其余全部候选者存储逐帧原动作。
- pulse.npz 记录施力计划、时刻、方向、质量与合成力，stress 将其中的 1.5 倍基准力乘以相应倍率。各组 _pulse.json 保存首帧前缀与求解器核对。gate/ 中有 C_hold.npz 和各组 _gate.json。mass/ 中有核对过的惯量。sensitivity/ 中有求解器的溢出标志。

