# 宇树 Dex5s 转笔策略能适应多大的变化？

[English](README.md) · **简体中文** · [消融报告](reports/Dex5s-ABC.pdf) · [泛化报告](reports/Dex5s-OOD.pdf) · [示例视频](reports/Dex5s-clip002.mp4) · [实验数据与复现包](https://github.com/icarus-3/dex5s-pen-spin-study/releases/tag/v1.0.0)

本研究在仿真中测试[宇树公开的 Dex5s 转笔策略](https://github.com/unitreerobotics/unitree_dex5s_pen_spin/tree/0f39c6abad551d3d796b335b89b9449cfda1da9d)。全程冻结权重，使用 10 段已知动作。**实时反馈能让策略适应更重的笔，但观测严重滞后时，固定回放反而更可靠。**

## 三种控制方式

同一行各组使用配对的初态与外部条件，保留底层关节伺服。A 只跟踪参考轨迹。B 叠加每段动作预录的一条成功残差序列。C 根据实时观测生成残差。表中为整段动作完成率。

| 实验条件 | 每组次数 | A 零残差 | B 固定回放 | C 实时策略 |
|---|---:|---:|---:|---:|
| 第一轮 · 随机化物理参数，无额外扰动 | 7,680 | 0% | 29.0% | 94.6% |
| 第一轮 · 随机化物理参数，开启训练扰动 | 7,680 | 0% | 20.2% | 87.2% |
| 第二轮 · 标准笔 35 g | 1,280 | 0% | 65.7% | 98.0% |
| 第二轮 · 重笔 150 g | 1,280 | 0% | 0% | 87.9% |
| 第二轮 · 重笔 350 g | 1,280 | 0% | 0% | 4.5% |

第一轮主实验共 46,080 次。第二轮共 296 个设置、407,680 个首回合，包含额外对照。两轮的录制库和测试背景不同，只在同一行内比较控制方式。[第一轮统计](results/main_full.csv) · [质量确认](results/confirm_curves.csv) · [配对差值](results/confirm_pairs.csv)

![冻结策略在不同笔质量下的完成率](reports/mass.png)

## 三个值得复核的发现

- **固定回放还有提升空间。** 在独立的 35 g 复核中，单条回放完成 409/640，多条成功残差取逐帧均值后为 491/640，实时策略为 628/640。[复核表](results/strict_rates.csv)
- **受扰后接管有实际收益。** 施加峰值为笔重力 12 倍的脉冲，受力首步结束后才切换到实时控制。在 611 个可比较环境中，49 个仅接管成功，3 个仅继续回放成功。扣除无外力差异后，净增 7.53 个百分点，校正区间为 4.91 至 10.31 个百分点。[配对实验](results/prefix_effects.csv)
- **闭环也会失效。** 固定视觉延迟达到 1 秒时，C 只完成 122/640，B 完成 427/640。持续延迟与偶发丢帧需分开解释。[延迟实验](results/delay_pair.csv)

公开配置的质量范围为 20–75 g。这里的分布外表现只针对指定物理量、背景和评分标准。数据支持已知动作上的固定补偿与闭环纠偏。尚未验证独立新花式或真实硬件上的泛化。离线特征读出也无法证明策略显式估计质量。

## 查看和复现

下载后用桌面浏览器离线打开 [A/B/C 回放](https://github.com/icarus-3/dex5s-pen-spin-study/releases/download/v1.0.0/Dex5s-replay.html)、[九轴曲线](https://github.com/icarus-3/dex5s-pen-spin-study/releases/download/v1.0.0/Dex5s-OOD-curves.html) 或 [三维案例](https://github.com/icarus-3/dex5s-pen-spin-study/releases/download/v1.0.0/Dex5s-OOD-cases.html)。

- 课堂展示可直接查看上方报告，或运行 `python3 scripts/check_results.py` 核对表中数字，无需 GPU。
- 快速复算请下载 [轻量包](https://github.com/icarus-3/dex5s-pen-spin-study/releases/download/v1.0.0/Dex5s-OOD-analysis.zip)（约 119 MiB）。[双语复现步骤](REPRODUCE.md) 包含完整数据下载、校验和解压方法。
- [第一轮源码](source/phase1/abc) · [第二轮源码](source/phase2/gen) · [数据字典](source/phase2/DATA.md) · [版本记录](results/pinned.json) · [上游 BSD 许可](UNITREE-LICENSE.txt)

本仓库为独立复现实验，与宇树官方发布分开维护。
