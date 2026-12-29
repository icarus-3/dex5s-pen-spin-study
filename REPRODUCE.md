# 复现指南 / Reproduction guide

[Release v1.0.0](https://github.com/icarus-3/dex5s-pen-spin-study/releases/tag/v1.0.0) · [SHA-256](SHA256SUMS) · [English](README.md) · [简体中文](README.zh-CN.md)

仓库中的 `source/` 便于审阅。完整实验需要配套数据，请在解压后的目录中执行实验脚本。只核对首页数据时，在仓库根目录运行 `python3 scripts/check_results.py` 即可。

The source tree is provided for review. Run the analysis scripts inside the corresponding extracted package so that the archived data are available. To check only the README, run `python3 scripts/check_results.py` at the repository root.

## 1. 第二轮快速复算 / Phase II quick check

[下载轻量包 / Compact ZIP](https://github.com/icarus-3/dex5s-pen-spin-study/releases/download/v1.0.0/Dex5s-OOD-analysis.zip) · 119 MiB

包含所有首回合的精简结果表、脚本、交互页面、配对特征样本和一组完整 150 g 实验。以下步骤在 macOS 或 Linux 上使用 Python 3.12，不需要 GPU。请将下载文件与仓库中的 SHA256SUMS 放在同一个空目录。

Includes all first-episode summaries, code, offline exhibits, paired feature samples and one complete 150 g setting. Use Python 3.12 on macOS or Linux. No GPU is required. Put the ZIP and a copy of the repository SHA256SUMS in a fresh directory.

```bash
grep '  Dex5s-OOD-analysis.zip$' SHA256SUMS | shasum -a 256 -c -
unzip -q Dex5s-OOD-analysis.zip
python3.12 -m venv .venv
source .venv/bin/activate
cd Dex5s-OOD-analysis
python -m pip install -r abc/analysis-requirements.txt
python gen/reproduce.py --mode quick
cd ..
```

预期核验 407,680 个首回合、378 个曲线条目和 378 个配对估计。快速复算只使用存档数据。

Expect 407,680 first episodes, 378 curve entries and 378 paired estimates. This checks archived results without rerunning the simulator.

## 2. 第一轮完整包 / Phase I full archive

[下载 / Download](https://github.com/icarus-3/dex5s-pen-spin-study/releases/download/v1.0.0/Dex5s-study.zip) · ~1.15 GiB

在下载目录核验文件和 46,080 条主实验记录。只需 Python 标准库。Run from the download directory to verify the archive and 46,080 main trial rows with the Python standard library.

```bash
grep '  Dex5s-study.zip$' SHA256SUMS | shasum -a 256 -c -
unzip -q Dex5s-study.zip
python3 Dex5s-ABC/abc/verify.py
```

## 3. 第二轮完整包 / Phase II full archive

从 Release 下载 21 个分卷（后缀 aaa 至 aau），共约 10.15 GiB。准备至少 25 GiB 可用空间，另为完整复算预留临时空间。需要 zstd 和 tar。可用以下 GitHub CLI 命令批量下载，也可手动下载后跳过第一条命令。

Download all 21 parts (aaa through aau, about 10.15 GiB) from the release. Allow at least 25 GiB of space plus extra for reanalysis. Install zstd and tar. Skip the first command if downloaded manually. Use a fresh directory with a copy of SHA256SUMS.

```bash
gh release download v1.0.0 -R icarus-3/dex5s-pen-spin-study -p 'Dex5s-Generalization.tar.zst.part-*'
grep '  Dex5s-Generalization.tar.zst.part-' SHA256SUMS | shasum -a 256 -c - &&
  cat Dex5s-Generalization.tar.zst.part-aa[a-u] | zstd -dc | tar -xf -
cd Dex5s-Generalization
shasum -a 256 -c SHA256SUMS
```

沿用第一节的 Python 环境。完整版含 10,330 条完整轨迹、控制指令、物理参数和选定中间特征。下列命令使用存档数据重建结果。数据划分与时间对齐见 [DATA.md](source/phase2/DATA.md)。

Use the Python environment from section 1. The full package includes 10,330 complete trajectories, commands, physical parameters and selected activations. Rebuild results from archived arrays with the commands below. See [DATA.md](source/phase2/DATA.md) for splits and alignment.

```bash
python gen/verify_transfer.py
python gen/verify_raw.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python gen/reproduce.py --mode full
```

## 4. 重新仿真 / New simulation runs

重新仿真需要 NVIDIA GPU 和各包 README 中锁定的环境。保留原始录制库，使用独立输出目录。GPU 浮点差异可能改变个别回合的成败。结果中的 ID/OOD 依据公开配置，检查点未包含完整训练采样历史。

For GPU reruns follow the environment and simulation commands in each archive’s README. Preserve the original recording bank and use a separate output directory. GPU numerical differences can change individual outcomes. ID/OOD refers to the published configuration. The checkpoint does not provide the complete training history.

[Unitree upstream](https://github.com/unitreerobotics/unitree_dex5s_pen_spin) · [BSD 3-Clause notice](UNITREE-LICENSE.txt) · [Versions](results/pinned.json)
