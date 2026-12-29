# How far does the Unitree Dex5s pen-spinning policy generalize?

**English** · [简体中文](README.zh-CN.md) · [Ablation report](reports/Dex5s-ABC.pdf) · [Generalization report](reports/Dex5s-OOD.pdf) · [Video](reports/Dex5s-clip002.mp4) · [Data and code](https://github.com/icarus-3/dex5s-pen-spin-study/releases/tag/v1.0.0)

We evaluated [Unitree’s published policy](https://github.com/unitreerobotics/unitree_dex5s_pen_spin/tree/0f39c6abad551d3d796b335b89b9449cfda1da9d) in simulation on ten known motions with frozen weights. **Live feedback helped with heavier pens. With a long visual delay, fixed replay was more reliable.**

## Paired controls

Each row matches initial conditions and external inputs across controllers. All retain joint servos. A tracks the reference alone. B adds one successful prerecorded residual sequence per motion. C generates residuals from current observations. The outcome is completion of the entire motion.

| Condition | Trials per arm | A · Zero residual | B · Fixed replay | C · Live policy |
|---|---:|---:|---:|---:|
| I · Randomized physics, no extra disturbance | 7,680 | 0% | 29.0% | 94.6% |
| I · Randomized physics, training disturbances | 7,680 | 0% | 20.2% | 87.2% |
| II · Standard pen, 35 g | 1,280 | 0% | 65.7% | 98.0% |
| II · Heavy pen, 150 g | 1,280 | 0% | 0% | 87.9% |
| II · Heavy pen, 350 g | 1,280 | 0% | 0% | 4.5% |

Phase I had 46,080 main trials. Phase II covered 296 settings and 407,680 first episodes including additional controls. The recording banks and background conditions differ between phases. Compare controllers within rows. [Phase I](results/main_full.csv) · [Mass sweep](results/confirm_curves.csv) · [Paired estimates](results/confirm_pairs.csv)

![Completion by pen mass](reports/mass.png)

## Three checks on the interpretation

- **Replay quality matters.** In an independent 35 g check, a single recording completed 409/640 trials. Averaging successful residuals frame by frame raised this to 491/640. The live policy completed 628/640. [Reset check](results/strict_rates.csv)
- **Feedback helped after a disturbance.** With a pulse peaking at 12 times the pen’s weight, control switched only after the first affected step. Of 611 eligible pairs, 49 succeeded only with live takeover and 3 only with continued replay. The sham-adjusted gain was 7.53 percentage points (adjusted interval 4.91–10.31). [Paired intervention](results/prefix_effects.csv)
- **Delayed feedback can hurt.** With a fixed one-second visual delay, C completed 122/640 trials and B completed 427/640. Occasional frame drops are a different intervention. [Delay results](results/delay_pair.csv)

The published mass range is 20–75 g. Physical generalization depends on the tested variable, background and scoring rule. The results support fixed compensation and online correction for known motions. Transfer to independent new tricks and physical hardware remains untested. Offline feature probes cannot establish explicit mass estimation.

## Explore and reproduce

Download the [A/B/C replay](https://github.com/icarus-3/dex5s-pen-spin-study/releases/download/v1.0.0/Dex5s-replay.html), [interactive curves](https://github.com/icarus-3/dex5s-pen-spin-study/releases/download/v1.0.0/Dex5s-OOD-curves.html) or [3D cases](https://github.com/icarus-3/dex5s-pen-spin-study/releases/download/v1.0.0/Dex5s-OOD-cases.html) and open locally in a desktop browser. Reports and interactive exhibits are in Chinese.

- Run `python3 scripts/check_results.py` to check the summary numbers without a GPU.
- Download the [compact package](https://github.com/icarus-3/dex5s-pen-spin-study/releases/download/v1.0.0/Dex5s-OOD-analysis.zip) (119 MiB) for offline reanalysis. See the [reproduction guide](REPRODUCE.md) for full data, checksums and extraction.
- [Phase I code](source/phase1/abc) · [Phase II code](source/phase2/gen) · [Data dictionary](source/phase2/DATA.md) · [Pinned versions](results/pinned.json) · [Upstream BSD license](UNITREE-LICENSE.txt)

This is an independent evaluation of Unitree’s release.
