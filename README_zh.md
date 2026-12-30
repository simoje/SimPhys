<h1 align="center">
  <img src="docs/assets/simphys.jpg" alt="SimPhys · Physics-informed in-context learning" width="100%">
</h1>

<p align="center">
  <strong>面向小样本材料科学研究的物理先验上下文学习模型</strong>
</p>

<p align="center">
  <a href="README.md">English</a> · 简体中文 &nbsp;|&nbsp;
  <a href="#核心特性">特性</a> · <a href="#快速上手">上手</a> · <a href="#基准表现">基准</a> · <a href="#方法与架构">架构</a> · <a href="#复现实验">复现</a>
</p>

<p align="center">
  <a href="https://github.com/simoje/SimPhys/actions/workflows/ci.yml"><img src="https://github.com/simoje/SimPhys/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://colab.research.google.com/github/simoje/SimPhys/blob/main/notebooks/quickstart_steels.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-087F78" alt="MIT License"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-306998" alt="Python 3.10+"></a>
  <a href="https://github.com/soda-inria/tabicl"><img src="https://img.shields.io/badge/Backbone-TabICLv2-15344F" alt="TabICLv2"></a>
  <a href="https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_steels/"><img src="https://img.shields.io/badge/MatBench_Steels-74.34_MPa-0B5394" alt="MatBench Steels 74.34 MPa"></a>
</p>

**多材料物理表征与预训练 Tabular Transformer 深度结合，在稀缺实验数据上实现免微调、高精度的材料性能预测。**

在材料研发中，高质量实验数据往往高度稀缺，纯数据驱动模型难以仅凭数百条样本捕获元素间的非线性物理耦合。**SimPhys** 将**领域物理表征**与**预训练上下文学习（In-Context Learning）**解耦：把物理冶金热力学、电子结构与弹性力学先验编码为 63 维结构化描述符，输入开源层次化 Tabular Transformer 模型 [TabICLv2](https://github.com/soda-inria/tabicl)（BSD-3-Clause）。模型直接以历史实验记录作为上下文，对新配方执行单次前向批量预测——**无需梯度微调，无需针对任务反复训练**。

> **MatBench `matbench_steels` Official 5-Fold CV**
>
> **74.34 MPa** 5-fold Mean MAE（较[公开单项榜首](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_steels/)低约 **1.05 MPa**） · **~75 s** 完成完整 5-fold 评测 · **单张 RTX 4060（8 GB）**

---

## 核心特性

- **零微调上下文推理（Gradient-Free ICL）**：直接将小样本实验数据作为上下文送入 TabICLv2，单次前向即可完成批量预测，天然规避传统深度网络在小样本上的过拟合与训练开销。
- **领域物理先验注入（Physics-Informed Priors）**：内置核准自经典物理冶金文献的 63 维解析描述符，显式引入电子结构、二元混合焓、弹性错配与析出相化学计量关系等物理约束。
- **双尺度条件中位数估计（Dual-Scale Conditional Median）**：对非负物理量分别在原始尺度与对数尺度上执行条件中位数估计并等权融合，契合 $L_1$（MAE）误差准则，并在对数逆变换中规避均值估计引入的 Jensen 偏差。
- **表征与内核解耦（Domain-Agnostic Engine）**：`SimPhysRegressor` 推理内核与领域特征插件完全解耦，当前内置多合金物理冶金模块，并支持无缝接入其他材料体系的数值描述符。

---

## 快速上手

> **浏览器免安装试驾**：[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/simoje/SimPhys/blob/main/notebooks/quickstart_steels.ipynb) — 在 Google Colab 免费 T4 GPU 上直接体验快速算例，并一键复现官方 5-fold `matbench_steels` 评测。

以典型的 **Fe–Ni–Co–Mo–Ti（类马氏体时效钢）** 体系为例，直接以 312 条公开钢材实验记录作为上下文，推演 **Ti 含量由 1 at.% 提升至 2 at.%**（相应降低 Fe 含量，Ni/Co/Mo 保持不变）对屈服强度的强化效应。

在项目根目录安装 SimPhys 及公开数据集加载器（首次运行会自动获取数据集与开源预训练权重）：

```bash
python -m pip install -e ".[materials]" matminer
```

```python
from matminer.datasets import load_dataset
from simphys import SimPhysRegressor
from simphys.domains.metallurgy import MetallurgyFeaturizer

data = load_dataset("matbench_steels")
alloys = [
    "Fe0.70Ni0.18Co0.08Mo0.03Ti0.01",
    "Fe0.69Ni0.18Co0.08Mo0.03Ti0.02",
]

featurizer = MetallurgyFeaturizer()
X = featurizer.fit_transform(data["composition"])
X_new = featurizer.transform(alloys)

# 若本机具备 GPU，可将 device 设为 "cuda"
model = SimPhysRegressor(device="cpu", n_estimators=4)
strength = model.fit_predict(X, data["yield strength"], X_new)

for alloy, mpa in zip(alloys, strength):
    print(f"{alloy}  {mpa:.0f} MPa")
```

CPU 环境（`n_estimators=4`）下的预测输出：

| 候选配方（原子百分比） | 预测屈服强度 |
|---|---:|
| Fe₇₀Ni₁₈Co₈Mo₃Ti₁ | 1,247 MPa |
| Fe₆₉Ni₁₈Co₈Mo₃Ti₂ | 1,389 MPa |

模型清晰捕捉到了 Ti 增量引发的显著析出强化趋势（**+142 MPa**）。迁移至自有数据时，仅需将 `data["composition"]` 替换为化学式列表（下标为原子数比，质量百分比需先换算），并将 `data["yield strength"]` 替换为对应实测目标值即可。

---

## 基准表现

[MatBench v0.1](https://matbench.materialsproject.org/) 的 `matbench_steels` 基准要求仅依据名义化学成分预测 312 种钢材的屈服强度。评测遵循官方 5-fold 交叉验证（5-fold CV）划分，每条样本仅在其对应的 test fold 中被预测一次，汇总指标为 5-fold 等权均值。全部 312 条样本中，**244 条（78.2%）的绝对误差控制在 100 MPa 以内**。

![312 条钢材样本的预测值与实测值，以及绝对误差的累积分布。244 条样本的绝对误差不超过 100 MPa。](docs/assets/steels-zh.png)

### 横向基准对比

下表按 5-fold Mean MAE 升序排列（单位：MPa，数值越低越好）。对照方法成绩均引自官方 [MatBench 钢材单项排行榜](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_steels/)。

| 方法 | Mean MAE ↓ | Fold Std ↓ | Mean RMSE ↓ | Peak Max Error ↓ |
|---|---:|---:|---:|---:|
| **SimPhys** | **74.34** | 10.42 | 110.01 | 611.05 |
| TabPFN-MatSelect-HYD | 75.38 | 10.68 | 110.80 | 711.19 |
| Atomic-AffQRF | 75.54 | 8.14 | 107.48 | 423.55 |
| TPOT-Mat | 79.95 | 13.59 | 115.37 | 522.62 |
| MODNet (v0.1.12) | 87.76 | 12.22 | 144.77 | 1121.05 |

> 在官方 5-fold CV 的核心排序指标 MAE 上，SimPhys 取得了优于当前公开榜首的表现（低约 **1.05 MPa**）；在受极端离群样本主导的 Fold Std 与 Peak Max Error 维度上，与树/核类方法（如 Atomic-AffQRF）呈现互补特征。
>
> 完整评测产物：[评测脚本](benchmarks/matbench_steels/run_simphys.py) · [汇总报告](benchmarks/matbench_steels/report.json) · [逐样本预测归档](benchmarks/matbench_steels/results.json.gz)

### 消融实验：物理先验与条件中位数的贡献

在固定官方 5-fold 划分、预训练权重、随机种子、双尺度融合策略及各 fold 独立实例化的前提下，开展 2×2 控制变量消融（5-fold Mean MAE，单位：MPa）：

| 输入特征配置 | Conditional Mean | Conditional Median |
|---|---:|---:|
| 原子分数 + 质量百分比 | 76.27 | 75.44 |
| 原子分数 + 质量百分比 + **63 维物理描述符** | 75.99 | **74.34** |

- **物理先验增益**：在 Conditional Median 输出下，引入 63 维解析物理特征使 5-fold Mean MAE 降低 **1.11 MPa**（`75.44 → 74.34 MPa`）。
- **推断准则增益**：在完整特征下，采用 Conditional Median 较 Conditional Mean 进一步降低 **1.66 MPa**（`75.99 → 74.34 MPa`）。
- *注：上述差值均基于 [report.json](benchmarks/matbench_steels/report.json) 中的全精度浮点结果计算。*

### Per-Fold 明细与评测协议

| Fold | 测试样本数 | MAE (MPa) | RMSE (MPa) | Max Error (MPa) |
|---:|---:|---:|---:|---:|
| 0 | 63 | 88.18 | 125.91 | 419.94 |
| 1 | 63 | 60.92 | 84.36 | 399.13 |
| 2 | 62 | 65.29 | 91.01 | 422.05 |
| 3 | 62 | 83.76 | 125.29 | 611.05 |
| 4 | 62 | 73.53 | 123.49 | 560.37 |

- **Fold 隔离协议**：每个 fold 独立初始化特征提取器与回归器，元素词表与零方差列筛选仅在 train fold 上拟合；推理记录阶段仅向模型暴露 test inputs（`include_target=False`）。全部指标均可由 [results.json.gz](benchmarks/matbench_steels/results.json.gz) 独立验算。
- **确定性配置**：原始尺度与对数尺度各配置 32 个估计器，随机种子分别固定为 `42 + fold` 与 `142 + fold`。
- **硬件耗时**：单张 NVIDIA RTX 4060（8 GB）上完成数据加载后的完整 5-fold 评测耗时约 **75 s（~1.2 min）**，不含首次权重下载及消融对照。
- **持续验证**：面向独立外部数据集与更多材料体系的跨领域泛化验证正在持续推进中。

---

## 方法与架构

SimPhys 采用两级解耦流水线，将领域物理知识与通用 Tabular 基础模型清晰分离：

> **名义化学成分** &nbsp;──▶&nbsp; **领域物理表征层**（63 维解析描述符 + 元素分数） &nbsp;──▶&nbsp; **双尺度 TabICLv2 内核** &nbsp;──▶&nbsp; **条件中位数预测**

### 1. 领域物理表征层（Physics Prior Layer）

在前述快速上手算例中，当 Ti 原子分数从 1% 增至 2% 时，系统计算的 Miedema 混合焓由 **−2.42** 变为 **−3.21 kJ/mol**，同时 Ni₃Ti 的化学计量析出代理指标同步上升。模型不仅能看到元素含量，还能直接利用元素间的电子、热力学与弹性耦合规律。

[多合金物理表征插件](simphys/domains/metallurgy.py) 将每条成分独立映射到六组共 63 维物理描述符，再拼接原子分数与质量百分比。在钢材任务中，每个 fold 有 14 个元素进入词表，共得到 **91 列输入特征**：

| 特征组 | 维数 | 代表性物理量 |
|---|---:|---|
| 通用合金参数 | 5 | 原子尺寸错配（$\delta_r$）、理想构型混合熵、价电子浓度、电负性离散度、活跃元素数 |
| Morinaga 电子参数 | 5 | Fe/Ni 基平均 $d$ 轨道能级（$M_d$）、键级（$B_o$）及其统计量 |
| Miedema 混合焓 | 6 | 混合焓 $\Delta H_{\text{mix}}$ 及绝对值、元素对混合焓标准差、浓度加权极值对与固溶判据 $\Omega$ |
| 弹性与晶格错配 | 10 | Voigt/Reuss 剪切模量、Voigt 体积模量、Pugh 韧脆比、Labusch 错配及熔点混合统计量 |
| 相稳定与元素分组 | 21 | Schaeffler 铬/镍当量、Andrews 相变温度近似、碳化物形成元素及间隙/$d$ 区元素含量 |
| 析出与主元畸变 | 16 | Ni₃Ti、Ni₃Al、NiAl、M₂C、MC、Fe₂Mo 化学计量代理项、IIW 碳当量、层错能近似及相对主元 $c^{2/3}$ 畸变 |

`matbench_steels` 涉及的全部 91 个二元元素对混合焓均直接核准自 [Takeuchi 与 Inoue (2005) 表 1–3](https://doi.org/10.2320/matertrans.46.2817)。相变与析出指标作为结构化成分代理量使用，实际微观组织与强度同时受热处理制度、晶粒尺寸及热机械加工历史影响。

### 2. 解耦上下文推断内核（Domain-Agnostic ICL Engine）

[通用推断内核](simphys/core/icl_engine.py) 将已知实验成分与测量值作为上下文输入预训练 TabICLv2 回归器。条件中位数估计（`output_type="median"`）与 $L_1$（MAE）误差准则相契合；对于非负物理性质，模型分别在原始尺度与 `log1p` 尺度上预测，经 `expm1` 还原后等权平均。

当目标包含负值时，引擎自动回退至原始尺度。拓展至非金属或其他材料体系时，可直接向 `SimPhysRegressor` 传入对应的领域数值特征表，无缝复用同一套上下文推断内核。

---

## 复现实验

在完成快速上手的安装后，补充 MatBench 与测试依赖（`--no-deps` 用于保留 TabICLv2 与 matminer 所需的较新版本依赖）：

```bash
python -m pip install --no-deps matbench==0.6
python -m pip install pytest
python benchmarks/matbench_steels/run_simphys.py --device cuda --n-estimators 32 --output-type median --out-dir runs/steels --report-path runs/steels/report.json
```

- **复现完整 2×2 消融实验**：在最后一条命令末尾追加 `--run-ablation`，四组对照结果写入 `runs/steels/report.json`，同时导出标准 gzip 压缩的 `runs/steels/results.json.gz`。
- **仅使用 CPU**：将 `--device cuda` 改为 `--device cpu`。
- **运行单元测试**：执行 `python -m pytest -q`，校验物理描述符、Takeuchi–Inoue 参数表、train fold 词表锁定、消融模式与 gzip 归档读写一致性。

*参考验证环境：Python 3.11 · PyTorch 2.6 · TabICL 2.2.1 · pymatgen 2026.10 · MatBench 0.6。*

---

## 引用与许可

SimPhys 源代码采用 [MIT License](LICENSE) 开源；第三方库、预训练权重及公开数据集遵循各自原始许可条款。

- [TabICLv2](https://arxiv.org/abs/2602.11139) · Qu 等，2026。层次化 Tabular 基础模型与上下文学习（BSD-3-Clause）。
- [MatBench](https://doi.org/10.1038/s41524-020-00406-3) · Dunn 等，2020。材料性能预测公开基准。
- [二元液态混合焓参数](https://doi.org/10.2320/matertrans.46.2817) · Takeuchi 与 Inoue，2005。参见表 1–3。

```bibtex
@misc{simoje2026simphys,
  author       = {Simoje},
  title        = {SimPhys: Physics-Informed In-Context Learning Model for Small-Sample Materials Science},
  year         = {2026},
  howpublished = {\url{https://github.com/simoje/SimPhys}}
}
```
