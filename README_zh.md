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
  <a href="https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_glass/"><img src="https://img.shields.io/badge/MatBench_Glass-0.9625_AUC-0B5394" alt="MatBench Glass 0.9625 ROC-AUC"></a>
</p>

**多材料体系物理表征 × 预训练 Tabular Transformer：在稀缺实验数据上实现免微调、高精度的材料性能预测。**

在材料研发中，高质量实验数据往往高度稀缺，纯数据驱动模型难以仅凭数百至数千条样本捕获元素间的非线性物理耦合。**SimPhys** 将**领域物理表征**与**预训练上下文学习（In-Context Learning）**解耦：把物理冶金热力学、电子结构、弹性力学错配与非晶形成拓扑判据编码为结构化解析描述符，输入开源层次化 Tabular Transformer 模型 [TabICLv2](https://github.com/soda-inria/tabicl)（BSD-3-Clause）。模型直接以历史实验记录作为上下文，对新配方执行单次前向批量预测——**无需梯度微调，无需针对任务反复训练**。

> **MatBench v0.1 Official 5-Fold CV 实测表现（单张 RTX 4060，8 GB 显存）**
>
> - **`matbench_steels`（回归，312 条钢材）**：**74.34 ± 10.42 MPa** 5-fold Mean MAE（较 [MatBench 榜单](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_steels/)已公开最优 `TabPFN-MatSelect-HYD` 的 `75.38 MPa` 降低 **1.4%** · 完整 5-fold 耗时 **~75 s**）
> - **`matbench_glass`（分类，5,680 条合金）**：**0.9625 ± 0.0063** 5-fold Mean Probability ROC-AUC（优于 [MatBench 概率榜](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_glass/)已公开的 `XStack (0.9608)`、`CompGBM (0.9530)` 与 `TabPFN-MatSelect-HYD (0.9514)`，仅次于 `MODNet v0.1.12`；物理先验消融净增益 **+0.0274** · 完整 5-fold 耗时 **~3.5 min**）

---

## 核心特性

- **零微调上下文推理（Gradient-Free ICL）**：内置对称的 `SimPhysRegressor` 与 `SimPhysClassifier`，直接将小样本实验数据作为上下文送入 TabICLv2 单次前向批量推理，规避传统深度网络在小样本上的过拟合与漫长重训开销。
- **模块化解析物理先验插件**：内置两套零外部 DFT 数据、核准自经典物理文献的解析特征器——63 维**多合金物理冶金插件**，以及搭载完整 75 元素 Takeuchi–Inoue (2005) 混合焓表的 117 维**非晶 / 金属玻璃物理插件**。
- **贴合评测准则的统计推断**：对非负回归目标在原始与 `log1p` 双尺度上执行条件中位数估计（契合 $L_1$/MAE 准则并规避逆对数 Jensen 偏差）；对分类任务输出连续正类概率，兼顾 `ROC-AUC` 排序与阈值平衡准确率。
- **表征与内核解耦（Domain-Agnostic Engine）**：推理内核与领域特征插件完全分离，支持直接传入任意其他材料体系或跨学科数值描述符。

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

模型清晰捕捉到了 Ti 增量引发的显著析出强化趋势（**+142 MPa**）。进行二分类任务（如非晶金属玻璃形成能力预测）时，切换为 `AmorphousFeaturizer` 与 `SimPhysClassifier`，调用 `fit_predict_proba(X_train, y_train, X_test)` 即可直接获取连续正类概率。

---

## 基准表现

### 1. 钢材屈服强度（`matbench_steels` · 回归）

[MatBench v0.1](https://matbench.materialsproject.org/) 的 `matbench_steels` 基准要求仅依据名义化学成分预测 312 种钢材的屈服强度。评测遵循官方 5-fold CV 划分，每条样本仅在其对应的 test fold 中被预测一次，汇总指标为 5-fold 等权均值。全部 312 条样本中，**244 条（78.2%）的绝对误差控制在 100 MPa 以内**。

![312 条钢材样本的预测值与实测值，以及绝对误差的累积分布。244 条样本的绝对误差不超过 100 MPa。](docs/assets/steels-zh.png)

#### 横向基准对比（`matbench_steels`）

下表按 5-fold Mean MAE 升序排列（单位：MPa，数值越低越好）。对照方法成绩均引自官方 [MatBench 钢材单项排行榜](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_steels/)。

| 方法 | Mean MAE ↓ | Fold Std ↓ | Mean RMSE ↓ | Peak Max Error ↓ |
|---|---:|---:|---:|---:|
| **SimPhys** | **74.34** | 10.42 | 110.01 | 611.05 |
| TabPFN-MatSelect-HYD | 75.38 | 10.68 | 110.80 | 711.19 |
| Atomic-AffQRF | 75.54 | 8.14 | 107.48 | 423.55 |
| TPOT-Mat | 79.95 | 13.59 | 115.37 | 522.62 |
| MODNet (v0.1.12) | 87.76 | 12.22 | 144.77 | 1121.05 |

> 在官方 5-fold CV 的核心排序指标 MAE 上，SimPhys 较公开最优对照 `TabPFN-MatSelect-HYD`（`75.38 MPa`）降低 **1.4%**；在受极端离群样本主导的 Fold Std 与 Peak Max Error 维度上，与树/核类方法（如 Atomic-AffQRF）呈现互补特征。
>
> 完整产物：[评测脚本](benchmarks/matbench_steels/run_simphys.py) · [汇总报告](benchmarks/matbench_steels/report.json) · [逐样本预测归档](benchmarks/matbench_steels/results.json.gz)

#### 2×2 控制变量消融（`matbench_steels`）

在固定官方 5-fold 划分、预训练权重、随机种子、双尺度融合策略及各 fold 独立实例化的前提下（5-fold Mean MAE，单位：MPa）：

| 输入特征配置 | Conditional Mean | Conditional Median |
|---|---:|---:|
| 原子分数 + 质量百分比 | 76.27 | 75.44 |
| 原子分数 + 质量百分比 + **63 维物理描述符** | 75.99 | **74.34** |

- **物理先验增益**：在 Conditional Median 输出下，引入 63 维解析物理特征使 5-fold Mean MAE 降低 **1.11 MPa**（`75.44 → 74.34 MPa`）。
- **推断准则增益**：在完整特征下，采用 Conditional Median 较 Conditional Mean 进一步降低 **1.66 MPa**（`75.99 → 74.34 MPa`）。

#### Per-Fold 明细（`matbench_steels`）

| Fold | 测试样本数 | MAE (MPa) | RMSE (MPa) | Max Error (MPa) |
|---:|---:|---:|---:|---:|
| 0 | 63 | 88.18 | 125.91 | 419.94 |
| 1 | 63 | 60.92 | 84.36 | 399.13 |
| 2 | 62 | 65.29 | 91.01 | 422.05 |
| 3 | 62 | 83.76 | 125.29 | 611.05 |
| 4 | 62 | 73.53 | 123.49 | 560.37 |

---

### 2. 金属玻璃形成能力（`matbench_glass` · 分类）

`matbench_glass` 要求仅依据名义化学成分判别 **5,680 种唯一合金**（4,035 条可成玻璃、1,645 条非玻璃，涵盖 55 种元素、1–3 元体系）是否具备非晶形成能力（GFA）。为严格杜绝外层模型选型偏差，所有特征设计与验证均仅在 `fold_0` 训练集（4,544 条）内部通过折内 5-fold 分层交叉验证完成，锁定唯一配置后再在官方 5 个 test fold 上一次性盲测出分。

![5,680 条合金的 5-fold ROC 曲线（Mean ROC-AUC 0.9625 ± 0.0063）与正负类预测概率类内分布（p > 0.5 总体准确率 90.4%）。](docs/assets/glass-zh.png)

#### 横向基准对比（`matbench_glass` · Probability ROC-AUC）

下表按 5-fold Mean Probability ROC-AUC 降序排列（数值越高越好），同时列出经官方核验的 `Balanced Accuracy (p > 0.5)` 与 `F1`，数据全部引自官方 [MatBench 金属玻璃概率排行榜](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_glass/)。

| 方法 | Mean Probability ROC-AUC ↑ | Fold Std ↓ | Mean Balanced Accuracy (`p > 0.5`) ↑ | Mean F1 ↑ |
|---|---:|---:|---:|---:|
| MODNet (v0.1.12) | **0.9899** | 0.0033 | 0.9603 | 0.9784 |
| **SimPhys** | **0.9625** | **0.0063** | 0.8728 | 0.9336 |
| XStack | 0.9608 | 0.0071 | 0.8731 | 0.9347 |
| CompGBM | 0.9530 | 0.0076 | 0.8632 | 0.9301 |
| TabPFN-MatSelect-HYD | 0.9514 | 0.0070 | 0.8466 | 0.9240 |
| MODNet (v0.1.10) | 0.9329 | 0.0102 | 0.8107 | 0.9104 |
| AlchemBERT | 0.8833 | 0.0146 | 0.7702 | 0.8782 |

> 仅凭单模型一次性 5-fold 盲测（单张 RTX 4060 8 GB 耗时约 **3.5 分钟**），SimPhys 在概率 ROC-AUC 上超越 8 模型堆叠的 `XStack`（高 `+0.0017` 且速度提升约 **134 倍**）、`CompGBM`（`+0.0095`）以及同为 Tabular 基础模型的 `TabPFN-MatSelect-HYD`（`+0.0111`），在已公开概率条目中仅次于 `MODNet (v0.1.12)`。
>
> 完整产物：[评测脚本](benchmarks/matbench_glass/run_simphys.py) · [汇总报告](benchmarks/matbench_glass/report.json) · [逐样本概率归档](benchmarks/matbench_glass/results.json.gz)

#### 同折控制变量消融（`matbench_glass`）

固定官方 5-fold 划分、预训练权重、`n_estimators=32`、`softmax_temperature=0.9`、随机种子与折内词表锁定：

| 输入特征配置 | Mean ROC-AUC ↑ | Fold Std ↓ | Mean BAcc (`p > 0.5`) ↑ | Mean F1 ↑ |
|---|---:|---:|---:|---:|
| 原子分数 + 质量百分比 | 0.9351 | 0.0111 | 0.8545 | 0.9059 |
| 原子分数 + 质量百分比 + **117 维非晶物理描述符** | **0.9625** | **0.0063** | **0.8728** | **0.9336** |

- **物理先验净增益**：引入 117 维解析非晶描述符使 5-fold Mean ROC-AUC 提升 **`+0.0274`**（将 $1 - \text{AUC}$ 排序错误率削减 **42.2%**），Fold Std 降低 **43%**（`0.0111 → 0.0063`），Balanced Accuracy 提升 **`+0.0183`**。

#### Per-Fold 明细（`matbench_glass`）

| Fold | 测试样本数 | ROC-AUC ↑ | Balanced Accuracy (`p > 0.5`) ↑ | Accuracy ↑ | F1 ↑ |
|---:|---:|---:|---:|---:|---:|
| 0 | 1,136 | 0.9735 | 0.8877 | 0.9173 | 0.9427 |
| 1 | 1,136 | 0.9595 | 0.8490 | 0.8891 | 0.9236 |
| 2 | 1,136 | 0.9544 | 0.8624 | 0.8979 | 0.9294 |
| 3 | 1,136 | 0.9627 | 0.8791 | 0.9076 | 0.9357 |
| 4 | 1,136 | 0.9621 | 0.8858 | 0.9093 | 0.9365 |

---

### 评测协议与合规校验

- **严格 Fold 隔离**：每个 fold 独立初始化特征器与模型实例；元素词表与零方差列筛选仅在 train fold 拟合，推理记录前仅向模型暴露 test inputs（`include_target=False`）。
- **概率合规与真 gzip 归档**：分类输出全部为 `[0, 1]` 区间有限连续正类概率，已通过上游 `materialsproject/matbench` 最新概率门禁脚本（`scripts.test_submission`）验算，全部折指标吻合精度达 `1e-8`；全部 `results.json.gz` 均为标准 gzip 压缩 JSON。
- **确定性配置**：每折 32 个估计器（随机种子 `42 + fold`，回归任务 `log1p` 分支为 `142 + fold`）。

---

## 方法与架构

SimPhys 采用两级解耦流水线，将领域物理知识与通用 Tabular Transformer 基础模型清晰分离：

> **名义化学成分** &nbsp;──▶&nbsp; **领域物理表征层**（领域解析描述符 + 元素分数） &nbsp;──▶&nbsp; **TabICLv2 推断内核**（回归 / 分类） &nbsp;──▶&nbsp; **校准输出**

### 1. 多合金物理冶金插件（[`simphys/domains/metallurgy.py`](simphys/domains/metallurgy.py) · 63 维）

在快速上手的钢材算例中，Ti 原子分数从 1% 增至 2% 时，计算的 Miedema 混合焓由 **−2.42** 变为 **−3.21 kJ/mol**，同时 Ni₃Ti 化学计量析出代理指标同步上升。在 `matbench_steels` 上，每个 fold 有 14 个元素进入词表，共构成 **91 列输入特征**：

| 特征组 | 维数 | 代表性物理量 |
|---|---:|---|
| 通用合金参数 | 5 | 原子尺寸错配（$\delta_r$）、理想构型混合熵、价电子浓度、电负性离散度、活跃元素数 |
| Morinaga 电子参数 | 5 | Fe/Ni 基平均 $d$ 轨道能级（$M_d$）、键级（$B_o$）及其统计量 |
| Miedema 混合焓 | 6 | 混合焓 $\Delta H_{\text{mix}}$ 及绝对值、元素对混合焓标准差、浓度加权极值对与固溶判据 $\Omega$ |
| 弹性与晶格错配 | 10 | Voigt/Reuss 剪切模量、Voigt 体积模量、Pugh 韧脆比、Labusch 错配及熔点混合统计量 |
| 相稳定与元素分组 | 21 | Schaeffler 铬/镍当量、Andrews 相变温度近似、碳化物形成元素及间隙/$d$ 区元素含量 |
| 析出与主元畸变 | 16 | Ni₃Ti、Ni₃Al、NiAl、M₂C、MC、Fe₂Mo 化学计量代理项、IIW 碳当量、层错能近似及相对主元 $c^{2/3}$ 畸变 |

`matbench_steels` 涉及的全部 91 个二元元素对混合焓均直接核准自 [Takeuchi 与 Inoue (2005) 表 1–3](https://doi.org/10.2320/matertrans.46.2817)。相变与析出指标作为结构化成分代理量使用，实际微观组织与强度同时受热处理制度、晶粒尺寸及热机械加工历史影响。

### 2. 非晶 / 金属玻璃物理插件（[`simphys/domains/amorphous.py`](simphys/domains/amorphous.py) · 117 维）

面向 55+ 元素多组分非晶合金体系设计，全程**零缺失值（Zero NaN）**，内置完整 75 元素（2,628 个二元对）Takeuchi–Inoue (2005) 混合焓原表（[`_miedema_ti2005.py`](simphys/domains/_miedema_ti2005.py)）：

| 特征组 | 维数 | 代表性物理量 |
|---|---:|---|
| Inoue 三定律、Miedema 与 Egami 判据 | 20 | $\Delta S_{\text{mix}}/R$、HHI 集中度、$\delta_r$、$r_{\max}/r_{\min}$、$\delta_V$、Egami–Waseda $\lambda_0/\lambda_V$、$\Delta H_{\text{mix}}$、元素对混合焓极值/离散度、负焓对权重、$\ln(1+\Omega)$ 与原表覆盖率 |
| 有序三元物理张量 | 39 | 按原子分数排序的 Top-1/2/3 组元画像（`frac`、$Z$、Mendeleev 数、$r$、$\chi$、$T_m$、$V_m$、VEC、$n_d$、$n_p$）及 3 组有序元素对的 $\Delta H_{ij}$、Miracle 密堆半径比 $R^*$ 与 $\|\Delta \chi_{ij}\|$ |
| 零缺失原子物性统计 | 40 | 针对 8 个全元素零缺失基础物理量（`mendeleev`、`radius`、`eneg`、`tm_k`、`vm`、`row`、`group`、`mass`）的加权均值、标准差、最小/最大与极差 |
| 价电子壳层与深共晶族代理 | 18 | 按周期主量子数解析的 $s/p/d/f$ 价电子数、未满轨道空穴数、$d$ 电子占比、$T_{m,\min}/\bar T_m$、类金属/早过渡-稀土/晚过渡/简单金属含量及 $\text{TM}_{80}\text{M}_{20}$ 共晶窗口代理 |

### 3. 解耦上下文推断内核（[`simphys/core/icl_engine.py`](simphys/core/icl_engine.py)）

- **`SimPhysRegressor`**：对非负目标在原始与 `log1p` 双尺度上执行条件中位数估计（`output_type="median"`）并等权平均；包含负值目标时自动回退原始尺度。
- **`SimPhysClassifier`**：逐折初始化独立 `TabICLClassifier` 实例，输出 `[0, 1]` 区间有限连续正类概率。

---

## 复现实验

在完成快速上手的安装后，补充 MatBench 与测试依赖（`--no-deps` 用于保留 TabICLv2 与 matminer 所需的较新版本依赖）：

```bash
python -m pip install --no-deps matbench==0.6
python -m pip install pytest

# 1. 复现 MatBench steels（追加 --run-ablation 同步跑完整 2×2 消融）
python benchmarks/matbench_steels/run_simphys.py --device cuda --n-estimators 32 --output-type median --out-dir runs/steels --report-path runs/steels/report.json

# 2. 复现 MatBench glass（追加 --run-ablation 同步跑纯元素分数消融对照）
python benchmarks/matbench_glass/run_simphys.py --device cuda --n-estimators 32 --out-dir runs/glass --report-path runs/glass/report.json
```

- **仅使用 CPU**：将 `--device cuda` 改为 `--device cpu`。
- **运行单元测试**：执行 `python -m pytest -v`（共 10 项单测，覆盖冶金与非晶描述符、Takeuchi–Inoue 混合焓表、周期感知价电子壳层、train fold 词表锁定、消融模式、上游分类计分口径与 gzip 归档读写一致性）。

*参考验证环境：Python 3.11 · PyTorch 2.6 · TabICL 2.2.1 · pymatgen 2026.10 · MatBench 0.6。*

---

## 引用与许可

SimPhys 源代码采用 [MIT License](LICENSE) 开源；第三方库、预训练权重及公开数据集遵循各自原始许可条款。

- [TabICLv2](https://arxiv.org/abs/2602.11139) · Qu 等，2026。层次化 Tabular 基础模型与上下文学习（BSD-3-Clause）。
- [MatBench](https://doi.org/10.1038/s41524-020-00406-3) · Dunn 等，2020。材料性能预测公开基准。
- [二元液态混合焓参数](https://doi.org/10.2320/matertrans.46.2817) · Takeuchi 与 Inoue，2005。参见表 1–3。
- [大块非晶合金形成经验法则](https://doi.org/10.1016/S1359-6454(99)00300-6) · Inoue，2000。*Acta Materialia*。
- [原子尺寸失配与非晶拓扑失稳判据](https://doi.org/10.1016/0022-3093(84)90210-2) · Egami 与 Waseda，1984。*J. Non-Cryst. Solids*。
- [金属玻璃高效团簇密堆结构模型](https://doi.org/10.1038/nmat1219) · Miracle，2004。*Nature Materials*。

```bibtex
@misc{simoje2026simphys,
  author       = {Simoje},
  title        = {SimPhys: Physics-Informed In-Context Learning Model for Small-Sample Materials Science},
  year         = {2026},
  howpublished = {\url{https://github.com/simoje/SimPhys}}
}
```
