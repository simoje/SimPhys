<h1 align="center">
  <img src="docs/assets/simphys.jpg" alt="SimPhys · Physics-informed in-context learning" width="100%">
</h1>

<p align="center">
  <strong>面向稀缺实验数据的物理先验上下文学习框架</strong><br>
  <em>探索材料发现新范式</em>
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
  <a href="https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_steels/"><img src="https://img.shields.io/badge/Steels-74.34_MPa-0B5394" alt="MatBench Steels 74.34 MPa"></a>
  <a href="https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_glass/"><img src="https://img.shields.io/badge/Glass-0.9623_AUC-0B5394" alt="MatBench Glass 0.9623 ROC-AUC"></a>
  <a href="https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_expt_is_metal/"><img src="https://img.shields.io/badge/Is_Metal-0.9863_AUC-0B5394" alt="MatBench Expt Is Metal 0.9863 ROC-AUC"></a>
  <a href="https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_expt_gap/"><img src="https://img.shields.io/badge/Expt_Gap-0.2390_eV-0B5394" alt="MatBench Expt Gap 0.2390 eV"></a>
</p>

**仅凭化学成分预测材料性质。无需晶体结构，无需梯度微调。**

在材料研发中，高质量实验数据往往高度稀缺（通常仅数百至数千条），纯数据驱动模型难以在不过拟合的前提下捕捉多元素间的非线性耦合。**SimPhys** 将 **领域物理成分描述符** 与 **预训练上下文学习（In-Context Learning）** 解耦：把物理冶金热力学、非晶形成拓扑判据、固体能带启发式规则与原子轨道能级直接由名义化学式解析编码，输入开源层次化 Tabular Transformer 模型 [TabICLv2](https://github.com/soda-inria/tabicl)（BSD-3-Clause）。历史实验记录直接作为上下文，对候选配方执行免梯度微调的批量上下文推断——**无需针对任务反复训练**。

### MatBench v0.1 实验组分基准总览

| MatBench v0.1 任务 | 样本数 | SimPhys（本地五折） | 榜单最优基线 | 横向对比 |
|---|---:|---:|---:|---|
| [`matbench_expt_gap`](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_expt_gap/) *(MAE ↓)* | 4,604 | **0.2390 eV** | `XStack` (`0.2773`) | **MAE 降 13.8%**（同折 5/5 优于 `XStack`） |
| [`matbench_expt_is_metal`](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_expt_is_metal/) *(AUC ↑)* | 4,921 | **0.9863** | `XStack` (`0.9850`) | **+0.0013 AUC**（同折 5/5 优于 `XStack`） |
| [`matbench_steels`](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_steels/) *(MAE ↓)* | 312 | **74.34 MPa** | `TabPFN-MatSelect-HYD` (`75.38`) | **MAE 降 1.4%**（同折 4/5 优于 `TabPFN`） |
| [`matbench_glass`](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_glass/) *(AUC ↑)* | 5,680 | **0.9623** | `MODNet v0.1.12` (`0.9899`) | 高于 `XStack` (`0.9608`，4/5 折)；概率榜第二位水平 |

> **四项实验组分任务 · 单张 8 GB NVIDIA RTX 4060 GPU · 无需晶体结构与梯度微调。**<br>
> 在全部 20 个官方测试折的同折配对比较中，SimPhys 在 **18/20 折**优于 `XStack`，在 **19/20 折**优于 `TabPFN-MatSelect-HYD`。四项任务的最终五折拟合与推理合计 **16.6 分钟**（包含 `glass`、`expt_is_metal`、`expt_gap` 嵌套五折选型的端到端总耗时为 **67.7 分钟 / 约 1.13 小时**）。上表为基于 MatBench 官方五折划分的本地评测结果（`matbench_steels` [PR #466](https://github.com/materialsproject/matbench/pull/466) 审核中，公开榜对照截至 2026 年 12 月 31 日）。

---

## 核心特性

- **免梯度微调的上下文推断**：内置 `SimPhysRegressor`、`SimPhysClassifier` 与 `SimPhysHurdleRegressor`，直接以实验记录作为上下文执行多估计器与多分支顺次批量推断，并配合显存回收机制；全部四项基准评测已在单张 8 GB NVIDIA RTX 4060 GPU 上完成。
- **无需材料级 DFT 计算的物理描述符**：仅需名义化学组成，无需晶体结构输入，无需对候选材料执行 DFT 计算，亦不查询材料级 DFT 性质数据库：
  - **多合金物理冶金插件**（63 维）：面向析出强化钢及其他合金体系的力学性能预测；
  - **非晶 / 金属玻璃插件**（117 维）：内置覆盖 75 种元素、2,628 个有效二元元素对的 Takeuchi–Inoue (2005) 混合焓参数表，采用覆盖率感知的缺失处理机制，输出无 NaN 的有限特征；
  - **无机电子结构插件**（157 维）：覆盖 81 种无机元素，编码氧化态电中性启发式、Pauling 离子性、Butler–Ginley 能带中心、电负性对齐阴-阳离子张量、Zintl/Heusler 8·18·24 电子启发式、Bloch–Wilson 奇偶电子数代理与 NIST 原子基态 HOMO/LUMO 轨道能级。
- **贴合评测损失的统计推断**：常规非负回归采用 `raw` + `log1p` 双尺度条件中位数估计；针对金属/半导体共存的零膨胀实验带隙，实现 **受零膨胀 $L_1$ 贝叶斯中位数启发的分位数 Hurdle 回归器**（`SimPhysHurdleRegressor`，无需手调分类阈值）；分类任务输出 `[0, 1]` 区间连续正类概率。
- **嵌套模型选择与解耦架构**：候选特征与推断配置在各外折训练集内部通过嵌套五折交叉验证独立选出；推断内核与领域插件完全分离，可直接接入任意跨学科数值特征表。

---

## 快速上手

> **在浏览器中运行（无需本地配置）**：[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/simoje/SimPhys/blob/main/notebooks/quickstart_steels.ipynb) — 在 Google Colab 免费 T4 GPU 上运行快速算例，并一键复现官方五折 `matbench_steels` 评测。

以典型的 **Fe–Ni–Co–Mo–Ti（类马氏体时效钢）** 体系为例，直接以 312 条公开钢材实验记录作为上下文，预测 **Ti 含量由 1 at.% 提升至 2 at.%**（相应降低 Fe 含量，Ni/Co/Mo 保持不变）时的屈服强度变化。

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

当 Ti 含量由 1 at.% 提高至 2 at.% 时，模型预测屈服强度提高约 **142 MPa**，与该类合金中 Ti 参与析出强化的物理预期相符。切换至其他任务时，只需替换为 `AmorphousFeaturizer` + `SimPhysClassifier`（非晶形成）、`InorganicElectronicFeaturizer` + `SimPhysClassifier`（金属判别）或 `InorganicElectronicFeaturizer` + `SimPhysHurdleRegressor`（零膨胀实验带隙）。

---

## 基准表现

### 1. 无机材料实验带隙（`matbench_expt_gap` · 零膨胀回归）

`matbench_expt_gap` 要求仅依据名义化学成分预测 **4,604 种唯一无机化合物**（2,450 条 $E_g = 0$ eV 金属与 2,154 条 $E_g > 0$ eV 半导体/绝缘体）的实验带隙。在每个官方外折训练集 $T_k$ 内，嵌套五折交叉验证（`inner_n_estimators=8`）在直接回归与零膨胀 Hurdle 回归两组候选（`E157_direct`、`E157_hurdle`）间独立选型，**五个外折均独立选中 `E157_hurdle`**。全部 4,604 条折外预测中，**3,558 条（77.3%）的绝对误差控制在 `0.25 eV` 以内**、**86.6% 控制在 `0.50 eV` 以内**，且 **2,313 / 2,450 条金属（94.4%）精确预测为 `0.0000 eV`**。

![4,604 条实验无机物带隙折外预测 vs. 实测值（MAE 0.2390 ± 0.0088 eV；金属精确零带隙命中率 94.4%）与绝对误差累积分布（77.3% 落在 0.25 eV 内）。](docs/assets/expt-gap-zh.png)

#### 与公开榜单横向对照（`matbench_expt_gap`）

下表按五折平均 MAE 升序排列（单位：eV，数值越低越好），公开基线数据引自官方 [MatBench 实验带隙排行榜](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_expt_gap/)（共 18 个公开算法）。

| 方法 | 五折平均 MAE (eV) ↓ | 跨折标准差 ↓ | 五折平均 RMSE (eV) ↓ | 最大绝对误差 (eV) ↓ |
|---|---:|---:|---:|---:|
| **SimPhys** *(本地嵌套五折)* | **0.2390** | **0.0088** | **0.6305** | **6.8000** |
| XStack | 0.2773 | 0.0131 | 0.6861 | 9.9000 |
| Darwin | 0.2865 | 0.0083 | 0.7185 | 7.6000 |
| ChemGapLGBM | 0.2870 | 0.0097 | 0.6829 | 7.2887 |
| TabPFN-MatSelect-HYD | 0.3171 | 0.0216 | 0.8231 | 11.0976 |
| Ax/SAASBO CrabNet v1.2.7 | 0.3310 | 0.0071 | 0.8123 | 11.1001 |
| MODNet (v0.1.12) | 0.3327 | 0.0239 | 0.7685 | 9.8955 |

> - **同折配对优势**：SimPhys 在 **五个外折** 上均优于 `XStack`（逐折 MAE 分别降低 `0.0236 / 0.0278 / 0.0475 / 0.0391 / 0.0530 eV`，均值降低 **13.8%**），亦在 **五个外折** 上优于 `TabPFN-MatSelect-HYD`（降低 **24.6%**），同时五折平均 RMSE（`0.6305 eV`）与最大绝对误差（`6.8000 eV`）均低于当前已公开的纯组分方法。
> - **正带隙半导体与绝缘体子集同样改善**：仅提取真实带隙 $E_g > 0$ 的 **2,154 条非金属样本** 计算折外合并 MAE，SimPhys 为 **0.4041 eV**，较 `XStack`（`0.4295 eV`）降低 **5.90%**，较 `TabPFN-MatSelect-HYD`（`0.5158 eV`）降低 **21.65%**——表明优势不仅来自零带隙金属识别（精确命中 94.4%），在正带隙连续数值回归上同样有效。
> - **实测运行时间（1× RTX 4060 8 GB）**：最终五折拟合与推理 `7.9 分钟`；含嵌套选型的端到端总耗时 `33.1 分钟`。
>
> 实验代码与结果：[评测脚本](benchmarks/matbench_expt_gap/run_simphys.py) · [汇总报告](benchmarks/matbench_expt_gap/report.json) · [逐样本预测归档](benchmarks/matbench_expt_gap/results.json.gz)

#### 三阶段消融实验（`matbench_expt_gap`）

固定官方五折划分、预训练权重、`n_estimators=32`、随机种子与训练折内词表拟合（每一步在五个外折上均降低了 MAE）：

| 消融阶段 | 五折平均 MAE (eV) ↓ | 跨折标准差 ↓ | 五折平均 RMSE (eV) ↓ | 最大绝对误差 (eV) ↓ | 单步 / 累计降幅 |
|---|---:|---:|---:|---:|---|
| 1. 原子分数 + 质量分数（`Direct` 条件中位数） | 0.3551 | 0.0162 | 0.9353 | 11.6715 | 基线 |
| 2. + **157 维无机电子描述符**（`Direct` 条件中位数） | 0.2484 | 0.0093 | 0.6372 | 9.0107 | **−0.1067 eV (−30.1%)** |
| 3. 完整嵌套五折流程（五个外折均选中 `E157_hurdle`） | **0.2390** | **0.0088** | **0.6305** | **6.8000** | 再降 **−0.0093 eV** · 累计 **−0.1161 eV (−32.7%)** |

#### 逐折评测结果与嵌套模型选择（`matbench_expt_gap`）

| Fold | 测试样本数 | 折内选出配置（内层五折 MAE） | MAE (eV) ↓ | RMSE (eV) ↓ | Max Error (eV) ↓ |
|---:|---:|---|---:|---:|---:|
| 0 | 921 | `E157_hurdle` (`0.2560 eV`) | 0.2334 | 0.5986 | 6.3800 |
| 1 | 921 | `E157_hurdle` (`0.2629 eV`) | 0.2481 | 0.6268 | 6.4000 |
| 2 | 921 | `E157_hurdle` (`0.2536 eV`) | 0.2505 | 0.6398 | 6.2184 |
| 3 | 921 | `E157_hurdle` (`0.2486 eV`) | 0.2354 | 0.6468 | 5.9470 |
| 4 | 920 | `E157_hurdle` (`0.2537 eV`) | 0.2277 | 0.6406 | 6.8000 |

---

### 2. 实验金属性判别（`matbench_expt_is_metal` · 分类）

`matbench_expt_is_metal` 要求仅依据名义化学成分，对 **4,921 种唯一无机化合物**（2,451 条金属、2,470 条非金属，覆盖 81 种元素）进行金属与非金属分类（Zhuo 等，2018）。在每个外折训练集 $T_k$ 内，嵌套五折分层交叉验证（`inner_n_estimators=8`）在原子分数与原子+质量分数两组候选（`E157_at`、`E157_atwt`）间独立选型，其中三个外折选中 `E157_at`，两个外折选中 `E157_atwt`。

![4,921 条无机化合物的 5-fold ROC 曲线（Mean ROC-AUC 0.9863 ± 0.0018）与金属/非金属预测概率类内分布（p > 0.5 总体准确率 94.7%）。](docs/assets/expt-is-metal-zh.png)

#### 与公开榜单横向对照（`matbench_expt_is_metal` · 概率 ROC-AUC）

下表按五折平均 ROC-AUC 降序排列（数值越高越好），同时列出平衡准确率（`p > 0.5`）与 F1。公开基线数据引自官方 [MatBench 金属判别概率排行榜](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_expt_is_metal/)。

| 方法 | 五折平均 ROC-AUC ↑ | 跨折标准差 ↓ | 平衡准确率（`p > 0.5`）↑ | 五折平均 F1 ↑ |
|---|---:|---:|---:|---:|
| **SimPhys** *(本地嵌套五折)* | **0.9863** | **0.0018** | **0.9472** | **0.9468** |
| XStack | 0.9850 | 0.0018 | 0.9433 | 0.9426 |
| TabPFN-MatSelect-HYD | 0.9785 | 0.0030 | 0.9256 | 0.9257 |
| MODNet (v0.1.12) | 0.9725 | 0.0039 | 0.9161 | 0.9153 |
| MODNet (v0.1.10) | 0.9725 | 0.0039 | 0.9161 | 0.9153 |
| AlchemBERT | 0.9596 | 0.0034 | 0.8917 | 0.8907 |

> - **同折配对优势**：在官方五折的同折配对比较中，SimPhys 在 **五个外折** 上均优于 `XStack`（逐折 ROC-AUC 提升 `+0.0010 / +0.0006 / +0.0008 / +0.0019 / +0.0022`，均值 `+0.0013`），且在 **五个外折** 上优于 `TabPFN-MatSelect-HYD`（`0.9785`）与 `MODNet v0.1.12`（`0.9725`）。*（注：官网另设不含概率 ROC-AUC 的硬标签分区，其中微调大模型 `Darwin` 硬标签平衡准确率为 `0.9598`，两分区输出契约不同、官方不交叉排名。）*
> - **实测运行时间（1× RTX 4060 8 GB）**：最终五折拟合与推理 `4.0 分钟`；含嵌套选型的端到端总耗时 `16.0 分钟`。
>
> 实验代码与结果：[评测脚本](benchmarks/matbench_expt_is_metal/run_simphys.py) · [汇总报告](benchmarks/matbench_expt_is_metal/report.json) · [逐样本概率归档](benchmarks/matbench_expt_is_metal/results.json.gz)

#### 基线对照（`matbench_expt_is_metal`）

固定官方五折划分、预训练权重、`n_estimators=32`、`softmax_temperature=0.9`、随机种子与训练折内词表拟合：

| 配置 | 五折平均 ROC-AUC ↑ | 跨折标准差 ↓ | 平衡准确率（`p > 0.5`）↑ | 分类错误率 ($1-\text{Acc}$) ↓ |
|---|---:|---:|---:|---:|
| 仅原子分数（`el_at`） | 0.9686 | 0.0041 | 0.9102 | 8.98% |
| 完整 SimPhys 流程（157 维电子描述符 + 嵌套选型） | **0.9863** | **0.0018** | **0.9472** | **5.28%** |

- **完整流程相对纯元素分数基线的提升**：ROC-AUC 提升 **`+0.0177`**（正负样本对排序损失 $1 - \text{AUC}$ 降低 **56.3%**），分类错误率由 `8.98%` 降至 `5.28%`（相对降低 **41.2%**），平衡准确率提升 **`+3.70` 个百分点**，跨折标准差下降逾半（`0.0041 → 0.0018`）。

#### 逐折评测结果与嵌套模型选择（`matbench_expt_is_metal`）

| Fold | 测试样本数 | 折内选出配置（内层五折 AUC） | ROC-AUC ↑ | 平衡准确率（`p > 0.5`）↑ | 准确率 ↑ | F1 ↑ |
|---:|---:|---|---:|---:|---:|---:|
| 0 | 985 | `E157_at` (`0.9838`) | 0.9877 | 0.9502 | 0.9503 | 0.9489 |
| 1 | 984 | `E157_at` (`0.9861`) | 0.9840 | 0.9380 | 0.9380 | 0.9378 |
| 2 | 984 | `E157_at` (`0.9837`) | 0.9864 | 0.9472 | 0.9472 | 0.9472 |
| 3 | 984 | `E157_atwt` (`0.9838`) | 0.9887 | 0.9543 | 0.9543 | 0.9543 |
| 4 | 984 | `E157_atwt` (`0.9849`) | 0.9846 | 0.9461 | 0.9461 | 0.9458 |

---

### 3. 钢材屈服强度（`matbench_steels` · 回归）

[MatBench v0.1](https://matbench.materialsproject.org/) 的 `matbench_steels` 基准要求仅依据名义化学成分预测 312 种钢材的屈服强度。采用固定 63 维冶金物理描述符与双尺度条件中位数输出，在官方五折划分上逐折预测；全部 312 条样本中，**244 条（78.2%）的绝对误差控制在 100 MPa 以内**。

![312 条钢材样本的预测值与实测值，以及绝对误差的累积分布。244 条样本的绝对误差不超过 100 MPa。](docs/assets/steels-zh.png)

#### 与公开榜单横向对照（`matbench_steels`）

下表按五折平均 MAE 升序排列（单位：MPa，数值越低越好）。公开基线数据引自官方 [MatBench 钢材单项排行榜](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_steels/)；SimPhys 为本地官方五折评测结果（[PR #466](https://github.com/materialsproject/matbench/pull/466) 正在审核）。

| 方法 | 五折平均 MAE ↓ | 跨折标准差 ↓ | 五折平均 RMSE ↓ | 最大绝对误差 ↓ |
|---|---:|---:|---:|---:|
| **SimPhys** *(本地 · PR #466)* | **74.34** | 10.42 | 110.01 | 611.05 |
| TabPFN-MatSelect-HYD | 75.38 | 10.68 | 110.80 | 711.19 |
| Atomic-AffQRF | 75.54 | 8.14 | 107.48 | 423.55 |
| TPOT-Mat | 79.95 | 13.59 | 115.37 | 522.62 |
| XStack | 80.20 | 9.37 | 114.28 | 449.44 |
| MODNet (v0.1.12) | 87.76 | 12.22 | 144.77 | 1121.05 |

> SimPhys 较 `TabPFN-MatSelect-HYD`（`75.38 MPa`）MAE 降低 **1.4%**（同折 4/5 胜出），较 `XStack`（`80.20 MPa`）降低 **7.3%**（同折 4/5 胜出），单张 RTX 4060（8 GB）全五折耗时 `1.2 分钟`。由于钢材数据集规模较小（312 条），1.05 MPa 的微弱领先对个别高难度样本较为敏感；在受极端离群样本主导的 RMSE 与最大绝对误差维度上，树/核类基线（如 `Atomic-AffQRF`）表现更稳健。
>
> 实验代码与结果：[评测脚本](benchmarks/matbench_steels/run_simphys.py) · [汇总报告](benchmarks/matbench_steels/report.json) · [逐样本预测归档](benchmarks/matbench_steels/results.json.gz)

#### 2×2 消融实验（`matbench_steels`）

在固定官方五折划分、预训练权重、随机种子、双尺度融合策略及各 fold 独立实例化的前提下（五折平均 MAE，单位：MPa）：

| 输入特征配置 | 条件均值 | 条件中位数 |
|---|---:|---:|
| 原子分数 + 质量百分比 | 76.27 | 75.44 |
| 原子分数 + 质量百分比 + **63 维冶金物理描述符** | 75.99 | **74.34** |

- **物理特征贡献**：在条件中位数输出下，引入 63 维冶金物理描述符使五折平均 MAE 降低 **1.11 MPa**（`75.44 → 74.34 MPa`），同时受离群样本影响的 RMSE 小幅上升（`106.62 → 110.01 MPa`）。
- **推断准则贡献**：在完整特征下，采用条件中位数较条件均值进一步降低 **1.66 MPa**（`75.99 → 74.34 MPa`）。

#### 逐折评测结果（`matbench_steels`）

| Fold | 测试样本数 | MAE (MPa) | RMSE (MPa) | Max Error (MPa) |
|---:|---:|---:|---:|---:|
| 0 | 63 | 88.18 | 125.91 | 419.94 |
| 1 | 63 | 60.92 | 84.36 | 399.13 |
| 2 | 62 | 65.29 | 91.01 | 422.05 |
| 3 | 62 | 83.76 | 125.29 | 611.05 |
| 4 | 62 | 73.53 | 123.49 | 560.37 |

---

### 4. 金属玻璃形成能力（`matbench_glass` · 分类）

`matbench_glass` 要求仅依据名义化学成分判别 **5,680 种唯一合金**（4,035 条可成玻璃、1,645 条非玻璃，涵盖 55 种元素、1–3 元体系）是否具备非晶形成能力（GFA）。在每个外折训练集 $T_k$ 内，嵌套五折分层交叉验证（`inner_n_estimators=8`）从三组候选（`G117_phys_only`、`G117_at`、`G117_atwt`）中独立选出配置，再以 `n_estimators=32` 在完整 $T_k$ 上拟合预测外折测试集。

![5,680 条合金的 5-fold ROC 曲线（Mean ROC-AUC 0.9623 ± 0.0061）与正负类预测概率类内分布（p > 0.5 总体准确率 90.4%）。](docs/assets/glass-zh.png)

#### 与公开榜单横向对照（`matbench_glass` · 概率 ROC-AUC）

下表按五折平均 ROC-AUC 降序排列（数值越高越好），同时列出平衡准确率（`p > 0.5`）与 F1。公开基线数据引自官方 [MatBench 金属玻璃概率排行榜](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_glass/)。

| 方法 | 五折平均 ROC-AUC ↑ | 跨折标准差 ↓ | 平衡准确率（`p > 0.5`）↑ | 五折平均 F1 ↑ |
|---|---:|---:|---:|---:|
| MODNet (v0.1.12) | **0.9899** | 0.0033 | 0.9603 | 0.9784 |
| **SimPhys** *(本地嵌套五折)* | **0.9623** | **0.0061** | 0.8727 | 0.9330 |
| XStack | 0.9608 | 0.0071 | 0.8731 | 0.9347 |
| CompGBM | 0.9530 | 0.0076 | 0.8632 | 0.9301 |
| TabPFN-MatSelect-HYD | 0.9514 | 0.0070 | 0.8466 | 0.9240 |
| MODNet (v0.1.10) | 0.9329 | 0.0102 | 0.8107 | 0.9104 |
| AlchemBERT | 0.8833 | 0.0146 | 0.7702 | 0.8782 |

> - **同折配对比较**：SimPhys 在 **4/5 折** 上高于 `XStack`（均值 `+0.0015` ROC-AUC），在 **五个外折** 上均高于 `TabPFN-MatSelect-HYD`（`+0.0109`），高于 `CompGBM`（`+0.0093`），低于 `MODNet (v0.1.12)`（`0.9899`）。
> - **实测运行时间（1× RTX 4060 8 GB）**：最终五折拟合与推理 `3.5 分钟`；含嵌套选型的端到端总耗时 `17.4 分钟`。
>
> 实验代码与结果：[评测脚本](benchmarks/matbench_glass/run_simphys.py) · [汇总报告](benchmarks/matbench_glass/report.json) · [逐样本概率归档](benchmarks/matbench_glass/results.json.gz)

#### 基线对照（`matbench_glass`）

固定官方五折划分、预训练权重、`n_estimators=32`、`softmax_temperature=0.9`、随机种子与训练折内词表拟合：

| 配置 | 五折平均 ROC-AUC ↑ | 跨折标准差 ↓ | 平衡准确率（`p > 0.5`）↑ | 分类错误率 ($1-\text{Acc}$) ↓ |
|---|---:|---:|---:|---:|
| 原子分数 + 质量分数 | 0.9351 | 0.0111 | 0.8545 | 13.10% |
| 完整 SimPhys 流程（117 维非晶描述符 + 嵌套选型） | **0.9623** | **0.0061** | **0.8727** | **9.65%** |

- **完整流程相对纯元素分数基线的提升**：ROC-AUC 提升 **`+0.0272`**（正负样本对排序损失 $1 - \text{AUC}$ 降低 **42.0%**），分类错误率由 `13.10%` 降至 `9.65%`（相对降低 **26.3%**），平衡准确率提升 **`+0.0182`**，跨折标准差降低 **45%**（`0.0111 → 0.0061`）。

#### 逐折评测结果与嵌套模型选择（`matbench_glass`）

| Fold | 测试样本数 | 折内选出配置（内层五折 AUC） | ROC-AUC ↑ | 平衡准确率（`p > 0.5`）↑ | 准确率 ↑ | F1 ↑ |
|---:|---:|---|---:|---:|---:|---:|
| 0 | 1,136 | `G117_at` (`0.9525`) | 0.9732 | 0.8893 | 0.9181 | 0.9433 |
| 1 | 1,136 | `G117_at` (`0.9578`) | 0.9596 | 0.8469 | 0.8873 | 0.9224 |
| 2 | 1,136 | `G117_atwt` (`0.9542`) | 0.9544 | 0.8624 | 0.8979 | 0.9294 |
| 3 | 1,136 | `G117_at` (`0.9545`) | 0.9622 | 0.8791 | 0.9049 | 0.9336 |
| 4 | 1,136 | `G117_atwt` (`0.9531`) | 0.9621 | 0.8858 | 0.9093 | 0.9365 |

---

### 评测协议与可复现性

SimPhys 严格遵循 MatBench v0.1 官方五折交叉验证划分，并提供完整评测脚本、逐样本折外预测归档与实验配置记录：

- **嵌套模型选择**：对金属玻璃、实验金属性及实验带隙任务，在每个外折训练集内独立执行嵌套五折交叉验证（`inner_n_estimators=8`，`1e-4` 容忍度内优先更简洁配置），自动选择候选特征与推断配置，选型函数不接收任何测试折输入或标签（由 [`tests/test_nested_cv.py`](tests/test_nested_cv.py) 单元测试检查）。钢材任务采用固定冶金物理配置。
- **训练集内特征拟合**：各外折独立实例化特征器与模型；元素词表与零方差列筛选仅在对应训练分区内完成。外折测试集目标值在特征拟合、模型选择与预测阶段均被排除，仅用于最终评分。
- **结果归档与评分一致性验证**：提供全部四项任务的标准 gzip 压缩 JSON 预测归档，缓存的逐折指标与基于官方测试真值的独立重算在 `1e-8` 容差内一致；两项分类任务归档均通过上游 `materialsproject/matbench` 概率校验脚本（`scripts.test_submission`，输出均为 `[0, 1]` 区间有限正类概率）。
- **随机种子与推理配置**：每折最终模型使用 32 个估计器（随机种子 `42 + fold`；`SimPhysRegressor` `log1p` 分支为 `142 + fold`；`SimPhysHurdleRegressor` 正样本 `raw` / `log1p` 分位回归分支分别为 `52 + fold` 与 `152 + fold`）。全部运行时间均在单张 8 GB NVIDIA RTX 4060 GPU 上实测；公开榜单各基线采用不同硬件与搜索协议，因此本仓库仅报告 SimPhys 实测运行时间，不作跨硬件倍率换算。

---

## 方法与架构

SimPhys 采用两级解耦流水线，将领域物理表征与通用 Tabular Transformer 基础模型清晰分离：

> **名义化学成分** &nbsp;──▶&nbsp; **物理先验表征层**（解析物理描述符 + 元素分数） &nbsp;──▶&nbsp; **TabICLv2 推断内核**（回归 / 分类 / 零膨胀 Hurdle） &nbsp;──▶&nbsp; **损失对齐输出**

### 1. 多合金物理冶金插件（[`simphys/domains/metallurgy.py`](simphys/domains/metallurgy.py) · 63 维）

在快速上手的钢材算例中，Ti 原子分数从 1% 增至 2% 时，Miedema 混合焓代理值由 **−2.42** 变为 **−3.21 kJ/mol**，Ni₃Ti 化学计量代理值由 `0.01` 增至 `0.02`。在 `matbench_steels` 上，每个 fold 有 14 个元素进入词表，共构成 **91 列输入特征**：

| 特征组 | 维数 | 代表性成分代理量 |
|---|---:|---|
| 通用合金参数 | 5 | 原子尺寸错配（$\delta_r$）、理想构型混合熵、价电子浓度、电负性离散度、活跃元素数 |
| Morinaga 电子参数 | 5 | Fe/Ni 基平均 $d$ 轨道能级（$M_d$）、键级（$B_o$）及其统计量 |
| Miedema 混合焓 | 6 | 混合焓 $\Delta H_{\text{mix}}$ 及绝对值、元素对混合焓标准差、浓度加权极值对与固溶判据 $\Omega$ |
| 弹性与晶格错配 | 10 | Voigt/Reuss 剪切模量、Voigt 体积模量、Pugh 韧脆比、Labusch 错配及熔点混合统计量 |
| 相稳定与元素分组 | 21 | Schaeffler 铬/镍当量、Andrews 经验相变温度公式、碳化物形成元素及间隙/$d$ 区元素含量 |
| 析出与主元畸变 | 16 | Ni₃Ti、Ni₃Al、NiAl、M₂C、MC、Fe₂Mo 化学计量代理项、IIW 碳当量、层错能近似及相对主元 $c^{2/3}$ 畸变 |

`matbench_steels` 涉及的全部 91 个二元元素对混合焓均核准自 [Takeuchi 与 Inoue (2005) 表 1–3](https://doi.org/10.2320/matertrans.46.2817)。上述指标作为结构化成分代理量使用，实际微观组织与力学强度同时受热处理制度、晶粒尺寸及热机械加工历史影响。

### 2. 非晶 / 金属玻璃物理插件（[`simphys/domains/amorphous.py`](simphys/domains/amorphous.py) · 117 维）

面向 55+ 元素多组分非晶合金体系设计，内置覆盖 **75 种元素、2,628 个有效二元元素对** 的 Takeuchi–Inoue (2005) 混合焓参数表（[`_miedema_ti2005.py`](simphys/domains/_miedema_ti2005.py)），配合覆盖率感知的缺失处理机制，在 `matbench_glass` 全部 5,680 条样本上输出无 NaN 的有限特征矩阵：

| 特征组 | 维数 | 代表性成分代理量 |
|---|---:|---|
| Inoue 启发式、Miedema 与 Egami 判据 | 20 | $\Delta S_{\text{mix}}/R$、HHI 集中度、$\delta_r$、$r_{\max}/r_{\min}$、$\delta_V$、Egami–Waseda $\lambda_0$ 与 $\lambda_V$、$\Delta H_{\text{mix}}$、元素对混合焓极值/离散度、负焓对权重、$\ln(1+\Omega)$ 与参数表覆盖率 |
| 有序三元物理张量 | 39 | 按原子分数排序的 Top-1/2/3 组元特征（`frac`、$Z$、Mendeleev 数、$r$、$\chi$、$T_m$、$V_m$、VEC、$n_d$、$n_p$）及 3 组有序元素对的 $\Delta H_{ij}$、Miracle 密堆半径比 $R^*$ 与 $\|\Delta \chi_{ij}\|$ |
| 有限值原子物性统计 | 40 | 针对 8 个全元素有定义的基础物理量（`mendeleev`、`radius`、`eneg`、`tm_k`、`vm`、`row`、`group`、`mass`）的加权均值、标准差、最小/最大与极差 |
| 价电子壳层与深共晶族代理 | 18 | 按周期主量子数解析的 $s/p/d/f$ 价电子数、未满轨道空穴数、$d$ 电子占比、$T_{m,\min}/\bar T_m$、类金属/早过渡-稀土/晚过渡/简单金属含量及 $\text{TM}_{80}\text{M}_{20}$ 共晶窗口代理 |

### 3. 无机电子结构物理插件（[`simphys/domains/electronic.py`](simphys/domains/electronic.py) · 157 维）

由 `matbench_expt_is_metal` 与 `matbench_expt_gap` 共享，仅依赖名义化学组成——无需晶体结构输入，无需对候选材料执行 DFT 计算，亦不查询材料级 DFT 性质数据库：

| 特征组 | 维数 | 代表性成分代理量 |
|---|---:|---|
| 氧化态电中性与 Pauling 离子性 | 16 | 常见/ICSD 氧化态电荷平衡启发式、最小电荷不平衡度、价态跨度、最大与加权 Pauling 离子性、$\Delta\chi^2$、$\Delta S_{\text{mix}}/R$ 与 $L_2/L_3/L_5$ 计量范数 |
| 前线轨道能级与金属性判据 | 12 | Mulliken 绝对电负性（$\chi_M$）、Butler–Ginley 几何平均能带中心、Pearson 化学硬度（$\eta$）、阴-阳离子 $I_1 - EA$ 电荷转移能隙与 Herzfeld 摩尔体积比 |
| 价电子壳层与 Mooser–Pearson 启发式 | 16 | 按周期主量子数解析的 $s/p/d/f$ 价电子与未满轨道空穴、价电子浓度统计量、距 Mooser–Pearson `VEC = 4 / 8` 距离 |
| 电负性对齐四槽位阴-阳离子张量 | 40 | 按电负性降序锁定最强阴离子到最强阳离子（`an1`、`mid1`、`mid2`、`cat1` × 9 维原子属性），辅以半径比 $r_{\text{cat}}/r_{\text{an}}$、$\Delta\chi$、$\Delta I_1$ 与阴/阳离子摩尔比 |
| 全元素物性分布与无机化学族 | 48 | 10 项全元素有定义的基础原子物性（含对数热导率 $\ln(1+\kappa_{\text{th}})$）加权均值/标准差/极差/MAD + 8 大无机族占比（硫族/氧/卤素/氮磷族/类金属/碱与碱土/过渡金属/稀土） |
| Zintl/Heusler、Bloch–Wilson 与 NIST 轨道 | 25 | 约化化学式原子数与整比偏离、排除主族内核 $d^{10}$ 的严格成键价电子（`vec_bond`）8/18/24 电子 Half/Full-Heusler 与 Zintl 代理、Bloch–Wilson 总电子与价电子奇偶代理（仅作纯成分启发式特征，实际金属性仍取决于晶体结构与电子关联）、ICSD 氧化态常见度排序与电负性符号对齐、NIST 1997 自由原子基态 HOMO/LUMO 轨道特征与能隙 |

### 4. 解耦上下文推断内核（[`simphys/core/icl_engine.py`](simphys/core/icl_engine.py)）

- **`SimPhysRegressor`**：对非负目标在 `raw` 与 `log1p` 双尺度上执行条件中位数估计（`output_type="median"`）并等权平均，支持分阶段显存回收。
- **`SimPhysClassifier`**：逐折初始化独立 `TabICLClassifier` 实例，输出 `[0, 1]` 区间有限连续正类概率。
- **`SimPhysHurdleRegressor`**：面向“零点存在概率质量”的非负目标（如实验带隙），实现 **受零膨胀 $L_1$ 贝叶斯中位数启发的分位数 Hurdle 回归器**（无需手调分类阈值）：
  - 在理论条件分布 $Y \mid x$ 下，令 $p(x) = P(Y > 0 \mid x)$，则 $L_1$ 损失下的最优单点预测在 $p(x) \le 0.5$ 时为 `0`，在 $p(x) > 0.5$ 时为正支条件分位数 $Q_{Y^+ \mid x}\!\left(\frac{p(x) - 0.5}{p(x)}\right)$。
  - SimPhys 使用 `SimPhysClassifier` 估计正值概率 $\hat p(x)$，并在正样本（$Y > 0$）上分别拟合原始尺度与 `log1p` 尺度的条件分位数模型；将对数尺度分位数预测逆变换至原始尺度后，在两个分支的 50 点分位数网格上分别进行线性插值，最终对两个预测结果等权平均。
  - 三个子阶段顺次执行并即时清理显存（`batch_size=4`），已在单张 8 GB RTX 4060 GPU 上稳定完成全量基准评测。

---

## 复现实验

在完成快速上手的安装后，补充 MatBench 与测试依赖（`--no-deps` 用于避免 MatBench 0.6 的历史依赖版本约束导致当前科学计算环境降级）：

```bash
python -m pip install --no-deps matbench==0.6
python -m pip install pytest

# 1. 复现 MatBench expt_gap（嵌套五折；追加 --run-ablation 同步跑三步阶梯消融）
python benchmarks/matbench_expt_gap/run_simphys.py --device cuda --inner-n-estimators 8 --n-estimators 32 --out-dir runs/expt_gap --report-path runs/expt_gap/report.json

# 2. 复现 MatBench expt_is_metal（嵌套五折；追加 --run-ablation 同步跑纯元素分数对照）
python benchmarks/matbench_expt_is_metal/run_simphys.py --device cuda --inner-n-estimators 8 --n-estimators 32 --out-dir runs/expt_is_metal --report-path runs/expt_is_metal/report.json

# 3. 复现 MatBench steels（追加 --run-ablation 同步跑完整 2×2 消融）
python benchmarks/matbench_steels/run_simphys.py --device cuda --n-estimators 32 --output-type median --out-dir runs/steels --report-path runs/steels/report.json

# 4. 复现 MatBench glass（嵌套五折；追加 --run-ablation 同步跑纯元素分数对照）
python benchmarks/matbench_glass/run_simphys.py --device cuda --inner-n-estimators 8 --n-estimators 32 --out-dir runs/glass --report-path runs/glass/report.json
```

- **仅使用 CPU**：将 `--device cuda` 改为 `--device cpu`。
- **运行单元测试**：执行 `python -m pytest -v`（共 18 项单测，覆盖三套物理插件、Takeuchi–Inoue 混合焓表、周期感知价电子壳层、Heusler/Bloch–Wilson/NIST 原子轨道代理、Hurdle 分位数插值、训练折内词表拟合、嵌套选型平局规则与选型函数输入隔离、消融模式与 2×2 输出类型分发、上游分类计分口径与 gzip 归档一致性）。
- **检索索引与规范引用**：参见 [`docs/llms.txt`](docs/llms.txt) 与 [`CITATION.cff`](CITATION.cff)。

*包声明支持 Python 3.10+；已验证基准复现环境：Python 3.11 · PyTorch 2.6.0+cu124 · TabICL 2.2.1 · pymatgen 2026.10.24 · matminer 0.10.1 · MatBench 0.6 · NumPy 2.2.6 · pandas 2.3.3 · scikit-learn 1.9.1。*

---

## 引用与许可

SimPhys 源代码采用 [MIT License](LICENSE) 开源；第三方库、预训练权重及公开数据集遵循各自原始许可条款。

- [TabICLv2](https://arxiv.org/abs/2602.11139) · Qu 等，2026。层次化 Tabular 基础模型与上下文学习（BSD-3-Clause）。
- [MatBench](https://doi.org/10.1038/s41524-020-00406-3) · Dunn 等，2020。材料性质预测公开基准。
- [实验无机物带隙与金属性基准](https://doi.org/10.1021/acs.jpclett.8b00124) · Zhuo 等，2018。*J. Phys. Chem. Lett.*。
- [二元液态混合焓参数](https://doi.org/10.2320/matertrans.46.2817) · Takeuchi 与 Inoue，2005。参见表 1–3。
- [大块非晶合金形成经验法则](https://doi.org/10.1016/S1359-6454(99)00300-6) · Inoue，2000。*Acta Materialia*。
- [原子尺寸失配与非晶拓扑失稳判据](https://doi.org/10.1016/0022-3093(84)90210-2) · Egami 与 Waseda，1984。*J. Non-Cryst. Solids*。
- [金属玻璃高效团簇密堆结构模型](https://doi.org/10.1038/nmat1219) · Miracle，2004。*Nature Materials*。
- [NIST 自由原子基态电子结构 LDA 能级](https://doi.org/10.1103/PhysRevA.55.191) · Kotochigova 等，1997。*Phys. Rev. A*。
- [Heusler 化合物 18/24 电子规则](https://doi.org/10.1016/j.progsolidstchem.2011.02.001) · Graf、Felser 与 Parkin，2011。*Prog. Solid State Chem.*。

```bibtex
@misc{simoje2026simphys,
  author       = {Simoje},
  title        = {SimPhys: A Physics-Informed In-Context Learning Framework for Scarce Experimental Data},
  year         = {2026},
  howpublished = {\url{https://github.com/simoje/SimPhys}}
}
```
