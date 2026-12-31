<h1 align="center">
  <img src="docs/assets/simphys.jpg" alt="SimPhys · Physics-informed in-context learning" width="100%">
</h1>

<p align="center">
  <strong>A Physics-Informed In-Context Learning Framework for Scarce Experimental Data</strong><br>
  <em>Exploring a New Paradigm for Materials Discovery</em>
</p>

<p align="center">
  English · <a href="README_zh.md">简体中文</a> &nbsp;|&nbsp;
  <a href="#key-features">Features</a> · <a href="#quickstart">Quickstart</a> · <a href="#benchmarks">Benchmarks</a> · <a href="#architecture--methodology">Architecture</a> · <a href="#reproduction">Reproduction</a>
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

**Predict materials properties from chemical composition alone. No crystal structures. No gradient fine-tuning.**

Experimental datasets in materials science are typically small (hundreds to a few thousand measurements), making it difficult for purely data-driven models to capture nonlinear multi-element couplings without overfitting or costly hyperparameter search. **SimPhys** decouples **domain-physics compositional descriptors** from **pre-trained in-context learning (ICL)**: analytical proxies drawn from physical metallurgy, glass-forming criteria, solid-state band arguments, and atomic orbital energies are computed directly from nominal chemical formulas and passed to the open-source hierarchical Tabular Transformer [TabICLv2](https://github.com/soda-inria/tabicl) (BSD-3-Clause). Historical measurements serve directly as context for batch inference on candidate compositions—**without gradient fine-tuning or task-specific retraining**.

### MatBench v0.1 Experimental Composition Benchmarks

| MatBench v0.1 Task | Samples | SimPhys (Local 5-Fold) | Best Listed Baseline | Relative Comparison |
|---|---:|---:|---:|---|
| [`matbench_expt_gap`](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_expt_gap/) *(MAE ↓)* | 4,604 | **0.2390 eV** | `XStack` (`0.2773`) | **13.8% lower MAE** *(5/5 folds vs. `XStack`)* |
| [`matbench_expt_is_metal`](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_expt_is_metal/) *(AUC ↑)* | 4,921 | **0.9863** | `XStack` (`0.9850`) | **+0.0013 AUC** *(5/5 folds vs. `XStack`)* |
| [`matbench_steels`](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_steels/) *(MAE ↓)* | 312 | **74.34 MPa** | `TabPFN-MatSelect-HYD` (`75.38`) | **1.4% lower MAE** *(4/5 folds vs. `TabPFN`)* |
| [`matbench_glass`](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_glass/) *(AUC ↑)* | 5,680 | **0.9623** | `MODNet v0.1.12` (`0.9899`) | Above `XStack` (`0.9608`, 4/5 folds); would rank 2nd by mean ROC-AUC |

> **All 4 experimental composition tasks · Single 8 GB NVIDIA RTX 4060 GPU · No crystal structures or gradient fine-tuning.**<br>
> Across all 20 official test folds, paired fold-by-fold comparisons favor SimPhys in **18/20 folds** against `XStack` and **19/20 folds** against `TabPFN-MatSelect-HYD`. Final 5-fold fit/inference totals **16.6 min** across all four tasks (**67.7 min / 1.13 h** end-to-end when including full automated nested 5-fold CV selection on `glass`, `expt_is_metal`, and `expt_gap`). Local evaluations follow official MatBench v0.1 splits (`matbench_steels` [PR #466](https://github.com/materialsproject/matbench/pull/466) under review; leaderboard comparison as of December 31, 2026).

---

## Key Features

- **Gradient-Free In-Context Inference**: Wraps TabICLv2 in three estimators (`SimPhysRegressor`, `SimPhysClassifier`, and `SimPhysHurdleRegressor`) with sequential multi-branch execution and CUDA cache release; all four benchmarks have been completed on a single 8 GB RTX 4060 GPU.
- **Composition-Only Physics Descriptors (No Material-Level DFT Required)**: Computes analytical features strictly from nominal chemical formulas—requiring no crystal structures, no candidate-material DFT runs, and no lookups into material-level DFT databases:
  - **Multi-alloy metallurgy plugin** (`63` descriptors) for precipitation-strengthened steels and alloys;
  - **Amorphous / bulk metallic glass plugin** (`117` descriptors) backed by a 75-element, 2,628-pair Takeuchi–Inoue (2005) binary mixing enthalpy table with coverage-aware missing-pair handling;
  - **Inorganic electronic-structure plugin** (`157` descriptors) encoding oxidation-state heuristics, Pauling ionicity, Butler–Ginley band centers, electronegativity-aligned anion–cation slots, Zintl/Heusler 8·18·24-electron heuristics, Bloch–Wilson electron-parity proxies, and NIST atomic ground-state orbital energies.
- **Loss-Aligned Statistical Estimation**: Uses dual-scale conditional median estimation (`raw` + `log1p`) for non-negative regression targets, a **Bayes-median-motivated zero-inflated $L_1$ hurdle estimator** (`SimPhysHurdleRegressor`, no hand-tuned classification threshold) for point-mass-at-zero targets such as experimental band gaps, and continuous positive-class probabilities in `[0, 1]` for classification.
- **Nested Model Selection & Decoupled API**: Candidate feature and estimator choices are selected independently inside each outer training fold via nested 5-fold CV; inference engines are decoupled from domain featurizers and accept numerical tabular features from diverse scientific domains.

---

## Quickstart

> **Run in your browser (no local setup)**: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/simoje/SimPhys/blob/main/notebooks/quickstart_steels.ipynb) — runs both the quickstart example and the full official 5-fold `matbench_steels` reproduction on a free Colab T4 GPU.

Taking a classic **Fe–Ni–Co–Mo–Ti (maraging-type steel)** system as an example, we use the 312 public steel records as context to predict the strengthening response when **Ti increases from 1 at.% to 2 at.%** (lowering Fe accordingly while holding Ni, Co, and Mo constant).

Install SimPhys and the dataset loader from the repository root (the first run downloads the public dataset and open-source pre-trained weights):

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

# Set device="cuda" if a GPU is available
model = SimPhysRegressor(device="cpu", n_estimators=4)
strength = model.fit_predict(X, data["yield strength"], X_new)

for alloy, mpa in zip(alloys, strength):
    print(f"{alloy}  {mpa:.0f} MPa")
```

Sample output on CPU (`n_estimators=4`):

| Candidate Composition (at.%) | Predicted Yield Strength |
|---|---:|
| Fe₇₀Ni₁₈Co₈Mo₃Ti₁ | 1,247 MPa |
| Fe₆₉Ni₁₈Co₈Mo₃Ti₂ | 1,389 MPa |

Raising Ti from 1 at.% to 2 at.% increases the predicted yield strength by **~142 MPa**, consistent with the physical expectation of Ti-assisted precipitation strengthening in this alloy class. Swap in `AmorphousFeaturizer` + `SimPhysClassifier` for metallic glass formation, `InorganicElectronicFeaturizer` + `SimPhysClassifier` for metallicity classification, or `InorganicElectronicFeaturizer` + `SimPhysHurdleRegressor` for zero-inflated experimental band gaps.

---

## Benchmarks

### 1. Experimental Band Gap (`matbench_expt_gap` · Zero-Inflated Regression)

`matbench_expt_gap` predicts experimental band gaps (eV) across **4,604 unique inorganic compounds** (2,450 metals with $E_g = 0$ eV and 2,154 non-metals with $E_g > 0$ eV) strictly from nominal chemical formulas. Inside each outer training fold $T_k$, nested 5-fold CV (`inner_n_estimators=8`) independently selects between direct and hurdle estimators (`E157_direct`, `E157_hurdle`). All **5 outer folds independently selected `E157_hurdle`**. Across all 4,604 out-of-fold predictions, **3,558 compounds (77.3%) achieve $|\text{error}| \le 0.25$ eV**, **86.6% fall within $0.50$ eV**, and **2,313 of 2,450 metals (94.4%) are predicted at exact `0.0000 eV`**.

![Out-of-fold predicted vs. measured experimental band gaps across 4,604 inorganic compounds (MAE 0.2390 ± 0.0088 eV; 94.4% exact zero-gap hits) and cumulative error distribution (77.3% within 0.25 eV).](docs/assets/expt-gap-en.png)

#### Comparison vs. Published Leaderboard (`matbench_expt_gap`)

Ranked by 5-fold mean MAE (eV, lower is better). Reference entries are taken from the official [MatBench `matbench_expt_gap` leaderboard](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_expt_gap/) (18 published algorithms).

| Algorithm | Mean MAE (eV) ↓ | Fold MAE Std ↓ | Mean RMSE (eV) ↓ | Peak Max Error (eV) ↓ |
|---|---:|---:|---:|---:|
| **SimPhys** *(local nested CV)* | **0.2390** | **0.0088** | **0.6305** | **6.8000** |
| XStack | 0.2773 | 0.0131 | 0.6861 | 9.9000 |
| Darwin | 0.2865 | 0.0083 | 0.7185 | 7.6000 |
| ChemGapLGBM | 0.2870 | 0.0097 | 0.6829 | 7.2887 |
| TabPFN-MatSelect-HYD | 0.3171 | 0.0216 | 0.8231 | 11.0976 |
| Ax/SAASBO CrabNet v1.2.7 | 0.3310 | 0.0071 | 0.8123 | 11.1001 |
| MODNet (v0.1.12) | 0.3327 | 0.0239 | 0.7685 | 9.8955 |

> - **Paired per-fold advantage**: SimPhys improves upon `XStack` on **all 5 folds** (reducing MAE by `0.0236 / 0.0278 / 0.0475 / 0.0391 / 0.0530 eV`; **13.8% lower** overall) and on **all 5 folds** against `TabPFN-MatSelect-HYD` (**24.6% lower**), while also posting lower Mean RMSE (`0.6305 eV`) and Peak Max Error (`6.8000 eV`) than all published composition-only entries.
> - **Gains hold on positive-gap semiconductors & insulators**: Evaluated strictly on the **2,154 non-metal samples with $E_g > 0$**, pooled out-of-fold MAE is **0.4041 eV** for SimPhys vs. **0.4295 eV** for `XStack` (**5.90% lower**) and **0.5158 eV** for `TabPFN-MatSelect-HYD` (**21.65% lower**), confirming improvements on continuous band-gap regression in addition to exact zero-gap identification (`94.4%` exact hits on metals).
> - **Runtime (1× RTX 4060 8 GB)**: `7.9 min` final 5-fold fit/inference; `33.1 min` end-to-end including nested selection.
>
> Artifacts: [Evaluation script](benchmarks/matbench_expt_gap/run_simphys.py) · [Summary report](benchmarks/matbench_expt_gap/report.json) · [Out-of-fold predictions](benchmarks/matbench_expt_gap/results.json.gz)

#### Stepped 3-Stage Ablation Study (`matbench_expt_gap`)

Holding official folds, pre-trained weights, `n_estimators=32`, seeds, and train-only vocabulary locking constant (each successive stage lowers MAE on all five outer folds):

| Ablation Stage | Mean MAE (eV) ↓ | Fold Std ↓ | Mean RMSE (eV) ↓ | Peak Max Error (eV) ↓ | Incremental / Cumulative Gain |
|---|---:|---:|---:|---:|---|
| 1. Atomic fractions + mass fractions (`Direct` median) | 0.3551 | 0.0162 | 0.9353 | 11.6715 | Baseline |
| 2. + **157 electronic descriptors** (`Direct` median) | 0.2484 | 0.0093 | 0.6372 | 9.0107 | **−0.1067 eV (−30.1%)** |
| 3. Full nested CV (all 5 folds selected `E157_hurdle`) | **0.2390** | **0.0088** | **0.6305** | **6.8000** | **−0.0093 eV** · Cumulative **−0.1161 eV (−32.7%)** |

#### Per-Fold Breakdown & Nested Selection (`matbench_expt_gap`)

| Fold | Test Samples | Selected Candidate (Inner 5-Fold MAE) | MAE (eV) ↓ | RMSE (eV) ↓ | Max Error (eV) ↓ |
|---:|---:|---|---:|---:|---:|
| 0 | 921 | `E157_hurdle` (`0.2560 eV`) | 0.2334 | 0.5986 | 6.3800 |
| 1 | 921 | `E157_hurdle` (`0.2629 eV`) | 0.2481 | 0.6268 | 6.4000 |
| 2 | 921 | `E157_hurdle` (`0.2536 eV`) | 0.2505 | 0.6398 | 6.2184 |
| 3 | 921 | `E157_hurdle` (`0.2486 eV`) | 0.2354 | 0.6468 | 5.9470 |
| 4 | 920 | `E157_hurdle` (`0.2537 eV`) | 0.2277 | 0.6406 | 6.8000 |

---

### 2. Experimental Metallicity (`matbench_expt_is_metal` · Classification)

`matbench_expt_is_metal` classifies **4,921 unique inorganic compounds** (2,451 metals, 2,470 non-metals; 81 elements) from nominal composition alone using experimental labels (Zhuo et al., 2018). Inside each outer training fold $T_k$, nested 5-fold stratified CV (`inner_n_estimators=8`) independently selects between atomic-fraction and atomic-plus-mass-fraction views (`E157_at`, `E157_atwt`), choosing `E157_at` on three folds and `E157_atwt` on two.

![Out-of-fold ROC curve across 5 folds (mean ROC-AUC 0.9863 ± 0.0018) and within-class predicted probability separation across 4,921 inorganic compounds (94.7% accuracy at p > 0.5).](docs/assets/expt-is-metal-en.png)

#### Comparison vs. Published Leaderboard (`matbench_expt_is_metal` · Probability ROC-AUC)

Results are ranked by five-fold mean probability ROC-AUC (higher is better), with balanced accuracy (`p > 0.5`) and F1 reported alongside. Baseline scores are taken from the official [MatBench `matbench_expt_is_metal` probability leaderboard](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_expt_is_metal/).

| Algorithm | Mean Probability ROC-AUC ↑ | Fold ROC-AUC Std ↓ | Mean Balanced Accuracy (`p > 0.5`) ↑ | Mean F1 ↑ |
|---|---:|---:|---:|---:|
| **SimPhys** *(local nested CV)* | **0.9863** | **0.0018** | **0.9472** | **0.9468** |
| XStack | 0.9850 | 0.0018 | 0.9433 | 0.9426 |
| TabPFN-MatSelect-HYD | 0.9785 | 0.0030 | 0.9256 | 0.9257 |
| MODNet (v0.1.12) | 0.9725 | 0.0039 | 0.9161 | 0.9153 |
| MODNet (v0.1.10) | 0.9725 | 0.0039 | 0.9161 | 0.9153 |
| AlchemBERT | 0.9596 | 0.0034 | 0.8917 | 0.8907 |

> - **Paired per-fold advantage**: On paired official folds, SimPhys outperforms `XStack` on **all 5 folds** (`+0.0010 / +0.0006 / +0.0008 / +0.0019 / +0.0022` ROC-AUC; mean `+0.0013`), and also improves upon `TabPFN-MatSelect-HYD` on **all 5 folds** (`0.9863` vs. `0.9785`) and `MODNet v0.1.12` (`0.9725`). *(Note: MatBench also maintains a separate hard-label-only table without probability ROC-AUC, where fine-tuned LLM `Darwin` records `0.9598` hard-label BA; the two tables evaluate different output contracts and are not ranked jointly.)*
> - **Runtime (1× RTX 4060 8 GB)**: `4.0 min` final 5-fold fit/inference; `16.0 min` end-to-end including nested selection.
>
> Artifacts: [Evaluation script](benchmarks/matbench_expt_is_metal/run_simphys.py) · [Summary report](benchmarks/matbench_expt_is_metal/report.json) · [Out-of-fold probabilities](benchmarks/matbench_expt_is_metal/results.json.gz)

#### Baseline Comparison (`matbench_expt_is_metal`)

Holding official folds, pre-trained weights, `n_estimators=32`, `softmax_temperature=0.9`, seeds, and train-only vocabulary locking constant:

| Configuration | Mean ROC-AUC ↑ | Fold ROC-AUC Std ↓ | Mean BAcc (`p > 0.5`) ↑ | Classification Error ($1-\text{Acc}$) ↓ |
|---|---:|---:|---:|---:|
| Atomic elemental fractions (`el_at`) | 0.9686 | 0.0041 | 0.9102 | 8.98% |
| Full SimPhys pipeline (157 electronic descriptors + nested CV) | **0.9863** | **0.0018** | **0.9472** | **5.28%** |

- **Full-pipeline gain vs. fractions-only baseline**: ROC-AUC increases by **+0.0177** (reducing pairwise ranking loss $1 - \text{AUC}$ by **56.3%**), classification error rate drops from `8.98%` to `5.28%` (**41.2% relative reduction**), balanced accuracy rises by **+3.70 percentage points**, and fold standard deviation falls by more than half (`0.0041 → 0.0018`).

#### Per-Fold Breakdown & Nested Selection (`matbench_expt_is_metal`)

| Fold | Test Samples | Selected Candidate (Inner 5-Fold AUC) | ROC-AUC ↑ | Balanced Accuracy (`p > 0.5`) ↑ | Accuracy ↑ | F1 ↑ |
|---:|---:|---|---:|---:|---:|---:|
| 0 | 985 | `E157_at` (`0.9838`) | 0.9877 | 0.9502 | 0.9503 | 0.9489 |
| 1 | 984 | `E157_at` (`0.9861`) | 0.9840 | 0.9380 | 0.9380 | 0.9378 |
| 2 | 984 | `E157_at` (`0.9837`) | 0.9864 | 0.9472 | 0.9472 | 0.9472 |
| 3 | 984 | `E157_atwt` (`0.9838`) | 0.9887 | 0.9543 | 0.9543 | 0.9543 |
| 4 | 984 | `E157_atwt` (`0.9849`) | 0.9846 | 0.9461 | 0.9461 | 0.9458 |

---

### 3. Steel Yield Strength (`matbench_steels` · Regression)

In [MatBench v0.1](https://matbench.materialsproject.org/), `matbench_steels` evaluates yield-strength prediction across 312 steels from nominal composition alone. Using the fixed 63-descriptor metallurgy configuration with dual-scale conditional median estimation on the official 5-fold splits, **244 of 312 steels (78.2%) achieve an absolute error within 100 MPa**.

![Out-of-fold predicted vs. measured yield strength across 312 steels and cumulative error distribution (244 / 312 within 100 MPa).](docs/assets/steels-en.png)

#### Comparison vs. Published Leaderboard (`matbench_steels`)

Ranked by 5-fold mean MAE (MPa, lower is better). Reference entries are taken from the official [MatBench `matbench_steels` leaderboard](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_steels/); SimPhys results are local official 5-fold evaluations ([PR #466](https://github.com/materialsproject/matbench/pull/466) under maintainer review).

| Algorithm | Mean MAE ↓ | Fold MAE Std ↓ | Mean RMSE ↓ | Peak Max Error ↓ |
|---|---:|---:|---:|---:|
| **SimPhys** *(local · PR #466)* | **74.34** | 10.42 | 110.01 | 611.05 |
| TabPFN-MatSelect-HYD | 75.38 | 10.68 | 110.80 | 711.19 |
| Atomic-AffQRF | 75.54 | 8.14 | 107.48 | 423.55 |
| TPOT-Mat | 79.95 | 13.59 | 115.37 | 522.62 |
| XStack | 80.20 | 9.37 | 114.28 | 449.44 |
| MODNet (v0.1.12) | 87.76 | 12.22 | 144.77 | 1121.05 |

> SimPhys lowers 5-fold mean MAE by **1.4%** relative to `TabPFN-MatSelect-HYD` (`4/5` folds) and **7.3%** relative to `XStack` (`4/5` folds), completing all 5 folds in `1.2 min` on 1× RTX 4060 (8 GB). Given the small dataset size (312 steels), the narrow 1.05 MPa margin over the closest published baseline is sensitive to individual difficult alloys, and tree/kernel baselines (such as `Atomic-AffQRF`) achieve lower outlier-dominated RMSE and peak error.
>
> Artifacts: [Evaluation script](benchmarks/matbench_steels/run_simphys.py) · [Summary report](benchmarks/matbench_steels/report.json) · [Out-of-fold predictions](benchmarks/matbench_steels/results.json.gz)

#### 2×2 Ablation Study (`matbench_steels`)

Holding official folds, pre-trained weights, random seeds, dual-scale averaging, and fresh per-fold initialization constant (5-fold mean MAE, MPa):

| Feature Input Configuration | Conditional Mean | Conditional Median |
|---|---:|---:|
| Atomic fractions + weight percentages | 76.27 | 75.44 |
| Atomic fractions + weight percentages + **63 metallurgy descriptors** | 75.99 | **74.34** |

- **Physics descriptor contribution**: Under conditional median inference, adding the 63 metallurgy descriptors lowers 5-fold mean MAE by **1.11 MPa** (`75.44 → 74.34 MPa`), while outlier-driven RMSE rises slightly (`106.62 → 110.01 MPa`).
- **Estimator criterion contribution**: With full features, switching from conditional mean to conditional median lowers 5-fold mean MAE by **1.66 MPa** (`75.99 → 74.34 MPa`).

#### Per-Fold Breakdown (`matbench_steels`)

| Fold | Test Samples | MAE (MPa) | RMSE (MPa) | Max Error (MPa) |
|---:|---:|---:|---:|---:|
| 0 | 63 | 88.18 | 125.91 | 419.94 |
| 1 | 63 | 60.92 | 84.36 | 399.13 |
| 2 | 62 | 65.29 | 91.01 | 422.05 |
| 3 | 62 | 83.76 | 125.29 | 611.05 |
| 4 | 62 | 73.53 | 123.49 | 560.37 |

---

### 4. Metallic Glass Formation (`matbench_glass` · Classification)

`matbench_glass` evaluates binary bulk metallic glass-forming ability (GFA) across **5,680 unique alloys** (4,035 glass-forming, 1,645 non-glass; 55 elements; 1–3 elements per alloy) from nominal composition alone. Inside each outer training fold $T_k$, nested 5-fold stratified CV (`inner_n_estimators=8`) independently selects among three candidates (`G117_phys_only`, `G117_at`, `G117_atwt`) before refitting on full $T_k$ (`n_estimators=32`).

![Out-of-fold ROC curve across 5 folds (mean ROC-AUC 0.9623 ± 0.0061) and within-class predicted probability separation across 5,680 alloys (90.4% accuracy at p > 0.5).](docs/assets/glass-en.png)

#### Comparison vs. Published Leaderboard (`matbench_glass` · Probability ROC-AUC)

Results are ranked by five-fold mean probability ROC-AUC (higher is better), with balanced accuracy (`p > 0.5`) and F1 reported alongside. Baseline scores are taken from the official [MatBench `matbench_glass` probability leaderboard](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_glass/).

| Algorithm | Mean Probability ROC-AUC ↑ | Fold ROC-AUC Std ↓ | Mean Balanced Accuracy (`p > 0.5`) ↑ | Mean F1 ↑ |
|---|---:|---:|---:|---:|
| MODNet (v0.1.12) | **0.9899** | 0.0033 | 0.9603 | 0.9784 |
| **SimPhys** *(local nested CV)* | **0.9623** | **0.0061** | 0.8727 | 0.9330 |
| XStack | 0.9608 | 0.0071 | 0.8731 | 0.9347 |
| CompGBM | 0.9530 | 0.0076 | 0.8632 | 0.9301 |
| TabPFN-MatSelect-HYD | 0.9514 | 0.0070 | 0.8466 | 0.9240 |
| MODNet (v0.1.10) | 0.9329 | 0.0102 | 0.8107 | 0.9104 |
| AlchemBERT | 0.8833 | 0.0146 | 0.7702 | 0.8782 |

> - **Paired per-fold comparison**: SimPhys outperforms `XStack` on **4/5 folds** (`+0.0015` mean ROC-AUC), `TabPFN-MatSelect-HYD` on **all 5 folds** (`+0.0109`), and `CompGBM` (`+0.0093`), while remaining below `MODNet (v0.1.12)` (`0.9899`).
> - **Runtime (1× RTX 4060 8 GB)**: `3.5 min` final 5-fold fit/inference; `17.4 min` end-to-end including nested selection.
>
> Artifacts: [Evaluation script](benchmarks/matbench_glass/run_simphys.py) · [Summary report](benchmarks/matbench_glass/report.json) · [Out-of-fold probabilities](benchmarks/matbench_glass/results.json.gz)

#### Baseline Comparison (`matbench_glass`)

Holding official folds, pre-trained weights, `n_estimators=32`, `softmax_temperature=0.9`, seeds, and train-only vocabulary locking constant:

| Configuration | Mean ROC-AUC ↑ | Fold ROC-AUC Std ↓ | Mean BAcc (`p > 0.5`) ↑ | Classification Error ($1-\text{Acc}$) ↓ |
|---|---:|---:|---:|---:|
| Atomic fractions + mass fractions | 0.9351 | 0.0111 | 0.8545 | 13.10% |
| Full SimPhys pipeline (117 amorphous descriptors + nested CV) | **0.9623** | **0.0061** | **0.8727** | **9.65%** |

- **Full-pipeline gain vs. fractions-only baseline**: ROC-AUC increases by **+0.0272** (reducing pairwise ranking loss $1 - \text{AUC}$ by **42.0%**), classification error rate drops from `13.10%` to `9.65%` (**26.3% relative reduction**), balanced accuracy rises by **+0.0182**, and fold standard deviation drops by **45%** (`0.0111 → 0.0061`).

#### Per-Fold Breakdown & Nested Selection (`matbench_glass`)

| Fold | Test Samples | Selected Candidate (Inner 5-Fold AUC) | ROC-AUC ↑ | Balanced Accuracy (`p > 0.5`) ↑ | Accuracy ↑ | F1 ↑ |
|---:|---:|---|---:|---:|---:|---:|
| 0 | 1,136 | `G117_at` (`0.9525`) | 0.9732 | 0.8893 | 0.9181 | 0.9433 |
| 1 | 1,136 | `G117_at` (`0.9578`) | 0.9596 | 0.8469 | 0.8873 | 0.9224 |
| 2 | 1,136 | `G117_atwt` (`0.9542`) | 0.9544 | 0.8624 | 0.8979 | 0.9294 |
| 3 | 1,136 | `G117_at` (`0.9545`) | 0.9622 | 0.8791 | 0.9049 | 0.9336 |
| 4 | 1,136 | `G117_atwt` (`0.9531`) | 0.9621 | 0.8858 | 0.9093 | 0.9365 |

---

### Evaluation Protocol & Reproducibility

SimPhys follows the exact official MatBench v0.1 5-fold splits and provides standalone scripts, out-of-fold prediction archives, and per-fold configuration logs:

- **Nested model selection**: On `matbench_glass`, `matbench_expt_is_metal`, and `matbench_expt_gap`, an inner 5-fold CV (`inner_n_estimators=8`, `1e-4` simplicity tie tolerance) selects among each task's candidate configurations strictly inside each outer training fold without passing test-fold inputs or labels (checked by [`tests/test_nested_cv.py`](tests/test_nested_cv.py)). `matbench_steels` evaluates a single fixed metallurgy configuration.
- **Train-only feature fitting**: Fresh featurizers and estimators are instantiated per fold; element vocabularies and zero-variance column masks are fitted strictly on training partitions. Outer-fold test targets are excluded from feature fitting, model selection, and prediction, and are used only for scoring.
- **Archive & scoring verification**: All four `results.json.gz` files are verified genuine gzip-compressed JSON archives whose cached fold metrics match independent recomputation against official test targets to `1e-8` tolerance; both classification archives pass upstream `materialsproject/matbench` probability validation (`scripts.test_submission`, finite probabilities in `[0, 1]`).
- **Seeds & hardware**: Final models use 32 estimators per fold (`random_state = 42 + fold`; `142 + fold` for `SimPhysRegressor`'s `log1p` branch; `52 + fold` and `152 + fold` for `SimPhysHurdleRegressor`'s positive quantile branches). All wall-clock timings are measured on 1× NVIDIA RTX 4060 (8 GB); published MatBench baselines use heterogeneous hardware and search protocols, so timings are reported without cross-hardware speedup ratios.

---

## Architecture & Methodology

SimPhys separates structured compositional physics descriptors from the universal Tabular Transformer backbone:

> **Nominal Composition** &nbsp;──▶&nbsp; **Physics Prior Layer** (Analytical descriptors + elemental fractions) &nbsp;──▶&nbsp; **TabICLv2 Engine** (Regressor / Classifier / Hurdle) &nbsp;──▶&nbsp; **Loss-Aligned Prediction**

### 1. Multi-Alloy Metallurgy Plugin ([`simphys/domains/metallurgy.py`](simphys/domains/metallurgy.py) · 63 Descriptors)

In the Quickstart steel example, raising Ti from 1 at.% to 2 at.% shifts the Miedema mixing enthalpy proxy from **−2.42** to **−3.21 kJ/mol** and doubles the stoichiometric Ni₃Ti proxy (`0.01 → 0.02`). On `matbench_steels`, 14 elements enter each training-fold vocabulary, yielding **91 input features**:

| Descriptor Group | Dim | Representative Compositional Proxies |
|---|---:|---|
| Universal alloy parameters | 5 | Atomic-size mismatch ($\delta_r$), ideal configurational entropy, VEC, electronegativity spread, active element count |
| Morinaga $d$-electron parameters | 5 | Fe/Ni-host $d$-orbital energy level ($M_d$) and bond-order ($B_o$) statistics |
| Miedema mixing enthalpy | 6 | $\Delta H_{\text{mix}}$, $\|\Delta H_{\text{mix}}\|$, pairwise enthalpy std, concentration-weighted extreme pairs, solid-solution $\Omega$ |
| Elastic & lattice mismatch | 10 | Voigt & Reuss shear moduli ($G$), Voigt bulk modulus ($K$), Pugh ratio ($K/G$), Labusch mismatch, melting-point mixing stats |
| Phase stability & element groups | 21 | Schaeffler $\text{Cr}_{\text{eq}}/\text{Ni}_{\text{eq}}$, Andrews $M_s/A_{e1}/A_{e3}$ empirical formulas, carbide-former stoichiometry, interstitial & $d$-block groups |
| Precipitation & host distortion | 16 | Stoichiometry-limited $\text{Ni}_3\text{Ti}/\text{Ni}_3\text{Al}/\text{NiAl}/M_2C/MC/\text{Fe}_2\text{Mo}$ proxies, IIW carbon equivalent, Schramm SFE, host-relative $c^{2/3}$ distortion |

All 91 binary element pairs occurring in `matbench_steels` are parameterized directly from [Takeuchi & Inoue (2005), Tables 1–3](https://doi.org/10.2320/matertrans.46.2817). These indices serve as compositional proxies; actual microstructures and strength also depend on heat treatment, grain size, and thermomechanical processing.

### 2. Amorphous / BMG Physics Plugin ([`simphys/domains/amorphous.py`](simphys/domains/amorphous.py) · 117 Descriptors)

Designed for multi-component metallic glass systems across 55+ elements and backed by a **75-element, 2,628-valid-pair** Takeuchi–Inoue (2005) binary mixing enthalpy table ([`_miedema_ti2005.py`](simphys/domains/_miedema_ti2005.py)) with coverage-aware missing-pair handling, producing finite, NaN-free feature matrices across all 5,680 `matbench_glass` alloys:

| Descriptor Group | Dim | Representative Compositional Proxies |
|---|---:|---|
| Inoue heuristics, Miedema & Egami criteria | 20 | $\Delta S_{\text{mix}}/R$, HHI concentration index, $\delta_r$, $r_{\max}/r_{\min}$, $\delta_V$, Egami–Waseda $\lambda_0$ & $\lambda_V$, $\Delta H_{\text{mix}}$, pairwise $\Delta H$ extrema/spread, negative-pair weight, $\ln(1+\Omega)$, table coverage |
| Ordered ternary physical tensor | 39 | Top-1/2/3 slot profiles (`frac`, $Z$, Mendeleev no., $r$, $\chi$, $T_m$, $V_m$, VEC, $n_d$, $n_p$) plus ordered pairwise $\Delta H_{ij}$, Miracle radius ratios $R^*$, and $\|\Delta \chi_{ij}\|$ |
| NaN-free elemental distributions | 40 | Composition-weighted mean, std, min, max, and range over 8 finite atomic properties (`mendeleev`, `radius`, `eneg`, `tm_k`, `vm`, `row`, `group`, `mass`) |
| Valence shells & deep-eutectic families | 18 | Period-aware $s/p/d/f$ occupancy, unfilled orbital holes, $d$-electron share, $T_{m,\min}/\bar T_m$, metalloid / ETM-RE / LTM / simple-metal fractions & $\text{TM}_{80}\text{M}_{20}$ eutectic proximity |

### 3. Inorganic Electronic-Structure Plugin ([`simphys/domains/electronic.py`](simphys/domains/electronic.py) · 157 Descriptors)

Shared across both `matbench_expt_is_metal` and `matbench_expt_gap` using nominal composition alone—no crystal structures, no candidate-material DFT runs, and no material-level DFT lookups:

| Descriptor Group | Dim | Representative Compositional Proxies |
|---|---:|---|
| Charge neutrality & Pauling ionicity | 16 | Common & ICSD oxidation-state charge balance, minimum charge imbalance, oxidation span, max/weighted Pauling ionicity, $\Delta\chi^2$, $\Delta S_{\text{mix}}/R$, $L_2/L_3/L_5$ stoichiometry norms |
| Frontier orbitals & metallization | 12 | Mulliken absolute electronegativity ($\chi_M$), Butler–Ginley geometric band center, Pearson chemical hardness ($\eta$), anion–cation $I_1 - EA$ gaps, Herzfeld molar-volume ratio |
| Valence shells & Mooser–Pearson heuristics | 16 | Period-aware $s/p/d/f$ occupancy & shares, unfilled orbital holes, VEC stats, Mooser–Pearson $8 - N$ distances to `VEC = 4 / 8` |
| Electronegativity-aligned 4-slot tensor | 40 | Anion-to-cation ordered slots (`an1`, `mid1`, `mid2`, `cat1` × 9 atomic properties) plus $r_{\text{cat}}/r_{\text{an}}$, $\Delta\chi$, $\Delta I_1$, and anion/cation molar ratio |
| Elemental distributions & families | 48 | Weighted mean, std, range, MAD over 10 finite properties (including $\ln(1 + \kappa_{\text{th}})$) + 8 inorganic family fractions (chalcogen, oxygen, halogen, pnictogen, metalloid, alkali/alkaline, TM, RE) |
| Zintl/Heusler, Bloch–Wilson & NIST AO | 25 | Reduced formula unit stoichiometry & integer deviation, bonding-valence (`vec_bond`, excluding core-like $p$-block $d^{10}$) 8/18/24-electron Half/Full-Heusler & Zintl proxies, Bloch–Wilson odd/even electron-count parity proxies (compositional heuristics; actual metallicity also depends on crystal structure and correlation), ICSD oxidation preference rank & electronegativity sign alignment, NIST 1997 free-atom ground-state HOMO/LUMO orbital character & gap |

### 4. Domain-Agnostic ICL Engine ([`simphys/core/icl_engine.py`](simphys/core/icl_engine.py))

- **`SimPhysRegressor`**: Dual-scale (`raw` + `log1p`) conditional median estimation (`output_type="median"`) with sequential GPU cache release.
- **`SimPhysClassifier`**: Fits fresh `TabICLClassifier` instances per fold and emits continuous positive-class probabilities in `[0, 1]`.
- **`SimPhysHurdleRegressor`**: **Bayes-median-motivated zero-inflated $L_1$ hurdle estimator** for non-negative targets with a point mass at zero (requiring no hand-tuned decision threshold):
  - For an exact conditional distribution $Y \mid x$ with $p(x) = P(Y > 0 \mid x)$, the $L_1$-optimal point forecast is $0$ when $p(x) \le 0.5$ and $Q_{Y^+ \mid x}\!\left(\frac{p(x) - 0.5}{p(x)}\right)$ when $p(x) > 0.5$.
  - SimPhys estimates the probability of a positive target $\hat p(x)$ using `SimPhysClassifier` and fits separate conditional quantile models on the `raw` and `log1p` scales using positive samples ($Y > 0$). After transforming the log-scale quantile predictions back to the original scale, it performs linear interpolation on each 50-point quantile grid and averages the two predictions equally.
  - The three stages execute sequentially (`batch_size=4`, releasing CUDA cache between stages) and run smoothly on a single 8 GB RTX 4060 GPU.

---

## Reproduction

After installing SimPhys and `matminer` in Quickstart, add `matbench` and `pytest` (`--no-deps` prevents MatBench 0.6's legacy dependency constraints from downgrading the current scientific Python environment):

```bash
python -m pip install --no-deps matbench==0.6
python -m pip install pytest

# 1. Reproduce MatBench expt_gap (nested 5-fold CV; add --run-ablation for 3-stage stepped controls)
python benchmarks/matbench_expt_gap/run_simphys.py --device cuda --inner-n-estimators 8 --n-estimators 32 --out-dir runs/expt_gap --report-path runs/expt_gap/report.json

# 2. Reproduce MatBench expt_is_metal (nested 5-fold CV; add --run-ablation for fractions-only control)
python benchmarks/matbench_expt_is_metal/run_simphys.py --device cuda --inner-n-estimators 8 --n-estimators 32 --out-dir runs/expt_is_metal --report-path runs/expt_is_metal/report.json

# 3. Reproduce MatBench steels (add --run-ablation for full 2x2 controls)
python benchmarks/matbench_steels/run_simphys.py --device cuda --n-estimators 32 --output-type median --out-dir runs/steels --report-path runs/steels/report.json

# 4. Reproduce MatBench glass (nested 5-fold CV; add --run-ablation for fractions-only control)
python benchmarks/matbench_glass/run_simphys.py --device cuda --inner-n-estimators 8 --n-estimators 32 --out-dir runs/glass --report-path runs/glass/report.json
```

- **CPU execution**: Change `--device cuda` to `--device cpu`.
- **Unit tests**: Execute `python -m pytest -v` (18 tests covering all three domain plugins, Takeuchi–Inoue enthalpy entries, period-aware valence shells, Heusler/Bloch–Wilson/NIST orbital proxies, hurdle quantile interpolation, train-only vocabulary locking, nested-CV tie-breaking and train-only signature isolation, ablation modes and 2×2 output-type dispatch, upstream probability scoring, and gzip round-trip integrity).
- **Machine-readable index & citation**: See [`docs/llms.txt`](docs/llms.txt) and [`CITATION.cff`](CITATION.cff).

*Package target: Python 3.10+. Verified benchmark reproduction environment: Python 3.11 · PyTorch 2.6.0+cu124 · TabICL 2.2.1 · pymatgen 2026.10.24 · matminer 0.10.1 · MatBench 0.6 · NumPy 2.2.6 · pandas 2.3.3 · scikit-learn 1.9.1.*

---

## References & License

SimPhys source code is released under the [MIT License](LICENSE). Third-party libraries, pre-trained weights, and benchmark datasets remain subject to their respective licenses.

- [TabICLv2](https://arxiv.org/abs/2602.11139) · Qu et al., 2026. Hierarchical Tabular Transformer and in-context learning (BSD-3-Clause).
- [MatBench](https://doi.org/10.1038/s41524-020-00406-3) · Dunn et al., 2020. Materials property prediction benchmark suite.
- [Predicting the Band Gaps of Inorganic Solids by Machine Learning](https://doi.org/10.1021/acs.jpclett.8b00124) · Zhuo et al., 2018. *J. Phys. Chem. Lett.* (experimental gap & metallicity datasets).
- [Miedema Binary Mixing Enthalpies](https://doi.org/10.2320/matertrans.46.2817) · Takeuchi & Inoue, 2005. Tables 1–3.
- [Stabilization of Metallic Supercooled Liquid and Bulk Amorphous Alloys](https://doi.org/10.1016/S1359-6454(99)00300-6) · Inoue, 2000. *Acta Materialia*.
- [Atomic Size Effect on the Formability of Metallic Glasses](https://doi.org/10.1016/0022-3093(84)90210-2) · Egami & Waseda, 1984. *J. Non-Cryst. Solids*.
- [A Structural Model for Metallic Glasses](https://doi.org/10.1038/nmat1219) · Miracle, 2004. *Nature Materials*.
- [Local-Density-Functional Calculations of the Energy of Atoms](https://doi.org/10.1103/PhysRevA.55.191) · Kotochigova et al., 1997. *Phys. Rev. A* (NIST free-atom orbital energies).
- [Simple Rules for the Understanding of Heusler Compounds](https://doi.org/10.1016/j.progsolidstchem.2011.02.001) · Graf, Felser & Parkin, 2011. *Prog. Solid State Chem.*

```bibtex
@misc{simoje2026simphys,
  author       = {Simoje},
  title        = {SimPhys: A Physics-Informed In-Context Learning Framework for Scarce Experimental Data},
  year         = {2026},
  howpublished = {\url{https://github.com/simoje/SimPhys}}
}
```
