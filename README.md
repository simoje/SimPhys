<h1 align="center">
  <img src="docs/assets/simphys.jpg" alt="SimPhys · Physics-informed in-context learning" width="100%">
</h1>

<p align="center">
  <strong>Physics-Informed In-Context Learning Model for Small-Sample Materials Science</strong>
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
  <a href="https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_steels/"><img src="https://img.shields.io/badge/MatBench_Steels-74.34_MPa-0B5394" alt="MatBench Steels 74.34 MPa"></a>
  <a href="https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_glass/"><img src="https://img.shields.io/badge/MatBench_Glass-0.9625_AUC-0B5394" alt="MatBench Glass 0.9625 ROC-AUC"></a>
</p>

**Multi-material physics representations × pre-trained Tabular Transformer: tuning-free, high-accuracy materials property prediction from scarce experimental data.**

High-quality experimental data in materials research are scarce, making it difficult for purely data-driven models to capture nonlinear multi-element couplings from a few hundred to a few thousand measurements. **SimPhys** decouples **structured domain-physics representations** from **pre-trained in-context learning (ICL)**: it encodes metallurgical thermodynamics, electronic structure, elastic mismatch, and glass-forming topological criteria into analytical descriptors and feeds them to the open-source hierarchical Tabular Transformer [TabICLv2](https://github.com/soda-inria/tabicl) (BSD-3-Clause). Historical experiments act directly as context for single-pass batch inference on candidate formulations—**without gradient fine-tuning or task-specific retraining**.

> **Official MatBench v0.1 5-Fold Evaluations (1× NVIDIA RTX 4060, 8 GB VRAM)**
>
> - **`matbench_steels` (Regression, 312 steels)**: **74.34 ± 10.42 MPa** 5-fold mean MAE (**1.4% lower** than `TabPFN-MatSelect-HYD` at `75.38 MPa` on the [MatBench leaderboard](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_steels/) · **~75 s** full 5-fold runtime)
> - **`matbench_glass` (Classification, 5,680 alloys)**: **0.9625 ± 0.0063** 5-fold mean probability ROC-AUC (surpassing `XStack (0.9608)`, `CompGBM (0.9530)`, and `TabPFN-MatSelect-HYD (0.9514)` on the [MatBench probability leaderboard](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_glass/), second only to `MODNet v0.1.12`; **+0.0274** ablation gain from physics priors · **~3.5 min** full 5-fold runtime)

---

## Key Features

- **Gradient-Free In-Context Inference (Gradient-Free ICL)**: Feeds experimental datasets directly as context to TabICLv2 (`SimPhysRegressor` and `SimPhysClassifier`) for single-pass batch inference, avoiding overfitting and heavy retraining overhead.
- **Modular Analytical Physics Plugins**: Ships with two zero-DFT, literature-verified physical featurizers—a 63-descriptor **multi-alloy metallurgy plugin** and a 117-descriptor **amorphous / bulk metallic glass (BMG) plugin** backed by the full 75-element Takeuchi–Inoue (2005) binary liquid mixing enthalpy table.
- **Task-Aligned Statistical Estimation**: Uses dual-scale conditional median estimation (`raw` + `log1p`) for non-negative regression targets (aligning with $L_1$/MAE loss while avoiding inverse-log Jensen bias), and continuous positive-class probabilities for classification (`ROC-AUC` and thresholded balanced accuracy).
- **Domain-Agnostic Decoupled Engine**: Both inference engines are completely decoupled from domain featurizers and accept arbitrary custom numerical descriptor tables for other material classes or scientific domains.

---

## Quickstart

> **Try it in your browser (no local setup)**: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/simoje/SimPhys/blob/main/notebooks/quickstart_steels.ipynb) — runs both the quickstart example and the full official 5-fold `matbench_steels` reproduction on a free Colab T4 GPU.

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

The model captures the pronounced Ti-driven precipitation strengthening trend (**+142 MPa**). For binary classification (e.g., metallic glass formation), swap in `AmorphousFeaturizer` and `SimPhysClassifier` to obtain continuous probabilities via `fit_predict_proba(X_train, y_train, X_test)`.

---

## Benchmarks

### 1. Steel Yield Strength (`matbench_steels` · Regression)

In [MatBench v0.1](https://matbench.materialsproject.org/), `matbench_steels` evaluates yield-strength prediction across 312 steels from nominal chemical composition alone. Following the exact official 5-fold splits, each sample is predicted once out-of-fold and fold MAEs are averaged equally. Across all 312 alloys, **244 samples (78.2%) achieve an absolute error within 100 MPa**.

![Out-of-fold predicted vs. measured yield strength across 312 steels and cumulative error distribution (244 / 312 within 100 MPa).](docs/assets/steels-en.png)

#### Leaderboard Comparison (`matbench_steels`)

Entries are ranked by 5-fold mean MAE (MPa, lower is better). Reference results are taken from the official [MatBench `matbench_steels` leaderboard](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_steels/).

| Algorithm | Mean MAE ↓ | Fold MAE Std ↓ | Mean RMSE ↓ | Peak Max Error ↓ |
|---|---:|---:|---:|---:|
| **SimPhys** | **74.34** | 10.42 | 110.01 | 611.05 |
| TabPFN-MatSelect-HYD | 75.38 | 10.68 | 110.80 | 711.19 |
| Atomic-AffQRF | 75.54 | 8.14 | 107.48 | 423.55 |
| TPOT-Mat | 79.95 | 13.59 | 115.37 | 522.62 |
| MODNet (v0.1.12) | 87.76 | 12.22 | 144.77 | 1121.05 |

> On the primary ranking metric (5-fold mean MAE), SimPhys reduces error by **1.4%** relative to `TabPFN-MatSelect-HYD` (`74.34` vs. `75.38 MPa`), while exhibiting complementary trade-offs on outlier-dominated variance and peak error relative to specialized tree/kernel methods (such as Atomic-AffQRF).
>
> Artifacts: [Evaluation script](benchmarks/matbench_steels/run_simphys.py) · [Summary report](benchmarks/matbench_steels/report.json) · [Out-of-fold predictions](benchmarks/matbench_steels/results.json.gz)

#### 2×2 Ablation Study (`matbench_steels`)

Holding official folds, pre-trained weights, random seeds, dual-scale averaging, and fresh per-fold initialization constant (5-fold mean MAE, MPa):

| Feature Input Configuration | Conditional Mean | Conditional Median |
|---|---:|---:|
| Atomic + weight elemental fractions | 76.27 | 75.44 |
| Atomic + weight fractions + **63 physical descriptors** | 75.99 | **74.34** |

- **Physics prior gain**: Under conditional median inference, adding the 63 analytical descriptors lowers 5-fold mean MAE by **1.11 MPa** (`75.44 → 74.34 MPa`).
- **Estimator criterion gain**: With full features, switching from conditional mean to conditional median lowers 5-fold mean MAE by **1.66 MPa** (`75.99 → 74.34 MPa`).

#### Per-Fold Breakdown (`matbench_steels`)

| Fold | Test Samples | MAE (MPa) | RMSE (MPa) | Max Error (MPa) |
|---:|---:|---:|---:|---:|
| 0 | 63 | 88.18 | 125.91 | 419.94 |
| 1 | 63 | 60.92 | 84.36 | 399.13 |
| 2 | 62 | 65.29 | 91.01 | 422.05 |
| 3 | 62 | 83.76 | 125.29 | 611.05 |
| 4 | 62 | 73.53 | 123.49 | 560.37 |

---

### 2. Metallic Glass Formation (`matbench_glass` · Classification)

`matbench_glass` evaluates binary bulk metallic glass-forming ability (GFA) across **5,680 unique alloys** (4,035 glass-forming, 1,645 non-glass; 55 constituent elements; 1–3 elements per alloy) from nominal composition alone. To eliminate outer-fold model selection bias, all featurizer design checks were conducted strictly inside `fold_0`'s training partition (inner 5-fold stratified CV on 4,544 samples), followed by a single locked blind evaluation across the five official test folds.

![Out-of-fold ROC curve across 5 folds (mean ROC-AUC 0.9625 ± 0.0063) and within-class predicted probability separation across 5,680 alloys (90.4% accuracy at p > 0.5).](docs/assets/glass-en.png)

#### Leaderboard Comparison (`matbench_glass` · Probability ROC-AUC)

Entries are ranked by 5-fold mean probability ROC-AUC (higher is better), alongside verified balanced accuracy (`p > 0.5`) and F1 from the official [MatBench `matbench_glass` probability leaderboard](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_glass/).

| Algorithm | Mean Probability ROC-AUC ↑ | Fold ROC-AUC Std ↓ | Mean Balanced Accuracy (`p > 0.5`) ↑ | Mean F1 ↑ |
|---|---:|---:|---:|---:|
| MODNet (v0.1.12) | **0.9899** | 0.0033 | 0.9603 | 0.9784 |
| **SimPhys** | **0.9625** | **0.0063** | 0.8728 | 0.9336 |
| XStack | 0.9608 | 0.0071 | 0.8731 | 0.9347 |
| CompGBM | 0.9530 | 0.0076 | 0.8632 | 0.9301 |
| TabPFN-MatSelect-HYD | 0.9514 | 0.0070 | 0.8466 | 0.9240 |
| MODNet (v0.1.10) | 0.9329 | 0.0102 | 0.8107 | 0.9104 |
| AlchemBERT | 0.8833 | 0.0146 | 0.7702 | 0.8782 |

> In a single blind 5-fold run (~3.5 min on 1× RTX 4060 8 GB), SimPhys surpasses the 8-model ensemble `XStack` (+0.0017 ROC-AUC with ~134× faster runtime), `CompGBM` (+0.0095), and `TabPFN-MatSelect-HYD` (+0.0111), trailing only `MODNet (v0.1.12)` among published probability entries.
>
> Artifacts: [Evaluation script](benchmarks/matbench_glass/run_simphys.py) · [Summary report](benchmarks/matbench_glass/report.json) · [Out-of-fold probabilities](benchmarks/matbench_glass/results.json.gz)

#### Controlled Ablation Study (`matbench_glass`)

Holding official folds, pre-trained weights, `n_estimators=32`, `softmax_temperature=0.9`, seeds, and train-only vocabulary locking constant:

| Feature Input Configuration | Mean ROC-AUC ↑ | Fold ROC-AUC Std ↓ | Mean BAcc (`p > 0.5`) ↑ | Mean F1 ↑ |
|---|---:|---:|---:|---:|
| Atomic + weight elemental fractions | 0.9351 | 0.0111 | 0.8545 | 0.9059 |
| Atomic + weight fractions + **117 amorphous descriptors** | **0.9625** | **0.0063** | **0.8728** | **0.9336** |

- **Physics prior gain**: Injecting the 117 analytical amorphous descriptors increases 5-fold mean ROC-AUC by **+0.0274** (cutting $1 - \text{AUC}$ ranking error by **42.2%**), reduces fold-to-fold standard deviation by **43%** (`0.0111 → 0.0063`), and improves balanced accuracy by **+0.0183**.

#### Per-Fold Breakdown (`matbench_glass`)

| Fold | Test Samples | ROC-AUC ↑ | Balanced Accuracy (`p > 0.5`) ↑ | Accuracy ↑ | F1 ↑ |
|---:|---:|---:|---:|---:|---:|
| 0 | 1,136 | 0.9735 | 0.8877 | 0.9173 | 0.9427 |
| 1 | 1,136 | 0.9595 | 0.8490 | 0.8891 | 0.9236 |
| 2 | 1,136 | 0.9544 | 0.8624 | 0.8979 | 0.9294 |
| 3 | 1,136 | 0.9627 | 0.8791 | 0.9076 | 0.9357 |
| 4 | 1,136 | 0.9621 | 0.8858 | 0.9093 | 0.9365 |

---

### Evaluation Protocol & Integrity

- **Strict fold isolation**: Fresh featurizer and estimator instances are initialized per fold; element vocabularies and zero-variance column filters are fitted exclusively on training folds, and only test inputs (`include_target=False`) are exposed prior to recording predictions.
- **Probability compliance & gzip integrity**: All classification outputs are finite positive-class probabilities in `[0, 1]` verified against the upstream `materialsproject/matbench` probability scorer (`scripts.test_submission`) to `1e-8` agreement; all archived `results.json.gz` files are verified genuine gzip-compressed JSON.
- **Deterministic settings**: 32 estimators per fold (`random_state = 42 + fold`; `142 + fold` for the `log1p` regression branch).

---

## Architecture & Methodology

SimPhys follows a two-stage decoupled pipeline separating structured physical knowledge from the universal Tabular Transformer backbone:

> **Nominal Composition** &nbsp;──▶&nbsp; **Physics Prior Layer** (Domain analytical descriptors + elemental fractions) &nbsp;──▶&nbsp; **TabICLv2 Engine** (Regressor / Classifier) &nbsp;──▶&nbsp; **Calibrated Prediction**

### 1. Multi-Alloy Metallurgy Plugin (`simphys/domains/metallurgy.py` · 63 Descriptors)

In the Quickstart steel example above, raising Ti from 1 at.% to 2 at.% shifts the computed Miedema mixing enthalpy from **−2.42** to **−3.21 kJ/mol** while increasing the stoichiometric Ni₃Ti precipitation proxy. On `matbench_steels`, 14 elements enter each training-fold vocabulary, yielding **91 input features**:

| Descriptor Group | Dim | Representative Physical Quantities |
|---|---:|---|
| Universal alloy parameters | 5 | Atomic-size mismatch ($\delta_r$), ideal configurational entropy, VEC, electronegativity spread, active element count |
| Morinaga $d$-electron parameters | 5 | Fe/Ni-host $d$-orbital energy level ($M_d$) and bond-order ($B_o$) statistics |
| Miedema mixing enthalpy | 6 | $\Delta H_{\text{mix}}$, $\|\Delta H_{\text{mix}}\|$, pairwise enthalpy std, concentration-weighted extreme pairs, solid-solution $\Omega$ |
| Elastic & lattice mismatch | 10 | Voigt & Reuss shear moduli ($G$), Voigt bulk modulus ($K$), Pugh ratio ($K/G$), Labusch mismatch, melting-point mixing stats |
| Phase stability & element groups | 21 | Schaeffler $\text{Cr}_{\text{eq}}/\text{Ni}_{\text{eq}}$, Andrews $M_s/A_{e1}/A_{e3}$ estimates, carbide-former stoichiometry, interstitial & $d$-block groups |
| Precipitation & host distortion | 16 | Stoichiometry-limited $\text{Ni}_3\text{Ti}/\text{Ni}_3\text{Al}/\text{NiAl}/M_2C/MC/\text{Fe}_2\text{Mo}$ proxies, IIW carbon equivalent, Schramm SFE, host-relative $c^{2/3}$ distortion |

All 91 binary pairs occurring in `matbench_steels` are parameterized directly from [Takeuchi & Inoue (2005), Tables 1–3](https://doi.org/10.2320/matertrans.46.2817). Phase and precipitation indices serve as structured compositional proxies; actual microstructures and strength also depend on heat treatment, grain size, and thermomechanical processing.

### 2. Amorphous / BMG Physics Plugin (`simphys/domains/amorphous.py` · 117 Descriptors)

Designed for multi-component metallic glass systems across 55+ elements with **zero missing values** and backed by the full 75-element (2,628-pair) Takeuchi–Inoue (2005) binary mixing enthalpy table ([`_miedema_ti2005.py`](simphys/domains/_miedema_ti2005.py)):

| Descriptor Group | Dim | Representative Physical Quantities |
|---|---:|---|
| Inoue rules, Miedema & Egami criteria | 20 | $\Delta S_{\text{mix}}/R$, HHI concentration index, $\delta_r$, $r_{\max}/r_{\min}$, $\delta_V$, Egami–Waseda $\lambda_0$ & $\lambda_V$, $\Delta H_{\text{mix}}$, pairwise $\Delta H$ extrema/spread, negative-pair weight, $\ln(1+\Omega)$, table coverage |
| Ordered ternary physical tensor | 39 | Top-1/2/3 slot profiles (`frac`, $Z$, Mendeleev no., $r$, $\chi$, $T_m$, $V_m$, VEC, $n_d$, $n_p$) plus ordered pairwise $\Delta H_{ij}$, Miracle radius ratios $R^*$, and $\|\Delta \chi_{ij}\|$ |
| Zero-missing elemental distributions | 40 | Composition-weighted mean, std, min, max, and range over 8 zero-NaN atomic properties (`mendeleev`, `radius`, `eneg`, `tm_k`, `vm`, `row`, `group`, `mass`) |
| Valence shells & deep-eutectic families | 18 | Period-aware $s/p/d/f$ occupancy, unfilled orbital holes, $d$-electron share, $T_{m,\min}/\bar T_m$, metalloid / ETM-RE / LTM / simple-metal fractions & $\text{TM}_{80}\text{M}_{20}$ eutectic proximity |

### 3. Domain-Agnostic ICL Engine (`simphys/core/icl_engine.py`)

- **`SimPhysRegressor`**: Conditional median estimation (`output_type="median"`) averaged equally over raw $y$ and $\log(1 + y)$ target scales for non-negative properties (automatically falling back to the raw scale when negative targets are present).
- **`SimPhysClassifier`**: Fits fresh `TabICLClassifier` instances per fold and outputs finite continuous positive-class probabilities in `[0, 1]`.

---

## Reproduction

After installing SimPhys and `matminer` in Quickstart, add `matbench` and `pytest` (`--no-deps` preserves the modern `scikit-learn`/`numpy`/`torch` environment required by TabICLv2):

```bash
python -m pip install --no-deps matbench==0.6
python -m pip install pytest

# 1. Reproduce MatBench steels (add --run-ablation for full 2x2 controls)
python benchmarks/matbench_steels/run_simphys.py --device cuda --n-estimators 32 --output-type median --out-dir runs/steels --report-path runs/steels/report.json

# 2. Reproduce MatBench glass (add --run-ablation for fractions-only control)
python benchmarks/matbench_glass/run_simphys.py --device cuda --n-estimators 32 --out-dir runs/glass --report-path runs/glass/report.json
```

- **CPU execution**: Change `--device cuda` to `--device cpu`.
- **Run unit tests**: Execute `python -m pytest -v` (10 tests covering both metallurgical and amorphous descriptors, Takeuchi–Inoue parameter entries, period-aware valence shells, train-only vocabulary locking, ablation modes, upstream probability scoring, and gzip round-trip integrity).

*Verified environment: Python 3.11 · PyTorch 2.6 · TabICL 2.2.1 · pymatgen 2026.10 · MatBench 0.6.*

---

## References & License

SimPhys source code is released under the [MIT License](LICENSE). Third-party libraries, pre-trained weights, and benchmark datasets remain subject to their respective licenses.

- [TabICLv2](https://arxiv.org/abs/2602.11139) · Qu et al., 2026. Hierarchical Tabular Transformer and in-context learning (BSD-3-Clause).
- [MatBench](https://doi.org/10.1038/s41524-020-00406-3) · Dunn et al., 2020. Materials property prediction benchmark suite.
- [Miedema Binary Mixing Enthalpies](https://doi.org/10.2320/matertrans.46.2817) · Takeuchi & Inoue, 2005. Tables 1–3.
- [Stabilization of Metallic Supercooled Liquid and Bulk Amorphous Alloys](https://doi.org/10.1016/S1359-6454(99)00300-6) · Inoue, 2000. *Acta Materialia*.
- [Atomic Size Effect on the Formability of Metallic Glasses](https://doi.org/10.1016/0022-3093(84)90210-2) · Egami & Waseda, 1984. *J. Non-Cryst. Solids*.
- [A Structural Model for Metallic Glasses](https://doi.org/10.1038/nmat1219) · Miracle, 2004. *Nature Materials*.

```bibtex
@misc{simoje2026simphys,
  author       = {Simoje},
  title        = {SimPhys: Physics-Informed In-Context Learning Model for Small-Sample Materials Science},
  year         = {2026},
  howpublished = {\url{https://github.com/simoje/SimPhys}}
}
```
