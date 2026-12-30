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
</p>

**Integrating multi-material physical representations with a pre-trained Tabular Transformer for tuning-free, high-accuracy property prediction from scarce experimental data.**

High-quality experimental data in materials research are scarce, making it difficult for purely data-driven models to capture nonlinear multi-element couplings from a few hundred measurements. **SimPhys** decouples **structured domain-physics representations** from **pre-trained in-context learning (ICL)**: it encodes metallurgical thermodynamics, electronic structure, and elastic-mismatch priors into 63 analytical descriptors and feeds them to the open-source hierarchical Tabular Transformer [TabICLv2](https://github.com/soda-inria/tabicl) (BSD-3-Clause). Historical experiments act directly as context for single-pass batch inference on candidate formulations—**without gradient fine-tuning or task-specific retraining**.

> **Official MatBench `matbench_steels` 5-Fold Evaluation**
>
> **74.34 MPa** 5-fold mean MAE (**~1.05 MPa** lower than the [published task leaderboard](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_steels/) top entry) · **~75 s** full 5-fold runtime · **1× NVIDIA RTX 4060 (8 GB)**

---

## Key Features

- **Gradient-Free In-Context Inference (Gradient-Free ICL)**: Feeds small experimental datasets directly as context to TabICLv2 for single-pass batch prediction, avoiding neural-network overfitting and heavy training overhead in low-data regimes.
- **Physics-Informed Compositional Priors**: Ships with 63 analytical descriptors verified against classical physical-metallurgy literature, explicitly encoding electronic structure, binary mixing enthalpy, elastic lattice mismatch, and precipitation stoichiometry.
- **Dual-Scale Conditional Median Estimation**: Combines conditional median inference across raw and `log1p`-transformed scales for non-negative properties, aligning individual estimators with $L_1$ (MAE) loss while avoiding the Jensen's inequality bias of mean estimation under inverse log transforms.
- **Domain-Agnostic Decoupled Engine**: `SimPhysRegressor` is fully decoupled from domain featurizers—currently featuring a multi-alloy metallurgical plugin while accepting arbitrary custom numerical descriptors for other material classes.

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

The model captures the pronounced Ti-driven precipitation strengthening trend (**+142 MPa**). To run on your own experimental records, replace `data["composition"]` with your list of chemical formulas (atomic ratios; convert wt.% to at.% first) and `data["yield strength"]` with aligned target measurements.

---

## Benchmarks

In [MatBench v0.1](https://matbench.materialsproject.org/), `matbench_steels` evaluates yield-strength prediction across 312 steels from nominal chemical composition alone. Following the exact official 5-fold splits, each sample is predicted once out-of-fold and fold MAEs are averaged equally. Across all 312 alloys, **244 samples (78.2%) achieve an absolute error within 100 MPa**.

![Out-of-fold predicted vs. measured yield strength across 312 steels and cumulative error distribution (244 / 312 within 100 MPa).](docs/assets/steels-en.png)

### Benchmark Comparison

Entries are ranked by 5-fold mean MAE (MPa, lower is better). Reference results are taken from the official [MatBench `matbench_steels` leaderboard](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_steels/).

| Algorithm | Mean MAE ↓ | Fold MAE Std ↓ | Mean RMSE ↓ | Peak Max Error ↓ |
|---|---:|---:|---:|---:|
| **SimPhys** | **74.34** | 10.42 | 110.01 | 611.05 |
| TabPFN-MatSelect-HYD | 75.38 | 10.68 | 110.80 | 711.19 |
| Atomic-AffQRF | 75.54 | 8.14 | 107.48 | 423.55 |
| TPOT-Mat | 79.95 | 13.59 | 115.37 | 522.62 |
| MODNet (v0.1.12) | 87.76 | 12.22 | 144.77 | 1121.05 |

> On the primary ranking metric (5-fold mean MAE), SimPhys improves upon the published leaderboard top entry by **~1.05 MPa**, while exhibiting complementary trade-offs on outlier-dominated variance and peak error relative to specialized tree/kernel methods (such as Atomic-AffQRF).
>
> Full benchmark artifacts: [Evaluation script](benchmarks/matbench_steels/run_simphys.py) · [Summary report](benchmarks/matbench_steels/report.json) · [Out-of-fold predictions](benchmarks/matbench_steels/results.json.gz)

### Ablation Study: Isolating Physics Priors and Conditional Median Inference

Holding official folds, pre-trained weights, random seeds, dual-scale averaging, and fresh per-fold initialization constant, we perform a matched 2×2 ablation (5-fold mean MAE, MPa):

| Feature Input Configuration | Conditional Mean | Conditional Median |
|---|---:|---:|
| Atomic + weight elemental fractions | 76.27 | 75.44 |
| Atomic + weight fractions + **63 physical descriptors** | 75.99 | **74.34** |

- **Physics prior gain**: Under conditional median inference, adding the 63 analytical descriptors lowers 5-fold mean MAE by **1.11 MPa** (`75.44 → 74.34 MPa`).
- **Estimator criterion gain**: With full features, switching from conditional mean to conditional median lowers 5-fold mean MAE by **1.66 MPa** (`75.99 → 74.34 MPa`).
- *Note: Marginal differences are computed from full-precision metrics in [report.json](benchmarks/matbench_steels/report.json).*

### Per-Fold Breakdown & Evaluation Protocol

| Fold | Test Samples | MAE (MPa) | RMSE (MPa) | Max Error (MPa) |
|---:|---:|---:|---:|---:|
| 0 | 63 | 88.18 | 125.91 | 419.94 |
| 1 | 63 | 60.92 | 84.36 | 399.13 |
| 2 | 62 | 65.29 | 91.01 | 422.05 |
| 3 | 62 | 83.76 | 125.29 | 611.05 |
| 4 | 62 | 73.53 | 123.49 | 560.37 |

- **Fold isolation protocol**: Fresh featurizer and regressor instances are initialized per fold; element vocabularies and zero-variance filters are fitted exclusively on training folds, and only test inputs (`include_target=False`) are exposed prior to recording predictions. All metrics can be independently verified from [results.json.gz](benchmarks/matbench_steels/results.json.gz).
- **Deterministic settings**: 32 estimators per target scale (`random_state = 42 + fold` for raw scale, `142 + fold` for `log1p` scale).
- **Runtime**: ~75 seconds (~1.2 min) for all 5 folds on 1× NVIDIA RTX 4060 (8 GB VRAM) after dataset loading, excluding one-time weight downloads and ablation controls.
- **Ongoing validation**: Out-of-benchmark generalization across independent external datasets and additional material families is an ongoing direction.

---

## Architecture & Methodology

SimPhys follows a two-stage decoupled pipeline separating structured physical knowledge from the universal Tabular Transformer backbone:

> **Nominal Composition** &nbsp;──▶&nbsp; **Physics Prior Layer** (63 analytical descriptors + elemental fractions) &nbsp;──▶&nbsp; **Dual-Scale TabICLv2 Engine** &nbsp;──▶&nbsp; **Conditional Median Prediction**

### 1. Physics Prior Layer

In the Quickstart example above, raising Ti from 1 at.% to 2 at.% shifts the computed Miedema mixing enthalpy from **−2.42** to **−3.21 kJ/mol** while increasing the stoichiometric Ni₃Ti precipitation proxy—supplying explicit electronic, thermodynamic, and elastic coupling signals alongside elemental fractions.

The [multi-alloy metallurgy plugin](simphys/domains/metallurgy.py) deterministically maps each formula into six groups of physical descriptors (63 total) concatenated with atomic and weight elemental fractions. On `matbench_steels`, 14 elements enter each training-fold vocabulary, yielding **91 input features**:

| Descriptor Group | Dim | Representative Physical Quantities |
|---|---:|---|
| Universal alloy parameters | 5 | Atomic-size mismatch ($\delta_r$), ideal configurational entropy, VEC, electronegativity spread, active element count |
| Morinaga $d$-electron parameters | 5 | Fe/Ni-host $d$-orbital energy level ($M_d$) and bond-order ($B_o$) statistics |
| Miedema mixing enthalpy | 6 | $\Delta H_{\text{mix}}$, $\|\Delta H_{\text{mix}}\|$, pairwise enthalpy std, concentration-weighted extreme pairs, solid-solution $\Omega$ |
| Elastic & lattice mismatch | 10 | Voigt & Reuss shear moduli ($G$), Voigt bulk modulus ($K$), Pugh ratio ($K/G$), Labusch mismatch, melting-point mixing stats |
| Phase stability & element groups | 21 | Schaeffler $\text{Cr}_{\text{eq}}/\text{Ni}_{\text{eq}}$, Andrews $M_s/A_{e1}/A_{e3}$ estimates, carbide-former stoichiometry, interstitial & $d$-block groups |
| Precipitation & host distortion | 16 | Stoichiometry-limited $\text{Ni}_3\text{Ti}/\text{Ni}_3\text{Al}/\text{NiAl}/M_2C/MC/\text{Fe}_2\text{Mo}$ proxies, IIW carbon equivalent, Schramm SFE, host-relative $c^{2/3}$ distortion |

All 91 binary pairs occurring in `matbench_steels` are parameterized directly from [Takeuchi & Inoue (2005), Tables 1–3](https://doi.org/10.2320/matertrans.46.2817). Phase and precipitation indices serve as structured compositional proxies; actual microstructures and strength also depend on heat treatment, grain size, and thermomechanical processing.

### 2. Domain-Agnostic ICL Engine

The [inference engine](simphys/core/icl_engine.py) supplies experimental compositions and targets as context to pre-trained TabICLv2 regressors. Conditional median estimation (`output_type="median"`) aligns individual predictors with $L_1$ (MAE) evaluation; for non-negative targets, predictions are obtained on raw $y$ and $\log(1 + y)$ scales (inverted via $\exp(\cdot) - 1$) and averaged equally.

When targets contain negative values, the engine automatically operates on the raw scale. Extending to non-metallic or other scientific domains requires only passing custom numerical descriptor tables directly to `SimPhysRegressor`.

---

## Reproduction

After installing SimPhys and `matminer` in Quickstart, add `matbench` and `pytest` (`--no-deps` preserves the modern `scikit-learn`/`numpy`/`torch` environment required by TabICLv2):

```bash
python -m pip install --no-deps matbench==0.6
python -m pip install pytest
python benchmarks/matbench_steels/run_simphys.py --device cuda --n-estimators 32 --output-type median --out-dir runs/steels --report-path runs/steels/report.json
```

- **Reproduce full 2×2 ablation**: Append `--run-ablation` to save all four control settings into `runs/steels/report.json` alongside genuine gzip-compressed `runs/steels/results.json.gz`.
- **CPU execution**: Change `--device cuda` to `--device cpu`.
- **Run unit tests**: Execute `python -m pytest -q` to verify descriptor invariants, Takeuchi–Inoue parameter entries, train-only vocabulary locking, ablation mode, and gzip round-trip integrity.

*Verified environment: Python 3.11 · PyTorch 2.6 · TabICL 2.2.1 · pymatgen 2026.10 · MatBench 0.6.*

---

## References & License

SimPhys source code is released under the [MIT License](LICENSE). Third-party libraries, pre-trained weights, and benchmark datasets remain subject to their respective licenses.

- [TabICLv2](https://arxiv.org/abs/2602.11139) · Qu et al., 2026. Hierarchical Tabular Transformer and in-context learning (BSD-3-Clause).
- [MatBench](https://doi.org/10.1038/s41524-020-00406-3) · Dunn et al., 2020. Materials property prediction benchmark suite.
- [Miedema Binary Mixing Enthalpies](https://doi.org/10.2320/matertrans.46.2817) · Takeuchi & Inoue, 2005. Tables 1–3.

```bibtex
@misc{simoje2026simphys,
  author       = {Simoje},
  title        = {SimPhys: Physics-Informed In-Context Learning Model for Small-Sample Materials Science},
  year         = {2026},
  howpublished = {\url{https://github.com/simoje/SimPhys}}
}
```
