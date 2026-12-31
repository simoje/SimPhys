"""Unit tests for SimPhys inorganic electronic featurizer and hurdle L1 Bayes median."""

from __future__ import annotations

import numpy as np
from pymatgen.core import Composition

from simphys.core import SimPhysHurdleRegressor
from simphys.domains.electronic import (
    ELECTRONIC_FEATURE_NAMES,
    InorganicElectronicFeaturizer,
    compute_electronic_descriptors,
)


def test_electronic_descriptor_shapes_and_physics_contrast() -> None:
    insulator = Composition("NaCl")
    semiconductor = Composition("GaAs")
    metal = Composition("FeNi")
    noble_edge = Composition("XeF2")

    assert len(ELECTRONIC_FEATURE_NAMES) == 157
    vecs = [compute_electronic_descriptors(c) for c in (insulator, semiconductor, metal, noble_edge)]
    for v in vecs:
        assert v.shape == (157,)
        assert np.all(np.isfinite(v))

    v_nacl, v_gaas, v_feni, _ = vecs
    idx_bal = ELECTRONIC_FEATURE_NAMES.index("el_bal_common")
    idx_ion = ELECTRONIC_FEATURE_NAMES.index("el_pauling_ionicity_max")
    idx_vec4 = ELECTRONIC_FEATURE_NAMES.index("el_dist_vec_sp_4")

    # NaCl & GaAs are charge-balanced; intermetallic FeNi is unbalanced
    assert v_nacl[idx_bal] == 1.0
    assert v_gaas[idx_bal] == 1.0
    assert v_feni[idx_bal] == 0.0
    # Pauling ionicity strictly ordered: NaCl (~0.71) > GaAs (~0.034) > FeNi (~0.002)
    assert v_nacl[idx_ion] > v_gaas[idx_ion] > v_feni[idx_ion]
    # Classic III-V semiconductor GaAs has average sp VEC = 4.0
    assert abs(v_gaas[idx_vec4]) < 1e-6


def test_heusler_bloch_wilson_and_nist_orbitals_physics() -> None:
    hh = compute_electronic_descriptors(Composition("NbSnIr"))  # 18e Half-Heusler
    fh = compute_electronic_descriptors(Composition("TiFe2Si"))  # 24e Full-Heusler
    odd_metal = compute_electronic_descriptors(Composition("Na"))  # 1 valence electron (odd)
    oxide = compute_electronic_descriptors(Composition("SrTiO3"))  # 24e insulating perovskite
    noble = compute_electronic_descriptors(Composition("Xe"))  # closed-shell edge case

    for vec in (hh, fh, odd_metal, oxide, noble):
        assert vec.shape == (157,)
        assert np.all(np.isfinite(vec))

    idx_hh = ELECTRONIC_FEATURE_NAMES.index("el_is_half_heusler_18e")
    idx_fh = ELECTRONIC_FEATURE_NAMES.index("el_is_full_heusler_24e")
    idx_vec_par = ELECTRONIC_FEATURE_NAMES.index("el_bloch_wilson_vec_parity")
    idx_sign = ELECTRONIC_FEATURE_NAMES.index("el_oxi_best_sign_align")
    idx_ao_gap = ELECTRONIC_FEATURE_NAMES.index("el_ao_gap")
    idx_ao_metal = ELECTRONIC_FEATURE_NAMES.index("el_ao_is_metal")

    assert hh[idx_hh] == 1.0 and fh[idx_hh] == 0.0
    assert fh[idx_fh] == 1.0 and hh[idx_fh] == 0.0
    # Bloch-Wilson parity: odd-electron Na has parity=1.0; even-electron SrTiO3 has parity=0.0
    assert odd_metal[idx_vec_par] == 1.0
    assert oxide[idx_vec_par] == 0.0
    # SrTiO3 satisfies electronegativity-aligned oxidation states and has positive NIST AO gap
    assert oxide[idx_sign] == 1.0
    assert oxide[idx_ao_gap] > 0.1 and oxide[idx_ao_metal] == 0.0
    assert odd_metal[idx_ao_metal] == 1.0


def test_electronic_train_only_vocabulary_and_ablation_mode() -> None:
    train_formulas = ["NaCl", "GaAs", "ZnO", "BaTiO3"]
    test_formulas = ["CuInSe2"]

    feat_full = InorganicElectronicFeaturizer(include_wt=True, include_descriptors=True)
    X_tr = feat_full.fit_transform(train_formulas)
    X_te = feat_full.transform(test_formulas)
    assert list(X_tr.columns) == list(X_te.columns)
    assert not any(c.endswith("_Se") for c in X_tr.columns)
    assert np.all(np.isfinite(X_te.to_numpy()))

    feat_only = InorganicElectronicFeaturizer(include_wt=True, include_descriptors=False)
    X_only = feat_only.fit_transform(train_formulas)
    assert all(c.startswith(("el_at_", "el_wt_")) for c in X_only.columns)
    assert X_tr.shape[1] > X_only.shape[1]


def test_hurdle_exact_l1_bayes_median_interpolation() -> None:
    alphas = np.linspace(0.01, 0.50, 50)
    # Positive branch uniform on [1, 3]: Q(alpha) = 1 + 2 * alpha
    q_grid = np.tile(1.0 + 2.0 * alphas, (4, 1))
    p_pos = np.array([0.20, 0.50, 0.75, 1.00])

    preds = SimPhysHurdleRegressor._interp_conditional_quantile(p_pos, q_grid, alphas)
    assert preds[0] == 0.0
    assert preds[1] == 0.0
    # p=0.75 -> alpha* = (0.75 - 0.5)/0.75 = 1/3 -> Q(1/3) = 1 + 2/3 = 1.6667
    assert np.isclose(preds[2], 1.0 + 2.0 / 3.0, atol=1e-4)
    # p=1.00 -> alpha* = 0.5 -> Q(0.5) = 2.0
    assert np.isclose(preds[3], 2.0, atol=1e-4)


def test_expt_electronic_eval_scripts_scoring_and_gzip(tmp_path) -> None:
    import gzip
    import importlib.util
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    for rel in (
        "benchmarks/matbench_expt_is_metal/run_simphys.py",
        "benchmarks/matbench_expt_gap/run_simphys.py",
    ):
        script_path = root / rel
        spec = importlib.util.spec_from_file_location(f"mod_{script_path.parent.name}", script_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        plain = tmp_path / f"{script_path.parent.name}.json.gz"
        payload = {"ok": True, "task": script_path.parent.name}
        plain.write_text(json.dumps(payload), encoding="utf-8")
        mod.ensure_gzip_json(plain)
        raw = plain.read_bytes()
        assert raw.startswith(b"\x1f\x8b")
        assert json.loads(gzip.decompress(raw).decode("utf-8")) == payload
        if hasattr(mod, "compute_upstream_clf_scores"):
            sc = mod.compute_upstream_clf_scores(np.array([True, False, True, False]), np.array([0.9, 0.2, 0.6, 0.4]))
            assert sc["rocauc"] == 1.0 and sc["balanced_accuracy"] == 1.0
