"""Unit tests for SimPhys amorphous/BMG physics featurizer and Takeuchi-Inoue table."""

from __future__ import annotations

import numpy as np
from pymatgen.core import Composition

from simphys.domains._miedema_ti2005 import get_mixing_enthalpy
from simphys.domains.amorphous import (
    AMORPHOUS_FEATURE_NAMES,
    AmorphousFeaturizer,
    _element_props,
    compute_amorphous_descriptors,
)


def test_amorphous_descriptor_shapes_and_physics_sanity() -> None:
    bmg = Composition("Zr0.60 Cu0.30 Al0.10")
    pure = Composition("Zr")
    oxide_edge = Composition("Fe0.70 B0.20 O0.10")

    v_bmg = compute_amorphous_descriptors(bmg)
    v_pure = compute_amorphous_descriptors(pure)
    v_ox = compute_amorphous_descriptors(oxide_edge)

    assert len(AMORPHOUS_FEATURE_NAMES) == 117
    for vec in (v_bmg, v_pure, v_ox):
        assert vec.shape == (117,)
        assert np.all(np.isfinite(vec))

    idx_dh = AMORPHOUS_FEATURE_NAMES.index("am_dh_mix_kj")
    idx_lam = AMORPHOUS_FEATURE_NAMES.index("am_egami_lambda0")
    idx_cov = AMORPHOUS_FEATURE_NAMES.index("am_miedema_cov")
    idx_p12_dh = AMORPHOUS_FEATURE_NAMES.index("am_p12_dh_kj")

    # Iconic Zr60Cu30Al10 BMG exhibits strong negative mixing enthalpy and positive Egami lambda0
    assert v_bmg[idx_dh] < -15.0
    assert v_bmg[idx_lam] > 0.08
    assert v_bmg[idx_cov] == 1.0
    assert v_bmg[idx_p12_dh] == -23.0  # Zr-Cu pair

    # Pure element has zero mixing enthalpy and zero topological mismatch
    assert v_pure[idx_dh] == 0.0
    assert v_pure[idx_lam] == 0.0

    # Rare oxygen-containing formula reports partial Miedema coverage without NaN
    assert 0.0 < v_ox[idx_cov] < 1.0


def test_takeuchi_inoue_2005_bmg_pairs() -> None:
    expected = {
        ("Zr", "Cu"): -23.0,
        ("Zr", "Al"): -44.0,
        ("Fe", "B"): -26.0,
        ("La", "Al"): -38.0,
        ("La", "Ni"): -27.0,
        ("Pd", "P"): -36.5,
        ("Ni", "Nb"): -30.0,
        ("Zr", "Be"): -43.0,
    }
    for (a, b), val in expected.items():
        assert get_mixing_enthalpy(a, b) == val
        assert get_mixing_enthalpy(b, a) == val


def test_palladium_and_rare_earth_valence_shells() -> None:
    pd_p = _element_props("Pd")
    assert pd_p["ns"] == 0.0
    assert pd_p["np"] == 0.0
    assert pd_p["nd"] == 10.0
    assert pd_p["vec_spd"] == 10.0

    gd_p = _element_props("Gd")
    assert gd_p["ns"] == 2.0
    assert gd_p["nd"] == 1.0
    assert gd_p["nf"] == 7.0
    assert gd_p["vec_spd"] == 3.0


def test_train_only_vocabulary_and_ablation_mode() -> None:
    train_formulas = [
        "Zr0.60 Cu0.30 Al0.10",
        "Zr0.55 Cu0.35 Al0.10",
        "Fe0.80 B0.15 Si0.05",
        "Fe0.75 B0.15 Si0.10",
    ]
    test_formulas = ["La0.55 Al0.25 Ni0.20"]

    feat_full = AmorphousFeaturizer(include_wt=True, include_descriptors=True)
    X_tr = feat_full.fit_transform(train_formulas)
    X_te = feat_full.transform(test_formulas)

    assert list(X_tr.columns) == list(X_te.columns)
    assert not any(c.endswith("_La") for c in X_tr.columns)
    assert np.all(np.isfinite(X_te.to_numpy()))

    feat_only = AmorphousFeaturizer(include_wt=True, include_descriptors=False)
    X_only = feat_only.fit_transform(train_formulas)
    assert all(c.startswith(("el_at_", "el_wt_")) for c in X_only.columns)
    assert X_tr.shape[1] > X_only.shape[1]


def test_glass_upstream_scoring_and_gzip_helper(tmp_path) -> None:
    import gzip
    import importlib.util
    import json
    from pathlib import Path

    script_path = Path(__file__).resolve().parents[1] / "benchmarks" / "matbench_glass" / "run_simphys.py"
    spec = importlib.util.spec_from_file_location("run_simphys_glass_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    y_true = np.array([True, True, False, False])
    probs = np.array([0.92, 0.45, 0.40, 0.10])
    sc = mod.compute_upstream_clf_scores(y_true, probs)
    # Continuous probabilities give perfect ranking (rocauc=1.0), while p>0.5 yields 3/4 correct
    assert sc["rocauc"] == 1.0
    assert sc["balanced_accuracy"] == 0.75

    plain = tmp_path / "glass_sample.json.gz"
    payload = {"ok": True, "rocauc": 0.9625}
    plain.write_text(json.dumps(payload), encoding="utf-8")
    mod.ensure_gzip_json(plain)
    raw = plain.read_bytes()
    assert raw.startswith(b"\x1f\x8b")
    assert json.loads(gzip.decompress(raw).decode("utf-8")) == payload
