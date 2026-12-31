"""Unit tests for SimPhys metallurgical featurizer and gzip archive verification."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
from pymatgen.core import Composition

from simphys.domains.metallurgy import (
    CORE_PHYSICS_NAMES,
    METALLURGY_FEATURE_NAMES,
    _MIEDEMA_SYM,
    MetallurgyFeaturizer,
    compute_core_physics,
    compute_metallurgy_descriptors,
)


def test_core_and_metallurgy_descriptor_shapes_and_finiteness() -> None:
    comp = Composition("Fe0.70 Ni0.18 Co0.08 Mo0.03 Ti0.01")
    core = compute_core_physics(comp)
    met = compute_metallurgy_descriptors(comp)

    assert core.shape == (len(CORE_PHYSICS_NAMES),)
    assert met.shape == (len(METALLURGY_FEATURE_NAMES),)
    assert len(CORE_PHYSICS_NAMES) + len(METALLURGY_FEATURE_NAMES) == 63
    assert np.all(np.isfinite(core))
    assert np.all(np.isfinite(met))
    idx_dh = METALLURGY_FEATURE_NAMES.index("met_dh_mix_kj")
    idx_ni3ti = METALLURGY_FEATURE_NAMES.index("met_stoich_Ni3Ti")
    assert met[idx_dh] < 0.0
    assert met[idx_ni3ti] > 0.0


def test_verified_takeuchi_inoue_2005_steel_pairs() -> None:
    expected = {
        ("Mn", "Nb"): -4.0,
        ("C", "Si"): -39.0,
        ("N", "Si"): -81.0,
        ("C", "N"): -2.0,
        ("Mn", "W"): 6.0,
        ("Al", "N"): -92.0,
        ("Co", "N"): -75.0,
        ("Mn", "N"): -119.0,
    }
    for (a, b), val in expected.items():
        assert _MIEDEMA_SYM[(a, b)] == val
        assert _MIEDEMA_SYM[(b, a)] == val


def test_element_vocabulary_fitted_on_train_only() -> None:
    train_formulas = [
        "Fe0.95 Cr0.04 C0.01",
        "Fe0.92 Cr0.05 Mo0.02 C0.01",
        "Fe0.90 Cr0.06 Mo0.03 C0.01",
    ]
    test_formulas = ["Fe0.88 Cr0.05 W0.06 C0.01"]

    feat = MetallurgyFeaturizer(include_wt=True, include_sqrt=False, include_descriptors=True)
    X_tr = feat.fit_transform(train_formulas)
    X_te = feat.transform(test_formulas)
    assert list(X_tr.columns) == list(X_te.columns)
    assert not any(col.endswith("_W") for col in X_tr.columns)
    assert len(X_te) == 1


def test_fractions_only_ablation_mode() -> None:
    formulas = [
        "Fe0.72 Ni0.18 Co0.07 Mo0.03",
        "Fe0.70 Ni0.19 Co0.08 Mo0.02 Ti0.01",
        "Fe0.75 Cr0.15 Ni0.08 Mo0.02",
        "Fe0.80 Cr0.12 Ni0.06 Mo0.01 Ti0.01",
    ]
    feat_only = MetallurgyFeaturizer(include_wt=True, include_sqrt=False, include_descriptors=False)
    feat_full = MetallurgyFeaturizer(include_wt=True, include_sqrt=False, include_descriptors=True)
    X_only = feat_only.fit_transform(formulas)
    X_full = feat_full.fit_transform(formulas)
    assert all(c.startswith(("el_at_", "el_wt_")) for c in X_only.columns)
    assert X_full.shape[1] > X_only.shape[1]


def test_gzip_archive_helper(tmp_path: Path) -> None:
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "benchmarks" / "matbench_steels" / "run_simphys.py"
    spec = importlib.util.spec_from_file_location("run_simphys_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    plain = tmp_path / "sample.json.gz"
    payload = {"ok": True, "score": 74.4}
    plain.write_text(json.dumps(payload), encoding="utf-8")
    mod.ensure_gzip_json(plain)

    raw = plain.read_bytes()
    assert raw.startswith(b"\x1f\x8b")
    assert json.loads(gzip.decompress(raw).decode("utf-8")) == payload


def test_steels_ablation_2x2_respects_primary_output_type() -> None:
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "benchmarks" / "matbench_steels" / "run_simphys.py"
    spec = importlib.util.spec_from_file_location("run_simphys_steels_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    for primary_out in ("median", "mean"):
        calls = []

        def fake_eval(task, *, device, n_estimators, output_type, include_descriptors, record_to_task):
            assert record_to_task is False
            calls.append((include_descriptors, output_type))
            return {
                "include_descriptors": include_descriptors,
                "output_type": output_type,
                "source": "recomputed",
            }

        primary = {
            "include_descriptors": True,
            "output_type": primary_out,
            "source": "primary",
        }
        ablation = mod._run_ablation_2x2(
            task=None,
            primary=primary,
            primary_output_type=primary_out,
            device="cpu",
            n_estimators=4,
            eval_fn=fake_eval,
        )

        expected = {
            "full_median": (True, "median"),
            "full_mean": (True, "mean"),
            "fractions_median": (False, "median"),
            "fractions_mean": (False, "mean"),
        }
        assert set(ablation.keys()) == set(expected.keys())
        for key, (exp_desc, exp_out) in expected.items():
            assert ablation[key]["include_descriptors"] is exp_desc
            assert ablation[key]["output_type"] == exp_out

        reused_key = f"full_{primary_out}"
        other_key = "full_mean" if primary_out == "median" else "full_median"
        assert ablation[reused_key]["source"] == "primary"
        assert ablation[other_key]["source"] == "recomputed"
        assert len(calls) == 3
