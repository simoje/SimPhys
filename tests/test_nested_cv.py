"""Unit tests for per-fold independent nested-CV selection protocol and candidate feature sets."""

from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path

import numpy as np

from simphys.domains.amorphous import AmorphousFeaturizer
from simphys.domains.electronic import InorganicElectronicFeaturizer

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(f"nested_{path.parent.name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_featurizer_candidate_modes() -> None:
    formulas = ["Zr55Cu30Al10Ni5", "Fe80B20", "Cu50Zr50", "Pd40Ni40P20"]
    f_phys = AmorphousFeaturizer(include_fractions=False, include_descriptors=True, drop_zero_var=False)
    X_phys = f_phys.fit_transform(formulas)
    assert X_phys.shape == (4, 117)
    assert not any(c.startswith(("el_at_", "el_wt_")) for c in X_phys.columns)

    f_at = AmorphousFeaturizer(include_fractions=True, include_wt=False, drop_zero_var=False)
    X_at = f_at.fit_transform(formulas)
    assert any(c.startswith("el_at_") for c in X_at.columns)
    assert not any(c.startswith("el_wt_") for c in X_at.columns)

    inorg = ["NaCl", "GaAs", "NbSnIr", "TiFe2Si"]
    e_phys = InorganicElectronicFeaturizer(include_fractions=False, include_descriptors=True, drop_zero_var=False)
    e_at = InorganicElectronicFeaturizer(include_fractions=True, include_wt=False, drop_zero_var=False)
    e_atwt = InorganicElectronicFeaturizer(include_fractions=True, include_wt=True, drop_zero_var=False)
    X_phys = e_phys.fit_transform(inorg)
    X_at = e_at.fit_transform(inorg)
    X_atwt = e_atwt.fit_transform(inorg)
    assert X_phys.shape == (4, 157)
    assert not any(c.startswith(("el_at_", "el_wt_")) for c in X_phys.columns)
    assert any(c.startswith("el_at_") for c in X_at.columns)
    assert not any(c.startswith("el_wt_") for c in X_at.columns)
    assert any(c.startswith("el_wt_") for c in X_atwt.columns)


def test_nested_cv_tie_breaking_and_train_only_signature() -> None:
    glass_mod = _load_script("benchmarks/matbench_glass/run_simphys.py")
    metal_mod = _load_script("benchmarks/matbench_expt_is_metal/run_simphys.py")
    gap_mod = _load_script("benchmarks/matbench_expt_gap/run_simphys.py")

    # Tie-breaking prefers simpler candidate within tie_tol=1e-4
    chosen, reason = glass_mod.pick_best_candidate_higher(
        {"G117_phys_only": 0.95000, "G117_at": 0.95005, "G117_atwt": 0.95008},
        ["G117_phys_only", "G117_at", "G117_atwt"],
        tie_tol=1e-4,
    )
    assert chosen == "G117_phys_only" and "simpler" in reason

    chosen_clear, _ = metal_mod.pick_best_candidate_higher(
        {"E157_at": 0.9841, "E157_atwt": 0.9838},
        ["E157_at", "E157_atwt"],
        tie_tol=1e-4,
    )
    assert chosen_clear == "E157_at"

    chosen_gap, _ = gap_mod.pick_best_candidate_lower(
        {"E157_direct": 0.2694, "E157_hurdle": 0.2620},
        ["E157_direct", "E157_hurdle"],
        tie_tol=1e-4,
    )
    assert chosen_gap == "E157_hurdle"

    # Candidate lists contain only the final v1.0.0 157-dim electronic configs
    assert [c["name"] for c in metal_mod.CANDIDATES] == ["E157_at", "E157_atwt"]
    assert [c["name"] for c in gap_mod.CANDIDATES] == ["E157_direct", "E157_hurdle"]

    # API-level leakage guard: inner-CV selector must NEVER accept test inputs or targets
    for mod in (glass_mod, metal_mod, gap_mod):
        params = set(inspect.signature(mod._select_candidate_inner_cv).parameters)
        assert "train_formulas" in params and "y_train" in params
        assert not any("test" in p.lower() for p in params)
