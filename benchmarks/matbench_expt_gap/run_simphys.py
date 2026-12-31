"""Official MatBench v0.1 `matbench_expt_gap` strictly nested 5-fold evaluation & ablation script.

Protocol (Per-Fold Independent Nested CV):
1. Uses official `MatbenchBenchmark(subset=["matbench_expt_gap"])` 5-fold splits.
2. Reads test inputs only (`include_target=False`) prior to `task.record(fold, pred)`.
3. Inside EACH outer training fold T_k independently, runs inner 5-fold CV
   (`n_estimators=inner_n_estimators`) over the 2-candidate estimator grid:
     - E157_direct : 157 electronic descriptors + at/mass + SimPhysRegressor (median)
     - E157_hurdle : 157 electronic descriptors + at/mass + SimPhysHurdleRegressor
   Each inner fold fits its own featurizer vocabulary and variance mask strictly on
   the inner training split. Ties within `tie_tol=1e-4` eV prefer the simpler candidate.
4. Fits a fresh featurizer and selected estimator (`n_estimators=32`) on full T_k using
   only that fold's selected candidate, records predictions, and logs all inner-CV
   scores, selected candidate, selection rationale, and separated wall-clock timings.
5. Guarantees exported `results.json.gz` is genuine gzip-compressed JSON.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from matbench.bench import MatbenchBenchmark
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from simphys.core import SimPhysHurdleRegressor, SimPhysRegressor
from simphys.domains.electronic import InorganicElectronicFeaturizer

warnings.filterwarnings("ignore", category=UserWarning)

# Ordered from simplest to richest for tie-breaking (within tie_tol)
CANDIDATES: List[Dict[str, Any]] = [
    {"name": "E157_direct", "use_hurdle": False},
    {"name": "E157_hurdle", "use_hurdle": True},
]


def ensure_gzip_json(path: Path) -> None:
    """Guarantee `path` is valid gzip-compressed JSON and verify round-trip decoding."""
    raw = path.read_bytes()
    if not raw.startswith(b"\x1f\x8b"):
        with gzip.open(path, "wb", compresslevel=9) as fh:
            fh.write(raw)
    with gzip.open(path, "rb") as fh:
        decoded = fh.read()
    json.loads(decoded.decode("utf-8"))


def pick_best_candidate_lower(
    scores: Dict[str, float],
    ordered_names: List[str],
    tie_tol: float = 1e-4,
) -> Tuple[str, str]:
    """Select candidate minimizing MAE; break ties within `tie_tol` toward simpler candidate."""
    best_val = min(scores[n] for n in ordered_names)
    for name in ordered_names:
        if scores[name] - best_val <= tie_tol:
            if scores[name] == best_val:
                return name, f"lowest inner-CV MAE ({scores[name]:.5f} eV)"
            return (
                name,
                f"simpler candidate within tie_tol={tie_tol:.0e} of best ({scores[name]:.5f} vs {best_val:.5f} eV)",
            )
    top_name = min(ordered_names, key=lambda n: scores[n])
    return top_name, f"lowest inner-CV MAE ({scores[top_name]:.5f} eV)"


def _fit_predict_candidate(
    cand: Dict[str, Any],
    X_tr,
    y_tr: np.ndarray,
    X_te,
    *,
    device: str,
    n_estimators: int,
    seed: int,
) -> np.ndarray:
    if cand["use_hurdle"]:
        model = SimPhysHurdleRegressor(
            device=device,
            n_estimators=n_estimators,
            use_dual_scale=True,
            batch_size=4,
            random_state=seed,
        )
        return np.clip(model.fit_predict(X_tr, y_tr, X_te), 0.0, None)
    model = SimPhysRegressor(
        device=device,
        n_estimators=n_estimators,
        output_type="median",
        use_dual_scale=True,
        batch_size=4,
        random_state=seed,
    )
    return np.clip(model.fit_predict(X_tr, y_tr, X_te), 0.0, None)


def _select_candidate_inner_cv(
    train_formulas: List[str],
    y_train: np.ndarray,
    *,
    fold_idx: int,
    device: str,
    inner_n_estimators: int,
    inner_splits: int = 5,
    tie_tol: float = 1e-4,
) -> Tuple[Dict[str, Any], Dict[str, float], str, float]:
    """Run strictly train-fold-internal nested CV (never sees outer test formulas/labels)."""
    t0 = time.perf_counter()
    kf = KFold(n_splits=inner_splits, shuffle=True, random_state=100 + fold_idx)
    splits = list(kf.split(train_formulas))

    # Build inner-fold 157-dim feature frames once across candidates
    frames: List[Tuple[Any, Any]] = []
    for itr, iva in splits:
        f_tr = [train_formulas[i] for i in itr]
        f_va = [train_formulas[i] for i in iva]
        feat = InorganicElectronicFeaturizer(include_wt=True, include_descriptors=True)
        frames.append((feat.fit_transform(f_tr), feat.transform(f_va)))

    inner_scores: Dict[str, float] = {}
    for cand in CANDIDATES:
        oof = np.zeros(len(y_train), dtype=np.float64)
        for k, (itr, iva) in enumerate(splits):
            X_itr, X_iva = frames[k]
            oof[iva] = _fit_predict_candidate(
                cand,
                X_itr,
                y_train[itr],
                X_iva,
                device=device,
                n_estimators=inner_n_estimators,
                seed=1000 + 10 * fold_idx + k,
            )
        inner_scores[cand["name"]] = float(mean_absolute_error(y_train, oof))

    ordered_names = [c["name"] for c in CANDIDATES]
    chosen_name, reason = pick_best_candidate_lower(inner_scores, ordered_names, tie_tol=tie_tol)
    chosen_cfg = next(c for c in CANDIDATES if c["name"] == chosen_name)
    return chosen_cfg, inner_scores, reason, float(time.perf_counter() - t0)


def _eval_nested(
    task,
    *,
    device: str,
    n_estimators: int,
    inner_n_estimators: int,
    record_to_task: bool,
) -> Dict[str, Any]:
    fold_maes: List[float] = []
    fold_rmses: List[float] = []
    fold_maxe: List[float] = []
    fold_selections: List[Dict[str, Any]] = []
    total_sel_s = 0.0
    total_fit_s = 0.0
    t0 = time.perf_counter()

    for fold in task.folds:
        tr_in, tr_out = task.get_train_and_val_data(fold)
        te_in = task.get_test_data(fold, include_target=False)

        tr_formulas = tr_in.astype(str).tolist()
        te_formulas = te_in.astype(str).tolist()
        y_tr = tr_out.to_numpy(dtype=float)

        # Strictly fold-internal nested CV model selection
        chosen, inner_scores, reason, sel_s = _select_candidate_inner_cv(
            tr_formulas,
            y_tr,
            fold_idx=fold,
            device=device,
            inner_n_estimators=inner_n_estimators,
        )
        total_sel_s += sel_s

        # Final fit on full outer training fold T_k using selected candidate only
        tf = time.perf_counter()
        feat = InorganicElectronicFeaturizer(include_wt=True, include_descriptors=True)
        X_tr = feat.fit_transform(tr_formulas)
        X_te = feat.transform(te_formulas)

        preds = _fit_predict_candidate(
            chosen,
            X_tr,
            y_tr,
            X_te,
            device=device,
            n_estimators=n_estimators,
            seed=42 + fold,
        )
        fit_s = float(time.perf_counter() - tf)
        total_fit_s += fit_s

        algo_tag = (
            "SimPhysHurdleRegressor (L1 Bayes-median hurdle)"
            if chosen["use_hurdle"]
            else "SimPhysRegressor (dual-scale median)"
        )

        if record_to_task:
            task.record(
                fold,
                [float(v) for v in preds],
                params={
                    "protocol": "per_fold_nested_5fold_cv",
                    "backbone": "TabICLv2",
                    "estimator": algo_tag,
                    "n_estimators": n_estimators,
                    "inner_n_estimators": inner_n_estimators,
                    "use_dual_scale": True,
                    "selected_candidate": chosen["name"],
                    "use_hurdle": chosen["use_hurdle"],
                    "include_descriptors": True,
                    "inner_cv_scores": inner_scores,
                    "selection_reason": reason,
                    "nested_selection_seconds": sel_s,
                    "final_fit_predict_seconds": fit_s,
                    "n_features": int(X_tr.shape[1]),
                    "random_state": 42 + fold,
                },
            )

        _, te_out = task.get_test_data(fold, include_target=True)
        y_te = te_out.to_numpy(dtype=float)
        err = np.abs(preds - y_te)
        mae = float(np.mean(err))
        rmse = float(np.sqrt(np.mean((preds - y_te) ** 2)))
        maxe = float(np.max(err))
        fold_maes.append(mae)
        fold_rmses.append(rmse)
        fold_maxe.append(maxe)
        fold_selections.append(
            {
                "fold": int(fold),
                "selected_candidate": chosen["name"],
                "selection_reason": reason,
                "inner_cv_scores": inner_scores,
                "n_features": int(X_tr.shape[1]),
                "nested_selection_seconds": sel_s,
                "final_fit_predict_seconds": fit_s,
            }
        )
        print(
            f"  [nested | sel={chosen['name']:11s}] fold {fold}: "
            f"MAE={mae:.4f} eV | RMSE={rmse:.4f} | MaxErr={maxe:.4f} | n_feat={X_tr.shape[1]} | "
            f"sel={sel_s:.1f}s + fit={fit_s:.1f}s | inner={ {k: round(v, 5) for k, v in inner_scores.items()} }",
            flush=True,
        )

    return {
        "protocol": "per_fold_nested_5fold_cv",
        "total_elapsed_seconds": float(time.perf_counter() - t0),
        "nested_selection_seconds": float(total_sel_s),
        "final_fit_predict_seconds": float(total_fit_s),
        "mae_mean": float(np.mean(fold_maes)),
        "mae_std": float(np.std(fold_maes)),
        "rmse_mean": float(np.mean(fold_rmses)),
        "rmse_std": float(np.std(fold_rmses)),
        "max_error_peak": float(np.max(fold_maxe)),
        "fold_maes": fold_maes,
        "fold_rmses": fold_rmses,
        "fold_max_errors": fold_maxe,
        "fold_selections": fold_selections,
    }


def _eval_fixed_control(
    task,
    *,
    device: str,
    n_estimators: int,
    include_descriptors: bool,
    use_hurdle: bool,
    tag: str,
) -> Dict[str, Any]:
    """Matched fixed-configuration control for stepped ablation."""
    fold_maes: List[float] = []
    fold_rmses: List[float] = []
    fold_maxe: List[float] = []
    t0 = time.perf_counter()

    for fold in task.folds:
        tf = time.perf_counter()
        tr_in, tr_out = task.get_train_and_val_data(fold)
        te_in = task.get_test_data(fold, include_target=False)
        y_tr = tr_out.to_numpy(dtype=float)

        feat = InorganicElectronicFeaturizer(
            include_wt=True,
            include_descriptors=include_descriptors,
        )
        X_tr = feat.fit_transform(tr_in.astype(str).tolist())
        X_te = feat.transform(te_in.astype(str).tolist())

        preds = _fit_predict_candidate(
            {"use_hurdle": use_hurdle},
            X_tr,
            y_tr,
            X_te,
            device=device,
            n_estimators=n_estimators,
            seed=42 + fold,
        )
        _, te_out = task.get_test_data(fold, include_target=True)
        y_te = te_out.to_numpy(dtype=float)
        err = np.abs(preds - y_te)
        mae = float(np.mean(err))
        rmse = float(np.sqrt(np.mean((preds - y_te) ** 2)))
        maxe = float(np.max(err))
        fold_maes.append(mae)
        fold_rmses.append(rmse)
        fold_maxe.append(maxe)
        print(
            f"  [ablation: {tag:21s}] fold {fold}: "
            f"MAE={mae:.4f} eV | RMSE={rmse:.4f} | MaxErr={maxe:.4f} | {time.perf_counter() - tf:.1f}s",
            flush=True,
        )

    return {
        "include_descriptors": include_descriptors,
        "use_hurdle": use_hurdle,
        "elapsed_seconds": float(time.perf_counter() - t0),
        "mae_mean": float(np.mean(fold_maes)),
        "mae_std": float(np.std(fold_maes)),
        "rmse_mean": float(np.mean(fold_rmses)),
        "rmse_std": float(np.std(fold_rmses)),
        "max_error_peak": float(np.max(fold_maxe)),
        "fold_maes": fold_maes,
        "fold_rmses": fold_rmses,
        "fold_max_errors": fold_maxe,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SimPhys strictly nested 5-fold CV on matbench_expt_gap")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--n-estimators", type=int, default=32)
    parser.add_argument("--inner-n-estimators", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--report-path", type=Path, default=None)
    parser.add_argument(
        "--run-ablation",
        action="store_true",
        help="Also run stepped controls: fractions-only direct and full-physics direct.",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.report_path or (args.out_dir / "report.json")

    mb = MatbenchBenchmark(subset=["matbench_expt_gap"], autoload=True)
    task = mb.matbench_expt_gap

    print(
        f"Running SimPhys strictly nested 5-fold CV on matbench_expt_gap "
        f"(device={args.device}, inner_n={args.inner_n_estimators}, final_n={args.n_estimators})...",
        flush=True,
    )
    primary = _eval_nested(
        task,
        device=args.device,
        n_estimators=args.n_estimators,
        inner_n_estimators=args.inner_n_estimators,
        record_to_task=True,
    )

    out_gz = args.out_dir / "results.json.gz"
    mb.to_file(str(out_gz))
    ensure_gzip_json(out_gz)

    print(
        f"\nNested-CV 5-Fold MAE: {primary['mae_mean']:.4f} +/- {primary['mae_std']:.4f} eV | "
        f"RMSE: {primary['rmse_mean']:.4f} eV | Peak MaxErr: {primary['max_error_peak']:.4f} eV | "
        f"Total: {primary['total_elapsed_seconds']:.1f}s (sel={primary['nested_selection_seconds']:.1f}s, fit={primary['final_fit_predict_seconds']:.1f}s)",
        flush=True,
    )
    print(f"Saved genuine gzip archive: {out_gz} ({out_gz.stat().st_size} bytes)", flush=True)

    ablation: Dict[str, Any] = {}
    if args.run_ablation:
        print("\nRunning stepped ablation controls...", flush=True)
        ablation["fractions_only_direct"] = _eval_fixed_control(
            task,
            device=args.device,
            n_estimators=args.n_estimators,
            include_descriptors=False,
            use_hurdle=False,
            tag="fractions_only_direct",
        )
        ablation["physics_157_direct"] = _eval_fixed_control(
            task,
            device=args.device,
            n_estimators=args.n_estimators,
            include_descriptors=True,
            use_hurdle=False,
            tag="physics_157_direct",
        )
        ablation["nested_selected"] = primary

    report = {
        "algorithm": "SimPhys",
        "author": "Simoje",
        "repository": "https://github.com/simoje/SimPhys",
        "benchmark": "matbench_v0.1",
        "task": "matbench_expt_gap",
        "protocol": "per_fold_nested_5fold_cv",
        "candidates": [c["name"] for c in CANDIDATES],
        "device": args.device,
        "n_estimators": args.n_estimators,
        "inner_n_estimators": args.inner_n_estimators,
        "official_scores": task.scores,
        "primary": primary,
        "ablation": ablation,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved summary report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
