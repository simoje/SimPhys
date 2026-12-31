"""Official MatBench v0.1 `matbench_glass` strictly nested 5-fold evaluation & ablation script.

Protocol (Per-Fold Independent Nested CV):
1. Uses official `MatbenchBenchmark(subset=["matbench_glass"])` 5-fold splits.
2. Reads test inputs only (`include_target=False`) prior to `task.record(fold, probs)`.
3. Inside EACH outer training fold T_k independently, runs inner 5-fold stratified CV
   (`n_estimators=inner_n_estimators`) over the fixed candidate set:
     - G117_phys_only : 117 amorphous physics descriptors only
     - G117_at        : 117 amorphous physics descriptors + atomic fractions
     - G117_atwt      : 117 amorphous physics descriptors + atomic & weight fractions
   Each inner fold fits its own featurizer vocabulary and variance mask strictly on
   the inner training split. Ties within `tie_tol=1e-4` prefer the simpler candidate.
4. Fits a fresh featurizer and `SimPhysClassifier(n_estimators=32)` on full T_k using
   only that fold's selected candidate, predicts outer test probabilities, and logs
   all inner-CV scores, selected candidate, selection rationale, and separated timing.
5. Guarantees upstream `materialsproject/matbench` probability scorer parity and
   genuine gzip-compressed `results.json.gz`.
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
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from simphys.core import SimPhysClassifier
from simphys.domains.amorphous import AmorphousFeaturizer

warnings.filterwarnings("ignore", category=UserWarning)

# Ordered from simplest to richest for tie-breaking (within tie_tol)
CANDIDATES: List[Dict[str, Any]] = [
    {"name": "G117_phys_only", "include_fractions": False, "include_wt": False},
    {"name": "G117_at", "include_fractions": True, "include_wt": False},
    {"name": "G117_atwt", "include_fractions": True, "include_wt": True},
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


def compute_upstream_clf_scores(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    """Match upstream `materialsproject/matbench` probability scoring exactly."""
    yt = np.asarray(y_true, dtype=bool)
    p = np.asarray(probs, dtype=np.float64)
    pred_bool = p > 0.5
    return {
        "accuracy": float(accuracy_score(yt, pred_bool)),
        "balanced_accuracy": float(balanced_accuracy_score(yt, pred_bool)),
        "f1": float(f1_score(yt, pred_bool)),
        "rocauc": float(roc_auc_score(yt, p)),
    }


def pick_best_candidate_higher(
    scores: Dict[str, float],
    ordered_names: List[str],
    tie_tol: float = 1e-4,
) -> Tuple[str, str]:
    """Select candidate maximizing metric; break ties within `tie_tol` toward simpler candidate."""
    best_val = max(scores[n] for n in ordered_names)
    for name in ordered_names:
        if best_val - scores[name] <= tie_tol:
            if scores[name] == best_val:
                return name, f"highest inner-CV ROC-AUC ({scores[name]:.5f})"
            return (
                name,
                f"simpler candidate within tie_tol={tie_tol:.0e} of best ({scores[name]:.5f} vs {best_val:.5f})",
            )
    top_name = max(ordered_names, key=lambda n: scores[n])
    return top_name, f"highest inner-CV ROC-AUC ({scores[top_name]:.5f})"


def _select_candidate_inner_cv(
    train_formulas: List[str],
    y_train: np.ndarray,
    *,
    fold_idx: int,
    device: str,
    inner_n_estimators: int,
    softmax_temperature: float,
    inner_splits: int = 5,
    tie_tol: float = 1e-4,
) -> Tuple[Dict[str, Any], Dict[str, float], str, float]:
    """Run strictly train-fold-internal nested CV (never sees outer test formulas/labels)."""
    t0 = time.perf_counter()
    skf = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=100 + fold_idx)
    splits = list(skf.split(train_formulas, y_train))

    inner_scores: Dict[str, float] = {}
    for cand in CANDIDATES:
        oof = np.zeros(len(y_train), dtype=np.float64)
        for k, (itr, iva) in enumerate(splits):
            f_tr = [train_formulas[i] for i in itr]
            f_va = [train_formulas[i] for i in iva]
            feat = AmorphousFeaturizer(
                include_fractions=cand["include_fractions"],
                include_wt=cand["include_wt"],
                include_descriptors=True,
            )
            X_itr = feat.fit_transform(f_tr)
            X_iva = feat.transform(f_va)
            clf = SimPhysClassifier(
                device=device,
                n_estimators=inner_n_estimators,
                softmax_temperature=softmax_temperature,
                average_logits=True,
                random_state=1000 + 10 * fold_idx + k,
            )
            oof[iva] = clf.fit_predict_proba(X_itr, y_train[itr], X_iva)
        inner_scores[cand["name"]] = float(roc_auc_score(y_train, oof))

    ordered_names = [c["name"] for c in CANDIDATES]
    chosen_name, reason = pick_best_candidate_higher(inner_scores, ordered_names, tie_tol=tie_tol)
    chosen_cfg = next(c for c in CANDIDATES if c["name"] == chosen_name)
    return chosen_cfg, inner_scores, reason, float(time.perf_counter() - t0)


def _eval_nested(
    task,
    *,
    device: str,
    n_estimators: int,
    inner_n_estimators: int,
    softmax_temperature: float,
    record_to_task: bool,
) -> Dict[str, Any]:
    fold_aucs: List[float] = []
    fold_baccs: List[float] = []
    fold_accs: List[float] = []
    fold_f1s: List[float] = []
    fold_selections: List[Dict[str, Any]] = []
    total_sel_s = 0.0
    total_fit_s = 0.0
    t0 = time.perf_counter()

    for fold in task.folds:
        tr_in, tr_out = task.get_train_and_val_data(fold)
        te_in = task.get_test_data(fold, include_target=False)

        tr_formulas = tr_in.astype(str).tolist()
        te_formulas = te_in.astype(str).tolist()
        y_tr = tr_out.to_numpy(dtype=bool)

        # Strictly fold-internal nested CV model selection
        chosen, inner_scores, reason, sel_s = _select_candidate_inner_cv(
            tr_formulas,
            y_tr,
            fold_idx=fold,
            device=device,
            inner_n_estimators=inner_n_estimators,
            softmax_temperature=softmax_temperature,
        )
        total_sel_s += sel_s

        # Final fit on full outer training fold T_k using selected candidate only
        tf = time.perf_counter()
        feat = AmorphousFeaturizer(
            include_fractions=chosen["include_fractions"],
            include_wt=chosen["include_wt"],
            include_descriptors=True,
        )
        X_tr = feat.fit_transform(tr_formulas)
        X_te = feat.transform(te_formulas)

        clf = SimPhysClassifier(
            device=device,
            n_estimators=n_estimators,
            softmax_temperature=softmax_temperature,
            average_logits=True,
            random_state=42 + fold,
        )
        probs = clf.fit_predict_proba(X_tr, y_tr, X_te)
        fit_s = float(time.perf_counter() - tf)
        total_fit_s += fit_s
        prob_list = [float(v) for v in probs]

        if record_to_task:
            task.record(
                fold,
                prob_list,
                params={
                    "protocol": "per_fold_nested_5fold_cv",
                    "backbone": "TabICLv2 (TabICLClassifier)",
                    "n_estimators": n_estimators,
                    "inner_n_estimators": inner_n_estimators,
                    "softmax_temperature": softmax_temperature,
                    "average_logits": True,
                    "selected_candidate": chosen["name"],
                    "include_fractions": chosen["include_fractions"],
                    "include_wt": chosen["include_wt"],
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
        y_te = te_out.to_numpy(dtype=bool)
        scores = compute_upstream_clf_scores(y_te, probs)
        if record_to_task:
            fold_key = task.folds_map[fold]
            task.results[fold_key]["scores"] = scores

        fold_aucs.append(scores["rocauc"])
        fold_baccs.append(scores["balanced_accuracy"])
        fold_accs.append(scores["accuracy"])
        fold_f1s.append(scores["f1"])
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
            f"  [nested | sel={chosen['name']:14s}] fold {fold}: "
            f"ROC-AUC={scores['rocauc']:.4f} | BAcc={scores['balanced_accuracy']:.4f} | "
            f"F1={scores['f1']:.4f} | n_feat={X_tr.shape[1]} | "
            f"sel={sel_s:.1f}s + fit={fit_s:.1f}s | inner={ {k: round(v, 5) for k, v in inner_scores.items()} }",
            flush=True,
        )

    return {
        "protocol": "per_fold_nested_5fold_cv",
        "total_elapsed_seconds": float(time.perf_counter() - t0),
        "nested_selection_seconds": float(total_sel_s),
        "final_fit_predict_seconds": float(total_fit_s),
        "rocauc_mean": float(np.mean(fold_aucs)),
        "rocauc_std": float(np.std(fold_aucs)),
        "balanced_accuracy_mean": float(np.mean(fold_baccs)),
        "balanced_accuracy_std": float(np.std(fold_baccs)),
        "accuracy_mean": float(np.mean(fold_accs)),
        "f1_mean": float(np.mean(fold_f1s)),
        "fold_rocaucs": fold_aucs,
        "fold_balanced_accuracies": fold_baccs,
        "fold_accuracies": fold_accs,
        "fold_f1s": fold_f1s,
        "fold_selections": fold_selections,
    }


def _eval_fractions_control(
    task,
    *,
    device: str,
    n_estimators: int,
    softmax_temperature: float,
) -> Dict[str, Any]:
    """Matched no-physics control (atomic + weight fractions only)."""
    fold_aucs: List[float] = []
    fold_baccs: List[float] = []
    fold_accs: List[float] = []
    fold_f1s: List[float] = []
    t0 = time.perf_counter()

    for fold in task.folds:
        tf = time.perf_counter()
        tr_in, tr_out = task.get_train_and_val_data(fold)
        te_in = task.get_test_data(fold, include_target=False)
        y_tr = tr_out.to_numpy(dtype=bool)

        feat = AmorphousFeaturizer(include_fractions=True, include_wt=True, include_descriptors=False)
        X_tr = feat.fit_transform(tr_in.astype(str).tolist())
        X_te = feat.transform(te_in.astype(str).tolist())

        clf = SimPhysClassifier(
            device=device,
            n_estimators=n_estimators,
            softmax_temperature=softmax_temperature,
            average_logits=True,
            random_state=42 + fold,
        )
        probs = clf.fit_predict_proba(X_tr, y_tr, X_te)
        _, te_out = task.get_test_data(fold, include_target=True)
        scores = compute_upstream_clf_scores(te_out.to_numpy(dtype=bool), probs)
        fold_aucs.append(scores["rocauc"])
        fold_baccs.append(scores["balanced_accuracy"])
        fold_accs.append(scores["accuracy"])
        fold_f1s.append(scores["f1"])
        print(
            f"  [ablation: fractions_only] fold {fold}: "
            f"ROC-AUC={scores['rocauc']:.4f} | BAcc={scores['balanced_accuracy']:.4f} | "
            f"{time.perf_counter() - tf:.1f}s",
            flush=True,
        )

    return {
        "include_descriptors": False,
        "elapsed_seconds": float(time.perf_counter() - t0),
        "rocauc_mean": float(np.mean(fold_aucs)),
        "rocauc_std": float(np.std(fold_aucs)),
        "balanced_accuracy_mean": float(np.mean(fold_baccs)),
        "balanced_accuracy_std": float(np.std(fold_baccs)),
        "accuracy_mean": float(np.mean(fold_accs)),
        "f1_mean": float(np.mean(fold_f1s)),
        "fold_rocaucs": fold_aucs,
        "fold_balanced_accuracies": fold_baccs,
        "fold_accuracies": fold_accs,
        "fold_f1s": fold_f1s,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SimPhys strictly nested 5-fold CV on matbench_glass")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--n-estimators", type=int, default=32)
    parser.add_argument("--inner-n-estimators", type=int, default=8)
    parser.add_argument("--softmax-temperature", type=float, default=0.9)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--report-path", type=Path, default=None)
    parser.add_argument(
        "--run-ablation",
        action="store_true",
        help="Also run matched fractions-only control ablation.",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.report_path or (args.out_dir / "report.json")

    mb = MatbenchBenchmark(subset=["matbench_glass"], autoload=True)
    task = mb.matbench_glass

    print(
        f"Running SimPhys strictly nested 5-fold CV on matbench_glass "
        f"(device={args.device}, inner_n={args.inner_n_estimators}, final_n={args.n_estimators})...",
        flush=True,
    )
    primary = _eval_nested(
        task,
        device=args.device,
        n_estimators=args.n_estimators,
        inner_n_estimators=args.inner_n_estimators,
        softmax_temperature=args.softmax_temperature,
        record_to_task=True,
    )

    out_gz = args.out_dir / "results.json.gz"
    mb.to_file(str(out_gz))
    ensure_gzip_json(out_gz)

    print(
        f"\nNested-CV 5-Fold ROC-AUC: {primary['rocauc_mean']:.4f} +/- {primary['rocauc_std']:.4f} | "
        f"BAcc (p>0.5): {primary['balanced_accuracy_mean']:.4f} +/- {primary['balanced_accuracy_std']:.4f} | "
        f"Total: {primary['total_elapsed_seconds']:.1f}s (sel={primary['nested_selection_seconds']:.1f}s, fit={primary['final_fit_predict_seconds']:.1f}s)",
        flush=True,
    )
    print(f"Saved genuine gzip archive: {out_gz} ({out_gz.stat().st_size} bytes)", flush=True)

    ablation: Dict[str, Any] = {}
    if args.run_ablation:
        print("\nRunning matched fractions-only ablation control...", flush=True)
        ablation["fractions_only"] = _eval_fractions_control(
            task,
            device=args.device,
            n_estimators=args.n_estimators,
            softmax_temperature=args.softmax_temperature,
        )
        ablation["nested_selected_physics"] = primary

    report = {
        "algorithm": "SimPhys",
        "author": "Simoje",
        "repository": "https://github.com/simoje/SimPhys",
        "benchmark": "matbench_v0.1",
        "task": "matbench_glass",
        "protocol": "per_fold_nested_5fold_cv",
        "candidates": [c["name"] for c in CANDIDATES],
        "device": args.device,
        "n_estimators": args.n_estimators,
        "inner_n_estimators": args.inner_n_estimators,
        "softmax_temperature": args.softmax_temperature,
        "primary": primary,
        "ablation": ablation,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved summary report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
