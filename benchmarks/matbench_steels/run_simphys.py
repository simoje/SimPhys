"""Official MatBench v0.1 `matbench_steels` 5-fold evaluation & 2x2 ablation script.

Protocol:
1. Uses official `MatbenchBenchmark(subset=["matbench_steels"])` 5-fold splits.
2. Reads test inputs only (`include_target=False`) prior to `task.record(fold, pred)`.
3. Instantiates a fresh `MetallurgyFeaturizer` and `SimPhysRegressor` per fold.
4. Ensures exported `results.json.gz` is genuine gzip-compressed JSON (matching upstream
   `materialsproject/matbench` `gzip.open` verification even when run with PyPI matbench 0.6).
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from matbench.bench import MatbenchBenchmark

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from simphys.core import SimPhysRegressor
from simphys.domains.metallurgy import MetallurgyFeaturizer

warnings.filterwarnings("ignore", category=UserWarning)


def ensure_gzip_json(path: Path) -> None:
    """Guarantee `path` is valid gzip-compressed JSON and verify round-trip decoding."""
    raw = path.read_bytes()
    if not raw.startswith(b"\x1f\x8b"):
        with gzip.open(path, "wb", compresslevel=9) as fh:
            fh.write(raw)
    with gzip.open(path, "rb") as fh:
        decoded = fh.read()
    json.loads(decoded.decode("utf-8"))


def _eval_config(
    task,
    *,
    device: str,
    n_estimators: int,
    output_type: str,
    include_descriptors: bool,
    record_to_task: bool,
) -> Dict[str, Any]:
    fold_maes: List[float] = []
    fold_rmses: List[float] = []
    fold_maxe: List[float] = []
    t0 = time.perf_counter()

    for fold in task.folds:
        tf = time.perf_counter()
        tr_in, tr_out = task.get_train_and_val_data(fold)
        # Never read test targets prior to prediction / recording
        te_in = task.get_test_data(fold, include_target=False)

        y_tr = tr_out.to_numpy(dtype=float)
        feat = MetallurgyFeaturizer(
            include_wt=True,
            include_sqrt=False,
            include_descriptors=include_descriptors,
        )
        X_tr = feat.fit_transform(tr_in.astype(str).tolist())
        X_te = feat.transform(te_in.astype(str).tolist())

        model = SimPhysRegressor(
            device=device,
            n_estimators=n_estimators,
            output_type=output_type,
            use_dual_scale=True,
            random_state=42 + fold,
        )
        preds = model.fit_predict(X_tr, y_tr, X_te)

        if record_to_task:
            task.record(fold, preds)
            fs = task.results[f"fold_{fold}"]["scores"]
            f_mae = float(fs["mae"])
            f_rmse = float(fs["rmse"])
            f_max = float(fs["max_error"])
        else:
            _, te_out = task.get_test_data(fold, include_target=True)
            y_te = te_out.to_numpy(dtype=float)
            err = np.abs(preds - y_te)
            f_mae = float(np.mean(err))
            f_rmse = float(np.sqrt(np.mean(err ** 2)))
            f_max = float(np.max(err))

        fold_maes.append(f_mae)
        fold_rmses.append(f_rmse)
        fold_maxe.append(f_max)
        tag = "primary" if record_to_task else f"desc={include_descriptors},out={output_type}"
        print(
            f"  [{tag} | Fold {fold}] MAE={f_mae:6.2f} | RMSE={f_rmse:6.2f} | "
            f"MaxErr={f_max:6.2f} ({time.perf_counter() - tf:.1f}s)",
            flush=True,
        )

    return {
        "include_descriptors": include_descriptors,
        "output_type": output_type,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "mae_mean": round(float(np.mean(fold_maes)), 4),
        "mae_std": round(float(np.std(fold_maes)), 4),
        "rmse_mean": round(float(np.mean(fold_rmses)), 4),
        "rmse_std": round(float(np.std(fold_rmses)), 4),
        "max_error_peak": round(float(np.max(fold_maxe)), 4),
        "fold_maes": [round(x, 4) for x in fold_maes],
        "fold_rmses": [round(x, 4) for x in fold_rmses],
        "fold_max_errors": [round(x, 4) for x in fold_maxe],
    }


def _run_ablation_2x2(
    task,
    *,
    primary: Dict[str, Any],
    primary_output_type: str,
    device: str,
    n_estimators: int,
    eval_fn=_eval_config,
) -> Dict[str, Any]:
    """Build matched 2x2 ablation controls, reusing `primary` for its own output_type."""
    if primary_output_type not in {"median", "mean"}:
        raise ValueError(f"Unsupported output_type: {primary_output_type!r}")

    ablation: Dict[str, Any] = {}
    if primary_output_type == "median":
        ablation["full_median"] = primary
        ablation["full_mean"] = eval_fn(
            task,
            device=device,
            n_estimators=n_estimators,
            output_type="mean",
            include_descriptors=True,
            record_to_task=False,
        )
    else:
        ablation["full_median"] = eval_fn(
            task,
            device=device,
            n_estimators=n_estimators,
            output_type="median",
            include_descriptors=True,
            record_to_task=False,
        )
        ablation["full_mean"] = primary

    ablation["fractions_median"] = eval_fn(
        task,
        device=device,
        n_estimators=n_estimators,
        output_type="median",
        include_descriptors=False,
        record_to_task=False,
    )
    ablation["fractions_mean"] = eval_fn(
        task,
        device=device,
        n_estimators=n_estimators,
        output_type="mean",
        include_descriptors=False,
        record_to_task=False,
    )
    return ablation


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SimPhys on official MatBench matbench_steels 5-fold.")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--n-estimators", type=int, default=32)
    parser.add_argument("--output-type", type=str, default="median", choices=["median", "mean"])
    parser.add_argument("--run-ablation", action="store_true", help="Also run matched 2x2 ablation controls.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "matbench_pr" / "benchmarks" / "matbench_v0.1_simphys",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "matbench_steels" / "report.json",
    )
    args = parser.parse_args()

    mb = MatbenchBenchmark(subset=["matbench_steels"], autoload=False)
    mb.add_metadata(
        {
            "algorithm": "SimPhys",
            "author": "Simoje",
            "repository": "https://github.com/simoje/SimPhys",
            "architecture": "Physics-Informed Compositional Representation + TabICLv2 (BSD-3-Clause)",
            "output_type": args.output_type,
            "n_estimators": int(args.n_estimators),
            "target_scaling": "raw + log1p (equal average)",
        }
    )
    task = next(iter(mb.tasks))
    task.load()

    print(
        f"=== SimPhys on MatBench `matbench_steels` "
        f"(device={args.device}, n_estimators={args.n_estimators}, output_type={args.output_type}) ===",
        flush=True,
    )
    primary = _eval_config(
        task,
        device=args.device,
        n_estimators=args.n_estimators,
        output_type=args.output_type,
        include_descriptors=True,
        record_to_task=True,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    res_path = args.out_dir / "results.json.gz"
    mb.to_file(str(res_path))
    ensure_gzip_json(res_path)

    sc = task.scores
    print("\n--- SimPhys Official MatBench Scores ---", flush=True)
    for k in ("mae", "rmse", "max_error", "mape"):
        if k in sc:
            print(
                f"  {k:10s}: mean={sc[k]['mean']:.4f} | std={sc[k]['std']:.4f} | max={sc[k]['max']:.4f}",
                flush=True,
            )
    print(f"Exported genuine gzip archive: {res_path} ({res_path.stat().st_size} bytes)", flush=True)

    ablation: Dict[str, Any] = {}
    if args.run_ablation:
        print("\n=== Running matched 2x2 ablation controls (same folds, seeds, dual-scale, fresh instances) ===", flush=True)
        ablation = _run_ablation_2x2(
            task,
            primary=primary,
            primary_output_type=args.output_type,
            device=args.device,
            n_estimators=args.n_estimators,
        )
        print("\n--- Matched 2x2 Ablation Summary (5-Fold Mean MAE, MPa) ---", flush=True)
        print(f"  Elemental fractions only | mean={ablation['fractions_mean']['mae_mean']:.4f} | median={ablation['fractions_median']['mae_mean']:.4f}", flush=True)
        print(f"  Fractions + 63 desc      | mean={ablation['full_mean']['mae_mean']:.4f} | median={ablation['full_median']['mae_mean']:.4f}", flush=True)

    report = {
        "algorithm": "SimPhys",
        "author": "Simoje",
        "repository": "https://github.com/simoje/SimPhys",
        "benchmark": "matbench_v0.1",
        "task": "matbench_steels",
        "device": args.device,
        "n_estimators": int(args.n_estimators),
        "output_type": args.output_type,
        "official_scores": {k: sc[k] for k in ("mae", "rmse", "max_error", "mape") if k in sc},
        "primary": primary,
        "ablation_2x2": ablation,
    }
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved report: {args.report_path}", flush=True)


if __name__ == "__main__":
    main()
