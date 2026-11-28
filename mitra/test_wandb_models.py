"""Evaluate MITRA model artifacts from W&B on the repository test split.

Run from the repository root in an environment with W&B, AutoGluon MITRA,
scikit-learn, and this repository's normal requirements installed:

    WANDB_API_KEY=... python -m mitra.test_wandb_models

Model artifacts are downloaded one at a time into a temporary directory and
removed after scoring. Results are written under ``mitra/wandb_test_results``
and uploaded as a W&B evaluation-results artifact and table.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import wandb


PROJECT = "zovkar-ufpe/IF702-Projeto-Final"
MODEL_GROUPS = ("mitra_optimization", "mitra_baseline")
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "data_processed" / "mitra_natural"
OUTPUT_DIR = ROOT / "mitra" / "wandb_test_results"

RESULT_FIELDS = [
    "run_id", "run_name", "run_url", "group", "state", "artifact_name",
    "artifact_version", "data_mode", "mode_source", "preprocessing",
    "validation_ks", "validation_ks_threshold", "test_rows",
    "test_ks", "test_roc_auc", "test_mse", "test_binary_cross_entropy",
    "test_accuracy_at_0_5", "test_precision_at_0_5", "test_recall_at_0_5", "test_f1_at_0_5",
    "test_accuracy_at_validation_threshold", "test_precision_at_validation_threshold",
    "test_recall_at_validation_threshold", "test_f1_at_validation_threshold",
    "test_inference_seconds", "artifact_size_bytes",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entity", default=PROJECT.split("/")[0])
    parser.add_argument("--project", default=PROJECT.split("/")[1])
    parser.add_argument("--top-k", type=int, help="Evaluate only the top K runs by validation KS; default evaluates every logged model artifact.")
    parser.add_argument("--limit", type=int, help="Optional cap on candidate run count, useful for a small first run.")
    parser.add_argument("--unknown-mode", choices=("natural", "balanced"), default="natural", help="Validation protocol for old runs without data_mode; test rows are unchanged.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--keep-models", action="store_true", help="Keep downloaded artifacts under OUTPUT_DIR/model_cache instead of deleting each after scoring.")
    return parser.parse_args()


def metric_helpers():
    try:
        from autogluon.tabular import TabularPredictor
    except ImportError as error:
        raise RuntimeError(
            "AutoGluon MITRA is required to load the W&B predictors. Use an environment "
            "with the repository requirements installed (Python version supported by AutoGluon)."
        ) from error

    from mitra.common import balance_frame, positive_probabilities
    from src.metrics import METRIC_NAMES, calculate_metrics, validation_ks_threshold

    return TabularPredictor, balance_frame, positive_probabilities, METRIC_NAMES, calculate_metrics, validation_ks_threshold


def load_frames(variation: str, data_mode: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    if variation not in ("missing", "missing_encode_normalize"):
        raise ValueError(f"Unsupported preprocessing variation: {variation!r}")
    val_path = DATA_DIR / f"val_{variation}.csv"
    test_path = DATA_DIR / f"test_{variation}.csv"
    missing = [str(path) for path in (val_path, test_path) if not path.exists()]
    if missing:
        raise FileNotFoundError("Prepared MITRA splits are missing. Run `python -m mitra.prepare_data` first: " + ", ".join(missing))

    val = pd.read_csv(val_path)
    test = pd.read_csv(test_path)
    if data_mode == "balanced":
        # Match the validation prior used for this model; the test split remains natural.
        _, balance_frame, *_ = metric_helpers()
        val = balance_frame(val)
    return val, test


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def append_csv(path: Path, row: dict, fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        if needs_header:
            writer.writeheader()
        writer.writerow(row)


def artifact_candidates(api: wandb.Api, entity: str, project: str, top_k: int | None, limit: int | None, errors_path: Path):
    filters = {"group": {"$in": list(MODEL_GROUPS)}}
    runs = list(api.runs(f"{entity}/{project}", filters=filters, lazy=False, per_page=50))
    runs = [run for run in runs if run.state == "finished"]
    runs.sort(key=lambda run: float(run.summary.get("best_val_ks", run.summary.get("val_ks", -1)) or -1), reverse=True)
    if top_k is not None:
        runs = runs[:top_k]
    if limit is not None:
        runs = runs[:limit]

    candidates = []
    for run in runs:
        try:
            artifacts = [artifact for artifact in run.logged_artifacts() if artifact.type == "model"]
            for artifact in artifacts:
                candidates.append((run, artifact))
        except Exception as error:
            append_csv(errors_path, {"run_id": run.id, "run_name": run.name, "artifact_name": "", "error": f"artifact listing: {type(error).__name__}: {error}"[:500]}, ["run_id", "run_name", "artifact_name", "error"])
    return candidates


def evaluate_artifact(run, artifact, args: argparse.Namespace) -> dict:
    (TabularPredictor, balance_frame, positive_probabilities, _metric_names,
     calculate_metrics, validation_ks_threshold) = metric_helpers()
    config = dict(run.config)
    summary = dict(run.summary)
    variation = config.get("variation", "missing_encode_normalize")
    data_mode = config.get("data_mode")
    mode_source = "W&B config" if data_mode in ("balanced", "natural") else f"fallback: {args.unknown_mode}"
    if data_mode not in ("balanced", "natural"):
        data_mode = args.unknown_mode

    val_frame, test_frame = load_frames(variation, data_mode)
    artifact_size = sum(file.size for file in artifact.files())
    cache = args.output_dir / "model_cache"
    if args.keep_models:
        cache.mkdir(parents=True, exist_ok=True)
        model_dir = Path(artifact.download(root=str(cache)))
        temporary = None
    else:
        temp_root = args.output_dir / ".tmp"
        temp_root.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix=f"{run.id}-", dir=temp_root)
        model_dir = Path(artifact.download(root=temporary.name))

    try:
        predictor = TabularPredictor.load(str(model_dir))
        val_labels = val_frame["Churn"].to_numpy(dtype=int)
        val_start = time.perf_counter()
        val_probabilities = positive_probabilities(predictor, val_frame)
        validation_seconds = time.perf_counter() - val_start
        val_metrics = calculate_metrics(val_labels, val_probabilities)
        threshold = summary.get("val_ks_threshold")
        if threshold is None or not np.isfinite(float(threshold)):
            threshold = validation_ks_threshold(val_labels, val_probabilities)
            threshold_source = "recomputed on validation split"
        else:
            threshold = float(threshold)
            threshold_source = "W&B summary"

        test_labels = test_frame["Churn"].to_numpy(dtype=int)
        start = time.perf_counter()
        test_probabilities = positive_probabilities(predictor, test_frame)
        inference_seconds = time.perf_counter() - start
        default_metrics = calculate_metrics(test_labels, test_probabilities, threshold=0.5)
        selected_metrics = calculate_metrics(test_labels, test_probabilities, threshold=threshold)

        result = {
            "run_id": run.id,
            "run_name": run.name,
            "run_url": run.url,
            "group": run.group,
            "state": run.state,
            "artifact_name": artifact.name,
            "artifact_version": artifact.version,
            "data_mode": data_mode,
            "mode_source": mode_source,
            "preprocessing": variation,
            "validation_ks": float(val_metrics["ks"]),
            "validation_ks_threshold": threshold,
            "threshold_source": threshold_source,
            "validation_inference_seconds": validation_seconds,
            "test_rows": len(test_frame),
            "test_ks": float(default_metrics["ks"]),
            "test_roc_auc": float(default_metrics["roc_auc"]),
            "test_mse": float(default_metrics["mse"]),
            "test_binary_cross_entropy": float(default_metrics["binary_cross_entropy"]),
            "test_accuracy_at_0_5": float(default_metrics["accuracy"]),
            "test_precision_at_0_5": float(default_metrics["precision"]),
            "test_recall_at_0_5": float(default_metrics["recall"]),
            "test_f1_at_0_5": float(default_metrics["f1"]),
            "test_accuracy_at_validation_threshold": float(selected_metrics["accuracy"]),
            "test_precision_at_validation_threshold": float(selected_metrics["precision"]),
            "test_recall_at_validation_threshold": float(selected_metrics["recall"]),
            "test_f1_at_validation_threshold": float(selected_metrics["f1"]),
            "test_inference_seconds": inference_seconds,
            "artifact_size_bytes": artifact_size,
            "model_names": json.dumps(predictor.model_names()),
        }
        return result
    finally:
        if temporary is not None:
            temporary.cleanup()
        elif not args.keep_models and model_dir.exists():
            shutil.rmtree(model_dir, ignore_errors=True)


def upload_results(api_entity: str, project: str, output_dir: Path, results_path: Path) -> None:
    if not results_path.exists():
        print("No result CSV exists; skipping W&B upload.", flush=True)
        return

    results = pd.read_csv(results_path)
    errors_path = output_dir / "errors.csv"
    run = wandb.init(
        entity=api_entity,
        project=project,
        name="MITRA_test_saved_models",
        group="mitra_test",
        job_type="saved-model-test-evaluation",
        config={
            "model_artifacts_evaluated": len(results),
            "source_project": f"{api_entity}/{project}",
            "test_metrics_thresholds": [0.5, "validation_ks_threshold"],
        },
        dir=str(output_dir),
    )
    try:
        run.log({"saved_model_test_results": wandb.Table(dataframe=results)})
        run.summary["evaluated_model_artifacts"] = len(results)
        artifact = wandb.Artifact(
            name="mitra-saved-model-test-results",
            type="evaluation-results",
            description="Test metrics for saved MITRA W&B model artifacts; models were evaluated locally and are not included.",
            metadata={"source_project": f"{api_entity}/{project}", "rows": len(results)},
        )
        artifact.add_file(str(results_path), name="model_metrics.csv")
        if errors_path.exists():
            artifact.add_file(str(errors_path), name="errors.csv")
        run.log_artifact(artifact)
        print(f"Uploaded results table and artifact to W&B run {run.url}", flush=True)
    finally:
        wandb.finish()


def main() -> int:
    args = parse_args()
    args.output_dir = args.output_dir.resolve()
    if args.top_k is not None and args.top_k < 1:
        raise ValueError("--top-k must be positive")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    api = wandb.Api(timeout=30)
    results_path = args.output_dir / "model_metrics.csv"
    errors_path = args.output_dir / "errors.csv"
    candidates = artifact_candidates(api, args.entity, args.project, args.top_k, args.limit, errors_path)
    print(f"Found {len(candidates)} model artifacts in {args.entity}/{args.project}", flush=True)

    completed = set()
    if results_path.exists():
        try:
            completed = set(pd.read_csv(results_path)["artifact_name"].astype(str))
        except Exception:
            completed = set()
    fields = RESULT_FIELDS + ["threshold_source", "validation_inference_seconds", "model_names"]
    errors = []
    for index, (run, artifact) in enumerate(candidates, start=1):
        if artifact.name in completed:
            print(f"[{index}/{len(candidates)}] already scored {artifact.name}", flush=True)
            continue
        try:
            row = evaluate_artifact(run, artifact, args)
            append_csv(results_path, row, fields)
            completed.add(artifact.name)
            print(
                f"[{index}/{len(candidates)}] {run.name}: test KS={row['test_ks']:.4f}, "
                f"ROC AUC={row['test_roc_auc']:.4f}, F1@0.5={row['test_f1_at_0_5']:.4f}",
                flush=True,
            )
        except Exception as error:
            message = f"{type(error).__name__}: {error}"[:1000]
            errors.append({"run_id": run.id, "run_name": run.name, "run_url": run.url, "artifact_name": artifact.name, "error": message})
            append_csv(errors_path, errors[-1], ["run_id", "run_name", "run_url", "artifact_name", "error"])
            print(f"[{index}/{len(candidates)}] ERROR {run.name} / {artifact.name}: {message}", flush=True)

    print(f"Scored {len(completed)} artifacts. Results: {results_path}", flush=True)
    if errors:
        print(f"Errors were recorded in {errors_path}", flush=True)
    try:
        upload_results(args.entity, args.project, args.output_dir, results_path)
    except Exception as error:
        print(
            f"W&B upload failed; local CSV is preserved: {type(error).__name__}: {error}",
            file=sys.stderr,
            flush=True,
        )
    print("Do not choose a model based on these test metrics; select using validation, then report its test row.", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted. Completed artifacts remain in the results CSV and can be skipped on rerun.", file=sys.stderr)
        raise SystemExit(130)
