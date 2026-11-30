"""
Uso (na raiz do projeto):
    python xgboost/xgboost_test.py --baseline   # avalia o modelo da baseline
    python xgboost/xgboost_test.py              # avalia o melhor trial do Optuna
    python xgboost/xgboost_test.py --top-k 3    # avalia os 3 melhores trials
"""
import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import optuna
import pandas as pd
import xgboost as xgb

MODEL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODEL_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import get_dataloaders
from src.metrics import METRIC_NAMES, calculate_metrics, plot_confusion_matrix_figure
from xgboost_train import STORAGE, STUDY_NAME
from xgboost_train_baseline import CONFIG_PATH, MODEL_PATH

RESULTS_DIR = MODEL_DIR / "test_results"


def load_model(model_path):
    loaded_model = xgb.XGBClassifier()
    loaded_model.load_model(str(model_path))
    return loaded_model


def evaluate_on_test(model_path):
    model = load_model(model_path)
    _, _, test_loader = get_dataloaders()
    X_test = test_loader.dataset.tensors[0].numpy()
    y_test = test_loader.dataset.tensors[1].numpy().astype(int)

    t0 = time.perf_counter()
    test_probs = model.predict_proba(X_test)[:, 1]
    inference_time = time.perf_counter() - t0

    metrics = calculate_metrics(y_test, test_probs)
    test_loss = float(metrics["binary_cross_entropy"])
    return test_loss, inference_time, metrics


def report(title, val_ks, test_loss, inference_time, metrics, tag):
    print(f"================ TESTE: {title} ================")
    print(f"Val KS (seleção): {val_ks:.4f}")
    print(f"Test loss (BCE): {test_loss:.4f}")
    for k in METRIC_NAMES:
        print(f"Test {k}: {metrics[k]:.4f}")
    print(f"Tempo de inferência (conjunto de teste): {inference_time:.6f} s")
    print("Matriz de confusão:\n", metrics["confusion_matrix"], "\n")

    fig = plot_confusion_matrix_figure(metrics["confusion_matrix"])
    fig.savefig(RESULTS_DIR / f"confusion_matrix_{tag}.png", bbox_inches="tight")
    plt.close(fig)


def make_row(model_name, rank, trial, val_ks, test_loss, inference_time, metrics, params):
    return {
        "model": model_name,
        "rank": rank,
        "trial": trial,
        "checkpoint": "ks",
        "val_ks": val_ks,
        "test_loss": test_loss,
        **{f"test_{k}": float(metrics[k]) for k in METRIC_NAMES},
        "test_inference_time": inference_time,
        "confusion_matrix": json.dumps(metrics["confusion_matrix"].tolist()),
        "hyperparameters": json.dumps(params),
    }


def test_baseline():
    if not CONFIG_PATH.exists() or not MODEL_PATH.exists():
        raise RuntimeError("Baseline não encontrado. Rode antes: python xgboost/xgboost_train_baseline.py")
    config = json.loads(CONFIG_PATH.read_text())
    val_ks = config["val_metrics"]["ks"]

    test_loss, inference_time, metrics = evaluate_on_test(MODEL_PATH)
    report("XGBoost baseline", val_ks, test_loss, inference_time, metrics, tag="xgboost_baseline")

    rows = [make_row("XGBoost-baseline", 1, "baseline", val_ks, test_loss,
                     inference_time, metrics, config["params"])]
    return rows, RESULTS_DIR / "xgboost_baseline_test_metrics.csv"


def test_optuna(top_k=1):
    study = optuna.load_study(study_name=STUDY_NAME, storage=STORAGE)
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        raise RuntimeError("Nenhuma trial concluída. Rode antes: python xgboost/xgboost_train.py")
    top_trials = sorted(completed, key=lambda t: t.value, reverse=True)[:top_k]

    rows = []
    for rank, trial in enumerate(top_trials, 1):
        weights = MODEL_DIR / trial.user_attrs["model_path"]

        test_loss, inference_time, metrics = evaluate_on_test(weights)
        report(f"Top {rank} (Trial #{trial.number})", trial.value,
               test_loss, inference_time, metrics, tag=f"xgboost_trial{trial.number}_ks")
        rows.append(make_row("XGBoost-optuna", rank, trial.number, trial.value, test_loss,
                             inference_time, metrics, trial.params))

    return rows, RESULTS_DIR / "xgboost_test_metrics_ks.csv"


def main(top_k=1, baseline=False):
    RESULTS_DIR.mkdir(exist_ok=True)
    rows, out = test_baseline() if baseline else test_optuna(top_k)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Resultados salvos em {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Avalia XGBoosts no conjunto de teste")
    parser.add_argument("--baseline", action="store_true", help="avalia o modelo do xgboost_train_baseline.py")
    parser.add_argument("--top-k", type=int, default=1, help="quantas das melhores trials do Optuna avaliar")
    args = parser.parse_args()
    main(top_k=args.top_k, baseline=args.baseline)