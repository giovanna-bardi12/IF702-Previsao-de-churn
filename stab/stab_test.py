"""Avalia STab via Optuna, baseline ou checkpoint baixado do W&B.

Sem banco do Optuna (na raiz do projeto):
    python stab/stab_test.py --config stab/checkpoint/config.yaml \
        --weights stab/checkpoint/best_ks.pth --trial-number 132 --wandb-mode disabled
"""

import argparse
import json
import sys
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL_DIR.parent))

import matplotlib.pyplot as plt
import optuna
import pandas as pd
import torch
from torch import nn
import wandb

from models_stab import build_stab, validate_epoch
from stab_train import DEVICE, STORAGE, STUDY_NAME, VARIATION, WANDB_ENTITY, WANDB_PROJECT
from src.data_loader import get_dataloaders
from src.metrics import METRIC_NAMES, calculate_metrics, plot_confusion_matrix_figure
from src.run_tags import wandb_provenance_tags

RESULTS_DIR = MODEL_DIR / "test_results"


def evaluate(params, input_dim, weights_path):
    d_model = params["d_model"]
    model = build_stab(
        n_features=input_dim, d_model=d_model, n_heads=params["n_heads"],
        n_layers=params["n_layers"], ffn_multiplier=4, gate_hidden=4 * d_model,
        classifier_hidden=2 * d_model, dropout=params["dropout"],
    ).to(DEVICE)
    model.load_state_dict(torch.load(weights_path, map_location=DEVICE, weights_only=True))
    _, _, test_loader = get_dataloaders(batch_size=params["batch_size"])
    actual_dim = test_loader.dataset.tensors[0].shape[1]
    if actual_dim != input_dim:
        raise ValueError(f"Checkpoint espera {input_dim} features, mas os dados têm {actual_dim}")
    loss, inference_time, labels, probs = validate_epoch(
        model, test_loader, nn.BCEWithLogitsLoss(), DEVICE)
    return loss, inference_time, calculate_metrics(labels, probs)


def selected_models(baseline, top_k, checkpoint, config_path=None, weights_path=None,
                    trial_number=None):
    if config_path is not None:
        import yaml

        config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        # O config.yaml do W&B envolve cada parâmetro em {"value": ...}.
        config = {key: value["value"] if isinstance(value, dict) and "value" in value else value
                  for key, value in config.items()}
        required = ("input_dim", "d_model", "n_heads", "n_layers", "dropout", "batch_size")
        missing = [key for key in required if key not in config]
        if missing:
            raise ValueError(f"Configuração sem os campos: {', '.join(missing)}")
        if config.get("variation", VARIATION) != VARIATION:
            raise ValueError(f"O teste espera a variação de dados {VARIATION}")
        weights = Path(weights_path).resolve()
        if not weights.is_file():
            raise FileNotFoundError(f"Checkpoint não encontrado: {weights}")
        params = {key: config[key] for key in
                  ("d_model", "n_heads", "n_layers", "dropout", "batch_size", "lr", "weight_decay")
                  if key in config}
        name = f"trial_{trial_number}" if trial_number is not None else "checkpoint"
        # O config do W&B não contém o KS de validação; não o estimamos no teste.
        return [(name, trial_number, params, config["input_dim"], weights, None)]

    if baseline:
        config_path = MODEL_DIR / "baseline" / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        val_ks = config[f"val_best_{checkpoint}_model"]["ks"]
        return [("baseline", None, config["params"], config["input_dim"],
                 MODEL_DIR / config["model_paths"][checkpoint], val_ks)]

    study = optuna.load_study(study_name=STUDY_NAME, storage=STORAGE)
    completed = sorted((t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE),
                       key=lambda t: t.value, reverse=True)
    if not completed:
        raise RuntimeError("Nenhum trial STab concluído")
    models = []
    for trial in completed[:top_k]:
        val_ks = (trial.value if checkpoint == "ks"
                  else trial.user_attrs["val_best_loss_model"]["ks"])
        models.append((f"trial_{trial.number}", trial.number, trial.params,
                       trial.user_attrs["input_dim"],
                       MODEL_DIR / trial.user_attrs["model_paths"][checkpoint], val_ks))
    return models


def main(baseline=False, top_k=1, checkpoint="ks", config_path=None, weights_path=None,
         trial_number=None, wandb_mode="online"):
    models = selected_models(baseline, top_k, checkpoint, config_path, weights_path, trial_number)
    strategy = "checkpoint" if config_path is not None else "baseline" if baseline else "optuna"
    run_label = models[0][0] if config_path is not None else "baseline" if baseline else "top_trials"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    run = wandb.init(
        entity=WANDB_ENTITY, project=WANDB_PROJECT,
        name=f"STab_test_{run_label}_{checkpoint}", mode=wandb_mode,
        group="stab_test", dir=str(MODEL_DIR), reinit=True,
        tags=["model:stab", "task:churn", "stage:test",
              f"strategy:{strategy}", f"checkpoint:{checkpoint}",
              f"data:{VARIATION}", f"device:{DEVICE.type}", *wandb_provenance_tags()],
        config={"baseline": baseline, "top_k": len(models), "checkpoint": checkpoint,
                "strategy": strategy, "trial_number": trial_number,
                "config_path": str(config_path) if config_path is not None else None,
                "weights_path": str(weights_path) if weights_path is not None else None},
    )
    rows = []
    try:
        for rank, (name, trial_number, params, input_dim, weights, val_ks) in enumerate(models, 1):
            test_loss, inference_time, metrics = evaluate(params, input_dim, weights)
            val_ks_text = f"{val_ks:.4f}" if val_ks is not None else "indisponível no config"
            print(f"{name}: val_KS={val_ks_text}, test_KS={metrics['ks']:.4f}, test_BCE={test_loss:.4f}")
            for key in METRIC_NAMES:
                print(f"  test_{key}: {metrics[key]:.6f}")
            print(f"  Inferência: {inference_time:.6f} s/batch")
            fig = plot_confusion_matrix_figure(metrics["confusion_matrix"])
            image_path = RESULTS_DIR / f"confusion_matrix_{name}_{checkpoint}.png"
            fig.savefig(image_path, bbox_inches="tight")
            run.log({"rank": rank, "trial": trial_number if trial_number is not None else -1,
                     **({"val_ks": val_ks} if val_ks is not None else {}), "test_loss": test_loss,
                     "test_inference_time_batch": inference_time,
                     **{f"test_{key}": float(metrics[key]) for key in METRIC_NAMES},
                     "test_confusion_matrix": wandb.Image(fig)})
            plt.close(fig)
            wandb.save(str(image_path), base_path=str(MODEL_DIR))
            rows.append({"model": name, "trial": trial_number, "checkpoint": checkpoint,
                         "val_ks": val_ks, "test_loss": test_loss,
                         "test_inference_time_batch": inference_time,
                         **{f"test_{key}": float(metrics[key]) for key in METRIC_NAMES},
                         "confusion_matrix": json.dumps(metrics["confusion_matrix"].tolist()),
                         "hyperparameters": json.dumps(params), "weights_path": str(weights)})
        prefix = f"{run_label}_" if config_path is not None else "baseline_" if baseline else ""
        output_path = RESULTS_DIR / f"stab_{prefix}test_metrics_{checkpoint}.csv"
        pd.DataFrame(rows).to_csv(output_path, index=False)
        wandb.save(str(output_path), base_path=str(MODEL_DIR))
        print(f"Resultados salvos em {output_path}")
    finally:
        run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Avalia STab no conjunto de teste")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--baseline", action="store_true")
    source.add_argument("--config", type=Path, help="config.yaml do W&B; dispensa o banco do Optuna")
    parser.add_argument("--weights", type=Path, help="arquivo .pth usado com --config")
    parser.add_argument("--trial-number", type=int, help="número da trial para identificar os resultados")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online",
                        help="disabled salva os resultados apenas localmente")
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--checkpoint", choices=("ks", "loss"), default="ks")
    args = parser.parse_args()
    if (args.config is None) != (args.weights is None):
        parser.error("--config e --weights devem ser usados juntos")
    if args.top_k < 1:
        parser.error("--top-k deve ser positivo")
    if args.config is not None and args.top_k != 1:
        parser.error("--config avalia um único checkpoint; use --top-k 1")
    if args.trial_number is not None and (args.config is None or args.trial_number < 0):
        parser.error("--trial-number exige --config e um número não negativo")
    main(args.baseline, args.top_k, args.checkpoint, args.config, args.weights,
         args.trial_number, args.wandb_mode)
