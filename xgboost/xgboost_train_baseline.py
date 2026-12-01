import sys
import json
from pathlib import Path
import random
# kan/ fica dentro do projeto: coloca a raiz no sys.path para o "from src..." funcionar
MODEL_DIR = Path(__file__).resolve().parent    
PROJECT_ROOT = MODEL_DIR.parent                  
sys.path.insert(0, str(PROJECT_ROOT))
import numpy as np
import matplotlib.pyplot as plt
import wandb
from src.data_loader import get_dataloaders
from src.metrics import METRIC_NAMES, calculate_metrics, plot_confusion_matrix_figure
from xgboost import XGBClassifier

SEED = 42

BASELINE_PARAMS = {
    "n_estimators": 100 ,
    "max_depth": 6 ,
    "learning_rate": 0.1 ,
    "subsample": 1.0 ,
    "colsample_bytree": 1.0,
    "random_state": 42,
}

VARIATION = "missing_encode_normalize"
BASELINE_DIR = MODEL_DIR / "baseline"
CONFIG_PATH = BASELINE_DIR/ "config.json"
MODEL_PATH = BASELINE_DIR/ "model.json"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

def main():
    set_seed(SEED)
    BASELINE_DIR.mkdir(exist_ok=True)
    p = BASELINE_PARAMS

    train_loader, val_loader, _ = get_dataloaders()
    input_dim = train_loader.dataset.tensors[0].shape[1]

    X_train = train_loader.dataset.tensors[0].numpy()
    y_train = train_loader.dataset.tensors[1].numpy().astype(int)
    X_val = val_loader.dataset.tensors[0].numpy()
    y_val = val_loader.dataset.tensors[1].numpy().astype(int)


    
    run = wandb.init(
        entity="zovkar-ufpe",
        project="IF702-Projeto-Final",
        name="XGBoost_baseline",
        group="XGBoost_baseline",
        config={**p, "variation": VARIATION, "input_dim": input_dim, "seed": SEED},
        dir=str(MODEL_DIR),
    )

    model = XGBClassifier(**p)
    model.fit(X_train, y_train)
    print(model.predict_proba(X_val).shape)
    val_probs = model.predict_proba(X_val)[:, 1]

    metrics = calculate_metrics(y_val, val_probs,)

    model.save_model(str(MODEL_PATH))
    fig = plot_confusion_matrix_figure(metrics["confusion_matrix"])
    wandb.log({"confusion_matrix_img": wandb.Image(fig)})
    plt.close(fig)

    wandb.summary.update({
        f"val_{k}":metrics[k] for k in METRIC_NAMES
    })

    wandb.save(str(MODEL_PATH), base_path=str(MODEL_DIR))
    config = {
            "params": p,
            "seed": SEED,
            "variation": VARIATION,
            "input_dim": input_dim,
            "val_metrics": {k:float(metrics[k]) for k in METRIC_NAMES}
        }

    CONFIG_PATH.write_text(json.dumps(config, indent=2))

    print("\n================ XGBOOST BASELINE (validação) ================")
    print(f"Árvores (n_estimators): {p['n_estimators']} | Profundidade máxima: {p['max_depth']}")
    for k in METRIC_NAMES:
        print(f"Val {k}: {metrics[k]:.4f}")
    print(f"\nModelo e config salvos em {BASELINE_DIR}")
    print("Para avaliar no teste: python xgboost/xgboost_test.py --baseline")

    wandb.finish()
    
if __name__ == "__main__":
    main()