import sys
from pathlib import Path
import random
import optuna
import os
from optuna.samplers import TPESampler
# kan/ fica dentro do projeto: coloca a raiz no sys.path para o "from src..." funcionar
MODEL_DIR = Path(__file__).resolve().parent    
PROJECT_ROOT = MODEL_DIR.parent                  
sys.path.insert(0, str(PROJECT_ROOT))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import wandb
from src.data_loader import get_dataloaders
from src.metrics import METRIC_NAMES, calculate_metrics, plot_confusion_matrix_figure
from xgboost import XGBClassifier

SEED = 42



N_TRIALS  = 134
OBJECTIVE_METRIC = "ks"
VARIATION = "missing_encode_normalize"
STUDY_NAME = f"xgboost-churn-{OBJECTIVE_METRIC}"
STORAGE = f"sqlite:///{MODEL_DIR/'churn_optuna.db'}"

def _rel(path):
    return os.path.relpath(path,MODEL_DIR)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

def load_arrays(train_loader, val_loader):
    X_train = train_loader.dataset.tensors[0].numpy()
    y_train = train_loader.dataset.tensors[1].numpy().astype(int)
    X_val = val_loader.dataset.tensors[0].numpy()
    y_val = val_loader.dataset.tensors[1].numpy().astype(int)
    return X_train, y_train, X_val, y_val

def objective(trial):

    params ={
        "max_depth":trial.suggest_int("max_depth", 3, 10),
        "n_estimators":trial.suggest_int("n_estimators",50 ,500, step = 50),
        "min_child_weight":trial.suggest_int("min_child_weight",1,10),
        "learning_rate":trial.suggest_float("learning_rate", 1e-3, 0.3,log=True),
        "subsample":trial.suggest_float("subsample", 0.5,1.0),
        "colsample_bytree":trial.suggest_float("colsample_bytree",0.5,1.0),
        "gamma":trial.suggest_float("gamma",0,5),
        "reg_lambda":trial.suggest_float("reg_lambda",0.1,10.0, log=True),
        "random_state":SEED
    }
    train_loader, val_loader, _ = get_dataloaders()
    X_train, y_train, X_val, y_val = load_arrays(train_loader, val_loader)
    input_dim = train_loader.dataset.tensors[0].shape[1]

    
    run = wandb.init(
         entity="zovkar-ufpe",
        project="IF702-Projeto-Final",
        name=f"XGBoost_trial-{trial.number}_lr-{params['learning_rate']:.4f}",
        group="XGBoost_optimization",
        config={**trial.params, "variation": VARIATION, "input_dim": input_dim, "seed":SEED},
        dir=str(MODEL_DIR),
        reinit=True,
    )

    model = XGBClassifier(**params)
    model.fit(X_train, y_train)
    val_probs = model.predict_proba(X_val)[:, 1]

    metrics = calculate_metrics(y_val, val_probs,)

    model_path = os.path.join(run.dir ,f"best_ks_xgboost_trial_{trial.number}.json")
    model.save_model(model_path)

    fig = plot_confusion_matrix_figure(metrics["confusion_matrix"])
    wandb.log({"confusion_matrix_img": wandb.Image(fig)})
    plt.close(fig)
    wandb.summary.update({f"val_{k}":metrics[k] for k in METRIC_NAMES})
    wandb.save(model_path, base_path=run.dir)

    trial.set_user_attr("model_path", _rel(model_path))
    trial.set_user_attr("input_dim", input_dim)
    for k in METRIC_NAMES:
        trial.set_user_attr(f"val_{k}", float(metrics[k]))

    wandb.finish()
    return float(metrics[OBJECTIVE_METRIC])

    
    
if __name__ == "__main__":
    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=STORAGE,
        direction="maximize", # maximize ks
        sampler=optuna.samplers.TPESampler(seed=SEED),
        load_if_exists=True,
    )
    study.optimize(objective, n_trials=N_TRIALS)

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    top_5 = sorted(completed, key=lambda t: t.value, reverse=True)[:5]

    print(f"\n================ TOP {len(top_5)} MELHORES MODELOS (validação) ================\n")
    for rank, trial in enumerate(top_5, 1):
        print(f"--- Top {rank} (Trial #{trial.number}) ---")
        for k in METRIC_NAMES:
            print(f"Val {k}: {trial.user_attrs[f'val_{k}']:.4f}")
        print("Hyperparameters:")
        for param, val in trial.params.items():
            print(f"  - {param}: {val}")
        print("-" * 50 + "\n")