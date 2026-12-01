# =============================================================================
# Colab Pro all-in-one runner for TabPFN v2 (W&B + Baseline + Optuna + Test)
# Runtime: select GPU (L4 or A100 recommended; T4 also works)
# =============================================================================
import os
import shutil
import subprocess
import sys
from pathlib import Path

# --- Config ---
REPO_URL = "https://github.com/giovanna-bardi12/IF702-Previsao-de-churn.git"
BRANCH = "TabPFN"
REPO_DIR = Path("/content/IF702-Previsao-de-churn")
DRIVE_BACKUP_DIR = Path("/content/drive/MyDrive/tabpfn_churn_results")
ARMS = ["raw", "processed", "raw_natural"]  # raw_natural needs split_data(..., oversample=False) fixed
N_TRIALS = 30
N_SEEDS = 5
TOP_K = 5
REFIT_TRAINVAL = True


def run(cmd, cwd=None):
    print(f"\n>>> {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=cwd)


# 1) Check GPU
run("nvidia-smi")
import torch
print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "No GPU detected! Switch Colab runtime to GPU (L4 / A100 / T4)."

# 2) Mount Google Drive (for persisting DB & test_results in case of disconnect)
try:
    from google.colab import drive
    drive.mount("/content/drive")
    DRIVE_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    USE_DRIVE = True
except Exception as e:
    print(f"Skipping Drive mount: {e}")
    USE_DRIVE = False

# 3) Clone repo & checkout TabPFN branch
if not REPO_DIR.exists():
    run(f"git clone -b {BRANCH} {REPO_URL} {REPO_DIR}")
else:
    run(f"git fetch origin && git checkout {BRANCH} && git pull origin {BRANCH}", cwd=REPO_DIR)

# Restore existing Optuna DB from Drive if resuming after a disconnect
db_local = REPO_DIR / "tabpfn_v2" / "churn_tabpfn_optuna.db"
db_drive = DRIVE_BACKUP_DIR / "churn_tabpfn_optuna.db"
if USE_DRIVE and db_drive.exists() and not db_local.exists():
    shutil.copy2(db_drive, db_local)
    print(f"Restored Optuna DB from {db_drive}")

# 4) Install only what TabPFN v2 needs (fast on Colab)
run("pip install -q tabpfn optuna wandb scikit-learn pandas matplotlib scipy")

# 5) Login to W&B (uses Colab Secret 'WANDB_API_KEY' if set, else interactive prompt)
import wandb
api_key = os.environ.get("WANDB_API_KEY")
if not api_key:
    try:
        from google.colab import userdata
        api_key = userdata.get("WANDB_API_KEY")
    except Exception:
        api_key = None

if api_key:
    os.environ["WANDB_API_KEY"] = api_key
    wandb.login(key=api_key)
else:
    wandb.login()

# 6) Prepare train/val/test CSV splits
os.environ["MPLBACKEND"] = "Agg"
os.environ["PYTHONUNBUFFERED"] = "1"
run(f"{sys.executable} -m src.prepare_data", cwd=REPO_DIR)


# Helper to sync outputs to Google Drive after each arm
def backup_to_drive():
    if not USE_DRIVE:
        return
    tabpfn_dir = REPO_DIR / "tabpfn_v2"
    if db_local.exists():
        shutil.copy2(db_local, DRIVE_BACKUP_DIR / "churn_tabpfn_optuna.db")
    for sub in ("baseline", "test_results"):
        src = tabpfn_dir / sub
        if src.exists():
            shutil.copytree(src, DRIVE_BACKUP_DIR / sub, dirs_exist_ok=True)
    print(f"Backed up results to {DRIVE_BACKUP_DIR}", flush=True)


# 7) Run baseline -> test(baseline) -> optuna -> test(top-k) for each arm
refit_flag = "--refit-trainval" if REFIT_TRAINVAL else ""
for arm in ARMS:
    print(f"\n==================== ARM: {arm} ====================", flush=True)
    try:
        run(f"{sys.executable} -m tabpfn_v2.tabpfn_train_baseline --arm {arm}", cwd=REPO_DIR)
        run(f"{sys.executable} -m tabpfn_v2.tabpfn_test --arm {arm} --baseline --n-seeds {N_SEEDS} {refit_flag}", cwd=REPO_DIR)
        run(f"{sys.executable} -m tabpfn_v2.tabpfn_train --arm {arm} --trials {N_TRIALS}", cwd=REPO_DIR)
        run(f"{sys.executable} -m tabpfn_v2.tabpfn_test --arm {arm} --top-k {TOP_K} --n-seeds {N_SEEDS} {refit_flag}", cwd=REPO_DIR)
        backup_to_drive()
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] Arm '{arm}' failed (exit {e.returncode}). Continuing to next arm...", flush=True)
        backup_to_drive()

print("\nDone! Results are in tabpfn_v2/test_results/ (and backed up to Drive).")
