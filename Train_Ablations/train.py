"""Train the binary-pair and global correctness controls for A1–A4."""

# Locate the project and choose where new results will be saved.
from pathlib import Path
import os
import sys

if "__file__" in globals():
    PROJECT = Path(__file__).resolve().parents[1]
else:
    PROJECT = Path.cwd().resolve()

if not (PROJECT / "configs/final.json").exists():
    raise FileNotFoundError("The project configuration configs/final.json is missing.")

sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "src"))
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["MPLCONFIGDIR"] = str(PROJECT / "Environment/matplotlib")
os.environ["TORCH_HOME"] = str(PROJECT / "Environment/torch")
os.environ["NUMBA_CACHE_DIR"] = str(PROJECT / "Environment/numba_cache")
os.environ["XDG_CACHE_HOME"] = str(PROJECT / "Environment/cache")

for variable in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[variable] = "1"

WORK = PROJECT / "Outputs"
DATASETS = ["sentnob", "BSC"]
SEEDS = [1, 42, 2026]

# The training loop and network definitions are in train_pjce.py.
# Importing this file defines the functions; it does not start training.
from Train_PJCE.train import train_neural_model, save_predictions, require_cpu_checkpoint
import torch


# Train the binary-pair, global625 and global623 controls used in A2–A4.
def run_ablations():
    torch.set_num_threads(1)
    for dataset in DATASETS:
        for seed in SEEDS:
            data_path = WORK / "inputs" / dataset / str(seed) / "inputs.npz"
            for model_name in ["global625", "binary_pairs", "global623"]:
                model_directory = WORK / "neural" / dataset / str(seed) / model_name
                require_cpu_checkpoint(model_directory)
                if not (model_directory / "model.pt").exists():
                    train_neural_model(
                        data_path,
                        PROJECT / "configs/final.json",
                        model_name,
                        model_directory,
                    )
                for partition in ["dev", "test"]:
                    save_predictions(
                        data_path,
                        model_directory,
                        model_name,
                        partition,
                        model_directory / (partition + ".npz"),
                    )


if __name__ == "__main__":
    run_ablations()
