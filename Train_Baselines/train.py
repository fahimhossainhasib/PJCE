"""Fit baselines, search FH-DES settings on internal validation, and export predictions."""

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

# Reusable numerical functions and published method implementations.
from Train_PJCE.train import load_bundle, fit_scaler, train_neural_model, save_predictions, require_cpu_checkpoint
from pjce_thesis.metrics import classification
from pjce_thesis.baselines.chains import CHADE, fusion
from pjce_thesis.baselines.pairwise import fit, score
from pjce_thesis.baselines.reference import run as fit_reference_method

# src/pjce_thesis/baselines/runner.py
"""Portable frozen-logit baselines; reference-based kernels are in meta.py/geometry.py."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.multioutput import ClassifierChain
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score


# Fit the requested non-neural baseline using the eligible rows and export its development/test predictions.
def evaluate(bundle, method, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    data = load_bundle(bundle)
    input_scaler = fit_scaler(data)
    fitting_indices = data["fit"]
    expert_logits = data["train_logits"]
    expert_correctness = (
        expert_logits.argmax(-1) == data["train_labels"][:, None]
    ).astype(int)
    flat_logits = np.asfortranarray(expert_logits.reshape(-1, 12), dtype=np.float32)
    scaled_training_logits = input_scaler.transform(flat_logits).astype(np.float32)
    fitted_model = None
    if method == "chade":
        fitted_model = CHADE().fit(
            scaled_training_logits[fitting_indices], expert_correctness[fitting_indices]
        )
    elif method == "echade":
        orders = []
        order_generator = np.random.default_rng(np.random.SeedSequence(42).spawn(2)[0])
        while len(orders) < 10:
            expert_order = order_generator.permutation(4).tolist()
            if expert_order not in orders:
                orders.append(expert_order)
        bootstrap_generator = np.random.default_rng(
            np.random.SeedSequence(42).spawn(2)[1]
        )
        fitted_model = []
        for expert_order in orders:
            bootstrap_indices = fitting_indices[
                bootstrap_generator.integers(
                    0, len(fitting_indices), size=len(fitting_indices)
                )
            ]
            fitted_model.append(
                ClassifierChain(
                    DecisionTreeClassifier(random_state=42), order=expert_order
                ).fit(
                    scaled_training_logits[bootstrap_indices],
                    expert_correctness[bootstrap_indices],
                )
            )
    elif method in ("pa", "pp"):
        fitted_model = [
            fit(
                expert_logits[
                    fitting_indices[data["folds"][fitting_indices] == expert_set]
                ].argmax(-1),
                data["train_labels"][
                    fitting_indices[data["folds"][fitting_indices] == expert_set]
                ],
            )
            for expert_set in range(3)
        ]
    elif method not in ("uniform", "static"):
        raise ValueError(method)
    if method == "static":
        expert_probabilities = softmax(data["dev_logits"].astype(float), -1)
        weights = []
        for expert_set in range(3):
            expert_scores = np.array(
                [
                    f1_score(
                        data["dev_labels"],
                        expert_probabilities[expert_set, :, expert_index].argmax(-1),
                        labels=[0, 1, 2],
                        average="macro",
                        zero_division=0,
                    )
                    for expert_index in range(4)
                ]
            )
            weights.append(
                expert_scores / expert_scores.sum()
                if expert_scores.sum() > 0
                else np.full(4, 0.25)
            )
        weights = np.asarray(weights)
    result = {}
    for partition in ["dev", "test"]:
        expert_logits = data[partition + "_logits"]
        expert_probabilities = softmax(expert_logits.astype(float), -1)
        if method == "uniform":
            final_class_scores = expert_probabilities.mean(-2).mean(0)
        elif method == "static":
            final_class_scores = (
                (expert_probabilities * weights[:, None, :, None]).sum(-2).mean(0)
            )
        elif method in ("pa", "pp"):
            final_class_scores = np.stack(
                [
                    score(
                        fitted_model[expert_set_index],
                        expert_logits[expert_set_index].argmax(-1),
                        method.upper(),
                    )
                    for expert_set_index in range(3)
                ]
            ).mean(0)
        else:
            scaled_query_logits = (
                (expert_logits.reshape(-1, 12).astype(np.float32) - input_scaler.mean_)
                / input_scaler.scale_
            ).astype(np.float32)
            selected = (
                fitted_model.select(scaled_query_logits)
                if method == "chade"
                else np.stack(
                    [chain.predict(scaled_query_logits) for chain in fitted_model]
                ).mean(0)
                >= 0.5
            )
            final_class_scores, _ = fusion(
                expert_probabilities, selected.reshape(*expert_logits.shape[:2], 4)
            )
        result[partition + "_distribution"] = final_class_scores
        result[partition + "_predictions"] = final_class_scores.argmax(-1)
        result[partition + "_labels"] = data[partition + "_labels"]
        print(
            partition,
            classification(data[partition + "_labels"], final_class_scores.argmax(-1)),
            flush=True,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **result)


import json


# Read internal-validation results, require the full grid and all three seeds, then select by mean macro-F1. Break exact ties using smaller theta, then smaller mu.
def select_fhdes_parameters(grid_directory, selection_path):
    if selection_path.exists():
        raise FileExistsError(selection_path)
    files = list(grid_directory.glob("**/tuning/*/*/*/*/*/metrics.csv"))
    if not files:
        raise RuntimeError("No tuning metrics found")
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if not d.partition.eq("validation").all():
        raise ValueError("Only internal validation may select parameters")
    key = ["dataset", "representation", "variant", "theta", "mu"]
    if d.duplicated(key + ["seed"]).any():
        raise ValueError("Duplicate candidate/seed records")
    for _, g in d.groupby(key):
        if set(g.seed) != {1, 42, 2026}:
            raise ValueError("Each candidate requires all three seeds")
    for _, g in d.groupby(["dataset", "representation", "variant"]):
        if (
            set(g.theta) != {0.1, 0.25, 0.5, 0.75, 1.0}
            or set(g.mu) != {0.8, 0.9, 0.95, 0.99, 1.0}
            or len(g) != 75
        ):
            raise ValueError("Incomplete 25-combination grid")
    m = d.groupby(key, as_index=False).macro_f1.mean()
    rows = []
    for _, g in m.groupby(["dataset", "representation", "variant"]):
        row = (
            g.sort_values(["macro_f1", "theta", "mu"], ascending=[False, True, True])
            .iloc[0]
            .to_dict()
        )
        row["validation_macro_f1"] = row.pop("macro_f1")
        rows.append(row)
    selection_path.parent.mkdir(parents=True, exist_ok=True)
    selection_path.write_text(json.dumps(rows, indent=2) + "\n")
    print(selection_path)




# Train stacking and the other baselines, search FH-DES parameters on internal validation and evaluate the selected settings.
def run_baselines():
    import torch

    torch.set_num_threads(1)
    for dataset in DATASETS:
        for seed in SEEDS:
            data_path = WORK / "inputs" / dataset / str(seed) / "inputs.npz"
            model_directory = WORK / "neural" / dataset / str(seed) / "stacking"
            require_cpu_checkpoint(model_directory)
            if not (model_directory / "model.pt").exists():
                train_neural_model(
                    data_path,
                    PROJECT / "configs/final.json",
                    "stacking",
                    model_directory,
                )
            for partition in ["dev", "test"]:
                save_predictions(
                    data_path,
                    model_directory,
                    "stacking",
                    partition,
                    model_directory / (partition + ".npz"),
                )
            for method in ["uniform", "static", "pa", "pp", "chade", "echade"]:
                output_path = (
                    WORK / "baselines" / dataset / str(seed) / (method + ".npz")
                )
                if not output_path.exists():
                    evaluate(data_path, method, output_path)

    for dataset in DATASETS:
        for representation in ["tfidf", "meanpool"]:
            for seed in SEEDS:
                data_path = WORK / "inputs" / dataset / str(seed) / "inputs.npz"
                output_directory = (
                    WORK / "reference/metades" / dataset / str(seed) / representation
                )
                if not (output_directory / "predictions.npz").exists():
                    fit_reference_method(
                        data_path,
                        "metades",
                        representation,
                        dataset,
                        seed,
                        output_directory,
                        WORK / "reference_cache",
                        PROJECT / "third_party",
                    )
                for variant in ["M", "C"]:
                    for theta in [0.10, 0.25, 0.50, 0.75, 1.00]:
                        output_directory = (
                            WORK
                            / "reference/grid"
                            / f"{dataset}_{representation}_{variant}_{seed}_{theta}"
                        )
                        completed = (
                            output_directory
                            / "tuning"
                            / dataset
                            / representation
                            / variant
                            / str(seed)
                            / str(theta)
                            / "complete.json"
                        )
                        if not completed.exists():
                            fit_reference_method(
                                data_path,
                                "fhdes",
                                representation,
                                dataset,
                                seed,
                                output_directory,
                                WORK / "reference_cache",
                                PROJECT / "third_party",
                                variant,
                                theta,
                                mode="tuning",
                            )

    selection_path = WORK / "reference/selection.json"
    if not selection_path.exists():
        select_fhdes_parameters(WORK / "reference/grid", selection_path)

    for setting in json.loads(selection_path.read_text()):
        dataset = setting["dataset"]
        representation = setting["representation"]
        variant = setting["variant"]
        theta = setting["theta"]
        mu = setting["mu"]
        for seed in SEEDS:
            data_path = WORK / "inputs" / dataset / str(seed) / "inputs.npz"
            output_directory = (
                WORK
                / "reference/fhdes"
                / dataset
                / str(seed)
                / representation
                / variant
            )
            completed = (
                output_directory
                / "evaluation"
                / dataset
                / representation
                / variant
                / str(seed)
                / str(theta)
                / "complete.json"
            )
            if not completed.exists():
                fit_reference_method(
                    data_path,
                    "fhdes",
                    representation,
                    dataset,
                    seed,
                    output_directory,
                    WORK / "reference_cache",
                    PROJECT / "third_party",
                    variant,
                    theta,
                    mu,
                )


if __name__ == "__main__":
    run_baselines()
