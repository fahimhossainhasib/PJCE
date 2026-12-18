"""PJCE: data loading, targets, networks, training and prediction in reading order.

Read from top to bottom. The final function runs the workflow.
"""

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
# src/pjce_thesis/data.py
"""Portable NPZ input schema and fit-only preprocessing."""
import unicodedata
import numpy as np
from sklearn.preprocessing import StandardScaler


# Convert a text to its exact normalized matching key: Unicode NFKC plus collapsed whitespace.
def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", str(text)).split())


# Read aligned expert logits, labels and the recorded fit/validation indices. Check shapes and split separation.
def load_bundle(path):
    with np.load(path, allow_pickle=False) as archive:
        d = {k: archive[k] for k in archive.files}
    n = len(d["train_labels"])
    fit = d["fit"]
    hold = d["holdout"]
    if not np.array_equal(np.sort(np.r_[fit, hold]), np.arange(n)):
        raise ValueError("Fit and validation must partition training rows exactly once")
    if set(d["train_texts"][fit]) & set(d["train_texts"][hold]):
        raise ValueError("Normalized text overlap between fitting and validation")
    for part in ("train", "dev", "test"):
        z = d[part + "_logits"]
        y = d[part + "_labels"]
        if (
            z.shape[-2:] != (4, 3)
            or not np.isfinite(z).all()
            or (not np.isin(y, [0, 1, 2]).all())
        ):
            raise ValueError("Invalid aligned expert data: " + part)
    return d


# Fit input means and standard deviations using fitting rows only. Held-out and evaluation rows do not determine these statistics.
def fit_scaler(d):
    x = np.asfortranarray(d["train_logits"].reshape(-1, 12), dtype=np.float32)
    return StandardScaler().fit(np.asfortranarray(x[d["fit"]]))


# src/pjce_thesis/models.py
"""Checkpoint-compatible networks, extracted from the final experiment definition."""
import torch
from torch import nn


# Define a network with twelve inputs, two hidden layers, SiLU activations and dropout. The output size depends on the experiment.
class Network(nn.Module):

    def __init__(self, width=250, outputs=4, layers=2):
        super().__init__()
        torch.manual_seed(42)
        blocks, previous = ([], 12)
        for _ in range(layers):
            blocks.extend([nn.Linear(previous, width), nn.SiLU(), nn.Dropout(0.1)])
            previous = width
        blocks.append(nn.Linear(previous, outputs))
        self.net = nn.Sequential(*blocks)

    def forward(self, inputs):
        return self.net(inputs)


# Count weights and biases in the neural architecture.
def parameter_count(width, outputs, layers=2, members=1):
    return members * (
        13 * width + (layers - 1) * (width * width + width) + (width + 1) * outputs
    )


# Rebuild the neural networks and load their saved weights for prediction.
def load_networks(checkpoint, outputs):
    networks = []
    for state in checkpoint["states"]:
        model = Network(checkpoint["width"], outputs, checkpoint.get("layers", 2))
        model.load_state_dict(state)
        networks.append(model.eval())
    return networks


# src/pjce_thesis/fusion.py
"""Final ordinary-average PJCE inference; no historical maximum aggregation."""
from itertools import combinations
import numpy as np
from scipy.special import softmax, expit
import torch

PAIRS = tuple(combinations(range(4), 2))


# If two experts agree, keep only both-correct and both-wrong outcomes. If they disagree, remove both-correct. Renormalize the remaining probability mass.
def constrain(raw, expert_probabilities):
    predictions = expert_probabilities.argmax(-1)
    same = np.stack([predictions[..., i] == predictions[..., j] for i, j in PAIRS], -1)
    mask = np.where(same[..., None], [1, 0, 0, 1], [0, 1, 1, 1])
    masked = raw * mask
    total = masked.sum(-1, keepdims=True)
    return np.divide(
        masked, total, out=mask / mask.sum(-1, keepdims=True), where=total > 0
    )


# For each pair, add the joint outcomes in which each expert is correct. Each expert receives three estimates, one from each partner.
def marginal_estimates(q):
    values = [[] for _ in range(4)]
    for k, (i, j) in enumerate(PAIRS):
        values[i].append(q[..., k, 0] + q[..., k, 1])
        values[j].append(q[..., k, 0] + q[..., k, 2])
    return np.stack([np.stack(v, -1) for v in values], -2)


# Normalize the four correctness scores into weights, combine the experts within each set, then average the three sets.
def weighted_fusion(scores, probabilities):
    total = scores.sum(-1, keepdims=True)
    weights = np.divide(scores, total, out=np.full_like(scores, 0.25), where=total > 0)
    return (probabilities * weights[..., None]).sum(-2).mean(0)


# Standardize the logits, run the trained networks, apply the selected prediction rule and return the final sentiment scores.
@torch.inference_mode()
def predict(checkpoint, logits, mean, scale, kind="pjce", masked=True, networks=None):
    """logits shape: (expert_sets, texts, 4 experts, 3 classes)."""
    logits = np.asarray(logits)
    if logits.ndim != 4 or logits.shape[-2:] != (4, 3):
        raise ValueError("Expected logits shaped (sets, texts, 4, 3)")
    probabilities = softmax(logits.astype(float), -1)
    x = ((logits.reshape(-1, 12).astype(np.float32) - mean) / scale).astype(np.float32)
    outputs = 3 if kind == "stacking" else 2 if kind == "binary_pairs" else 4
    values = []
    for model in load_networks(checkpoint, outputs) if networks is None else networks:
        values.append(
            np.concatenate(
                [
                    model(torch.from_numpy(x[k : k + 2048])).numpy()
                    for k in range(0, len(x), 2048)
                ]
            )
        )
    shape = logits.shape[:2]
    if kind == "stacking":
        return softmax(values[0], -1).reshape(*shape, 3).mean(0)
    if kind == "pjce":
        q = (
            np.stack([softmax(v, -1) for v in values], 1)
            .reshape(*shape, 6, 4)
            .astype(float)
        )
        if masked:
            q = constrain(q, probabilities)
        scores = marginal_estimates(q).mean(-1)
    elif kind == "binary_pairs":
        q = np.stack([expit(v).astype(float) for v in values], 1).reshape(*shape, 6, 2)
        scores = np.zeros((*shape, 4))
        for k, (i, j) in enumerate(PAIRS):
            scores[..., i] += q[..., k, 0] / 3
            scores[..., j] += q[..., k, 1] / 3
    elif kind in ("global625", "global623"):
        scores = expit(values[0]).astype(float).reshape(*shape, 4)
    else:
        raise ValueError(kind)
    return weighted_fusion(scores, probabilities)


# src/pjce_thesis/training.py
"""Refactored final neural training; outputs always go to a new user-specified directory."""
import copy, json
from pathlib import Path
import numpy as np
import torch


# Train each network on fitting rows. Evaluate held-out loss after every epoch and save the best checkpoint. The loop below shows every update.
def train_neural_model(bundle, config, kind, destination, device="cpu"):
    """Train PJCE, stacking, or a correctness control and save its best weights.

    `fit` rows update network weights. `holdout` rows choose the checkpoint.
    PJCE trains one network for each of the six expert pairs.
    """
    torch.set_num_threads(1)
    if device not in ("cpu", "cuda"):
        raise ValueError("Training device must be cpu or cuda.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError("Choose a new output directory.")

    # Read the aligned expert outputs and the experiment settings.
    data = load_bundle(bundle)
    settings = json.loads(Path(config).read_text())
    architecture = settings["models"][kind]
    fit_indices = data["fit"]
    validation_indices = data["holdout"]

    # Flatten four sets of three logits into twelve input numbers per text.
    raw_inputs = np.asfortranarray(
        data["train_logits"].reshape(-1, 12), dtype=np.float32
    )

    # Calculate the mean and scale from fitting rows only.
    scaler = fit_scaler(data)

    # Preserve the numerical preprocessing path used by each original control.
    if kind in ("binary_pairs", "global623"):
        all_inputs = scaler.transform(raw_inputs).astype(np.float32)
        training_inputs = torch.from_numpy(all_inputs[fit_indices]).to(device)
        validation_inputs = torch.from_numpy(all_inputs[validation_indices]).to(device)
    else:
        fitting_rows = np.asfortranarray(raw_inputs[fit_indices])
        training_inputs = torch.from_numpy(
            scaler.transform(fitting_rows).astype(np.float32)
        )
        validation_inputs = torch.from_numpy(
            ((raw_inputs[validation_indices] - scaler.mean_) / scaler.scale_).astype(
                np.float32
            )
        )

    training_inputs = training_inputs.to(device)
    validation_inputs = validation_inputs.to(device)

    # Correctness is 1 when an expert predicts the gold sentiment label.
    expert_predictions = data["train_logits"].argmax(axis=-1)
    gold_labels = data["train_labels"]
    expert_correctness = (expert_predictions == gold_labels[:, None]).astype(np.float32)

    if kind in ("pjce", "binary_pairs"):
        expert_pairs = PAIRS
    else:
        expert_pairs = [None]

    best_states = []
    training_logs = []

    for expert_pair in expert_pairs:
        # Network initialization resets the model seed to 42.
        model = Network(architecture["width"], architecture["outputs"], layers=architecture.get("layers", 2)).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=settings["learning_rate"],
            weight_decay=settings["weight_decay"],
        )
        shuffle_generator = np.random.default_rng(settings["model_seed"])

        # Select the target appropriate to this experiment.
        if kind == "stacking":
            all_targets = gold_labels
            categorical = True
        elif kind == "pjce":
            first_expert, second_expert = expert_pair
            first_correct = expert_correctness[:, first_expert] > 0
            second_correct = expert_correctness[:, second_expert] > 0
            all_targets = np.empty(len(gold_labels), dtype=np.int64)
            all_targets[first_correct & second_correct] = 0  # Both correct.
            all_targets[first_correct & ~second_correct] = 1  # First only.
            all_targets[~first_correct & second_correct] = 2  # Second only.
            all_targets[~first_correct & ~second_correct] = 3  # Neither.
            categorical = True
        else:
            if expert_pair is None:
                all_targets = expert_correctness
            else:
                all_targets = expert_correctness[:, list(expert_pair)]
            categorical = False

        if categorical:
            target_type = torch.long
            loss_function = torch.nn.functional.cross_entropy
        else:
            target_type = torch.float32
            loss_function = torch.nn.functional.binary_cross_entropy_with_logits

        training_targets = torch.tensor(all_targets[fit_indices], dtype=target_type, device=device)
        validation_targets = torch.tensor(
            all_targets[validation_indices], dtype=target_type, device=device
        )

        best_validation_loss = float("inf")
        epochs_without_improvement = 0
        history = []

        for epoch in range(1, settings["maximum_epochs"] + 1):
            # Enable dropout and shuffle the fitting rows for this epoch.
            model.train()
            row_order = shuffle_generator.permutation(len(training_inputs))

            for batch_start in range(0, len(row_order), settings["batch_size"]):
                batch_end = batch_start + settings["batch_size"]
                batch_indices = row_order[batch_start:batch_end]
                batch_inputs = training_inputs[batch_indices]
                batch_targets = training_targets[batch_indices]

                optimizer.zero_grad()
                output_logits = model(batch_inputs)
                training_loss = loss_function(output_logits, batch_targets)
                if not torch.isfinite(training_loss):
                    raise ValueError("Non-finite training loss.")

                # Compute gradients, limit their magnitude, and update weights.
                training_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), settings["gradient_clip"]
                )
                optimizer.step()

            # Disable dropout and measure loss on the held-out rows.
            model.eval()
            with torch.inference_mode():
                validation_outputs = model(validation_inputs)
                validation_loss = loss_function(
                    validation_outputs, validation_targets
                ).item()

            if not np.isfinite(validation_loss):
                raise ValueError("Non-finite validation loss.")
            history.append(validation_loss)

            # Keep the weights only when validation loss improves enough.
            improvement_limit = best_validation_loss - settings["minimum_improvement"]
            if validation_loss < improvement_limit:
                best_validation_loss = validation_loss
                best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
                best_epoch = epoch
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= settings["patience"]:
                break

        best_states.append(best_state)
        training_logs.append(
            {
                "pair": expert_pair,
                "best_epoch": best_epoch,
                "epochs": epoch,
                "validation_loss": best_validation_loss,
                "history": history,
            }
        )
        print(kind, expert_pair, "best epoch", best_epoch, flush=True)

    actual_parameters = parameter_count(
        architecture["width"], architecture["outputs"], layers=architecture.get("layers", 2), members=len(expert_pairs)
    )
    if architecture["parameters"] and actual_parameters != architecture["parameters"]:
        raise ValueError("Configured parameter count does not match architecture.")

    # Save enough information to rebuild the networks and standardize new inputs.
    destination.mkdir(parents=True)
    checkpoint = {
        "states": best_states,
        "logs": training_logs,
        "width": architecture["width"],
        "layers": architecture.get("layers", 2),
        "kind": kind,
        "parameters": actual_parameters,
        "complete": True,
        "training_device": device,
        "training_precision": "float32",
    }
    torch.save(checkpoint, destination / "model.pt")
    np.savez(
        destination / "preprocessing.npz",
        mean=scaler.mean_,
        scale=scaler.scale_,
        fit=fit_indices,
        holdout=validation_indices,
    )
    (destination / "config.json").write_text(json.dumps(settings, indent=2) + "\n")


# Save the class scores, final labels and gold labels for evaluation.


# Read the saved model and preprocessing, predict the requested partition and save scores, predicted labels and gold labels.
def save_predictions(
    data_path, model_directory, model_name, partition, output_path, masked=True
):
    if output_path.exists():
        print("Using saved predictions:", output_path)
        return

    data = load_bundle(data_path)
    with np.load(model_directory / "preprocessing.npz") as preprocessing:
        mean = preprocessing["mean"]
        scale = preprocessing["scale"]

    checkpoint = torch.load(
        model_directory / "model.pt", map_location="cpu", weights_only=True
    )
    class_scores = predict(
        checkpoint,
        data[partition + "_logits"],
        mean,
        scale,
        kind=model_name,
        masked=masked,
    )
    predictions = class_scores.argmax(axis=1)
    np.savez_compressed(
        output_path,
        distribution=class_scores,
        predictions=predictions,
        labels=data[partition + "_labels"],
    )
    print("Saved:", output_path)


def require_cpu_checkpoint(model_directory):
    """Prevent a CPU reproduction from silently reusing a CUDA fit."""
    path = Path(model_directory) / 'model.pt'
    if path.exists():
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if saved.get('training_device', 'cpu') != 'cpu':
            raise RuntimeError('Existing GPU checkpoint: ' + str(path) + '. Use a clean output folder for CPU reproduction.')


# Train a neural model if its checkpoint is missing, then export development/test predictions. PJCE also exports predictions without masking.
def train_and_predict(data_path, model_directory, model_name):
    require_cpu_checkpoint(model_directory)
    if not (model_directory / "model.pt").exists():
        train_neural_model(
            data_path, PROJECT / "configs/final.json", model_name, model_directory
        )
    else:
        print("Using saved model:", model_directory)

    for partition in ["dev", "test"]:
        save_predictions(
            data_path,
            model_directory,
            model_name,
            partition,
            model_directory / (partition + ".npz"),
        )

    if model_name == "pjce":
        save_predictions(
            data_path,
            model_directory,
            model_name,
            "test",
            model_directory / "unmasked_test.npz",
            masked=False,
        )


# Train the six pair networks for each dataset and expert-training seed.


# Loop over the requested datasets and expert-training seeds and train PJCE.
def run_pjce():
    torch.set_num_threads(1)
    for dataset in DATASETS:
        for seed in SEEDS:
            data_path = WORK / "inputs" / dataset / str(seed) / "inputs.npz"
            model_directory = WORK / "neural" / dataset / str(seed) / "pjce"
            print("Training PJCE:", dataset, seed)
            train_and_predict(data_path, model_directory, "pjce")


if __name__ == "__main__":
    run_pjce()
