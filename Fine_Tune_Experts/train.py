"""Load raw text, fine-tune experts, export features and assemble ensemble inputs."""

# Locate the project and choose where new results will be saved.
from pathlib import Path
import os
import sys

if "__file__" in globals():
    PROJECT = Path(__file__).resolve().parents[1]
else:
    PROJECT = Path.cwd().resolve()
    if PROJECT.name == "notebooks":
        PROJECT = PROJECT.parent

if not (PROJECT / "configs/final.json").exists():
    raise FileNotFoundError("Run this script from the PJCE project.")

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


# src/pjce_thesis/experts/datasets.py
"""Raw loaders from the actual training sources; BSC uses robust TSV, not old Excel."""
from pathlib import Path
import json, hashlib
import numpy as np, pandas as pd


# Read BSC rows while preserving tabs inside the text and recovering the class label from the final field.
def load_bsc_tsv(path):
    import csv

    rows = []
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    assert lines[0].split("\t") == ["id", "text", "class_label"]
    mapping = {
        "negative": 0,
        "positive": 1,
        "neutral": 2,
        "bn_neg": 0,
        "bn_pos": 1,
        "bn_neu": 2,
    }
    for source_index, line in enumerate(lines[1:]):
        decoded = "\t".join(next(csv.reader([line], delimiter="\t")))
        first = decoded.split("\t", 1)
        assert len(first) == 2, f"Missing fields: {path.name}, row {source_index}"
        source_id, rest = first
        text, raw_label = rest.rsplit("\t", 1)
        key = raw_label.strip().lower()
        assert (
            key in mapping
        ), f"Unknown label {raw_label!r}: {path.name}, row {source_index}"
        rows.append(
            {
                "source_index": source_index,
                "source_id": source_id,
                "Data": text.strip(),
                "Label": mapping[key],
            }
        )
    df = pd.DataFrame(rows)
    empty = df.Data.eq("")
    print(path.name, "source rows:", len(df), "empty texts excluded:", int(empty.sum()))
    return df.loc[~empty].reset_index(drop=True)


# Load the raw dataset, check its file hashes and align training rows with the recorded fold assignments.
def frames(root, dataset, seed):
    root = Path(root)
    manifest = json.loads((root / "datasets/manifest.json").read_text())
    for row in manifest:
        if row["dataset"] == dataset:
            p = root / "datasets/raw" / dataset / row["name"]
            if hashlib.sha256(p.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError("Raw dataset changed: " + str(p))
    result = {}
    for part, name in [
        ("train", "Train.csv"),
        ("dev", "Val.csv"),
        ("test", "Test.csv"),
    ]:
        if dataset == "BSC":
            d = load_bsc_tsv(root / "datasets/raw/BSC" / f"bn_all_{part}.tsv")
        else:
            d = pd.read_csv(root / "datasets/raw/sentnob" / name)[
                ["Data", "Label"]
            ].copy()
            d["source_index"] = d.index
            d = d.dropna(subset=["Data", "Label"])
            d.Data = d.Data.astype(str).str.strip()
            d = d[d.Data != ""].reset_index(drop=True)
            d.Label = d.Label.astype(int)
        result[part] = d
    saved = pd.read_csv(
        root / "datasets/splits" / dataset / str(seed) / "fold_assignments.csv"
    )
    if not np.array_equal(result["train"].Data, saved.Data) or not np.array_equal(
        result["train"].Label, saved.Label
    ):
        raise ValueError("Raw training rows differ from canonical expert folds")
    result["train"]["fold"] = saved.fold.to_numpy()
    keys = result["train"].Data.map(normalized)
    if (
        pd.DataFrame({"key": keys, "fold": saved.fold})
        .groupby("key")
        .fold.nunique()
        .max()
        != 1
    ):
        raise ValueError("Text group crosses expert folds")
    return result


# src/pjce_thesis/experts/train.py
"""Local fixed-epoch Transformer fitting and FP32 export, adapted from training notebooks."""
from pathlib import Path
import argparse, json, os, shutil

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch.utils.data import Dataset


# Tokenize texts and return the input tensors and gold labels required by the Transformer trainer.
class TokenizedDataset(Dataset):

    def __init__(self, frame, tokenizer, max_length):
        self.enc = tokenizer(
            frame.Data.tolist(),
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )
        self.labels = frame.Label.astype(int).tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {
            **{k: torch.tensor(v[i]) for k, v in self.enc.items()},
            "labels": torch.tensor(self.labels[i]),
        }


# Train one Transformer on two folds. Save its final fixed-epoch checkpoint, then export outputs for the held-out fold, development set and test set.
def train_expert(
    project_directory, run_directory, dataset, seed, expert, fold, device="auto"
):
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
        TrainingArguments,
        Trainer,
        set_seed,
    )

    project_directory = Path(project_directory)
    run_directory = Path(run_directory)
    settings = json.loads((project_directory / "configs/experts.json").read_text())
    partitions = frames(project_directory, dataset, seed)
    expert_directory = (
        run_directory / "experts" / dataset / str(seed) / expert / f"fold{fold}"
    )
    if (expert_directory / "complete.json").exists():
        if not (expert_directory / 'training_manifest.json').exists() or not (expert_directory / 'model').is_dir():
            raise RuntimeError('Saved expert outputs are already installed here. Use a clean checkout to fine-tune new experts: ' + str(expert_directory))
        print("Completed expert reused:", expert_directory)
        return
    device = (
        ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    )
    if device == "cuda" and (not torch.cuda.is_available()):
        raise RuntimeError("CUDA was requested but is unavailable")
    if device == "cuda" and torch.cuda.device_count() != 1:
        raise RuntimeError(
            "Expose one GPU with CUDA_VISIBLE_DEVICES to retain the recorded effective batch size8"
        )
    pretrained_model = settings["models"][expert]
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(
        pretrained_model["id"],
        revision=pretrained_model["revision"],
        trust_remote_code=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        pretrained_model["id"],
        revision=pretrained_model["revision"],
        num_labels=3,
        trust_remote_code=True,
    )
    fitting_texts = partitions["train"][partitions["train"].fold != fold]
    out_of_fold_texts = partitions["train"][partitions["train"].fold == fold]
    expert_directory.mkdir(parents=True, exist_ok=True)
    training_arguments = TrainingArguments(
        output_dir=str(expert_directory / "checkpoints"),
        seed=seed,
        num_train_epochs=settings["epochs"],
        per_device_train_batch_size=settings["batch_size"],
        per_device_eval_batch_size=settings["batch_size"],
        gradient_accumulation_steps=1,
        learning_rate=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
        optim=settings["optimizer"] if device == "cuda" else "adamw_torch",
        lr_scheduler_type="linear",
        warmup_steps=0,
        fp16=device == "cuda",
        use_cpu=device == "cpu",
        eval_strategy="no",
        save_strategy="epoch",
        save_total_limit=1,
        save_only_model=False,
        load_best_model_at_end=False,
        logging_steps=100,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=training_arguments,
        train_dataset=TokenizedDataset(
            fitting_texts, tokenizer, settings["max_length"]
        ),
    )
    from transformers.trainer_utils import get_last_checkpoint

    previous_checkpoint = (
        get_last_checkpoint(str(expert_directory / "checkpoints"))
        if (expert_directory / "checkpoints").exists()
        else None
    )
    trainer.train(resume_from_checkpoint=previous_checkpoint)
    trainer.save_model(str(expert_directory / "model"))
    tokenizer.save_pretrained(expert_directory / "model")
    trainer.state.save_to_json(str(expert_directory / "trainer_state.json"))
    (expert_directory / "training_manifest.json").write_text(
        json.dumps(
            {
                "dataset": dataset,
                "seed": seed,
                "expert": expert,
                "fold": fold,
                "pretrained": pretrained_model,
                "training_arguments": training_arguments.to_dict(),
                "train_rows": fitting_texts.source_index.tolist(),
                "oof_rows": out_of_fold_texts.source_index.tolist(),
                "selection": "fixed final epoch5",
                "torch": torch.__version__,
            },
            indent=2,
            default=str,
        )
        + "\n"
    )
    del trainer, model
    torch.cuda.empty_cache()
    export(project_directory, run_directory, dataset, seed, expert, fold)
    (expert_directory / "complete.json").write_text(
        json.dumps({"complete": True}) + "\n"
    )
    if (expert_directory / "checkpoints").exists():
        shutil.rmtree(expert_directory / "checkpoints")


# Load the trained expert and calculate float32 logits and attention-mask-aware mean-pooled hidden vectors.
def export(project_directory, run_directory, dataset, seed, expert, fold):
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
        PreTrainedTokenizerFast,
    )

    project_directory = Path(project_directory)
    run_directory = Path(run_directory)
    settings = json.loads((project_directory / "configs/experts.json").read_text())
    partitions = frames(project_directory, dataset, seed)
    expert_directory = (
        run_directory / "experts" / dataset / str(seed) / expert / f"fold{fold}"
    )
    checkpoint = expert_directory / "model"
    export_directory = expert_directory / "exports"
    export_directory.mkdir(parents=True, exist_ok=True)
    try:
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    except ValueError as error:
        if "TokenizersBackend" not in str(error):
            raise
        tokenizer = PreTrainedTokenizerFast.from_pretrained(
            checkpoint, local_files_only=True
        )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            checkpoint,
            local_files_only=True,
            torch_dtype=torch.float32,
            attn_implementation="eager",
        )
        .to(device)
        .eval()
    )
    captured = {}

    def hook(module, args, result):
        captured["sequence"] = result.last_hidden_state

    handle = getattr(model, model.base_model_prefix).register_forward_hook(hook)
    sources = {
        "oof": partitions["train"][partitions["train"].fold == fold],
        "dev": partitions["dev"],
        "test": partitions["test"],
    }
    for partition, texts in sources.items():
        texts = texts.reset_index(drop=True)
        encoded = tokenizer(
            texts.Data.tolist(),
            truncation=True,
            max_length=128,
            padding="max_length",
            return_tensors="pt",
        )
        number_texts = len(texts)
        batch_size = settings["export_batch"]
        logits = np.empty((number_texts, 3), np.float32)
        hidden = np.lib.format.open_memmap(
            export_directory / f"{partition}_mean.npy",
            mode="w+",
            dtype="float32",
            shape=(number_texts, model.config.hidden_size),
        )
        for start in range(0, number_texts, batch_size):
            actual_batch_size = min(batch_size, number_texts - start)
            batch_indices = np.arange(start, start + actual_batch_size)
            if actual_batch_size < batch_size:
                batch_indices = np.r_[
                    batch_indices,
                    np.repeat(batch_indices[-1], batch_size - actual_batch_size),
                ]
            tokens = {k: v[batch_indices].to(device) for k, v in encoded.items()}
            with torch.inference_mode():
                result = model(**tokens)
                mask = tokens["attention_mask"].unsqueeze(-1)
                mean = (captured["sequence"] * mask).sum(1) / mask.sum(1).clamp(min=1)
            logits[start : start + actual_batch_size] = (
                result.logits.float().cpu().numpy()[:actual_batch_size]
            )
            hidden[start : start + actual_batch_size] = (
                mean.float().cpu().numpy()[:actual_batch_size]
            )
        hidden.flush()
        np.save(export_directory / f"{partition}_logits.npy", logits)
        texts.to_csv(export_directory / f"{partition}_rows.csv", index=False)
        if not np.isfinite(logits).all() or not np.isfinite(hidden).all():
            raise ValueError("Non-finite export")
    handle.remove()
    del model
    torch.cuda.empty_cache()


# src/pjce_thesis/experts/assemble.py
"""Assemble fresh expert exports into portable ensemble inputs and reference caches."""
from pathlib import Path
import json, shutil
import numpy as np, pandas as pd

EXPERTS = ["banglabert", "indicbertv2", "xlmr", "mbert"]


# Align expert exports into one OOF training array and three evaluation expert sets. Check row identities before saving.
def assemble(project_directory, run_directory, dataset, seed):
    project_directory = Path(project_directory)
    run_directory = Path(run_directory)
    partitions = frames(project_directory, dataset, seed)
    input_directory = run_directory / "inputs" / dataset / str(seed)
    input_directory.mkdir(parents=True, exist_ok=True)
    assembled = {}
    number_training_rows = len(partitions["train"])
    oof_logits = np.empty((number_training_rows, 4, 3), np.float32)
    folds = partitions["train"].fold.to_numpy()
    for partition in ["dev", "test"]:
        assembled[partition + "_logits"] = np.empty(
            (3, len(partitions[partition]), 4, 3), np.float32
        )
    for expert_index, expert in enumerate(EXPERTS):
        cache = (
            run_directory
            / "reference_cache"
            / f"five_seed_all_inputs/cache/{seed}"
            / expert
            if dataset == "sentnob"
            else run_directory
            / "reference_cache"
            / f"{seed}/BSC/hidden_vector_ablation"
            / expert
        )
        cache.mkdir(parents=True, exist_ok=True)
        for fold in range(3):
            source = (
                run_directory
                / "experts"
                / dataset
                / str(seed)
                / expert
                / f"fold{fold}/exports"
            )
            for partition in ["oof", "dev", "test"]:
                exported_rows = pd.read_csv(source / f"{partition}_rows.csv")
                expert_logits = np.load(source / f"{partition}_logits.npy")
                if partition == "oof":
                    held_out_indices = np.flatnonzero(folds == fold)
                    if not np.array_equal(
                        exported_rows.Data,
                        partitions["train"].iloc[held_out_indices].Data,
                    ) or not np.array_equal(
                        exported_rows.Label,
                        partitions["train"].iloc[held_out_indices].Label,
                    ):
                        raise ValueError("OOF alignment changed")
                    oof_logits[held_out_indices, expert_index] = expert_logits
                else:
                    if not np.array_equal(
                        exported_rows.Data, partitions[partition].Data
                    ) or not np.array_equal(
                        exported_rows.Label, partitions[partition].Label
                    ):
                        raise ValueError("Evaluation alignment changed")
                    assembled[partition + "_logits"][
                        fold, :, expert_index
                    ] = expert_logits
                for suffix, newname in [
                    ("rows.csv", f"fold{fold}_{partition}_rows.csv"),
                    ("mean.npy", f"fold{fold}_{partition}_mean.npy"),
                ]:
                    link = cache / newname
                    target = (source / f"{partition}_{suffix}").resolve()
                    if link.exists() or link.is_symlink():
                        link.unlink()
                    link.symlink_to(target)
    assembled["train_logits"] = oof_logits
    assembled["folds"] = folds
    for partition in ["train", "dev", "test"]:
        assembled[partition + "_labels"] = partitions[partition].Label.to_numpy()
        assembled[partition + "_texts"] = (
            partitions[partition].Data.map(normalized).to_numpy(dtype=str)
        )
    with np.load(
        project_directory
        / "datasets/splits"
        / dataset
        / str(seed)
        / "internal_split.npz"
    ) as split:
        assembled["fit"] = split["fit"]
        assembled["holdout"] = (
            split["holdout"] if "holdout" in split.files else split["internal_holdout"]
        )
    np.savez_compressed(input_directory / "inputs.npz", **assembled)
    load_bundle(input_directory / "inputs.npz")
    return input_directory / "inputs.npz"




# Loop over datasets, seeds, experts and folds, then assemble the completed exports.
def run_experts():
    for dataset in DATASETS:
        for seed in SEEDS:
            for expert in ["banglabert", "indicbertv2", "xlmr", "mbert"]:
                for fold in [0, 1, 2]:
                    print("Fine-tuning:", dataset, seed, expert, fold)
                    train_expert(PROJECT, WORK, dataset, seed, expert, fold)
            assemble(PROJECT, WORK, dataset, seed)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Fine-tune and export Transformer experts (GPU task).")
    parser.add_argument('--all', action='store_true', help='Train/export all 72 experts and assemble both datasets.')
    parser.add_argument('--dataset', choices=DATASETS)
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--expert', choices=['banglabert','indicbertv2','xlmr','mbert'])
    parser.add_argument('--fold', type=int, choices=[0,1,2])
    parser.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    args = parser.parse_args()
    (PROJECT / 'Temporary').mkdir(exist_ok=True)
    if args.all:
        if any(value is not None for value in [args.dataset,args.seed,args.expert,args.fold]):
            parser.error('--all cannot be combined with individual expert selectors.')
        for dataset in DATASETS:
            for seed in SEEDS:
                for expert in ['banglabert','indicbertv2','xlmr','mbert']:
                    for fold in [0,1,2]:
                        print('Fine-tuning:',dataset,seed,expert,fold,flush=True)
                        train_expert(PROJECT,WORK,dataset,seed,expert,fold,device=args.device)
                assemble(PROJECT,WORK,dataset,seed)
        (WORK / 'data_source.json').write_text(json.dumps({'origin':'newly_fine_tuned_experts','expert_count':72,'training_device':args.device},indent=2)+'\n')
    else:
        if any(value is None for value in [args.dataset,args.seed,args.expert,args.fold]):
            parser.error('Use --all or supply --dataset, --seed, --expert and --fold.')
        train_expert(PROJECT, WORK, args.dataset, args.seed, args.expert, args.fold, device=args.device)
