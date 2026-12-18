"""Local fixed-epoch Transformer fitting and FP32 export, adapted from training notebooks."""

from pathlib import Path
import argparse, json, os, shutil

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch.utils.data import Dataset
from .datasets import frames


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


def train(root, work, dataset, seed, expert, fold, device="auto"):
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
        TrainingArguments,
        Trainer,
        set_seed,
    )

    root = Path(root)
    work = Path(work)
    cfg = json.loads((root / "configs/experts.json").read_text())
    data = frames(root, dataset, seed)
    dest = work / "experts" / dataset / str(seed) / expert / f"fold{fold}"
    if (dest / "complete.json").exists():
        print("Completed expert reused:", dest)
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
    spec = cfg["models"][expert]
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(
        spec["id"], revision=spec["revision"], trust_remote_code=True
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        spec["id"], revision=spec["revision"], num_labels=3, trust_remote_code=True
    )
    train_frame = data["train"][data["train"].fold != fold]
    held = data["train"][data["train"].fold == fold]
    dest.mkdir(parents=True, exist_ok=True)
    args = TrainingArguments(
        output_dir=str(dest / "checkpoints"),
        seed=seed,
        num_train_epochs=cfg["epochs"],
        per_device_train_batch_size=cfg["batch_size"],
        per_device_eval_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=1,
        learning_rate=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
        optim=cfg["optimizer"] if device == "cuda" else "adamw_torch",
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
        args=args,
        train_dataset=TokenizedDataset(train_frame, tokenizer, cfg["max_length"]),
    )
    from transformers.trainer_utils import get_last_checkpoint

    previous = (
        get_last_checkpoint(str(dest / "checkpoints"))
        if (dest / "checkpoints").exists()
        else None
    )
    trainer.train(resume_from_checkpoint=previous)
    trainer.save_model(str(dest / "model"))
    tokenizer.save_pretrained(dest / "model")
    trainer.state.save_to_json(str(dest / "trainer_state.json"))
    (dest / "training_manifest.json").write_text(
        json.dumps(
            {
                "dataset": dataset,
                "seed": seed,
                "expert": expert,
                "fold": fold,
                "pretrained": spec,
                "training_arguments": args.to_dict(),
                "train_rows": train_frame.source_index.tolist(),
                "oof_rows": held.source_index.tolist(),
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
    export(root, work, dataset, seed, expert, fold)
    (dest / "complete.json").write_text(json.dumps({"complete": True}) + "\n")
    if (dest / "checkpoints").exists():
        shutil.rmtree(dest / "checkpoints")


def export(root, work, dataset, seed, expert, fold):
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
        PreTrainedTokenizerFast,
    )

    root = Path(root)
    work = Path(work)
    cfg = json.loads((root / "configs/experts.json").read_text())
    data = frames(root, dataset, seed)
    dest = work / "experts" / dataset / str(seed) / expert / f"fold{fold}"
    checkpoint = dest / "model"
    out = dest / "exports"
    out.mkdir(parents=True, exist_ok=True)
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
        "oof": data["train"][data["train"].fold == fold],
        "dev": data["dev"],
        "test": data["test"],
    }
    for part, frame in sources.items():
        frame = frame.reset_index(drop=True)
        encoded = tokenizer(
            frame.Data.tolist(),
            truncation=True,
            max_length=128,
            padding="max_length",
            return_tensors="pt",
        )
        n = len(frame)
        bs = cfg["export_batch"]
        logits = np.empty((n, 3), np.float32)
        hidden = np.lib.format.open_memmap(
            out / f"{part}_mean.npy",
            mode="w+",
            dtype="float32",
            shape=(n, model.config.hidden_size),
        )
        for start in range(0, n, bs):
            actual = min(bs, n - start)
            ids = np.arange(start, start + actual)
            if actual < bs:
                ids = np.r_[ids, np.repeat(ids[-1], bs - actual)]
            tokens = {k: v[ids].to(device) for k, v in encoded.items()}
            with torch.inference_mode():
                result = model(**tokens)
                mask = tokens["attention_mask"].unsqueeze(-1)
                mean = (captured["sequence"] * mask).sum(1) / mask.sum(1).clamp(min=1)
            logits[start : start + actual] = (
                result.logits.float().cpu().numpy()[:actual]
            )
            hidden[start : start + actual] = mean.float().cpu().numpy()[:actual]
        hidden.flush()
        np.save(out / f"{part}_logits.npy", logits)
        frame.to_csv(out / f"{part}_rows.csv", index=False)
        if not np.isfinite(logits).all() or not np.isfinite(hidden).all():
            raise ValueError("Non-finite export")
    handle.remove()
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".")
    p.add_argument("--work", required=True)
    p.add_argument("--dataset", choices=["sentnob", "BSC"], required=True)
    p.add_argument("--seed", type=int, choices=[1, 42, 2026], required=True)
    p.add_argument(
        "--expert",
        choices=["banglabert", "indicbertv2", "xlmr", "mbert"],
        required=True,
    )
    p.add_argument("--fold", type=int, choices=[0, 1, 2], required=True)
    p.add_argument("--export-only", action="store_true")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    a = p.parse_args()
    if a.export_only:
        export(a.root, a.work, a.dataset, a.seed, a.expert, a.fold)
    else:
        train(a.root, a.work, a.dataset, a.seed, a.expert, a.fold, a.device)
