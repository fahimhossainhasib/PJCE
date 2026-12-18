"""Assemble fresh expert exports into portable ensemble inputs and reference caches."""

from pathlib import Path
import json, shutil
import numpy as np, pandas as pd
from .datasets import frames
from ..data import normalized, load_bundle

EXPERTS = ["banglabert", "indicbertv2", "xlmr", "mbert"]


def assemble(root, work, dataset, seed):
    root = Path(root)
    work = Path(work)
    data = frames(root, dataset, seed)
    dest = work / "inputs" / dataset / str(seed)
    dest.mkdir(parents=True, exist_ok=True)
    saved = {}
    n = len(data["train"])
    train = np.empty((n, 4, 3), np.float32)
    folds = data["train"].fold.to_numpy()
    for part in ["dev", "test"]:
        saved[part + "_logits"] = np.empty((3, len(data[part]), 4, 3), np.float32)
    for i, expert in enumerate(EXPERTS):
        cache = (
            work / "reference_cache" / f"five_seed_all_inputs/cache/{seed}" / expert
            if dataset == "sentnob"
            else work
            / "reference_cache"
            / f"{seed}/BSC/hidden_vector_ablation"
            / expert
        )
        cache.mkdir(parents=True, exist_ok=True)
        for fold in range(3):
            source = (
                work / "experts" / dataset / str(seed) / expert / f"fold{fold}/exports"
            )
            for part in ["oof", "dev", "test"]:
                row = pd.read_csv(source / f"{part}_rows.csv")
                z = np.load(source / f"{part}_logits.npy")
                if part == "oof":
                    ids = np.flatnonzero(folds == fold)
                    if not np.array_equal(
                        row.Data, data["train"].iloc[ids].Data
                    ) or not np.array_equal(row.Label, data["train"].iloc[ids].Label):
                        raise ValueError("OOF alignment changed")
                    train[ids, i] = z
                else:
                    if not np.array_equal(
                        row.Data, data[part].Data
                    ) or not np.array_equal(row.Label, data[part].Label):
                        raise ValueError("Evaluation alignment changed")
                    saved[part + "_logits"][fold, :, i] = z
                for suffix, newname in [
                    ("rows.csv", f"fold{fold}_{part}_rows.csv"),
                    ("mean.npy", f"fold{fold}_{part}_mean.npy"),
                ]:
                    link = cache / newname
                    target = (source / f"{part}_{suffix}").resolve()
                    if link.exists() or link.is_symlink():
                        link.unlink()
                    link.symlink_to(target)
    saved["train_logits"] = train
    saved["folds"] = folds
    for part in ["train", "dev", "test"]:
        saved[part + "_labels"] = data[part].Label.to_numpy()
        saved[part + "_texts"] = data[part].Data.map(normalized).to_numpy(dtype=str)
    with np.load(
        root / "datasets/splits" / dataset / str(seed) / "internal_split.npz"
    ) as split:
        saved["fit"] = split["fit"]
        saved["holdout"] = (
            split["holdout"] if "holdout" in split.files else split["internal_holdout"]
        )
    np.savez_compressed(dest / "inputs.npz", **saved)
    load_bundle(dest / "inputs.npz")
    return dest / "inputs.npz"
