"""Raw loaders from the actual training sources; BSC uses robust TSV, not old Excel."""

from pathlib import Path
import json, hashlib
import numpy as np, pandas as pd
from ..data import normalized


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
