"""Portable NPZ input schema and fit-only preprocessing."""

import unicodedata
import numpy as np
from sklearn.preprocessing import StandardScaler


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", str(text)).split())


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


def fit_scaler(d):
    x = np.asfortranarray(d["train_logits"].reshape(-1, 12), dtype=np.float32)
    return StandardScaler().fit(np.asfortranarray(x[d["fit"]]))
