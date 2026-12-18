"""Portable frozen-logit baselines; reference-based kernels are in meta.py/geometry.py."""

from pathlib import Path
import numpy as np
from scipy.special import softmax
from sklearn.multioutput import ClassifierChain
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score
from ..data import load_bundle, fit_scaler
from ..metrics import classification
from .chains import CHADE, fusion
from .pairwise import fit, score


def evaluate(bundle, method, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    d = load_bundle(bundle)
    sc = fit_scaler(d)
    fitids = d["fit"]
    z = d["train_logits"]
    correct = (z.argmax(-1) == d["train_labels"][:, None]).astype(int)
    raw = np.asfortranarray(z.reshape(-1, 12), dtype=np.float32)
    x = sc.transform(raw).astype(np.float32)
    model = None
    if method == "chade":
        model = CHADE().fit(x[fitids], correct[fitids])
    elif method == "echade":
        orders = []
        rng = np.random.default_rng(np.random.SeedSequence(42).spawn(2)[0])
        while len(orders) < 10:
            order = rng.permutation(4).tolist()
            if order not in orders:
                orders.append(order)
        boots = np.random.default_rng(np.random.SeedSequence(42).spawn(2)[1])
        model = []
        for order in orders:
            ids = fitids[boots.integers(0, len(fitids), size=len(fitids))]
            model.append(
                ClassifierChain(
                    DecisionTreeClassifier(random_state=42), order=order
                ).fit(x[ids], correct[ids])
            )
    elif method in ("pa", "pp"):
        model = [
            fit(
                z[fitids[d["folds"][fitids] == pool]].argmax(-1),
                d["train_labels"][fitids[d["folds"][fitids] == pool]],
            )
            for pool in range(3)
        ]
    elif method not in ("uniform", "static"):
        raise ValueError(method)
    if method == "static":
        p = softmax(d["dev_logits"].astype(float), -1)
        weights = []
        for pool in range(3):
            v = np.array(
                [
                    f1_score(
                        d["dev_labels"],
                        p[pool, :, j].argmax(-1),
                        labels=[0, 1, 2],
                        average="macro",
                        zero_division=0,
                    )
                    for j in range(4)
                ]
            )
            weights.append(v / v.sum() if v.sum() > 0 else np.full(4, 0.25))
        weights = np.asarray(weights)
    result = {}
    for part in ["dev", "test"]:
        z = d[part + "_logits"]
        p = softmax(z.astype(float), -1)
        if method == "uniform":
            dist = p.mean(-2).mean(0)
        elif method == "static":
            dist = (p * weights[:, None, :, None]).sum(-2).mean(0)
        elif method in ("pa", "pp"):
            dist = np.stack(
                [score(model[i], z[i].argmax(-1), method.upper()) for i in range(3)]
            ).mean(0)
        else:
            xx = ((z.reshape(-1, 12).astype(np.float32) - sc.mean_) / sc.scale_).astype(
                np.float32
            )
            selected = (
                model.select(xx)
                if method == "chade"
                else np.stack([chain.predict(xx) for chain in model]).mean(0) >= 0.5
            )
            dist, _ = fusion(p, selected.reshape(*z.shape[:2], 4))
        result[part + "_distribution"] = dist
        result[part + "_predictions"] = dist.argmax(-1)
        result[part + "_labels"] = d[part + "_labels"]
        print(part, classification(d[part + "_labels"], dist.argmax(-1)), flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **result)
