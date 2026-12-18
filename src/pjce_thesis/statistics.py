"""Paired text-group randomization and percentile bootstrap, conditional on fitted models."""

import numpy as np
from .data import normalized


def macro_f1(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    den = cm.sum(-1) + cm.sum(-2)
    return np.divide(
        2 * tp, den, out=np.zeros_like(tp, dtype=float), where=den > 0
    ).mean(-1)


def paired(
    labels, first, second, texts, randomizations=10000, bootstrap_samples=5000, seed=42
):
    labels = np.asarray(labels)
    a = np.atleast_2d(first)
    b = np.atleast_2d(second)
    if a.shape != b.shape or a.shape[1] != len(labels):
        raise ValueError("Predictions must align by seed and text")
    _, ids = np.unique([normalized(t) for t in texts], return_inverse=True)
    groups = ids.max() + 1
    counts = []
    for predictions in [a, b]:
        rows = []
        for pred in predictions:
            cm = np.zeros((groups, 9), int)
            np.add.at(cm, (ids, labels * 3 + pred), 1)
            rows.append(cm)
        counts.append(np.array(rows))
    ca, cb = counts
    observed = float(
        (
            macro_f1(ca.sum(1).reshape(-1, 3, 3))
            - macro_f1(cb.sum(1).reshape(-1, 3, 3))
        ).mean()
    )
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(randomizations):
        swap = rng.integers(0, 2, size=groups).astype(bool)
        ac = np.where(swap[None, :, None], cb, ca).sum(1).reshape(-1, 3, 3)
        bc = np.where(swap[None, :, None], ca, cb).sum(1).reshape(-1, 3, 3)
        diff = (macro_f1(ac) - macro_f1(bc)).mean()
        extreme += abs(diff) >= abs(observed) - 1e-15
    samples = []
    for _ in range(bootstrap_samples):
        weights = np.bincount(rng.integers(0, groups, size=groups), minlength=groups)
        ac = (ca * weights[None, :, None]).sum(1).reshape(-1, 3, 3)
        bc = (cb * weights[None, :, None]).sum(1).reshape(-1, 3, 3)
        samples.append((macro_f1(ac) - macro_f1(bc)).mean())
    lo, hi = np.percentile(samples, [2.5, 97.5]) if samples else (None, None)
    p = (extreme + 1) / (randomizations + 1)
    return dict(
        difference_pp=100 * observed,
        ci95_low_pp=None if lo is None else 100 * lo,
        ci95_high_pp=None if hi is None else 100 * hi,
        p=p,
        significant=bool(p < 0.05),
        randomizations=randomizations,
        bootstrap_samples=bootstrap_samples,
        random_seed=seed,
        normalized_groups=int(groups),
    )
