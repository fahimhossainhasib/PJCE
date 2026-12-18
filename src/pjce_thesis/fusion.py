"""Final ordinary-average PJCE inference; no historical maximum aggregation."""

from itertools import combinations
import numpy as np
from scipy.special import softmax, expit
import torch
from .models import load_networks

PAIRS = tuple(combinations(range(4), 2))


def constrain(raw, expert_probabilities):
    predictions = expert_probabilities.argmax(-1)
    same = np.stack([predictions[..., i] == predictions[..., j] for i, j in PAIRS], -1)
    mask = np.where(same[..., None], [1, 0, 0, 1], [0, 1, 1, 1])
    masked = raw * mask
    total = masked.sum(-1, keepdims=True)
    return np.divide(
        masked, total, out=mask / mask.sum(-1, keepdims=True), where=total > 0
    )


def marginal_estimates(q):
    values = [[] for _ in range(4)]
    for k, (i, j) in enumerate(PAIRS):
        values[i].append(q[..., k, 0] + q[..., k, 1])
        values[j].append(q[..., k, 0] + q[..., k, 2])
    return np.stack([np.stack(v, -1) for v in values], -2)


def weighted_fusion(scores, probabilities):
    total = scores.sum(-1, keepdims=True)
    weights = np.divide(scores, total, out=np.full_like(scores, 0.25), where=total > 0)
    return (probabilities * weights[..., None]).sum(-2).mean(0)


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
