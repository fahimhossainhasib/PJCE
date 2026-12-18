"""Extracted without algorithm changes from pa_pp_20261211/run.py."""

import numpy as np
from itertools import combinations

PAIRS = list(combinations(range(4), 2))


def fit(h, y):
    correct = h == y[:, None]
    n = len(y)
    assert n > 0
    table = np.zeros((6, 3, 3, 3), dtype=np.int64)
    both = []
    neither = []
    for k, (i, j) in enumerate(PAIRS):
        np.add.at(table[k], (h[:, i], h[:, j], y), 1)
        both.append(np.sum(correct[:, i] & correct[:, j]))
        neither.append(np.sum(~correct[:, i] & ~correct[:, j]))
    return dict(
        n=np.int64(n),
        correct=correct.sum(0),
        both=np.array(both),
        neither=np.array(neither),
        table=table,
    )


def score(model, h, method):
    out = np.zeros((len(h), 3), dtype=np.float64)
    for k, (i, j) in enumerate(PAIRS):
        a, b = (h[:, i], h[:, j])
        same = a == b
        if method == "PA":
            rows = np.flatnonzero(same)
            out[rows, a[rows]] += int(model["both"][k]) - int(model["neither"][k])
            rows = np.flatnonzero(~same)
            out[rows, a[rows]] += int(model["correct"][i]) - int(model["both"][k])
            out[rows, b[rows]] += int(model["correct"][j]) - int(model["both"][k])
        else:
            out += model["table"][k, a, b]
    return out / (int(model["n"]) * len(PAIRS))


def scalar(model, h, method):
    v = np.zeros((len(h), 3))
    for r, row in enumerate(h):
        for k, (i, j) in enumerate(PAIRS):
            if method == "PP":
                for c in range(3):
                    v[r, c] += model["table"][k, row[i], row[j], c]
            elif row[i] == row[j]:
                v[r, row[i]] += int(model["both"][k]) - int(model["neither"][k])
            else:
                v[r, row[i]] += int(model["correct"][i]) - int(model["both"][k])
                v[r, row[j]] += int(model["correct"][j]) - int(model["both"][k])
    return v / (int(model["n"]) * 6)
