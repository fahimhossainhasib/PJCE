"""Extracted without algorithm changes from pjce_common_budget_20261204/chade90/run.py."""

import numpy as np
from sklearn.tree import DecisionTreeClassifier

ORDER = np.random.default_rng(42).permutation(4)


class CHADE:

    def __init__(self, order=ORDER):
        self.order = np.asarray(order, dtype=int)
        assert np.array_equal(np.sort(self.order), np.arange(4))

    def fit(self, x, correct):
        self.models = []
        self.training_dimensions = []
        for step, j in enumerate(self.order):
            design = np.column_stack([x, correct[:, self.order[:step]]])
            model = DecisionTreeClassifier(
                criterion="gini",
                splitter="best",
                max_depth=None,
                min_samples_split=2,
                min_samples_leaf=1,
                random_state=42,
            )
            model.fit(design, correct[:, j])
            self.models.append(model)
            self.training_dimensions.append(design.shape[1])
        return self

    def select(self, x):
        pred = np.zeros((len(x), 4), dtype=np.int64)
        for step, j in enumerate(self.order):
            design = np.column_stack([x, pred[:, self.order[:step]]])
            pred[:, j] = self.models[step].predict(design)
        return pred.astype(bool)


def fusion(prob, selected):
    active = selected.copy()
    active[~active.any(-1)] = True
    weights = active / active.sum(-1, keepdims=True)
    distributions = (np.eye(3)[prob.argmax(-1)] * weights[..., None]).sum(-2)
    return (distributions.mean(0), active)
