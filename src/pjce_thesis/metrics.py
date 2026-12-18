"""The five classification metrics used in the thesis (fractions, not percentages)."""

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def classification(labels, predictions):
    args = dict(labels=[0, 1, 2], average="macro", zero_division=0)
    return dict(
        accuracy=accuracy_score(labels, predictions),
        precision=precision_score(labels, predictions, **args),
        recall=recall_score(labels, predictions, **args),
        macro_f1=f1_score(labels, predictions, **args),
        weighted_f1=f1_score(
            labels, predictions, labels=[0, 1, 2], average="weighted", zero_division=0
        ),
    )
