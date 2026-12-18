"""Calculate scores and paired tests, then draw the evaluation figures."""

# Locate the project and choose where new results will be saved.
from pathlib import Path
import os
import sys

if "__file__" in globals():
    PROJECT = Path(__file__).resolve().parents[1]
else:
    PROJECT = Path.cwd().resolve()

if not (PROJECT / "configs/final.json").exists():
    raise FileNotFoundError("The project configuration configs/final.json is missing.")

sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "src"))
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["MPLCONFIGDIR"] = str(PROJECT / "Environment/matplotlib")
os.environ["TORCH_HOME"] = str(PROJECT / "Environment/torch")
os.environ["NUMBA_CACHE_DIR"] = str(PROJECT / "Environment/numba_cache")
os.environ["XDG_CACHE_HOME"] = str(PROJECT / "Environment/cache")

for variable in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[variable] = "1"

WORK = PROJECT / "Outputs"
DATASETS = ["sentnob", "BSC"]
SEEDS = [1, 42, 2026]

# calculate scores and tests.
from pathlib import Path
import argparse, json, sys
import numpy as np, pandas as pd
from pjce_thesis.metrics import classification
from pjce_thesis.data import load_bundle
from pjce_thesis.statistics import paired


# Read final predictions, calculate metrics for every seed and method, then run paired comparisons and confidence intervals.
def calculate_scores_and_tests(work, smoke=False):
    work = work
    out = work / "reports"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    preds = {}
    selected = json.loads((work / "reference/selection.json").read_text())
    for ds in ["sentnob", "BSC"]:
        for seed in [1, 42, 2026]:
            paths = {
                model: (work / f"neural/{ds}/{seed}/{model}/test.npz", "predictions")
                for model in [
                    "pjce",
                    "stacking",
                    "global625",
                    "binary_pairs",
                    "global623",
                ]
            }
            paths["pjce_unmasked"] = (
                work / f"neural/{ds}/{seed}/pjce/unmasked_test.npz",
                "predictions",
            )
            paths.update(
                {
                    m: (work / f"baselines/{ds}/{seed}/{m}.npz", "test_predictions")
                    for m in ["uniform", "static", "pa", "pp", "chade", "echade"]
                }
            )
            paths.update(
                {
                    "metades_"
                    + rep: (
                        work / f"reference/metades/{ds}/{seed}/{rep}/predictions.npz",
                        "test_predictions",
                    )
                    for rep in ["tfidf", "meanpool"]
                }
            )
            for row in selected:
                if row["dataset"] == ds:
                    rep = row["representation"]
                    v = row["variant"]
                    theta = row["theta"]
                    paths["fhdes_" + v + "_" + rep] = (
                        work
                        / f"reference/fhdes/{ds}/{seed}/{rep}/{v}/evaluation/{ds}/{rep}/{v}/{seed}/{theta}/predictions.npz",
                        "test_predictions",
                    )
            d = load_bundle(work / f"inputs/{ds}/{seed}/inputs.npz")
            for model, (path, key) in paths.items():
                with np.load(path) as z:
                    pred = z[key]
                preds[ds, seed, model] = pred
                rows.append(
                    {
                        "dataset": ds,
                        "seed": seed,
                        "model": model,
                        **classification(d["test_labels"], pred),
                    }
                )
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "classification_per_seed.csv", index=False)
    summary = frame.groupby(["dataset", "model"])[
        ["accuracy", "precision", "recall", "macro_f1", "weighted_f1"]
    ].agg(["mean", "std"])
    summary.to_csv(out / "classification_mean_sd.csv")
    comparisons = []
    controls = ["global625", "global623", "binary_pairs", "pjce_unmasked"]
    for ds in ["sentnob", "BSC"]:
        d = load_bundle(work / f"inputs/{ds}/1/inputs.npz")
        for seed in [42, 2026]:
            other = load_bundle(work / f"inputs/{ds}/{seed}/inputs.npz")
            assert np.array_equal(d["test_labels"], other["test_labels"])
            assert np.array_equal(d["test_texts"], other["test_texts"])
        means = (
            frame[(frame.dataset == ds) & ~frame.model.isin(controls + ["pjce"])]
            .groupby("model")
            .macro_f1.mean()
        )
        best = means.idxmax()
        for label, first, second in [
            ("principal", "pjce", best),
            ("A1", "pjce", "pjce_unmasked"),
            ("A2", "pjce_unmasked", "binary_pairs"),
            ("A3", "pjce", "global625"),
            ("A4", "binary_pairs", "global623"),
        ]:
            x = np.stack([preds[ds, seed, first] for seed in [1, 42, 2026]])
            y = np.stack([preds[ds, seed, second] for seed in [1, 42, 2026]])
            result = paired(
                d["test_labels"],
                x,
                y,
                d["test_texts"],
                randomizations=10 if smoke else 10000,
                bootstrap_samples=20 if smoke else 5000,
            )
            comparisons.append(
                {
                    "dataset": ds,
                    "comparison": label,
                    "first": first,
                    "second": second,
                    **result,
                }
            )
        for model in [m for m in frame.model.unique() if m not in controls + ["pjce"]]:
            for seed in [1, 42, 2026]:
                result = paired(
                    d["test_labels"],
                    preds[ds, seed, "pjce"],
                    preds[ds, seed, model],
                    d["test_texts"],
                    bootstrap_samples=0,
                    randomizations=10 if smoke else 10000,
                )
                comparisons.append(
                    {
                        "dataset": ds,
                        "comparison": "per_seed",
                        "seed": seed,
                        "first": "pjce",
                        "second": model,
                        **result,
                    }
                )
    pd.DataFrame(comparisons).to_csv(out / "paired_tests.csv", index=False)
    (out / "protocol.json").write_text(
        json.dumps(
            {
                "smoke_test_only": smoke,
                "randomizations": 10 if smoke else 10000,
                "bootstrap_samples": 20 if smoke else 5000,
                "seed": 42,
            },
            indent=2,
        )
        + "\n"
    )
    print(out)


# calculate impossible outcomes.
from pathlib import Path
import argparse, sys
import numpy as np, pandas as pd, torch
from scipy.special import softmax
from pjce_thesis.models import load_networks
from pjce_thesis.fusion import PAIRS
from pjce_thesis.data import load_bundle


# Calculate the unmasked probability assigned to logically impossible pair outcomes.
def calculate_impossible_outcomes(work, smoke=False):
    rows = []
    torch.set_num_threads(1)
    for ds in ["sentnob", "BSC"]:
        for seed in [1, 42, 2026]:
            folder = work / f"neural/{ds}/{seed}/pjce"
            d = load_bundle(work / f"inputs/{ds}/{seed}/inputs.npz")
            z = d["test_logits"]
            with np.load(folder / "preprocessing.npz") as s:
                x = (
                    (z.reshape(-1, 12).astype(np.float32) - s["mean"]) / s["scale"]
                ).astype(np.float32)
            ck = torch.load(folder / "model.pt", weights_only=True, map_location="cpu")
            values = []
            with torch.inference_mode():
                for model in load_networks(ck, 4):
                    values.append(
                        softmax(
                            np.concatenate(
                                [
                                    model(torch.from_numpy(x[k : k + 2048])).numpy()
                                    for k in range(0, len(x), 2048)
                                ]
                            ),
                            -1,
                        )
                    )
            q = np.stack(values, 1).reshape(*z.shape[:2], 6, 4)
            hard = z.argmax(-1)
            same = np.stack([hard[..., i] == hard[..., j] for i, j in PAIRS], -1)
            mass = np.where(same, q[..., 1] + q[..., 2], q[..., 0])
            argmax = q.argmax(-1)
            invalid = np.where(same, (argmax == 1) | (argmax == 2), argmax == 0)
            for group, take in [("Agree", same), ("Disagree", ~same)]:
                rows.append(
                    {
                        "dataset": ds,
                        "seed": seed,
                        "pair_predictions": group,
                        "mean_mass": float(mass[take].mean()),
                        "median_mass": float(np.median(mass[take])),
                        "impossible_argmax_rate": float(invalid[take].mean()),
                    }
                )
    out = work / "reports"
    out.mkdir(exist_ok=True, parents=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "impossible_per_seed.csv", index=False)
    frame.groupby(["dataset", "pair_predictions"])[
        ["mean_mass", "median_mass", "impossible_argmax_rate"]
    ].mean().to_csv(out / "impossible_means.csv")


# draw figures.
from pathlib import Path
import argparse, json, sys
import numpy as np, pandas as pd
from scipy.special import softmax
from sklearn.metrics import confusion_matrix
import matplotlib
import matplotlib.pyplot as plt
from pjce_thesis.data import load_bundle
from pjce_thesis.metrics import classification


# Generate agreement-group results, class-specific errors, duplicate counts and processing-time figures from saved results.
def draw_figures(work, smoke=False):
    matplotlib.use("Agg")
    w = work
    out = w / "reports/figures"
    out.mkdir(parents=True, exist_ok=True)
    scores = pd.read_csv(w / "reports/classification_per_seed.csv")
    controls = ["pjce", "pjce_unmasked", "binary_pairs", "global625", "global623"]
    patterns = [
        ("4–0", [0, 0, 4]),
        ("3–1", [0, 1, 3]),
        ("2–2", [0, 2, 2]),
        ("2–1–1", [1, 1, 2]),
    ]
    selection = json.loads((w / "reference/selection.json").read_text())

    def prediction(ds, seed, model):
        if model in ["pjce", "stacking"]:
            path = w / f"neural/{ds}/{seed}/{model}/test.npz"
            key = "predictions"
        elif model.startswith("metades_"):
            path = w / f"reference/metades/{ds}/{seed}/{model[8:]}/predictions.npz"
            key = "test_predictions"
        elif model.startswith("fhdes_"):
            _, variant, rep = model.split("_")
            theta = next(
                (
                    x["theta"]
                    for x in selection
                    if x["dataset"] == ds
                    and x["variant"] == variant
                    and (x["representation"] == rep)
                )
            )
            path = (
                w
                / f"reference/fhdes/{ds}/{seed}/{rep}/{variant}/evaluation/{ds}/{rep}/{variant}/{seed}/{theta}/predictions.npz"
            )
            key = "test_predictions"
        else:
            path = w / f"baselines/{ds}/{seed}/{model}.npz"
            key = "test_predictions"
        with np.load(path) as z:
            return z[key]

    rows = []
    matrices = {}
    baselines = {}
    classes = []
    behavior = []
    overlaps = []
    for ds in ["sentnob", "BSC"]:
        best = (
            scores[(scores.dataset == ds) & ~scores.model.isin(controls)]
            .groupby("model")
            .macro_f1.mean()
            .idxmax()
        )
        baselines[ds] = best
        for seed in [1, 42, 2026]:
            d = load_bundle(w / f"inputs/{ds}/{seed}/inputs.npz")
            hard = softmax(d["test_logits"].astype(float), -1).mean(0).argmax(-1)
            counts = np.stack([(hard == c).sum(-1) for c in range(3)], -1)
            pattern = np.sort(counts, -1)
            y = d["test_labels"]
            for first, second in [("train", "dev"), ("train", "test"), ("dev", "test")]:
                shared = set(d[first + "_texts"]) & set(d[second + "_texts"])
                overlaps.append(
                    {
                        "dataset": ds,
                        "seed": seed,
                        "first": first,
                        "second": second,
                        "shared_normalized_texts": len(shared),
                        "first_rows": int(
                            np.isin(d[first + "_texts"], list(shared)).sum()
                        ),
                        "second_rows": int(
                            np.isin(d[second + "_texts"], list(shared)).sum()
                        ),
                    }
                )
            group_names = np.full(len(y), "", dtype="<U5")
            for group, pat in patterns:
                group_names[(pattern == pat).all(-1)] = group
            truevotes = np.take_along_axis(counts, y[:, None], -1)[:, 0]
            minority = (counts == 1).argmax(-1)
            for model in ["pjce", best]:
                pred = prediction(ds, seed, model)
                correct = pred == y
                conditions = {
                    "3-1 dissenter precision": (group_names == "3–1")
                    & (pred == minority),
                    "3-1 correct dissenter recall": (group_names == "3–1")
                    & (truevotes == 1),
                    "3-1 harmful override": (group_names == "3–1") & (truevotes == 3),
                    "2-2 correct pair": (group_names == "2–2") & (truevotes == 2),
                    "2-1-1 correct pair": (group_names == "2–1–1") & (truevotes == 2),
                    "2-1-1 correct singleton": (group_names == "2–1–1")
                    & (truevotes == 1),
                }
                for measure, take in conditions.items():
                    den = int(take.sum())
                    num = int(
                        (
                            take
                            & (
                                ~correct
                                if measure == "3-1 harmful override"
                                else correct
                            )
                        ).sum()
                    )
                    behavior.append(
                        {
                            "dataset": ds,
                            "seed": seed,
                            "model": model,
                            "measure": measure,
                            "numerator": num,
                            "denominator": den,
                            "value": num / den if den else np.nan,
                        }
                    )
                for group, pat in patterns:
                    mask = (pattern == pat).all(-1)
                    rows.append(
                        {
                            "dataset": ds,
                            "seed": seed,
                            "model": model,
                            "group": group,
                            "texts": int(mask.sum()),
                            **classification(y[mask], pred[mask]),
                        }
                    )
                cm = confusion_matrix(y, pred, labels=[0, 1, 2]).astype(float)
                total = cm.sum(0, keepdims=True)
                norm = np.divide(cm, total, out=np.zeros_like(cm), where=total > 0)
                matrices.setdefault((ds, model), []).append(norm)
                for c in range(3):
                    tp = cm[c, c]
                    precision = tp / cm[:, c].sum() if cm[:, c].sum() else 0
                    recall = tp / cm[c].sum() if cm[c].sum() else 0
                    f1 = (
                        2 * tp / (cm[c].sum() + cm[:, c].sum())
                        if cm[c].sum() + cm[:, c].sum()
                        else 0
                    )
                    classes.append(
                        {
                            "dataset": ds,
                            "seed": seed,
                            "model": model,
                            "class_index": c,
                            "precision": precision,
                            "recall": recall,
                            "f1": f1,
                        }
                    )
    pd.DataFrame(behavior).to_csv(
        w / "reports/decision_behavior_per_seed.csv", index=False
    )
    pd.DataFrame(behavior).groupby(["dataset", "model", "measure"]).value.mean().to_csv(
        w / "reports/decision_behavior_means.csv"
    )
    pd.DataFrame(overlaps).to_csv(
        w / "reports/cross_partition_duplicates.csv", index=False
    )
    frame = pd.DataFrame(rows)
    frame.groupby(["dataset", "model", "group"]).macro_f1.agg(["mean", "std"]).to_csv(
        w / "reports/agreement_mean_sd.csv"
    )
    frame.to_csv(w / "reports/agreement_per_seed.csv", index=False)
    pd.DataFrame(classes).to_csv(w / "reports/class_metrics_per_seed.csv", index=False)
    plt.rcParams.update(
        {
            "font.size": 16,
            "axes.titlesize": 19,
            "axes.labelsize": 16,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
    for ax, ds in zip(axes, ["sentnob", "BSC"]):
        for k, (group, _) in enumerate(patterns):
            for model, offset, color, label in [
                ("pjce", -0.14, "#0072B2", "PJCE"),
                (baselines[ds], 0.14, "#E87500", "Strongest baseline"),
            ]:
                val = (
                    frame[
                        (frame.dataset == ds)
                        & (frame.model == model)
                        & (frame.group == group)
                    ].macro_f1.mean()
                    * 100
                )
                ax.scatter(
                    val, k + offset, s=150, color=color, label=label if k == 0 else None
                )
        ax.set_yticks(range(4), [x[0] for x in patterns])
        ax.invert_yaxis()
        ax.set_xlabel("Final-prediction macro-F1 (%)")
        ax.set_title(
            ("SentNoB" if ds == "sentnob" else ds) + "\nBaseline: " + baselines[ds],
            fontsize=16,
        )
        ax.grid(axis="x", alpha=0.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2)
    fig.savefig(out / "agreement_dumbbell.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), layout="constrained")
    for row, ds in enumerate(["sentnob", "BSC"]):
        order = [2, 0, 1] if ds == "sentnob" else [0, 2, 1]
        for col, model in enumerate(["pjce", baselines[ds]]):
            ax = axes[row, col]
            m = np.mean(matrices[ds, model], 0)[np.ix_(order, order)] * 100
            ax.imshow(m, vmin=0, vmax=100, cmap="Blues")
            ax.set_xticks(range(3), ["Negative", "Neutral", "Positive"])
            ax.set_yticks(range(3), ["Negative", "Neutral", "Positive"])
            ax.set_title(ds + " — " + model, fontsize=15)
            ax.set_xlabel("Predicted sentiment")
            ax.set_ylabel("True sentiment")
            for i in range(3):
                for j in range(3):
                    ax.text(
                        j,
                        i,
                        f"{m[i, j]:.1f}%",
                        ha="center",
                        va="center",
                        fontsize=14,
                        color="white" if m[i, j] > 60 else "black",
                    )
    fig.savefig(out / "confusion_comparison.pdf")
    plt.close(fig)
    if (w / "timing/means.csv").exists():
        t = pd.read_csv(w / "timing/means.csv")
        colors = {
            "pjce": "#111111",
            "stacking": "#0072B2",
            "global625": "#D81B60",
            "metades": "#0072B2",
            "fhdesM": "#E87500",
            "fhdesC": "#D81B60",
        }
        for family, filename in [
            ("reference", "processing_time"),
            ("neural", "neural_processing_time"),
        ]:
            data = t[t.family == family]
            fig, axes = plt.subplots(1, 2, figsize=(10, 6), sharey=True)
            for ax, ds in zip(axes, ["sentnob", "BSC"]):
                for (model, rep), g in data[data.dataset == ds].groupby(
                    ["model", "reported_representation"]
                ):
                    g = g.sort_values("batch_size")
                    mp = rep == "meanpool"
                    label = model + (
                        " MP" if mp else " TF-IDF" if rep == "tfidf" else ""
                    )
                    marker = (
                        "o"
                        if model == "global625"
                        else (
                            "D"
                            if model == "stacking"
                            else "s" if mp else "^" if model == "pjce" else "o"
                        )
                    )
                    ax.plot(
                        g.batch_size,
                        g["mean"],
                        color=colors[model],
                        marker=marker,
                        markersize=9 if model == "global625" else 5,
                        markerfacecolor=(
                            "none" if model == "global625" else colors[model]
                        ),
                        linestyle="--" if mp or model == "global625" else "-",
                        label=label,
                    )
                ax.set_xscale("log", base=2)
                ax.set_xticks(
                    [1, 2, 4, 8, 16, 32, 64, 128], [1, 2, 4, 8, 16, 32, 64, 128]
                )
                ax.set_yscale("log")
                ax.set_title("SentNoB" if ds == "sentnob" else ds)
                ax.set_xlabel("Texts per batch")
                ax.set_ylabel("Processing time per batch\n(ms; log scale)")
                ax.grid(alpha=0.2)
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=12)
            fig.subplots_adjust(left=0.14, right=0.98, bottom=0.3, top=0.9, wspace=0.4)
            fig.savefig(out / (filename + ".pdf"))
            plt.close(fig)
    (w / "reports/figure_baselines.json").write_text(
        json.dumps(baselines, indent=2) + "\n"
    )
    print(out)




# Calculate scores and uncertainty, calculate impossible outcomes, then generate figures.
def run_results():
    calculate_scores_and_tests(WORK)
    calculate_impossible_outcomes(WORK)
    draw_figures(WORK)


if __name__ == "__main__":
    run_results()
