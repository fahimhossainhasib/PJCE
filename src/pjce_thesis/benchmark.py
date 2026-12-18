"""CPU post-expert timing for fresh runs. All setup stays outside the measured calls."""

from pathlib import Path
import gc, json, time, platform, sys, os
import numpy as np, pandas as pd, torch, joblib
from scipy.special import softmax
from scipy.sparse import issparse, csr_matrix
from sklearn.preprocessing import MinMaxScaler
from .data import load_bundle
from .models import load_networks
from .fusion import predict
from .baselines import reference as ref
from .baselines.meta import ReferenceBank, majority
from .baselines.geometry import build_boxes, prepare_competence, competence


def neural(work, ds, seed, kind, d):
    folder = work / f"neural/{ds}/{seed}/{kind}"
    ck = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    with np.load(folder / "preprocessing.npz") as s:
        mean, scale = (s["mean"], s["scale"])
    nets = load_networks(ck, 3 if kind == "stacking" else 4)
    return lambda ids: predict(
        ck, d["test_logits"][:, ids], mean, scale, kind, networks=nets
    ).argmax(-1)


def reference(work, ds, seed, rep, model, d, selected):
    ref.EXTERNAL_ROOT = work / "reference_cache"
    data = {
        k: {p: d[p + "_" + k] for p in ["train", "dev", "test"]}
        for k in ["logits", "labels", "texts"]
    }
    data["folds"] = d["folds"]
    data["holdout"] = d["holdout"]
    fit = d["fit"]
    data["prob"] = {
        p: softmax(data["logits"][p].astype(float), -1)
        for p in ["train", "dev", "test"]
    }
    representation = ref.Representation(data, ds, seed, rep, fit)
    p = data["prob"]["test"]
    banks = []
    scalers = []
    boxes = []
    hidden = (
        [representation.hidden("test", pool) for pool in range(3)]
        if rep == "meanpool"
        else None
    )
    if model == "metades":
        estimator = joblib.load(
            work / f"reference/metades/{ds}/{seed}/{rep}/meta.joblib"
        )
        for pool in range(3):
            bank = fit[d["folds"][fit] == pool]
            bx = representation.train[bank]
            bx = bx.toarray() if issparse(bx) else bx
            banks.append(
                ReferenceBank(
                    bx,
                    data["prob"]["train"][bank],
                    data["labels"]["train"][bank],
                    data["texts"]["train"][bank],
                )
            )
    else:
        variant = model[-1]
        setting = next(
            (
                r
                for r in selected
                if r["dataset"] == ds
                and r["representation"] == rep
                and (r["variant"] == variant)
            )
        )
        for pool in range(3):
            bank = fit[d["folds"][fit] == pool]
            bank = np.random.default_rng(42).permutation(bank)
            raw = representation.train[bank]
            raw = raw.toarray() if issparse(raw) else raw
            scale = MinMaxScaler().fit(raw)
            bx = scale.transform(raw)
            scalers.append(scale)
            correct = (
                data["prob"]["train"][bank].argmax(-1)
                == data["labels"]["train"][bank, None]
            )
            group = []
            for j in range(4):
                ids = correct[:, j] == (variant == "C")
                low, high = build_boxes(bx[ids], theta=setting["theta"])
                prepared = (
                    prepare_competence(low, high, rep == "tfidf") if len(low) else None
                )
                group.append((low, high, prepared))
            boxes.append(group)

    def query_features(ids, pool):
        return (
            representation.transformer.transform(data["texts"]["test"][ids])
            if rep == "tfidf"
            else representation.transformer.transform(hidden[pool][ids].astype(float))
        )

    def call(ids):
        pp = p[:, ids]
        if model == "metades":
            scores = []
            for pool in range(3):
                qx = query_features(ids, pool)
                qx = qx.toarray() if issparse(qx) else qx
                features = banks[pool].features(
                    qx, pp[pool], np.array([None] * len(ids), dtype=object)
                )
                scores.append(
                    estimator.forward(features.reshape(-1, 21)).reshape(-1, 4)
                )
            return majority(pp, np.array(scores))
        result = np.zeros((len(ids), 3))
        for pool in range(3):
            hard = pp[pool].argmax(-1)
            disagree = ~(hard == hard[:, :1]).all(1)
            vote = np.eye(3)[hard[:, 0]].astype(float)
            if disagree.any():
                raw = query_features(ids, pool)[disagree]
                raw = raw.toarray() if issparse(raw) else raw
                qx = np.clip(scalers[pool].transform(raw), 0, 1)
                qx = csr_matrix(qx) if rep == "tfidf" else qx
                scores = np.zeros((qx.shape[0], 4))
                for j, (low, high, prepared) in enumerate(boxes[pool]):
                    values = np.concatenate(
                        [
                            competence(qx[k : k + 16], low, high, prepared)
                            for k in range(0, qx.shape[0], 16)
                        ]
                    )
                    if model == "fhdesM":
                        values = np.sqrt(qx.shape[1]) - (
                            values if len(low) else np.ones(len(values))
                        )
                    scores[:, j] = values
                keep = scores >= setting["mu"] * scores.max(-1, keepdims=True)
                weights = scores * keep
                total = weights.sum(-1, keepdims=True)
                weights = np.divide(
                    weights, total, out=np.full_like(weights, 0.25), where=total > 0
                )
                vote[disagree] = (np.eye(3)[hard[disagree]] * weights[..., None]).sum(
                    -2
                )
            result += vote / 3
        return result.argmax(-1)

    return call


def run(
    work,
    datasets=("sentnob", "BSC"),
    seeds=(1, 42, 2026),
    families=("reference", "neural"),
    sessions=3,
    repetitions=100,
    warmup=10,
    batch_sizes=(1, 2, 4, 8, 16, 32, 64, 128),
):
    work = Path(work)
    dest = work / "timing"
    if dest.exists():
        raise FileExistsError("Use a new work tree or move its previous timing results")
    dest.mkdir(parents=True)
    torch.set_num_threads(1)
    rows = []
    checks = []
    selected = (
        json.loads((work / "reference/selection.json").read_text())
        if "reference" in families
        else []
    )
    for ds in datasets:
        for seed in seeds:
            d = load_bundle(work / f"inputs/{ds}/{seed}/inputs.npz")
            hard = d["test_logits"].argmax(-1)
            disagree = ~(hard == hard[:, :, :1]).all(-1)
            ids = np.flatnonzero(disagree.any(0))[:128]
            np.save(dest / f"{ds}_{seed}_query_indices.npy", ids)
            if len(ids) < max(batch_sizes):
                raise ValueError("Fewer disagreement queries than required batch size")
            groups = (
                [
                    ("reference", rep, model)
                    for rep in ["tfidf", "meanpool"]
                    for model in ["metades", "fhdesM", "fhdesC"]
                ]
                if "reference" in families
                else []
            )
            if "neural" in families:
                groups.append(("neural", "logits", "neural"))
            for family, rep, other in groups:
                functions = {"pjce": neural(work, ds, seed, "pjce", d)}
                if family == "neural":
                    functions.update(
                        {
                            m: neural(work, ds, seed, m, d)
                            for m in ["stacking", "global625"]
                        }
                    )
                else:
                    functions[other] = reference(
                        work, ds, seed, rep, other, d, selected
                    )
                expected = {m: f(ids) for m, f in functions.items()}
                for session in range(1, sessions + 1):
                    rng = np.random.default_rng(seed * 100 + session)
                    for n in batch_sizes:
                        take = ids[:n]
                        for m, f in functions.items():
                            np.testing.assert_array_equal(f(take), expected[m][:n])
                            checks.append(
                                {
                                    "dataset": ds,
                                    "seed": seed,
                                    "family": family,
                                    "representation": rep,
                                    "arm": other,
                                    "session": session,
                                    "batch_size": n,
                                    "model": m,
                                    "passed": True,
                                }
                            )
                            for _ in range(warmup):
                                f(take)
                        times = {m: [] for m in functions}
                        for _ in range(repetitions):
                            for m in rng.permutation(list(functions)):
                                start = time.perf_counter_ns()
                                functions[m](take)
                                times[m].append(
                                    (time.perf_counter_ns() - start) / 1000000.0
                                )
                        for m, values in times.items():
                            rows.append(
                                {
                                    "dataset": ds,
                                    "seed": seed,
                                    "family": family,
                                    "representation": rep,
                                    "arm": other,
                                    "session": session,
                                    "batch_size": n,
                                    "model": m,
                                    "median_ms": float(np.median(values)),
                                }
                            )
                del functions
                gc.collect()
                pd.DataFrame(rows).to_csv(dest / "session_medians.csv", index=False)
    table = pd.DataFrame(rows)
    keys = ["dataset", "seed", "family", "representation", "arm", "batch_size", "model"]
    per_seed = table.groupby(keys).median_ms.agg(["mean", "std"]).reset_index()
    per_seed.to_csv(dest / "per_seed.csv", index=False)
    per_seed["reported_representation"] = np.where(
        per_seed.model == "pjce", "logits", per_seed.representation
    )
    within = (
        per_seed.groupby(
            [
                "dataset",
                "seed",
                "family",
                "reported_representation",
                "batch_size",
                "model",
            ]
        )[["mean", "std"]]
        .mean()
        .reset_index()
    )
    within.groupby(
        ["dataset", "family", "reported_representation", "batch_size", "model"]
    )[["mean", "std"]].mean().to_csv(dest / "means.csv")
    (dest / "environment.json").write_text(
        json.dumps(
            {
                "platform": platform.platform(),
                "python": sys.version,
                "torch": torch.__version__,
                "numpy": np.__version__,
                "torch_threads": torch.get_num_threads(),
                "thread_environment": {
                    k: os.environ.get(k)
                    for k in [
                        "OMP_NUM_THREADS",
                        "OPENBLAS_NUM_THREADS",
                        "MKL_NUM_THREADS",
                    ]
                },
            },
            indent=2,
        )
        + "\n"
    )
    (dest / "protocol.json").write_text(
        json.dumps(
            {
                "sessions": sessions,
                "repetitions": repetitions,
                "warmup": warmup,
                "batch_sizes": list(batch_sizes),
                "device": "cpu",
                "threads": 1,
                "query_selection": "first128 disagreement in at least one expert set, without labels",
                "boundary": "post-expert; model loading and bank/box construction excluded; TF-IDF query vectorization included",
                "resource_limits": "one library thread; OS cgroup limits must be set externally if required",
                "new_measurements": True,
            },
            indent=2,
        )
        + "\n"
    )
    (dest / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
