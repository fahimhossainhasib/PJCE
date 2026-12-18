"""Prepare each model outside the clock, then time its prediction calculations."""

# Locate the project and choose where new results will be saved.
from pathlib import Path
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
# Fragmented desktop RAM makes repeated huge-page allocation compact memory.
# Use ordinary pages in this process without changing system-wide settings.
os.environ['NUMPY_MADVISE_HUGEPAGE'] = '0'
import ctypes
if ctypes.CDLL(None, use_errno=True).prctl(41, 1, 0, 0, 0) != 0:
    raise OSError(ctypes.get_errno(), 'Cannot disable huge pages for timing worker')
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

from Train_PJCE.train import load_bundle, load_networks, predict
from pjce_thesis.baselines import reference as ref
from pjce_thesis.baselines.meta import ReferenceBank, majority
from pjce_thesis.baselines.geometry import build_boxes, prepare_competence, competence

# src/pjce_thesis/benchmark.py
"""CPU post-expert timing for fresh runs. All setup stays outside the measured calls."""
from pathlib import Path
import gc, json, time, platform, sys, os, hashlib
import numpy as np, pandas as pd, torch, joblib
from scipy.special import softmax
from scipy.sparse import issparse, csr_matrix
from sklearn.preprocessing import MinMaxScaler
from Computational_Analysis.representation import TimingRepresentation


# Load a neural checkpoint and return its prediction function. Loading stays outside timed calls.
def neural(work, ds, seed, kind, d):
    folder = work / f"neural/{ds}/{seed}/{kind}"
    ck = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    with np.load(folder / "preprocessing.npz") as s:
        mean, scale = (s["mean"], s["scale"])
    nets = load_networks(ck, 3 if kind == "stacking" else 4)
    return lambda ids: predict(
        ck, d["test_logits"][:, ids], mean, scale, kind, networks=nets
    ).argmax(-1)


# Prepare reference representations, models and boxes outside the clock, then return the prediction function to time.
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
    representation = TimingRepresentation(data, ds, seed, rep, fit)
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
            banks.append((representation.train[bank], data["prob"]["train"][bank],
                          data["labels"]["train"][bank], data["texts"]["train"][bank]))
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
        audits = list((work / 'reference/fhdes' / ds / str(seed) / rep / variant).glob('evaluation/**/audit.json'))
        if len(audits) != 1:
            raise ValueError('Expected one selected FH-DES geometry audit')
        original_geometry = json.loads(audits[0].read_text())['geometry']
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
                low, high = build_boxes(bx[ids], theta=setting["theta"], cache_distances=False)
                low, high = low.copy(), high.copy()
                previous = next(record for record in original_geometry if record['pool'] == pool and record['expert'] == j)
                if (len(low) != previous['boxes'] or hashlib.sha256(low).hexdigest() != previous['low_sha256']
                        or hashlib.sha256(high).hexdigest() != previous['high_sha256']):
                    raise AssertionError(f'Box geometry changed: {ds} {seed} {rep} {variant} {pool} {j}')
                print('TIMING_BOX_GEOMETRY_MATCH', ds, seed, rep, variant, pool, j, len(low), flush=True)
                prepared = (
                    prepare_competence(low, high, rep == "tfidf") if len(low) else None
                )
                group.append((low, high, prepared))
            boxes.append(group)
            del raw, bx
            gc.collect()

    representation.train = None
    gc.collect()

    def query_features(ids, pool, lexical):
        return lexical if rep == "tfidf" else representation.transformer.transform(hidden[pool][ids].astype(float))

    def call(ids):
        pp = p[:, ids]
        lexical = representation.transformer.transform(data["texts"]["test"][ids]).tocsr() if rep == "tfidf" else None
        if model == "metades":
            scores = []
            for pool in range(3):
                qx = query_features(ids, pool, lexical)
                bx, bp, by, bk = banks[pool]
                features = ref.meta_features(qx, pp[pool], data["texts"]["test"][ids], bx, bp, by, bk, False)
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
                raw = query_features(ids, pool, lexical)[disagree]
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


# Measure warm-up and repeated calls across methods, batch sizes, sessions and seeds, then summarize the timing records.
def run(
    work,
    datasets=("sentnob", "BSC"),
    seeds=(1, 42, 2026),
    families=("reference", "neural"),
    sessions=3,
    repetitions=100,
    warmup=10,
    batch_sizes=(1, 2, 4, 8, 16, 32, 64, 128),
    destination=None, only_group=None,
):
    work = Path(work)
    dest = Path(destination) if destination else work / "timing"
    if dest.exists():
        raise FileExistsError("Use a new work tree or move its previous timing results")
    dest.mkdir(parents=True)
    torch.set_num_threads(1)
    rows = []
    raw_rows = []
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
            ids = np.random.default_rng(42).permutation(np.flatnonzero(disagree.any(0)))[:128]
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
                if only_group is not None and (family, rep, other) != tuple(only_group):
                    continue
                print("TIMING_PREPARE", ds, seed, family, rep, other, flush=True)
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
                print("TIMING_PREPARED", ds, seed, family, rep, other, flush=True)
                expected = {m: f(ids) for m, f in functions.items()}
                for model, labels in expected.items():
                    if model == "pjce" or family == "neural":
                        saved = work / 'neural' / ds / str(seed) / model / 'test.npz'
                        key = 'predictions'
                    elif model == 'metades':
                        saved = work / 'reference/metades' / ds / str(seed) / rep / 'predictions.npz'
                        key = 'test_predictions'
                    else:
                        candidates = list((work / 'reference/fhdes' / ds / str(seed) / rep / model[-1]).glob('evaluation/**/predictions.npz'))
                        if len(candidates) != 1:
                            raise ValueError('Expected one selected FH-DES prediction file')
                        saved = candidates[0]
                        key = 'test_predictions'
                    with np.load(saved) as stored:
                        np.testing.assert_array_equal(labels, stored[key][ids])
                print("TIMING_SAVED_PREDICTIONS_MATCH", ds, seed, family, rep, other, flush=True)
                for session in range(1, sessions + 1):
                    rng = np.random.default_rng(seed * 100 + session)
                    for n in batch_sizes:
                        print("TIMING_BATCH_START", ds, seed, family, rep, other, session, n, flush=True)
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
                        for repetition in range(repetitions):
                            for m in rng.permutation(list(functions)):
                                start = time.perf_counter_ns()
                                functions[m](take)
                                duration_ms = (time.perf_counter_ns() - start) / 1000000.0
                                times[m].append(duration_ms)
                                raw_rows.append({
                                    "dataset": ds, "seed": seed, "family": family,
                                    "representation": rep, "arm": other,
                                    "session": session, "batch_size": n,
                                    "repetition": repetition, "model": m,
                                    "batch_ms": duration_ms,
                                })
                        print("TIMING_BATCH_MEDIANS", ds, seed, family, rep, other, session, n, {m: float(np.median(v)) for m, v in times.items()}, flush=True)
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
                print("TIMING_ARM_COMPLETE", ds, seed, family, rep, other, flush=True)
                pd.DataFrame(raw_rows).to_csv(dest / "raw_measurements.csv", index=False)
                del functions, f
                gc.collect()
                pd.DataFrame(rows).to_csv(dest / "session_medians.csv", index=False)
    pd.DataFrame(raw_rows).to_csv(dest / "raw_measurements.csv", index=False)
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
                "cuda_available": torch.cuda.is_available(),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "nice": os.nice(0),
                "transparent_hugepages_disabled": True,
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
                "query_selection": "RNG42 permutation of disagreement examples; same query selection as the paper",
                "boundary": "post-expert; model loading and bank/box construction excluded; TF-IDF query vectorization included",
                "resource_limits": "one library thread; OS cgroup limits must be set externally if required",
                "new_measurements": True,
            },
            indent=2,
        )
        + "\n"
    )
    (dest / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="CPU-only post-expert timing")
    parser.add_argument("--repetitions", type=int, default=100)
    parser.add_argument("--sessions", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument('--dataset', choices=['sentnob', 'BSC'])
    parser.add_argument('--seed', type=int, choices=[1, 42, 2026])
    parser.add_argument('--group', nargs=3)
    parser.add_argument('--destination', type=Path)
    arguments = parser.parse_args()
    if arguments.repetitions < 1 or arguments.sessions < 2 or arguments.warmup < 0:
        raise ValueError("Use positive repetitions, at least two sessions, and nonnegative warmup.")
    torch.set_num_threads(1)
    run(WORK, datasets=[arguments.dataset] if arguments.dataset else DATASETS,
        seeds=[arguments.seed] if arguments.seed else SEEDS,
        repetitions=arguments.repetitions, sessions=arguments.sessions, warmup=arguments.warmup,
        destination=arguments.destination, only_group=arguments.group)
