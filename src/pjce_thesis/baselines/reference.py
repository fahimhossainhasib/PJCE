"""Refactored reference-method orchestration using preserved experimental kernels."""

from pathlib import Path
from types import SimpleNamespace
import ast, functools, gc, hashlib, importlib.util, inspect, json, sys, time
import numpy as np, pandas as pd, joblib
from scipy.special import softmax
from scipy.sparse import issparse, csr_matrix
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from .meta import LMNet, metafeatures, selected_distribution
from .geometry import nearest, build_boxes, competence, prepare_competence
from ..data import load_bundle
from ..metrics import classification

EXPERTS = ["banglabert", "indicbertv2", "xlmr", "mbert"]
THETAS = [0.1, 0.25, 0.5, 0.75, 1.0]
MUS = [0.8, 0.9, 0.95, 0.99, 1.0]


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2) + "\n")


def write(path, obj):
    write_json(path, obj)


def hash_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class Representation:

    def __init__(self, data, ds, seed, rep, fit):
        self.data = data
        self.ds = ds
        self.seed = seed
        self.rep = rep
        if rep == "tfidf":
            self.transformer = TfidfVectorizer(
                token_pattern="(?u)\\S+", max_features=1000, dtype=np.float64
            ).fit(data["texts"]["train"][fit])
            self.train = self.transformer.transform(data["texts"]["train"]).tocsr()
        else:
            raw = self.hidden("train")
            self.transformer = StandardScaler().fit(raw[fit].astype(float))
            self.train = self.transformer.transform(raw.astype(float))

    def hidden(self, part, pool=None):
        source = (
            EXTERNAL_ROOT / f"five_seed_all_inputs/cache/{self.seed}"
            if self.ds == "sentnob"
            else EXTERNAL_ROOT / f"{self.seed}/BSC/hidden_vector_ablation"
        )
        if part != "train":
            return np.concatenate(
                [
                    np.load(source / e / f"fold{pool}_{part}_mean.npy", mmap_mode="r")
                    for e in EXPERTS
                ],
                1,
            )
        raw = np.empty((len(self.data["folds"]), 3072), np.float32)
        for i, e in enumerate(EXPERTS):
            for fold in range(3):
                ids = pd.read_csv(
                    source / e / f"fold{fold}_oof_rows.csv"
                ).source_index.to_numpy()
                raw[ids, i * 768 : (i + 1) * 768] = np.load(
                    source / e / f"fold{fold}_oof_mean.npy", mmap_mode="r"
                )
        return raw

    def query(self, part, pool):
        if part == "validation":
            return self.train[self.data["holdout"]]
        if self.rep == "tfidf":
            return self.transformer.transform(self.data["texts"][part]).tocsr()
        return self.transformer.transform(self.hidden(part, pool).astype(float))


def pool_query(data, part, pool):
    if part == "validation":
        ids = data["holdout"]
        return (
            data["prob"]["train"][ids],
            data["texts"]["train"][ids],
            data["labels"]["train"][ids],
            data["folds"][ids] == pool,
        )
    return (
        data["prob"][part][pool],
        data["texts"][part],
        data["labels"][part],
        np.ones(len(data["labels"][part]), bool),
    )


def meta_features(x, p, keys, bx, bp, by, bkeys, exclude_group):
    out = []
    profile = bp.argmax(-1).astype(float)
    orders = {}
    for start in range(0, len(p), 128):
        q = p[start : start + 128]
        kk = keys[start : start + 128]
        ix = nearest(
            x[start : start + 128], bx, 7, kk if exclude_group else None, bkeys
        )
        oi = []
        for pred, key in zip(q.argmax(-1), kk):
            code = tuple(pred)
            if code not in orders:
                dist = ((profile - pred) ** 2).sum(1)
                orders[code] = np.argsort(dist, kind="stable")
            order = orders[code]
            if exclude_group:
                order = order[bkeys[order] != key]
            oi.append(order[:5])
        out.append(metafeatures(q, bp, by, ix, np.asarray(oi)))
    return np.concatenate(out)


def make_meta(data, representation, fit, budget, dest):
    fit_position = np.full(len(data["folds"]), -1, int)
    fit_position[fit] = np.arange(len(fit))
    train_features = np.zeros((len(fit), 4, 21))
    validation_features = []
    validation_targets = []
    validation_consensus = []
    for pool in range(3):
        bank = fit[data["folds"][fit] == pool]
        bx = representation.train[bank]
        bp = data["prob"]["train"][bank]
        by = data["labels"]["train"][bank]
        bk = data["texts"]["train"][bank]
        f = meta_features(bx, bp, bk, bx, bp, by, bk, True)
        train_features[fit_position[bank]] = f
        part = "validation" if budget == 90 else "dev"
        p, keys, y, take = pool_query(data, part, pool)
        qx = representation.query(part, pool)[take]
        p = p[take]
        keys = keys[take]
        y = y[take]
        f = meta_features(qx, p, keys, bx, bp, by, bk, False)
        validation_features.append(f)
        validation_targets.append(p.argmax(-1) == y[:, None])
        validation_consensus.append(np.eye(3)[p.argmax(-1)].sum(1).max(1) / 4)
    p = data["prob"]["train"][fit]
    consensus = np.eye(3)[p.argmax(-1)].sum(1).max(1) / 4
    train_mask = consensus < 0.7
    vf = np.concatenate(validation_features)
    vt = np.concatenate(validation_targets)
    val_mask = np.concatenate(validation_consensus) < 0.7
    model = LMNet(21).fit(
        train_features[train_mask].reshape(-1, 21),
        (p.argmax(-1) == data["labels"]["train"][fit, None])[train_mask]
        .reshape(-1)
        .astype(float),
        vf[val_mask].reshape(-1, 21),
        vt[val_mask].reshape(-1).astype(float),
    )
    joblib.dump(model, dest / "meta.joblib")
    write_json(
        dest / "meta_training.json",
        dict(
            training_texts=len(fit),
            consensus_training_texts=int(train_mask.sum()),
            validation_evaluations=len(vf),
            consensus_validation_evaluations=int(val_mask.sum()),
            best_epoch=model.best_epoch,
            history=model.history,
        ),
    )
    return model


def predict_reference(data, representation, fit, model, parts):
    result = {}
    checks = []
    for part in parts:
        n = len(data["holdout"]) if part == "validation" else len(data["labels"][part])
        scores = {name: np.zeros((n, 3)) for name in ["META-DES", "KNORA-E", "KNORA-U"]}
        post = np.zeros((n, 3))
        for pool in range(3):
            bank = fit[data["folds"][fit] == pool]
            bx = representation.train[bank]
            bp = data["prob"]["train"][bank]
            by = data["labels"]["train"][bank]
            bk = data["texts"]["train"][bank]
            p, keys, y, take = pool_query(data, part, pool)
            ids = np.flatnonzero(take)
            pp = p[take]
            kk = keys[take]
            qx = representation.query(part, pool)[take]
            correct = bp.argmax(-1) == by[:, None]
            votes = []
            supports = []
            e = []
            u = []
            for start in range(0, len(pp), 128):
                sl = slice(start, start + 128)
                q = pp[sl]
                feature = meta_features(qx[sl], q, kk[sl], bx, bp, by, bk, False)
                c = model.forward(feature.reshape(-1, 21)).reshape(-1, 4)
                v, z = selected_distribution(q, c)
                votes.append(v)
                supports.append(z)
                ix = nearest(qx[sl], bx, 7)
                if start == 0:
                    from .geometry import issparse as sparse

                    sample = qx[sl][:2]
                    dist = (
                        np.asarray(sample.multiply(sample).sum(1))
                        + np.asarray(bx.multiply(bx).sum(1)).ravel()[None, :]
                        - 2 * (sample @ bx.T).toarray()
                        if sparse(sample)
                        else ((sample[:, None, :] - bx[None, :, :]) ** 2).sum(-1)
                    )
                    assert np.array_equal(
                        ix[:2],
                        np.argsort(np.maximum(dist, 0), axis=1, kind="stable")[:, :7],
                    )
                outcomes = correct[ix]
                prefix = np.cumprod(outcomes, axis=1).sum(1)
                we = (prefix == prefix.max(1, keepdims=True)).astype(float)
                wu = outcomes.sum(1).astype(float)
                wu[wu.sum(1) == 0] = 1
                for weights, output in [(we, e), (wu, u)]:
                    weights /= weights.sum(1, keepdims=True)
                    output.append(
                        (np.eye(3)[q.argmax(-1)] * weights[:, :, None]).sum(1)
                    )
            divisor = 1 if part == "validation" else 3
            scores["META-DES"][ids] += np.concatenate(votes) / divisor
            post[ids] += np.concatenate(supports) / divisor
            scores["KNORA-E"][ids] += np.concatenate(e) / divisor
            scores["KNORA-U"][ids] += np.concatenate(u) / divisor
        for name, d in scores.items():
            pred = d.argmax(1)
            if name == "META-DES":
                ties = np.isclose(d, d.max(1, keepdims=True), atol=1e-12, rtol=0)
                pred = np.where(ties, post, -np.inf).argmax(1)
            result[name, part] = (d, pred)
    return result


def worker(ds, seed, rep, variant, theta, mode, mu=None):
    dest = R / mode / ds / rep / variant / str(seed) / str(theta)
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "complete.json").exists():
        return
    start = time.time()
    data = load(ds, seed)
    fit = data["fit"]
    hold = data["holdout"]
    error = variant == "M"
    assert not set(fit) & set(hold)
    assert not set(data["texts"]["train"][fit]) & set(data["texts"]["train"][hold])
    c.build_boxes = functools.partial(build_boxes, theta=theta)
    c.verify_author = functools.partial(verify_author, theta=theta)
    representation = c.Representation(data, ds, seed, rep, fit)
    parts = ["validation"] if mode == "tuning" else ["dev", "test"]
    allscores = {p: [] for p in parts}
    records = []
    checks = []
    for pool in range(3):
        bank = fit[data["folds"][fit] == pool]
        bank = np.random.default_rng(42).permutation(bank)
        raw = representation.train[bank]
        raw = raw.toarray() if issparse(raw) else raw
        scaler = MinMaxScaler().fit(raw)
        bx = scaler.transform(raw)
        del raw
        correct = (
            data["prob"]["train"][bank].argmax(-1)
            == data["labels"]["train"][bank, None]
        )
        c.verify_author(bx, correct, error, None)
        queries = {}
        info = {}
        scores = {}
        for part in parts:
            p, keys, y, take = c.pool_query(data, part, pool)
            ids = np.flatnonzero(take)
            p = p[ids]
            pr = p.argmax(-1)
            disagree = ~(pr == pr[:, :1]).all(1)
            q = representation.query(part, pool)[take][disagree]
            q = q.toarray() if issparse(q) else q
            q = np.clip(scaler.transform(q), 0, 1)
            queries[part] = csr_matrix(q) if rep == "tfidf" else q
            scores[part] = np.zeros((len(q), 4))
            info[part] = (ids, pr, disagree)
        for j in range(4):
            eligible = correct[:, j] == (not error)
            low, high = build_boxes(bx[eligible], theta=theta)
            records.append(
                dict(
                    pool=pool,
                    expert=j,
                    reference_rows=len(bank),
                    eligible=int(eligible.sum()),
                    boxes=len(low),
                    low_sha256=hashlib.sha256(low).hexdigest(),
                    high_sha256=hashlib.sha256(high).hexdigest(),
                )
            )
            prepared = (
                prepare_competence(low, high, rep == "tfidf") if len(low) else None
            )
            for part in parts:
                q = queries[part]
                chunks = [
                    competence(q[k : k + 16], low, high, prepared)
                    for k in range(0, q.shape[0], 16)
                ]
                a = np.concatenate(chunks) if chunks else np.zeros(0)
                if len(low) and len(a):
                    dense = q[:2].toarray() if issparse(q) else q[:2]
                    m = (
                        1
                        - np.linalg.norm(
                            np.maximum(
                                np.abs((low + high)[None] / 2 - dense[:, None])
                                - (high - low)[None] / 2,
                                0,
                            ),
                            axis=-1,
                        )
                        / np.sqrt(bx.shape[1])
                    ) ** 4
                    m = np.sort(m, axis=1)
                    expected = (
                        m[:, -1] if len(low) == 1 else 0.7 * m[:, -1] + 0.3 * m[:, -2]
                    )
                    assert np.allclose(a[: len(expected)], expected, atol=1e-09, rtol=0)
                    checks.append(
                        dict(pool=pool, expert=j, partition=part, membership_match=True)
                    )
                if error:
                    a = np.sqrt(bx.shape[1]) - (a if len(low) else np.ones(len(a)))
                scores[part][:, j] = a
            print(
                "BOXES",
                ds,
                seed,
                rep,
                variant,
                theta,
                mode,
                pool,
                j,
                len(low),
                flush=True,
            )
            del low, high, prepared
            gc.collect()
        for part in parts:
            allscores[part].append((*info[part], scores[part]))
        del queries, bx
        gc.collect()
    rows = []
    saved = {}
    for value in MUS if mode == "tuning" else [mu]:
        for part in parts:
            y = (
                data["labels"]["train"][hold]
                if part == "validation"
                else data["labels"][part]
            )
            out = np.zeros((len(y), 3))
            for ids, pr, disagree, score in allscores[part]:
                vote = np.eye(3)[pr[:, 0]].astype(float)
                selected = score >= value * score.max(1, keepdims=True)
                w = score * selected
                total = w.sum(1, keepdims=True)
                w = np.divide(w, total, out=np.full_like(w, 0.25), where=total > 0)
                vote[disagree] = (np.eye(3)[pr[disagree]] * w[:, :, None]).sum(1)
                out[ids] += vote / (1 if part == "validation" else 3)
            assert np.isfinite(out).all() and np.allclose(out.sum(1), 1)
            pred = out.argmax(1)
            rows.append(
                dict(
                    dataset=ds,
                    seed=seed,
                    representation=rep,
                    variant=variant,
                    theta=theta,
                    mu=value,
                    partition=part,
                    **metrics(y, pred),
                )
            )
            if mode == "evaluation":
                saved[part + "_distribution"] = out
                saved[part + "_predictions"] = pred
                saved[part + "_labels"] = y
    pd.DataFrame(rows).to_csv(dest / "metrics.csv", index=False)
    if saved:
        np.savez_compressed(dest / "predictions.npz", **saved)
    np.savez_compressed(
        dest / "split_indices.npz", fit=fit, validation=hold, folds=data["folds"]
    )
    write(
        dest / "audit.json",
        dict(
            geometry=records,
            checks=checks,
            expert_sources=data["provenance"],
            source_hashes={
                str(p): hash_file(p)
                for p in [
                    Path(__file__),
                    B / "geometry.py",
                    SOURCE_ROOT / "fhdes/des/des_fh.py",
                    SOURCE_ROOT / "fhdes/util/fuzzy_hyperbox.py",
                ]
            },
            fit_rows=len(fit),
            validation_rows=len(hold),
            selection_partition="internal validation only",
        ),
    )
    write(
        dest / "complete.json",
        dict(complete=True, seconds=time.time() - start, author_prefix_check=True),
    )
    print("DONE", ds, seed, rep, variant, theta, mode, flush=True)


def verify_author(bx, correct, error, unused, theta):
    """Check the first 96 construction rows against the pinned author's routine."""
    n = min(96, len(bx))
    author = fh.DESFH(theta=theta, mu=0.99, mis_sample_based=error)
    author.DSEL_data_ = bx[:n]
    author.DSEL_processed_ = correct[:n]
    author.n_features_ = bx.shape[1]
    author.n_classifiers_ = 4
    for j in range(4):
        ids = np.flatnonzero(correct[:n, j] == (not error))
        author.setup_hyperboxs(ids, j)
        lo, hi = build_boxes(bx[:n][ids], theta=theta)
        reference = [b for b in author.HBoxes if int(b.clsr) == j]
        assert len(reference) == len(lo)
        if len(lo):
            np.testing.assert_array_equal(lo, np.stack([b.Min for b in reference]))
            np.testing.assert_array_equal(hi, np.stack([b.Max for b in reference]))


def metrics(y, p):
    m = classification(y, p)
    m["macro_precision"] = m.pop("precision")
    m["macro_recall"] = m.pop("recall")
    return m


def run(
    bundle,
    method,
    representation,
    dataset,
    seed,
    output,
    external_root,
    source_root,
    variant=None,
    theta=None,
    mu=None,
    mode="evaluation",
):
    global R, B, EXTERNAL_ROOT, c, fh, load, SOURCE_ROOT
    R = Path(output)
    if R.exists():
        raise FileExistsError("Choose a new output folder")
    EXTERNAL_ROOT = Path(external_root)
    source_root = Path(source_root)
    SOURCE_ROOT = source_root
    B = Path(__file__).resolve().parent
    d = load_bundle(bundle)
    data = {
        key: {part: d[part + "_" + key] for part in ["train", "dev", "test"]}
        for key in ["logits", "labels", "texts"]
    }
    data["prob"] = {
        part: softmax(data["logits"][part].astype(float), -1)
        for part in ["train", "dev", "test"]
    }
    data.update(fit=d["fit"], holdout=d["holdout"], folds=d["folds"], provenance=[])
    if method == "metades":
        R.mkdir(parents=True)
        rep = Representation(data, dataset, seed, representation, d["fit"])
        model = make_meta(data, rep, d["fit"], 90, R)
        results = predict_reference(data, rep, d["fit"], model, ["dev", "test"])
        arrays = {}
        for part in ["dev", "test"]:
            dist, pred = results["META-DES", part]
            arrays[part + "_distribution"] = dist
            arrays[part + "_predictions"] = pred
            arrays[part + "_labels"] = data["labels"][part]
        np.savez_compressed(R / "predictions.npz", **arrays)
    else:
        if (
            variant not in ["M", "C"]
            or theta is None
            or (mode == "evaluation" and mu is None)
        ):
            raise ValueError(
                "FH-DES requires variant/theta and evaluation also requires mu"
            )
        sys.path.insert(0, str(source_root / "deslib"))
        import deslib.util

        vendor = source_root / "fhdes"
        for name, path in [
            ("deslib.util.fuzzy_hyperbox", vendor / "util/fuzzy_hyperbox.py"),
            ("pjce_pinned_fh", vendor / "des/des_fh.py"),
        ]:
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        fh = module
        c = SimpleNamespace(Representation=Representation, pool_query=pool_query)
        load = lambda ds, s: data
        worker(dataset, seed, representation, variant, theta, mode, mu)
