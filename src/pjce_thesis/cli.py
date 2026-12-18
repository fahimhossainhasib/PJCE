"""Explicit commands; training and inference never overwrite experiment artifacts."""

import argparse, json, os
from pathlib import Path


def main():
    for name in [
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ]:
        os.environ[name] = "1"
    import torch

    torch.set_num_threads(1)
    p = argparse.ArgumentParser(prog="pjce-thesis")
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("train")
    q.add_argument("--data", required=True)
    q.add_argument("--config", default="configs/final.json")
    q.add_argument(
        "--model",
        choices=["pjce", "stacking", "global625", "binary_pairs", "global623"],
        required=True,
    )
    q.add_argument("--output", required=True)
    q = sub.add_parser("predict")
    q.add_argument("--data", required=True)
    q.add_argument("--checkpoint", required=True)
    q.add_argument("--preprocessing", required=True)
    q.add_argument(
        "--model",
        choices=["pjce", "stacking", "global625", "binary_pairs", "global623"],
        required=True,
    )
    q.add_argument("--unmasked", action="store_true")
    q.add_argument("--partition", choices=["dev", "test"], default="test")
    q.add_argument("--output", required=True)
    q = sub.add_parser("baseline")
    q.add_argument("--data", required=True)
    q.add_argument(
        "--model",
        choices=["uniform", "static", "pa", "pp", "chade", "echade"],
        required=True,
    )
    q.add_argument("--output", required=True)
    q = sub.add_parser("compare")
    q.add_argument("--first", required=True)
    q.add_argument("--second", required=True)
    q.add_argument("--data", required=True)
    q.add_argument("--output", required=True)
    q.add_argument("--seed", type=int, default=42)
    q = sub.add_parser("reference")
    q.add_argument("--data", required=True)
    q.add_argument("--model", choices=["metades", "fhdes"], required=True)
    q.add_argument("--representation", choices=["tfidf", "meanpool"], required=True)
    q.add_argument("--dataset", choices=["sentnob", "BSC"], required=True)
    q.add_argument("--seed", type=int, required=True)
    q.add_argument("--output", required=True)
    q.add_argument("--external-root", default="runs/from_scratch/reference_cache")
    q.add_argument("--source-root", default="third_party")
    q.add_argument("--variant", choices=["M", "C"])
    q.add_argument("--theta", type=float)
    q.add_argument("--mu", type=float)
    q.add_argument("--mode", choices=["evaluation", "tuning"], default="evaluation")
    a = p.parse_args()
    if a.command == "reference":
        from .baselines.reference import run

        run(
            a.data,
            a.model,
            a.representation,
            a.dataset,
            a.seed,
            a.output,
            a.external_root,
            a.source_root,
            a.variant,
            a.theta,
            a.mu,
            a.mode,
        )
    elif a.command == "train":
        from .training import train

        train(a.data, a.config, a.model, a.output)
    elif a.command == "baseline":
        from .baselines.runner import evaluate

        evaluate(a.data, a.model, a.output)
    elif a.command == "predict":
        import numpy as np
        from .data import load_bundle
        from .fusion import predict
        from .metrics import classification

        out = Path(a.output)
        if out.exists():
            raise FileExistsError(out)
        d = load_bundle(a.data)
        with np.load(a.preprocessing) as s:
            mean, scale = (s["mean"], s["scale"])
        ck = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
        dist = predict(
            ck, d[a.partition + "_logits"], mean, scale, a.model, not a.unmasked
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            distribution=dist,
            predictions=dist.argmax(-1),
            labels=d[a.partition + "_labels"],
        )
        print(
            json.dumps(
                classification(d[a.partition + "_labels"], dist.argmax(-1)), indent=2
            )
        )
    elif a.command == "compare":
        import numpy as np
        from .data import load_bundle
        from .statistics import paired

        out = Path(a.output)
        if out.exists():
            raise FileExistsError(out)
        d = load_bundle(a.data)
        with np.load(a.first) as x:
            first = x["predictions"]
        with np.load(a.second) as x:
            second = x["predictions"]
        result = paired(d["test_labels"], first, second, d["test_texts"], seed=a.seed)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
