"""Refactored final neural training; outputs always go to a new user-specified directory."""

import copy, json
from pathlib import Path
import numpy as np
import torch
from .models import Network, parameter_count
from .data import load_bundle, fit_scaler
from .fusion import PAIRS


def train(bundle, config, kind, destination):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(
            "Choose a new output directory; existing results are never overwritten"
        )
    d = load_bundle(bundle)
    cfg = json.loads(Path(config).read_text())
    m = cfg["models"][kind]
    scaler = fit_scaler(d)
    raw = np.asfortranarray(d["train_logits"].reshape(-1, 12), dtype=np.float32)
    if kind in ("binary_pairs", "global623"):
        all_x = scaler.transform(raw).astype(np.float32)
        x = torch.from_numpy(all_x[d["fit"]])
        vx = torch.from_numpy(all_x[d["holdout"]])
    else:
        x = torch.from_numpy(
            scaler.transform(np.asfortranarray(raw[d["fit"]])).astype(np.float32)
        )
        vx = torch.from_numpy(
            ((raw[d["holdout"]] - scaler.mean_) / scaler.scale_).astype(np.float32)
        )
    correct = (d["train_logits"].argmax(-1) == d["train_labels"][:, None]).astype(
        np.float32
    )
    members = PAIRS if kind in ("pjce", "binary_pairs") else [None]
    states = []
    logs = []
    for pair in members:
        model = Network(m["width"], m["outputs"])
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=cfg["learning_rate"],
            weight_decay=cfg["weight_decay"],
        )
        rng = np.random.default_rng(cfg["model_seed"])
        if kind == "stacking":
            targets = d["train_labels"]
            categorical = True
        elif kind == "pjce":
            i, j = pair
            targets = np.where(
                correct[:, i] > 0,
                np.where(correct[:, j] > 0, 0, 1),
                np.where(correct[:, j] > 0, 2, 3),
            )
            categorical = True
        else:
            targets = correct[:, list(pair)] if pair is not None else correct
            categorical = False
        y = torch.tensor(
            targets[d["fit"]], dtype=torch.long if categorical else torch.float32
        )
        vy = torch.tensor(targets[d["holdout"]], dtype=y.dtype)
        lossfn = (
            torch.nn.functional.cross_entropy
            if categorical
            else torch.nn.functional.binary_cross_entropy_with_logits
        )
        best = float("inf")
        stale = 0
        history = []
        for epoch in range(1, cfg["maximum_epochs"] + 1):
            model.train()
            order = rng.permutation(len(x))
            for k in range(0, len(order), cfg["batch_size"]):
                ids = order[k : k + cfg["batch_size"]]
                opt.zero_grad()
                loss = lossfn(model(x[ids]), y[ids])
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"])
                opt.step()
            model.eval()
            with torch.inference_mode():
                value = lossfn(model(vx), vy).item()
            if not np.isfinite(value):
                raise ValueError("Non-finite validation loss")
            history.append(value)
            if value < best - cfg["minimum_improvement"]:
                best = value
                state = copy.deepcopy(model.state_dict())
                bestepoch = epoch
                stale = 0
            else:
                stale += 1
            if stale >= cfg["patience"]:
                break
        states.append(state)
        logs.append(
            dict(
                pair=pair,
                best_epoch=bestepoch,
                epochs=epoch,
                validation_loss=best,
                history=history,
            )
        )
        print(kind, pair, "best epoch", bestepoch, flush=True)
    actual_parameters = parameter_count(m["width"], m["outputs"], members=len(members))
    if m["parameters"] and actual_parameters != m["parameters"]:
        raise ValueError("Configured parameter count does not match architecture")
    destination.mkdir(parents=True)
    torch.save(
        dict(
            states=states,
            logs=logs,
            width=m["width"],
            layers=2,
            kind=kind,
            parameters=actual_parameters,
            complete=True,
        ),
        destination / "model.pt",
    )
    np.savez(
        destination / "preprocessing.npz",
        mean=scaler.mean_,
        scale=scaler.scale_,
        fit=d["fit"],
        holdout=d["holdout"],
    )
    (destination / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
