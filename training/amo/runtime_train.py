"""Batched trainer for teacher-generated runtime sequences (RUNTIME-DESIGN.md §5).

Reads the `runtime_dataset.save` directory, trains `RuntimeTensorModel` with minibatches of
whole sequences, folds input normalisation (and the zeroed input columns) into the GRU input
weights and output normalisation into the values head, then writes `amo.runtime.gru/1` with
`export_runtime_model`. The exported model consumes raw host units, so C++ is unchanged.

    python -m training.amo.runtime_train DATASET_DIR OUT.runtime.json [--epochs 60]
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .contracts import TensorSchema
from .runtime_model import INPUT_CATEGORIES, RuntimeTensorModel, export_runtime_model


def load(directory):
    directory = Path(directory)
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    with np.load(directory / "sequences.npz") as data:
        arrays = {k: data[k] for k in data.files}
    return meta, arrays


def build_model(meta):
    schemas = {name: TensorSchema(tuple(s["axes"]), tuple(s["padded_shape"])) for name, s in meta["schemas"].items()}
    return RuntimeTensorModel(meta["input_widths"], meta["hidden_width"], schemas)


def _unroll(model, x, h=None):
    """x [B, T, I] -> values [B, T, O], logits [B, T, O]."""
    B, T, _ = x.shape
    h = torch.zeros(B, model.hidden_width, device=x.device) if h is None else h
    states = []
    for t in range(T):
        h = model.cell(x[:, t], h)
        states.append(h)
    H = torch.stack(states, 1)
    return model.values(H), model.presence(H)


def fold(model, in_mean, in_scale, in_mask, out_mean, out_scale):
    """Make the trained normalised model consume and produce raw units, exactly.

    GRU input gates use W x' + b with x' = mask * (x - mu) / sigma, so
    W' = W * (mask / sigma) and b' = b - W' mu. Values head: y = scale * y' + mean.
    """
    with torch.no_grad():
        factor = (in_mask / in_scale)[None, :]
        W = model.cell.weight_ih * factor
        model.cell.bias_ih.sub_(W @ in_mean)
        model.cell.weight_ih.copy_(W)
        model.values.weight.mul_(out_scale[:, None])
        model.values.bias.mul_(out_scale).add_(out_mean)


def train(meta, arrays, *, epochs, batch=64, learning_rate=3e-3, mask_weight=0.1, seed=7,
          patience=10, log=print, threads=None):
    if threads:
        torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(meta)
    inputs = torch.tensor(arrays["inputs"])
    targets = torch.tensor(arrays["targets"])
    weights = torch.tensor(arrays["weights"])
    split = arrays["split"]
    presence = torch.tensor(np.asarray(meta["presence"], np.float32))
    varying = torch.tensor(np.asarray(meta["varying"], bool))
    in_mask = torch.tensor(np.asarray(meta["input_mask"], np.float32))
    train_idx, val_idx = np.flatnonzero(split == 0), np.flatnonzero(split == 1)
    if not train_idx.size:
        raise ValueError("No training sequences")

    flat_in = inputs[train_idx].reshape(-1, inputs.shape[-1])
    in_mean = flat_in.mean(0)
    in_std = flat_in.std(0)
    in_mask = in_mask * (in_std > 1e-6).float()          # constant columns carry no information
    in_scale = torch.where(in_std > 1e-6, in_std, torch.ones_like(in_std))
    in_mean = in_mean * in_mask
    flat_out = targets[train_idx].reshape(-1, targets.shape[-1])
    out_mean = flat_out.mean(0)
    out_std = flat_out.std(0)
    out_scale = torch.where(varying & (out_std > 1e-9), out_std, torch.full_like(out_std, 1e-6))

    def normalise_in(x):
        return (x - in_mean) / in_scale * in_mask

    def loss_of(index, train_mode):
        x = normalise_in(inputs[index])
        y = (targets[index] - out_mean) / out_scale
        w = weights[index]
        values, logits = _unroll(model, x)
        err = (values - y).square()
        if varying.any():
            per_event = err[..., varying].mean(-1)
        else:
            per_event = err.mean(-1)
        value_loss = (per_event * w).sum() / w.sum().clamp_min(1e-9)
        bce = nn.functional.binary_cross_entropy_with_logits(logits, presence.expand_as(logits))
        return value_loss + mask_weight * bce, value_loss

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    best, best_state, stale, history = math.inf, None, 0, []
    for epoch in range(epochs):
        began = time.time()
        model.train()
        order = rng.permutation(train_idx)
        total, count = 0.0, 0
        for start in range(0, order.size, batch):
            index = torch.tensor(order[start:start + batch])
            optimizer.zero_grad(set_to_none=True)
            loss, value_loss = loss_of(index, True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(value_loss) * index.numel()
            count += index.numel()
        scheduler.step()
        model.eval()
        with torch.no_grad():
            val = float(loss_of(torch.tensor(val_idx), False)[1]) if val_idx.size else total / count
        history.append({"epoch": epoch + 1, "train": total / count, "validation": val,
                        "seconds": round(time.time() - began, 2)})
        log(json.dumps(history[-1]))
        if val < best - 1e-6:
            best, stale = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    fold(model, in_mean, in_scale, in_mask, out_mean, out_scale)
    return model, {"history": history, "best_validation": best,
                   "input_mask": in_mask.tolist(), "epochs_run": len(history)}


def check_presence(model, arrays, meta):
    """Presence must be exactly right on every event or the host rejects the event."""
    x = torch.tensor(arrays["inputs"][:32])
    with torch.no_grad():
        _, logits = _unroll(model, x)
    predicted = (logits.sigmoid() >= meta["mask_threshold"]).numpy()
    expected = np.asarray(meta["presence"], bool)
    wrong = int((predicted != expected[None, None]).sum())
    return wrong


def raw_error(model, arrays, meta, index):
    """Mean absolute raw error on varying coordinates (after bounds clamping), and at c = 0."""
    x = torch.tensor(arrays["inputs"][index])
    with torch.no_grad():
        values, _ = _unroll(model, x)
    values = values.numpy()
    bounds = np.asarray(meta["flat_bounds"])
    values = np.clip(values, bounds[:, 0], bounds[:, 1])
    y = arrays["targets"][index]
    varying = np.asarray(meta["varying"], bool)
    err = np.abs(values - y)[..., varying]
    wave = arrays["inputs"][index][..., -8:]
    zero = ~np.any(np.abs(wave) > 1e-6, axis=-1)
    return {"mae": float(err.mean()) if err.size else 0.0,
            "mae_at_zero_knobs": float(err[zero].mean()) if zero.any() and err.size else 0.0,
            "max_at_zero_knobs": float(err[zero].max()) if zero.any() and err.size else 0.0}


def golden_inputs(meta, arrays, count=8):
    widths = meta["input_widths"]
    out = []
    for vector in arrays["inputs"][0][:count]:
        offset, event = 0, {}
        for category in INPUT_CATEGORIES:
            event[category] = [float(v) for v in vector[offset:offset + widths[category]]]
            offset += widths[category]
        out.append(event)
    return out


def export(path, model, meta, arrays, report):
    bounds, offset = {}, 0
    flat = meta["flat_bounds"]
    for name, schema in meta["schemas"].items():
        count = math.prod(schema["padded_shape"])
        bounds[name] = [list(b) for b in flat[offset:offset + count]]
        offset += count
    return export_runtime_model(Path(path), model, ontology=meta["ontology"],
                                period_samples=meta["clock"]["period_samples"],
                                phase_samples=meta["clock"]["phase_samples"],
                                mask_threshold=meta["mask_threshold"],
                                available_ram_bytes=meta.get("available_ram_bytes", 64 << 20),
                                bounds=bounds, golden_inputs=golden_inputs(meta, arrays),
                                training_metadata={"teacher": meta.get("provenance", {}), **report})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--threads", type=int, default=None)
    args = parser.parse_args(argv)
    meta, arrays = load(args.dataset)
    model, report = train(meta, arrays, epochs=args.epochs, batch=args.batch, learning_rate=args.lr,
                          patience=args.patience, threads=args.threads)
    wrong = check_presence(model, arrays, meta)
    if wrong:
        raise SystemExit(f"presence head wrong on {wrong} elements; not exported")
    split = arrays["split"]
    report["train_error"] = raw_error(model, arrays, meta, np.flatnonzero(split == 0)[:256])
    if (split == 1).any():
        report["validation_error"] = raw_error(model, arrays, meta, np.flatnonzero(split == 1))
    export(args.output, model, meta, arrays, report)
    (args.output.parent / (args.output.stem + ".report.json")).write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=1))


if __name__ == "__main__":
    main()
