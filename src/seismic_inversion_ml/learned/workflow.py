"""Bounded GPU training and physical-unit evaluation, with frozen split IDs."""

from __future__ import annotations

import math
import os
import time
from dataclasses import asdict

import numpy as np
import torch
from torch import nn

from ..data.normalization import Normalization
from ..data.paired import canonical_hash
from ..evaluation import velocity_metrics
from .model import CompactInversionNet
from .spatial import RECORD_NT, SpatialInversionNet


def device_for_training(name):
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") not in ("0", ""):
        raise RuntimeError("disable MPS CPU fallback for the measured GPU runs")
    if name == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    raise RuntimeError(f"requested GPU {name!r} unavailable; no CPU training fallback")


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def seed_model(seed, device):
    torch.manual_seed(seed)
    if device.type == "mps":
        torch.mps.manual_seed(seed)
    elif device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    return CompactInversionNet().to(device)


def materialize(dataset, norm, ids):
    inputs, labels = [], []
    for sample_id in ids:
        x, v = dataset.sample(sample_id)
        inputs.append(norm.gather(x))
        labels.append(norm.velocity(v))
    return torch.from_numpy(np.stack(inputs)), torch.from_numpy(np.stack(labels))


def _batch(x, y, index, device):
    return x[index].to(device), y[index].to(device)


def _loss(model, x, y):
    out = model(x)
    loss = nn.functional.l1_loss(out, y)
    if not torch.isfinite(loss).item():
        raise FloatingPointError("nonfinite training or validation loss")
    return loss


def _step(model, opt, x, y):
    opt.zero_grad(set_to_none=True)
    loss = _loss(model, x, y)
    loss.backward()
    # One device-side reduction ensures no missing/nonfinite parameter gradients.
    grads = [p.grad for p in model.parameters()]
    if (
        any(g is None for g in grads)
        or not torch.stack([torch.isfinite(g).all() for g in grads]).all().item()
    ):
        raise FloatingPointError("missing/nonfinite gradient")
    opt.step()
    return loss.item()


@torch.no_grad()
def _evaluate_loss(model, x, y, device, batch_size):
    model.eval()
    total = 0.0
    for start in range(0, len(x), batch_size):
        sl = slice(start, start + batch_size)
        a, b = _batch(x, y, sl, device)
        total += _loss(model, a, b).item() * len(a)
    return total / len(x)


def _checkpoint(path, model, norm, identity, seed, epoch):
    torch.save(
        {
            "schema": 1,
            "architecture": model.architecture,
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "normalization": asdict(norm),
            "manifest_sha256": identity,
            "seed": seed,
            "epoch": epoch,
        },
        path,
    )


def new_velocity_model(architecture):
    if architecture == CompactInversionNet.architecture:
        return CompactInversionNet()
    if architecture in ("spatial-v1", "spatial-wide-v1"):
        return SpatialInversionNet(wide=architecture == "spatial-wide-v1")
    raise ValueError(f"unknown checkpoint architecture: {architecture}")


def load_checkpoint(path, *, expected_manifest=None, device="cpu"):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt["schema"] != 1:
        raise ValueError("incompatible checkpoint")
    if expected_manifest is not None and ckpt["manifest_sha256"] != expected_manifest:
        raise ValueError("checkpoint manifest mismatch")
    architecture = ckpt["architecture"]
    normalized = ckpt["normalization"]
    norm = Normalization(
        tuple(normalized["mean"]),
        tuple(normalized["scale"]),
        tuple(normalized["velocity_bounds"]),
        normalized.get("record_nt"),
    )
    if architecture in ("spatial-v1", "spatial-wide-v1") and norm.record_nt != RECORD_NT:
        raise ValueError(f"spatial checkpoints require a {RECORD_NT}-sample training window")
    model = new_velocity_model(architecture)
    model.load_state_dict(ckpt["model"], strict=True)
    return model.to(device).eval(), norm


def overfit(dataset, norm, config, output, device):
    identity = canonical_hash(dataset.manifest)
    ids = dataset.splits["train"][: config["overfit_samples"]]
    x, y = materialize(dataset, norm, ids)
    model = seed_model(config["overfit_seed"], device)
    opt = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    start = time.perf_counter()
    initial = _evaluate_loss(model, x, y, device, config["batch_size"])
    if initial <= 0:
        raise ValueError("overfit diagnostic requires nonzero initial loss")
    history = []
    rng = np.random.default_rng(config["overfit_seed"])
    for k in range(config["overfit_steps"]):
        if time.perf_counter() - start > config["max_wall_seconds_per_run"]:
            raise TimeoutError("overfit time budget exceeded")
        index = rng.permutation(len(x))[: config["batch_size"]]
        model.train()
        history.append(_step(model, opt, *_batch(x, y, index, device)))
        if (k + 1) % 40 == 0:
            print(f"overfit {k + 1}: {history[-1]:.6f}", flush=True)
    final = _evaluate_loss(model, x, y, device, config["batch_size"])
    path = output / "overfit.pt"
    _checkpoint(path, model, norm, identity, config["overfit_seed"], config["overfit_steps"])
    reloaded, _ = load_checkpoint(path, expected_manifest=identity, device=device)
    with torch.no_grad():
        probe = x[:2].to(device)
        reload_error = torch.max(torch.abs(model(probe) - reloaded(probe))).item()
    sync(device)
    return {
        "ids": list(ids),
        "initial_loss": initial,
        "final_loss": final,
        "ratio": final / initial,
        "reload_max_abs_error": reload_error,
        "history": history,
        "seconds": time.perf_counter() - start,
        "passed": final / initial <= config["overfit_max_loss_ratio"] and reload_error <= 1e-5,
    }


def train(dataset, norm, config, output, device, seed):
    identity = canonical_hash(dataset.manifest)
    x, y = materialize(dataset, norm, dataset.splits["train"])
    vx, vy = materialize(dataset, norm, dataset.splits["validation"])
    model = seed_model(seed, device)
    opt = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    best = math.inf
    best_epoch = None
    history = []
    ckpt = output / f"seed-{seed}.pt"
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        idx = rng.permutation(len(x))
        total = 0.0
        for offset in range(0, len(x), config["batch_size"]):
            if time.perf_counter() - start > config["max_wall_seconds_per_run"]:
                raise TimeoutError("training time budget exceeded")
            index = idx[offset : offset + config["batch_size"]]
            total += len(index) * _step(model, opt, *_batch(x, y, index, device))
        valid = _evaluate_loss(model, vx, vy, device, config["batch_size"])
        history.append({"epoch": epoch, "train_l1": total / len(x), "validation_l1": valid})
        if valid < best:
            best, best_epoch = valid, epoch
            _checkpoint(ckpt, model, norm, identity, seed, epoch)
        if epoch % 5 == 0:
            print(f"seed {seed} epoch {epoch}: {total / len(x):.6f} / {valid:.6f}", flush=True)
    sync(device)
    return {
        "seed": seed,
        "history": history,
        "best_epoch": best_epoch,
        "best_validation_l1": best,
        "seconds": time.perf_counter() - start,
        "checkpoint": ckpt.name,
    }


@torch.no_grad()
def predict_physical(model, norm, gathers, device="cpu"):
    """Predict physical m/s for a single canonical gather or batch."""
    x = np.asarray(gathers)
    single = x.ndim == 3
    if single:
        x = x[None]
    if x.ndim != 4:
        raise ValueError("expected canonical gather or batch")
    model.eval()
    pred = model(torch.from_numpy(norm.gather(x)).to(device)).cpu().numpy()
    result = norm.inverse_velocity(pred)
    return result[0] if single else result


def aggregate(rows):
    good = [r["metrics"] for r in rows if r["status"] == "ok"]
    return {
        "n_total": len(rows),
        "n_failed": len(rows) - len(good),
        "mean": {k: float(np.mean([v[k] for v in good])) for k in good[0]} if good else None,
        "median": {k: float(np.median([v[k] for v in good])) for k in good[0]} if good else None,
    }


def assess(dataset, norm, mean_velocity, output, device, run):
    model, reloaded = load_checkpoint(
        output / run["checkpoint"],
        expected_manifest=canonical_hash(dataset.manifest),
        device=device,
    )
    if reloaded != norm:
        raise ValueError("checkpoint normalization mismatch")
    rows = []
    predictions = []
    truths = []
    elapsed = 0.0
    for sample_id in dataset.splits["test"]:
        x, v = dataset.sample(sample_id)
        sync(device)
        start = time.perf_counter()
        try:
            pred = predict_physical(model, norm, x, device)
            sync(device)
            elapsed += time.perf_counter() - start
            rows.append({"id": sample_id, "status": "ok", "metrics": velocity_metrics(pred, v)})
        except (ValueError, FloatingPointError) as exc:
            sync(device)
            elapsed += time.perf_counter() - start
            rows.append({"id": sample_id, "status": "failed", "reason": str(exc)})
            pred = np.full_like(v, np.nan)
        predictions.append(pred)
        truths.append(v)
    np.savez_compressed(
        output / f"assessment-{run['seed']}.npz",
        prediction=np.stack(predictions),
        truth=np.stack(truths),
    )
    baseline = [
        {"id": sid, "status": "ok", "metrics": velocity_metrics(mean_velocity, v)}
        for sid, v in zip(dataset.splits["test"], truths, strict=True)
    ]
    return {
        "rows": rows,
        "metrics": aggregate(rows),
        "baseline_rows": baseline,
        "baseline": aggregate(baseline),
        "inference_seconds": elapsed,
    }
