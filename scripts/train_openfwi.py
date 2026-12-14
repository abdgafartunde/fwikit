"""Train OpenFWI velocity predictors on the benchmark training splits with CUDA."""

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

from seismic_inversion_ml.data.normalization import Normalization
from seismic_inversion_ml.data.paired import sha256_file
from seismic_inversion_ml.data.openfwi_training import OpenFWITrainingDataset, load_manifest
from seismic_inversion_ml.learned.workflow import (
    device_for_training,
    load_checkpoint,
    new_velocity_model,
)

ARMS = {
    "F0": ("flat", "compact-inversionnet-v1"),
    "F1": ("flat", "spatial-v1"),
    "M0": ("mixed", "compact-inversionnet-v1"),
    "M1": ("mixed", "spatial-v1"),
    "M2": ("mixed", "spatial-wide-v1"),
}
SEEDS = (17, 41, 73)
BATCH = 16
EPOCHS = 60
GPU_BUDGET_SECONDS = 900
LR = 0.001
SCALE = 3000.0


def save_report(path, report):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def tensor_data(ds, norm, ids, device):
    # Write each pair into allocated storage to avoid a stacked copy of the full dataset.
    x = np.empty((len(ids), 5, 1000, 70), dtype=np.float32)
    y = np.empty((len(ids), 1, 70, 70), dtype=np.float32)
    for i, sid in enumerate(ids):
        x[i], y[i] = map_sample(ds, norm, sid)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def map_sample(ds, norm, sid):
    x, y = ds.sample(sid)
    return norm.gather(x), norm.velocity(y)


def evaluate(model, x, y, *, predictions=False):
    model.eval()
    total = 0.0
    saved = []
    with torch.inference_mode():
        for i in range(0, len(x), BATCH):
            out = model(x[i:i+BATCH]).float()
            if not torch.isfinite(out).all().item():
                raise FloatingPointError("nonfinite evaluation")
            total += (out - y[i:i+BATCH]).abs().flatten(1).mean(1).sum().item()
            if predictions:
                saved.append(out.cpu().numpy())
    return total / len(x), np.concatenate(saved) if predictions else None


def update(model, opt, x, y):
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = model(x)
    loss = nn.functional.l1_loss(out.float(), y)
    if not torch.isfinite(loss).item():
        raise FloatingPointError("nonfinite training loss")
    loss.backward()
    gradients = [p.grad for p in model.parameters()]
    if any(g is None for g in gradients) or not torch.stack(
        [torch.isfinite(g).all() for g in gradients]
    ).all().item():
        raise FloatingPointError("nonfinite or missing gradients")
    opt.step()
    return loss.item()


def checkpoint(path, model, norm, identity, arm, seed, epoch):
    cpu_weights = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    temp = path.with_suffix(".tmp")
    torch.save(
        {"schema": 1, "architecture": model.architecture, "model": cpu_weights,
         "normalization": {"mean": norm.mean, "scale": norm.scale,
                           "velocity_bounds": norm.velocity_bounds, "record_nt": norm.record_nt},
         "manifest_sha256": identity, "arm": arm, "seed": seed, "epoch": epoch},
        temp,
    )
    temp.replace(path)


def metrics(predictions, labels, ids):
    if predictions.shape != labels.shape or not np.isfinite(predictions).all():
        raise ValueError("invalid validation prediction")
    if np.any(predictions < 0) or np.any(predictions > 1):
        raise ValueError("validation prediction outside velocity bounds")
    delta = (predictions.astype(np.float64) - labels.astype(np.float64)) * SCALE
    delta = delta[:, 0]
    lateral = delta - delta.mean(axis=-1, keepdims=True)
    families = np.array([sid.split("/")[0] for sid in ids])
    result = {}
    for family in ["All", *sorted(set(families))]:
        subset = np.s_[:] if family == "All" else families == family
        result[family] = {
            "models": int(len(delta[subset])),
            "mae_m_s": float(np.abs(delta[subset]).mean()),
            "deep_mae_m_s": float(np.abs(delta[subset, -23:]).mean()),
            "lateral_mse_m2_s2": float(np.mean(lateral[subset] ** 2)),
        }
    return result


def train_seed(args, arm, arch, seed, ds, norm, x, y, vx, vy, identity, device):
    path = args.output / arm / f"seed-{seed}"
    path.mkdir(parents=True)
    report = {
        "status": "running", "arm": arm, "seed": seed, "architecture": arch,
        "manifest_sha256": identity, "epochs": EPOCHS, "train_batch_size": BATCH,
        "adam_lr": LR, "max_training_seconds": GPU_BUDGET_SECONDS,
        "torch": str(torch.__version__), "numpy": np.__version__,
        "python": sys.version.split()[0], "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device), "precision": "BF16 autocast training",
        "history": [],
    }
    save_report(path / "report.json", report)
    try:
        torch.manual_seed(seed)
        model = new_velocity_model(arch).to(device)
        report["parameters"] = parameter_count(model)
        opt = torch.optim.Adam(model.parameters(), lr=LR, fused=True)
        rng = np.random.default_rng(seed)
        best, best_epoch = math.inf, None
        start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        for epoch in range(1, EPOCHS + 1):
            model.train()
            order = torch.from_numpy(rng.permutation(len(x))).to(device)
            total = 0.0
            for batch in order.split(BATCH):
                if time.perf_counter() - start > GPU_BUDGET_SECONDS:
                    raise TimeoutError(f"{arm} seed {seed} exceeded {GPU_BUDGET_SECONDS} seconds")
                total += len(batch) * update(model, opt, x[batch], y[batch])
            val, _ = evaluate(model, vx, vy)
            row = {"epoch": epoch, "training_l1": total / len(x), "validation_l1": val}
            report["history"].append(row)
            if val < best:
                best, best_epoch = val, epoch
                checkpoint(path / "best.pt", model, norm, identity, arm, seed, epoch)
            save_report(path / "report.json", report)
            if epoch % 5 == 0:
                print(f"{arm} seed {seed} epoch {epoch}: {row['training_l1']:.5f} / {val:.5f}",
                      flush=True)
        torch.cuda.synchronize()
        report["training_seconds"] = time.perf_counter() - start
        report["peak_gpu_bytes"] = torch.cuda.max_memory_allocated(device)
        report["best_epoch"] = best_epoch
        report["best_validation_l1"] = best
        best_model, _ = load_checkpoint(path / "best.pt", expected_manifest=identity, device=device)
        _, pred = evaluate(best_model, vx, vy, predictions=True)
        report["validation"] = metrics(pred, vy.cpu().numpy(), ds.splits["validation"])
        np.savez_compressed(path / "validation_predictions.npz", prediction=pred,
                            sample_id=np.array(ds.splits["validation"]))
        report["checkpoint_sha256"] = sha256_file(path / "best.pt")
        report["prediction_sha256"] = sha256_file(path / "validation_predictions.npz")
        report["status"] = "complete"
    except BaseException as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        save_report(path / "report.json", report)


def train_arms(args, device):
    previous = None
    manifest = load_manifest(args.manifest)
    identity = sha256_file(args.manifest)
    for arm in args.arms:
        dataset, arch = ARMS[arm]
        if dataset != previous:
            if previous is not None:
                del x, y, vx, vy, ds
                torch.cuda.empty_cache()
            t0 = time.perf_counter()
            ds = OpenFWITrainingDataset(args.data_root, manifest, dataset)
            norm, reference = Normalization.fit(ds, record_nt=700)
            x, y = tensor_data(ds, norm, ds.splits["train"], device)
            vx, vy = tensor_data(ds, norm, ds.splits["validation"], device)
            np.save(args.output / f"{dataset}-mean-velocity.npy", reference)
            print(f"{dataset}: loaded training and validation in {time.perf_counter()-t0:.1f}s",
                  flush=True)
            previous = dataset
        for seed in args.seeds:
            train_seed(args, arm, arch, seed, ds, norm, x, y, vx, vy, identity, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS))
    parser.add_argument("--seeds", choices=SEEDS, nargs="+", type=int, default=list(SEEDS))
    args = parser.parse_args()
    device = device_for_training("cuda")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA device must support the matched BF16 recipe")
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    args.output.mkdir(parents=True, exist_ok=False)
    train_arms(args, device)


if __name__ == "__main__":
    main()
