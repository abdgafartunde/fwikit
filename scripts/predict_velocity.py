"""Predict a velocity map from one seismic gather using a trained checkpoint."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from seismic_inversion_ml.data.paired import GATHER_SHAPE, canonical_hash, sha256_file
from seismic_inversion_ml.learned.workflow import load_checkpoint, predict_physical, sync


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--manifest", type=Path, help="Require the checkpoint to match this training manifest"
    )
    parser.add_argument("--gather", type=Path, required=True)
    parser.add_argument(
        "--record-nt",
        type=int,
        help="Use the first N measured samples (defaults to the checkpoint's training window)",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("requested MPS is unavailable")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested CUDA is unavailable")
    device = torch.device(args.device)
    x = np.load(args.gather, allow_pickle=False, mmap_mode="r")
    if (
        not isinstance(x, np.ndarray)
        or x.shape != GATHER_SHAPE
        or x.dtype not in (np.dtype("float32"), np.dtype("float64"))
        or not np.isfinite(x).all()
    ):
        raise ValueError("expected one finite real (5,1000,70) raw gather")
    manifest_digest = None
    if args.manifest:
        raw_manifest = args.manifest.read_bytes()
        manifest = json.loads(raw_manifest)
        # Mixed-family experiments recorded a digest of the original manifest bytes.
        manifest_digest = (
            hashlib.sha256(raw_manifest).hexdigest()
            if "development" in manifest else canonical_hash(manifest)
        )
    model, norm = load_checkpoint(args.checkpoint, expected_manifest=manifest_digest, device=device)
    inference_norm = norm.for_observed_window(args.record_nt)
    sync(device)
    start = time.perf_counter()
    pred = predict_physical(model, inference_norm, x, device=device)
    sync(device)
    elapsed = time.perf_counter() - start
    args.output.mkdir(parents=True, exist_ok=False)
    np.save(args.output / "velocity.npy", pred)
    record = {
        "shape": list(pred.shape),
        "architecture": model.architecture,
        "units": "m/s",
        "velocity_sha256": sha256_file(args.output / "velocity.npy"),
        "device": args.device,
        "verified_manifest_sha256": manifest_digest,
        "training_record_nt": norm.record_nt or GATHER_SHAPE[1],
        "record_nt": inference_norm.record_nt or GATHER_SHAPE[1],
        "inference_seconds": elapsed,
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "gather_sha256": sha256_file(args.gather),
        "range_m_s": [float(pred.min()), float(pred.max())],
        "scope": "Learned velocity estimate for the acquisition used in training.",
    }
    (args.output / "summary.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
