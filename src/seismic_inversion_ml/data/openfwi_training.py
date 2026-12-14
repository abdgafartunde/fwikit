"""Read verified OpenFWI shards for mixed-family training and validation."""

import json
from pathlib import Path

import numpy as np

from .paired import GATHER_SHAPE, VELOCITY_SHAPE, sha256_file

FAMILIES = ("FlatVel-A", "CurveVel-A")
RECORD_NT = 700
BOUNDS = (1500.0, 4500.0)


def parse_id(sample_id):
    family, location = sample_id.split("/")
    shard_text, row_text = location.split(":")
    shard, row = int(shard_text), int(row_text)
    if (
        family not in FAMILIES
        or location != f"{shard}:{row}"
        or not 1 <= shard <= 60
        or not 0 <= row < 500
    ):
        raise ValueError(f"invalid sample ID: {sample_id}")
    return family, shard, row


def split_shards(ids):
    return {(family, shard) for family, shard, _ in map(parse_id, ids)}


def pair_paths(root, family, shard):
    if family not in FAMILIES or not 1 <= shard <= 60:
        raise ValueError("invalid pair identity")
    return (
        Path(root) / family / "data" / f"data{shard}.npy",
        Path(root) / family / "model" / f"model{shard}.npy",
    )


def open_array(path, sample_shape, expected=None):
    value = np.load(path, mmap_mode="r", allow_pickle=False)
    if value.shape != (500, *sample_shape) or value.dtype != np.dtype("<f4"):
        raise ValueError(f"wrong shape or type for {path.name}: {value.shape}, {value.dtype}")
    if path.stat().st_size != value.offset + value.nbytes:
        raise ValueError(f"file length inconsistent with array payload: {path.name}")
    metadata = {
        "shape": list(value.shape), "dtype": "float32",
        "bytes": path.stat().st_size, "sha256": sha256_file(path),
    }
    if expected is not None and metadata != expected:
        raise ValueError(f"manifest mismatch for {path.name}")
    return value, metadata


def observed_gather(values):
    if values.shape != GATHER_SHAPE:
        raise ValueError("invalid Vel-A gather shape")
    result = np.zeros(GATHER_SHAPE, dtype=np.float32)
    result[:, :RECORD_NT, :] = values[:, :RECORD_NT, :]
    return result


class OpenFWITrainingDataset:
    """A development split adapter for the existing normalization and trainer."""

    def __init__(self, root, manifest, arm):
        if manifest["schema"] != 1 or manifest["record_nt"] != RECORD_NT:
            raise ValueError("unsupported development manifest")
        selected = manifest["development"][arm]
        if set(selected) != {"train", "validation"}:
            raise ValueError("development requires exactly train and validation")
        self.splits = {key: tuple(value) for key, value in selected.items()}
        if any(not ids for ids in self.splits.values()):
            raise ValueError("empty development split")
        ids = self.splits["train"] + self.splits["validation"]
        members = frozenset(ids)
        if len(members) != len(ids):
            raise ValueError("duplicate sample in development split")
        shards = split_shards(ids)
        if any(shard >= 49 for _, shard in shards):
            raise ValueError("holdout ID in development manifest")
        self.bounds = BOUNDS
        self._members = members
        self._arrays = {}
        for family, shard in sorted(shards):
            meta = manifest["shards"][f"{family}/{shard}"]
            gather_path, velocity_path = pair_paths(root, family, shard)
            self._arrays[family, shard] = (
                open_array(gather_path, GATHER_SHAPE, meta["gather"])[0],
                open_array(velocity_path, VELOCITY_SHAPE, meta["velocity"])[0],
            )

    def sample(self, sample_id):
        if sample_id not in self._members:
            raise KeyError(f"sample does not belong to this development arm: {sample_id}")
        family, shard, row = parse_id(sample_id)
        traces, velocities = self._arrays[family, shard]
        gather = observed_gather(traces[row])
        velocity = np.array(velocities[row])
        if (
            not np.isfinite(gather).all()
            or not np.isfinite(velocity).all()
            or np.any(velocity < BOUNDS[0])
            or np.any(velocity > BOUNDS[1])
        ):
            raise ValueError(f"invalid development sample: {sample_id}")
        return gather, velocity


def load_manifest(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
