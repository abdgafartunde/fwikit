"""Paired data, independent splits, normalization and learned inversion."""

import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from seismic_inversion_ml.data.normalization import Normalization
from seismic_inversion_ml.data.paired import (
    GATHER_SHAPE,
    VELOCITY_SHAPE,
    PairedDataset,
    build_manifest,
    canonical_hash,
)


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for folder in ("data", "model"):
            (self.root / folder).mkdir()
        rng = np.random.default_rng(5)
        for shard, count, offset in ((1, 5, 0), (2, 2, 900)):
            x = rng.normal(size=(count, *GATHER_SHAPE)).astype(np.float32) + offset
            v = rng.uniform(1800, 3600, size=(count, *VELOCITY_SHAPE)).astype(np.float32)
            np.save(self.root / f"data/data{shard}.npy", x)
            np.save(self.root / f"model/model{shard}.npy", v)
        self.cfg = {
            "dataset": "synthetic-layered-v1",
            "train_shards": [1],
            "test_shards": [2],
            "selection_seed": 45,
            "training_samples": 3,
            "validation_samples": 2,
            "test_samples": 2,
            "velocity_bounds_m_s": [1500.0, 4500.0],
        }
        self.manifest = build_manifest(self.root, self.cfg)

    def test_deterministic_manifest_mapping_and_disjointness(self):
        self.assertEqual(
            canonical_hash(self.manifest), canonical_hash(build_manifest(self.root, self.cfg))
        )
        ds = PairedDataset(self.root, self.manifest)
        self.assertEqual(ds.audit(), {"train": 3, "validation": 2, "test": 2})
        self.assertIsInstance(ds.arrays["1"][0], np.memmap)
        for split in ds.splits:
            for sid in ds.splits[split]:
                shard, index = map(int, sid.split(":"))
                x, v = ds.sample(sid)
                np.testing.assert_array_equal(
                    x, np.load(self.root / f"data/data{shard}.npy", mmap_mode="r")[index]
                )
                np.testing.assert_array_equal(
                    v, np.load(self.root / f"model/model{shard}.npy", mmap_mode="r")[index]
                )

    def test_normalization_no_test_access_and_roundtrip(self):
        ds = PairedDataset(self.root, self.manifest)
        original = ds.sample

        def train_only(sid):
            self.assertIn(sid, ds.splits["train"])
            return original(sid)

        with patch.object(ds, "sample", side_effect=train_only):
            norm, mean = Normalization.fit(ds)
        x = np.stack([ds.sample(sid)[0] for sid in ds.splits["train"]])
        v = np.stack([ds.sample(sid)[1] for sid in ds.splits["train"]])
        np.testing.assert_allclose(norm.mean, x.mean(axis=(0, 2, 3), dtype=np.float64), atol=1e-12)
        np.testing.assert_allclose(norm.scale, x.std(axis=(0, 2, 3), dtype=np.float64), rtol=1e-12)
        np.testing.assert_allclose(mean, v.mean(axis=0, dtype=np.float64), rtol=1e-7)
        np.testing.assert_allclose(norm.inverse_gather(norm.gather(x)), x, atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(norm.inverse_velocity(norm.velocity(v)), v, atol=0.001)
        self.assertGreater(norm.gather(ds.sample(ds.splits["test"][0])[0]).mean(), 800)

    def test_invalid_manifests_and_shards(self):
        for mutation in ("overlap", "partition", "path", "axes", "row"):
            bad = copy.deepcopy(self.manifest)
            if mutation == "overlap":
                bad["splits"]["validation"][0] = bad["splits"]["train"][0]
            elif mutation == "partition":
                bad["splits"]["test"][0] = "1:0"
            elif mutation == "path":
                bad["shards"]["1"]["gather"]["path"] = "../data1.npy"
            elif mutation == "axes":
                bad["gather_axes"] = ["time", "shot", "receiver"]
            else:
                bad["splits"]["train"][0] = "1:500"
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                PairedDataset(self.root, bad)
        with (self.root / "data/data1.npy").open("ab") as stream:
            stream.write(b"x")
        with self.assertRaises(ValueError):
            PairedDataset(self.root, self.manifest)

    def test_observed_window_statistics_mask_and_roundtrip(self):
        dataset = PairedDataset(self.root, self.manifest)
        nt = 700
        norm, _ = Normalization.fit(dataset, record_nt=nt)
        early = np.stack([dataset.sample(sid)[0][:, :nt] for sid in dataset.splits["train"]])
        np.testing.assert_allclose(norm.mean, early.mean(axis=(0, 2, 3), dtype=float))
        np.testing.assert_allclose(norm.scale, early.std(axis=(0, 2, 3), dtype=float))
        gather, _ = dataset.sample(dataset.splits["test"][0])
        changed = gather.copy()
        changed[:, nt:] += 100
        np.testing.assert_array_equal(norm.gather(gather), norm.gather(changed))
        restored = norm.inverse_gather(norm.gather(gather))
        np.testing.assert_allclose(restored[:, :nt], gather[:, :nt], rtol=1e-6)
        np.testing.assert_allclose(restored[:, nt:], 0.0, atol=1e-7)

    def test_shorter_inference_window_keeps_training_statistics(self):
        full = Normalization((3,) * 5, (2,) * 5, (1500, 4500))
        early = full.for_observed_window(700)
        raw = np.ones(GATHER_SHAPE, dtype=np.float32)
        masked = raw.copy()
        masked[:, 700:] = 0.0
        np.testing.assert_array_equal(early.gather(raw), full.gather(masked))
        np.testing.assert_array_equal(early.gather(raw)[:, 700:], -1.5)
        self.assertIsNone(full.record_nt)
        self.assertIs(early.for_observed_window(), early)
        for invalid in (0, -1, True, 701, 1001):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                early.for_observed_window(invalid)

    def test_official_split_rejects_leakage(self):
        cfg = self.cfg | {"dataset": "FlatVel-A"}
        with self.assertRaises(ValueError):
            build_manifest(self.root, cfg)

    def test_nonfinite_selected_data_rejected(self):
        ds = PairedDataset(self.root, self.manifest)
        shard, row = map(int, ds.splits["train"][0].split(":"))
        x = np.load(self.root / f"data/data{shard}.npy", mmap_mode="r+")
        x[row, 0, 0, 0] = np.nan
        x.flush()
        with self.assertRaises(ValueError):
            ds.audit()


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch not installed")
class LearningTests(unittest.TestCase):
    def test_prediction_receipt_records_observed_and_training_windows(self):
        import torch

        from scripts import predict_velocity
        from seismic_inversion_ml.learned.model import CompactInversionNet
        from seismic_inversion_ml.learned.workflow import predict_physical

        torch.set_num_threads(1)
        model = CompactInversionNet().eval()
        norm = Normalization((3,) * 5, (2,) * 5, (1500, 4500))
        raw = np.ones(GATHER_SHAPE, dtype=np.float32)
        masked = raw.copy()
        masked[:, 700:] = 0.0
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "test.pt"
            checkpoint.touch()
            gather = root / "gather.npy"
            np.save(gather, raw)
            out = root / "prediction"
            args = [
                "predict_velocity.py",
                "--checkpoint",
                str(checkpoint),
                "--gather",
                str(gather),
                "--output",
                str(out),
                "--record-nt",
                "700",
            ]
            with (
                patch("sys.argv", args),
                patch.object(predict_velocity, "load_checkpoint", return_value=(model, norm)),
            ):
                predict_velocity.main()
            receipt = json.loads((out / "summary.json").read_text())
            self.assertEqual((receipt["training_record_nt"], receipt["record_nt"]), (1000, 700))
            np.testing.assert_array_equal(
                np.load(out / "velocity.npy"), predict_physical(model, norm, masked)
            )

    def test_shape_gradient_checkpoint_and_physical_inference(self):
        import torch

        from seismic_inversion_ml.learned.model import CompactInversionNet
        from seismic_inversion_ml.learned.workflow import (
            _checkpoint,
            load_checkpoint,
            predict_physical,
        )

        torch.set_num_threads(1)
        torch.manual_seed(4)
        model = CompactInversionNet()
        x = torch.randn(2, *GATHER_SHAPE)
        y = model(x)
        self.assertEqual(tuple(y.shape), (2, *VELOCITY_SHAPE))
        self.assertTrue(((0 < y) & (y < 1)).all().item())
        y.mean().backward()
        self.assertTrue(
            all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        )
        with self.assertRaises(ValueError):
            model(x[:, :, :999])
        norm = Normalization((0,) * 5, (1,) * 5, (1500, 4500))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            _checkpoint(path, model, norm, "identity", 4, 1)
            reload, transform = load_checkpoint(path, expected_manifest="identity")
            self.assertEqual(norm, transform)
            model.eval()
            with torch.no_grad():
                torch.testing.assert_close(model(x), reload(x))
            out = predict_physical(reload, norm, x.numpy())
            self.assertEqual(out.shape, (2, *VELOCITY_SHAPE))
            self.assertTrue(np.isfinite(out).all() and np.all((out >= 1500) & (out <= 4500)))
            with self.assertRaises(ValueError):
                load_checkpoint(path, expected_manifest="wrong")

            # Historical checkpoints predate the window metadata.
            legacy = torch.load(path, map_location="cpu", weights_only=True)
            legacy["normalization"].pop("record_nt")
            torch.save(legacy, path)
            self.assertEqual(load_checkpoint(path)[1], norm)

            window = Normalization(norm.mean, norm.scale, norm.velocity_bounds, record_nt=700)
            _checkpoint(path, model, window, "identity", 4, 1)
            self.assertEqual(load_checkpoint(path, expected_manifest="identity")[1], window)

    def test_spatial_checkpoint_through_prediction_command(self):
        import hashlib

        import torch

        from scripts import predict_velocity
        from seismic_inversion_ml.learned.spatial import SpatialInversionNet
        from seismic_inversion_ml.learned.workflow import _checkpoint

        torch.set_num_threads(1)
        model = SpatialInversionNet(wide=True).eval()
        norm = Normalization((0,) * 5, (1,) * 5, (1500, 4500), record_nt=700)
        raw = np.random.default_rng(8).normal(size=GATHER_SHAPE).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "development.json"
            manifest.write_bytes(b'{ "development": {} }\n')
            identity = hashlib.sha256(manifest.read_bytes()).hexdigest()
            checkpoint = root / "spatial.pt"
            _checkpoint(checkpoint, model, norm, identity, 17, 1)
            gather = root / "gather.npy"
            np.save(gather, raw)
            out = root / "prediction"
            args = [
                "predict_velocity.py",
                "--checkpoint", str(checkpoint),
                "--manifest", str(manifest),
                "--gather", str(gather),
                "--output", str(out),
            ]
            with patch("sys.argv", args):
                predict_velocity.main()
            receipt = json.loads((out / "summary.json").read_text())
            self.assertEqual(receipt["architecture"], model.architecture)
            self.assertEqual(receipt["verified_manifest_sha256"], identity)
            self.assertEqual(receipt["record_nt"], 700)
            with torch.inference_mode():
                expected = model(torch.from_numpy(norm.gather(raw))[None]).numpy()[0]
            np.testing.assert_array_equal(np.load(out / "velocity.npy"), norm.inverse_velocity(expected))

    def test_training_device_has_no_cpu_fallback(self):
        from seismic_inversion_ml.learned.workflow import device_for_training

        with self.assertRaises(RuntimeError):
            device_for_training("cpu")
