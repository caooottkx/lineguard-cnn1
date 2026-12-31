"""Offline regression tests. No training loop or third-party test runner required."""

import csv
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from lineguard.ablations import NEW, ground_truth, transform
from lineguard.classical import masks, nearest
from lineguard.cnn import CNN, check
from lineguard.innovation import detect, encode
from lineguard.paths import MODELS, ROOT
from lineguard.run import MODES, SEEDS, cases, load
from lineguard.stress import stress_cases


class DetectorTests(unittest.TestCase):
    def setUp(self):
        grid = np.indices((8, 8)).sum(0) % 2
        self.image = np.where(grid, 11, 4)[None]

    def test_ramp_needs_detrending(self):
        q = self.image.copy()
        q[:, 2:4, :] = np.arange(4, 12)
        self.assertFalse(detect(q, affine=False).any())
        np.testing.assert_array_equal(detect(q)[0], ground_truth("H", 2))
        v = q.transpose(0, 2, 1)
        np.testing.assert_array_equal(detect(v)[0], ground_truth("V", 2))

    def test_isolated_row(self):
        q = self.image.copy()
        q[:, 3, :] = 8
        self.assertFalse(detect(q).any())
        self.assertEqual(detect(q, adjacent=False).sum(), 8)

    def test_replacement_and_second_channel_are_independent(self):
        q = self.image.copy()
        q[:, 1:3] = 16
        expected = detect(q)
        self.assertEqual(expected.sum(), 16)
        for mode in ("aug", "mask", "replace", "full"):
            z = encode(q, mode)
            signal = np.where(expected, 0.5, q / 16) if mode in ("replace", "full") else q / 16
            np.testing.assert_array_equal(z[..., 0], signal)
            np.testing.assert_array_equal(
                z[..., 1], expected if mode in ("mask", "full") else np.zeros_like(expected)
            )

    def test_oracle_cannot_run_without_ground_truth(self):
        with self.assertRaises(ValueError):
            transform(self.image, "oracle")

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            detect(np.zeros((1, 7, 8)))
        with self.assertRaises(ValueError):
            detect(self.image, direction="invalid")


class ExperimentTests(unittest.TestCase):
    def test_analytic_gradient(self):
        check()

    def test_training_data_and_scenarios(self):
        tx, ty = load("tra")
        x, y = load("tes")
        self.assertEqual(tx.shape, (3823, 8, 8))
        self.assertEqual(x.shape, (1797, 8, 8))
        self.assertEqual(len(np.unique(ty)), 10)
        self.assertEqual(len(np.unique(y)), 10)
        self.assertEqual(sum(1 for _ in cases(x[:1])), 85)
        self.assertEqual(sum(1 for _ in stress_cases(x[:1])), 221)

    def test_model_archive(self):
        with ZipFile(MODELS / "checkpoints.zip") as archive:
            expected = {f"{m}_{s}.npz" for m in (*MODES, *NEW) for s in SEEDS}
            self.assertEqual(set(archive.namelist()), expected)
            self.assertIsNone(archive.testzip())
            with TemporaryDirectory() as tmp:
                local = Path(tmp) / "full_11.npz"
                local.write_bytes(archive.read(local.name))
                for a, b in zip(CNN.load(local).params, CNN.load(MODELS / local.name).params):
                    np.testing.assert_array_equal(a, b)

    def test_readme_examples(self):
        x, y = load("tes")
        ix = [33, 2]
        q = x[ix].copy()
        q[:, 2:4, :] = np.arange(4, 12)
        np.testing.assert_array_equal(y[ix], [5, 2])
        for mode, expected in [("full", [5, 1]), ("aug", [9, 2])]:
            net = CNN.load(MODELS / f"{mode}_11.npz")
            np.testing.assert_array_equal(net.forward(encode(q, mode)).argmax(1), expected)

    def test_masked_distance_against_direct_computation(self):
        tx, ty = load("tra")
        q = load("tes")[0][:6]
        for m in masks(q):
            manual = []
            for image, mask in zip(q, m):
                dist = (((tx - image) ** 2) * (~mask)).sum((1, 2))
                manual.append(ty[dist.argmin()])
            np.testing.assert_array_equal(nearest(q, m, tx, ty), manual)

    def test_no_overwrite(self):
        with TemporaryDirectory() as tmp:
            p = subprocess.run(
                [sys.executable, "-m", "lineguard", "summary", "--out", tmp],
                check=False,
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(p.returncode, 2)
            self.assertIn("already exists", p.stderr)

    def test_reference_scores(self):
        with (ROOT / "results" / "comparison.csv").open() as f:
            rows = {r["model"]: float(r["damaged"]) for r in csv.DictReader(f)}
        self.assertEqual(len(rows), 26)
        for name, score in [("full", 91.27), ("aug", 88.43), ("knn_trend", 94.25)]:
            self.assertAlmostEqual(rows[name], score, places=2)
