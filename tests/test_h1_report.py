import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

import numpy as np

import h1_eval
import h1_report as report
import h1_train


class ReportTests(unittest.TestCase):
    def test_crossed_draws_resample_whole_mosaics_and_average_seed_f1(self):
        # Two mosaics, two photos each. Both photos in a mosaic must travel together.
        faces = np.array([1, 2, 1, 1])
        runs = [
            [([0], 0, 0), ([], 1, 1), ([0], 0, 0), ([0], 0, 0)],
            [([], 0, 0), ([], 0, 0), ([], 0, 0), ([], 0, 0)],
        ]
        weights, seeds = report.draws(2, 2)
        point, f1 = report.scores(runs, faces, weights, seeds)
        self.assertAlmostEqual(point["recall"], .3)
        self.assertTrue(np.isnan(point["precision"]))
        self.assertEqual(f1.shape, (2, 10001))
        np.testing.assert_allclose(f1[:, 0], [2 / 3, 0])
        rng = np.random.default_rng(743)
        mosaics = rng.integers(2, size=(10000, 2))
        sampled = rng.integers(2, size=(10000, 2))
        first = np.array([.4, 2 / 3, 1])[mosaics.sum(axis=1)]
        np.testing.assert_allclose(f1[:, 1:].T, np.where(sampled == 0, first[:, None], 0))
        _, same = report.scores(runs, faces, *report.draws(2, 2))
        paired = report.estimate(f1 - same)
        self.assertEqual((paired["mean"], paired["low"], paired["high"], paired["valid"]),
                         (0, 0, 0, 10000))

    def test_no_faces_or_detections_is_undefined(self):
        point, f1 = report.scores([[([], 0, 0)]], np.array([0]), *report.draws(1, 1))
        self.assertTrue(np.isnan(point["recall"]))
        self.assertTrue(np.isnan(f1).all())
        self.assertEqual(report.estimate(f1)["valid"], 0)

    def test_frozen_hybrid_separate_from_a75_and_new_seeds(self):
        heights = [[15, 16, 32], [20]]
        all_hits = [([0, 1, 2], 0, 0), ([0], 0, 0)]
        none = [([], 1, 1), ([], 0, 0)]
        data = {}
        for seed in range(743, 753):
            for name in ("teacher", "control", "a60", "a75"):
                clean = all_hits if name == "a60" and seed >= 746 else none
                data[f"{name}-{seed}"] = dict(clean=clean, fixed=none, c_fp32=clean, c_int8=none)
        tables = report.tables(heights, data, "a60", tuple(range(743, 753)), 1)
        effects = {(r["seeds"], r["model"], r["condition"], r["against"], r["reference"]): r
                   for r in tables["contrasts"]}
        self.assertAlmostEqual(effects[10, "a60", "clean", "teacher", "clean"]["mean"], .7)
        self.assertEqual(effects[7, "a60", "clean", "control", "clean"]["low"], 1)
        self.assertEqual(effects[7, "a75", "clean", "control", "clean"]["high"], 0)
        self.assertEqual(effects[7, "a60", "fixed", "teacher", "fixed"]["mean"], 0)
        self.assertEqual(effects[7, "a60", "c_int8", "a60", "c_fp32"]["mean"], -1)
        self.assertEqual(effects[7, "a60", "c_int8", "teacher", "c_int8"]["mean"], 0)

    def test_reference_swaps_and_unassigned_fp_by_size(self):
        heights = [[15, 16, 32], [20]]
        base = [([0, 2], 0, 0), ([], 0, 0)]
        model = [([1, 2], 2, 1), ([0], 1, 0)]
        rows = list(report.breakdown(heights, [base], [model]))
        groups = {(r["scene"], r["size"]): r for r in rows}
        group = groups["group", "all"]
        self.assertEqual((group["gained"], group["lost"], group["fp"], group["near"]),
                         (1, 1, 2, 1))
        self.assertEqual((group["base_tp"], group["base_fn"], group["base_fp"], group["base_near"]),
                         (2, 1, 0, 0))
        self.assertEqual((group["base_recall"], group["base_precision"], group["precision"]),
                         (2/3, 1, .5))
        self.assertEqual(groups["all", "<16"]["lost"], 1)
        self.assertEqual(groups["all", "16-32"]["gained"], 2)
        self.assertEqual(groups["all", "32+"]["faces"], 1)
        self.assertIsNone(groups["all", "32+"]["fp"])
        self.assertIsNone(groups["all", "32+"]["base_precision"])

    def test_missing_duplicate_or_inconsistent_counts_rejected(self):
        data = {"a75-746": {"clean": [([0], 2, 1)]}}
        row = dict(model="a75-746", condition="clean", threshold=".3", tp=1, fp=2, fn=1, near=1)
        runs = {"a75-746": {"threshold": .3}}
        report.check_counts([[10, 11]], data, runs, [row])
        for rows in ([], [row, row], [dict(row, tp=2)], [dict(row, near=0)],
                     [dict(row, threshold=.4)]):
            with self.assertRaises(ValueError):
                report.check_counts([[10, 11]], data, runs, rows)
        for hits in ([2], [0, 0]):
            data["a75-746"]["clean"] = [(hits, 2, 1)]
            with self.assertRaises(ValueError):
                report.check_counts([[10, 11]], data, runs,
                                    [dict(row, tp=len(hits), fn=2-len(hits))])

    def test_holdout_from_archive_only_and_reject_corruption(self):
        indices = h1_train.split()[1]
        runs = {f"{name}-{s}": {"threshold": .25} for name in ("teacher", "control", "a75")
                for s in range(746, 753)}
        selection = dict(series="holdout", hybrid="a75", runs=runs,
                         manifest=dict(holdout_indices=indices))
        refs = [[[0, 0, 10, 16]]] * 459
        hit = [[0, 0, 10, 16, .9]]
        predictions = {key: {"clean": [hit if key.startswith("a75") else []] * 459}
                       for key in runs}
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "selection.json").write_text(json.dumps(selection))
            h1_eval.save_counts(path, selection, refs, predictions)
            report.write_report(path, "holdout")
            with (path / "contrasts.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 2)
            for row in rows:
                self.assertEqual((row["seeds"], row["valid"], float(row["low"])),
                                 ("7", "10000", 1))
            svg = ElementTree.parse(path / "contrasts.svg")
            self.assertEqual(len(svg.findall(".//{*}circle")), 2)
            (path / "counts.sha256").write_text("0" * 64)
            with self.assertRaises(ValueError):
                report.write_report(path, "holdout")
