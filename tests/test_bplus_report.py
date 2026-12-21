import json
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree
import unittest

import numpy as np

import benchmark
import bplus_report as report


class ReportTests(unittest.TestCase):
    def test_duplicates_and_near_fp_use_free_references(self):
        ref = [[0, 0, 10, 10], [0, 0, 10, 10], [30, 0, 10, 16]]
        boxes = [[0, 0, 10, 10, .9]] * 3 + [[36, 0, 10, 16, .6]]
        self.assertEqual(report.match(boxes, ref), ([0, 1], 2, 1))
        self.assertEqual(report.match(boxes, []), ([], 4, 0))
        self.assertEqual(report.match([], ref), ([], 0, 0))
        expected = benchmark.evaluate([boxes], [ref])
        for key in ("fp", "tp", "fn", "near"):
            self.assertEqual(report.counts([report.match(boxes, ref)], [3])[key][0], expected[key])

    def test_group_by_reference_identity_and_size(self):
        heights = [[8, 15, 16, 32], [34]]
        yolo = [([0, 2], 0, 0), ([], 0, 0)]
        student = [([1, 2], 2, 1), ([0], 1, 0)]
        rows = list(report.groups(heights, yolo, student))
        group = next(r for r in rows if r["scene"] == "group" and r["size"] == "all")
        self.assertEqual((group["fp"], group["near"]), (2, 1))
        small = next(r for r in rows if r["scene"] == "group" and r["size"] == "8-16")
        self.assertEqual((small["photos"], small["faces"], small["both"]), (1, 2, 0))
        self.assertEqual((small["yolo_only"], small["model_only"]), (1, 1))
        empty = next(r for r in rows if r["scene"] == "single" and r["size"] == "<16")
        self.assertEqual(empty["faces"], 0)
        self.assertTrue(np.isnan(empty["recall"]))

    def test_micro_then_seed_average_with_paired_draws(self):
        weights = report.resample(2)
        self.assertEqual(weights.shape, (10001, 2))
        np.testing.assert_array_equal(weights[0], [1, 1])
        np.testing.assert_array_equal(weights.sum(axis=1), 2)
        cells = [([0], 1, 0), ([], 0, 0)]
        a = report.micro(weights, report.counts(cells, [1, 2]))
        b = report.micro(weights, report.counts([([], 0, 0)] * 2, [1, 2]))
        self.assertEqual(a["f1"][0], .4)
        self.assertTrue(np.isnan(b["precision"][0]))
        f1 = np.stack([a["f1"], a["f1"], b["f1"]])
        summary = report.estimate(f1)
        self.assertAlmostEqual(summary["mean"], .8 / 3)
        self.assertAlmostEqual(summary["sd"], .4 / np.sqrt(3))
        self.assertEqual(summary["low"], 0)
        self.assertAlmostEqual(summary["high"], 4/9)
        zero = report.estimate(f1 - f1)
        self.assertEqual((zero["low"], zero["high"], zero["valid"]), (0, 0, 10000))

    def test_paired_difference_of_drops_preserves_cell_weights(self):
        f1 = {"clean": np.array([.80, .75]), "low": np.array([.7, .65]),
              "high": np.array([.4, .45])}
        drops = report.drops(f1, ["low", "high"])
        np.testing.assert_allclose(drops["macro"], [.25, .20])

    def test_tables_keep_paired_scene_and_training_differences(self):
        full = [([0], 0, 0), ([0, 1], 0, 0)]
        partial = [([], 0, 0), ([0, 1], 0, 0)]
        data = {"yunet": {"clean": full}, "yolo": {"clean": full}}
        for name in report.NAMES:
            for seed in report.SEEDS:
                data[f"{name}-{seed}"] = {"clean": partial if name == "teacher" else full}
        for key in ["yunet", *(f"{n}-{s}" for n in ("teacher", "control") for s in report.SEEDS)]:
            data[key].update({c: partial for c in report.CONDITIONS})
        for seed in report.SEEDS:
            data[f"control-{seed}"].update({f"w{b}": full for b in (32, 16, 8, 6, 4, 2)})
        tables = report.tables([[32], [8, 32]], data, "control")
        effects = {(r["hypothesis"], r["model"], r["against"], r["condition"], r["metric"]): r
                   for r in tables["contrasts"]}
        self.assertAlmostEqual(effects["H1", "teacher", "control", "clean", "f1"]["mean"], -.2)
        self.assertAlmostEqual(effects["H4", "teacher", "control", "macro", "drop"]["mean"], -.2)
        gap = effects["H6", "teacher", "control", "group-single/all", "recall"]
        self.assertEqual((gap["mean"], gap["low"], gap["high"]), (1, 1, 1))
        self.assertEqual(effects["H3", "dual", "teacher", "all/<16", "recall"]["mean"], 0)
        self.assertEqual(effects["H5", "control", "w32", "w2", "f1"]["mean"], 0)
        figures = report.figures(tables, "control")
        for svg in figures.values():
            root = ElementTree.fromstring(svg)
            self.assertTrue(root.findall(".//{*}circle"))
            self.assertNotIn("nan", svg)

    def test_matched_counts_checked_against_evaluation(self):
        ref = [[[0, 0, 10, 10]]]
        data = {"yunet": {"clean": [[[0, 0, 10, 10, .8]]]}}
        rows = [dict(model="yunet", condition="clean", tp=1, fp=0, fn=0)]
        result = report.reduce_predictions(ref, data, rows)
        self.assertEqual(result["yunet"]["clean"], [([0], 0, 0)])
        rows[0]["tp"] = 0
        with self.assertRaises(ValueError):
            report.reduce_predictions(ref, data, rows)

    def test_training_log_preserves_keys_and_every_100_steps(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("teacher-743", "dual-745"):
                (folder / f"{name}.csv").write_text("step,loss,elapsed_s\n100,4.2,12\n200,3.8,24\n")
            rows = report.training_log(folder, ["teacher-743", "dual-745"])
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[-1], dict(model="dual-745", step="200", mean_loss_last_100="3.8"))

    def test_empty_photo_contributes_fp_only_to_global_group(self):
        matches = [([], 2, 0), ([0], 1, 0)]
        rows = list(report.groups([[], [32]], matches, matches))
        totals = {r["scene"]: (r["photos"], r["fp"]) for r in rows if r["size"] == "all"}
        self.assertEqual(totals, {"all": (2, 3), "single": (1, 1), "group": (0, 0)})

    def test_archive_rejects_changed_run_with_same_winner(self):
        selection = {"winner": "control", "runs": {"teacher-743": {"sha256": "a"}}}
        data = {"teacher-743": {"clean": [[[], 1, 0]]}}
        payload = report.pack_counts(selection, [[]], data)
        reordered = json.loads(json.dumps(selection, sort_keys=True, indent=2).replace("\n", "\r\n"))
        self.assertEqual(report.unpack_counts(payload, reordered), ([[]], data))
        reordered["runs"]["teacher-743"]["sha256"] = "b"
        with self.assertRaisesRegex(ValueError, "selection"):
            report.unpack_counts(payload, reordered)
