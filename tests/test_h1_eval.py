import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import bplus_report
import h1_eval as ev


class H1EvaluationTests(unittest.TestCase):
    def test_select_uses_only_dev_with_lower_threshold_and_alpha_on_ties(self):
        # A single confident box exactly matches the sole face for every threshold.
        raw = torch.zeros(1, 5, 20, 15)
        raw[:, 0] = -100
        raw[0, 0, 0, 0] = 4
        jobs = [("main", name, 743) for name in ("teacher", "a90", "a60", "control")]
        jobs.append(("holdout", "a75", 746))
        with patch.object(ev.train, "jobs", return_value=jobs), \
                patch.object(ev.train, "validated_hash", return_value="verified"), \
                patch.object(ev.base, "load_checked", return_value=torch.nn.Identity()):
            choice = ev.select("main", {}, raw, [[[0, 0, 16, 16]]])
        self.assertEqual(choice["hybrid"], "a60")
        self.assertEqual(choice["mean_f1"], dict(teacher=1, a90=1, a60=1, control=1))
        self.assertEqual(choice["runs"]["a90-743"]["threshold"], .05)
        self.assertEqual(len(choice["runs"]["a60-743"]["scores"]), 18)

    def test_select_uses_mean_not_single_best_and_excludes_endpoints(self):
        scores = {"teacher": [1, 1], "control": [1, 1], "a75": [1, 0], "a80": [.7, .8]}
        jobs = [("main", name, seed) for name in scores for seed in (743, 744)]
        f1 = [dict(f1=value, threshold=.05) for pair in scores.values() for value in pair]
        with patch.object(ev.train, "jobs", return_value=jobs), \
                patch.object(ev.train, "validated_hash", return_value="verified"), \
                patch.object(ev.base, "load_checked"), patch.object(ev.base, "tune", side_effect=f1):
            choice = ev.select("main", {}, None, None)
        self.assertEqual(choice["hybrid"], "a80")
        self.assertEqual(choice["mean_f1"]["a80"], .75)

    def test_export_is_deduplicated_and_never_uses_holdout(self):
        self.assertEqual(ev.exports("main", "a75"), {"teacher", "a75", "control"})
        self.assertEqual(ev.exports("main", "a60"), {"teacher", "a60", "a75", "control"})
        self.assertEqual(ev.exports("holdout", "a75"), set())

    def test_manifest_changes_rejected_before_dev_or_test(self):
        with TemporaryDirectory() as tmp, patch.object(ev.train, "OUT", Path(tmp)):
            train, holdout = ev.train.split()
            manifest = dict(alpha=ev.train.ALPHA, train_indices=train,
                            holdout_indices=holdout, sha256={"dev.npy": "x"})
            path = Path(tmp) / "manifest.json"
            path.write_text(json.dumps(manifest))
            with patch.object(ev.train, "check_data", return_value={"dev.npy": "y"}):
                with self.assertRaises(ValueError):
                    ev.manifest()
            manifest["holdout_indices"].reverse()
            path.write_text(json.dumps(manifest))
            with patch.object(ev.train, "check_data", return_value={"dev.npy": "x"}):
                with self.assertRaises(ValueError):
                    ev.manifest()

    def test_counts_bind_to_frozen_selection_and_retain_heights_near_and_hits(self):
        choice = {"series": "holdout", "hybrid": "a75", "runs": {"a75-746": {"threshold": .25}}}
        refs = [[[0, 0, 10, 15.5], [30, 0, 10, 16]], []]
        predictions = {"a75-746": {"clean": [[[0, 0, 10, 15.5, .8], [36, 0, 10, 16, .6]], []]}}
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            ev.save_counts(out, choice, refs, predictions)
            archive = out / "counts.json.gz"
            self.assertEqual((out / "counts.sha256").read_text().strip(), ev.base.sha256(archive))
            heights, data = bplus_report.unpack_counts(archive.read_bytes(), choice)
            self.assertEqual(heights, [[15.5, 16], []])
            self.assertEqual(data["a75-746"]["clean"], [[[0], 1, 1], [[], 0, 0]])
            with (out / "metrics.csv").open() as stream:
                row, = csv.DictReader(stream)
            self.assertEqual([row[k] for k in ("tp", "fp", "fn", "near")], ["1"] * 4)
            choice["runs"]["a75-746"]["threshold"] = .4
            with self.assertRaisesRegex(ValueError, "selection.json") as error:
                bplus_report.unpack_counts(archive.read_bytes(), choice)
            self.assertNotIn("bplus_report.py", str(error.exception))

    def test_bplus_difference_fails_only_for_reused_weights(self):
        row = dict(model="teacher-743", condition="clean", threshold=.4,
                   tp=340, fp=53, fn=202, f1=680/935, precision=340/393, recall=340/542, iou=.7)
        comparison, = ev.compare_old([row], [])
        self.assertEqual(comparison["delta_tp"], -1)
        with self.assertRaises(ValueError):
            ev.compare_old([row], ["teacher-743"])

    def test_incompatible_holdout_choice_stops_before_main_test(self):
        with TemporaryDirectory() as tmp, patch.object(ev, "RESULTS", Path(tmp)), \
                patch.object(ev, "manifest", return_value={}), \
                patch.object(ev, "frames", return_value=([], [])), \
                patch.object(ev.base, "inputs", return_value=None), \
                patch.object(ev, "select", return_value={"hybrid": "a75"}):
            holdout = Path(tmp) / "holdout"
            holdout.mkdir()
            path = holdout / "selection.json"
            path.write_text('{"hybrid":"changed"}')
            with self.assertRaisesRegex(ValueError, "Incompatible frozen selection"):
                ev.main()
            self.assertEqual(json.loads(path.read_text()), {"hybrid": "changed"})


    def test_bplus_iou_change_rejected_even_when_counts_match(self):
        row = dict(model="teacher-743", condition="clean", threshold=.4, tp=341, fp=53, fn=201,
                   f1=682/936, precision=341/394, recall=341/542, iou=.7)
        with self.assertRaises(ValueError):
            ev.compare_old([row], ["teacher-743"])

    def test_holdout_reads_train_mosaics_in_manifest_order(self):
        indices = [495, 496, 47]
        images = [np.zeros((160, 120, 3), np.uint8)] * 2300
        images[496] = np.full((160, 120, 3), 255, np.uint8)
        refs = [[[0, 0, 10, i]] for i in range(2300)]
        with patch.object(ev.np, "load", return_value=images), \
                patch.object(ev.benchmark, "read", return_value=refs):
            frames, boxes = ev.frames("train", indices)
        self.assertEqual([frame[0, 0] for frame in frames], [0, 65535, 0])
        self.assertEqual([row[0][3] for row in boxes], [495, 496, 47])
