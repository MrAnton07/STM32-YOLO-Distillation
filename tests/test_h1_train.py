import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import bplus_train as bp
import h1_train as h1
import student


class H1TrainingTests(unittest.TestCase):
    def test_explicit_mixture_for_every_run_and_no_silent_fallback(self):
        p = torch.zeros(1, 5, 20, 15)
        transforms = [(0, 1, 1, 0, 0)]
        gt = [[[0, 0, 30, 30, 1.0]]]
        teacher = [[[20, 20, 10, 10, .45]]]
        manual = student.loss(p, student.targets(gt, transforms)[8])
        soft = student.loss(p, student.targets(teacher, transforms)[8])
        self.assertNotEqual(manual, soft)
        for name, alpha in [('teacher', 0), ('a25', .25), ('a50', .50), ('a60', .60),
                            ('a70', .70), ('a75', .75), ('a80', .80), ('a90', .90),
                            ('control', 1)]:
            with self.subTest(name=name):
                actual = bp.objective(name, {8: p}, transforms, teacher, gt)
                torch.testing.assert_close(actual, alpha * manual + (1 - alpha) * soft)
        with self.assertRaises(ValueError):
            bp.objective("typo", {8: p}, transforms, teacher, gt)

    def test_two_paired_grids(self):
        runs = list(h1.jobs())
        self.assertEqual(len(runs), 111)
        names = ('teacher', 'a25', 'a50', 'a60', 'a70', 'a75', 'a80', 'a90', 'control')
        expected = {('main', n, s) for n in names for s in range(743, 753)}
        expected |= {('holdout', n, s) for n in ('teacher', 'a75', 'control')
                     for s in range(746, 753)}
        self.assertEqual(set(runs), expected)

    def test_holdout_retains_mosaics_and_aligned_labels(self):
        keep, held = h1.split()
        self.assertEqual((keep, held), h1.split())
        self.assertEqual(held[:18], list(range(495, 504)) + list(range(1908, 1917)))
        self.assertEqual(len(held), 459)
        self.assertEqual(keep[-5:], list(range(2295, 2300)))
        self.assertEqual(sorted(keep + held), list(range(2300)))
        self.assertFalse({i // 9 for i in keep} & {i // 9 for i in held})
        indices = np.arange(2300)
        images, teacher, gt = h1.subset(indices, list(indices + 1), list(indices + 2), keep)
        np.testing.assert_array_equal(images, keep)
        np.testing.assert_array_equal(teacher, images + 1)
        np.testing.assert_array_equal(gt, images + 2)

    def test_reject_modified_weight_and_truncated_log_on_resume(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(h1, "OUT", Path(tmp)):
            folder = Path(tmp) / 'main'
            folder.mkdir()
            key = 'a60-747'
            path = folder / f'{key}.pt'
            torch.save(bp.network('a60').state_dict(), path)
            log = path.with_suffix('.csv')
            log.write_text('step,loss,elapsed_s\n' +
                           ''.join(f'{i},1.5,{i}\n' for i in range(100, 2601, 100)))
            h1.mark_complete(folder, key)
            before = path.read_bytes()
            self.assertEqual(len(h1.validated_hash('main', 'a60', 747)), 64)
            path.write_bytes(before + b'X')
            with self.assertRaises(ValueError):
                h1.validated_hash('main', 'a60', 747)
            path.write_bytes(before)
            log.write_text('step,loss,elapsed_s\n')
            with self.assertRaises(ValueError):
                h1.validated_hash('main', 'a60', 747)

    def test_preflight_copies_only_verified_main_runs_and_preserves_sources(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(h1, "OUT", Path(tmp) / "h1"), \
                patch.object(bp, "OUT", Path(tmp)), \
                patch.object(h1, "check_data", return_value={}), \
                patch.object(h1, "verified_previous", return_value=["teacher-743"]):
            weights = bp.OUT / "teacher-743.pt"
            log = weights.with_suffix(".csv")
            weights.write_bytes(b"old")
            log.write_text("step,loss,elapsed_s\n" +
                           "".join(f"{i},1.5,{i}\n" for i in range(100, 2601, 100)))
            pending = h1.prepare()
            self.assertEqual(len(pending), 110)
            self.assertNotIn(("main", "teacher", 743), pending)
            self.assertEqual(h1.prepare(), pending)
            (h1.OUT / "main" / weights.name).write_bytes(b"changed")
            with self.assertRaises(ValueError):
                h1.prepare()
            self.assertEqual(weights.read_bytes(), b"old")
