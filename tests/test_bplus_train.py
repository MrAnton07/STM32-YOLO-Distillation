import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import student
import bplus_train as bp


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.images = np.arange(2 * 160 * 120, dtype=np.uint8).reshape(2, 160, 120)
        cls.teacher = [[[40, 60, 15, 12, 0.5]], [[42, 57, 20, 20, 0.75]]]
        cls.gt = [[[42, 65, 16, 20, 1.0]], [[35, 57, 17, 26, 1.0]]]

    def test_batch_and_separately_normalized_losses(self):
        torch.manual_seed(743)
        model = student.network()
        x, t = student.batch(self.images, self.teacher, np.random.default_rng(743), n=3)
        # Captured from student.py before splitting augmentation and assignment.
        self.assertEqual(t[:, 0].nonzero().tolist(), [[0, 11, 6], [1, 5, 6], [2, 11, 10]])
        np.testing.assert_allclose(x[:, 0, 80, 60], [-0.7303, 0.2011, -0.1620], atol=1e-4)
        torch.manual_seed(743)
        student.network()
        _, gt = student.batch(self.images, self.gt, np.random.default_rng(743), n=3)
        p = model(x)
        teacher_loss, gt_loss = student.loss(p, t), student.loss(p, gt)
        self.assertAlmostEqual(teacher_loss.item(), 6.5933, places=3)
        for name, alpha in (("teacher", 0), ("a25", .25), ("a50", .5),
                            ("a75", .75), ("control", 1)):
            torch.manual_seed(743)
            bp.network(name)
            inputs, transforms = student.augment(self.images, np.random.default_rng(743), n=3)
            self.assertTrue(torch.equal(inputs, x))
            value = bp.objective(name, {8: p}, transforms, self.teacher, self.gt)
            torch.testing.assert_close(value, alpha * gt_loss + (1 - alpha) * teacher_loss)

    def test_dual_shares_parameters_and_input_sequence(self):
        torch.manual_seed(744)
        base = student.network()
        rng = np.random.default_rng(744)
        batches = [student.batch(self.images, self.teacher, rng, n=2)[0] for _ in range(2)]
        torch.manual_seed(744)
        dual = bp.network("dual")
        torch.testing.assert_close(dual.base.state_dict(), base.state_dict(), atol=0, rtol=0)
        rng = np.random.default_rng(744)
        for x in batches:
            inputs, _ = student.augment(self.images, rng, n=2)
            self.assertTrue(torch.equal(x, inputs))
            p = bp.outputs(dual, inputs)
            torch.testing.assert_close(p[8], base(x))
            self.assertEqual(p[4].shape, (2, 5, 40, 30))

    def test_collision_precedes_reweighting(self):
        boxes = [[[8, 8, 7, 8, .25], [6, 8, 12, 8, .81], [32, 32, 8, 8, .64]]]
        transforms = [(0, 1, 1, 0, 0)] * 2
        p = torch.randn(2, 5, 20, 15)
        for name, scores in (("flat", (1, 1)), ("square", (.6561, .4096)), ("sqrt", (.9, .8))):
            expected = student.targets([boxes[0][1:]], transforms)[8]
            expected[:, 0, 1, 1], expected[:, 0, 4, 4] = scores
            actual = bp.objective(name, {8: p}, transforms, boxes, None)
            torch.testing.assert_close(actual, student.loss(p, expected))

    def test_dual_height_boundary_and_joint_normalization(self):
        boxes = [[[0, 0, 8, h, .75] for h in (7.99, 8, 16)] + [[20, 0, 8, 15.99, .5]]]
        transforms = [(0, 1, 1, 0, 0)]
        t = student.targets(boxes, transforms, dual=True)
        self.assertEqual(t[4][0, 0].nonzero().tolist(), [[1, 1], [1, 6]])
        self.assertEqual(t[8][0, 0].nonzero().tolist(), [[1, 0]])
        p = {s: torch.randn_like(t[s]) for s in t}
        expected = (1.25 * student.loss(p[4], t[4]) + student.loss(p[8], t[8])) / 2
        actual = bp.objective("dual", p, transforms, boxes, None)
        torch.testing.assert_close(actual, expected)

    def test_empty_labels_have_finite_gradients(self):
        for name in bp.NAMES:
            p = bp.outputs(bp.network(name), torch.zeros(1, 1, 160, 120))
            loss = bp.objective(name, p, [(0, 1, 1, 0, 0)], [[]], [[]])
            for grad in torch.autograd.grad(loss, tuple(p.values())):
                self.assertTrue(grad.isfinite().all())

    def test_smoke_train_and_reload_in_temporary_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for name in ("teacher", "dual"):
                bp.train(name, 745, self.images, self.teacher, self.gt, out, steps=2)
                model = bp.load_model(name, 745, out)
                self.assertFalse(model.training)
                if name == "teacher":
                    student.network().load_state_dict(model.state_dict())
                log = out / f"{name}-745.csv"
                self.assertEqual(log.read_text().splitlines()[-1].split(",")[0], "2")
                bp.train(name, 745, None, None, None, out, steps=2)
