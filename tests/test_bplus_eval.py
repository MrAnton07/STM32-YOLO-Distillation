import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

import bplus_eval as ev
import bplus_train as train
from evaluate import camera_frame


def grid(stride):
    raw = np.zeros((5, 160 // stride, 120 // stride), np.float32)
    raw[0] = -100
    return raw


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_preprocess_rotates_and_rounds_after_2x2_sum(self):
        image = np.zeros((160, 120, 3), np.uint8)
        image[1, 2:6] = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255]]
        raw = camera_frame(image)
        raw[0, 318] = 65535
        gray = ev.preprocess(raw)
        self.assertEqual(gray[0, 0], 64)
        self.assertEqual(gray[1, 2:6].tolist(), [29, 149, 77, 255])

    def test_decode_inclusive_threshold_clips_and_merges_across_grids(self):
        large, small = grid(8), grid(4)
        large[0, 0, 0] = 0
        large[0, 8, 8] = -1e-8
        small[:3, 0, 0] = [0, 0.5, 0.5]
        self.assertEqual(ev.decode({8: large, 4: small}, 0.5), [[0, 0, 16, 16, 0.5]])

    def test_decode_keeps_at_most_twelve_in_score_order(self):
        raw = grid(8)
        raw[0, ::4, ::4] = 0
        raw[0, 19, 14] = 2
        boxes = ev.decode({8: raw}, 0.5)
        self.assertEqual(len(boxes), 12)
        self.assertEqual(boxes[0][:4], [104, 144, 16, 16])
        self.assertEqual(boxes[1][:4], [0, 0, 16, 16])

    def test_nms_at_exact_point_three(self):
        self.assertFalse(ev.suppress([0, 0, 13, 10, 1], [7, 0, 13, 10, 1]))
        self.assertTrue(ev.suppress([0, 0, 13, 10, 1], [6.5, 0, 13, 10, 1]))

    def test_sweep_matches_direct_decode_at_rounded_sigmoid_boundary(self):
        refs = [[[0, 0, 16, 16]]]
        raw = grid(8)
        for logit in (-1e-8, 0, 1e-8):
            raw[0, 0, 0] = logit
            x = torch.from_numpy(raw[None])
            sweep = ev.tune(torch.nn.Identity(), x, refs)
            for threshold, score in sweep["scores"].items():
                boxes = ev.decode({8: raw}, float(threshold))
                self.assertEqual(score, ev.benchmark.evaluate([boxes], refs)["f1"])

    def test_lowest_threshold_and_first_configuration_win_ties(self):
        raw = grid(8)
        raw[0, 0, 0] = 0.5
        best = ev.tune(torch.nn.Identity(), torch.from_numpy(raw[None]), [[[0, 0, 16, 16]]])
        self.assertEqual(best["threshold"], 0.05)
        self.assertEqual(best["scores"]["0.6"], 1)
        self.assertEqual(best["scores"]["0.65"], 0)
        means = dict.fromkeys(train.NAMES, 0.5)
        means["dual"] = 1
        expected = dict(hybrid="a25", alternative="flat", winner="teacher")
        self.assertEqual(ev.choices(means), expected)

    def test_freeze_rejects_changed_inputs_and_incomplete_training(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "selection.json"
            ev.freeze(path, {"sha256": "a"})
            ev.freeze(path, {"sha256": "a"})
            with self.assertRaises(ValueError):
                ev.freeze(path, {"sha256": "b"})
            self.assertEqual(json.loads(path.read_text()), {"sha256": "a"})
            log = path.with_suffix(".csv")
            log.write_text("step,loss,elapsed_s\n2500,1.0,12\n")
            with self.assertRaises(ValueError):
                ev.check_log(log)

    def test_dual_cost_includes_second_head(self):
        single = ev.cost(train.network("teacher"))
        dual = ev.cost(train.network("dual"))
        self.assertEqual(single["fused_parameters"], 22537)
        self.assertEqual(dual["parameters"] - single["parameters"], 545)
        self.assertEqual(dual["mac"] - single["mac"], 648000)
        self.assertEqual(dual["output_bytes"], 30000)

    def test_quantization_uses_independent_scales_and_rounds_ties_to_even(self):
        w = torch.tensor([[2., 1., -1.5], [0., 0., 0.], [0.2, 0., 0.]])
        torch.testing.assert_close(ev.quantize(w, 2),
                                   torch.tensor([[2., 0., -2.], [0., 0., 0.], [0.2, 0., 0.]]))

    def test_corruptions_clamp_and_repeat_per_frame(self):
        image = np.full((160, 120, 3), 128, np.uint8)
        image[0, 0] = [0, 30, 255]
        self.assertEqual(ev.distort(image, "brightness-60", 3)[0, 0].tolist(), [0, 0, 195])
        self.assertEqual(ev.distort(image, "contrast0.50", 3)[0, 0].tolist(), [64, 79, 192])
        noise = ev.distort(image, "noise25", 3)
        np.testing.assert_array_equal(noise, ev.distort(image, "noise25", 3))
        self.assertFalse(np.array_equal(noise, ev.distort(image, "noise25", 4)))
        for condition in ev.CONDITIONS:
            result = ev.distort(image, condition, 0)
            self.assertEqual(result.shape, image.shape)
            self.assertEqual(result.dtype, np.uint8)

    def test_host_comparison_counts_frame_differences(self):
        a = [[0, 0, 10, 10, 0.5]]
        b = [[0, 0.5, 10, 10, 0.75]]
        diff = ev.compare([a, a, a], [a, [], b])
        self.assertEqual(diff["count_frames"], 1)
        self.assertEqual(diff["coordinate_frames"], 1)
        self.assertEqual(diff["max_score_delta"], 0.25)
        self.assertEqual(diff["max_coordinate_delta"], 0.5)

    def test_batchnorm_fold_preserves_fp32_and_does_not_quantize_source(self):
        net = train.network("teacher").eval()
        x = torch.rand(1, 1, 160, 120)
        original = net(x)
        torch.testing.assert_close(ev.folded(net, 32)(x), original)
        quantized = ev.folded(net, 2)
        torch.testing.assert_close(quantized[-1].bias, net[-1].bias)
        torch.testing.assert_close(net(x), original)
        self.assertLessEqual(len(quantized[-1].weight[0].unique()), 3)

    def test_host_detects_same_boxes_as_published_python_on_fixture(self):
        model = train.network("teacher")
        weights = torch.load("models/student.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(weights)
        image = np.random.default_rng(42).integers(256, size=(160, 120, 3), dtype=np.uint8)
        frames = [camera_frame(image)]
        with TemporaryDirectory() as d:
            predictions = ev.host_students(Path(d), Path("firmware/Core/Inc"), frames, 0.05)
        py = ev.predict(model.eval(), ev.inputs(frames), 0.05)
        diff = ev.compare(py, predictions["c_fp32"])
        self.assertGreater(len(py[0]), 0)
        self.assertEqual(diff["count_frames"], 0)
        self.assertEqual(diff["coordinate_frames"], 0)
        self.assertLess(diff["max_score_delta"], 1e-5)
        self.assertEqual(predictions["c_separate"], predictions["c_dsp"])
        self.assertEqual(predictions["c_int8"], predictions["c_dsp"])

    def test_reference_check_rejects_different_count(self):
        with self.assertRaises(ValueError):
            ev.check_reference("fp32", dict(tp=342, fp=49, fn=200))

    def test_selection_rejects_model_changed_after_dev(self):
        with TemporaryDirectory() as d:
            out = Path(d)
            torch.save(train.network("teacher").state_dict(), out / "teacher-743.pt")
            with self.assertRaises(ValueError):
                ev.load_checked("teacher", 743, {"sha256": "stale"}, out)

    def test_large_log_dimensions_clip_before_conversion_to_integers(self):
        raw = grid(8)
        raw[:, 0, 0] = [1000, 0, 0, 1000, 1000]
        with np.errstate(over="raise"):
            self.assertEqual(ev.decode({8: raw}, 0.5), [[0, 0, 120, 160, 1]])
