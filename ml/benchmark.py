"""Evaluate without fitting on test. All coordinates here refer to 120x160."""

import argparse
import ctypes as ct
import itertools
import json
from pathlib import Path

import numpy as np
from distill import overlap
from evaluate import Detector, camera_frame


def read(part, name):
    return json.loads(Path(f"run/{part}_{name}.json").read_text())


def infer(name, part, threshold=None):
    detector = Detector("run/" + name + ".dll")
    if threshold is not None:
        detector.lib.set_threshold(ct.c_float(threshold))
    return [
        [[v / 2 for v in b[:4]] + [b[4]] for b in detector(camera_frame(img))]
        for img in np.load(f"run/{part}.npy")
    ]


def evaluate(pred, gt, threshold=0):
    hits = []
    miss = []
    fp = 0
    near = 0
    multi = [0, 0]
    for boxes, ref in zip(pred, gt, strict=True):
        remaining = np.array(ref).reshape(-1, 4)
        for b in sorted(boxes, key=lambda b: -b[4]):
            if b[4] < threshold:
                continue
            iou = overlap(np.array(b), remaining) if len(remaining) else np.array([])
            if len(iou) and iou.max() >= 0.5:
                idx = iou.argmax()
                hits.append((remaining[idx, 3], float(iou[idx])))
                remaining = np.delete(remaining, idx, axis=0)
            else:
                fp += 1
                near += int(len(iou) > 0 and iou.max() >= 0.25)
        miss.extend(remaining[:, 3].tolist())
        if len(ref) > 1:
            multi[0] += len(ref) - len(remaining)
            multi[1] += len(ref)
    tp = len(hits)
    fn = len(miss)
    bins = [0, 16, 32, 1e6]
    sizes = [
        [sum(a <= h < b for h, _ in hits), sum(a <= h < b for h in miss)]
        for a, b in itertools.pairwise(bins)
    ]
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / max(tp + fp, 1),
        "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fn + fp),
        "iou": np.mean([v for _, v in hits]) if tp else 0,
        "sizes": sizes,
        "multi": multi,
        "near": near,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student-only", action="store_true")
    args = parser.parse_args()
    dev = infer("fp32", "dev", 0.05)
    scores = {
        i / 100: evaluate(dev, read("dev", "gt"), i / 100)["f1"]
        for i in range(5, 91, 5)
    }
    print("dev F1", scores, flush=True)
    t = max(scores, key=scores.get)
    gt = read("test", "gt")
    data = {"threshold": t, "dev_scores": scores}
    models = (
        ["teacher", "fp32", "separate", "int8", "dsp"]
        if args.student_only
        else ["teacher", "base", "detector", "fp32", "separate", "int8", "dsp"]
    )
    for name in models:
        pred = (
            read("test", "teacher")
            if name == "teacher"
            else infer(name, "test", None if name in ["base", "detector"] else t)
        )
        data[name] = evaluate(pred, gt)
        print(name, data[name], flush=True)
        if name == "separate":
            previous = pred
        if name in ("int8", "dsp"):
            assert previous == pred
    path = Path("run/student_metrics.json" if args.student_only else "run/metrics.json")
    path.write_text(json.dumps(data, indent=2, default=int))
