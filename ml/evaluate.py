"""Validate the firmware C implementation via a host-compiled shared library.
python evaluate.py detector.dll run_dir; compares against held-out teacher boxes.
"""

import argparse
import ctypes as ct
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from distill import overlap


class Box(ct.Structure):
    _fields_ = [(k, ct.c_int16) for k in ["x1", "y1", "x2", "y2"]] + [
        ("score", ct.c_float)
    ]


class Detector:
    def __init__(self, path):
        self.lib = ct.CDLL(str(Path(path).resolve()))
        self.lib.face_detect.argtypes = [ct.c_void_p, ct.POINTER(Box)]
        self.lib.face_detect.restype = ct.c_int

    def __call__(self, raw):
        raw = np.ascontiguousarray(raw, dtype=np.uint16)
        if raw.size != 320 * 240:
            raise ValueError("expected native QVGA capture")
        result = (Box * 12)()
        n = self.lib.face_detect(raw.ctypes.data, result)
        return [
            [b.x1, b.y1, b.x2 - b.x1 + 1, b.y2 - b.y1 + 1, b.score] for b in result[:n]
        ]


def camera_frame(image):
    upright = cv.resize(image, (240, 320), interpolation=cv.INTER_NEAREST)
    b, g, r = [
        v.astype(np.uint16)
        for v in cv.split(cv.rotate(upright, cv.ROTATE_90_CLOCKWISE))
    ]
    return (r >> 3) << 11 | (g >> 2) << 5 | (b >> 3)


def evaluate(detector, run):
    hits = predictions = references = 0
    matched = []
    for image, labels in zip(
        np.load(run / "validation.npy"),
        json.loads((run / "validation.json").read_text()),
    ):
        available = np.array(labels, dtype=float).reshape(-1, 5)
        # Score only targets at least 10px tall (and count all predictions).
        available = available[available[:, 3] >= 10]
        references += len(available)
        boxes = detector(camera_frame(image))
        predictions += len(boxes)
        for b in boxes:
            if not len(available):
                break
            ious = overlap(np.array(b[:4]) / 2, available)
            idx = int(np.argmax(ious))
            if ious[idx] >= 0.5:
                hits += 1
                matched.append(float(ious[idx]))
                available = np.delete(available, idx, axis=0)
    return {
        "images": len(np.load(run / "validation.npy")),
        "teacher_boxes": references,
        "student_boxes": predictions,
        "matched": hits,
        "precision": hits / max(1, predictions),
        "recall": hits / max(1, references),
        "mean_matched_iou": float(np.mean(matched)) if matched else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("library", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(Detector(args.library), args.run), indent=2))
