"""Compare every RGB565 pixel in GDB readback against the host C decoder."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml"))
from evaluate import Detector


def check(i, detector):
    frame = np.fromfile(f"run/input-{i}.bin", "<u2").reshape(240, 320)
    target = np.fromfile(f"run/target-{i}.bin", ">u2").reshape(320, 240)
    out = np.rot90(frame).copy()
    boxes = detector(frame)
    for x, y, w, h, score in boxes:
        cv.rectangle(out, (x, y), (x + w - 1, y + h - 1), 0x07E0, 1)
    different = np.count_nonzero(out != target)
    print(i, len(boxes), different)
    if different:
        raise ValueError("Host and board display differ")


if __name__ == "__main__":
    detector = Detector(sys.argv[1])
    for i in range(int(sys.argv[2])):
        check(i, detector)
