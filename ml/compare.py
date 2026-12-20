"""Compare YOLOv8l-face and the firmware detector on one native OV7670 capture."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from distill import teacher_boxes
from evaluate import Detector


def display_image(words):
    rgb = np.stack([words >> 11, (words >> 5) & 63, words & 31], axis=-1).astype(
        np.int32
    )
    return np.rint(rgb * 255 / [31, 63, 31]).astype(np.uint8)[:, :, ::-1].copy()


def draw(source, boxes, color, path):
    image = source.copy()
    for x, y, w, h, score in boxes:
        print(path.name, round(x), round(y), round(w), round(h), round(float(score), 3))
        cv.rectangle(
            image, (round(x), round(y)), (round(x + w) - 1, round(y + h) - 1), color, 1
        )
    if not cv.imwrite(str(path), image):
        raise OSError(f"Cannot write {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--library", type=Path, default=Path("run/dsp.dll"))
    parser.add_argument("--teacher", type=Path, default=Path("data/teacher.onnx"))
    parser.add_argument("--output", type=Path, default=Path("run"))
    parser.add_argument(
        "--lcd", type=Path, help="Optional display buffer read back via SWD"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    raw = np.frombuffer(args.capture.read_bytes(), dtype="<u2").reshape(240, 320)
    upright = display_image(np.rot90(raw))
    teacher = cv.dnn.readNet(str(args.teacher))
    draw(
        upright,
        teacher_boxes(teacher, upright),
        (25, 208, 255),
        args.output / "teacher.png",
    )
    draw(upright, Detector(args.library)(raw), (0, 255, 0), args.output / "student.png")
    if args.lcd:
        lcd = np.frombuffer(args.lcd.read_bytes(), dtype=">u2").reshape(320, 240)
        if not cv.imwrite(str(args.output / "display.png"), display_image(lcd)):
            raise OSError("Cannot write display.png")


if __name__ == "__main__":
    main()
