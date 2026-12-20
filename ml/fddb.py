"""Prepare separate train, dev, test splits, YOLO annotations and FDDB references."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np
from distill import fit_image, teacher_boxes
from download import verify


def main():
    cv.setNumThreads(8)
    verify(
        Path("data/fddb.zip"),
        "bd007ac875eace23eb092eae5ee4bfdcfb23dadab7dc312ed9bc6ae72eca92a6",
    )
    z = ZipFile("data/fddb.zip")
    root = z.namelist()[0]
    d = json.loads(z.read(root + "annotations_xywh.json"))
    net = cv.dnn.readNet("data/teacher.onnx")
    seen = set()
    groups = [[], [], []]
    for name, gt in sorted(zip(d["file_name"], d["bboxes_xywh"])):
        raw = z.read(root + "images/" + name)
        key = hashlib.sha256(raw).digest()
        if key in seen:
            continue
        seen.add(key)
        groups[min(int.from_bytes(key[:4], "big") % 10, 2)].append((name, gt))
    Path("run").mkdir(exist_ok=True)
    for part, items in zip(["dev", "test", "train"], groups):
        images = []
        labels = []
        refs = []
        names = []
        for i in range(0, len(items), 9):
            canvas = np.full((640, 640, 3), 114, np.uint8)
            transforms = []
            for j, (name, gt) in enumerate(items[i : i + 9]):
                im = cv.imdecode(
                    np.frombuffer(z.read(root + "images/" + name), np.uint8), 1
                )
                big, (sx, sy, ox, oy) = fit_image(im, 212, 212, 114)
                x = j % 3 * 212
                y = j // 3 * 212
                canvas[y : y + 212, x : x + 212] = big
                small, (u, v, p, q) = fit_image(im, 120, 160)
                images.append(small)
                names.append(name)
                boxes = np.array(gt).reshape(-1, 4) * [u, v, u, v] + [p, q, 0, 0]
                refs.append(boxes.tolist())
                transforms.append((x, y, sx, sy, ox, oy, u, v, p, q))
            pred = teacher_boxes(net, canvas)
            for x, y, sx, sy, ox, oy, u, v, p, q in transforms:
                c = pred[:, :2] + pred[:, 2:4] / 2 - [x, y]
                b = pred[((c >= 0) & (c < 212)).all(1)].copy()
                b[:, :4] = (b[:, :4] - [x + ox, y + oy, 0, 0]) * [
                    u / sx,
                    v / sy,
                    u / sx,
                    v / sy,
                ] + [p, q, 0, 0]
                labels.append(b.tolist())
            if i % 180 == 0:
                print(part, i, len(items), flush=True)
        np.save("run/" + part + ".npy", np.stack(images))
        for k, obj in [("teacher", labels), ("gt", refs), ("names", names)]:
            Path(f"run/{part}_{k}.json").write_text(json.dumps(obj))
        print(part, len(items), sum(map(len, labels)), sum(map(len, refs)), flush=True)


if __name__ == "__main__":
    main()
