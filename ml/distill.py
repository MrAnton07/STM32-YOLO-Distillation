"""Fit YuNet's box-regression filters to a high-resolution YOLOv8l-face teacher.
Usage: python distill.py teacher.onnx yunet.onnx PennFudanPed.zip run_dir
All photo splits are deterministic. Camera frames are held out entirely.
"""

import argparse
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np
from PIL import Image


def fit_image(image, width, height, color=0):
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    sw, sh = round(w * scale), round(h * scale)
    out = np.full((height, width, 3), color, np.uint8)
    x, y = (width - sw) // 2, (height - sh) // 2
    out[y : y + sh, x : x + sw] = cv.resize(
        image, (sw, sh), interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR
    )
    return out, (sw / w, sh / h, x, y)


def teacher_boxes(net, image):
    canvas, (sx, sy, ox, oy) = fit_image(image, 640, 640, 114)
    net.setInput(cv.dnn.blobFromImage(canvas, 1 / 255, swapRB=True))
    rows = net.forward()[0].T
    rows = rows[rows[:, 4] >= 0.35].copy()
    if len(rows) == 0:
        return np.empty((0, 5))
    rows[:, :2] -= rows[:, 2:4] / 2
    keep = np.asarray(
        cv.dnn.NMSBoxes(rows[:, :4].tolist(), rows[:, 4].tolist(), 0.35, 0.45)
    ).ravel()
    rows = rows[keep]
    rows[:, :4] = (rows[:, :4] - [ox, oy, 0, 0]) / [sx, sy, sx, sy]
    return rows


def overlap(box, boxes):
    corner = np.maximum(box[:2], boxes[:, :2])
    end = np.minimum(box[:2] + box[2:4], boxes[:, :2] + boxes[:, 2:4])
    intersection = np.maximum(0, end - corner).prod(axis=1)
    return intersection / np.maximum(
        1e-6, box[2] * box[3] + boxes[:, 2] * boxes[:, 3] - intersection
    )


def views(image, mask):
    """Full scene and two portrait crops at human head height, using instance masks."""
    yield image, 0, 0
    people = []
    for person in np.unique(mask):
        if person == 0:
            continue
        yy, xx = np.where(mask == person)
        height = yy.max() - yy.min() + 1
        if height >= 40:
            people.append((height, int((xx.min() + xx.max()) / 2), int(yy.min())))
    if not people:
        return
    ph, cx, top = max(people)
    for span in (0.68, 1.12):
        ch = min(image.shape[0], int(ph * span))
        cw = min(image.shape[1], max(1, round(ch * 0.75)))
        x = int(np.clip(cx - cw // 2, 0, image.shape[1] - cw))
        y = int(np.clip(top - int(ch * 0.17), 0, image.shape[0] - ch))
        yield image[y : y + ch, x : x + cw], x, y


def main():
    args = argparse.ArgumentParser()
    for k in ("teacher", "student", "dataset", "out"):
        args.add_argument(k, type=Path)
    a = args.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    cv.setNumThreads(6)
    teacher = cv.dnn.readNet(str(a.teacher))
    student = cv.dnn.readNet(str(a.student))
    student.enableFusion(False)
    samples = {s: [] for s in (8, 16, 32)}
    calib, validation, labels = [], [], []
    with ZipFile(a.dataset) as archive:
        names = sorted(
            n for n in archive.namelist() if "/PNGImages/" in n and n.endswith(".png")
        )
        for index, name in enumerate(names):
            image = cv.imdecode(
                np.frombuffer(archive.read(name), np.uint8), cv.IMREAD_COLOR
            )
            boxes = teacher_boxes(teacher, image)
            mask_path = name.replace("/PNGImages/", "/PedMasks/").replace(
                ".png", "_mask.png"
            )
            # Penn-Fudan uses indexed PNG masks. PIL preserves instance IDs.
            mask = np.asarray(Image.open(BytesIO(archive.read(mask_path))))
            all_boxes = boxes.copy()
            for view, left, top in views(image, mask):
                boxes = all_boxes.copy()
                boxes[:, 0] -= left
                boxes[:, 1] -= top
                centers = boxes[:, :2] + boxes[:, 2:4] / 2
                inside = (
                    (centers[:, 0] >= 0)
                    & (centers[:, 0] < view.shape[1])
                    & (centers[:, 1] >= 0)
                    & (centers[:, 1] < view.shape[0])
                )
                boxes = boxes[inside]
                small, (sx, sy, ox, oy) = fit_image(view, 120, 160)
                boxes[:, :4] = boxes[:, :4] * [sx, sy, sx, sy] + [ox, oy, 0, 0]
                if index % 5 == 0:
                    validation.append(small)
                    labels.append(boxes.tolist())
                    continue
                calib.append(small)
                if not len(boxes):
                    continue
                blob = cv.dnn.blobFromImage(
                    cv.copyMakeBorder(small, 0, 0, 0, 8, cv.BORDER_CONSTANT)
                )
                student.setInput(blob)
                for level, stride in enumerate((8, 16, 32)):
                    idx = 60 + 2 * level
                    names_out = [
                        f"onnx_node!Conv_{idx}",
                        f"bbox_{stride}",
                        f"cls_{stride}",
                        f"obj_{stride}",
                    ]
                    feature, prediction, cls, obj = student.forward(names_out)
                    score = np.sqrt(cls.ravel() * obj.ravel())
                    feat = np.pad(feature[0], ((0, 0), (1, 1), (1, 1)))
                    for k in np.flatnonzero(score > 0.3):
                        r, c = divmod(int(k), 128 // stride)
                        p = prediction.reshape(-1, 4)[k]
                        wh = np.exp(p[2:]) * stride
                        xy = (p[:2] + [c, r]) * stride - wh / 2
                        ious = overlap(np.r_[xy, wh], boxes)
                        best = np.argmax(ious)
                        if ious[best] < 0.5:
                            continue
                        x, y, w, h, confidence = boxes[best]
                        target = [
                            (x + w / 2) / stride - c,
                            (y + h / 2) / stride - r,
                            np.log(w / stride),
                            np.log(h / stride),
                        ]
                        samples[stride].append(
                            (
                                feat[:, r : r + 3, c : c + 3].reshape(4, 9),
                                target,
                                confidence,
                            )
                        )
            if index % 30 == 1:
                print(f"{index + 1}/{len(names)} images", flush=True)
    params = {}
    for level, stride in enumerate((8, 16, 32)):
        idx = 61 + 2 * level
        w, b = [
            v.copy()
            for v in student.getLayer(student.getLayerId(f"onnx_node!Conv_{idx}")).blobs
        ]
        matches = samples[stride]
        if len(matches) >= 12:
            features, targets, confidence = map(np.asarray, zip(*matches))
            for ch in range(4):
                X = np.column_stack([features[:, ch], np.ones(len(matches))])
                initial = np.r_[w[ch].ravel(), b.flat[ch]]
                scaled = X * np.sqrt(confidence[:, None])
                # Ridge penalty around pretrained weights, scaled per feature.
                cov = scaled.T @ scaled
                penalty = np.maximum(np.diag(cov) * 0.1, 0.01)
                delta = np.linalg.solve(
                    cov + np.diag(penalty),
                    X.T @ (confidence * (targets[:, ch] - X @ initial)),
                )
                fitted = initial + delta
                w[ch] = fitted[:9].reshape(1, 3, 3)
                b.flat[ch] = fitted[9]
        params[f"w{idx}"], params[f"b{idx}"] = w, b
        print(f"stride {stride}: {len(matches)} matched cells", flush=True)
    np.savez(a.out / "heads.npz", **params)
    np.save(a.out / "calibration.npy", np.stack(calib))
    np.save(a.out / "validation.npy", np.stack(validation))
    (a.out / "validation.json").write_text(json.dumps(labels))
    print(f"{len(calib)} train / {len(validation)} holdout", flush=True)


if __name__ == "__main__":
    main()
