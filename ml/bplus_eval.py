"""Freeze B+ choices on dev, then evaluate FDDB and the unmodified host C kernels."""

import csv
import ctypes as ct
import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

import benchmark
import build_host
import export_student
from bplus_train import NAMES, OUT, SEEDS, load_model, network, outputs
from evaluate import Detector, camera_frame


RESULTS = Path("results/bplus")
CONDITIONS = (
    "noise10", "noise25", "blur0.8", "blur1.6", "motion5", "motion9",
    "brightness-30", "brightness-60", "contrast0.75", "contrast0.50", "down2", "down4",
)


def preprocess(raw):
    a = np.rot90(raw).astype(np.int32)
    r, g, b = a >> 11, (a >> 5) & 63, a & 31
    gray = (77 * ((r << 3) | (r >> 2)) + 150 * ((g << 2) | (g >> 4))
            + 29 * ((b << 3) | (b >> 2)))
    return ((gray.reshape(160, 2, 120, 2).sum((1, 3)) + 512) >> 10).astype(np.uint8)


def inputs(frames):
    gray = np.stack([preprocess(frame) for frame in frames])
    return torch.from_numpy(gray)[:, None].float() / 128 - 1


def suppress(a, b):
    x, y, w, h, _ = a
    u, v, s, t, _ = b
    intersection = max(0, min(x + w, u + s) - max(x, u)) * max(0, min(y + h, v + t) - max(y, v))
    return intersection > 0.3 * (w * h + s * t - intersection)


def logit_cutoff(threshold):
    t = np.float32(threshold)
    return np.float32(math.log(t / (np.float32(1) - t)))


def decode(grids, threshold, *, logits=False):
    """Match decode_student, using exclusive right/bottom corners before scaling."""
    limit = logit_cutoff(threshold)
    candidates = []
    for stride, raw in grids.items():
        rows, cols = np.nonzero(raw[0] >= limit)
        candidates.extend((raw[0, y, x], stride, x, y, raw[:, y, x]) for y, x in zip(rows, cols))
    kept = []
    for logit, stride, x, y, a in sorted(candidates, key=lambda item: -item[0]):
        cx = np.float32(x + 0.5 + a[1]) * np.float32(2 * stride)
        cy = np.float32(y + 0.5 + a[2]) * np.float32(2 * stride)
        # Like C fmaxf/fminf, clip infinite extents before integer conversion.
        with np.errstate(over="ignore"):
            w, h = np.float32(24) * np.exp(a[3:5])
        left, top = math.floor(max(0, cx - w)), math.floor(max(0, cy - h))
        right, bottom = math.ceil(min(240, cx + w)), math.ceil(min(320, cy + h))
        if right - left < 2 or bottom - top < 2:
            continue
        score = float(logit) if logits else float(np.float32(1) / (np.float32(1) + np.exp(-logit)))
        box = [left / 2, top / 2, (right - left) / 2, (bottom - top) / 2, score]
        if not any(suppress(box, b) for b in kept):
            kept.append(box)
            if len(kept) == 12:
                break
    return kept


@torch.inference_mode()
def predict(model, x, threshold, *, logits=False):
    predictions = []
    for batch in x.split(24):
        grids = {s: p.numpy() for s, p in outputs(model, batch).items()}
        for i in range(len(batch)):
            raw = {s: p[i] for s, p in grids.items()}
            predictions.append(decode(raw, threshold, logits=logits))
    return predictions


def cost(model):
    """Trainable parameters, dense convolution MACs and FP32 logits per image."""
    mac = 0

    def count(layer, x, y):
        nonlocal mac
        mac += layer.weight.numel() * y.shape[-1] * y.shape[-2]

    convs = [layer for layer in model.modules() if isinstance(layer, nn.Conv2d)]
    hooks = [layer.register_forward_hook(count) for layer in convs]
    with torch.no_grad():
        raw = outputs(model.eval(), torch.zeros(1, 1, 160, 120))
    for hook in hooks:
        hook.remove()
    return dict(
        parameters=sum(p.numel() for p in model.parameters()),
        mac=mac,
        fused_parameters=sum(layer.weight.numel() + layer.out_channels for layer in convs),
        output_bytes=sum(p.numel() * p.element_size() for p in raw.values()),
    )


def tune(model, x, refs):
    # Greedy NMS keeps the same prefix at higher cutoffs. Sigmoid rounding loses ties.
    pred = predict(model, x, 0.05, logits=True)
    scores = {str(i / 100): benchmark.evaluate(pred, refs, logit_cutoff(i / 100))["f1"]
              for i in range(5, 91, 5)}
    best = max(scores, key=scores.get)
    return dict(threshold=float(best), f1=scores[best], scores=scores)


def choices(means):
    return dict(hybrid=max(NAMES[1:4], key=means.get),
                alternative=max(NAMES[5:8], key=means.get),
                winner=max(NAMES[:-1], key=means.get))


def check_log(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if ([int(r["step"]) for r in rows] != list(range(100, 2601, 100))
            or not all(math.isfinite(float(r["loss"])) for r in rows)):
        raise ValueError(f"Incomplete or invalid training log {path}")


def freeze(path, selection):
    if path.exists():
        if json.loads(path.read_text()) != selection:
            raise ValueError(f"Incompatible frozen selection at {path}")
        return
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(selection, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select():
    order = {}
    for part, size in (("train", 2300), ("dev", 254), ("test", 285)):
        if len(benchmark.read(part, "names")) != size:
            raise ValueError(f"Unexpected {part} length")
        order[part] = sha256(Path(f"run/{part}_names.json"))
    refs = benchmark.read("dev", "gt")
    x = inputs(map(camera_frame, np.load("run/dev.npy")))
    if len(x) != 254:
        raise ValueError("Expected 254 dev images")
    runs, means = {}, {}
    for name in NAMES:
        for seed in SEEDS:
            key = f"{name}-{seed}"
            check_log(OUT / f"{key}.csv")
            model = load_model(name, seed, OUT)
            run = tune(model, x, refs)
            runs[key] = dict(**run, sha256=sha256(OUT / f"{key}.pt"))
            print(key, run["threshold"], run["f1"], flush=True)
        means[name] = sum(runs[f"{name}-{s}"]["f1"] for s in SEEDS) / len(SEEDS)
    return dict(**choices(means), order_sha256=order, runs=runs, mean_f1=means,
                cost=dict(single=cost(network("teacher")), dual=cost(network("dual"))))


def distort(image, condition, index):
    if condition.startswith("blur"):
        return cv.GaussianBlur(image, (0, 0), float(condition[4:]))
    if condition.startswith("motion"):
        return cv.blur(image, (int(condition[6:]), 1))
    if condition.startswith("down"):
        h, w = image.shape[:2]
        factor = int(condition[4:])
        small = cv.resize(image, (w // factor, h // factor), interpolation=cv.INTER_AREA)
        return cv.resize(small, (w, h), interpolation=cv.INTER_LINEAR)
    values = image.astype(np.float32)
    if condition.startswith("noise"):
        rng = np.random.default_rng([743, index])
        values += rng.normal(0, int(condition[5:]), image.shape)
    elif condition.startswith("contrast"):
        values = (values - 128) * float(condition[8:]) + 128
    elif condition.startswith("brightness"):
        values += int(condition[10:])
    else:
        raise ValueError(condition)
    return np.rint(values).clip(0, 255).astype(np.uint8)


def quantize(weights, bits):
    limit = (1 << (bits - 1)) - 1
    scale = weights.abs().amax(tuple(range(1, weights.ndim)), keepdim=True) / limit
    scale = scale.masked_fill(scale == 0, 1)
    return (weights / scale).round().clamp(-limit, limit) * scale


@torch.no_grad()
def folded(model, bits):
    layers = []
    for block in model[:-1]:
        layers.extend([nn.utils.fuse_conv_bn_eval(block[0], block[1]), nn.ReLU()])
    layers.append(deepcopy(model[-1]))
    if bits != 32:
        for conv in layers[::2]:
            conv.weight.copy_(quantize(conv.weight, bits))
    return nn.Sequential(*layers).eval()


def compare(py, host):
    """Compare detections by descending confidence rank within each photo."""
    counts = coordinates = scores = 0
    max_coord = max_score = 0
    for a, b in zip(py, host, strict=True):
        counts += len(a) != len(b)
        pairs = list(zip(a, b))
        dc = max((abs(x[k] - y[k]) for x, y in pairs for k in range(4)), default=0)
        ds = max((abs(x[4] - y[4]) for x, y in pairs), default=0)
        coordinates += dc > 0
        scores += ds > 0
        max_coord = max(max_coord, dc)
        max_score = max(max_score, ds)
    return dict(count_frames=counts, coordinate_frames=coordinates, score_frames=scores,
                max_coordinate_delta=max_coord, max_score_delta=max_score)


def host_predict(detector, frames):
    return [[[v / 2 for v in b[:4]] + [b[4]] for b in detector(frame)] for frame in frames]


def host_students(out, folder, frames, threshold):
    out.mkdir(exist_ok=True)
    predictions = {}
    for variant, flags in build_host.STUDENTS.items():
        path = out / f"{variant}.dll"
        build_host.compile_detector(path, [f"-I{folder}", *flags])
        detector = Detector(path)
        detector.lib.set_threshold.restype = None
        detector.lib.set_threshold(ct.c_float(threshold))
        predictions[f"c_{variant}"] = host_predict(detector, frames)
    if not predictions["c_separate"] == predictions["c_int8"] == predictions["c_dsp"]:
        raise ValueError(f"Different INT8 predictions for {folder}")
    return predictions


def load_checked(name, seed, run, out):
    if sha256(out / f"{name}-{seed}.pt") != run["sha256"]:
        raise ValueError(f"{name}-{seed} changed after dev selection")
    return load_model(name, seed, out)


def check_reference(variant, metrics):
    expected = json.loads(Path("results/metrics.json").read_text())[variant]
    if any(expected[k] != metrics[k] for k in ("tp", "fp", "fn")):
        raise ValueError(f"Different counts for published {variant}")


def evaluate(selection):
    images = np.load("run/test.npy")
    refs = benchmark.read("test", "gt")
    if len(images) != 285 or len(refs) != 285 or sum(map(len, refs)) != 542:
        raise ValueError("Expected 285 test images and 542 references")
    frames = [camera_frame(image) for image in images]
    x = inputs(frames)
    winner = selection["winner"]
    chosen = f"{winner}-743"
    published = "published-743"
    thresholds = {k: v["threshold"] for k, v in selection["runs"].items()}
    thresholds.update({published: 0.4, "yunet": 0.6, "yolo": 0.35})
    pred = {"yolo": {"clean": benchmark.read("test", "teacher")}}
    stress = {}
    for name in NAMES:
        for seed in SEEDS:
            key = f"{name}-{seed}"
            net = load_checked(name, seed, selection["runs"][key], OUT)
            pred[key] = {"clean": predict(net, x, thresholds[key])}
            if name in ("teacher", "control", winner):
                stress[key] = net
            if name == winner:
                for bits in (32, 16, 8, 6, 4, 2):
                    pred[key][f"w{bits}"] = predict(folded(net, bits), x, thresholds[key])

    original = network("teacher")
    weights = torch.load("models/student.pt", map_location="cpu", weights_only=True)
    original.load_state_dict(weights)
    pred[published] = {"clean": predict(original.eval(), x, thresholds[published])}
    export = OUT / "export"
    export.mkdir(exist_ok=True)
    export_student.export(stress[chosen], export)
    host = {}
    for key, folder in [(published, Path("firmware/Core/Inc")), (chosen, export)]:
        result = host_students(OUT / key, folder, frames, thresholds[key])
        pred[key].update(result)
        host[key] = dict(threshold=thresholds[key], int8_identical=True,
                         **compare(pred[key]["clean"], result["c_fp32"]))
        print(key, host[key], flush=True)
    for variant in build_host.STUDENTS:
        check_reference(variant, benchmark.evaluate(pred[published][f"c_{variant}"], refs))
    check_reference("teacher", benchmark.evaluate(pred["yolo"]["clean"], refs))

    path = OUT / "yunet.dll"
    build_host.compile_detector(path, ["-DUSE_STUDENT=0"])
    yunet = Detector(path)
    pred["yunet"] = {"clean": host_predict(yunet, frames)}
    check_reference("detector", benchmark.evaluate(pred["yunet"]["clean"], refs))
    for condition in CONDITIONS:
        print(condition, flush=True)
        frames = [camera_frame(distort(image, condition, i)) for i, image in enumerate(images)]
        x = inputs(frames)
        for key, net in stress.items():
            pred[key][condition] = predict(net, x, thresholds[key])
        pred["yunet"][condition] = host_predict(yunet, frames)

    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        fields = ("tp", "fp", "fn", "precision", "recall", "f1", "iou")
        writer.writerow(["model", "condition", "threshold", *fields])
        for key, conditions in pred.items():
            for condition, boxes in conditions.items():
                scores = benchmark.evaluate(boxes, refs)
                writer.writerow([key, condition, thresholds[key], *(scores[k] for k in fields)])
    (RESULTS / "selection.json").write_bytes((OUT / "selection.json").read_bytes())
    (RESULTS / "host.json").write_text(json.dumps(host, indent=2, allow_nan=False) + "\n")
    (OUT / "predictions.json").write_text(json.dumps(pred, allow_nan=False) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    selection = select()
    freeze(OUT / "selection.json", selection)
    print("Selected", selection["winner"], flush=True)
    evaluate(selection)
