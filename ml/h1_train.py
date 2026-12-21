"""Train the paired FDDB H1 grids or verify their inputs with --preflight."""

import argparse
import csv
import json
import multiprocessing
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np
import torch

import benchmark
import bplus_eval as ev
import bplus_train as bp
import student


OUT = Path("run/h1")
ALPHA = bp.ALPHA
NAMES = tuple(ALPHA)
SEEDS = tuple(range(743, 753))
HOLDOUT_NAMES = ("teacher", "a75", "control")
HOLDOUT_SEEDS = SEEDS[3:]


def jobs():
    for series, names, seeds in (("main", NAMES, SEEDS),
                                 ("holdout", HOLDOUT_NAMES, HOLDOUT_SEEDS)):
        for seed in seeds:
            for name in names:
                yield series, name, seed


def split():
    mosaics = np.random.default_rng(743).permutation(255)[:51]
    held = (9 * mosaics[:, None] + np.arange(9)).ravel().tolist()
    keep = sorted(set(range(2300)) - set(held))
    return keep, held


def subset(images, teacher, gt, indices):
    return images[indices], [teacher[i] for i in indices], [gt[i] for i in indices]


def check_data():
    order = json.loads((ev.RESULTS / "selection.json").read_text())["order_sha256"]
    hashes, seen = {}, set()
    for part, size in (("train", 2300), ("dev", 254), ("test", 285)):
        names = benchmark.read(part, "names")
        images = np.load(f"run/{part}.npy", mmap_mode="r")
        if (len(names) != size or len(set(names)) != size or seen.intersection(names)
                or images.shape != (size, 160, 120, 3) or images.dtype != np.uint8):
            raise ValueError(f"Unexpected {part} images or overlapping names")
        seen.update(names)
        for label in ("gt", "teacher") if part == "train" else ("gt",):
            boxes = benchmark.read(part, label)
            width = 4 if label == "gt" else 5
            if len(boxes) != size or any(len(b) != width or not np.isfinite(b).all()
                                         for row in boxes for b in row):
                raise ValueError(f"Invalid {part} {label}")
            path = Path(f"run/{part}_{label}.json")
            hashes[path.name] = ev.sha256(path)
        for path in (Path(f"run/{part}.npy"), Path(f"run/{part}_names.json")):
            hashes[path.name] = ev.sha256(path)
        if hashes[f"{part}_names.json"] != order[part]:
            raise ValueError(f"Changed B+ split {part}")
    return hashes


def verified_previous():
    records = json.loads((ev.RESULTS / "selection.json").read_text())["runs"]
    with (ev.RESULTS / "training.csv").open() as stream:
        training = list(csv.DictReader(stream))
    x = ev.inputs(map(ev.camera_frame, np.load("run/dev.npy")))
    refs = benchmark.read("dev", "gt")
    for name in bp.NAMES[:5]:
        for seed in bp.SEEDS:
            key = f"{name}-{seed}"
            try:
                log = bp.OUT / f"{key}.csv"
                ev.check_log(log)
                with log.open() as stream:
                    losses = [float(row["loss"]) for row in csv.DictReader(stream)]
                if losses != [float(r["mean_loss_last_100"]) for r in training if r["model"] == key]:
                    raise ValueError("loss mismatch")
                model = ev.load_checked(name, seed, records[key], bp.OUT)
                tuned = ev.tune(model, x, refs)
                if any(records[key][k] != v for k, v in tuned.items()):
                    raise ValueError("dev mismatch")
            except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
                print(f"Retrain {key}: {exc}", flush=True)
                continue
            yield key


def fingerprints(folder, key):
    ev.check_log(folder / f"{key}.csv")
    return {suffix: ev.sha256(folder / f"{key}.{suffix}") for suffix in ("pt", "csv")}


def mark_complete(folder, key):
    ev.freeze(folder / f"{key}.json", fingerprints(folder, key))


def validated_hash(series, name, seed):
    folder, key = OUT / series, f"{name}-{seed}"
    saved = json.loads((folder / f"{key}.json").read_text())
    if fingerprints(folder, key) != saved:
        raise ValueError(f"Changed weights or log for {series}/{key}")
    return saved["pt"]


def prepare():
    hashes = check_data()
    keep, held = split()
    reused = list(verified_previous())
    for series in ("main", "holdout"):
        (OUT / series).mkdir(parents=True, exist_ok=True)
    ev.freeze(OUT / "manifest.json", dict(sha256=hashes, train_indices=keep,
                                        holdout_indices=held, reused=reused, alpha=ALPHA))
    pending = []
    for series, name, seed in jobs():
        folder, key = OUT / series, f"{name}-{seed}"
        if (folder / f"{key}.json").exists():
            validated_hash(series, name, seed)
        elif series == "main" and key in reused:
            for ext in ("pt", "csv"):
                shutil.copyfile(bp.OUT / f"{key}.{ext}", folder / f"{key}.{ext}")
            mark_complete(folder, key)
        else:
            pending.append((series, name, seed))
    print(f"Verified {len(reused)} B+ models, pending {len(pending)}", flush=True)
    return pending


def one_thread():
    torch.set_num_threads(1)
    cv.setNumThreads(1)


def train_one(series, name, seed):
    images = student.gray(np.load("run/train.npy"))
    teacher = benchmark.read("train", "teacher")
    gt = [[b + [1.0] for b in row] for row in benchmark.read("train", "gt")]
    if series == "holdout":
        images, teacher, gt = subset(images, teacher, gt, split()[0])
    folder, key = OUT / series, f"{name}-{seed}"
    # B+ skips any existing .pt, so restart interrupted runs in a fresh directory.
    with TemporaryDirectory(dir=folder) as tmp:
        bp.train(name, seed, images, teacher, gt, Path(tmp))
        for ext in ("pt", "csv"):
            (Path(tmp) / f"{key}.{ext}").replace(folder / f"{key}.{ext}")
    mark_complete(folder, key)
    return f"{series}/{key}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    one_thread()
    pending = prepare()
    if pending and not args.preflight:
        with ProcessPoolExecutor(max_workers=6, initializer=one_thread,
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(train_one, *job) for job in pending]
            for i, done in enumerate(as_completed(futures), 1):
                print(f"{i}/{len(pending)} {done.result()}", flush=True)
