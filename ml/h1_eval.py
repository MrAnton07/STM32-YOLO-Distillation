"""Freeze H1 on dev before evaluating the original test and withheld FDDB mosaics."""

import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

import benchmark
import bplus_eval as base
import bplus_report as report
import export_student
import h1_train as train
from evaluate import camera_frame


RESULTS = Path("results/h1")
FIXED = .40


def manifest():
    frozen = json.loads((train.OUT / "manifest.json").read_text())
    if (frozen["alpha"] != train.ALPHA or frozen["sha256"] != train.check_data() or
            (frozen["train_indices"], frozen["holdout_indices"]) != train.split()):
        raise ValueError("H1 data or split changed after training")
    return frozen


def frames(part, indices=None):
    images = np.load(f"run/{part}.npy", mmap_mode="r")
    refs = benchmark.read(part, "gt")
    if len(images) != len(refs) or len(images) != {"dev": 254, "test": 285, "train": 2300}[part]:
        raise ValueError(f"Unexpected {part} length")
    if part == "test" and sum(map(len, refs)) != 542:
        raise ValueError("Expected 542 test faces")
    if indices is None:
        indices = range(len(images))
    return [camera_frame(images[i]) for i in indices], [refs[i] for i in indices]


def select(series, frozen, x, refs):
    runs, scores = {}, {}
    for group, name, seed in train.jobs():
        if group != series:
            continue
        key = f"{name}-{seed}"
        run = dict(sha256=train.validated_hash(series, name, seed))
        model = base.load_checked(name, seed, run, train.OUT / series)
        run.update(base.tune(model, x, refs))
        runs[key] = run
        scores.setdefault(name, []).append(run["f1"])
        print(series, "dev", key, run["threshold"], run["f1"], flush=True)
    means = {name: mean(values) for name, values in scores.items()}
    hybrids = [name for name in means if 0 < train.ALPHA[name] < 1]
    hybrid = min(hybrids, key=lambda n: (-means[n], train.ALPHA[n])) if series == "main" else "a75"
    return dict(series=series, manifest=frozen, runs=runs, mean_f1=means, hybrid=hybrid)


def exports(series, hybrid):
    return {"teacher", "control", hybrid, "a75"} if series == "main" else set()


def compare_old(rows, reused):
    with (base.RESULTS / "metrics.csv").open() as stream:
        old = {r["model"]: r for r in csv.DictReader(stream) if r["condition"] == "clean"}
    comparisons = []
    for row in rows:
        key = row["model"]
        if row["condition"] != "clean" or key not in old:
            continue
        delta = {f"delta_{k}": row[k] - float(old[key][k])
                 for k in ("threshold", "tp", "fp", "fn", "precision", "recall", "f1", "iou")}
        if key in reused and any(delta.values()):
            raise ValueError(f"B+ clean metrics changed for {key}")
        comparisons.append(dict(model=key, reused=key in reused, **delta))
    return comparisons


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_counts(out, selection, refs, predictions):
    rows = []
    for key, conditions in predictions.items():
        for condition, boxes in conditions.items():
            threshold = FIXED if condition == "fixed" else selection["runs"][key]["threshold"]
            scores = benchmark.evaluate(boxes, refs)
            fields = ("tp", "fp", "fn", "precision", "recall", "f1", "iou", "near")
            rows.append(dict(model=key, condition=condition, threshold=threshold,
                             **{k: scores[k] for k in fields}))
    if selection["series"] == "main":
        comparisons = compare_old(rows, selection["manifest"]["reused"])
        if len(comparisons) != 15:
            raise ValueError("Expected 15 B+ comparisons")
        write_csv(out / "bplus.csv", comparisons)
    heights = [[h for _, _, _, h in frame] for frame in refs]
    matches = report.reduce_predictions(refs, predictions, rows)
    archive = out / "counts.json.gz"
    archive.write_bytes(report.pack_counts(selection, heights, matches))
    (out / "counts.sha256").write_text(base.sha256(archive) + "\n")
    write_csv(out / "metrics.csv", rows)


def evaluate(selection):
    series = selection["series"]
    out = RESULTS / series
    if series == "main":
        raw, refs = frames("test")
    else:
        raw, refs = frames("train", selection["manifest"]["holdout_indices"])
    x = base.inputs(raw)
    chosen = exports(series, selection["hybrid"])
    predictions, host = {}, {}
    for group, name, seed in train.jobs():
        if group != series:
            continue
        key = f"{name}-{seed}"
        run = selection["runs"][key]
        model = base.load_checked(name, seed, run, train.OUT / series)
        threshold = run["threshold"]
        clean = base.predict(model, x, threshold)
        conditions = {"clean": clean}
        if series == "main":
            conditions["fixed"] = clean if threshold == FIXED else base.predict(model, x, FIXED)
        if name in chosen:
            folder = train.OUT / series / "export" / key
            folder.mkdir(parents=True, exist_ok=True)
            export_student.export(model, folder)
            c = base.host_students(folder, folder, raw, threshold)
            conditions.update(c_fp32=c["c_fp32"], c_int8=c["c_int8"])
            host[key] = dict(threshold=threshold, int8_identical=True,
                             **base.compare(clean, c["c_fp32"]))
        predictions[key] = conditions
        print(series, "evaluated", key, *conditions, flush=True)
    save_counts(out, selection, refs, predictions)
    if host:
        (out / "host.json").write_text(json.dumps(host, indent=2, allow_nan=False) + "\n")


def main():
    frozen = manifest()
    raw, refs = frames("dev")
    x = base.inputs(raw)
    choices = []
    for series in ("main", "holdout"):
        choice = select(series, frozen, x, refs)
        out = RESULTS / series
        out.mkdir(parents=True, exist_ok=True)
        base.freeze(out / "selection.json", choice)
        choices.append(choice)
        print(series, "frozen", choice["hybrid"], flush=True)
    if manifest() != frozen:
        raise ValueError("H1 manifest changed during selection")
    for choice in choices:
        series = choice["series"]
        logs = report.training_log(train.OUT / series, choice["runs"])
        write_csv(RESULTS / series / "training.csv", logs)
        evaluate(choice)


if __name__ == "__main__":
    train.one_thread()
    main()
