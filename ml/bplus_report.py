"""Reproduce the B+ paired comparisons from per-photo detections or matched counts."""

import argparse
import csv
import gzip
import hashlib
import json
import shutil
from itertools import product
from pathlib import Path

import numpy as np

import benchmark
from bplus_eval import CONDITIONS, RESULTS, sha256
from bplus_train import NAMES, OUT, SEEDS


def match(boxes, ref):
    """Same greedy rule as benchmark.evaluate, retaining each reference index."""
    hits = []
    free = list(range(len(ref)))
    refs = np.array(ref)
    fp = near = 0
    for box in sorted(boxes, key=lambda b: -b[4]):
        iou = benchmark.overlap(np.array(box), refs[free]) if free else []
        if len(iou) and iou.max() >= .5:
            hits.append(free.pop(iou.argmax()))
        else:
            fp += 1
            near += int(len(iou) > 0 and iou.max() >= .25)
    return hits, fp, near


def counts(matches, faces):
    tp = np.array([len(hit) for hit, _, _ in matches])
    return dict(tp=tp, fp=np.array([fp for _, fp, _ in matches]), fn=faces - tp,
                near=np.array([near for _, _, near in matches]))


def resample(n):
    rng = np.random.default_rng(743)
    weights = np.ones((10001, n))
    for row in weights[1:]:
        row[:] = np.bincount(rng.integers(n, size=n), minlength=n)
    return weights


def ratio(a, b):
    return np.divide(a, b, where=b != 0, out=np.full_like(a, np.nan, dtype=float))


def micro(weights, per_photo):
    sums = {k: weights @ v for k, v in per_photo.items()}
    tp, fp, fn = sums["tp"], sums["fp"], sums["fn"]
    return dict(**sums, precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn),
                f1=ratio(2*tp, 2*tp + fp + fn))


def estimate(values):
    """Rows are seeds, column 0 is the estimate, remaining columns are paired draws."""
    point = values[:, 0]
    samples = values[:, 1:].mean(axis=0)
    valid = samples[np.isfinite(samples)]
    low, high = np.percentile(valid, [2.5, 97.5]) if len(valid) else (np.nan, np.nan)
    return dict(mean=point.mean(), sd=point.std(ddof=1) if len(point) > 1 else np.nan,
                low=low, high=high, valid=len(valid))


def drops(f1, conditions):
    result = {c: f1["clean"] - f1[c] for c in conditions}
    result["macro"] = np.mean(list(result.values()), axis=0)
    return result


SIZES = {"all": (0, np.inf), "<16": (0, 16), "8-16": (8, 16),
         "16-32": (16, 32), "32+": (32, np.inf)}


def subsets(heights):
    for scene in ("all", "single", "group"):
        for size, (lo, hi) in SIZES.items():
            yield scene, size, [
                {i for i, h in enumerate(frame) if lo <= h < hi}
                if scene == "all" or scene == ("group" if len(frame) > 1 else "single") else set()
                for frame in heights
            ]


def group_counts(refs, matches):
    return np.array([len(indices.intersection(hit))
                     for indices, (hit, _, _) in zip(refs, matches, strict=True)])


def groups(heights, yolo, model):
    for scene, size, refs in subsets(heights):
        faces = sum(map(len, refs))
        tp = group_counts(refs, model).sum()
        teacher = group_counts(refs, yolo).sum()
        both = sum(len(indices.intersection(a[0], b[0]))
                   for indices, a, b in zip(refs, yolo, model, strict=True))
        # A false positive has no matched reference height.
        fp = near = None
        photos = sum(map(bool, refs))
        if size == "all":
            frames = [m for indices, m in zip(refs, model) if scene == "all" or indices]
            photos = len(frames)
            fp = sum(m[1] for m in frames)
            near = sum(m[2] for m in frames)
        yield dict(scene=scene, size=size, photos=photos, faces=faces,
                   tp=tp, fp=fp, near=near, recall=tp / faces if faces else np.nan, both=both,
                   yolo_only=teacher - both, model_only=tp - both,
                   neither=faces - teacher - tp + both)


def tables(heights, data, winner):
    weights = resample(len(heights))
    faces = np.array(list(map(len, heights)))
    summary, effects, breakdown = [], [], []
    scores = {}
    for model in (*NAMES, "yolo", "yunet"):
        keys = [f"{model}-{s}" for s in SEEDS] if model in NAMES else [model]
        for condition in data[keys[0]]:
            if condition.startswith("c_"):
                continue
            runs = [micro(weights, counts(data[k][condition], faces)) for k in keys]
            for metric in runs[0]:
                values = np.stack([r[metric] for r in runs])
                summary.append(dict(model=model, condition=condition, metric=metric,
                                    **estimate(values)))
                if metric in ("precision", "recall", "f1"):
                    scores[model, condition, metric] = values
        for key in keys:
            for row in groups(heights, data["yolo"]["clean"], data[key]["clean"]):
                breakdown.append(dict(model=key, **row))

    def effect(h, model, against, condition, metric, delta):
        effects.append(dict(hypothesis=h, model=model, against=against,
                            condition=condition, metric=metric, **estimate(delta)))

    baseline = {
        "H1": (NAMES[:4], ("teacher", "control")),
        "H2": (NAMES[5:8], ("teacher",)),
        "H3": (("dual",), ("teacher",)),
    }
    for h, (models, bases) in baseline.items():
        for model, base in product(models, bases):
            if model == base:
                continue
            for m in ("precision", "recall", "f1"):
                delta = scores[model, "clean", m] - scores[base, "clean", m]
                effect(h, model, base, "clean", m, delta)

    falls = {}
    for model in dict.fromkeys(("teacher", "control", winner, "yunet")):
        f1 = {c: scores[model, c, "f1"] for c in ("clean", *CONDITIONS)}
        falls[model] = drops(f1, CONDITIONS)
        for c, delta in falls[model].items():
            effect("H4", model, "clean", c, "drop", delta)
    pairs = [("teacher", "control")]
    if winner not in ("teacher", "control"):
        pairs.extend([(winner, "teacher"), (winner, "control")])
    for a, b in pairs:
        for c, delta in falls[a].items():
            effect("H4", a, b, c, "drop", delta - falls[b][c])

    for c in ("w16", "w8", "w6", "w4", "w2"):
        for m in ("precision", "recall", "f1"):
            effect("H5", winner, "w32", c, m, scores[winner, c, m] - scores[winner, "w32", m])

    gaps = {}
    for scene, size, refs in subsets(heights):
        denom = weights @ np.array(list(map(len, refs)))
        recall = {}
        for model in ("teacher", "control", "dual"):
            hits = np.stack([group_counts(refs, data[f"{model}-{s}"]["clean"]) for s in SEEDS])
            recall[model] = ratio(hits @ weights.T, denom)
            summary.append(dict(model=model, condition=f"{scene}/{size}", metric="recall",
                                **estimate(recall[model])))
        gaps[scene, size] = recall["teacher"] - recall["control"]
        effect("H6", "teacher", "control", f"{scene}/{size}", "recall", gaps[scene, size])
        if scene == "all":
            effect("H3", "dual", "teacher", f"all/{size}", "recall",
                   recall["dual"] - recall["teacher"])
    for size in SIZES:
        effect("H6", "teacher", "control", f"group-single/{size}", "recall",
               gaps["group", size] - gaps["single", size])
    return dict(summary=summary, contrasts=effects, groups=breakdown)


def forest(title, rows, zero=True):
    """Dot and percentile interval, all values in percentage points."""
    height = 94 + len(rows) * 34
    bounds = [r[k] * 100 for _, r in rows for k in ("low", "mean", "high")
              if np.isfinite(r[k])]
    if zero:
        bounds.append(0)
    lo = np.floor(min(bounds)) - 1
    hi = np.ceil(max(bounds)) + 1

    def x(v):
        return 270 + 440 * (v - lo) / (hi - lo)

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}" '
        f'viewBox="0 0 1000 {height}">',
        f'<rect width="1000" height="{height}" fill="#f7fafc"/>',
        '<g font-family="DejaVu Sans, sans-serif" font-size="16" fill="#163048">',
        f'<text x="20" y="34" font-weight="bold" font-size="21">{title}</text>',
        '<text x="735" y="34">Среднее [95% ДИ]</text>',
    ]
    ticks = [lo, hi]
    if zero:
        ticks.append(0)
    for t in ticks:
        color = "#6b8394" if t == 0 else "#ccd8e1"
        svg.append(f'<path d="M{x(t):.1f} 50v{height - 85}" stroke="{color}"/>')
        if t == 0 or not zero or abs(x(t)-x(0)) > 33:
            svg.append(f'<text x="{x(t):.1f}" y="{height - 12}" text-anchor="middle">{t:g}</text>')
    for i, (label, row) in enumerate(rows):
        y = 69 + i * 34
        color = "#106f75" if i % 2 == 0 else "#385298"
        svg.append(f'<text x="20" y="{y+5}">{label}</text>')
        a, b, c = [row[k] * 100 for k in ("low", "mean", "high")]
        if not np.isfinite([a, b, c]).all():
            value = "нет данных"
        else:
            svg.append(f'<path d="M{x(a):.1f} {y}H{x(c):.1f}" stroke="{color}" stroke-width="3"/>')
            svg.append(f'<circle cx="{x(b):.1f}" cy="{y}" r="6" fill="{color}"/>')
            value = f"{b:.2f} [{a:.2f}, {c:.2f}]"
        svg.append(f'<text x="735" y="{y+5}">{value}</text>')
    return "\n".join([*svg, "</g>", "</svg>", ""])


def figures(t, winner):
    train, stress, scenes = [], [], []
    labels = {"all/all": "Все", "single/all": "Одиночные", "group/all": "Групповые",
              "group-single/all": "Групповые − одиночные", "all/<16": "До 16 пикс.",
              "all/16-32": "От 16 до 32 пикс.", "all/32+": "От 32 пикс."}
    for r in t["contrasts"]:
        h, a, b, c = (r[k] for k in ("hypothesis", "model", "against", "condition"))
        if c == "clean" and r["metric"] == "f1":
            train.append((f"{h}   {a} − {b}", r))
        if h == "H4" and (a, b) == ("teacher", "control"):
            stress.append((c if c != "macro" else "Среднее по 12 условиям", r))
        if h == "H6" and c in labels:
            scenes.append((labels[c], r))
    bits = [(r["condition"][1:] + " бит", r) for r in t["summary"]
            if r["model"] == winner and r["metric"] == "f1" and r["condition"].startswith("w")]
    return {
        "training": forest("H1–H3  ·  Разница F1 на чистом входе, п.п.", train),
        "stress": forest("H4  ·  Падение F1 у teacher минус падение у control, п.п.", stress),
        "weights": forest(f"H5  ·  F1 при изменении разрядности весов {winner}, %", bits, False),
        "scenes": forest("H6  ·  Полнота teacher минус полнота control, п.п.", scenes),
    }


def reduce_predictions(refs, pred, rows):
    data = {}
    faces = np.array(list(map(len, refs)))
    for row in rows:
        key, c = row["model"], row["condition"]
        matches = [match(p, g) for p, g in zip(pred[key][c], refs, strict=True)]
        stats = counts(matches, faces)
        if any(stats[k].sum() != int(row[k]) for k in ("tp", "fp", "fn")):
            raise ValueError(f"Different totals for {key} {c}")
        data.setdefault(key, {})[c] = matches
    return data


def training_log(folder, runs):
    rows = []
    for key in runs:
        with (folder / f"{key}.csv").open() as stream:
            for row in csv.DictReader(stream):
                rows.append(dict(model=key, step=row["step"], mean_loss_last_100=row["loss"]))
    return rows


def selection_digest(selection):
    raw = json.dumps(selection, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def pack_counts(selection, heights, data):
    payload = dict(selection_sha256=selection_digest(selection), heights=heights, matches=data)
    return gzip.compress(json.dumps(payload, separators=(",", ":")).encode(), mtime=0)


def unpack_counts(raw, selection):
    payload = json.loads(gzip.decompress(raw))
    if not isinstance(payload, dict) or payload.get("selection_sha256") != selection_digest(selection):
        raise ValueError("Counts do not match selection.json. Run bplus_report.py without --from-counts.")
    return payload["heights"], payload["matches"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-counts", action="store_true")
    args = parser.parse_args()
    selection = json.loads((RESULTS / "selection.json").read_text())
    winner = selection["winner"]
    chosen = f"{winner}-743"
    archive = RESULTS / "matched.json.gz"
    if args.from_counts:
        heights, data = unpack_counts(archive.read_bytes(), selection)
    else:
        source = OUT / f"{chosen}.pt"
        if sha256(source) != selection["runs"][chosen]["sha256"]:
            raise ValueError("Selected weights changed")
        if sha256(Path("run/test_names.json")) != selection["order_sha256"]["test"]:
            raise ValueError("Test order changed")
        refs = benchmark.read("test", "gt")
        heights = [[int(h) for _, _, _, h in frame] for frame in refs]
        pred = json.loads((OUT / "predictions.json").read_text())
        with (RESULTS / "metrics.csv").open() as stream:
            data = reduce_predictions(refs, pred, csv.DictReader(stream))
    if len(heights) != 285 or sum(map(len, heights)) != 542:
        raise ValueError("Expected 285 test photos and 542 faces")
    result = tables(heights, data, winner)
    if not args.from_counts:
        result["training"] = training_log(OUT, selection["runs"])
    for name, rows in result.items():
        with (RESULTS / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    for name, svg in figures(result, winner).items():
        (RESULTS / f"{name}.svg").write_text(svg, encoding="utf-8")
    if not args.from_counts:
        archive.write_bytes(pack_counts(selection, heights, data))
        shutil.copyfile(source, "models/bplus.pt")


if __name__ == "__main__":
    main()
