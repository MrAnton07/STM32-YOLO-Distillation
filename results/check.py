"""Audit published counts, timing and paired test-set uncertainty with Python 3.10+."""

import csv
import json
import math
import random
from pathlib import Path
from statistics import median, quantiles

ROOT = Path(__file__).resolve().parent
KEYS = ("tp", "fp", "fn")


def require(ok, label):
    if not ok:
        raise ValueError(f"Inconsistent evidence: {label}")


def load(name):
    return json.loads((ROOT / f"{name}.json").read_text(encoding="utf-8"))


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn)


def paired_interval(data, draws=10000):
    """Resample the same image indices for both models, recomputing micro-F1."""
    rng = random.Random(743)
    delta = []
    for _ in range(draws):
        sample = rng.choices(data, k=len(data))
        a, b, c, d, e, f = map(sum, zip(*sample))
        delta.append(100 * (f1(a, b, c) - f1(d, e, f)))
    q = quantiles(delta, n=1000, method="inclusive")
    return q[24], q[974]


def main():
    m = load("metrics")
    control = load("control")
    for run in (m, control):
        scores = run["dev_scores"]
        require(float(max(scores, key=scores.get)) == run["threshold"], "dev threshold")
    variants = {
        k: m[k]
        for k in ("teacher", "base", "detector", "fp32", "separate", "int8", "dsp")
    }
    variants["control"] = control["int8"]
    for name, row in variants.items():
        tp, fp, fn = (row[k] for k in KEYS)
        require(tp + fn == 542, name)
        require(
            sum(x for x, _ in row["sizes"]) == tp
            and sum(y for _, y in row["sizes"]) == fn,
            name,
        )
        for key, value in [
            ("precision", tp / (tp + fp)),
            ("recall", tp / (tp + fn)),
            ("f1", f1(tp, fp, fn)),
        ]:
            require(math.isclose(value, row[key]), name + " " + key)
        print(f"{name:10s} TP={tp:3d} FP={fp:3d} FN={fn:3d} F1={row['f1']:.2%}")
    require(m["separate"] == m["int8"] == m["dsp"], "INT8 metrics")
    by_model = {k: {} for k in ("dsp", "control", "fp32")}
    with (ROOT / "per_image.csv").open(newline="") as src:
        for record in csv.DictReader(src):
            idx = int(record["index"])
            rows = by_model[record["variant"]]
            require(idx not in rows, "duplicate index")
            rows[idx] = tuple(int(record[k]) for k in KEYS)
    for name, rows in by_model.items():
        require(set(rows) == set(range(285)), name + " indices")
        require(
            tuple(map(sum, zip(*rows.values())))
            == tuple(variants[name][k] for k in KEYS),
            name + " totals",
        )
    for i in range(285):
        require(
            len({rows[i][0] + rows[i][2] for rows in by_model.values()}) == 1,
            "GT count per image",
        )
    pairs = [by_model["dsp"][i] + by_model["control"][i] for i in range(285)]
    low, high = paired_interval(pairs)
    diff = 100 * (m["dsp"]["f1"] - control["int8"]["f1"])
    print(
        f"F1 difference (YOLO - manual): {diff:+.2f} pp, paired 95% interval [{low:+.2f}, {high:+.2f}] pp"
    )
    for name in ("fp32", "separate", "int8", "dsp", "yunet"):
        frames = load(name + "-stats")
        require(len(frames) == len({r[0] for r in frames}) == 20, name + " frames")
        require(
            all(r[0] == r[7] and r[5] == 0 and r[6] == 475000000 for r in frames),
            name + " telemetry",
        )
        det, screen, period = (median(r[k] for r in frames) for k in (2, 3, 4))
        print(
            f"{name:10s} detector={det:g} ms, display={screen:g} ms, cycle={period:g} ms, FPS={1000 / period:.2f}"
        )
        if name == "dsp":
            stages = [median(1000 * r[k] / r[6] for r in frames) for k in range(8, 17)]
            print("DWT (ms):", *(f"{v:.3f}" for v in stages))


if __name__ == "__main__":
    main()
