"""Recompute paired H1 intervals and error tables from the two frozen archives."""

import csv
import hashlib
import json

import numpy as np

from bplus_report import counts, estimate, forest, groups, micro, ratio, unpack_counts
from h1_eval import FIXED, RESULTS, exports, write_csv
import h1_train as train


def draws(units, nseeds):
    """Common draws for all models, with the original sample in row zero."""
    rng = np.random.default_rng(743)
    weights = np.ones((10001, units))
    for row in weights[1:]:
        row[:] = np.bincount(rng.integers(units, size=units), minlength=units)
    seeds = rng.integers(nseeds, size=(10000, nseeds))
    return weights, np.vstack([np.arange(nseeds), seeds])


def scores(runs, faces, weights, seeds):
    """Sum within photos or whole mosaics, then score each sampled seed."""
    per_seed = [counts(run, faces) for run in runs]
    sums = {}
    for key in per_seed[0]:
        photos = np.column_stack([run[key] for run in per_seed])
        sums[key] = photos.reshape(weights.shape[1], -1, len(runs)).sum(axis=1)
    metrics = micro(weights, sums)
    f1 = np.take_along_axis(metrics.pop("f1"), seeds, axis=1).T
    return {k: v[0].mean() for k, v in metrics.items()}, f1


def breakdown(heights, baseline, runs):
    """Compare reference identities within a photo and seed before averaging."""
    models = [groups(heights, a, b) for a, b in zip(baseline, runs, strict=True)]
    bases = [groups(heights, b, a) for a, b in zip(baseline, runs, strict=True)]
    for cells, refs in zip(zip(*models, strict=True), zip(*bases, strict=True), strict=True):
        first = cells[0]
        if first["size"] == "8-16":
            continue
        row = {k: first[k] for k in ("scene", "size", "photos", "faces")}
        row["gained"] = np.mean([r["model_only"] for r in cells])
        row["lost"] = np.mean([r["yolo_only"] for r in cells])
        for prefix, rows in (("", cells), ("base_", refs)):
            for k in ("tp", "fp", "near", "recall"):
                row[prefix + k] = None if first[k] is None else np.mean([r[k] for r in rows])
            row[prefix + "fn"] = row["faces"] - row[prefix + "tp"]
            row[prefix + "precision"] = None
            if first["size"] == "all":
                tp = np.array([r["tp"] for r in rows])
                row[prefix + "precision"] = ratio(tp, tp + [r["fp"] for r in rows]).mean()
        yield row


def check_counts(heights, data, runs, rows):
    faces = np.array(list(map(len, heights)))
    expected = {(key, c) for key in data for c in data[key]}
    for row in rows:
        key, c = row["model"], row["condition"]
        if (key, c) not in expected:
            raise ValueError(f"Unknown or repeated row {key} {c}")
        expected.remove((key, c))
        matches = data[key][c]
        for (hits, fp, near), n in zip(matches, faces, strict=True):
            if (len(set(hits)) != len(hits) or any(i < 0 or i >= n for i in hits)
                    or not 0 <= near <= fp):
                raise ValueError(f"Invalid match for {key} {c}")
        threshold = FIXED if c == "fixed" else runs[key]["threshold"]
        if float(row["threshold"]) != threshold or any(
                int(row[k]) != v.sum() for k, v in counts(matches, faces).items()):
            raise ValueError(f"Metrics disagree with counts or selection for {key} {c}")
    if expected:
        raise ValueError(f"Missing metrics for {sorted(expected)}")


def tables(heights, data, hybrid, seeds, unit_size):
    faces = np.array(list(map(len, heights)))
    names = dict.fromkeys(key.rsplit("-", 1)[0] for key in data)
    summary, effects, errors = [], [], []
    for subset in dict.fromkeys((seeds, train.HOLDOUT_SEEDS)):
        n = len(subset)
        weights, picks = draws(len(faces) // unit_size, n)
        scores_by_key, clean = {}, {}
        for name in names:
            keys = [f"{name}-{s}" for s in subset]
            clean[name] = [data[k]["clean"] for k in keys]
            for condition in data[keys[0]]:
                runs = [data[k][condition] for k in keys]
                point, f1 = scores(runs, faces, weights, picks)
                scores_by_key[name, condition] = f1
                summary.append(dict(seeds=n, model=name, condition=condition,
                                    **point, **estimate(f1)))

        def contrast(model, condition, against, reference):
            delta = scores_by_key[model, condition] - scores_by_key[against, reference]
            effects.append(dict(seeds=n, model=model, condition=condition, against=against,
                                reference=reference, **estimate(delta)))

        for model in dict.fromkeys((hybrid, "a75")):
            for base in ("teacher", "control"):
                for condition in data[f"{model}-{subset[0]}"]:
                    contrast(model, condition, base, condition)
                for row in breakdown(heights, clean[base], clean[model]):
                    errors.append(dict(seeds=n, model=model, against=base, **row))
        for name in names:
            if (name, "c_int8") in scores_by_key:
                contrast(name, "c_fp32", name, "clean")
                contrast(name, "c_int8", name, "clean")
                contrast(name, "c_int8", name, "c_fp32")
    return dict(summary=summary, contrasts=effects, groups=errors)


def write_report(folder, series):
    selection = json.loads((folder / "selection.json").read_text())
    raw = (folder / "counts.json.gz").read_bytes()
    if hashlib.sha256(raw).hexdigest() != (folder / "counts.sha256").read_text().strip():
        raise ValueError(f"Damaged {series} archive")
    heights, data = unpack_counts(raw, selection)
    if series == "main":
        seeds, unit_size, title = train.SEEDS, 1, "Тест FDDB"
        if len(heights) != 285 or sum(map(len, heights)) != 542:
            raise ValueError("Expected 285 test photos and 542 faces")
    else:
        seeds, unit_size, title = train.HOLDOUT_SEEDS, 9, "Мозаики FDDB"
        if len(heights) != 459 or selection["manifest"]["holdout_indices"] != train.split()[1]:
            raise ValueError("Expected 51 intact holdout mosaics")
    hybrid = selection["hybrid"]
    chosen = exports(series, hybrid)
    expected = {}
    for group, name, seed in train.jobs():
        if group == series:
            conditions = {"clean", "fixed"} if series == "main" else {"clean"}
            if name in chosen:
                conditions.update(("c_fp32", "c_int8"))
            expected[f"{name}-{seed}"] = conditions
    if (selection["series"] != series or selection["runs"].keys() != expected.keys()
            or {k: set(v) for k, v in data.items()} != expected):
        raise ValueError(f"Unexpected {series} grid")
    with (folder / "metrics.csv").open() as stream:
        check_counts(heights, data, selection["runs"], csv.DictReader(stream))
    result = tables(heights, data, hybrid, seeds, unit_size)
    for name, rows in result.items():
        write_csv(folder / f"{name}.csv", rows)
    labels = [(f"{r['model']} − {r['against']} · {r['seeds']} зёрен", r)
              for r in result["contrasts"] if r["condition"] == "clean"]
    svg = forest(f"{title} · Разница F1 при порогах dev, п.п.", labels)
    (folder / "contrasts.svg").write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    for series in ("main", "holdout"):
        write_report(RESULTS / series, series)
