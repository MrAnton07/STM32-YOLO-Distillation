"""Save aggregate counts by image index, without photos, names or coordinates."""

import csv
import json
from pathlib import Path

from benchmark import evaluate, infer, read


def main():
    directory = Path("run")
    student = json.loads((directory / "student_metrics.json").read_text())
    control = json.loads((directory / "control.json").read_text())
    references = read("test", "gt")
    with (directory / "per_image.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["index", "variant", "tp", "fp", "fn"])
        for name, threshold, expected in [
            ("dsp", student["threshold"], student["dsp"]),
            ("control", control["threshold"], control["int8"]),
            ("fp32", student["threshold"], student["fp32"]),
        ]:
            predictions = infer(name, "test", threshold)
            counts = ("tp", "fp", "fn")
            total = evaluate(predictions, references)
            if any(total[k] != expected[k] for k in counts):
                raise ValueError(f"{name} differs from the evaluation in run/")
            for i, (pred, gt) in enumerate(zip(predictions, references, strict=True)):
                score = evaluate([pred], [gt])
                writer.writerow([i, name, *(score[k] for k in counts)])


if __name__ == "__main__":
    main()
