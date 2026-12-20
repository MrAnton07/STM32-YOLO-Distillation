"""Evaluate the matched control trained with human labels, with its own dev threshold."""

import json
from pathlib import Path

from benchmark import evaluate, infer, read

if __name__ == "__main__":
    dev = infer("control", "dev", 0.05)
    scores = {
        i / 100: evaluate(dev, read("dev", "gt"), i / 100)["f1"]
        for i in range(5, 91, 5)
    }
    t = max(scores, key=scores.get)
    data = {
        "threshold": t,
        "dev_scores": scores,
        "int8": evaluate(infer("control", "test", t), read("test", "gt")),
    }
    print(data)
    Path("run/control.json").write_text(json.dumps(data, indent=2, default=int))
