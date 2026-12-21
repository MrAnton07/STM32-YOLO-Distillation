"""Reproducible B+ training on FDDB. Each finished run publishes one state_dict."""

import argparse
import json
import time
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

import student


NAMES = ("teacher", "a25", "a50", "a75", "control", "flat", "square", "sqrt", "dual")
SEEDS = (743, 744, 745)
OUT = Path("run/bplus")
ALPHA = {"teacher": 0, "a25": 0.25, "a50": 0.5, "a60": 0.6, "a70": 0.7,
         "a75": 0.75, "a80": 0.8, "a90": 0.9, "control": 1}


class Dual(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = student.network()
        # Extra initialization must not shift the stream used for augmentation.
        with torch.random.fork_rng(devices=[]):
            self.small = nn.Conv2d(12, 5, 3, padding=1)
            self.small.bias.data[0] = -3

    def forward(self, x):
        for i, layer in enumerate(self.base):
            x = layer(x)
            if i == 1:
                small = self.small(x)
        return {8: x, 4: small}


def network(name):
    return Dual() if name == "dual" else student.network()


def load_model(name, seed, out=OUT):
    model = network(name)
    path = out / f"{name}-{seed}.pt"
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def outputs(model, x):
    p = model(x)
    return p if isinstance(p, dict) else {8: p}


def objective(name, p, transforms, teacher, gt):
    if name not in ALPHA and name not in ("dual", "flat", "square", "sqrt"):
        raise ValueError(f"Unknown training variant {name}")
    alpha = ALPHA.get(name, 0)
    if alpha:
        gt_loss = student.loss(p[8], student.targets(gt, transforms)[8])
        if alpha == 1:
            return gt_loss
    t = student.targets(teacher, transforms, dual=name == "dual")
    if name == "dual":
        # Flatten both grids into one set of cells before normalizing the loss.
        return student.loss(
            torch.cat([p[s].flatten(2) for s in (8, 4)], dim=2),
            torch.cat([t[s].flatten(2) for s in (8, 4)], dim=2),
        )
    score = t[8][:, 0]
    if name == "flat":
        score.gt_(0)
    elif name == "square":
        score.square_()
    elif name == "sqrt":
        score.sqrt_()
    teacher_loss = student.loss(p[8], t[8])
    if alpha:
        return alpha * gt_loss + (1 - alpha) * teacher_loss
    return teacher_loss


def train(name, seed, images, teacher, gt, out, steps=2600):
    path = out / f"{name}-{seed}.pt"
    if path.exists():
        return
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = network(name).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.003, total_steps=steps, pct_start=0.1
    )
    start = time.monotonic()
    total = 0.0
    with path.with_suffix(".csv").open("w") as log:
        print("step,loss,elapsed_s", file=log)
        for step in range(1, steps + 1):
            x, transforms = student.augment(images, rng)
            p = outputs(model, x.contiguous(memory_format=torch.channels_last))
            value = objective(name, p, transforms, teacher, gt)
            opt.zero_grad()
            value.backward()
            opt.step()
            sched.step()
            total += value.item()
            if step % 100 == 0 or step == steps:
                if not np.isfinite(total):
                    raise FloatingPointError(f"Nonfinite loss for {path} at step {step}")
                mean = total / (step % 100 or 100)
                print(step, mean, time.monotonic() - start, sep=",", file=log, flush=True)
                total = 0.0
    temp = path.with_suffix(".tmp")
    torch.save(model.state_dict(), temp)
    temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--names", nargs="+", choices=NAMES, default=NAMES)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cv.setNumThreads(1)
    images = student.gray(np.load("run/train.npy"))
    teacher = json.loads(Path("run/train_teacher.json").read_text())
    gt = [
        [b + [1.0] for b in boxes]
        for boxes in json.loads(Path("run/train_gt.json").read_text())
    ]
    if not len(images) == len(teacher) == len(gt) == 2300:
        raise ValueError("Expected 2300 aligned training examples")
    OUT.mkdir(exist_ok=True)
    for name in args.names:
        for seed in args.seeds:
            train(name, seed, images, teacher, gt, OUT)
