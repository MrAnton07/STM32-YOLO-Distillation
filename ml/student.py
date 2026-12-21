"""Single-scale grayscale student. Training uses YOLO pseudo-labels unless --control is specified."""

import json
import math
import time
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def network():
    blocks = []
    inc = 1
    for i, c in enumerate([8, 12, 16, 24, 32, 32]):
        blocks.append(
            nn.Sequential(
                nn.Conv2d(inc, c, 3, 2 if i < 3 else 1, 1, bias=False),
                nn.BatchNorm2d(c),
                nn.ReLU(),
            )
        )
        inc = c
    head = nn.Conv2d(inc, 5, 1)
    head.bias.data[0] = -3
    return nn.Sequential(*blocks, head)


def gray(images):
    return np.stack([cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in images])


def augment(images, rng, n=24):
    inputs = np.empty((n, 160, 120), np.uint8)
    transforms = []
    for i, j in enumerate(rng.integers(len(images), size=n)):
        scale = rng.uniform(0.55, 1.65)
        sx = scale * rng.choice([-1, 1])
        tx = 60 * (1 - sx) + rng.uniform(-20, 20)
        ty = 80 * (1 - scale) + rng.uniform(-30, 30)
        inputs[i] = cv.warpAffine(
            images[j], np.float32([[sx, 0, tx], [0, scale, ty]]), (120, 160)
        )
        transforms.append((j, sx, scale, tx, ty))
    x = torch.from_numpy(inputs).unsqueeze(1).float() / 128 - 1
    gain = torch.rand(n, 1, 1, 1) * 0.5 + 0.75
    return (gain * x + torch.rand(n, 1, 1, 1) * 0.3 - 0.15).clamp(
        -1, 1
    ), transforms


def targets(labels, transforms, dual=False):
    maps = {
        s: np.zeros((len(transforms), 5, 160 // s, 120 // s), np.float32)
        for s in ((8, 4) if dual else (8,))
    }
    for i, (j, sx, scale, tx, ty) in enumerate(transforms):
        for x, y, w, h, conf in labels[j]:
            stride = 4 if dual and h * scale < 16 else 8
            target = maps[stride]
            cx = ((x + w / 2) * sx + tx) / stride
            cy = ((y + h / 2) * scale + ty) / stride
            if not (
                0 <= cx < target.shape[3] and 0 <= cy < target.shape[2]
                and h * scale >= 8 and w > 0
            ):
                continue
            u, v = int(cx), int(cy)
            if target[i, 0, v, u] < conf:
                target[i, :, v, u] = [
                    conf,
                    cx - u - 0.5,
                    cy - v - 0.5,
                    math.log(w * scale / 24),
                    math.log(h * scale / 24),
                ]
    return {s: torch.from_numpy(t) for s, t in maps.items()}


def batch(images, labels, rng, n=24):
    inputs, transforms = augment(images, rng, n)
    return inputs, targets(labels, transforms)[8]


def loss(p, t):
    prob = p[:, 0].sigmoid()
    score = t[:, 0]
    pos = score > 0
    cls = torch.where(
        pos,
        score * (1 - prob) ** 2 * F.softplus(-p[:, 0]),
        prob**2 * F.softplus(p[:, 0]),
    )
    box = F.smooth_l1_loss(p[:, 1:], t[:, 1:], reduction="none", beta=0.25).sum(1)
    return (cls.sum() + 2 * (score * box).sum()) / score.sum().clamp(min=1)


def train(steps=2600, control=False):
    torch.manual_seed(743)
    torch.set_num_threads(5)
    cv.setNumThreads(1)
    rng = np.random.default_rng(743)
    images = gray(np.load("run/train.npy"))
    if control:
        labels = [
            [b + [1.0] for b in boxes]
            for boxes in json.loads(Path("run/train_gt.json").read_text())
        ]
    else:
        labels = json.loads(Path("run/train_teacher.json").read_text())
    model = network().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.003, total_steps=steps, pct_start=0.1
    )
    t0 = time.time()
    total = 0.0
    for step in range(1, steps + 1):
        x, y = batch(images, labels, rng)
        value = loss(model(x.contiguous(memory_format=torch.channels_last)), y)
        opt.zero_grad()
        value.backward()
        opt.step()
        sched.step()
        total += value.item()
        if step % 100 == 0:
            print(step, round(total / 100, 4), round(time.time() - t0, 1), flush=True)
            total = 0.0
            torch.save(
                model.state_dict(), "run/control.pt" if control else "run/student.pt"
            )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--control",
        action="store_true",
        help="Train a separate model on FDDB ground truth",
    )
    train(control=parser.parse_args().control)
