"""Fold BN and emit FP32 / channel-wise INT8 model coefficients for the same C kernels."""

from pathlib import Path

import numpy as np
import torch
from student import gray, network


def arr(f, kind, name, x):
    print(f"static const {kind} {name}[]={{", file=f)
    for row in np.array_split(x.flatten(), max(1, x.size // 16)):
        print(
            ",".join(str(int(v)) if kind == "int8_t" else f"{v:.8e}f" for v in row)
            + ",",
            file=f,
        )
    print("};", file=f)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--control", action="store_true")
    control = parser.parse_args().control
    out = Path("run/control" if control else "run")
    out.mkdir(exist_ok=True)
    torch.set_num_threads(5)
    net = network()
    net.load_state_dict(
        torch.load(
            "run/control.pt" if control else "run/student.pt",
            map_location="cpu",
            weights_only=True,
        )
    )
    export(net.eval(), out)


@torch.no_grad()
def export(net, out):
    train = np.load("run/train.npy", mmap_mode="r")
    x = torch.from_numpy(gray(train[:128])).float()[:, None] / 128 - 1
    for fp in [False, True]:
        with open(out / ("student_" + ("fp32" if fp else "int8") + ".inc"), "w") as f:
            scale = 1 / 128
            layers = []
            features = x
            for i, block in enumerate(net):
                head = i == 6
                conv = (
                    block
                    if head
                    else torch.nn.utils.fuse_conv_bn_eval(block[0], block[1])
                )
                features = block(features)
                outscale = (
                    1
                    if fp or head
                    else float(np.percentile(features.numpy(), 99.995)) / 127
                )
                w = conv.weight.numpy().transpose(0, 2, 3, 1)
                b = conv.bias.numpy()
                if fp:
                    arr(f, "float", f"w{i}", w)
                    mult = "NULL"
                else:
                    ws = np.maximum(np.abs(w).max(axis=(1, 2, 3)), 1e-8) / 127
                    arr(
                        f,
                        "int8_t",
                        f"w{i}",
                        np.rint(w / ws[:, None, None, None]).clip(-127, 127),
                    )
                    mult = f"m{i}"
                    arr(f, "float", mult, ws * scale / outscale)
                arr(f, "float", f"b{i}", b / outscale)
                layers.append(
                    f"{{{conv.in_channels},{conv.out_channels},{conv.stride[0]},w{i},b{i},{mult}}}"
                )
                scale = outscale
            print(
                "static const StudentLayer model[]={" + ",".join(layers) + "};", file=f
            )


if __name__ == "__main__":
    main()
