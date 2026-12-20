"""Download verified teacher, student and Penn-Fudan / FDDB inputs. Python 3.10+."""

import argparse
import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

INPUTS = {
    "fddb.zip": (
        "https://codeload.github.com/tomasz-lewicki/fddb-boxes/zip/be2f162ec9d0e9cf7e660cd41c26e06a1429df56",
        "bd007ac875eace23eb092eae5ee4bfdcfb23dadab7dc312ed9bc6ae72eca92a6",
    ),
    "teacher.onnx": (
        "https://github.com/lindevs/yolov8-face/releases/download/1.0.1/yolov8l-face-lindevs.onnx",
        "52dc39e46a7316398c95d30dd669a641382c9fdd8b675ad32aa65585bf820ea0",
    ),
    "yunet.onnx": (
        (
            "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
            "face_detection_yunet/face_detection_yunet_2023mar.onnx"
        ),
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "PennFudanPed.zip": (
        "https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip",
        "9095a9613c95586f1c7f2a327d454833d16e0f5e17e5f83d35027ffd315b48e2",
    ),
}


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path}. Expected {expected}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("data"))
    parser.add_argument(
        "--student-only", action="store_true", help="Fetch only YOLO and FDDB"
    )
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in INPUTS.items():
        if args.student_only and name not in ("teacher.onnx", "fddb.zip"):
            continue
        dest = args.directory / name
        if dest.exists():
            verify(dest, digest)
        else:
            print(f"Downloading {name}", flush=True)
            with tempfile.TemporaryDirectory(dir=args.directory) as tmp:
                part = Path(tmp) / name
                with urlopen(url, timeout=90) as response, part.open("wb") as f:
                    shutil.copyfileobj(response, f)
                verify(part, digest)
                part.rename(dest)
        print(f"Verified {dest}")


if __name__ == "__main__":
    main()
