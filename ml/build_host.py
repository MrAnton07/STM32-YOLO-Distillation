"""Compile the same detector variants for desktop evaluation from the project root."""

import argparse
import subprocess
import sys
from pathlib import Path


STUDENTS = {
    "fp32": ["-DSTUDENT_FP32=1"],
    "separate": ["-DSTUDENT_DSP=0", "-DSTUDENT_REUSE=0"],
    "int8": ["-DSTUDENT_DSP=0"],
    "dsp": [],
}


def compile_detector(path, flags):
    linux = sys.platform.startswith("linux")
    subprocess.run(
        [
            "gcc", "-O3", "-shared",
            *(["-fPIC"] if linux else []),
            *flags,
            "-Ifirmware/Core/Inc",
            "firmware/Core/Src/face_detector.c",
            *(["-lm"] if linux else []),
            "-o", str(path),
        ],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", action="store_true")
    parser.add_argument(
        "--bundled", action="store_true", help="Use checked-in student parameters"
    )
    parser.add_argument(
        "--student-only", action="store_true", help="Build just the four CNN variants"
    )
    args = parser.parse_args()
    Path("run").mkdir(exist_ok=True)
    variants = {
        "base": ["-Irun/base", "-DUSE_STUDENT=0"],
        "detector": ["-Irun", "-DUSE_STUDENT=0"],
        **STUDENTS,
    }
    if args.student_only:
        for name in ("base", "detector"):
            variants.pop(name)
    if args.control:
        variants = {"control": ["-Irun/control"]}
    for name, flags in variants.items():
        if name in ("detector", "base"):
            required = Path(flags[0][2:]) / "face_model.inc"
        elif args.control:
            required = Path("run/control/student_int8.inc")
        else:
            folder = "firmware/Core/Inc" if args.bundled else "run"
            required = Path(folder) / (
                "student_fp32.inc" if name == "fp32" else "student_int8.inc"
            )
            flags = [*flags, "-I" + folder]
        if not required.is_file():
            raise FileNotFoundError(required)
        compile_detector(f"run/{name}.dll", flags)


if __name__ == "__main__":
    main()
