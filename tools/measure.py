"""Read the face_stats telemetry of the current H743_Vision firmware via SWD."""

import argparse
import json
import re
import statistics
import subprocess
import time
from pathlib import Path


def find_tool(plugins, name):
    matches = list(plugins.glob(f"*/tools/bin/{name}.exe"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {name} in {plugins}, found {len(matches)}")
    return str(matches[0])


def read_stats(cli, address, count=8):
    raw = subprocess.check_output(
        [cli, "-c", "port=SWD", "mode=HOTPLUG", "-r32", hex(address), str(count * 4)],
        timeout=12,
    ).decode(errors="replace")
    words = []
    for line in raw.splitlines():
        match = re.match(r"^\s*0x([0-9a-fA-F]+)\s*:\s*(.*)", line)
        if match and int(match[1], 16) == address + 4 * len(words):
            words.extend(
                int(v, 16) for v in re.findall(r"\b[0-9a-fA-F]{8}\b", match[2])
            )
    if len(words) != count:
        raise RuntimeError(
            "Cannot parse ST-LINK result. Check probe connection and firmware."
        )
    return words


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ide", type=Path, required=True, help="STM32CubeIDE folder containing plugins"
    )
    parser.add_argument(
        "--elf", type=Path, default=Path("firmware/Release/H743_Vision.elf")
    )
    parser.add_argument("--output", type=Path, default=Path("run/board-stats.json"))
    parser.add_argument("--samples", type=int, default=20)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    plugins = args.ide / "plugins"
    cli = find_tool(plugins, "STM32_Programmer_CLI")
    nm = find_tool(plugins, "arm-none-eabi-nm")
    symbols = subprocess.check_output([nm, str(args.elf)], text=True)
    match = re.search(r"^([0-9a-fA-F]+) B face_stats$", symbols, re.MULTILINE)
    if not match:
        raise RuntimeError("Missing face_stats in ELF")
    address = int(match[1], 16)
    counter = re.search(r"^([0-9a-fA-F]+) B student_cycles$", symbols, re.MULTILINE)
    start = int(counter[1], 16) if counter else address
    first = min(address, start)
    count = (max(address + 32, start + 64 if counter else address + 32) - first) // 4
    if count > 1024:
        raise RuntimeError("Unexpected symbol layout")
    rows = []
    for _ in range(5 * args.samples):
        raw = read_stats(cli, first, count)
        offset = (address - first) // 4
        values = raw[offset : offset + 8]
        if counter:
            idx = (start - first) // 4
            profile = raw[idx : idx + 16]
            if profile[0] != profile[-1] or profile[0] != values[0]:
                time.sleep(0.07)
                continue
        frame = values[0]
        if frame and frame == values[-1] and (not rows or frame != rows[-1][0]):
            rows.append(values + (profile[1:10] if counter else []))
        if len(rows) == args.samples:
            break
        time.sleep(0.14)
    if len(rows) != args.samples:
        raise RuntimeError(f"Only {len(rows)} distinct frames. Verify ELF and camera.")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(rows, indent=2))
    for index, name in [(2, "Detection"), (3, "Display"), (4, "Period")]:
        print(name, statistics.median(row[index] for row in rows), "ms")
    print("Capture error counter:", rows[0][5], "to", rows[-1][5])


if __name__ == "__main__":
    main()
