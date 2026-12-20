"""One-shot on-target replay of native RGB565 captures via a hardware breakpoint.
Runs only after an explicit flash step. Detach restores live camera operation.
"""

import argparse
import re
import subprocess
import time
from pathlib import Path

from measure import find_tool

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--ide", type=Path, required=True)
parser.add_argument(
    "--elf", type=Path, default=Path("firmware/Release/H743_Vision.elf")
)
parser.add_argument("frames", type=Path, nargs="+")
args = parser.parse_args()
root = Path.cwd()


def tool(name):
    return find_tool(args.ide / "plugins", name)


elf = args.elf
nm = subprocess.check_output([tool("arm-none-eabi-nm"), "-n", str(elf)], text=True)
symbols = {
    k: int(a, 16)
    for a, k in re.findall(r"^([0-9a-fA-F]+)\s+\w\s+(\S+)$", nm, re.MULTILINE)
}
needed = [
    "frame_buffer",
    "buff_frame",
    "face_detect",
    "HAL_GPIO_TogglePin",
    "face_stats",
]
print({k: hex(symbols[k]) for k in needed})
cli = tool("STM32_Programmer_CLI")
cmds = [
    "set pagination off",
    "set confirm off",
    "set remotetimeout 12",
    "target remote localhost:61238",
]
Path("run").mkdir(exist_ok=True)
for i, path in enumerate(args.frames):
    payload = path.read_bytes()
    if len(payload) != 153600:
        parser.error(f"{path} must have 153600 bytes")
    name = str(i)
    filename = "input-" + name + ".bin"
    Path("run", filename).write_bytes(payload)
    cmds += [
        "thbreak *0x{:x}".format(symbols["face_detect"]),
        "continue",
        "restore run/"
        + filename
        + " binary 0x{:x} 0 153600".format(symbols["frame_buffer"]),
        "thbreak *0x{:x}".format(symbols["HAL_GPIO_TogglePin"]),
        "continue",
        "dump binary memory run/target-"
        + name
        + ".bin 0x{:x} 0x{:x}".format(
            symbols["buff_frame"], symbols["buff_frame"] + 153600
        ),
        "x/8uw 0x{:x}".format(symbols["face_stats"]),
    ]
cmds += ["detach", "quit"]
script = root / "run/replay.gdb"
script.write_text("\n".join(cmds) + "\n")
with open("run/replay-server.log", "w") as log:
    server = subprocess.Popen(
        [
            tool("ST-LINK_gdbserver"),
            "-d",
            "-g",
            "-p",
            "61238",
            "-cp",
            str(Path(cli).parent),
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    try:
        time.sleep(1.0)
        done = subprocess.run(
            [tool("arm-none-eabi-gdb"), "-nx", "-batch", "-x", str(script), str(elf)],
            check=False,
            capture_output=True,
            timeout=30 + 10 * len(args.frames),
        )
        print(
            done.stdout.decode(errors="replace"), done.stderr.decode(errors="replace")
        )
        if done.returncode:
            raise RuntimeError("GDB replay failed")
    finally:
        try:
            server.wait(timeout=3)
        except subprocess.TimeoutExpired:
            server.terminate()
            server.wait(timeout=4)
        subprocess.run(
            [cli, "-c", "port=SWD", "mode=HOTPLUG", "-run"],
            check=True,
            stdout=subprocess.DEVNULL,
            timeout=12,
        )
