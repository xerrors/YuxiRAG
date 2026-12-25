"""Check the archive and reproduce the numerical tables without model calls."""
import argparse
from hashlib import sha256
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
SECTIONS = {
    "systems": ("reader/report.py", "reader/systems.py"),
    "controls": ("reader/controls.py",),
    "ranking": ("ranking/replay.py", "reader/summary_reader.py"),
    "needs": ("needs/check.py",),
    "timing": ("timing/replay_timing.py",),
    "cost": ("figure/check.py",),
    "comparisons": ("comparisons/check.py", "comparisons/fusion.py"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("section", nargs="?", choices=("all", *SECTIONS), default="all")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O so all replay checks are enabled")
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        if sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Replay input does not match SHA256SUMS: {name}")
    for label, scripts in SECTIONS.items():
        if args.section in ("all", label):
            for script in scripts:
                print(f"\n--- {script} ---")
                runpy.run_path(str(ROOT / script), run_name="__main__")


if __name__ == "__main__":
    main()
