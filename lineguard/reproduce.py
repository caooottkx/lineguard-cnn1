"""Verify, summarize, evaluate, or train the LineGuard benchmark."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .paths import ROOT

ANALYSES = [
    ("analyze",),
    ("compare",),
    ("diagnostics",),
    ("demo",),
    ("preview",),
    ("viewer",),
    ("verify",),
]
STEPS = {
    "verify": [("verify",)],
    "summary": ANALYSES,
    "evaluate": [("run", "--eval-only"), ("ablations", "--eval-only")],
    "train": [("run",), ("ablations",)],
}
TAIL = [("classical",), ("stress",), *ANALYSES, ("benchmark",)]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="For one image use: python -m lineguard predict --help"
    )
    parser.add_argument("action", choices=STEPS, default="verify", nargs="?")
    parser.add_argument("--out", type=Path, help="New output directory (default: runs/<action>)")
    args = parser.parse_args()
    steps = STEPS[args.action]
    target = ROOT
    if args.action == "verify":
        if args.out:
            parser.error("verify checks the distributed files in place. Omit --out.")
    else:
        target = (args.out or ROOT / "runs" / args.action).resolve()
        if target.exists():
            parser.error("Output already exists. Choose a new directory with --out.")
        (target / "results").mkdir(parents=True)
        (target / "docs").mkdir()
        # Only copy immutable inputs, so missing derived results cannot be hidden.
        if args.action != "train":
            for name in ("loss.csv", "extra_loss.csv"):
                shutil.copy2(ROOT / "results" / name, target / "results" / name)
        if args.action == "summary":
            for name in ("predictions.npz", "extra.npz", "classical.npz", "stress.npz"):
                shutil.copy2(ROOT / "results" / name, target / "results" / name)
        else:
            steps = [*steps, *TAIL]
    models = (target if args.action == "train" else ROOT) / "models"
    env = dict(os.environ, LINEGUARD_OUTPUT=str(target), LINEGUARD_MODELS=str(models))
    for module, *options in steps:
        print("Running", module, *options, flush=True)
        subprocess.run(
            [sys.executable, "-m", f"lineguard.{module}", *options], check=True, cwd=ROOT, env=env
        )
    print("Finished", target)


if __name__ == "__main__":
    main()
