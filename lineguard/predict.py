"""Classify an Optdigits test image or an 8 x 8 CSV with a CNN or nearest neighbor."""

import argparse
from pathlib import Path

import numpy as np

from .ablations import NEW, transform
from .classical import METHODS, masks, nearest
from .run import CNN, FILLS, MODELS, MODES, SEEDS, cases, load, prepare


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--model", choices=(*MODES, *(m for m in NEW if m != "oracle"), *METHODS), default="full"
    )
    ap.add_argument("--seed", type=int, choices=SEEDS, default=11)
    ap.add_argument("--index", type=int, default=19)
    ap.add_argument("--csv", help="8 rows of 8 values in [0,16], bright strokes")
    ap.add_argument("--fill", choices=FILLS, default="clean")
    ap.add_argument("--axis", choices=["H", "V"], default="H")
    ap.add_argument("--start", type=int, choices=range(7), default=2)
    ap.add_argument(
        "--weights-dir",
        type=Path,
        default=MODELS,
        help="Load a retrained model from e.g. runs/train/models",
    )
    args = ap.parse_args()
    if args.csv:
        x = np.loadtxt(args.csv, delimiter=",")
        if x.shape != (8, 8) or not np.isfinite(x).all() or x.min() < 0 or x.max() > 16:
            ap.error("Expected a finite 8x8 matrix in [0,16].")
        if args.fill != "clean":
            ap.error("Use --fill only with a test image.")
        x = x[None]
    else:
        x, y = load("tes")
        if not 0 <= args.index < len(y):
            ap.error("Index outside test set")
        if args.fill != "clean":
            x = next(
                q for f, a, s, q in cases(x) if (f, a, s) == (args.fill, args.axis, args.start)
            )
        print("label", y[args.index])
        x = x[[args.index]]
    if args.model in METHODS:
        m = masks(x)[METHODS.index(args.model)]
        tx, ty = load("tra")
        print("input", x[0], "ignored pixels", m[0].astype(int), sep="\n")
        print("prediction", nearest(x, m, tx, ty)[0])
        return
    z = transform(x, args.model) if args.model in NEW else prepare(x, args.model)
    net = CNN.load(args.weights_dir / f"{args.model}_{args.seed}.npz")
    logits = net.forward(z)[0]
    prob = np.exp(logits - logits.max())
    print("input", x[0], "mask channel", z[0, :, :, 1].astype(int), sep="\n")
    print("prediction", logits.argmax(), "softmax", np.round(prob / prob.sum(), 4))


if __name__ == "__main__":
    main()
