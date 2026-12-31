"""Train paired CNNs and evaluate every possible width-two stripe position."""

import argparse
import csv

import numpy as np

from .cnn import CNN, check
from .innovation import encode
from .paths import MODELS, OUT, ROOT

SEEDS = (11, 23, 37, 51, 79)
MODES = ("clean_cnn", "aug", "replace", "mask", "full", "rich_aug", "rich_full", "range_only")
FILLS = ("clean", "black", "gray", "white", "jitter", "gradient", "ramp_noise")


def load(split):
    a = np.loadtxt(ROOT / "data" / ("optdigits." + split), delimiter=",", dtype=np.int16)
    return a[:, :64].reshape(-1, 8, 8), a[:, 64]


def augment(x, rng, rich=False, return_mask=False):
    n = len(x)
    shape = (n, 1, 1)
    i, j = np.indices((8, 8))
    coord = np.where(rng.random(shape) < 0.5, i, j)
    offset = coord - rng.integers(0, 7, shape)
    band = (offset >= 0) & (offset < 2) & (rng.random(shape) < 0.65)
    values = rng.integers(0, 17, shape, dtype=np.int16)
    if rich:
        kind = rng.integers(0, 4, shape)
        noise = rng.integers(-1, 2, x.shape)
        ramp = i + j - coord + 4
        values = np.choose(kind, [values, 8 + noise, ramp, ramp + noise])
    q = np.where(band, values, x).astype(np.int16)
    return (q, band) if return_mask else q


def prepare(x, mode):
    base = {
        "rich_aug": "aug",
        "rich_full": "full",
        "range_only": "full",
        "no_affine": "full",
    }.get(mode, mode)
    return encode(x, base, mode not in ("range_only", "no_affine"))


def train(seed, mode, x, y, log):
    net = CNN(seed)
    rng = np.random.default_rng(seed + 100)
    order = np.random.default_rng(seed + 100) if mode.startswith("rich_") else rng
    for epoch in range(1, 31):
        idx = order.permutation(len(y))
        batch = x[idx]
        if mode != "clean_cnn":
            batch = augment(batch, rng, mode.startswith("rich_"))
        else:
            augment(batch, rng)  # Keep minibatch order identical.
        features = prepare(batch, mode)
        total = 0
        for i in range(0, len(y), 128):
            xb = features[i : i + 128]
            total += len(xb) * net.train_batch(
                xb, y[idx[i : i + 128]], 0.002 if epoch <= 22 else 0.0006
            )
        log.writerow([seed, mode, epoch, total / len(y)])
    np.savez(MODELS / f"{mode}_{seed}.npz", *net.params)


def cases(x):
    yield "clean", "-", 0, x
    for fill in FILLS[1:]:
        for axis in "HV":
            for start in range(7):
                rng = np.random.default_rng(1000 + start + 10 * (axis == "V"))
                mask = np.ones((8, 8), bool)
                mask[start : start + 2] = False
                ramp = np.arange(4, 12)[None, :]
                if axis == "V":
                    mask, ramp = mask.T, ramp.T
                if fill in ("jitter", "ramp_noise"):
                    values = (8 if fill == "jitter" else ramp) + rng.integers(-1, 2, x.shape)
                elif fill == "gradient":
                    values = ramp
                else:
                    values = {"black": 0, "gray": 8, "white": 16}[fill]
                yield fill, axis, start, np.where(mask, x, values).astype(np.int16)


def evaluate():
    x, y = load("tes")
    tests = list(cases(x))
    preds = []
    for seed in SEEDS:
        per_seed = []
        for mode in (*MODES, "no_affine"):
            key = "full" if mode == "no_affine" else mode
            net = CNN.load(MODELS / f"{key}_{seed}.npz")
            p = []
            for _, _, _, q in tests:
                f = prepare(q, mode)
                p.append(np.concatenate([net.forward(b).argmax(1) for b in np.array_split(f, 6)]))
            per_seed.append(p)
        preds.append(per_seed)
        print("evaluated", seed, flush=True)
    np.savez_compressed(
        OUT / "predictions.npz",
        pred=np.array(preds, dtype=np.uint8),
        labels=y,
        seeds=SEEDS,
        modes=(*MODES, "no_affine"),
        specs=[s[:3] for s in tests],
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    check()
    for folder in (OUT, MODELS):
        folder.mkdir(exist_ok=True)
    if args.eval_only:
        evaluate()
        return
    x, y = load("tra")
    with (OUT / "loss.csv").open("w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["seed", "mode", "epoch", "cross_entropy"])
        for seed in SEEDS:
            for mode in MODES:
                train(seed, mode, x, y, log)
            print("trained", seed, flush=True)
    evaluate()


if __name__ == "__main__":
    main()
