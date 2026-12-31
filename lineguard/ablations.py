"""新增的配对重训消融。直接执行训练，评估所有双线测试条件并保存预测。"""

import argparse
import csv

import numpy as np

from .innovation import detect, fuse
from .run import CNN, MODELS, OUT, SEEDS, augment, cases, load

DETECTORS = {
    "rows": {"direction": "rows"},
    "cols": {"direction": "cols"},
    "no_pair": {"adjacent": False},
    "residual_only": {"raw": False},
    "tau1": {"tau": 1.0},
    "tau4": {"tau": 4.0},
}
NEW = (
    *DETECTORS,
    "zero",
    "visible_mean",
    "local_mean",
    "median",
    "square_aug",
    "pixel_aug",
    "oracle",
)


def local_average(gray, mask):
    """同一幅图像内 5×5 邻域未标记像素均值，无可用像素时回退为 0.5。"""

    def sums(v):
        v = np.pad(v.astype(np.float32), ((0, 0), (3, 2), (3, 2)))
        u = v.cumsum(1).cumsum(2)
        return u[:, 5:, 5:] - u[:, 5:, :-5] - u[:, :-5, 5:] + u[:, :-5, :-5]

    n = sums(~mask)
    return np.divide(sums(gray * (~mask)), n, out=np.full_like(gray, 0.5), where=n > 0)


def transform(x, mode, true_mask=None):
    if mode not in NEW:
        raise ValueError(mode)
    if mode == "oracle":
        if true_mask is None:
            raise ValueError("Oracle is a diagnostic requiring a known occlusion mask.")
        return fuse(x, np.broadcast_to(true_mask, x.shape))
    if mode in ("square_aug", "pixel_aug", "median"):
        if mode == "median":
            padded = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="edge")
            windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))
            x = np.median(windows, axis=(3, 4))
        return fuse(x, np.zeros_like(x, bool))
    m = detect(x, **DETECTORS.get(mode, {}))
    value = 0.5
    if mode == "zero":
        value = 0.0
    elif mode == "visible_mean":
        n = (~m).sum((1, 2), keepdims=True)
        value = np.divide(
            (x * (~m)).sum((1, 2), keepdims=True),
            16 * n,
            out=np.full(n.shape, 0.5, np.float32),
            where=n > 0,
        )
    elif mode == "local_mean":
        value = local_average(x.astype(np.float32) / 16, m)
    return fuse(x, m, replacement=value)


def perturb(x, rng, extra, mode):
    """与标准增强共用图像顺序、是否遮挡、条带几何。新随机量由独立流生成。"""
    q, m = augment(x, rng, return_mask=True)
    if mode == "square_aug":
        # 共用每张图的恒定灰度与是否遮挡，改为均匀位置的 4×4 方块。
        val = np.where(m, q, 0).max((1, 2), keepdims=True)
        i, j = np.indices((8, 8))
        a, b = extra.integers(0, 5, (2, len(x), 1, 1))
        m = m.any((1, 2), keepdims=True) & (i >= a) & (i < a + 4) & (j >= b) & (j < b + 4)
        q = np.where(m, val, x)
    if mode == "pixel_aug":
        q = np.where(m, extra.integers(0, 17, x.shape, dtype=np.int16), x)
    return q, m


def train_new(seed, mode, train_x, train_y, log):
    net = CNN(seed)
    rng = np.random.default_rng(seed + 100)
    extra = np.random.default_rng(seed + 9000)
    for epoch in range(1, 31):
        order = rng.permutation(len(train_y))
        q, m = perturb(train_x[order], rng, extra, mode)
        features = transform(q, mode, m if mode == "oracle" else None)
        total = 0.0
        for i in range(0, len(order), 128):
            xb = features[i : i + 128]
            loss = net.train_batch(
                xb, train_y[order[i : i + 128]], 0.002 if epoch <= 22 else 0.0006
            )
            total += len(xb) * loss
        log.writerow([seed, mode, epoch, total / len(order)])
    np.savez(MODELS / f"{mode}_{seed}.npz", *net.params)


def ground_truth(axis, start, width=2):
    m = np.zeros((8, 8), bool)
    if axis == "H":
        m[start : start + width] = True
    elif axis == "V":
        m[:, start : start + width] = True
    return m


def classify(net, features):
    return np.concatenate([net.forward(b).argmax(1) for b in np.array_split(features, 6)])


def evaluate_new():
    x, y = load("tes")
    tests = list(cases(x))
    pred = np.empty((len(SEEDS), len(NEW), len(tests), len(y)), np.uint8)
    for j, mode in enumerate(NEW):
        nets = [CNN.load(MODELS / f"{mode}_{s}.npz") for s in SEEDS]
        for k, (_, axis, start, q) in enumerate(tests):
            features = transform(q, mode, ground_truth(axis, start) if mode == "oracle" else None)
            for i, net in enumerate(nets):
                pred[i, j, k] = classify(net, features)
        print("evaluated", mode, flush=True)
    np.savez_compressed(
        OUT / "extra.npz",
        pred=pred,
        labels=y,
        seeds=SEEDS,
        modes=NEW,
        specs=[t[:3] for t in tests],
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    for path in (OUT, MODELS):
        path.mkdir(exist_ok=True)
    if not args.eval_only:
        x, y = load("tra")
        with (OUT / "extra_loss.csv").open("w", newline="") as f:
            log = csv.writer(f)
            log.writerow(["seed", "mode", "epoch", "cross_entropy"])
            for mode in NEW:
                for seed in SEEDS:
                    train_new(seed, mode, x, y, log)
                print("trained", mode, flush=True)
    evaluate_new()


if __name__ == "__main__":
    main()
