"""同一批受损图像上的传统分类器对照。训练库无增强，距离并列取最早样本。"""

import numpy as np

from .innovation import detect
from .run import OUT, cases, load

METHODS = ("knn_plain", "knn_range", "knn_paired", "knn_trend")


def masks(q):
    return (
        np.zeros_like(q, bool),
        detect(q, affine=False, adjacent=False),
        detect(q, affine=False),
        detect(q),
    )


def nearest(q, m, train, labels):
    n = len(q)
    x = train.reshape(-1, 64).astype(np.float32).T.copy()
    xx = x * x
    w = (~m).reshape(n, 64).astype(np.float32)
    b = q.reshape(n, 64).astype(np.float32)
    pred = []
    for i in range(0, n, 128):
        a = w[i : i + 128]
        # 对同一查询，所有邻居共享 sum(w*q*q)，可从距离中消去。
        d = a @ xx - (2 * a * b[i : i + 128]) @ x
        pred.append(labels[d.argmin(axis=1)])
    return np.concatenate(pred)


def main():
    OUT.mkdir(exist_ok=True)
    tx, ty = load("tra")
    x, y = load("tes")
    specs, preds = [], []
    for fill, axis, s, q in cases(x):
        specs.append((fill, axis, s))
        preds.append([nearest(q, m, tx, ty) for m in masks(q)])
    pred = np.array(preds, dtype=np.uint8).transpose(1, 0, 2)
    np.savez_compressed(OUT / "classical.npz", pred=pred, labels=y, specs=specs, modes=METHODS)
    print("1-NN clean, damaged")
    print(np.column_stack([(pred[:, 0] == y).mean(1), (pred[:, 1:] == y).mean((1, 2))]) * 100)


if __name__ == "__main__":
    main()
