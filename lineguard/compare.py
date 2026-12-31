"""汇总原始与扩展模型。只读取预测归档，不修改权重。"""

import numpy as np

from .analyze import save
from .run import FILLS, OUT, SEEDS, load


def macro_f1(pred, labels):
    # 对所有位置合并计数，每个种子独立算一次宏 F1。
    truth = np.broadcast_to(labels, pred.shape)
    mat = np.bincount((truth * 10 + pred).ravel(), minlength=100).reshape(10, 10)
    return np.mean(2 * mat.diagonal() / (mat.sum(0) + mat.sum(1))) * 100


def read_all():
    preds = {}
    _, y = load("tes")
    specs = None
    for file in ("predictions", "extra", "classical"):
        with np.load(OUT / f"{file}.npz") as d:
            if specs is None:
                specs = d["specs"]
            assert np.array_equal(specs, d["specs"]) and np.array_equal(y, d["labels"])
            if "seeds" in d:
                assert np.array_equal(SEEDS, d["seeds"])
            a = d["pred"]
            if file == "classical":
                a = a[None]
            for j, name in enumerate(d["modes"]):
                preds[str(name)] = a[:, j]
    return preds, specs, y


def describe(preds, specs, y):
    rows, detail, positions = [], [], []
    conds = {
        "clean": specs[:, 0] == "clean",
        "damaged": specs[:, 0] != "clean",
        "H": specs[:, 1] == "H",
        "V": specs[:, 1] == "V",
    }
    conds.update({f: specs[:, 0] == f for f in FILLS[1:]})
    for name, p in preds.items():
        ok = p == y
        acc = {k: ok[:, mask].mean((1, 2)) * 100 for k, mask in conds.items()}
        f1 = np.array([macro_f1(s[1:], y) for s in p])
        sd = acc["damaged"].std(ddof=1) if len(p) > 1 else ""
        rows.append(
            [
                name,
                len(p),
                acc["clean"].mean(),
                acc["damaged"].mean(),
                sd,
                f1.mean(),
                *[acc[k].mean() for k in list(conds)[2:]],
            ]
        )
        for i in range(len(p)):
            detail.append(
                [name, SEEDS[i] if len(p) > 1 else "fixed", *[v[i] for v in acc.values()], f1[i]]
            )
        for spec, avg in zip(specs, ok.mean((0, 2)) * 100):
            positions.append([name, *spec, avg])
    save(
        "comparison.csv",
        ["model", "runs", "clean", "damaged", "sd", "macro_f1", *list(conds)[2:]],
        rows,
    )
    save("all_seeds.csv", ["model", "seed", *conds, "macro_f1"], detail)
    save("positions.csv", ["model", "fill", "axis", "start", "accuracy_pct"], positions)


def paired(preds, specs, y):
    pairs = [("full", k) for k in preds if k != "full" and len(preds[k]) == 5]
    pairs += [
        ("rich_full", "rich_aug"),
        ("knn_trend", "knn_range"),
        ("knn_trend", "knn_paired"),
        ("knn_trend", "knn_plain"),
        ("knn_trend", "full"),
    ]
    yes = {name: (p == y).astype(np.int8) for name, p in preds.items()}
    names, mean_diff = [], []
    for a, b in pairs:
        for cond, ix in [
            ("damaged", slice(1, None)),
            ("clean", slice(0, 1)),
            ("gradient", specs[:, 0] == "gradient"),
            ("ramp_noise", specs[:, 0] == "ramp_noise"),
        ]:
            diff = (yes[a][:, ix] - yes[b][:, ix]).mean(axis=1) * 100
            per_run = diff.mean(1)
            same = len(yes[a]) == len(yes[b]) == 5
            names.append(
                [
                    a,
                    b,
                    cond,
                    per_run.mean(),
                    per_run.min() if same else "",
                    per_run.max() if same else "",
                    (per_run > 0).sum() if same else "",
                ]
            )
            mean_diff.append(diff.mean(0))
    # 所有方法共享同一批重采样索引。先在同一图像内平均位置和训练种子，再按原图抽样。
    rng = np.random.default_rng(20261221)
    arr = np.stack(mean_diff)
    n = len(y)
    draws = []
    for _ in range(100):
        batch = rng.integers(n, size=(100, n))
        counts = np.stack([np.bincount(r, minlength=n) for r in batch])
        draws.append(counts.astype(float) @ arr.T / n)
    ci = np.percentile(np.concatenate(draws), [2.5, 97.5], axis=0).T
    save(
        "contrasts.csv",
        [
            "model",
            "reference",
            "condition",
            "gain_pp",
            "seed_min_pp",
            "seed_max_pp",
            "seed_wins",
            "image_ci_low",
            "image_ci_high",
        ],
        [row + list(bounds) for row, bounds in zip(names, ci)],
    )


def stress():
    d = np.load(OUT / "stress.npz")
    ok = d["pred"] == d["labels"]
    rows = []
    for group in dict.fromkeys(d["specs"][:, 0]):
        mask = d["specs"][:, 0] == group
        scores = ok[:, :, mask, :].mean((2, 3)) * 100
        for j, name in enumerate(d["modes"]):
            rows.append([group, name, mask.sum(), scores[:, j].mean(), scores[:, j].std(ddof=1)])
    save("stress.csv", ["condition", "model", "variants", "mean_pct", "sd"], rows)


def main():
    preds, specs, y = read_all()
    describe(preds, specs, y)
    paired(preds, specs, y)
    stress()


if __name__ == "__main__":
    main()
