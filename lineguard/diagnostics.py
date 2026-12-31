"""按真实遮挡几何标记误检、漏检，复核报告图2、表11、附录和分组结果。"""

import numpy as np

from .ablations import ground_truth
from .analyze import save
from .compare import read_all
from .innovation import detect
from .run import FILLS, cases, load


def main():
    preds, specs, y = read_all()
    x, _ = load("tes")
    full = preds["full"] == y
    aug = preds["aug"] == y
    knn = preds["knn_trend"] == y
    mask = detect(x)
    has = mask.any((1, 2))
    clean = []
    for name, ix in [("all", np.ones(len(x), bool)), ("marked", has), ("unmarked", ~has)]:
        clean.append(
            [
                name,
                ix.sum(),
                mask[ix].sum(),
                ((x[ix] == 0) & mask[ix]).sum(),
                aug[:, 0, ix].mean() * 100,
                full[:, 0, ix].mean() * 100,
            ]
        )
    save(
        "clean_masks.csv",
        ["set", "images", "flagged_pixels", "flagged_blank_pixels", "aug", "full"],
        clean,
    )
    types, detection = [], []
    for f, axis, s, q in list(cases(x))[1:]:
        gt = ground_truth(axis, s)
        m = detect(q)
        fp = m & ~gt
        fn = ~m & gt
        cat = fp.any((1, 2)).astype(int) + 2 * fn.any((1, 2))
        types.append(cat)
        detection.append(
            [1 - fn.sum() / (16 * len(y)), fp.sum() / (48 * len(y)), (cat == 0).mean()]
        )
    cat = np.array(types)
    detection = np.array(detection) * 100
    save(
        "detection.csv",
        ["fill", "recall", "false_positive_rate", "exact"],
        [[f, *detection[specs[1:, 0] == f].mean(0)] for f in FILLS[1:]],
    )
    rows = []
    a, b = full[:, 1:], knn[:, 1:]
    for k, label in enumerate(["exact", "over", "miss", "both", "total"]):
        ix = cat == k if k < 4 else np.ones_like(cat, bool)
        ef, ek = a[:, ix], b[:, ix]
        rows.append(
            [
                label,
                ix.sum(),
                100 * ix.mean(),
                100 * ef.mean(),
                100 * ek.mean(),
                *[100 * v.mean() for v in (ef & ek, ef & ~ek, ~ef & ek, ~ef & ~ek)],
            ]
        )
    save(
        "localization.csv",
        [
            "error",
            "n",
            "pct",
            "full",
            "knn_trend",
            "both_right",
            "only_full",
            "only_knn",
            "both_wrong",
        ],
        rows,
    )
    save(
        "digits.csv",
        ["digit", "n", "aug", "full", "knn_trend"],
        [
            [k, (y == k).sum(), *[100 * t[:, 1:, y == k].mean() for t in (aug, full, knn)]]
            for k in range(10)
        ],
    )
    save(
        "by_start.csv",
        ["axis", "start_one_based", "aug", "full", "knn_trend"],
        [
            [
                axis,
                s + 1,
                *[
                    100 * t[:, (specs[:, 1] == axis) & (specs[:, 2] == str(s))].mean()
                    for t in (aug, full, knn)
                ],
            ]
            for axis in "HV"
            for s in range(7)
        ],
    )


if __name__ == "__main__":
    main()
