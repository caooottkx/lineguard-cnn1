import csv

import numpy as np

from .run import FILLS, OUT


def save(name, columns, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows(rows)


def main():
    d = np.load(OUT / "predictions.npz")
    ok = d["pred"] == d["labels"]
    modes = list(d["modes"])
    scores = []
    for fill in FILLS:
        scores.append(ok[:, :, d["specs"][:, 0] == fill].mean((2, 3)) * 100)
    scores.append(np.mean(scores[1:], axis=0))
    summary, detail, paired = [], [], []
    for name, s in zip((*FILLS, "damaged_mean"), scores):
        print(name, " ".join(f"{v:.3f}" for v in s.mean(0)))
        for j, mode in enumerate(modes):
            summary.append([name, mode, s[:, j].mean(), s[:, j].std(ddof=1)])
            for seed, v in zip(d["seeds"], s[:, j]):
                detail.append([name, mode, seed, v])
            if mode != "full":
                delta = s[:, modes.index("full")] - s[:, j]
                paired.append(
                    [
                        name,
                        "full",
                        mode,
                        delta.mean(),
                        delta.min(),
                        delta.max(),
                        (delta > 0).sum(),
                    ]
                )
    for name, s in zip((*FILLS, "damaged_mean"), scores):
        delta = s[:, modes.index("rich_full")] - s[:, modes.index("rich_aug")]
        paired.append(
            [
                name,
                "rich_full",
                "rich_aug",
                delta.mean(),
                delta.min(),
                delta.max(),
                (delta > 0).sum(),
            ]
        )
    save("summary.csv", ["condition", "model", "mean_pct", "sample_sd"], summary)
    save("seeds.csv", ["condition", "model", "seed", "accuracy_pct"], detail)
    save(
        "paired.csv", ["condition", "model", "reference", "gain_pp", "min", "max", "wins"], paired
    )


if __name__ == "__main__":
    main()
