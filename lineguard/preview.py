"""Rebuild the README figure from two published, paired predictions."""

import numpy as np

from .innovation import detect
from .paths import DOCS, OUT
from .run import cases, load


def main():
    samples = (33, 2)
    x, y = load("tes")
    with np.load(OUT / "predictions.npz") as data:
        index = np.flatnonzero((data["specs"] == ["gradient", "H", "2"]).all(axis=1)).item()
        p = data["pred"][list(data["seeds"]).index(11), :, index]
        methods = list(data["modes"])
    q = list(cases(x))[index][3]
    mask = detect(q)
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="970" height="360" viewBox="0 0 970 360" role="img">',
        "<title>Gradient occlusion on two Optdigits test images</title>",
        "<desc>Rows three and four are occluded. The detector helps with digit 5 but the CNN misreads digit 2.</desc>",
        '<rect width="970" height="360" fill="#f5f8f7" rx="14"/>',
        '<path d="M28 59 H942 M28 204 H942 M594 73 V334" stroke="#c8d5d5" stroke-width="1.3"/>',
    ]

    def label(x, y, text, size=20, color="#203944", weight=600):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}" text-anchor="middle">{text}</text>'
        )

    for center, name in zip(
        (90, 226, 362, 498, 690, 865),
        ("Original", "Occluded", "Mask", "Filled", "Baseline", "LineGuard"),
    ):
        label(center, 39, name)
    for row, idx in enumerate(samples):
        top = 76 + row * 144
        for col, grid in enumerate(
            [x[idx], q[idx], mask[idx] * 16, np.where(mask[idx], 8, q[idx])]
        ):
            left = 34 + col * 136
            svg.append(f'<rect x="{left}" y="{top}" width="112" height="112" fill="#122631"/>')
            for i, j in zip(*np.nonzero(grid)):
                v = grid[i, j] / 16
                color = (
                    "#36cab0"
                    if col == 2
                    else "rgb("
                    + ",".join(str(round(a + (255 - a) * v)) for a in (18, 38, 49))
                    + ")"
                )
                svg.append(
                    f'<rect x="{left + 14 * j}" y="{top + 14 * i}" width="14" height="14" fill="{color}"/>'
                )
        for k, method in enumerate(["aug", "full"]):
            value = p[methods.index(method), idx]
            correct = value == y[idx]
            color = "#006b5d" if correct else "#ae401f"
            label(690 + 175 * k, top + 64, value, 50, color, 700)
            label(690 + 175 * k, top + 93, "correct" if correct else "error", 18, color, 500)
    svg.append("</svg>")
    (DOCS / "preview.svg").write_text("\n".join(svg) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
