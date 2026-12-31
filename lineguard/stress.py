"""冻结已有模型，测量宽度、趋势和局部遮挡的分布变化，不用测试结果选择模型。"""

import numpy as np

from .ablations import NEW, classify, ground_truth, transform
from .run import CNN, FILLS, MODELS, OUT, SEEDS, load, prepare

CHECK = ("aug", "full", "no_pair", "range_only", "rich_aug", "rich_full", "square_aug", "oracle")


def stress_cases(x):
    # 宽度改变时仍测试原有六种亮度，遍历所有合法位置。
    for width in (1, 3):
        for fill in FILLS[1:]:
            for axis in "HV":
                for s in range(9 - width):
                    mask = ground_truth(axis, s, width)
                    rng = np.random.default_rng(3000 + width * 100 + s + 10 * (axis == "V"))
                    ramp = np.arange(4, 12)[None, :]
                    if axis == "V":
                        ramp = ramp.T
                    values = {
                        "black": 0,
                        "white": 16,
                        "gray": 8,
                        "gradient": ramp,
                        "jitter": 8,
                        "ramp_noise": ramp,
                    }[fill]
                    if fill in ("jitter", "ramp_noise"):
                        values = values + rng.integers(-1, 2, x.shape)
                    yield f"width{width}", fill, axis, str(s), np.where(mask, values, x), mask
    for name, profile in [("reverse", np.arange(11, 3, -1)), ("zigzag", np.array([4, 11] * 4))]:
        for axis in "HV":
            for s in range(7):
                mask = ground_truth(axis, s)
                values = profile[None, :] if axis == "H" else profile[:, None]
                yield name, name, axis, str(s), np.where(mask, values, x), mask
    for i in range(5):
        for j in range(5):
            mask = np.zeros((8, 8), bool)
            mask[i : i + 4, j : j + 4] = True
            yield "patch", "gray", "P", f"{i}_{j}", np.where(mask, 8, x), mask


def main():
    OUT.mkdir(exist_ok=True)
    x, y = load("tes")
    tests = list(stress_cases(x))
    preds = np.empty((len(SEEDS), len(CHECK), len(tests), len(y)), np.uint8)
    for j, mode in enumerate(CHECK):
        nets = [CNN.load(MODELS / f"{mode}_{s}.npz") for s in SEEDS]
        for k, (*_, q, m) in enumerate(tests):
            features = (
                transform(q, mode, m if mode == "oracle" else None)
                if mode in NEW
                else prepare(q, mode)
            )
            for i, net in enumerate(nets):
                preds[i, j, k] = classify(net, features)
        print("stress", mode, flush=True)
    np.savez_compressed(
        OUT / "stress.npz",
        pred=preds,
        labels=y,
        seeds=SEEDS,
        modes=CHECK,
        specs=[t[:4] for t in tests],
    )


if __name__ == "__main__":
    main()
