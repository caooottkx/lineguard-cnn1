"""比较固定批量的端到端推理耗时。随硬件、BLAS 和负载变化。"""

import platform
from time import perf_counter

import numpy as np

from .analyze import save
from .classical import nearest
from .innovation import detect
from .run import CNN, MODELS, OUT, load, prepare


def main():
    OUT.mkdir(exist_ok=True)
    x, _ = load("tes")
    tx, ty = load("tra")
    q = x.copy()
    q[:, 2:4, :] = np.arange(4, 12)
    functions = {}
    for mode in ["aug", "full"]:
        net = CNN.load(MODELS / f"{mode}_11.npz")
        functions[mode] = lambda b, net=net, mode=mode: net.forward(prepare(b, mode)).argmax(1)
    functions["knn_trend"] = lambda b: nearest(b, detect(b), tx, ty)
    # 与 CNN 权重一样，训练库及其平方项只预处理一次。
    db = tx.reshape(-1, 64).astype(np.float32).T.copy()
    sq = db * db

    def cached(b):
        a = (~detect(b)).reshape(-1, 64).astype(np.float32)
        v = b.reshape(-1, 64).astype(np.float32)
        distances = a @ sq - (2 * a * v) @ db
        return ty[distances.argmin(1)]

    assert np.array_equal(cached(q[:128]), functions["knn_trend"](q[:128]))
    functions["knn_trend"] = cached
    rows = []
    for size in [1, 128]:
        batches = [q[i : i + size] for i in range(0, len(q), size)]
        for k in range(-2, 9):
            for mode, fn in functions.items():
                t = perf_counter()
                for b in batches:
                    fn(b)
                elapsed = perf_counter() - t
                if k >= 0:
                    rows.append(
                        [
                            mode,
                            size,
                            k + 1,
                            len(q),
                            elapsed,
                            1e6 * elapsed / len(q),
                            platform.system(),
                            platform.machine(),
                            platform.python_version(),
                            np.__version__,
                        ]
                    )
    save(
        "timing.csv",
        [
            "mode",
            "batch",
            "run",
            "n",
            "seconds",
            "microseconds_per_image",
            "os",
            "arch",
            "python",
            "numpy",
        ],
        rows,
    )
    for mode in functions:
        print(
            mode,
            [
                round(float(np.median([r[5] for r in rows if r[0] == mode and r[1] == s])), 3)
                for s in (1, 128)
            ],
        )


if __name__ == "__main__":
    main()
