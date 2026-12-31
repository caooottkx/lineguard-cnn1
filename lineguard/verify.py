"""检查数据、模型、训练与评价的对应关系。无需重新训练。"""

import csv
from hashlib import sha256

import numpy as np

from .ablations import NEW, classify, ground_truth, local_average, perturb, transform
from .classical import METHODS, masks, nearest
from .compare import read_all
from .innovation import detect
from .run import CNN, MODELS, MODES, OUT, ROOT, SEEDS, augment, cases, load, prepare
from .stress import CHECK, stress_cases


def main():
    if not __debug__:
        raise RuntimeError("Run verification without -O or PYTHONOPTIMIZE.")
    hashes = {
        "tra": "e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd",
        "tes": "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8",
    }
    for name, h in hashes.items():
        assert sha256((ROOT / "data" / ("optdigits." + name)).read_bytes()).hexdigest() == h
    tx, ty = load("tra")
    x, y = load("tes")
    assert (len(ty), len(y)) == (3823, 1797)
    # 人工构造线性渐变和交替线。单独开启极差检测时应漏掉渐变。
    a = np.tile(np.array([4, 11] * 4), (1, 8, 1))
    a[:, ::2] = 15 - a[:, ::2]
    a[:, 3:5] = np.arange(4, 12)
    assert np.array_equal(detect(a)[0], ground_truth("H", 3))
    assert not detect(a, affine=False).any()
    assert np.array_equal(detect(a.transpose(0, 2, 1)), detect(a).transpose(0, 2, 1))
    r = np.random.default_rng(11)
    g = r.random((8, 8, 8)).astype(np.float32)
    m = r.random(g.shape) < 0.2
    m[0] = True
    local = local_average(g, m)
    for b, i, j in np.ndindex(g.shape):
        sel = (b, slice(max(i - 2, 0), i + 3), slice(max(j - 2, 0), j + 3))
        v = g[sel][~m[sel]]
        assert abs(local[b, i, j] - (v.mean() if len(v) else 0.5)) < 1e-5
    for mode in NEW:
        a = np.random.default_rng(123)
        b = np.random.default_rng(123)
        q0, m0 = augment(tx, a, return_mask=True)
        q1, m1 = perturb(tx, b, r, mode)
        assert np.array_equal(m0.sum((1, 2)), m1.sum((1, 2)))
        if mode not in ("square_aug", "pixel_aug"):
            assert np.array_equal(q0, q1) and np.array_equal(m0, m1)
        assert a.random() == b.random()
    pred, specs, truth = read_all()
    tests = list(cases(x))
    assert len(tests) == 85 and np.array_equal(specs, np.array([t[:3] for t in tests]))
    assert set(pred) == {*MODES, *NEW, *METHODS, "no_affine"}
    for file, configs in [("loss", MODES), ("extra_loss", NEW)]:
        with (OUT / f"{file}.csv").open() as f:
            records = list(csv.DictReader(f))
        assert len(records) == len(configs) * 5 * 30
        assert all(np.isfinite(float(r["cross_entropy"])) for r in records)
        assert len({(r["seed"], r["mode"], r["epoch"]) for r in records}) == len(records)
    _, axis, s, q = tests[59]
    assert (axis, s) == ("H", 2)
    for mode in (*MODES, *NEW, "no_affine"):
        z = (
            transform(q, mode, ground_truth(axis, s) if mode == "oracle" else None)
            if mode in NEW
            else prepare(q, mode)
        )
        assert z.shape == (1797, 8, 8, 2) and np.isfinite(z).all()
        for j, seed in enumerate(SEEDS):
            key = mode if mode != "no_affine" else "full"
            net = CNN.load(MODELS / f"{key}_{seed}.npz")
            assert sum(p.size for p in net.params) == 18418
            assert np.array_equal(classify(net, z), pred[mode][j, 59]), (mode, seed)
    for mode, mask in zip(METHODS, masks(q)):
        assert np.array_equal(nearest(q, mask, tx, ty), pred[mode][0, 59])
    with (OUT / "comparison.csv").open() as f:
        table = list(csv.DictReader(f))
    assert len(table) == len(pred)
    for row in table:
        ok = pred[row["model"]] == truth
        assert abs(ok[:, 1:].mean() * 100 - float(row["damaged"])) < 1e-7
        assert abs(ok[:, 0].mean() * 100 - float(row["clean"])) < 1e-7
    stress = np.load(OUT / "stress.npz")
    assert list(stress["modes"]) == list(CHECK)
    assert np.array_equal(stress["labels"], y)
    assert np.array_equal(stress["specs"], np.array([t[:4] for t in stress_cases(x)]))
    assert stress["pred"].shape == (5, 8, 221, len(y))
    assert (stress["pred"] <= 9).all()
    print(
        "PASS: data, detector, local fill, matched augmentation, 105 weights, "
        "26 evaluation rows and 221 stress conditions."
    )


if __name__ == "__main__":
    main()
