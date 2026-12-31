"""NHWC convolutional network, analytic gradients and Adam."""

import numpy as np

from .paths import checkpoint


def patches(x):
    view = np.lib.stride_tricks.sliding_window_view(x, (3, 3), axis=(1, 2))
    return view.transpose(0, 1, 2, 4, 5, 3).reshape(-1, 9 * x.shape[-1]).copy()


class CNN:
    def __init__(self, seed, dtype=np.float32):
        rng = np.random.default_rng(seed)
        self.params = []
        for n, m in [(18, 8), (72, 16), (256, 64), (64, 10)]:
            self.params.extend(
                [
                    (rng.standard_normal((n, m)) * np.sqrt(2 / n)).astype(dtype),
                    np.zeros(m, dtype=dtype),
                ]
            )
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.step = 0

    def forward(self, x):
        w, b, u, c, v, d, a, e = self.params
        p = patches(x)
        h = np.maximum(p @ w + b, 0)
        q = patches(h.reshape(-1, 6, 6, 8))
        k = np.maximum(q @ u + c, 0).reshape(-1, 256)
        z = np.maximum(k @ v + d, 0)
        self.cache = p, h, q, k, z
        return z @ a + e

    def loss_grad(self, x, y):
        logits = self.forward(x)
        p, h, q, k, z = self.cache
        _, _, u, _, v, _, a, _ = self.params
        g = np.exp(logits - logits.max(1, keepdims=True))
        g /= g.sum(1, keepdims=True)
        ix = (np.arange(len(y)), y)
        loss = -np.log(g[ix]).mean()
        g[ix] -= 1
        g /= len(y)
        gz = (g @ a.T) * (z > 0)
        gk = ((gz @ v.T) * (k > 0)).reshape(-1, 16)
        gq = (gk @ u.T).reshape(-1, 4, 4, 3, 3, 8)
        gh = np.zeros_like(h).reshape(-1, 6, 6, 8)
        for i in range(3):
            for j in range(3):
                gh[:, i : i + 4, j : j + 4] += gq[:, :, :, i, j]
        gh = gh.reshape(-1, 8) * (h > 0)
        return loss, [
            p.T @ gh,
            gh.sum(0),
            q.T @ gk,
            gk.sum(0),
            k.T @ gz,
            gz.sum(0),
            z.T @ g,
            g.sum(0),
        ]

    def train_batch(self, x, y, lr):
        loss, grads = self.loss_grad(x, y)
        self.step += 1
        rate = lr * np.sqrt(1 - 0.999**self.step) / (1 - 0.9**self.step)
        for p, m, v, g in zip(self.params, self.m, self.v, grads):
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            p -= rate * m / (np.sqrt(v) + 1e-8)
        return loss

    @classmethod
    def load(cls, path):
        model = cls(0)
        with checkpoint(path) as source, np.load(source, allow_pickle=False) as state:
            for i, p in enumerate(model.params):
                p[:] = state[f"arr_{i}"]
        return model


def check():
    net = CNN(7, np.float64)
    rng = np.random.default_rng(21)
    x = rng.normal(size=(4, 8, 8, 2))
    y = np.arange(4)
    _, grads = net.loss_grad(x, y)
    errors = []
    for p, g in zip(net.params, grads):
        for _ in range(4):
            direction = rng.normal(size=p.shape)
            direction /= np.linalg.norm(direction)
            old = p.copy()
            p[:] = old + 1e-6 * direction
            hi = net.loss_grad(x, y)[0]
            p[:] = old - 1e-6 * direction
            lo = net.loss_grad(x, y)[0]
            p[:] = old
            errors.append(abs((hi - lo) / 2e-6 - (g * direction).sum()))
    print("32 directional derivatives, max absolute error:", max(errors))
    assert max(errors) < 1e-6


if __name__ == "__main__":
    check()
