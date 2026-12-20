"""Sanity checks for fl_core: run `python test_fl_core.py`."""
import numpy as np

import fl_core as fl


def check_gradients():
    rng = np.random.RandomState(0)
    X, y = rng.randn(40, 6), rng.randint(0, 2, 40)
    w = [v.astype(np.float64) for v in fl.init_weights(6, 0, 8, 5)]
    cw = (0.6, 2.2)

    def loss(w):
        z = fl.predict_logits(w, X)
        ce = np.logaddexp(0, z) - y * z
        return (np.where(y == 1, cw[1], cw[0]) * ce).mean() + fl.L2 / 2 * sum((w[j] ** 2).sum() for j in (0, 2, 4))

    g, worst = fl.gradients(w, X, y, cw, clip=None), 0
    for j, v in enumerate(w):
        for _ in range(10):
            i = tuple(rng.randint(n) for n in v.shape)
            old = v[i]
            v[i] = old + 1e-6; up = loss(w)
            v[i] = old - 1e-6; down = loss(w)
            v[i] = old
            worst = max(worst, abs((up - down) / 2e-6 - g[j][i]))
    assert worst < 1e-6, worst
    print("gradients match finite differences, max error", worst)


def check_partition_and_methods():
    rng = np.random.RandomState(1)
    X, y = rng.randn(300, 6).astype(np.float32), rng.randint(0, 2, 300)
    clients = fl.dirichlet_partition(y, 0.1, 0)
    assert sorted(np.concatenate(clients)) == list(range(300))
    kw = dict(rounds=5, batch_size=16)
    a = fl.train_federated(X, y, clients, 0, "fedavg", **kw)
    p = fl.train_federated(X, y, clients, 0, "fedprox", mu=0.0, **kw)
    assert all(np.array_equal(u, v) for u, v in zip(a, p))
    one = [np.arange(300)]  # with a single client, SCAFFOLD must reduce to FedAvg
    a = fl.train_federated(X, y, one, 0, "fedavg", **kw)
    s = fl.train_federated(X, y, one, 0, "scaffold", **kw)
    assert all(np.allclose(u, v, atol=1e-5) for u, v in zip(a, s))
    print("partition is complete; FedProx(mu=0) = FedAvg; 1-client SCAFFOLD = FedAvg")


if __name__ == "__main__":
    check_gradients()
    check_partition_and_methods()
