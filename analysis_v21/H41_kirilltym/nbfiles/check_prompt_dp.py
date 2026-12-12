"""Run locally with python check_prompt_dp.py. No model weights or GPU required."""

from itertools import permutations
from math import comb
from statistics import median
from time import perf_counter

import numpy as np

from prompt_dp import distinct_marginals, gaussian_log_marginals


def brute_force(u, m, lam, temperature):
    """Tiny independent check, written directly from the residual formula."""
    n, classes = len(u), len(m)
    paths = np.asarray(list(permutations(range(classes), n)))
    residual = u[None, :, :] - m[paths]
    shared = residual.sum(axis=1)
    logp = (-(residual**2).sum(axis=(1, 2)) + (shared**2 @ (lam / (1 + n * lam)))) / (
        2 * temperature
    )
    weights = np.exp(logp - logp.max())
    weights /= weights.sum()
    return np.array([np.bincount(col, weights=weights, minlength=classes) for col in paths.T])


if __name__ == "__main__":
    independent = np.array([[0.6, 0.3, 0.1], [0.8, 0.1, 0.1]])
    print("Two answers, three possible authors")
    print(distinct_marginals(np.log(independent)).round(4))
    rng = np.random.default_rng(1969)
    for n in (2, 3, 4, 5):
        u, m = rng.normal(size=(n, 12)), rng.normal(size=(7, 12))
        lam = np.exp(rng.normal(size=12))
        p = np.exp(gaussian_log_marginals(u, m, lam, 3))
        np.testing.assert_allclose(p, brute_force(u, m, lam, 3), atol=1e-11, rtol=0)
    for n in (3, 5, 6, 8, 12, 18):
        u = rng.normal(size=(n, 128))
        m = 0.45 * rng.normal(size=(18, 128))
        lam = np.exp(rng.normal(size=128) - 1.5)
        times = []
        for _ in range(12):
            start = perf_counter()
            p = np.exp(gaussian_log_marginals(u, m, lam, 3))
            times.append(1000 * (perf_counter() - start))
        np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-11, rtol=0)
        assert p.sum(axis=0).max() <= 1 + 1e-11
        if n == 18:
            np.testing.assert_allclose(p.sum(axis=0), 1, atol=1e-11, rtol=0)
        states = sum(comb(18, k) for k in range(n + 1))
        print(f"{n:2d} rows  {states:7,d} sets  {median(times[1:]):7.2f} ms")