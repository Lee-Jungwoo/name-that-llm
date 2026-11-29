GAMMA_FNS = {
    "const": lambda n: 0.5,                          # v10 (CFG center_strength 0.5와 같음)
    "G1": lambda n: 0.5 * (n - 1) / n,               # 리포트 §6.1·§8-5
    "G2": lambda n: 0.5 + 0.5 * (n - 2) / 16,        # n = 2에서 0.5, n = 18에서 1.0
}


def center_by_cluster_gamma(lp, clusters, gamma_fn, min_size=2, max_size=18):
    out = lp.copy()
    for c in np.unique(clusters):
        idx = np.where(clusters == c)[0]
        n = len(idx)
        if min_size <= n <= max_size:
            out[idx] = lp[idx] - gamma_fn(n) * lp[idx].mean(0)
    return out
