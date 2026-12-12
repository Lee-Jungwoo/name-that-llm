"""v21-H33 R2-02: delexicalised token stream (cell 35 `sequence` rules) + interpolated Modified Kneser-Ney 4-gram LM per class.
Pure numpy. Keys: n-gram of ids < RADIX packed as int64 (oldest token = highest digit)."""
import re, unicodedata
from collections import Counter
import numpy as np

TOKEN = re.compile(r"\r?\n(?:[ \t]*\r?\n)*|[^\W\d_]+|\d+|[^\w\s]", re.UNICODE)   # cell 35
RADIX, ORDER = 1024, 4
SHAPES = [f'WORD_{s}_{k}' for s in ('lower', 'title', 'upper', 'mixed') for k in (2, 4, 7, 10, 20)]
SPECIAL = ['<BOS>', 'PARAGRAPH', 'NEWLINE', 'SYMBOL'] + [f'NUMBER_{k}' for k in range(1, 6)] + SHAPES


def raw_tokens(text):
    return TOKEN.findall(unicodedata.normalize('NFKC', str(text)))


def build_vocab(texts, n_words=600, n_sym=120):
    dw, ds = Counter(), Counter()
    for t in texts:
        toks = set(raw_tokens(t))
        dw.update(x.lower() for x in toks if x.isalpha()); ds.update(x for x in toks if not x.isalnum() and '\n' not in x)
    words = [w for w, _ in dw.most_common(n_words)]; syms = [s for s, _ in ds.most_common(n_sym)]
    itos = SPECIAL + [w for w in words if w not in SPECIAL] + [s for s in syms if s not in SPECIAL]
    assert len(itos) < RADIX
    return itos


def encode(text, stoi):
    out = []
    for tok in raw_tokens(text):
        if '\n' in tok:
            f = 'PARAGRAPH' if tok.count('\n') > 1 else 'NEWLINE'
        elif tok.isdigit():
            f = f'NUMBER_{min(len(tok), 5)}'
        elif tok.isalpha():
            lo = tok.lower()
            if lo in stoi:
                f = lo
            else:
                shape = 'lower' if tok.islower() else 'title' if tok.istitle() else 'upper' if tok.isupper() else 'mixed'
                f = f'WORD_{shape}_{next((k for k in (2, 4, 7, 10) if len(tok) <= k), 20)}'
        else:
            f = tok if tok in stoi else 'SYMBOL'
        out.append(stoi[f])
    return np.asarray(out, dtype=np.int64)


def ngram_keys(seqs):
    """For concatenated sequences (each padded with ORDER-1 BOS=0 on the left): keys[n] for n = 1..ORDER at every real token."""
    pads = [np.r_[np.zeros(ORDER - 1, np.int64), s] for s in seqs if len(s)]
    if not pads:
        return {n: np.zeros(0, np.int64) for n in range(1, ORDER + 1)}
    cat = np.concatenate(pads); real = np.concatenate([np.r_[np.zeros(ORDER - 1, bool), np.ones(len(s), bool)] for s in seqs if len(s)])
    pos = np.flatnonzero(real); keys = {}
    k = cat[pos].copy(); keys[1] = k.copy()
    for d in range(1, ORDER):
        k = cat[pos - d] * (RADIX ** d) + k; keys[d + 1] = k.copy()
    return keys


def _discounts(counts):
    n = [int((counts == i).sum()) for i in (1, 2, 3, 4)]
    if min(n) == 0:
        return np.array([0.5, 1.0, 1.5])
    Y = n[0] / (n[0] + 2 * n[1])
    return np.clip(np.array([1 - 2 * Y * n[1] / n[0], 2 - 3 * Y * n[2] / n[1], 3 - 4 * Y * n[3] / n[2]]), 0.05, None)


def _ctx_stats(keys, counts, D):
    ctx = keys // RADIX
    u, inv = np.unique(ctx, return_inverse=True)
    tot = np.bincount(inv, weights=counts)
    dmass = np.bincount(inv, weights=D[np.minimum(counts, 3).astype(int) - 1])
    return u, tot, dmass


def fit(seqs, V):
    """Returns dict of arrays: for each order n: keys_n, cnt_n (adjusted), D_n, ctx_n, tot_n, gam_n (= dmass/tot)."""
    K = ngram_keys(seqs); M = {'V': np.int64(V)}
    top, ctop = np.unique(K[ORDER], return_counts=True)
    adj = {ORDER: (top, ctop.astype(np.float64))}
    for n in range(ORDER - 1, 0, -1):          # continuation counts: number of distinct left extensions (n+1-gram types)
        u, c = np.unique(np.unique(K[n + 1]) % (RADIX ** n), return_counts=True)
        adj[n] = (u, c.astype(np.float64))
    for n in range(1, ORDER + 1):
        keys, cnt = adj[n]; D = _discounts(cnt.astype(int))
        M[f'k{n}'], M[f'c{n}'], M[f'D{n}'] = keys, cnt, D
        if n > 1:
            u, tot, dm = _ctx_stats(keys, cnt, D); M[f'x{n}'], M[f't{n}'], M[f'g{n}'] = u, tot, dm
        else:
            M['t1'] = np.float64(cnt.sum()); M['g1'] = np.float64((D[np.minimum(cnt, 3).astype(int) - 1]).sum())
    return M


def _lookup(key, keys, vals, default=0.0):
    if len(keys) == 0:
        return np.full(len(key), default)
    p = np.minimum(np.searchsorted(keys, key), len(keys) - 1)
    return np.where(keys[p] == key, vals[p], default)


def logprob(M, keys):
    """keys: dict n -> int64 keys for each scored token. Returns natural log p per token (interpolated MKN)."""
    V = float(M['V'])
    c = _lookup(keys[1], M['k1'], M['c1']); D = M['D1']
    disc = np.where(c > 0, D[np.minimum(np.maximum(c, 1), 3).astype(int) - 1], 0.0)
    p = np.maximum(c - disc, 0) / M['t1'] + (M['g1'] / M['t1']) / V
    for n in range(2, ORDER + 1):
        k = keys[n]; h = k // RADIX
        tot = _lookup(h, M[f'x{n}'], M[f't{n}']); gm = _lookup(h, M[f'x{n}'], M[f'g{n}'])
        c = _lookup(k, M[f'k{n}'], M[f'c{n}']); D = M[f'D{n}']
        disc = np.where(c > 0, D[np.minimum(np.maximum(c, 1), 3).astype(int) - 1], 0.0)
        has = tot > 0; safe = np.where(has, tot, 1.0)
        p = np.where(has, np.maximum(c - disc, 0) / safe + gm / safe * p, p)
    return np.log(p)


def score_texts(models, seqs):
    """models: list of fitted M; seqs: list of id arrays. Returns (n_texts x n_models) mean log p per token, token counts, sums."""
    lens = np.array([len(s) for s in seqs]); keys = ngram_keys(seqs)
    owner = np.repeat(np.arange(len(seqs)), lens)
    S = np.zeros((len(seqs), len(models)))
    for j, M in enumerate(models):
        S[:, j] = np.bincount(owner, weights=logprob(M, keys), minlength=len(seqs))
    mean = S / np.maximum(lens, 1)[:, None]
    return mean, lens, S


def selftest():
    """Normalisation check: sum_w p(w|h) = 1 for random contexts on a toy corpus."""
    rs = np.random.RandomState(0); V = 12
    seqs = [rs.randint(1, V, size=rs.randint(5, 40)) for _ in range(300)]
    M = fit(seqs, V)
    worst = 0.0
    for _ in range(50):
        h = rs.randint(0, V, size=ORDER - 1)
        ws = np.arange(V)  # id 0 (BOS) is never predicted in real data but is in the support of the uniform base
        ks = {}
        for n in range(1, ORDER + 1):
            ctx = h[len(h) - (n - 1):] if n > 1 else np.zeros(0, np.int64)
            base = 0
            for t in ctx: base = base * RADIX + int(t)
            ks[n] = base * RADIX + ws
        worst = max(worst, abs(np.exp(logprob(M, ks)).sum() - 1))
    return worst


if __name__ == '__main__':
    print('MKN normalisation max |sum p - 1| =', selftest())
