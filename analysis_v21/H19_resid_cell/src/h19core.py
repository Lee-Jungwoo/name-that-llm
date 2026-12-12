"""ours (v21-H19, design 1eabc0a): within-family head step on the final probabilities (v21-H17 K1).

Shipped in the private dataset ntl-v21-h19-resid-ds next to h19_iof.py (analysis_intra_org/features.py copy) and h10tok.py
(analysis_v12/H10_tok_eff/h10tok.py copy). numpy / pandas / scikit-learn (CountVectorizer analyzers only) / tokenizers / tiktoken.

    python h19core.py bg <test_csv> <ds_dir> <out_npz>     # test features + adisak head probabilities (background, 1 thread)

Decision (decide): rows whose current label is in family F change only inside F:
    argmax_{c in F} log P[c] + W * (log p_rt[c] + log p_adk[c])      (no adisak head for gemini)
rows in `protect` never change; a family whose changed share among its rows exceeds MAXCH is left as it is.
"""
import json
import os
import re
import sys
import time

import numpy as np

W, MAXCH = 0.25, 0.25
FAMS = ("gpt", "claude", "gemini", "glm")
ADK_FAMS = ("gpt", "claude", "glm")


def fam_of(label):
    for f in FAMS:
        if label.startswith(f):
            return f
    return None


# ---------------- features ----------------
def extra_feats(t):
    words = t.split(); nw = max(len(words), 1); nc = max(len(t), 1)
    sents = [s for s in re.split(r'(?<=[.!?])\s+', t.strip()) if s]
    sl = np.array([len(s.split()) for s in sents]) if sents else np.array([nw])
    paras = [p for p in re.split(r'\n\s*\n', t) if p.strip()]
    per = lambda n: 100.0 * n / nw
    return [
        per(len(re.findall(r'\*\*[^*]+\*\*', t))), per(len(re.findall(r'(?<!\*)\*[^*\s][^*]*\*(?!\*)', t))),
        per(len(re.findall(r'(?m)^\s*#{1,6}\s', t))), per(len(re.findall(r'(?m)^\s*[-*•]\s', t))), per(len(re.findall(r'(?m)^\s*\d+[.)]\s', t))),
        per(t.count('`')), per(t.count('…')), per(t.count('...')), 1000.0 * sum(ord(c) > 127 for c in t) / nc,
        per(len(re.findall(r'\d', t))), per(len(re.findall(r'\d{1,3}(?:,\d{3})+', t))), per(len(re.findall(r'\d+(?:\.\d+)?\s?%', t))),
        per(t.count('!')), per(t.count('—') - t.count(' — ')),
        float(np.percentile(sl, 10)), float(np.percentile(sl, 50)), float(np.percentile(sl, 90)), float(sl.max()),
        float(len(paras)), float(t.count('\n')), float(len(re.findall(r'[A-Z]{2,}', t))) / nw,
    ]


def sty_feats(texts, iof):
    base = np.array([[iof.feats(t)[k] for k in iof.FEATURES] for t in texts], dtype=np.float64)
    ex = np.array([extra_feats(t) for t in texts], dtype=np.float64)
    X = np.c_[base, ex]
    X[~np.isfinite(X)] = 0.0
    return X


def rel(X, groups):
    Z = np.zeros_like(X)
    groups = np.asarray(groups)
    for g in np.unique(groups):
        m = groups == g
        mu = X[m].mean(0); sd = X[m].std(0) + 1e-6
        Z[m] = (X[m] - mu) / sd
    return Z


# ---------------- heads (plain arrays, no pickles) ----------------
def _expit(d):
    return 1.0 / (1.0 + np.exp(-d))


def tfidf(texts, vocab, idf, analyzer, ngram, lowercase):
    """sublinear tf * idf, l2 rows: same as TfidfVectorizer(sublinear_tf=True, norm='l2') with a fixed vocabulary and idf."""
    from sklearn.feature_extraction.text import CountVectorizer
    cv = CountVectorizer(analyzer=analyzer, ngram_range=tuple(ngram), lowercase=lowercase, vocabulary={t: i for i, t in enumerate(vocab)},
                         dtype=np.float64)
    X = cv.transform(texts).tocsr().astype(np.float64)
    X.data = np.log(X.data) + 1.0
    X = X.multiply(np.asarray(idf, dtype=np.float64)[None, :]).tocsr()
    n = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel()); n[n == 0] = 1.0
    return X.multiply(1.0 / n[:, None]).tocsr()


def adk_proba(texts, P):
    """P: dict with vocab_c, idf_c, vocab_w, idf_w, coef (k x d), intercept (k). SGD log-loss OvR probabilities."""
    from scipy.sparse import hstack
    Xc = tfidf(texts, P['vocab_c'], P['idf_c'], 'char_wb', (3, 5), True)
    Xw = tfidf(texts, P['vocab_w'], P['idf_w'], 'word', (1, 2), False)
    X = hstack([Xc, Xw]).tocsr()
    d = np.asarray(X @ np.asarray(P['coef'], dtype=np.float64).T) + np.asarray(P['intercept'], dtype=np.float64)[None, :]
    p = _expit(d)
    if p.shape[1] == 1:
        return np.c_[1.0 - p[:, 0], p[:, 0]]
    return p / p.sum(1, keepdims=True)


def lr_proba(X, P):
    Z = (X - P['mean']) / P['scale']
    d = Z @ np.asarray(P['coef']).T + np.asarray(P['intercept'])[None, :]
    if d.shape[1] == 1:
        p1 = _expit(d[:, 0]); return np.c_[1.0 - p1, p1]
    d = d - d.max(1, keepdims=True); e = np.exp(d)
    return e / e.sum(1, keepdims=True)


def load_heads(ds):
    z = np.load(os.path.join(ds, 'h19_heads.npz'), allow_pickle=False)
    meta = json.loads(open(os.path.join(ds, 'h19_heads.json')).read())
    adk, rt = {}, {}
    for f in ADK_FAMS:
        adk[f] = {k: z[f'adk_{f}_{k}'] for k in ('vocab_c', 'idf_c', 'vocab_w', 'idf_w', 'coef', 'intercept')}
    for f in FAMS:
        rt[f] = {k: z[f'rt_{f}_{k}'] for k in ('mean', 'scale', 'coef', 'intercept')}
    return adk, rt, meta


def decide(logP, labels, cur, S, T, groups, adk_p, rt, meta, protect=None, w=W, maxch=MAXCH):
    """logP (n x 18, columns = labels), cur: current label strings (n), S (n x 48), T (n x 42), groups (n),
    adk_p: fam -> (n x k) adisak probabilities (classes meta['classes'][fam]). Returns new label strings and info."""
    labels = list(labels); cur = np.asarray(cur).astype(object).copy(); new = cur.copy()
    X = np.c_[S, rel(S, groups), T]
    protect = np.zeros(len(cur), bool) if protect is None else np.asarray(protect, bool)
    info = {}
    for f in FAMS:
        cls = meta['classes'][f]; cols = [labels.index(c) for c in cls]
        rows = np.flatnonzero(np.array([fam_of(c) == f for c in cur]) & ~protect)
        if len(rows) == 0:
            info[f] = dict(rows=0, changed=0, applied=False); continue
        s = logP[rows][:, cols] + w * np.log(lr_proba(X[rows], rt[f]) + 1e-9)
        if f in adk_p:
            s = s + w * np.log(adk_p[f][rows] + 1e-9)
        cand = np.asarray(cls, dtype=object)[s.argmax(1)]
        ch = int((cand != cur[rows]).sum()); share = ch / len(rows)
        ok = share <= maxch
        if ok:
            new[rows] = cand
        info[f] = dict(rows=int(len(rows)), changed=ch, share=round(share, 4), applied=bool(ok))
    return new, info


# ---------------- background test features ----------------
def import_tiktoken(ds):
    try:
        import tiktoken  # noqa: F401
        return 'image'
    except ImportError:
        pass
    import glob, subprocess
    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    whl = sorted(glob.glob(os.path.join(ds, f'*{tag}*.whl')))   # flat dataset layout
    lib = '/kaggle/temp/h19_pylib' if os.path.isdir('/kaggle') else os.path.join(os.getcwd(), 'h19_pylib')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', '--target', lib] + whl, check=True)
    sys.path.insert(0, lib)
    import tiktoken  # noqa: F401
    return 'wheel ' + ','.join(os.path.basename(w) for w in whl)


def features_for(texts, ds, log=print):
    sys.path.insert(0, ds)
    import h19_iof, h10tok  # noqa: E401
    t0 = time.time(); S = sty_feats(texts, h19_iof); ts = time.time() - t0
    src = import_tiktoken(ds)
    tokdir = os.path.join('/kaggle/temp' if os.path.isdir('/kaggle') else os.getcwd(), 'h19_tok')   # flat files tok_<key>_<file>
    for k, fn in h10tok.FILES.items():
        os.makedirs(os.path.join(tokdir, k), exist_ok=True)
        dst = os.path.join(tokdir, k, fn)
        if not os.path.lexists(dst):
            os.symlink(os.path.join(ds, f'tok_{k}_{fn}'), dst)
    toks = h10tok.load_tokenizers(tokdir)
    t1 = time.time(); T = h10tok.tok_feats(texts, toks)[0]; tt = time.time() - t1
    adk, _, _ = load_heads(ds)
    t2 = time.time(); A = {f: adk_proba(texts, adk[f]) for f in ADK_FAMS}; ta = time.time() - t2
    log(f'H19 features: n {len(texts)} sty {ts:.1f}s tok {tt:.1f}s adk {ta:.1f}s tiktoken from {src}')
    return S, T, A, dict(sty_s=ts, tok_s=tt, adk_s=ta, tiktoken=src)


def bg_main(test_csv, ds, out_npz):
    import pandas as pd
    t0 = time.time()
    df = pd.read_csv(test_csv, dtype={'id': str})
    texts = df.text.fillna('').astype(str).tolist()
    S, T, A, tm = features_for(texts, ds)
    tmp = out_npz + '.tmp.npz'
    np.savez(tmp, ids=np.asarray(df.id.astype(str).tolist(), dtype=str), S=S, T=T, **{f'adk_{f}': A[f] for f in ADK_FAMS},
             timing=json.dumps(dict(tm, total_s=time.time() - t0)))
    os.replace(tmp, out_npz)
    print('H19 bg done', out_npz, round(time.time() - t0, 1), 's', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'bg':
        bg_main(sys.argv[2], sys.argv[3], sys.argv[4])
