"""v21-H19: private dataset folder out/v21/H19/ds (design 1eabc0a 2장).

    OMP_NUM_THREADS=2 PYTHONPATH=<pylib with tokenizers 0.22.1 + tiktoken 0.14.0> nice -n 10 .venv/bin/python analysis_v21/H19_resid_cell/build_assets.py <wheels_dir>

- adisak heads (gpt, claude, glm): exactly v21-H17 measure_h17.adk_heads (TfidfVectorizer char_wb 3-5 + word 1-2, 200k each, SGD log-loss
  alpha 2e-6 balanced 15 epochs, random_state 0), exported as vocab / idf / coef / intercept arrays.
- train heads (4 families): X = sty 48 + rel(sty, random 3-row sub-groups of each prompt, RandomState(3)) + tok 42, StandardScaler + LR,
  C by prompt-group 5-fold logloss (judge_h20.fit_head grid), fitted on every train row of the family.
- reference features of the 2,699 train texts (for the FAST_COMMIT selftest).
"""
import hashlib, json, shutil, sys, time
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / 'src')); sys.path.insert(0, str(ROOT / 'tools/eval'))
import h19core as C  # noqa: E402
from ntl_eval import LABELS  # noqa: E402
from sklearn.linear_model import LogisticRegression, SGDClassifier  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402

DS = ROOT / 'out/v21/H19/ds'; SLUG = 'blkbeansoymilk/ntl-v21-h19-resid-ds'
ADISAK = ROOT / 'out/v20/H18/ds/rows_h18_adisak.parquet'
CGRID = (0.01, 0.03, 0.1, 0.3, 1.0)
FAMCLS = {f: [l for l in LABELS if C.fam_of(l) == f] for f in C.FAMS}
T0 = time.time()


def log(*a):
    print(f'[{time.time() - T0:7.1f}s]', *a, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def m3_groups(pid, m=3):
    rs = np.random.RandomState(m); g = np.empty(len(pid), dtype=object)
    for p in np.unique(pid):
        rows = rs.permutation(np.flatnonzero(pid == p))
        for s in range(0, len(rows), m): g[rows[s:s + m]] = f'{p}_{s}'
    return g.astype(str)


def fit_rt(X, yy, groups):
    """judge_h20.fit_head, returning the arrays."""
    best = None
    for Cc in CGRID:
        ll, n = 0.0, 0
        gk = GroupKFold(min(5, len(np.unique(groups))))
        for a, b in gk.split(X, yy, groups):
            if len(np.unique(yy[a])) < len(np.unique(yy)): continue
            sc = StandardScaler().fit(X[a]); m = LogisticRegression(C=Cc, max_iter=5000).fit(sc.transform(X[a]), yy[a])
            p = np.clip(m.predict_proba(sc.transform(X[b])), 1e-9, 1); idx = np.searchsorted(m.classes_, yy[b])
            ll += -np.log(p[np.arange(len(b)), idx]).sum(); n += len(b)
        if best is None or ll < best[0]: best = (ll, Cc)
    sc = StandardScaler().fit(X); m = LogisticRegression(C=best[1], max_iter=5000).fit(sc.transform(X), yy)
    assert list(m.classes_) == list(range(len(m.classes_)))
    return dict(mean=sc.mean_, scale=sc.scale_, coef=m.coef_, intercept=m.intercept_), best[1], (sc, m)


def fit_adk(fam, ad):
    names = FAMCLS[fam]; d = ad[ad.model.isin(names)]
    yy = d.model.map({n: i for i, n in enumerate(names)}).values
    vc = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True, max_features=200000, min_df=3, dtype=np.float32)
    vw = TfidfVectorizer(analyzer='word', ngram_range=(1, 2), sublinear_tf=True, max_features=200000, min_df=2, lowercase=False, dtype=np.float32)
    from scipy.sparse import hstack
    Xa = hstack([vc.fit_transform(d.text.values), vw.fit_transform(d.text.values)]).tocsr()
    clf = SGDClassifier(loss='log_loss', alpha=2e-6, class_weight='balanced', max_iter=15, tol=None, random_state=0).fit(Xa, yy)
    voc = lambda v: np.array(sorted(v.vocabulary_, key=v.vocabulary_.get))
    P = dict(vocab_c=voc(vc), idf_c=vc.idf_.astype(np.float64), vocab_w=voc(vw), idf_w=vw.idf_.astype(np.float64),
             coef=clf.coef_.astype(np.float64), intercept=clf.intercept_.astype(np.float64))
    log(f'adk {fam} rows {len(d)} counts {np.bincount(yy).tolist()} d {Xa.shape[1]}')
    return P, (vc, vw, clf), len(d)


def main(wheels):
    DS.mkdir(parents=True, exist_ok=True)
    for sub in ('tokenizers', 'wheels', '__pycache__'):
        shutil.rmtree(DS / sub, ignore_errors=True)
    for k, fn in {'glm': 'tokenizer.json', 'qwen': 'tokenizer.json', 'gemma': 'tokenizer.json', 'kimi': 'tiktoken.model',
                  'o200k': 'o200k_base.tiktoken', 'cl100k': 'cl100k_base.tiktoken'}.items():
        shutil.copy2(ROOT / 'out/v12/H10/tokenizers' / k / fn, DS / f'tok_{k}_{fn}')   # flat: the Kaggle CLI uploads files only
    for w in Path(wheels).glob('*.whl'):
        shutil.copy2(w, DS / w.name)
    shutil.copy2(HERE / 'src/h19core.py', DS / 'h19core.py')
    shutil.copy2(ROOT / 'analysis_intra_org/features.py', DS / 'h19_iof.py')
    shutil.copy2(ROOT / 'analysis_v12/H10_tok_eff/h10tok.py', DS / 'h10tok.py')

    tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv'); texts = tr.text.fillna('').astype(str).tolist(); pid = tr.prompt_id.values
    # reference train features through the shipped code path
    sys.path.insert(0, str(DS)); import h19_iof, h10tok  # noqa: E401
    S = C.sty_feats(texts, h19_iof); log('sty', S.shape)
    T = h10tok.tok_feats(texts, h10tok.load_tokenizers(str(ROOT / 'out/v12/H10/tokenizers')))[0]   # same sha-checked files as the flat copies; log('tok', T.shape)
    S17 = np.load(ROOT / 'out/v21/H17/sty_feats.npz')['S']; T12 = np.load(ROOT / 'out/v12/H10/tok_feats.npz', allow_pickle=True)['X']
    dS, dT = float(np.abs(S - S17).max()), float(np.abs(T - T12).max())
    log(f'match H17 sty max|d| {dS:.3g}, v12 tok max|d| {dT:.3g}')

    ad = pd.read_parquet(ADISAK, columns=['text', 'model'])
    arrays, meta = {}, dict(classes=FAMCLS, W=C.W, MAXCH=C.MAXCH, adisak=dict(path=str(ADISAK.relative_to(ROOT)), sha256=sha(ADISAK)),
                            ref_match=dict(sty_vs_h17=dS, tok_vs_v12=dT), C={}, adk_rows={})
    ref = dict(ids=np.asarray(tr.id.astype(str).tolist(), dtype=str), S=S, T=T)
    for f in C.ADK_FAMS:
        P, (vc, vw, clf), n = fit_adk(f, ad); meta['adk_rows'][f] = n
        for k, v in P.items(): arrays[f'adk_{f}_{k}'] = v
        ref[f'adk_{f}'] = C.adk_proba(texts, P)
        from scipy.sparse import hstack
        sk = clf.predict_proba(hstack([vc.transform(texts), vw.transform(texts)]).tocsr())
        meta.setdefault('manual_vs_sklearn_adk', {})[f] = float(np.abs(ref[f'adk_{f}'] - sk).max()); log(f, 'manual vs sklearn adk', meta['manual_vs_sklearn_adk'][f])
    X = np.c_[S, C.rel(S, m3_groups(pid)), T]; y = tr.model.values
    for f in C.FAMS:
        m = np.isin(y, FAMCLS[f]); yy = np.array([FAMCLS[f].index(v) for v in y[m]])
        P, Cc, (sc, lr) = fit_rt(X[m], yy, pid[m]); meta['C'][f] = Cc
        for k, v in P.items(): arrays[f'rt_{f}_{k}'] = v
        meta.setdefault('manual_vs_sklearn_rt', {})[f] = float(np.abs(C.lr_proba(X[m], P) - lr.predict_proba(sc.transform(X[m]))).max())
        log(f, 'rt C', Cc, 'manual vs sklearn', meta['manual_vs_sklearn_rt'][f])
    np.savez_compressed(DS / 'h19_heads.npz', **arrays)
    np.savez_compressed(DS / 'h19_ref.npz', **ref)
    meta['files'] = {p.name: sha(p) for p in sorted(DS.iterdir()) if p.is_file() and p.name != 'h19_heads.json'}
    (DS / 'h19_heads.json').write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    (DS / 'dataset-metadata.json').write_text(json.dumps({'title': SLUG.split('/')[1], 'id': SLUG, 'licenses': [{'name': 'CC-BY-4.0'}]}, indent=1) + '\n')
    tot = sum(p.stat().st_size for p in DS.rglob('*') if p.is_file())
    log('ds ready', sorted(p.name for p in DS.iterdir()), round(tot / 1e6, 1), 'MB')
    print(json.dumps({k: meta[k] for k in ('ref_match', 'C', 'adk_rows', 'manual_vs_sklearn_adk', 'manual_vs_sklearn_rt')}))


if __name__ == '__main__':
    main(sys.argv[1])
