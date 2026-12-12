"""v21-H17 CPU 대리(design.md 867212e). A 근사 OOF 위 무리 안 결정, 특징 묶음 M1 sty · M2 rel · M3 adk · M4 tok.

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python analysis_v21/H17_resid/measure_h17.py <cand ...|all> > logs/measure_<x>.log
"""
import importlib.util, json, re, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm')); sys.path.insert(0, str(ROOT / 'tools/eval'))
from judge_h20 import load_base, fit_head, paired  # noqa: E402
from ntl_eval import LABELS, wba  # noqa: E402

OUT = ROOT / 'out/v21/H17'; OUT.mkdir(parents=True, exist_ok=True)
W, MAXCH = 0.5, 0.25
FAMS = {f: [i for i, l in enumerate(LABELS) if l.startswith(f)] for f in ('gpt', 'claude', 'gemini', 'glm')}
T0 = time.time()


def log(*a):
    print(f'[{time.time() - T0:7.1f}s]', *a, flush=True)


# ---------- M1 특징 ----------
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


def feats_sty(texts):
    spec = importlib.util.spec_from_file_location('iof', ROOT / 'analysis_intra_org/features.py')
    F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)
    base = np.array([[F.feats(t)[k] for k in F.FEATURES] for t in texts], dtype=np.float64)
    ex = np.array([extra_feats(t) for t in texts], dtype=np.float64)
    X = np.c_[base, ex]; X[~np.isfinite(X)] = 0.0
    return X


def rel(X, groups):
    Z = np.zeros_like(X)
    for g in np.unique(groups):
        m = groups == g; mu = X[m].mean(0); sd = X[m].std(0) + 1e-6; Z[m] = (X[m] - mu) / sd
    return Z


# ---------- 결정 ----------
def decide_all(logA, y, fold, pid, X=None, head_fn=None, w=W, shuffle_seed=None):
    """X: train head 특징(교차 맞춤), head_fn(fam, rows)->probs: 외부 head. 반환 18-way 예측, 무리 정보."""
    predA = logA.argmax(1); pred = predA.copy(); info = {}
    for fam, cols in FAMS.items():
        isf = np.isin(y, cols); routed = np.isin(predA, cols); info[fam] = []
        Xf = None
        if X is not None:
            Xf = X.copy()
            if shuffle_seed is not None:   # 무리 안에서 특징 행 뒤섞기(정답 연결 끊음)
                idx = np.flatnonzero(isf); Xf[idx] = X[np.random.RandomState(shuffle_seed).permutation(idx)]
        for k in range(5):
            app = np.flatnonzero((fold == k) & routed)
            if len(app) == 0: continue
            if X is not None:
                m = (fold != k) & isf
                hp, C = fit_head(Xf[m], np.array([cols.index(v) for v in y[m]]), pid[m]); ph = hp(Xf[app])
            else:
                ph, C = head_fn(fam, app), None
            new = np.asarray(cols)[(logA[app][:, cols] + w * np.log(ph + 1e-9)).argmax(1)]
            ch = int((new != predA[app]).sum()); share = ch / len(app); ok = share <= MAXCH
            if ok: pred[app] = new
            info[fam].append(dict(k=k, read=len(app), changed=ch, applied=bool(ok), C=C))
    return pred, info


def fam_breakdown(y, a, b):
    r = {}
    for fam, cols in FAMS.items():
        m = np.isin(y, cols)
        r[fam] = dict(fix=int(((b == y) & (a != y) & m).sum()), brk=int(((b != y) & (a == y) & m).sum()))
    return r


def within_ba(y, pred, cols):
    m = np.isin(y, cols); yy, pp = y[m], pred[m]
    return round(float(np.mean([(pp[yy == c] == c).mean() for c in cols])), 4)


def judge(name, logA, y, fold, pid, **kw):
    predA = logA.argmax(1); rs = np.random.RandomState(0)
    p, info = decide_all(logA, y, fold, pid, **kw)
    r = paired(y, predA, p, pid, rs); r['fam'] = fam_breakdown(y, predA, p); r['info'] = info
    return r, p


def verdict(r, rshuf):
    d, sd2 = r['delta'], r['two_sd']
    ok = d >= sd2 and r['ci95'][0] > 0 and r['fix'] > 1.3 * r['brk'] and (d - rshuf['delta']) >= sd2
    return 'PASS' if ok else ('FAIL' if d <= 0 else '묶음')


# ---------- M3 adisak head ----------
def adk_heads(seed_shuffle=None):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import SGDClassifier
    from scipy.sparse import hstack
    ad = pd.read_parquet(ROOT / 'out/v20/H18/ds/rows_h18_adisak.parquet', columns=['text', 'model'])
    models = {}
    for fam, cols in FAMS.items():
        names = [LABELS[c] for c in cols]; d = ad[ad.model.isin(names)]
        yy = d.model.map({n: i for i, n in enumerate(names)}).values
        if seed_shuffle is not None: yy = np.random.RandomState(seed_shuffle).permutation(yy)
        vc = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True, max_features=200000, min_df=3, dtype=np.float32)
        vw = TfidfVectorizer(analyzer='word', ngram_range=(1, 2), sublinear_tf=True, max_features=200000, min_df=2, lowercase=False, dtype=np.float32)
        Xa = hstack([vc.fit_transform(d.text.values), vw.fit_transform(d.text.values)]).tocsr()
        clf = SGDClassifier(loss='log_loss', alpha=2e-6, class_weight='balanced', max_iter=15, tol=None, random_state=0).fit(Xa, yy)
        models[fam] = (vc, vw, clf)
        log(f'adk {fam} fit rows {len(d)} counts {np.bincount(yy).tolist()} shuffle={seed_shuffle}')
    return models


def main(cands):
    tr, logA, y, fold = load_base(); pid = tr.prompt_id.values; texts = tr.text.fillna('').astype(str).values
    predA = logA.argmax(1)
    base = dict(ba_A=round(wba(y, predA), 4), within_A={f: within_ba(y, predA, c) for f, c in FAMS.items()},
                errors_within={f: int((np.isin(y, c) & np.isin(predA, c) & (predA != y)).sum()) for f, c in FAMS.items()})
    log('base', base)
    # 자기 대조 (a): W = 0 → Δ ≡ 0
    X0 = np.random.RandomState(1).randn(len(y), 5)
    r0, _ = judge('w0', logA, y, fold, pid, X=X0, w=0.0)
    assert r0['delta'] == 0 and r0['fix'] == 0 and r0['brk'] == 0, r0
    log('selfcheck W=0 Δ 0 OK')
    res = dict(base=base)
    feats = {}
    if any(c in cands for c in ('sty', 'rel', 'rt')):
        S = feats_sty(texts); feats['sty'] = S; feats['rel'] = np.c_[S, rel(S, pid)]
        np.savez_compressed(OUT / 'sty_feats.npz', ids=tr.id.astype(str).values, S=S); log('sty feats', S.shape)
    if 'tok' in cands or 'rt' in cands:
        z = np.load(ROOT / 'out/v12/H10/tok_feats.npz', allow_pickle=True)
        assert (z['ids'].astype(str) == tr.id.astype(str).values).all(); feats['tok'] = z['X'].astype(np.float64)
    if 'rt' in cands: feats['rt'] = np.c_[feats['rel'], feats['tok']]
    for c in cands:
        if c == 'adk':
            hm = adk_heads(); hs = adk_heads(seed_shuffle=7)
            def mk(models):
                cache = {}
                def fn(fam, rows):
                    if fam not in cache:
                        vc, vw, clf = models[fam]
                        from scipy.sparse import hstack
                        cache[fam] = clf.predict_proba(hstack([vc.transform(texts), vw.transform(texts)]).tocsr())
                    return cache[fam][rows]
                return fn
            fn, fns = mk(hm), mk(hs)
            r, p = judge(c, logA, y, fold, pid, head_fn=fn); rsh, _ = judge(c + '_shuf', logA, y, fold, pid, head_fn=fns)
            refs = {w: judge(c, logA, y, fold, pid, head_fn=fn, w=w)[0]['delta'] for w in (0.25, 1.0)}
            # head 단독 무리 안 BA (정답 무리 행)
            ha = {}
            for fam, cols in FAMS.items():
                m = np.flatnonzero(np.isin(y, cols)); hp = fn(fam, m).argmax(1)
                yy = np.array([cols.index(v) for v in y[m]]); ha[fam] = round(float(np.mean([(hp[yy == i] == i).mean() for i in range(len(cols))])), 4)
        else:
            X = feats[c]
            r, p = judge(c, logA, y, fold, pid, X=X); rsh, _ = judge(c + '_shuf', logA, y, fold, pid, X=X, shuffle_seed=7)
            refs = {w: judge(c, logA, y, fold, pid, X=X, w=w)[0]['delta'] for w in (0.25, 1.0)}
            ha = None
        v = verdict(r, rsh)
        res[c] = dict(main=r, shuf=dict(delta=rsh['delta'], fix=rsh['fix'], brk=rsh['brk']), ref_w=refs, head_alone_within=ha,
                      within_new={f: within_ba(y, p, cc) for f, cc in FAMS.items()}, verdict=v)
        np.save(OUT / f'pred_{c}.npy', p)
        line = (f"판정 입력 {c}: {v} — Δ {r['delta']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] (2 SD {r['two_sd']:.4f}, f {r['f']:.4f}), "
                f"고침 {r['fix']} / 망침 {r['brk']}; 뒤섞음 Δ {rsh['delta']:+.4f}; W 0.25 {refs[0.25]:+.4f} · 1.0 {refs[1.0]:+.4f}; 무리별 {r['fam']}")
        res[c]['line'] = line; log(line)
        (OUT / f'res_{c}.json').write_text(json.dumps(res[c], indent=1, default=str, ensure_ascii=False))
    (OUT / f'res_{"_".join(cands)}.json').write_text(json.dumps(res, indent=1, default=str, ensure_ascii=False))
    log('done')


if __name__ == '__main__':
    a = sys.argv[1:]
    main(['sty', 'rel', 'tok', 'adk'] if a == ['all'] else a)
