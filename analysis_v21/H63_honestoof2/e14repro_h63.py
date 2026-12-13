"""v21-H63 E14v2 재현 카드(design 4절, 결과 전 고정): 공개 재료(train.csv 본문 + petertony25 ntl-research-cache-v1 pos_train.npz ·
deberta_train_embeddings.npy)만으로 E11 = 0.65 · E10 + 0.35 · E02-EXT를 다시 만들어 Cq 위 H62 규칙으로 잼.
  E02r: word TF-IDF (1,2) sublinear min_df 2 + char_wb (2,5) sublinear min_df 3 + POS TF-IDF (1,4) min_df 2 → LinearSVC, C는 안쪽 GroupKFold(3) BA로 {0.03, 0.1, 0.3, 1}.
  E10r: H62 supp_e10 그대로(StandardScaler + LR, C는 안쪽 3 fold로 {0.01, 0.03, 0.1, 0.3}).
  T: 바깥 학습 쪽 안쪽 OOF log loss 최소(0.05 ~ 20 log 격자). 벡터라이저 · 스케일러는 학습 쪽에만 맞춤. 바깥 = B0 5 fold.
    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H63_honestoof2/e14repro_h63.py > analysis_v21/H63_honestoof2/logs/e14repro_h63.log
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / 'analysis_v21/H54_cqerr')); sys.path.insert(0, str(ROOT / 'analysis_v21/H44_mounted'))
import cq_base, cands_h63 as CC, cands_h44 as C44  # noqa: E402
b = cq_base.load(); y, fold, G, J, LABELS, wba, Bn, Cq = (b[k] for k in ('y', 'fold', 'G', 'J', 'LABELS', 'wba', 'Bn', 'Cq'))
tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv'); ids = tr.id.astype(str).values; N = len(y); TXT = tr.text.astype(str).values
PC = CC.KG.parent.parent.parent / 'H62/dl/kg/petertony25__ntl-research-cache-v1'
z = np.load(CC.KG / 'petertony25__ntl-research-cache-v1/pos_train.npz', allow_pickle=False); r = CC.by_id(z['ids'].astype(str), ids)
POS = np.empty(N, dtype=object); POS[r] = z['pos_sequences'].astype(str); assert all(isinstance(s, str) for s in POS)
EMB = np.load(PC / 'deberta_train_embeddings.npy', allow_pickle=False).astype(np.float64); assert EMB.shape == (N, 768)
TG = np.exp(np.linspace(np.log(0.05), np.log(20), 60))


_MC = {}


def e02_fit_dec(tr_, te_, C):
    key = (tr_.tobytes(), te_.tobytes())
    if key not in _MC:
        _MC.clear(); _MC[key] = e02_mats(tr_, te_)
    A, B = _MC[key]
    m = LinearSVC(C=C, max_iter=5000).fit(A, y[tr_]); return m.decision_function(B)


def e02_mats(tr_, te_):
    vs = [TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=200000),
          TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), sublinear_tf=True, min_df=3, max_features=300000),
          TfidfVectorizer(ngram_range=(1, 4), sublinear_tf=True, min_df=2, token_pattern=r'\S+', lowercase=False)]
    src = [TXT, TXT, POS]
    A = sp.hstack([v.fit_transform(s[tr_]) for v, s in zip(vs, src)]).tocsr(); B = sp.hstack([v.transform(s[te_]) for v, s in zip(vs, src)]).tocsr()
    return A, B


def e10_fit_lp(tr_, te_, C):
    sc = StandardScaler().fit(EMB[tr_]); m = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(EMB[tr_]), y[tr_]); return m.predict_log_proba(sc.transform(EMB[te_]))


def ll(S, yy, T):
    L = CC.lsm(S / T); return -float(L[np.arange(len(yy)), yy].mean())


def pick(fitfn, trk, Cs):
    """inner GroupKFold(3) on trk: choose C by BA, return (C, inner OOF scores at that C)."""
    inner = {C: np.zeros((len(trk), 18)) for C in Cs}
    for a, bb in GroupKFold(3).split(trk, groups=G[trk]):
        for C in Cs:
            inner[C][bb] = fitfn(trk[a], trk[bb], C)
    best = None
    for C in Cs:
        s = wba(y[trk], inner[C].argmax(1))
        if best is None or s > best[0]: best = (s, C, inner[C])
    return best


E02 = np.zeros((N, 18)); E10 = np.zeros((N, 18)); E11 = np.zeros((N, 18)); log = []
for k in range(5):
    trk = np.flatnonzero(fold != k); te = np.flatnonzero(fold == k)
    s2, C2, in2 = pick(e02_fit_dec, trk, (0.03, 0.1, 0.3, 1.0)); s1, C1, in1 = pick(e10_fit_lp, trk, (0.01, 0.03, 0.1, 0.3))
    T2 = min(TG, key=lambda T: ll(in2, y[trk], T)); T1 = min(TG, key=lambda T: ll(in1, y[trk], T))
    E02[te] = e02_fit_dec(trk, te, C2); E10[te] = e10_fit_lp(trk, te, C1)
    P = 0.65 * np.exp(CC.lsm(E10[te] / T1)) + 0.35 * np.exp(CC.lsm(E02[te] / T2)); E11[te] = np.log(np.clip(P, 1e-12, 1))
    d = dict(fold=k, C02=C2, inner_BA02=round(s2, 4), T02=round(float(T2), 4), C10=C1, inner_BA10=round(s1, 4), T10=round(float(T1), 4),
             outer_BA02=round(wba(y[te], E02[te].argmax(1)), 4), outer_BA10=round(wba(y[te], E10[te].argmax(1)), 4), outer_BA11=round(wba(y[te], E11[te].argmax(1)), 4))
    log.append(d); print(json.dumps(d), flush=True)

L24 = C44.stackfile((ROOT / 'out/v21/H63/dl/lv') / 'notebook-inputs/notebook-inputs/ntl-lora24-fivefold-training/lora24_oof.npz', ids, LABELS, 'plain', 0)[0]
GRID = np.round(np.arange(0, 3.0001, 0.05), 2)


def nested(base, add):
    out = base.copy(); ws = []
    for k in range(5):
        a = fold != k; bm = fold == k
        w = max(GRID, key=lambda w: (wba(y[a], (base[a] + w * add[a]).argmax(1)), -w)); ws.append(float(w)); out[bm] = base[bm] + w * add[bm]
    return out, ws


Cql, _ = nested(Cq, L24)
d = pd.read_csv(ROOT / 'out/v21/H62/dl/kg/petertony25__ntl-e14-artifacts/E14_Artifacts/E14v2/e14_v2_oof_probabilities.csv'); rr = CC.by_id(d.id.astype(str), ids)
PUB = np.zeros((N, 18)); PUB[rr] = d[[f'E11::{l}' for l in LABELS]].values; PUB = CC.to_lp(PUB, LABELS, LABELS)[0]
res = dict(per_fold=log, pub_E11_single=round(wba(y, PUB.argmax(1)), 4))
for nm, lp in (('E11r', E11), ('E02r', CC.lsm(E02 / np.median([x['T02'] for x in log]))), ('E10r', CC.lsm(E10))):
    rr_ = dict(ba_single=round(wba(y, lp.argmax(1)), 4), agree_pub_E11=round(float((lp.argmax(1) == PUB.argmax(1)).mean()), 4))
    for tag, base in (('over_Cq', Cq), ('over_Cql', Cql), ('over_Bn_ref', Bn)):
        Cc, w = nested(base, lp); rr_[tag] = dict(w=w, **J.paired(y, base.argmax(1), Cc.argmax(1), G, np.random.RandomState(62)))
    o, g = rr_['over_Cq'], rr_['over_Cql']
    rr_['verdict'] = 'PASS' if (o['delta'] >= o['two_sd'] and o['ci95'][0] > 0 and g['delta'] > 0) else ('BUNDLE' if (o['delta'] > 0 and o['ci95'][0] > -0.002) else 'FAIL')
    res[nm] = rr_; print(nm, json.dumps(rr_), flush=True)
json.dump(res, open(HERE / 'e14repro_h63.json', 'w'), indent=1)
np.savez_compressed(ROOT / 'out/v21/H63/e14repro_oof.npz', E11r=E11, E02r_dec=E02, E10r=E10, fold=fold)
