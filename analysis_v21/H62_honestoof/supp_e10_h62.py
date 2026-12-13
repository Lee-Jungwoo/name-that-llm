"""v21-H62 결과 뒤 참고(R55 · R76 '할 수 있는 것만'): E11의 E10 성분을 우리가 다시 만듦 — petertony25 공개 DeBERTa-v3-base 얼린 평균 임베딩
(ntl-research-cache-v1 deberta_train_embeddings.npy, 2699×768) × 묶음 중심화 없는 LogisticRegression, B0 5 fold OOF. C는 안쪽 3 fold(프롬프트 묶음)로 고름.
그 OOF를 Cq 위에 nested 한 몫으로 더함. 판정 안 바꿈.
    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H62_honestoof/supp_e10_h62.py > analysis_v21/H62_honestoof/logs/supp_e10_h62.log"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / 'analysis_v21/H54_cqerr'))
import cq_base, cands_h62 as CC  # noqa: E402
b = cq_base.load(); y, fold, G, J, LABELS, wba, Cq = (b[k] for k in ('y', 'fold', 'G', 'J', 'LABELS', 'wba', 'Cq'))
N = len(y)
X = np.load(CC.KG / 'petertony25__ntl-research-cache-v1/deberta_train_embeddings.npy', allow_pickle=False).astype(np.float64); assert X.shape == (N, 768)
def fit_pred(tr_, te_, C):
    sc = StandardScaler().fit(X[tr_]); m = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(X[tr_]), y[tr_]); return m.predict_log_proba(sc.transform(X[te_]))
OOF = np.zeros((N, 18)); picked = []
for k in range(5):
    trk = np.flatnonzero(fold != k); te = np.flatnonzero(fold == k); best = None
    for C in (0.01, 0.03, 0.1, 0.3):
        inner = np.zeros((len(trk), 18))
        for a, bb in GroupKFold(3).split(trk, groups=G[trk]):
            inner[bb] = fit_pred(trk[a], trk[bb], C)
        s = wba(y[trk], inner.argmax(1)); best = max(best or (s, C), (s, C)); 
    picked.append(best[1]); OOF[te] = fit_pred(trk, te, best[1]); print('fold', k, 'C', best[1], 'inner BA', round(best[0], 4), 'outer BA', round(wba(y[te], OOF[te].argmax(1)), 4), flush=True)
GRID = np.round(np.arange(0, 3.0001, 0.05), 2)
def nested(base, add):
    out = base.copy(); ws = []
    for k in range(5):
        a = fold != k; bm = fold == k
        w = max(GRID, key=lambda w: (wba(y[a], (base[a] + w * add[a]).argmax(1)), -w)); ws.append(float(w)); out[bm] = base[bm] + w * add[bm]
    return out, ws
d = pd.read_csv(CC.KG / 'petertony25__ntl-e14-artifacts/E14_Artifacts/E14v2/e14_v2_oof_probabilities.csv')
tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv'); r = CC.by_id(d.id.astype(str), tr.id.astype(str).values)
E11 = np.zeros((N, 18)); E11[r] = d[[f'E11::{l}' for l in LABELS]].values; E11 = CC.to_lp(E11, LABELS, LABELS)[0]
res = dict(C=picked, ba_single=round(wba(y, OOF.argmax(1)), 4), argmax_agree_with_E11=round(float((OOF.argmax(1) == E11.argmax(1)).mean()), 4))
C2, w = nested(Cq, OOF); res['our_E10_over_Cq'] = dict(w=w, **J.paired(y, Cq.argmax(1), C2.argmax(1), G, np.random.RandomState(62)))
srt = np.sort(Cq, 1)
print(json.dumps(res)); json.dump(res, open(HERE / 'supp_e10_h62.json', 'w'), indent=1)
np.savez_compressed(ROOT / 'out/v21/H62/our_e10_oof.npz', lp=OOF, fold=fold)
