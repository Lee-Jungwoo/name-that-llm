"""v20-H18 G1 출처 닮음(design 9ce1e92 3장): 출처마다 train-vs-source 분류 AUC (TF-IDF word 1-2gram + LR, StratifiedGroupKFold 5, 프롬프트 묶음).
  양성 = train 2,699 전부, 음성 = 출처 행 RandomState(0) min(n, 8,000). 규칙: AUC > 0.9 출처 뺌; adisak > 0.9면 이 판 FAIL.
  정보(판정 밖): char_wb 3-5gram AUC, adisak 라벨별 AUC, H16 추가 행 rows_nq8_p0(참고).
    nice -n 10 .venv/bin/python -I analysis_v20/H18_newdata/g1_auc.py
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
ROOT = Path(__file__).resolve().parents[2]
NMAX = 8000; THR = 0.9
tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv'); tr['text'] = tr.text.fillna('')
st = pd.read_parquet(ROOT / 'out/v20/H17/strict_new_rows.parquet', columns=['origin', 'model', 'text'])
h18 = pd.read_parquet(ROOT / 'out/v20/H18/ds/rows_h18_adisak.parquet')
ref = pd.read_parquet(ROOT / 'out/v20/H2/rows_nq8_p0.parquet')
ADI = 'adisak/name-that-llm-generated-passages-18-models'
SRC = {ADI + ' (H18 rows)': (h18.text.values, h18.prompt_group.astype(str).values, h18.model.values)}
for o in st.origin.value_counts().index:
    if o == ADI: continue
    s = st[st.origin == o]; SRC[o] = (s.text.values, None, s.model.values)
SRC['(ref) rows_nq8_p0 = H16 extra, Open Pool v20'] = (ref.text.values, ref.prompt_group.astype(str).values, ref.model.values)

def auc(neg_text, neg_grp, analyzer='word', seed=0):
    rs = np.random.RandomState(seed); n = len(neg_text); ix = rs.permutation(n)[:min(n, NMAX)]
    X = np.concatenate([tr.text.values, np.asarray(neg_text)[ix]]); y = np.r_[np.ones(len(tr)), np.zeros(len(ix))]
    g = np.r_[np.array(['t' + str(v) for v in tr.prompt_id.values]), (np.array(['s' + str(v) for v in np.asarray(neg_grp)[ix]]) if neg_grp is not None else np.array(['r%d' % i for i in range(len(ix))]))]
    oof = np.zeros(len(X))
    for a_, b_ in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g):
        v = (TfidfVectorizer(analyzer='word', ngram_range=(1, 2), min_df=2, max_features=200000, sublinear_tf=True) if analyzer == 'word'
             else TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=2, max_features=200000, sublinear_tf=True))
        Xa = v.fit_transform(X[a_]); clf = LogisticRegression(C=1.0, solver='liblinear', class_weight='balanced', max_iter=2000).fit(Xa, y[a_])
        oof[b_] = clf.decision_function(v.transform(X[b_]))
    return float(roc_auc_score(y, oof)), len(ix)

res = {}; t0 = time.time()
print('G1: train %d rows (positives) vs source (negatives, min(n, %d)); rule AUC > %.1f -> drop source; adisak > %.1f -> card FAIL' % (len(tr), NMAX, THR, THR))
print('| 출처 | 행 | 음성 표본 | 묶음 | AUC word (판정) | AUC char_wb (정보) | 규칙 |\n|---|---|---|---|---|---|---|')
for name, (tx, gp, _) in SRC.items():
    a_w, n = auc(tx, gp, 'word'); a_c, _ = auc(tx, gp, 'char_wb')
    rule = '참고' if name.startswith('(ref)') else ('뺌 (> 0.9)' if a_w > THR else '씀 (≤ 0.9)')
    res[name] = dict(rows=int(len(tx)), sampled=n, grouped=gp is not None, auc_word=a_w, auc_char=a_c, rule=rule)
    print('| %s | %d | %d | %s | **%.4f** | %.4f | %s |' % (name, len(tx), n, 'prompt' if gp is not None else '행마다', a_w, a_c, rule), flush=True)
adi = res[ADI + ' (H18 rows)']['auc_word']
print('\nadisak 라벨별 AUC (정보, word, 음성 = 그 라벨 adisak 행):')
lab = {}
for l in sorted(set(h18.model)):
    s = h18[h18.model == l]; lab[l] = auc(s.text.values, s.prompt_group.astype(str).values, 'word')[0]; print('  %-24s n %5d  AUC %.4f' % (l, len(s), lab[l]), flush=True)
res['_adisak_by_label'] = lab
verdict = 'FAIL (adisak AUC %.4f > %.1f): 이 판 닫음' % (adi, THR) if adi > THR else 'PASS (adisak AUC %.4f ≤ %.1f): adisak로 지음' % (adi, THR)
res['_verdict'] = verdict; print('\n== G1 판정:', verdict, '| %.0f s' % (time.time() - t0))
json.dump(res, open(Path(__file__).resolve().parent / 'logs/g1_auc.json', 'w'), indent=1)
