"""v20-H3: P0 추가 행 5,004행(rows_nq8_p0.parquet)이 공식 fold k 검증 프롬프트에 얼마나 가까운지(정직 비교 위험 점검, CPU 1분).

    .venv/bin/python analysis_v20/H3_prep/extra_fold_near.py
추가 행마다 train 글과의 TF-IDF(content, 영어 불용어 뺌) cos 최대 이웃을 찾고, 그 이웃의 fold(native split.json = 공식 fold)를 셈.
fold k P0에서 그 fold 검증 프롬프트 이웃 행은 '검증 주제를 미리 본' 학습 행이 됨(시험 프롬프트 쪽에는 이런 행이 없음).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[2]
ex = pd.read_parquet(ROOT / 'out/v20/H2/rows_nq8_p0.parquet')
tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv')
fold = np.full(len(tr), -1)
for k in range(5):
    sp = json.loads((ROOT / f'out/v20/H3/pub/ntl-native-q8-multidepth-fivefold-0679/fold{k}/split.json').read_text())
    fold[np.asarray(sp['validation_rows'])] = k
assert (fold >= 0).all()
vec = TfidfVectorizer(stop_words='english', sublinear_tf=True, min_df=2).fit(pd.concat([tr.text, ex.text]).fillna(''))
A, B = vec.transform(ex.text.fillna('')), vec.transform(tr.text.fillna(''))
S = (A @ B.T).toarray()
nn = S.argmax(1)
mx = S.max(1)
ex['nn_fold'] = fold[nn]
ex['nn_cos'] = mx
print('extra rows', len(ex), '| nearest-train cos: median %.3f, q90 %.3f, max %.3f' % (np.median(mx), np.quantile(mx, 0.9), mx.max()))
for k in range(5):
    m = ex.nn_fold == k
    print(f'fold {k}: extra rows whose nearest train text is a fold-{k} validation row: {int(m.sum())} ({m.mean():.1%}), '
          f'of them cos >= 0.3: {int((m & (ex.nn_cos >= 0.3)).sum())}, cos >= 0.5: {int((m & (ex.nn_cos >= 0.5)).sum())}')
print('max_sim_train_prompt (pool column) vs nearest-train cos: spearman %.3f' % ex[['max_sim_train_prompt', 'nn_cos']].corr('spearman').iloc[0, 1])
