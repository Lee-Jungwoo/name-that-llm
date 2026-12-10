"""v20-H10: 추가 행 5,004행(rows_nq8_p0.parquet, native P0와 같은 행)이 B0 fold 0 검증 프롬프트에 얼마나 가까운지(정직 비교 위험 점검, CPU 1분).
H3 extra_fold_near.py와 같은 방법(TF-IDF content cos 최근접 train 글의 fold), fold만 B0(out/v20/H7/judge/fold_B0.csv).
또 B0 규칙(sorted prompt → RandomState(0).shuffle → i % 5)을 train.csv에서 다시 셈해 fold_B0.csv와 같은지 확인(커널이 같은 규칙으로 셈).

    .venv/bin/python analysis_v20/H10_q8v5ws/extra_near_b0.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[2]
ex = pd.read_parquet(ROOT / 'out/v20/H2/rows_nq8_p0.parquet')
tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv')
fb = pd.read_csv(ROOT / 'out/v20/H7/judge/fold_B0.csv')
assert (fb.id.astype(str).values == tr.id.astype(str).values).all()
prompts = np.array(sorted(tr.prompt_id.unique()))
np.random.RandomState(0).shuffle(prompts)
rule = tr.prompt_id.map({p: i % 5 for i, p in enumerate(prompts)}).values
print('B0 rule == fold_B0.csv:', bool((rule == fb.fold.values).all()), '| fold sizes', np.bincount(rule).tolist())
fold = fb.fold.values
vec = TfidfVectorizer(stop_words='english', sublinear_tf=True, min_df=2).fit(pd.concat([tr.text, ex.text]).fillna(''))
S = (vec.transform(ex.text.fillna('')) @ vec.transform(tr.text.fillna('')).T).toarray()
nn, mx = S.argmax(1), S.max(1)
nf = fold[nn]
print('extra rows', len(ex), '| nearest-train cos: median %.3f, q90 %.3f, max %.3f' % (np.median(mx), np.quantile(mx, 0.9), mx.max()))
for k in range(5):
    m = nf == k
    print(f'B0 fold {k}: extra rows whose nearest train text is a B0 fold-{k} row: {int(m.sum())} ({m.mean():.1%}), '
          f'cos >= 0.3: {int((m & (mx >= 0.3)).sum())}, cos >= 0.5: {int((m & (mx >= 0.5)).sum())}')
