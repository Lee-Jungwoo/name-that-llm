"""v20-H17: 새 데이터(대회 꼴) 출처별 표본 300행의 판 22 최대 TF-IDF cos(거의 같은 글 · 바꿔 쓴 글 점검).
    nice -n 10 .venv/bin/python -I analysis_v20/H17_datasurvey/poolsim.py
"""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
ROOT = Path(__file__).resolve().parents[2]
F = pd.read_parquet(ROOT / 'out/v20/H17/new_rows.parquet'); F = F[F['style'] == 'ntl']
top = F.origin.value_counts(); top = top[top >= 400].index
S = pd.concat([F[F.origin == o].sample(min(300, int((F.origin == o).sum())), random_state=0) for o in top])
P = pd.read_parquet(ROOT / 'out/v20/T/pool22/ntl_open_pool.parquet', columns=['text']).text.fillna('')
vec = TfidfVectorizer(stop_words='english', sublinear_tf=True, min_df=2).fit(pd.concat([P, S.text]))
Xp = vec.transform(P).tocsr().T.tocsc(); Xs = vec.transform(S.text).tocsr()
mc = np.concatenate([np.asarray((Xs[i:i + 100] @ Xp).max(axis=1).todense()).ravel() for i in range(0, Xs.shape[0], 100)])
S['pool_cos'] = mc
g = S.groupby('origin').pool_cos
print(pd.DataFrame({'n_sample': g.size(), 'median': g.median().round(3), 'p90': g.quantile(.9).round(3), 'ge0.8': g.apply(lambda s: round((s >= 0.8).mean(), 3)), 'ge0.5': g.apply(lambda s: round((s >= 0.5).mean(), 3))}).sort_values('ge0.8').to_string())
print('전체 표본 cos ≥ 0.8 비율', round(float((S.pool_cos >= .8).mean()), 3), '| ≥ 0.5', round(float((S.pool_cos >= .5).mean()), 3))
print('### poolsim 끝')
