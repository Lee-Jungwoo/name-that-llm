"""v20-H17 (a) 셈: scan.py가 뽑은 행(out/v20/H17/rows.parquet)에서 design 2장 규칙대로 "새 데이터 행"을 셉니다.
    nice -n 10 .venv/bin/python -I analysis_v20/H17_datasurvey/count_new.py
1 라벨 맞춤(scan.py) → 2 빈 글 · 키 중복 뺌(같은 키에 라벨이 둘 이상이면 그 키 전부 뺌 = 라벨 충돌)
→ 3 판 22 원본(348,023) · train · test 글 키 겹침 뺌 → 4 TF-IDF(word, english stop, sublinear, train+후보 fit) train 최대 cos ≥ 0.3 뺌.
출력: out/v20/H17/new_rows.parquet(git 밖), analysis_v20/H17_datasurvey/logs/count_new.log(stdout), 표 csv는 out/v20/H17/.
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scan import key, LAB  # noqa: E402

t0 = time.time()
R = pd.read_parquet(ROOT / 'out/v20/H17/rows.parquet')
P = pd.read_parquet(ROOT / 'out/v20/T/pool22/ntl_open_pool.parquet', columns=['text', 'model', 'source_dataset'])
tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv'); te = pd.read_csv(ROOT / 'data/name-that-llm/test.csv')
pk = set(P.text.fillna('').map(key)); tk = set(pd.concat([tr.text, te.text]).fillna('').map(key))
print(f'scan rows {len(R)} | unique keys {R.key.nunique()} | 판 22 keys {len(pk)} | train+test keys {len(tk)}', flush=True)

# 데이터셋별 표: 행, 고유 키, 판 22 겹침, train·test 겹침
g = R.groupby('ds')
T = pd.DataFrame({'rows': g.size(), 'ukeys': g.key.nunique(),
                  'in_pool22': g.key.apply(lambda s: int(pd.Series(s.unique()).isin(pk).sum())),
                  'in_traintest': g.key.apply(lambda s: int(pd.Series(s.unique()).isin(tk).sum()))})
T['outside'] = T.ukeys - T.in_pool22 - T.in_traintest  # 근사(둘 다 겹치는 키는 두 번 빠짐; 아래 정확 셈 따로)
T['out_exact'] = g.key.apply(lambda s: int((~pd.Series(s.unique()).isin(pk | tk)).sum()))
T['labels'] = g.model.nunique()
T = T.drop(columns='outside').sort_values('out_exact', ascending=False)
T.to_csv(ROOT / 'out/v20/H17/per_ds.csv')
pd.set_option('display.width', 220); pd.set_option('display.max_rows', 300)
print(T.to_string(), flush=True)

# 2: 키 중복 · 라벨 충돌
lab_per_key = R.groupby('key').model.nunique()
conf = set(lab_per_key[lab_per_key > 1].index)
U = R.drop_duplicates('key').copy()
print(f'고유 키 {len(U)} | 라벨 충돌 키 {len(conf)}', flush=True)
U = U[~U.key.isin(conf)]
# 3: 판 22 · train · test 겹침
n_p, n_t = int(U.key.isin(pk).sum()), int(U.key.isin(tk).sum())
N = U[~U.key.isin(pk) & ~U.key.isin(tk)].copy()
print(f'충돌 뺀 뒤 {len(U)} | 판 22 겹침 {n_p} | train·test 겹침 {n_t} | 남음 {len(N)}', flush=True)
# 어느 데이터셋에 처음 나타나나(키마다 모든 ds 목록)
dsl = R[R.key.isin(set(N.key))].groupby('key').ds.apply(lambda s: ';'.join(sorted(set(s))))
N['all_ds'] = N.key.map(dsl)
# 4: TF-IDF train 최대 cos
from sklearn.feature_extraction.text import TfidfVectorizer
vec = TfidfVectorizer(stop_words='english', sublinear_tf=True)
vec.fit(pd.concat([tr.text.fillna(''), N.text.fillna('')], ignore_index=True)); Xtr = vec.transform(tr.text.fillna('')).tocsr()
mc = np.zeros(len(N), np.float32); tx = N.text.fillna('').reset_index(drop=True)
for i in range(0, len(tx), 20000):
    X = vec.transform(tx.iloc[i:i + 20000]).tocsr(); mc[i:i + 20000] = np.asarray((X @ Xtr.T).max(axis=1).todense()).ravel()
N['max_cos_train'] = mc
F = N[N.max_cos_train < 0.3].copy()
print(f'TF-IDF cos ≥ 0.3 뺌 {int((N.max_cos_train >= 0.3).sum())} → 새 데이터 행 {len(F)}', flush=True)
F['n_words'] = F.text.str.split().str.len()
F.to_parquet(ROOT / 'out/v20/H17/new_rows.parquet')
print('새 데이터 라벨별:'); print(F.model.value_counts().reindex(LAB).fillna(0).astype(int).to_string())
print('새 데이터 출처별(첫 ds):'); print(F.ds.value_counts().to_string())
print('단어 수 분위(10/50/90):', F.n_words.quantile([.1, .5, .9]).round().tolist())
print('%.0f s' % (time.time() - t0)); print('### count_new 끝')
