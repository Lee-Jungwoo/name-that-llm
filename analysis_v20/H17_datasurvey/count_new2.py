"""v20-H17 (a) 셈 2판: rows.parquet(scan.py) + rows_extra.parquet(scan_extra.py)에서 design 2장 규칙으로 "새 데이터 행"을 셉니다.
count_new.py(1판, 로그 logs/count_new.log)와 같은 규칙에 덧붙여 정보 열을 더 적습니다:
 - 옛 Open Pool 판(로컬 data/open-pool, data/open-pool-v13, out/v20/T/pool20)에 있었고 판 22에 없는 키 = "옛 판에서 빠짐"(새 데이터 아님, 따로 셈)
 - 앞 25단어 키(NFKC · casefold · 공백) 겹침(판 22 · train · test) = 거의 같은 글(잘림 · 끝 다름), 따로 셈
 - 키마다 나온 데이터셋 목록 → 판 22와 50 % 넘게 겹치는 데이터셋 = "모음판"; 새 키의 출처는 모음판 아닌 데이터셋 우선
 - 꼴: olegzholobov all 보기(코드 · 에이전트 · 범용 벤치 섞임)만 있는 키 = "꼴 다름(범용)", short 보기 = 대회 꼴 후보
    nice -n 10 .venv/bin/python -I analysis_v20/H17_datasurvey/count_new2.py
"""
import sys, time, unicodedata
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(Path(__file__).resolve().parent))
from scan import key, LAB  # noqa: E402
t0 = time.time()
pd.set_option('display.width', 230); pd.set_option('display.max_rows', 300)


def pkey(t, n=25):
    return key(' '.join(unicodedata.normalize('NFKC', str(t)).split()[:n]))


A = pd.read_parquet(ROOT / 'out/v20/H17/rows.parquet', columns=['ds', 'key', 'model'])
E = pd.read_parquet(ROOT / 'out/v20/H17/rows_extra.parquet', columns=['ds', 'view', 'key', 'model'])
E['ds'] = np.where(E.view == 'quarantine_luna', E.ds + ' [quarantine_luna]', np.where(E.view == 'short', E.ds + ' [short]', E.ds))
R = pd.concat([A, E[['ds', 'key', 'model']]], ignore_index=True)
del A
P = pd.read_parquet(ROOT / 'out/v20/T/pool22/ntl_open_pool.parquet', columns=['text'])
pk = set(P.text.fillna('').map(key)); ppk = set(P.text.fillna('').map(pkey))
old = set()
for f in ['data/open-pool/ntl_open_pool.parquet', 'data/open-pool-v13/ntl_open_pool.parquet', 'out/v20/T/pool20/ntl_open_pool.parquet']:
    o = pd.read_parquet(ROOT / f, columns=['text']); old |= set(o.text.fillna('').map(key)); print(f, len(o), flush=True)
old -= pk
tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv'); te = pd.read_csv(ROOT / 'data/name-that-llm/test.csv')
tt = pd.concat([tr.text, te.text]).fillna(''); tk = set(tt.map(key)); tpk = set(tt.map(pkey))
print(f'rows {len(R)} | 판 22 키 {len(pk)} | 옛 판에만 있던 키 {len(old)} | train+test 키 {len(tk)}', flush=True)

# 데이터셋 표 (빠른 셈)
U = R.drop_duplicates(['ds', 'key'])
U['p22'] = U.key.isin(pk); U['tt'] = U.key.isin(tk); U['old'] = U.key.isin(old)
T = U.groupby('ds').agg(rows=('key', 'size'), p22=('p22', 'sum'), tt=('tt', 'sum'), oldpool=('old', 'sum'), labels=('model', 'nunique'))
T = T.join(R.groupby('ds').size().rename('raw_rows'))
T['out'] = T.rows - (U.p22 | U.tt | U.old).groupby(U.ds).sum()
T['aggr'] = T.p22 / T.rows > 0.5
# 라벨 충돌
lpk = R.drop_duplicates(['key', 'model']).groupby('key').size(); conf = set(lpk[lpk > 1].index)
K = R.drop_duplicates('key')[['key', 'model']]
K = K[~K.key.isin(conf)]
n0 = len(K)
K = K[~K.key.isin(pk) & ~K.key.isin(tk)]; n1 = len(K)
K_old = K.key.isin(old); K = K[~K_old]; n2 = len(K)
print(f'고유 키 {R.key.nunique()} | 라벨 충돌 {len(conf)} | 충돌 뺀 뒤 {n0} | 판 22 · train · test 키 겹침 뺀 뒤 {n1} | 옛 판에서 빠진 키 {int(K_old.sum())} 뺀 뒤 {n2}', flush=True)
# 출처: 키마다 데이터셋 목록 → 모음판 아닌 것 우선
aggset = set(T.index[T['aggr']])
src = U[U.key.isin(set(K.key))].groupby('key').ds.apply(lambda s: sorted(set(s)))
def origin(l):
    na = [d for d in l if d not in aggset]
    return (na or l)[0], len(na) == 0
o = src.map(origin); K['origin'] = K.key.map(o.map(lambda x: x[0])); K['agg_only'] = K.key.map(o.map(lambda x: x[1]))
K['oleg_all_only'] = K.key.map(src.map(lambda l: set(l) <= {'olegzholobov/name-that-llm-response-corpus', 'olegzholobov/name-that-llm-response-corpus [quarantine_luna]'}))
# 글 붙이기(새 키만)
need = set(K.key)
txt = {}
for f in ['rows_extra.parquet', 'rows.parquet']:
    X = pd.read_parquet(ROOT / 'out/v20/H17' / f, columns=['key', 'text'])
    X = X[X.key.isin(need)].drop_duplicates('key'); txt.update(dict(zip(X.key, X.text))); del X
K['text'] = K.key.map(txt); K['n_words'] = K.text.str.split().str.len()
K['near'] = K.text.map(pkey).map(lambda k: k in ppk or k in tpk)
print(f'앞 25단어 키가 판 22 · train · test와 같음(거의 같은 글) {int(K.near.sum())}', flush=True)
K = K[~K.near]
from sklearn.feature_extraction.text import TfidfVectorizer
vec = TfidfVectorizer(stop_words='english', sublinear_tf=True)
vec.fit(pd.concat([tr.text.fillna(''), K.text.fillna('')], ignore_index=True)); Xtr = vec.transform(tr.text.fillna('')).tocsr()
mc = np.zeros(len(K), np.float32); tx = K.text.fillna('').reset_index(drop=True)
for i in range(0, len(tx), 20000):
    X = vec.transform(tx.iloc[i:i + 20000]).tocsr(); mc[i:i + 20000] = np.asarray((X @ Xtr.T).max(axis=1).todense()).ravel()
K['max_cos_train'] = mc
print(f'TF-IDF cos ≥ 0.3 뺌 {int((K.max_cos_train >= 0.3).sum())}', flush=True)
F = K[K.max_cos_train < 0.3].copy()
F['style'] = np.where(F.oleg_all_only, 'oleg_all(범용 섞임)', np.where(F.origin.str.contains('quarantine'), 'oleg_quarantine', 'ntl'))
F['wband'] = pd.cut(F.n_words, [0, 29, 300, 10**7], labels=['<30', '30-300', '>300'])
F.drop(columns=['text']).to_parquet(ROOT / 'out/v20/H17/new_keys.parquet')
F[['key', 'model', 'origin', 'style', 'n_words', 'max_cos_train', 'text']].to_parquet(ROOT / 'out/v20/H17/new_rows.parquet')
print(f'\n=== 새 데이터 행(모든 꼴) {len(F)}'); print(F.groupby(['style', 'wband'], observed=True).size().unstack(fill_value=0).to_string())
M = F[(F['style'] == 'ntl')]
print(f'\n=== 판정 셈(대회 꼴 = 대회용 생성 데이터, oleg all · quarantine 뺌): {len(M)} | 그중 30-300단어 {int((M.wband == "30-300").sum())} | 모음판에만 있음 {int(M.agg_only.sum())}')
print('라벨별(대회 꼴, 30-300단어 / 전체):')
print(pd.DataFrame({'30-300': M[M.wband == '30-300'].model.value_counts(), 'all': M.model.value_counts(),
                    'oleg_all': F[F['style'] != 'ntl'].model.value_counts()}).reindex(LAB).fillna(0).astype(int).to_string())
print('\n출처별(대회 꼴):'); print(M.groupby('origin').agg(n=('key', 'size'), w30_300=('wband', lambda s: int((s == '30-300').sum())), labels=('model', 'nunique'), agg_only=('agg_only', 'sum')).sort_values('n', ascending=False).to_string())
T = T.join(F.groupby('origin').size().rename('new_final'), how='left').fillna({'new_final': 0})
T.sort_values(['new_final', 'out'], ascending=False).to_csv(ROOT / 'out/v20/H17/per_ds2.csv')
print('\n데이터셋 표:'); print(T.sort_values(['new_final', 'out'], ascending=False).to_string())
print('%.0f s' % (time.time() - t0)); print('### count_new2 끝')
