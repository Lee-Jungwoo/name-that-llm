"""v20-H13 design 4장: Open Pool 판 22(348,023행) 정리판 행 수와 R52 대조 조건 (정보만; 쓸지는 S1).
규칙 = cosmorin/how-to-clean-the-ntl-open-pool-two-filters (Apache 2.0, 12-11 판; 필터 원작 nishantdahal):
  ① flag_kb_proxy_after_ruling | flag_train_prompt_regen | served-model 불일치 뺌 → ② filter A: claude-fable-5 × abdullah1afify/ntl-generations 뺌
  → ③ filter B: TF-IDF(word, stop_words english, sublinear_tf, train+풀 fit) train 최대 cos ≥ 0.3 뺌.
+ 우리 거르개(TPU2 make_pool과 같음): train·test 글 키(NFKC·공백·casefold sha256) 겹침, 빈 글, 키 중복.
+ R52: ystsuji openai_codex_gen·claude_code_gen 출처 행을 뺀 판 / 넣은 판, 판 20 거르개(TPU2 155,836행)와 겹침.
    .venv/bin/python -I analysis_v20/H13_tpu3/pool22_count.py
"""
import hashlib, re, sys, time, unicodedata
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v20/H2_cellretrain'))
from pool_overlap import key  # TPU2 make_pool과 같은 글 키
t0 = time.time()
P = pd.read_parquet(ROOT / 'out/v20/T/pool22/ntl_open_pool.parquet')
tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv'); te = pd.read_csv(ROOT / 'data/name-that-llm/test.csv')
LABELS = sorted(tr.model.unique())
print('판 22 rows', len(P), '| train', len(tr), '| test', len(te), flush=True)




def served_mismatch(model, sm):
    sm = '' if sm is None else str(sm)
    if not sm or sm.lower() == 'nan': return False
    return model not in sm


P['_ys'] = P.source_dataset.astype(str).str.contains('ystsuji', case=False) | P.source_file.astype(str).str.contains('ystsuji', case=False)
P['_codex'] = P._ys & (P.gen_route.astype(str) == 'openai_codex'); P['_ccode'] = P._ys & P.gen_route.astype(str).str.startswith('claude_code')
print('ystsuji rows', int(P._ys.sum()), '| of them codex', int(P._codex.sum()), '| claude_code', int(P._ccode.sum()))
print('ystsuji source_file values:', P.loc[P._ys, 'source_file'].astype(str).value_counts().head(8).to_dict())
mm = np.array([served_mismatch(m, s) for m, s in zip(P.model, P.gen_served_model)])
d_kb = P.flag_kb_proxy_after_ruling.fillna(False).astype(bool).values; d_rg = P.flag_train_prompt_regen.fillna(False).astype(bool).values
drop1 = d_kb | d_rg | mm
print(f'① kb_proxy_after_ruling {d_kb.sum()} | train_prompt_regen {d_rg.sum()} | served mismatch {mm.sum()} | union {drop1.sum()} -> {(~drop1).sum()}')
V1 = P.loc[~drop1].copy()
mA = (V1.model == 'claude-fable-5') & (V1.source_dataset == 'abdullah1afify/ntl-generations')
V2 = V1.loc[~mA].copy(); print(f'② filter A drops {int(mA.sum())} -> {len(V2)}', flush=True)
from sklearn.feature_extraction.text import TfidfVectorizer
vec = TfidfVectorizer(stop_words='english', sublinear_tf=True)
vec.fit(pd.concat([tr.text.fillna(''), V2.text.fillna('')], ignore_index=True)); Xtr = vec.transform(tr.text.fillna('')).tocsr()
mc = np.zeros(len(V2), np.float32); tx = V2.text.fillna('').reset_index(drop=True)
for i in range(0, len(tx), 20000):
    X = vec.transform(tx.iloc[i:i + 20000]).tocsr(); mc[i:i + 20000] = np.asarray((X @ Xtr.T).max(axis=1).todense()).ravel()
V2['max_cos_re'] = mc; mB = V2.max_cos_re >= 0.3
V3 = V2.loc[~mB].copy(); print(f'③ filter B drops {int(mB.sum())} -> {len(V3)} (cosmorin 노트북: 323,417 -> 321,365)', flush=True)
# our filters (TPU2 make_pool): train/test text keys, empty, duplicate keys, labels outside the 18 classes
tk = set(map(key, pd.concat([tr.text, te.text]).fillna('')))
V3['key'] = [key(s) for s in V3.text.fillna('')]
n_tt = int(V3.key.isin(tk).sum()); n_empty = int((V3.text.fillna('').str.strip().str.len() == 0).sum())
V4 = V3[~V3.key.isin(tk) & (V3.text.fillna('').str.strip().str.len() > 0) & V3.model.isin(LABELS)].drop_duplicates('key')
print(f'우리 거르개: train·test 글 키 겹침 {n_tt}, 빈 글 {n_empty}, 18클래스 밖 {int((~V3.model.isin(LABELS)).sum())}, 키 중복 뺀 뒤 -> {len(V4)}')
noys = V4[~(V4._codex | V4._ccode)]
print(f'R52: ystsuji codex {int(V4._codex.sum())} + claude_code {int(V4._ccode.sum())} 행 → 뺀 판 {len(noys)} / 넣은 판 {len(V4)}')
h12 = pd.read_parquet(ROOT / 'out/v20/H12/ds/pool_h12.parquet', columns=['key'])
print(f'TPU2 판 20 거르개 155,836행과 겹침(키): 뺀 판 {int(noys.key.isin(set(h12.key)).sum())} / TPU2 행 중 판 22 정리판(뺀 판)에 있는 것 {int(h12.key.isin(set(noys.key)).sum())} / {len(h12)}')
print('kb_proxy(옛 깃발) 남은 행(뺀 판):', int(noys.flag_kb_proxy.fillna(False).astype(bool).sum()))
tab = pd.DataFrame({'넣은 판': V4.model.value_counts(), '뺀 판(R52 기본)': noys.model.value_counts(), 'TPU2(판 20)': pd.read_parquet(ROOT / 'out/v20/H12/ds/pool_h12.parquet', columns=['model']).model.value_counts()}).reindex(LABELS).fillna(0).astype(int)
print(tab.to_string()); print('합', tab.sum().to_dict())
print('ystsuji 행 클래스(넣은 판):', V4[V4._codex | V4._ccode].model.value_counts().to_dict())
print('%.0f s' % (time.time() - t0)); print('### H13 pool22 끝')
