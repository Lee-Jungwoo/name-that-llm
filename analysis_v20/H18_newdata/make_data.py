"""v20-H18: H18 추가 행 파일 out/v20/H18/ds/rows_h18_adisak.parquet (+ G2 라벨 표) — design 9ce1e92 2장.
  행 = v20-H17 strict_new_rows의 adisak 110,836행(키 = H17 scan.key) ∩ adisak 원본(12-03 판), possible_reroute_to_gemini_3_8 행 뺌.
  열 = text · model · prompt_group(원본 prompt_id) · key · n_words. train 글 0행 assert. 줄이기(G3): --keep-frac (프롬프트 묶음째, RandomState(0)).
    .venv/bin/python -I analysis_v20/H18_newdata/make_data.py [--keep-frac 1.0]
"""
import argparse, hashlib, sys, unicodedata
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'out/v20/H18/src_adisak/name_that_llm_generated_passages.parquet'; RAW_SHA = '38013e04d8509fc271aee4caf80eff42ea14ea9d77afa3e393a0f064ee484ca4'
STRICT = ROOT / 'out/v20/H17/strict_new_rows.parquet'; ORIGIN = 'adisak/name-that-llm-generated-passages-18-models'
DS = ROOT / 'out/v20/H18/ds'; DS.mkdir(parents=True, exist_ok=True)
A_LABELS = ['claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5', 'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash',
            'gemini-3.8-flash', 'glm-5.3', 'glm-5.3-flash', 'gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra', 'kimi-k3', 'qwen3.8-max']
def key(t):   # = analysis_v20/H17_datasurvey/scan.py key
    return hashlib.sha256(" ".join(unicodedata.normalize("NFKC", str(t)).split()).casefold().encode()).hexdigest()
ap = argparse.ArgumentParser(); ap.add_argument('--keep-frac', type=float, default=1.0); ap.add_argument('--out', default='rows_h18_adisak.parquet'); a = ap.parse_args()
assert hashlib.sha256(RAW.read_bytes()).hexdigest() == RAW_SHA
raw = pd.read_parquet(RAW); raw['key'] = raw.text.map(key)
st = pd.read_parquet(STRICT, columns=['key', 'model', 'origin']); st = st[st.origin == ORIGIN]; print('strict adisak rows', len(st))
m = raw.merge(st[['key', 'model']].rename(columns={'model': 'model_s'}), on='key', how='inner')
assert (m.model == m.model_s).all(), 'label mismatch strict vs raw'
m = m.drop_duplicates('key'); print('raw ∩ strict (unique keys)', len(m), '| reroute flagged', int(m.possible_reroute_to_gemini_3_8.sum()))
m = m[~m.possible_reroute_to_gemini_3_8].copy()
tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv'); te = pd.read_csv(ROOT / 'data/name-that-llm/test.csv')
tk = set(tr.text.fillna('').map(key)) | set(te.text.fillna('').map(key))
assert not (set(m.key) & tk) and not (set(m.text) & set(tr.text)), 'train/test text in the extra rows'
assert m.model.isin(A_LABELS).all()
if a.keep_frac < 1.0:
    g = np.array(sorted(m.prompt_id.unique())); rs = np.random.RandomState(0); keep = set(g[rs.permutation(len(g))[:int(round(len(g) * a.keep_frac))]])
    m = m[m.prompt_id.isin(keep)]; print('G3 cut: keep-frac %.3f -> %d rows' % (a.keep_frac, len(m)))
out = m[['text', 'model', 'prompt_id', 'key', 'n_words']].rename(columns={'prompt_id': 'prompt_group'}).reset_index(drop=True)
out.to_parquet(DS / a.out, index=False)
p = DS / a.out; print(p, len(out), 'rows |', out.prompt_group.nunique(), 'prompt groups | sha256', hashlib.sha256(p.read_bytes()).hexdigest()[:16], '|', p.stat().st_size, 'B')
vc = out.model.value_counts(); trc = tr.model.value_counts()
print('\nG2 라벨 표 (A LABELS 순서)\n| 라벨 | H18 행 | 비율 % | train 행 |\n|---|---|---|---|')
for l in A_LABELS: print('| %s | %d | %.2f | %d |' % (l, vc.get(l, 0), 100.0 * vc.get(l, 0) / len(out), trc.get(l, 0)))
print('| 합 | %d | 100 | %d |' % (len(out), len(tr)))
print('max/min %.1f | rows per prompt group: median %.0f, mean %.2f' % (vc.max() / vc.min(), out.groupby('prompt_group').size().median(), out.groupby('prompt_group').size().mean()))
