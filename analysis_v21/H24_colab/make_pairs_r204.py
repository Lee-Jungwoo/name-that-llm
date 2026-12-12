"""v21-H24 R2-04 서버: Open Pool 판 22에서 같은 prompt gemini-3.7-flash ↔ gemini-3.8-flash 쌍 → out/v21/H24/r204/pairs.parquet.
정리(H26 판 22 규칙 간이판): flag_kb_proxy_after_ruling · flag_train_prompt_regen 뺌, max_cos_train ≥ 0.3 뺌, gen_served_model이 있고 모델과 다르면 뺌, 빈 글 뺌.
묶음마다 쌍 하나(시드 0 무작위 3.7 글 · 3.8 글). dev = prompt_group md5 < 0.06(학습에서 뺌)."""
import hashlib
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / 'out/v21/H24/r204'; OUT.mkdir(parents=True, exist_ok=True)
G = ['gemini-3.7-flash', 'gemini-3.8-flash']
d = pd.read_parquet(ROOT / 'out/v20/T/pool22/ntl_open_pool.parquet', columns=['id', 'text', 'model', 'prompt_group', 'source_dataset', 'max_cos_train',
                    'flag_kb_proxy_after_ruling', 'flag_train_prompt_regen', 'gen_served_model'])
d = d[d.model.isin(G)]
sm = d.gen_served_model.fillna('').astype(str).str.replace('google/', '', regex=False)
d = d[(d.flag_kb_proxy_after_ruling != True) & (d.flag_train_prompt_regen != True) & (d.max_cos_train < 0.3) & ((sm == '') | (sm == d.model))
      & (d.text.fillna('').str.len() > 0)]
rs = np.random.RandomState(0); rows = []
for g, x in d.groupby('prompt_group'):
    a, b = x[x.model == G[0]], x[x.model == G[1]]
    if len(a) and len(b):
        ia, ib = a.iloc[rs.randint(len(a))], b.iloc[rs.randint(len(b))]
        rows.append(dict(prompt_group=str(g), text_37=ia.text, text_38=ib.text, id_37=ia.id, id_38=ib.id, src_37=ia.source_dataset, src_38=ib.source_dataset))
p = pd.DataFrame(rows); p['dev'] = p.prompt_group.map(lambda s: int(hashlib.md5(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < 0.06)
p = p.sample(frac=1.0, random_state=0).reset_index(drop=True)
p.to_parquet(OUT / 'pairs.parquet', index=False)
print('rows after clean', d.model.value_counts().to_dict(), 'pairs', len(p), 'dev', int(p.dev.sum()))
print(p.src_37.value_counts().head(6).to_dict())
