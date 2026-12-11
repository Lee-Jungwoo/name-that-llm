"""v20-H17: scan.py가 놓친 꼴 두 가지를 더 뽑아 out/v20/H17/rows_extra.parquet에 씁니다.
 (1) olegzholobov/name-that-llm-response-corpus wide 표(id · prompt · 라벨 18열) → 녹여 긴 꼴. view = all / short / quarantine_luna.
 (2) sangramrout/name-that-llm-halo-train(HF) jsonl: prompt[user].content = 글, label = 라벨.
    nice -n 10 .venv/bin/python -I analysis_v20/H17_datasurvey/scan_extra.py
"""
import json, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(Path(__file__).resolve().parent))
from scan import key, map_label
out = []
d = ROOT / 'out/v20/H17/dl/olegzholobov__name-that-llm-response-corpus'
for fn, view in [('external_all_wide.parquet', 'all'), ('external_short_wide.parquet', 'short'), ('quarantine_luna_author_asserted_wide.parquet', 'quarantine_luna')]:
    w = pd.read_parquet(d / fn); L = w.melt(id_vars=['id', 'prompt'], var_name='model', value_name='text').dropna(subset=['text'])
    L = L[L.text.astype(str).str.strip().str.len() > 0]; L['model'] = L.model.map(map_label)
    out.append(pd.DataFrame({'ds': 'olegzholobov/name-that-llm-response-corpus', 'file': fn, 'kind': 'kaggle', 'view': view, 'model': L.model, 'text': L.text.astype(str)}))
    print(fn, len(w), '→ cells', len(L), flush=True)
h = ROOT / 'out/v20/H17/hfdl/sangramrout__name-that-llm-halo-train'
for fn in ['final/clf_pool_final.jsonl', 'final/clf_official_final.jsonl', 'clf_pool.jsonl', 'clf_official.jsonl', 'clf_dev.jsonl']:
    rows = []
    for line in open(h / fn):
        r = json.loads(line); u = [m['content'] for m in r['prompt'] if m['role'] == 'user']
        if u: rows.append((u[0], map_label(r['label'])))
    D = pd.DataFrame(rows, columns=['text', 'model']); print(fn, len(D), flush=True)
    out.append(pd.DataFrame({'ds': 'sangramrout/name-that-llm-halo-train', 'file': fn, 'kind': 'hf', 'view': '', 'model': D.model, 'text': D.text}))
X = pd.concat(out, ignore_index=True); X = X[X.model.notna()]; X['key'] = X.text.map(key)
X.to_parquet(ROOT / 'out/v20/H17/rows_extra.parquet'); print('rows_extra', len(X), 'unique keys', X.key.nunique()); print('### scan_extra 끝')
