"""v21-H85 data (server CPU, seconds): Stage-1 Open Pool sample, honest for every B0 fold by construction, + B0 fold check.
    .venv/bin/python -I analysis_v21/H85_overnight/make_h85.py > analysis_v21/H85_overnight/logs/make_h85.log
Pool = data/open-pool/ntl_open_pool.parquet (md5 10d1c13b…, same file on the PC). Kept rows (fixed before results, design §2):
  not flag_near_train_prompt, not flag_train_prompt_regen, max_cos_train < 0.30, not flag_kb_proxy / flag_kb_proxy_after_ruling (KB proxy banned),
  not flag_gemini37_routing_risk, source not ystsuji (R52), 30..300 words, text not equal to any train/test text.
Sample 2,500 rows per label (18 x 2,500 = 45,000; smallest label after filters gemini-3.7 >= 2,500), seed 85, label-interleaved order so any prefix
is balanced (Stage 1 time-fit uses a prefix). Last 50 rows per label (900) = split 'dev' (pool monitor); the rest split 'train'.
Out: out/v21/H85/data/h85_s1.parquet (id, text, y, label, split, source_dataset) + h85_data.json (sha256, counts)."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / 'tools/eval'))
from ntl_eval import LABELS  # noqa: E402
OUT = ROOT / 'out/v21/H85/data'; OUT.mkdir(parents=True, exist_ok=True)
PER, DEV = 2500, 50
p = pd.read_parquet(ROOT / 'data/open-pool/ntl_open_pool.parquet')
tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv'); te = pd.read_csv(ROOT / 'data/name-that-llm/test.csv')
norm = lambda s: ' '.join(str(s).split()).lower()
comp = set(map(norm, tr.text)) | set(map(norm, te.text))
f = ((~p.flag_near_train_prompt) & (~p.flag_train_prompt_regen) & (p.max_cos_train < 0.30) & (~p.flag_kb_proxy) & (~p.flag_kb_proxy_after_ruling)
     & (~p.flag_gemini37_routing_risk) & (~p.source_dataset.str.contains('ystsuji', case=False)) & p.n_words.between(30, 300) & p.model.isin(LABELS))
q = p[f].copy(); q = q[~q.text.map(norm).isin(comp)]
q = q.drop_duplicates(subset='text')
print('pool', len(p), 'kept', int(f.sum()), 'after competition-text / dup filter', len(q))
print(q.model.value_counts().to_string())
rs = np.random.RandomState(85); parts = []
for li, lab in enumerate(LABELS):
    s = q[q.model == lab]; assert len(s) >= PER, (lab, len(s))
    s = s.iloc[rs.permutation(len(s))[:PER]].copy(); s['y'] = li; s['rank'] = np.arange(PER); parts.append(s)
d = pd.concat(parts)
d['split'] = np.where(d['rank'] >= PER - DEV, 'dev', 'train')
# label-interleaved: order by (rank, random label order per rank) -> every prefix of 18*k rows has k rows per label
d['tie'] = rs.rand(len(d)); d = d.sort_values(['split', 'rank', 'tie'], ascending=[False, True, True]).reset_index(drop=True)
d = d[['id', 'text', 'y', 'model', 'split', 'source_dataset']].rename(columns={'model': 'label'})
fn = OUT / 'h85_s1.parquet'; d.to_parquet(fn, index=False)
sha = hashlib.sha256(fn.read_bytes()).hexdigest()
# B0 fold file (= v19/v20 fold file the A readers' honest OOF use) == cq_base fold
z = np.load(ROOT / 'out/v20/H7/kaushik_ref/judge_q8v5/q8v5_oof_B0.npz', allow_pickle=False)
assert (z['ids'] == tr.id.astype(str).values).all() and list(z['labels']) == LABELS
sys.path.insert(0, str(ROOT / 'analysis_v21/H54_cqerr')); import cq_base  # noqa: E402
b = cq_base.load(); assert (b['fold'] == z['fold']).all(), 'B0 fold != cq_base fold'
G = tr.prompt_id.values; cross = sum(len(set(z['fold'][G == g])) > 1 for g in np.unique(G))
info = dict(sha256=sha, rows=len(d), train=int((d.split == 'train').sum()), dev=int((d.split == 'dev').sum()), per_label=PER,
            sources=d.source_dataset.value_counts().head(15).to_dict(), b0_fold_sizes=np.bincount(z['fold']).tolist(), prompts_crossing_folds=int(cross),
            b0_npz_sha256=hashlib.sha256((ROOT / 'out/v20/H7/kaushik_ref/judge_q8v5/q8v5_oof_B0.npz').read_bytes()).hexdigest())
(OUT / 'h85_data.json').write_text(json.dumps(info, indent=1)); print(json.dumps(info, indent=1))
print('== H85 DATA DONE')
