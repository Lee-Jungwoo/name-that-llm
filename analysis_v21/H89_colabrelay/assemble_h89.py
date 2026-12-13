"""v21-H89 server: build h89_oof.npz from the five fold{k}.npz pulled into the state dir (design.md §4). CPU, seconds.
    .venv/bin/python -I analysis_v21/H89_colabrelay/assemble_h89.py out/v21/H89/state
Checks every fold file's sha256 against ledger.json, row coverage = all 2,699 train rows exactly once, fold rows = B0 fold k."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]; S = Path(sys.argv[1])
LABELS = ['gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra', 'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash',
          'gemini-3.8-flash', 'claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5', 'qwen3.8-max', 'glm-5.3',
          'glm-5.3-flash', 'kimi-k3']
L = json.loads((S / 'ledger.json').read_text()); assert L['phase'] == 'done', f"ledger phase {L['phase']}"
tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv'); ids = tr.id.astype(str).values
z = np.load(ROOT / 'out/v20/H7/kaushik_ref/judge_q8v5/q8v5_oof_B0.npz', allow_pickle=False); fold = z['fold'].astype(int); y = z['y'].astype(int)
assert list(z['labels']) == LABELS and (z['ids'] == ids).all()


def ba(yy, lg):
    p = lg.argmax(1); cs = [c for c in range(18) if (yy == c).any()]
    return float(np.mean([np.mean(p[yy == c] == c) for c in cs]))


O = np.full((len(ids), 18), np.nan, np.float32); fb = []; seen = np.zeros(len(ids), int)
for k in range(5):
    fn = S / f'fold{k}.npz'; assert hashlib.sha256(fn.read_bytes()).hexdigest() == L['files'][f'fold{k}.npz'], f'fold{k} sha256'
    f = np.load(fn, allow_pickle=False); rows = f['rows']
    assert (fold[rows] == k).all() and set(rows) == set(np.flatnonzero(fold == k)) and (f['ids'] == ids[rows]).all() and (f['y'] == y[rows]).all()
    O[rows] = f['logits']; seen[rows] += 1; fb.append(round(ba(y[rows], f['logits']), 4))
assert (seen == 1).all() and not np.isnan(O).any()
np.savez(S / 'h89_oof.npz', ids=ids.astype('U'), logits=O, y=y, fold=fold, labels=np.array(LABELS))
meta = dict(oof_ba18=round(ba(y, O), 4), fold_ba18=fb, s1_total=L['s1_total'], r1_exit=L['r1_exit'], sps=L['sps'], nonfinite=L['nonfinite'],
            chunks=len(L['chunks']), chunk_minutes=[c.get('minutes') for c in L['chunks']], curve_s1=L['curve_s1'], curve_f=L['curve_f'],
            sha256=hashlib.sha256((S / 'h89_oof.npz').read_bytes()).hexdigest())
(S / 'meta.json').write_text(json.dumps(meta, indent=1)); print('OOFDONE', json.dumps({k: meta[k] for k in ('oof_ba18', 'fold_ba18', 'chunks', 'sha256')}))
print('== H89 ASSEMBLE DONE')
