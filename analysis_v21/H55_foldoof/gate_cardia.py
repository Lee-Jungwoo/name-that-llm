"""v21-H55 K5 R76 CPU gate (before any GPU): do the public CARDIA heads (depths 18/27/36, LayerNorm + linear 'abs' head and
'rel' head) reproduce the public OOF probs from the public OOF features, and does 'rel' need the TRUE prompt group (test has none)?
Formulas tried per fold head on all rows: abs only; rel on (x - prompt mean); rel on (x - group mean) with group = true prompt_id;
sum / mean of abs and rel logits. A row's fold = the head that matches best.
    out/venv_torch/venv/bin/python -I analysis_v21/H55_foldoof/gate_cardia.py > analysis_v21/H55_foldoof/logs/gate_cardia.log
"""
import json
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parents[2]; D = ROOT / 'out/v21/H55/dl/oof/fc/cardia_qwen3_lora_out'
X = torch.tensor(np.load(D / 'cardia_qwen3_lora_out/oof_features.npy', allow_pickle=False)); P = np.load(D / 'oof_probs.npy', allow_pickle=False)
tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv'); pid = tr.prompt_id.values
_, gi = np.unique(pid, return_inverse=True); G = torch.tensor(gi)
gm = torch.zeros(gi.max() + 1, X.shape[1]).index_add_(0, G, X) / torch.bincount(G).float()[:, None]
Xc = X - gm[G]
H = [torch.load(D / f'cardia_qwen3_lora_out/head_fold{k}.pt', map_location='cpu', weights_only=True) for k in range(5)]
def lin(h, which, Z):
    n, l = h[f'norm_{which}'], h[f'head_{which}']
    Z = torch.nn.functional.layer_norm(Z, (Z.shape[1],), n['weight'].float(), n['bias'].float())
    return Z @ l['weight'].float().T + l['bias'].float()
res = {}
with torch.no_grad():
    for name, f in {'abs': lambda h: lin(h, 'abs', X), 'rel_truegroup': lambda h: lin(h, 'rel', Xc), 'rel_nocenter': lambda h: lin(h, 'rel', X),
                    'sum_abs_rel_truegroup': lambda h: lin(h, 'abs', X) + lin(h, 'rel', Xc), 'mean_abs_rel_truegroup': lambda h: (lin(h, 'abs', X) + lin(h, 'rel', Xc)) / 2,
                    'sum_abs_rel_nocenter': lambda h: lin(h, 'abs', X) + lin(h, 'rel', X)}.items():
        Q = np.stack([torch.softmax(f(h), -1).numpy() for h in H]); err = np.abs(Q - P[None]).max(2)
        best = err.argmin(0); bm = err.min(0)
        res[name] = dict(err_q50_90_max=np.percentile(bm, [50, 90, 100]).round(5).tolist(), rows_lt_1e3=int((bm < 1e-3).sum()), fold_sizes=np.bincount(best, minlength=5).tolist())
        if (bm < 1e-3).all():
            disj = all(len(set(pid[best == a]) & set(pid[best == b])) == 0 for a in range(5) for b in range(a + 1, 5))
            res[name]['prompt_disjoint'] = bool(disj); np.save(ROOT / f'out/v21/H55/cardia_fold_{name}.npy', best)
        print(name, json.dumps(res[name]), flush=True)
hit = [k for k, v in res.items() if v['rows_lt_1e3'] == len(P)]
res['reproduced_by'] = hit
res['needs_true_group'] = bool(hit) and all('truegroup' in k for k in hit)
res['PASS_reproduce'] = bool(hit)
print(json.dumps({k: res[k] for k in ('reproduced_by', 'needs_true_group', 'PASS_reproduce')})); print('== H55 CARDIA GATE', 'PASS' if res['PASS_reproduce'] else 'FAIL', '| true prompt group needed:', res['needs_true_group'])
json.dump(res, open(ROOT / 'analysis_v21/H55_foldoof/logs/gate_cardia.json', 'w'), indent=1)
