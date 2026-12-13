"""v21-H55 K3 post-result (R55, reference only): recover CARDIA's StratifiedGroupKFold split (README: 5-fold SGKF by prompt_id on 2,699 rows),
then build honest OOF from the public fold heads x public OOF features with and without the true-prompt-group centring ('rel' head),
to see whether the +0.0137 over Bq comes from the true-group channel (test has no prompt_id; A only has recovered groups).
    OMP_NUM_THREADS=2 nice -n 10 out/venv_torch/venv/bin/python -I analysis_v21/H55_foldoof/supp_cardia_split.py > analysis_v21/H55_foldoof/logs/supp_cardia_split.log
"""
import json
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.model_selection import StratifiedGroupKFold
ROOT = Path(__file__).resolve().parents[2]; D = ROOT / 'out/v21/H55/dl/oof/fc/cardia_qwen3_lora_out'
X = torch.tensor(np.load(D / 'cardia_qwen3_lora_out/oof_features.npy', allow_pickle=False)); P = np.load(D / 'oof_probs.npy', allow_pickle=False)
lab = json.load(open(D / 'label_classes.json')); tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv'); pid = tr.prompt_id.values
yy = np.array([lab.index(m) for m in tr.model.values]); _, gi = np.unique(pid, return_inverse=True); G = torch.tensor(gi)
gm = (torch.zeros(gi.max() + 1, X.shape[1]).index_add_(0, G, X) / torch.bincount(G).float()[:, None])[G]; Xc = X - gm
H = [torch.load(D / f'cardia_qwen3_lora_out/head_fold{k}.pt', map_location='cpu', weights_only=True) for k in range(5)]
def lin(h, w, Z):
    n, l = h[f'norm_{w}'], h[f'head_{w}']; Z = torch.nn.functional.layer_norm(Z, (Z.shape[1],), n['weight'].float(), n['bias'].float()); return Z @ l['weight'].float().T + l['bias'].float()
with torch.no_grad():
    LA = np.stack([lin(h, 'abs', X).numpy() for h in H]); LR = np.stack([lin(h, 'rel', Xc).numpy() for h in H])
def oof_from(fold, L):
    return L[fold, np.arange(len(fold))]
cands = {'noshuffle': StratifiedGroupKFold(5)}
for s in list(range(0, 50)) + [42, 2024, 2025, 2026, 1234, 777]:
    cands[f'shuffle_rs{s}'] = StratifiedGroupKFold(5, shuffle=True, random_state=s)
best = None
for name, cv in cands.items():
    fold = np.zeros(len(yy), int)
    for k, (_, te) in enumerate(cv.split(np.zeros(len(yy)), yy, pid)): fold[te] = k
    M = oof_from(fold, (LA + LR) / 2); Pm = np.exp(M - M.max(1, keepdims=True)); Pm /= Pm.sum(1, keepdims=True)
    agree = float((Pm.argmax(1) == P.argmax(1)).mean()); err = float(np.median(np.abs(Pm - P).max(1)))
    if best is None or agree > best[1]: best = (name, agree, err, fold)
name, agree, err, fold = best
print('best split', name, 'argmax agree with public oof_probs', round(agree, 4), 'median max|dp|', round(err, 4), 'fold sizes', np.bincount(fold).tolist())
ok = agree >= 0.95
out = ROOT / 'out/v21/H55/cardia_recon'; out.mkdir(parents=True, exist_ok=True)
lab_np = np.array(lab)
for tag, L in (('abs', LA), ('rel_truegroup', LR), ('mean_truegroup', (LA + LR) / 2)):
    np.savez(out / f'cardia_{tag}.npz', logits=oof_from(fold, L).astype(np.float32), labels=lab_np, ids=tr.id.values.astype(str), fold=fold)
json.dump(dict(split=name, agree=agree, median_err=err, split_ok=ok), open(ROOT / 'analysis_v21/H55_foldoof/logs/supp_cardia_split.json', 'w'), indent=1)
print('== split recovered' if ok else '== split NOT recovered (agree < 0.95): recon OOFs are reference only')
