"""v23-H2 P0 rows (design 2cbc34e 3장, before any result): train rows in v21-H36 B0 GLM-mass order (the scoring V1 queue is ordered
by S10 GLM mass) until the INT4 positions sum(n+1) reach the S1 ledger queue at S10 5.2 h (274,076 positions, logs/ledger_h2.log).
    OMP_NUM_THREADS=1 .venv/bin/python analysis_v23/H2_e1glm/select_h2.py | tee analysis_v23/H2_e1glm/logs/select_h2.log
"""
import hashlib, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'analysis_v21/H36_glmint4'))
from p0_int4 import load_base, LABELS  # noqa: E402
TARGET = 274_076
tr, logA, y, fold = load_base(); ids = tr.id.astype(str).values
g53, gf = LABELS.index('glm-5.3'), LABELS.index('glm-5.3-flash')
mass = np.exp(logA[:, [g53, gf]]).sum(1)
order = np.argsort(-mass, kind='stable')
sd = pd.read_parquet(ROOT / 'out/v21/H35/ext/sidd_code/pb_train_int4_d9.parquet').set_index('id')
n = sd.loc[ids[order], 'glm53:n_tok'].to_numpy()
k = int(np.count_nonzero(np.cumsum(n + 1) <= TARGET)); pick = order[:k]; n = n[:k]
glm = np.isin(y[pick], [g53, gf])
print(f'rows {k} of {len(ids)} | true GLM in queue {glm.sum()} of {np.isin(y, [g53, gf]).sum()} | INT4 positions sum(n+1) {int((n + 1).sum())} '
      f'(target {TARGET}) | Flash positions sum(n+29) {int((n + 29).sum())} | mean n_tok {n.mean():.1f} | max {int(n.max())}')
L = np.asarray(n + 1); load = np.zeros(2, np.int64)
for j in np.argsort(-L, kind='stable'):
    load[load.argmin()] += L[j]
print(f'stream_author.balanced_splits loads (two devices) {load.tolist()} -> max {load.max()} vs group_limit 145,000 (S1) / 100,000 (S0)')
print(f'Flash plan at author constants: {638.4 + 0.01172 * (n + 29).sum():.0f} s, x k 0.996 = {0.996 * (638.4 + 0.01172 * (n + 29).sum()):.0f} s')
txt = '\n'.join(ids[pick]) + '\n'
(HERE / 'rows_h2.txt').write_text(txt)
print('rows_h2.txt sha256', hashlib.sha256(txt.encode()).hexdigest())
