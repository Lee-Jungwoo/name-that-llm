"""v21-H74 probe rows (before any result): all 300 true GLM rows (glm-5.3 + glm-5.3-flash) + the 300 non-GLM train rows that the
A-approx base B0 (v21-H36 load_base) ranks highest on GLM mass = what a scoring V1 queue holds. Queue order = B0 GLM mass.
    OMP_NUM_THREADS=1 .venv/bin/python analysis_v21/H74_streamprobe/select_h74.py | tee analysis_v21/H74_streamprobe/logs/select_h74.log
"""
import hashlib, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'analysis_v21/H36_glmint4'))
from p0_int4 import load_base, LABELS  # noqa: E402

tr, logA, y, fold = load_base(); ids = tr.id.astype(str).values
g53, gf = LABELS.index('glm-5.3'), LABELS.index('glm-5.3-flash')
mass = np.exp(logA[:, [g53, gf]]).sum(1)
glm = np.isin(y, [g53, gf])
non = np.where(~glm)[0]; non = non[np.argsort(-mass[non], kind='stable')][:300]
pick = np.concatenate([np.where(glm)[0], non]); pick = pick[np.argsort(-mass[pick], kind='stable')]
sd = pd.read_parquet(ROOT / 'out/v21/H35/ext/sidd_code/pb_train_int4_d9.parquet').set_index('id')
n = sd.loc[ids[pick], 'glm53:n_tok'].to_numpy()
print(f'rows {len(pick)} | true GLM {glm[pick].sum()} (glm-5.3 {(y[pick] == g53).sum()}, flash {(y[pick] == gf).sum()}) | non-GLM {(~glm[pick]).sum()}')
print(f'INT4 positions sum(n+1) {int((n + 1).sum())} | Flash rows sum(n+29) {int((n + 29).sum())} | mean n_tok {n.mean():.1f} | max {n.max()}')
print(f'B0 GLM mass: 300th non-GLM {mass[non[-1]]:.4f} | queue rank of last true GLM {int(np.where(glm[pick])[0].max())}')
# the scoring queue plan, same constants as paired_reader (Flash = A: 638.4 + 0.01172/row)
seconds = 7981 - 960; flash = 1.25 * (638.4 + 0.01172 * np.cumsum(n + 29)); load = np.cumsum(n + 1)
print(f'queue_size at window 7,981 s: {int(np.count_nonzero((load <= 184000) & (1450 + 145 + flash <= seconds)))} of {len(pick)}'
      f' | planned Flash {flash[-1]:.0f} s (with 1.25 margin), unmargined {flash[-1] / 1.25:.0f} s')
txt = '\n'.join(ids[pick]) + '\n'
(HERE / 'rows_h74.txt').write_text(txt)
print('rows_h74.txt sha256', hashlib.sha256(txt.encode()).hexdigest())
