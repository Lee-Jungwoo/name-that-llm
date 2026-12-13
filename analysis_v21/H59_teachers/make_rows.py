"""v21-H59 rows for the PC run (fixed before results): train rows whose true label or Cq top-1/top-2 is in the target set
T = claude x5 ∪ glm x2 ∪ kimi-k3 ∪ gpt-5.5 (the two out-of-cluster borders GLM<->Claude, Kimi<->GPT-5.5).
  OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I analysis_v21/H59_teachers/make_rows.py
Writes analysis_v21/H59_teachers/rows/rows_h59.txt (ids in train.csv order)."""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent / 'H54_cqerr')); import cq_base  # noqa: E402
c = cq_base.load(); y, LABELS, ids, Cq = c['y'], c['LABELS'], c['ids'], c['Cq']
T = [i for i, l in enumerate(LABELS) if l.startswith(('claude', 'glm', 'kimi')) or l == 'gpt-5.5']
o = np.argsort(-Cq, 1); sel = np.isin(y, T) | np.isin(o[:, 0], T) | np.isin(o[:, 1], T)
print('labels T', [LABELS[i] for i in T], 'rows', int(sel.sum()), 'of', len(y), '| true in T', int(np.isin(y, T).sum()))
(HERE / 'rows').mkdir(exist_ok=True); (HERE / 'rows/rows_h59.txt').write_text('\n'.join(str(ids[i]) for i in np.flatnonzero(sel)) + '\n')
