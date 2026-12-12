"""v21-H17 M6 참고(판정 아님): test처럼 작은 묶음에서 rel z-점수 — 각 prompt 18행을 무작위 m행 묶음으로 쪼개 rel 계산(m 2 · 3 · 6), W 0.5 · 0.25. 묶음 1행이면 z 0."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_h17 as M  # noqa: E402
import measure_m6 as M6  # noqa: E402

tr, logA, y, fold = M.load_base(); pid = tr.prompt_id.values; texts = tr.text.fillna('').astype(str).values; predA = logA.argmax(1)
S = np.load(M.OUT / 'sty_feats.npz')['S']; T = np.load(M.ROOT / 'out/v12/H10/tok_feats.npz', allow_pickle=True)['X'].astype(np.float64)
models = M.adk_heads(); res = {}
for m in (2, 3, 6):
    rs = np.random.RandomState(m); g = np.empty(len(y), dtype=object)
    for p in np.unique(pid):
        rows = rs.permutation(np.flatnonzero(pid == p))
        for s in range(0, len(rows), m): g[rows[s:s + m]] = f'{p}_{s}'
    X = np.c_[S, M.rel(S, g.astype(str)), T]
    for w in (0.5, 0.25):
        M.W = w; p_, info = M6.run(logA, y, fold, pid, X, models, texts)
        r = M.paired(y, predA, p_, pid, np.random.RandomState(0))
        res[f'm{m}_W{w}'] = {k: r[k] for k in ('delta', 'ci95', 'fix', 'brk', 'two_sd')}; M.log(f'm{m}_W{w}', res[f'm{m}_W{w}'])
(M.OUT / 'robust_m6_small.json').write_text(json.dumps(res, indent=1, default=str))
