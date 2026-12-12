"""v21-H17 M6 견고성(참고, 판정 아님; M6 결과 뒤): W ∈ {0.25, 0.5, 1.0}, adisak SGD 시드 1, rel 뺀 판(test prompt 묶음 없이: adk + sty + tok)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_h17 as M  # noqa: E402
import measure_m6 as M6  # noqa: E402
from scipy.sparse import hstack  # noqa: E402
from sklearn.linear_model import SGDClassifier  # noqa: E402

tr, logA, y, fold = M.load_base(); pid = tr.prompt_id.values; texts = tr.text.fillna('').astype(str).values; predA = logA.argmax(1)
S = np.load(M.OUT / 'sty_feats.npz')['S']; T = np.load(M.ROOT / 'out/v12/H10/tok_feats.npz', allow_pickle=True)['X'].astype(np.float64)
models = M.adk_heads()
res = {}
for w in (0.25, 0.5, 1.0):
    M.W = w
    for nm, X in (('adk_rt', np.c_[S, M.rel(S, pid), T]), ('adk_st_norel', np.c_[S, T])):
        if nm == 'adk_st_norel' and w != 0.5: continue
        p, info = M6.run(logA, y, fold, pid, X, models, texts)
        r = M.paired(y, predA, p, pid, np.random.RandomState(0)); r['fam'] = M.fam_breakdown(y, predA, p)
        r['skipped'] = {f: sum(not i['applied'] for i in v) for f, v in info.items()}
        res[f'{nm}_W{w}'] = {k: r[k] for k in ('delta', 'ci95', 'fix', 'brk', 'two_sd', 'fam', 'skipped')}; M.log(f'{nm}_W{w}', res[f'{nm}_W{w}'])
# adisak SGD 시드 1
M.W = 0.5
import pandas as pd
ad = pd.read_parquet(M.ROOT / 'out/v20/H18/ds/rows_h18_adisak.parquet', columns=['text', 'model'])
m2 = {}
for fam, (vc, vw, clf) in models.items():
    names = [M.LABELS[c] for c in M.FAMS[fam]]; d = ad[ad.model.isin(names)]; yy = d.model.map({n: i for i, n in enumerate(names)}).values
    Xa = hstack([vc.transform(d.text.values), vw.transform(d.text.values)]).tocsr()
    m2[fam] = (vc, vw, SGDClassifier(loss='log_loss', alpha=2e-6, class_weight='balanced', max_iter=15, tol=None, random_state=1).fit(Xa, yy))
p, info = M6.run(logA, y, fold, pid, np.c_[S, M.rel(S, pid), T], m2, texts)
r = M.paired(y, predA, p, pid, np.random.RandomState(0)); res['adk_rt_sgdseed1'] = {k: r[k] for k in ('delta', 'ci95', 'fix', 'brk', 'two_sd')}; M.log('sgdseed1', res['adk_rt_sgdseed1'])
(M.OUT / 'robust_m6.json').write_text(json.dumps(res, indent=1, default=str, ensure_ascii=False))
