"""v21-H2 P0: pick the 900 train rows V1 would read (top GLM-5.3 + Flash mass under the v11 SK prior, ntl_eval Base,
same as v20-H5 refit_heads.prior), in priority order. Writes rows_900.json (ids in order + est. rows) for the kernels."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import log_softmax
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/eval"))
import ntl_eval as ne
N = 900
B = ne.Base()
T = {k: B.best_t(v) for k, v in B.raw.items()}
L = {k: ne.lsm(v, T[k]) for k, v in B.raw.items()}
r0 = B.run(L, ne.FIXED)
zl = log_softmax(ne.sinkhorn_balance(r0["gate_lp"], **ne.SK), 1)
G53, GF = ne.LABELS.index("glm-5.3"), ne.LABELS.index("glm-5.3-flash")
mass = np.exp(zl[:, [G53, GF]]).sum(1)
order = np.argsort(-mass, kind="stable")[:N]
ids = [str(B.ids[i]) for i in order]
tr = pd.read_csv(ROOT / "data/name-that-llm/train.csv", dtype={"id": str}).set_index("id").loc[ids]
rows_est = np.minimum(tr.text.fillna("").str.len().to_numpy() * 0.19383936500423704 * 1.05, 160) + 30   # v1_stage rows_i
glm = tr.model.isin(["glm-5.3", "glm-5.3-flash"]).to_numpy()
all_glm = np.isin(B.y, [G53, GF]).sum()
out = dict(n=N, ids=ids, mass_threshold=float(mass[order[-1]]), est_rows=float(rows_est.sum()), n_glm_true=int(glm.sum()),
           glm_true_total=int(all_glm), n_prompts=int(tr.prompt_id.nunique()), sk_prior_ba=float(ne.wba(B.y, r0["sk"])))
Path(sys.argv[1]).write_text(json.dumps(out))
print({k: v for k, v in out.items() if k != "ids"})
