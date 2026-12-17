"""v24-H5 optional P0 (not a submission gate): Cq proxy (v21-H54) + den42pin refine(), Residual fit on train folds != k
(a) alone vs (b) + pool v22 family rows from the exact kernel sampler (resext_block.py). Held-out fold rows only.
Reports 18-way BA, within-family BA of refine() output, and the LR evidence's own within-family BA, per family.
    out/venv_torch/venv/bin/python analysis_v24/H5_resext/p0_h5.py <pool.parquet> | tee analysis_v24/H5_resext/logs/p0_h5.log
"""
import json, sys, time
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as bas
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis_v21/H54_cqerr"))
import cq_base  # noqa: E402

nb = json.loads((ROOT / "analysis_v23/H4_pinned/kernel_den42pin/ntl-v23-h4-den42pin.ipynb").read_text())
cell = next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and "".join(c["source"]).startswith("%%writefile pngy_residual.py"))
PN = {}; exec(cell.split("\n", 1)[1], PN)
blk = (HERE / "resext_block.py").read_text(); RX = {}; exec(blk[: blk.index("_RX_POOL = ")], RX)

b = cq_base.load(); L, y, fold, Cq, tr = b["LABELS"], b["y"], b["fold"], b["Cq"], b["tr"]
labels = sorted(L); perm = [L.index(l) for l in labels]           # den42pin works in sorted-label order
Z = Cq[:, perm]; Y = np.array([labels.index(L[i]) for i in y]); ytxt = np.asarray(labels)[Y]
texts = tr.text.fillna("").astype(str).tolist()
t0 = time.time()
etxt, emod, stat = RX["_resext_rows"](sys.argv[1], texts, [], labels)
print("sampler", json.dumps(stat), f"{time.time() - t0:.0f}s", flush=True)
t0 = time.time(); Xt = PN["features"](texts); Xe = PN["features"](etxt); emod = np.asarray(emod, dtype=object)
print(f"features train {len(Xt)} + ext {len(Xe)} rows: {time.time() - t0:.0f}s", flush=True)
fams = PN["family_columns"](labels); fnames = ("claude", "gpt", "gemini", "glm")

def evidence(k, ext):
    ev = np.ones((len(Y), len(labels)))
    for cols in fams:
        names = np.asarray(labels)[cols]
        a = (fold != k) & np.isin(ytxt, names); X, T = Xt[a], ytxt[a]
        if ext:
            e = np.isin(emod, names); X, T = np.r_[X, Xe[e]], np.r_[T, emod[e]]
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.03, max_iter=500, class_weight="balanced", random_state=166)).fit(X, T)
        p = m.predict_proba(Xt[fold == k])
        for j, lab in enumerate(m.classes_): ev[fold == k, labels.index(lab)] = p[:, j]
    return ev

EV = {"a": np.ones((len(Y), len(labels))), "b": np.ones((len(Y), len(labels)))}
t0 = time.time()
for k in np.unique(fold):
    for arm, ext in (("a", False), ("b", True)):
        e = evidence(k, ext); EV[arm][fold == k] = e[fold == k]
    print(f"fold {k} done {time.time() - t0:.0f}s", flush=True)
R = {"none": Z, "a": PN["refine"](Z, EV["a"], fams), "b": PN["refine"](Z, EV["b"], fams)}
wba = lambda P: bas(Y, P.argmax(1))
def fam_ba(P, cols):
    r = np.isin(Y, cols); return bas(Y[r], np.asarray(cols)[P[r][:, cols].argmax(1)])
print("\n| arm | 18-way BA | " + " | ".join(f"{f} in-family BA (refine)" for f in fnames) + " | " + " | ".join(f"{f} LR evidence BA" for f in fnames) + " |")
print("|---|---|" + "---|" * 8)
for arm, P in R.items():
    row = [f"{wba(P):.4f}"] + [f"{fam_ba(P, c):.4f}" for c in fams]
    row += ["—"] * 4 if arm == "none" else [f"{fam_ba(np.log(EV[arm]), c):.4f}" for c in fams]
    print(f"| {arm} | " + " | ".join(row) + " |")
rng = np.random.default_rng(0); n = len(Y); ca, cb = R["a"].argmax(1) == Y, R["b"].argmax(1) == Y
d = []
for _ in range(2000):
    i = rng.integers(0, n, n); d.append(bas(Y[i], R["b"].argmax(1)[i]) - bas(Y[i], R["a"].argmax(1)[i]))
print(f"\n18-way BA b - a = {wba(R['b']) - wba(R['a']):+.4f}  95% [{np.quantile(d, .025):+.4f}, {np.quantile(d, .975):+.4f}]  "
      f"fixed {int((cb & ~ca).sum())} / broken {int((ca & ~cb).sum())};  a - none = {wba(R['a']) - wba(R['none']):+.4f}")
worst = min(fam_ba(R["b"], c) - fam_ba(R["a"], c) for c in fams)
print(f"min in-family BA delta (b - a) = {worst:+.4f} -> " + ("BUILD-BUG SUSPECT (< -0.02): ask S1" if worst < -0.02 else "no build-bug sign (>= -0.02)"))
print("P0_H5 DONE")
