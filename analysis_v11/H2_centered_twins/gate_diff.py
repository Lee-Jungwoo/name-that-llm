"""verify_v11_H2.py full 뒤 진단: 노트북의 블렌드·게이트 셀(v10 그대로)과 실험 평가(h2common.Eval.gated)의
게이트 뒤 점수 차이. 노트북 M3 0.6624 대 실험 0.6620의 원인을 봅니다. out/v11/H2/local/verify_ckpt.npz 필요 (fit 없음, 가벼움).
사용: .venv/bin/python -I -W ignore analysis_v11/H2_centered_twins/gate_diff.py > analysis_v11/H2_centered_twins/logs/gate_diff.log
"""
import sys, json, os; sys.path.insert(0, "analysis_v11/H2_centered_twins")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
from sklearn.metrics import balanced_accuracy_score as bas
import h2common as H
nb = json.load(open("name_that_llm_v11_H2.ipynb"))
codes = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
find = lambda p: next(s for s in codes if s.startswith(p))
os.environ["NTL_CFG"] = "{}"; os.environ["NTL_WORK"] = "out/v11/H2/local"
G = {"__name__": "x"}; exec(find("import gc, glob"), G)
v4 = np.load("analysis_v4/oof_v4.npz", allow_pickle=True); z = np.load("analysis_v10/oof_v10.npz", allow_pickle=True)
ck = np.load("out/v11/H2/local/verify_ckpt.npz")
G.update(y=v4["y"], train=pd.read_csv("data/name-that-llm/train.csv"), cv_folds=[(np.where(v4["fold"] != k)[0], np.where(v4["fold"] == k)[0]) for k in range(5)],
         oof_ng=ck["oof_ng"], ng_test=ck["ng_test"], lora_oof=z["lora_logits"], deb_oof=z["deb_logits"], lora_test=z["lora_logits"][:3], deb_test=z["deb_logits"][:3])
G["test"] = G["train"].iloc[:3]; G["holdout_idx"] = G["cv_folds"][0][1]
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    exec(find("import itertools"), G); exec(find("from scipy.special import log_softmax"), G)
nb_out = G["eval_lp"]
E = H.Eval(); _, ex_out = E.gated(ck["oof_ng"])
cl = np.load("out/v11/H2/clusters.npy"); y = E.y
print("gate out max diff", np.abs(nb_out - ex_out).max(), "argmax diff", (nb_out.argmax(1) != ex_out.argmax(1)).sum())
for nm, o in (("notebook", nb_out), ("experiment", ex_out)):
    print(nm, "M2", round(bas(y, o.argmax(1)), 4), "M3", round(bas(y, H.center_by_cluster(o, cl, 0.5).argmax(1)), 4))
d = nb_out - ex_out; print("row-constant part of diff? std across cols max", (d - d.mean(1, keepdims=True)).std(1).max(), "mean abs", np.abs(d).mean())
L = ck["oof_ng"]
print("T ng: notebook", G["T_NG"], "experiment", E.best_t(L), "| T lora nb", G["T_LORA"], "exp", E.best_t(z["lora_logits"]), "| T deb nb", G["T_DEB"], "exp", E.best_t(z["deb_logits"]))
nll = lambda t: -E.lsm(L, t)[np.arange(len(y)), y].mean()
print("NLL by T:", {t: round(float(nll(t)), 6) for t in (0.5, 0.75, 1, 1.5)})
pre_nb = G["eval_lp_pre"]; Lx = {"ng": E.lsm(L, E.best_t(L)), **E.L_other}
pre_ex = sum(H.FIXED[k] * Lx[k] for k in H.FIXED)
print("blend before gate max diff", np.abs(pre_nb - pre_ex).max())
