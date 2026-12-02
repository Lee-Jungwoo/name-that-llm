"""v14-H14 S2 설계용 기준 숫자 (CPU, 설계 전). fold 0에서 V11(v9 seed 42)·S43·S44 LoRA를 비교합니다.
판정 코드가 아닙니다. S3 p0_eval.py가 같은 정의로 다시 계산합니다."""
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import balanced_accuracy_score as bas, roc_auc_score
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis_v12/H1_blend_w"))
import h1lib as H

D = H.load_base()
y, fold = D["y"], D["fold"]
deb = H.load_deb(H.DEB_PATHS["H4"], D)
L = {l: i for i, l in enumerate(H.LABELS)}
T4 = [("claude-fable-5", "glm-5.3"), ("claude-fable-5", "glm-5.3-flash"), ("glm-5.3", "glm-5.3-flash"),
      ("gemini-3.7-flash", "gemini-3.8-flash")]
f0 = np.where(fold == 0)[0]
lora = {"V11": D["lora"]}
for s in ("s43", "s44"):
    z = np.load(ROOT / f"out/v12/H4/{s}/ntl_lora_v12h4_{s}_oof.npz")
    assert (z["ids"] == D["ids"]).all()
    lora[s.upper()] = z["oof"]


def sk_pred(lo):
    B = H.Blend(D["ng"], lo, deb, y, D["folds"])
    g = B.gate(B.blend(H.W_BASE))
    return H.sinkhorn_balance(g).argmax(1)


def pair_stats(z, rows):
    out = {}
    accs, n = [], 0
    for a, b in T4:
        ia, ib = L[a], L[b]
        r = rows[np.isin(y[rows], [ia, ib])]
        d = z[r, ia] - z[r, ib]
        acc = np.mean((d > 0) == (y[r] == ia))
        auc = roc_auc_score(y[r] == ia, d)
        out[f"{a}|{b}"] = (round(float(acc), 4), round(float(auc), 4), len(r))
        accs.append(acc * len(r)); n += len(r)
    return out, sum(accs) / n


base_sk = sk_pred(D["lora"])
print("V11 SK fold0 BA", round(bas(y[f0], base_sk[f0]), 4), "SK wrong fold0", int((base_sk[f0] != y[f0]).sum()))
wrong0 = f0[base_sk[f0] != y[f0]]
for k, z in lora.items():
    ps, pooled = pair_stats(z, f0)
    sk = sk_pred(np.where((fold == 0)[:, None], z, D["lora"]))
    fix = int(((base_sk[f0] != y[f0]) & (sk[f0] == y[f0])).sum()); brk = int(((base_sk[f0] == y[f0]) & (sk[f0] != y[f0])).sum())
    print(k, "LoRA fold0 BA", round(bas(y[f0], z[f0].argmax(1)), 4), "| T4 pooled pair-acc", round(pooled, 4),
          "| mean pair AUC", round(np.mean([v[1] for v in ps.values()]), 4), ps)
    print("   LoRA-alone correct among V11 SK wrong fold0:", int((z[wrong0].argmax(1) == y[wrong0]).sum()), "/", len(wrong0),
          "| SK fold0 (LoRA fold0 swapped) BA", round(bas(y[f0], sk[f0]), 4), "fix", fix, "break", brk)
# 같은 프롬프트 짝 정확도 on train fold0 (T4)
