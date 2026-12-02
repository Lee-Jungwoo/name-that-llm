# S2 기준 숫자 (v14-H18 design.md 2.2절): 주제 끌림 지표를 기존 분기 단독에서 잽니다.
# (1) TP (v11-H8 정의를 분기 단독에 적용): v11-H8 D3 집합(fold k 검증 행 중 τ 0.7·cap 0.5로 고른 sel, 정답 라벨, w 4)을
#     학습에 넣기 전(BASE)과 뒤(D3)에, 나머지 행 R(검증 행 − sel) 중 분기 단독 argmax가 같은 프롬프트 sel 행 라벨 중 하나인 비율.
#     끌림 ΔTP = TP(D3) − TP(BASE). v8 n-gram은 out/v11/H8/scores.npz의 ng_BASE·ng_D3, 게이트 뒤는 G_BASE·G_D3.
# (2) SPR (같은 프롬프트 같은 예측 비율): 같은 프롬프트·다른 정답 라벨 지문 짝 중 분기 단독 argmax가 같은 짝의 비율.
#     주제(프롬프트)에 끌리는 분기일수록 큽니다. 무작위 예측이면 약 1/18.
import sys, numpy as np
sys.path.insert(0, "analysis_v12/H1_blend_w")
from h1lib import load_base, load_deb, DEB_PATHS, bas
D = load_base(); y, fold, pid = D["y"], D["fold"], D["pid"]
deb = load_deb(DEB_PATHS["H4"], D)
v4 = np.load("analysis_v4/oof_v4.npz", allow_pickle=True)["lora_oof"]
S = np.load("out/v11/H8/scores.npz", allow_pickle=True)
d3 = np.load("out/v11/H8/ngram_oof_D3.npz", allow_pickle=True)
assert (S["y"] == y).all() and (S["fold"] == fold).all()
sel, selfold, pl = d3["sel"], d3["sel_fold"], d3["pl_label"]
assert (pl == y[sel]).all(), "D3 라벨은 정답이어야 함"
n5 = np.load("out/pool/ngram_oof_n5000_bal.npz")["oof_ng"]
print("ng_BASE == n5000_bal argmax 일치율", (S["ng_BASE"].argmax(1) == n5.argmax(1)).mean(),
      "| ng_BASE == v10 ng argmax 일치율", (S["ng_BASE"].argmax(1) == D["ng"].argmax(1)).mean())
insel = np.zeros(len(y), bool); insel[sel] = True
L = {}  # 프롬프트 -> sel 행 라벨 집합
for i in sel:
    L.setdefault(pid[i], set()).add(int(y[i]))
def tp(pred, rows):
    R = rows & ~insel & np.array([p in L for p in pid])
    hit = np.array([pred[i] in L[pid[i]] for i in np.where(R)[0]])
    return hit.mean(), int(R.sum())
for name, rows in (("fold 0", fold == 0), ("전체", np.ones(len(y), bool))):
    for k, a, b in (("v8 n-gram 단독", S["ng_BASE"], S["ng_D3"]), ("게이트 뒤", S["G_BASE"], S["G_D3"])):
        t0, n = tp(a.argmax(1), rows); t1, _ = tp(b.argmax(1), rows)
        print(f"TP {name:6s} {k:14s}: R {n}행, BASE {t0:.4f} -> D3 {t1:.4f}, ΔTP {t1 - t0:+.4f}")
    print(f"  {name} sel 행 {int((insel & rows).sum())}")
def spr(pred, rows):
    idx = np.where(rows)[0]; same = tot = 0
    for p in np.unique(pid[idx]):
        g = idx[pid[idx] == p]
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                if y[g[i]] != y[g[j]]:
                    tot += 1; same += pred[g[i]] == pred[g[j]]
    return same / tot, tot
ARMS = {"v8 n-gram": D["ng"], "v9 4B": D["lora"], "DeBERTa H4": deb, "v4 4B": v4}
for name, rows in (("fold 0", fold == 0), ("전체", np.ones(len(y), bool))):
    for k, z in ARMS.items():
        s, tot = spr(z.argmax(1), rows)
        print(f"SPR {name:6s} {k:11s}: {s:.4f} (짝 {tot}), 단독 BA {bas(y[rows], z[rows].argmax(1)):.4f}")
    yp = np.random.default_rng(0).permutation(y[rows])
    pr = y.copy(); pr[rows] = yp
    print(f"SPR {name:6s} 정답 섞음(무작위 기준): {spr(pr, rows)[0]:.4f}")
