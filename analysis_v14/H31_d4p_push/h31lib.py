"""실험 14-H31 공통 (design.md 1·3장). h31_eval.py, sim_h31.py가 import합니다. CPU만, 학습·선택 없음.

순서 (design 1.1): 게이트 → D4P → H29 → G2(군집 중심화 γ(n_c)) → Sinkhorn(지문 200개 이상) → argmax.
군 (design 3장):
  BASE      G (v11 게이트 뒤, h24lib.load_all()["G"])
  D4P       GC4 = h24lib.load_all()["GC4"] (4쌍 h19lib.C4_LIST, β 0.5, fold별 nested T)
  H29       G → H29 보정 (fold별 (k_f, a_f) = out/v14/H29/sel_d0.json SEL, S·n은 G로)
  H31       G → GC4 → H29 보정 (같은 (k_f, a_f), S·n은 GC4로)                       ← 판정군
  H29_full  G → H29 보정 (k 9, a 3.0 모든 fold)                                     (참고)
  H31_full  G → GC4_fullT (전체 OOF T, h19lib.redistribute_full) → H29 (k 9, a 3.0)   (참고)
H29 보정 Ĝ_i = X_i − a_f·S_i (n_i ≤ k_f), S_i = 같은 묶음 다른 지문 softmax(X) 합 (h29lib.correct, X = 입력 점수).
h19lib·h24lib·h29lib는 import만 하고 고치지 않습니다.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / "analysis_v14/H29_small_push", ROOT / "analysis_v14/H24_group_push", ROOT / "analysis_v14/H19_pair_wide"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from h29lib import (CLUSTER_DISTANCE, EVAL_R, K, LABELS, SINKHORN, _lsm, bas, cname, correct, eval_rng,  # noqa: E402,F401
                    fast_clusters, ka_from_json, load_all, neighbor_sum, path_lp, sinkhorn_balance, sizes)
from h19lib import BETA, C4_LIST, Selector, pname, redistribute_full, redistribute_nested  # noqa: E402,F401

OUT = ROOT / "out/v14/H31"
H29_SEL_JSON = ROOT / "out/v14/H29/sel_d0.json"
H29_SIM_CSV = ROOT / "out/v14/H29/sim_runs.csv"          # R3 기준 (ba_BASE, ba_SEL)
H29_SIM_OLD_CSV = ROOT / "out/v14/H29/sim_runs_oldseed.csv"
KA_FULL = (9, 3.0)                                       # design 1장: 커널 (k, a)_full
T_FULL_EXPECT = {"gem": 2.0, "glm": 1.5, "fg53": 1.5, "fgfl": 1.5}   # design 1장 (H19 R4 로그 42행)
C4_NAMES = ("gem", "glm", "fg53", "fgfl")                # C4_LIST 순서 (h19lib.C4_PAIRS)
ARMS = ["BASE", "D4P", "H29", "H31", "H29_full", "H31_full"]
# 차이 줄 (design 4.1): (군, 기준)
DIFFS = [("H31", "BASE"), ("D4P", "BASE"), ("H29", "BASE"), ("H31", "H29"), ("H31", "D4P"),
         ("H29_full", "BASE"), ("H31_full", "BASE"), ("H31_full", "H29_full")]
TARGET_LABELS = ["gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash", "claude-fable-5"]   # 목표 4쌍의 라벨


def load_sel_picks(path=H29_SEL_JSON):
    """H29 nested (k_f, a_f) 5개 = sel_d0.json picks.SEL (다시 고르지 않음)."""
    d = json.loads(path.read_text(encoding="utf-8"))
    return [ka_from_json(v) for v in d["picks"]["SEL"]], ka_from_json(d["full_SEL"])


def load_inputs(log=print):
    """반환 dict: load_all()의 것 + v4, GC4F(전체 OOF T), T_full [(쌍, T)], PICKS(5개 (k, a)), FULL_SEL."""
    X = load_all()
    G, y, fold = X["G"], X["y"], X["fold"]
    v4f = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    assert (v4f["y"] == y).all() and (v4f["fold"] == fold).all()
    v4 = v4f["lora_oof"]
    # 전체 OOF T: h24lib.load_all과 같은 Selector(같은 _lsm G, pk = SK(G) argmax), 4쌍 고정, 모든 행
    sel = Selector(G, sinkhorn_balance(G, SINKHORN["rho"], SINKHORN["n_iter"], SINKHORN["damping"]).argmax(1), v4, y)
    T_full = sel.fixed(C4_LIST, np.ones(len(y), bool))
    GC4F = redistribute_full(G, v4, T_full, BETA)
    picks, full_sel = load_sel_picks()
    X.update(v4=v4, GC4F=GC4F, T_full=T_full, PICKS=picks, FULL_SEL=full_sel)
    return X


def t_full_ok(T_full):
    got = {n: float(T) for n, (_, T) in zip(C4_NAMES, T_full)}
    return got == T_FULL_EXPECT, got


def corrected(arms, Gs, GC4s, GC4Fs, fs, cl, PICKS, zero_a=False):
    """한 표본의 군별 보정 뒤 점수 Ĝ (G2 앞). Gs·GC4s·GC4Fs = 표본 행의 G·GC4·GC4F (src 지문), fs = src 지문의 fold,
    cl = 추정 묶음(merge 뒤). zero_a면 H29 단계의 a를 모두 0으로(selftest R5)."""
    n = sizes(cl)
    out = {}
    S_G = S_C = S_F = None
    for a in arms:
        if a == "BASE":
            out[a] = Gs
        elif a == "D4P":
            out[a] = GC4s
        elif a in ("H29", "H29_full"):
            if S_G is None:
                S_G = neighbor_sum(Gs, cl)
            out[a] = correct(Gs, cl, fs, PICKS if a == "H29" else [KA_FULL] * 5, S=S_G, n=n, zero_a=zero_a)
        elif a == "H31":
            if S_C is None:
                S_C = neighbor_sum(GC4s, cl)          # S·n은 D4P 뒤 점수로 (design 1.1)
            out[a] = correct(GC4s, cl, fs, PICKS, S=S_C, n=n, zero_a=zero_a)
        elif a == "H31_full":
            if S_F is None:
                S_F = neighbor_sum(GC4Fs, cl)
            out[a] = correct(GC4Fs, cl, fs, [KA_FULL] * 5, S=S_F, n=n, zero_a=zero_a)
        else:
            raise KeyError(a)
    return out


def arm_preds(arms, Gs, GC4s, GC4Fs, fs, cl, PICKS, zero_a=False, g2=True):
    """군별 test 경로 예측: Ĝ → G2(g2일 때) → Sinkhorn(200 이상) → argmax. 반환 preds, Ĝ."""
    Gh = corrected(arms, Gs, GC4s, GC4Fs, fs, cl, PICKS, zero_a=zero_a)
    preds = {a: path_lp(Gh[a], cl, g2=g2).argmax(1) for a in arms}
    return preds, Gh
