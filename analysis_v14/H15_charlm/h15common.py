"""실험 14-H15 평가 공통 (p0_eval.py, h15_eval.py가 import). CPU만.

- load_lm: out/v14/H15/ntl_charlm_v14h15_oof.npz(보정 로짓)와 lm_scores.npz(원점수 S)를 읽고 ids·y·fold를 기준과 맞춰 봅니다.
  selftest면 LM 자리에 v9 4B 로짓(analysis_v10/oof_v10.npz lora_logits) 사본을 넣습니다(원점수 S = 로짓 / 100이라 100 · (s_a − s_b) = 로짓 a − b).
- mix_stats: S2 기준 계산 s2_ref.py(design.md 2.2절)와 같은 식. T = best_t(전체 OOF), L = lsm(z / T),
  (a) fold 0 행만 0.9 · V11 블렌드 + 0.1 · L, 나머지 V11 -> 게이트 -> Sinkhorn(2,699행) -> fold 0 행에서 V11 SK와 비교 (P0-3),
  (b) 전체 행 섞음 -> 전체 SK BA Δ와 바뀐 / 고침 / 망침.
"""
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
import sys  # noqa: E402
sys.path.insert(0, str(ROOT / "analysis_v12/H1_blend_w"))
from h1lib import LABELS, bas, best_t, lsm, sinkhorn_balance  # noqa: E402

OUT = ROOT / "out/v14/H15"
OOF_PATH = OUT / "ntl_charlm_v14h15_oof.npz"
SCORES_PATH = OUT / "lm_scores.npz"
L2I = {l: i for i, l in enumerate(LABELS)}
TARGET = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
          ("claude-fable-5", "glm-5.3")]
W_ADD = 0.10
# 설계 2.2절 표 / 6.3절 R4 (실행 전 고정): fold 0 단독 BA, V11 SK 오답 200개 중 단독 정답, (a) 고침, (a) 망침, (b) 전체 SK Δ
R4_REF = {"D10": (0.5426, 40, 2, 4, -0.0004), "NG10": (0.4796, 35, 1, 5, -0.0044)}
VARIANTS = [("oof", "H15"), ("oof_r", "H15r"), ("oof_n4", "H15-n4"), ("oof_n5", "H15-n5"), ("oof_n7", "H15-n7")]


def mtime(p):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(Path(p).stat().st_mtime))


def load_lm(D, oof_path=OOF_PATH, scores_path=SCORES_PATH, selftest=False, need=("oof", "oof_r", "oof_n4", "oof_n5", "oof_n7"),
            log=print):
    """돌려주는 값: {키: 로짓 [N × 18] float64}, {키: 원점수 S [N × 18]}."""
    if selftest:
        z = {k: D["lora"].astype(np.float64).copy() for k in need}
        s = {k: D["lora"].astype(np.float64) / 100.0 for k in ("S_n6", "S_n6_s", "S_n4", "S_n5", "S_n7")}
        log("  selftest: LM 자리(보정 로짓·변형 모두) = analysis_v10/oof_v10.npz lora_logits 사본 (v9 4B), 원점수 S = 로짓 / 100 (가짜 입력)")
        return z, s
    zf, sf = np.load(oof_path), np.load(scores_path)
    for name, f in (("보정 OOF", zf), ("원점수", sf)):
        same = dict(ids=bool((f["ids"].astype(str) == D["ids"].astype(str)).all()), y=bool((f["y"] == D["y"]).all()),
                    fold=bool((f["fold"] == D["fold"]).all()))
        assert all(same.values()), f"{name}: ids·y·fold가 기준과 다릅니다 {same}"
    log(f"  보정 OOF: {oof_path} | 키 {sorted(zf.files)} | 수정 시각 {mtime(oof_path)} | ids·y·fold 기준과 같음")
    log(f"  원점수: {scores_path} | 키 {sorted(sf.files)} | 수정 시각 {mtime(scores_path)}")
    z = {k: zf[k].astype(np.float64) for k in need}
    s = {k: sf[k].astype(np.float64) for k in sf.files if k.startswith("S_")}
    for k, v in list(z.items()) + list(s.items()):
        assert v.shape == (len(D["y"]), len(LABELS)) and np.isfinite(v).all(), k
    return z, s


def fb(p, sk, y, rows):
    ch = rows & (p != sk)
    return int(ch.sum()), int((ch & (p == y)).sum()), int((ch & (sk == y)).sum())


def mix_stats(b, BL, sk, y, f0, z, full=True):
    """s2_ref.py와 같은 계산. f0 = fold 0 불 마스크."""
    z = z.astype(float)
    T = best_t(z, y)
    L = lsm(z, T)
    p1 = L.argmax(1)
    w0 = f0 & (sk != y)
    r = dict(T=T, L=L, single=bas(y[f0], p1[f0]), fix=int((w0 & (p1 == y)).sum()))
    mixall = 0.9 * BL + 0.1 * L
    mix0 = np.where(f0[:, None], mixall, BL)
    pa = sinkhorn_balance(b.gate(mix0)).argmax(1)
    r["a_d"] = bas(y[f0], pa[f0]) - bas(y[f0], sk[f0])
    r["a_fb"] = fb(pa, sk, y, f0)
    if full:
        pb = sinkhorn_balance(b.gate(mixall)).argmax(1)
        r["b_d"] = bas(y, pb) - bas(y, sk)
        r["b_fb"] = fb(pb, sk, y, np.ones_like(f0))
        r["b_fb0"] = fb(pb, sk, y, f0)
    return r


def r4_check(b, BL, sk, y, f0, ADD, log, tol=0.0005):
    """R4: D10·NG10의 fold 0 단독 BA, 고침 수, (a) 고침 / 망침, (b) 전체 SK Δ = 설계 2.2절 표."""
    ok = True
    for name in ("D10", "NG10"):
        r = mix_stats(b, BL, sk, y, f0, ADD[name])
        mine = (round(r["single"], 4), r["fix"], r["a_fb"][1], r["a_fb"][2], r["b_d"])
        ref = R4_REF[name]
        good = mine[:4] == ref[:4] and abs(mine[4] - ref[4]) <= tol
        ok &= good
        log(f"  R4 {name}: T {r['T']} | fold 0 단독 BA {mine[0]:.4f}, V11 SK 오답 중 단독 정답 {mine[1]}, (a) fold 0만 섞은 SK BA Δ {r['a_d']:+.4f} "
            f"바뀐/고침/망침 {r['a_fb']}, (b) 전체 섞은 SK Δ {r['b_d']:+.4f} 바뀐/고침/망침 {r['b_fb']} (fold 0 {r['b_fb0']}) | "
            f"기대 {ref[0]} / {ref[1]} / {ref[2]}·{ref[3]} / {ref[4]:+.4f} -> {'맞음' if good else '틀림'}")
    return ok
