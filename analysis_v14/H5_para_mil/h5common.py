"""실험 14-H5 평가 공통 (p0_eval.py, h5_eval.py가 import). CPU만.
(analysis_v14/H15_charlm/h15common.py를 복사해 입력(MIL OOF), 변형 이름, T를 맞추는 행(P0: fold 0 행만, 설계 3.3)만 바꿨습니다. 원본은 고치지 않았습니다.)

- load_mil: out/v14/H5/ntl_mil_v14h5_oof.npz(글 점수 z 등)를 읽고 ids·y·fold를 기준과 맞춰 봅니다.
  selftest면 MIL 자리에 v9 4B 로짓(analysis_v10/oof_v10.npz lora_logits) 사본을 넣습니다.
- mix_stats: S2 기준 계산(H15 s2_ref.py, design.md 2.2절)과 같은 식. T = best_t(z[T_rows]) (T_rows 없으면 전체 OOF), L = lsm(z / T),
  (a) fold 0 행만 0.9 · V11 블렌드 + 0.1 · L, 나머지 V11 -> 게이트 -> Sinkhorn(2,699행) -> fold 0 행에서 V11 SK와 비교 (P0-4),
  (b) 전체 행 섞음 -> 전체 SK BA Δ와 바뀐 / 고침 / 망침.
"""
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
import sys  # noqa: E402
sys.path.insert(0, str(ROOT / "analysis_v12/H1_blend_w"))
from h1lib import LABELS, bas, best_t, lsm, sinkhorn_balance  # noqa: E402

OUT = ROOT / "out/v14/H5"
OOF_PATH = OUT / "ntl_mil_v14h5_oof.npz"
L2I = {l: i for i, l in enumerate(LABELS)}
TARGET = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
          ("claude-fable-5", "glm-5.3")]
W_ADD = 0.10
# 설계 2.2절 표 / 6.3절 R4 (실행 전 고정): fold 0 단독 BA, V11 SK 오답 200개 중 단독 정답, (a) 고침, (a) 망침, (b) 전체 SK Δ
R4_REF = {"D10": (0.5426, 40, 2, 4, -0.0004), "NG10": (0.4796, 35, 1, 5, -0.0044)}
VARIANTS = [("oof", "H5"), ("oof_mean", "H5mean"), ("oof_max", "H5max"), ("oof_lr", "H5lr")]


def mtime(p):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(Path(p).stat().st_mtime))


def train_m():
    """train 지문의 창 수 (seg.split_windows, 설계 3.1). selftest에서도 같은 값을 씁니다."""
    import pandas as pd
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from seg import split_windows
    t = pd.read_csv(ROOT / "data/name-that-llm/train.csv").text.astype(str)
    return np.array([len(split_windows(x)) for x in t])


def load_mil(D, oof_path=OOF_PATH, selftest=False, need=("oof", "oof_mean", "oof_max"), log=print):
    """돌려주는 값: {키: 글 점수 [N × 18] float64}, npz 전체(dict, selftest면 None)."""
    if selftest:
        z = {k: D["lora"].astype(np.float64).copy() for k in need}
        log("  selftest: MIL 자리(z·변형 모두) = analysis_v10/oof_v10.npz lora_logits 사본 (v9 4B, 가짜 입력)")
        return z, None
    zf = np.load(oof_path)
    same = dict(ids=bool((zf["ids"].astype(str) == D["ids"].astype(str)).all()), y=bool((zf["y"] == D["y"]).all()),
                fold=bool((zf["fold"] == D["fold"]).all()))
    assert all(same.values()), f"MIL OOF: ids·y·fold가 기준과 다릅니다 {same}"
    log(f"  MIL OOF: {oof_path} | 키 {sorted(zf.files)} | 수정 시각 {mtime(oof_path)} | ids·y·fold 기준과 같음 | 완료 fold {zf['done'].tolist()}")
    rows = zf["rows"]
    z = {k: zf[k].astype(np.float64) for k in need}
    for k, v in z.items():
        assert v.shape == (len(D["y"]), len(LABELS)) and np.isfinite(v[rows]).all(), k
    return z, {k: zf[k] for k in zf.files}


def fb(p, sk, y, rows):
    ch = rows & (p != sk)
    return int(ch.sum()), int((ch & (p == y)).sum()), int((ch & (sk == y)).sum())


def mix_stats(b, BL, sk, y, f0, z, full=True, T_rows=None):
    """H15 s2_ref.py와 같은 계산. f0 = fold 0 불 마스크. T_rows: T를 맞출 행(설계 3.3: P0는 fold 0 행만), None이면 전체."""
    z = z.astype(float)
    T = best_t(z, y) if T_rows is None else best_t(z[T_rows], y[T_rows])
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
    """R4: D10·NG10의 fold 0 단독 BA, 고침 수, (a) 고침 / 망침, (b) 전체 SK Δ = 설계 2.2절 표 (T는 전체 OOF로 맞춤, H15 s2_ref와 같음)."""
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
