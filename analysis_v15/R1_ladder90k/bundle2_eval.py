"""재는 일 v15-R1 (다): 묶음 B2 구성끼리의 paired 비교와 겹침 (design.md 6.4절). CPU, 몇 초.

구성별 SK 예측은 tools/eval/ntl_eval.py --save가 남긴 npz(out/v15/R1/bundle2/)를 읽습니다. bootstrap은 도구의 Base.delta 그대로입니다.
사용: .venv/bin/python -I -W ignore analysis_v15/R1_ladder90k/bundle2_eval.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/eval"))
import ntl_eval as E  # noqa: E402

O = ROOT / "out/v15/R1/bundle2"
NAMES = {"h12": "H12 교체만", "x": "H22avg X 슬롯만", "b1": "B1 = H12 + X", "c1": "① 8B 더하기 단독 (nested)", "c2": "② H12 + 8B (nested)",
         "c3": "③ B2 = H12 + 8B + X (nested)", "v4": "대조: v4 4B 더하기 단독 (nested)", "c3_ctl": "대조: H12 + v4 4B + X (nested)"}
B = E.Base()
y = B.y
P = {}
for k in NAMES:
    z = np.load(O / f"{k}.npz", allow_pickle=True)
    assert (z["ids"] == B.ids).all() and (z["y"] == y).all()
    P[k] = z["sk"]
    base = z["sk_base"]
P["V11"] = base
NAMES["V11"] = "V11"


def comp(b, a, note=""):
    pb, pa = P[b], P[a]
    d, lo, hi, p = B.delta(pb, pa)
    fix, brk = int(((pa != y) & (pb == y)).sum()), int(((pa == y) & (pb != y)).sum())
    nf = sum(E.wba(y[t], pb[t]) > E.wba(y[t], pa[t]) for _, t in B.folds)
    E.log(f"  {NAMES[b]} − {NAMES[a]}: SK {E.wba(y, pb):.4f} − {E.wba(y, pa):.4f} = Δ {d:+.4f} ({d:+.6f}) [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f} | "
          f"Δ>0 fold {nf}/5 | 고침 {fix} / 망침 {brk} | f {(fix + brk) / B.n:.4f}{' (잡음 안)' if d < E.ADOPT else ''}{note}")
    return d, lo, hi, p, fix, brk


E.log("== 1. 대 V11 (도구 로그의 값과 같아야 함)")
r = {k: comp(k, "V11") for k in ("h12", "x", "b1", "c1", "c2", "c3", "v4", "c3_ctl")}
E.log("\n== 2. 구성 사이 (paired)")
comp("c3", "b1", "  ← 8B가 B1 위에 더하는 몫")
comp("c3", "c2", "  ← X 슬롯이 ② 위에 더하는 몫")
comp("c2", "h12", "  ← 8B가 H12 교체 위에 더하는 몫")
comp("c2", "c1", "  ← H12 교체가 8B 더하기 위에 더하는 몫")
comp("c3", "c1")
comp("c3", "x")
comp("c3", "c3_ctl", "  ← 대조: 8B 대신 v4 4B를 더한 구성과의 차이")
comp("c3_ctl", "b1", "  ← 대조: v4 4B가 B1 위에 더하는 몫")
E.log("\n== 3. 겹침 = Δ③ − (Δ[H12 교체만] + Δ[X 슬롯만] + Δ[8B 단독 nested])  (음수면 겹침)")
w = B.boot_counts[:, B.pidx].astype(float)
ba = lambda k, ww=None: E.wba(y, P[k], ww)
f3 = lambda ww=None: (ba("c3", ww) - ba("V11", ww)) - sum(ba(k, ww) - ba("V11", ww) for k in ("h12", "x", "c1"))
bs = np.array([f3(c) for c in w])
E.log(f"  {r['c3'][0]:+.6f} − ({r['h12'][0]:+.6f} + {r['x'][0]:+.6f} + {r['c1'][0]:+.6f}) = {f3():+.4f} ({f3():+.6f}) "
      f"[{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}] P(> 0) {np.mean(bs > 0):.3f}")
f2 = lambda ww=None: (ba("c3", ww) - ba("V11", ww)) - (ba("b1", ww) - ba("V11", ww)) - (ba("c1", ww) - ba("V11", ww))
bs = np.array([f2(c) for c in w])
E.log(f"  B1과 8B 사이만: Δ③ − (ΔB1 + Δ8B) = {f2():+.4f} ({f2():+.6f}) [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}] P(> 0) {np.mean(bs > 0):.3f}")
d, lo = r["c3"][0], r["c3"][1]
E.log("\n== 판정 입력 (판정은 S1, design.md 6.4절; 작은 묶음 경로는 logs/c_3_b2.log)")
E.log(f"  ③ SK Δ {d:+.4f} ≥ +{E.ADOPT}: {d >= E.ADOPT} | 구간 아래 끝 {lo:+.4f} > 0: {lo > 0}")
E.log("### BUNDLE2 끝")
