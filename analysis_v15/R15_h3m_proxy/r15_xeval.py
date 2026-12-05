"""재는 일 v15-R15 design.md 4.4 (analysis_v15/H3n_kernel/h3n_xeval.py 사본, 기본 입력·출력 경로만 out/v15/R15/eval; 입력 h3k_proxy.npz는 r15_eval.py가 서버에서 만든 것).
원문 설명: v15-H3n 7.3: "H3m + clean3 X" 구성의 대리 경로 (보고만, 문턱 없음). CPU, 모델 없음.

식은 새로 쓰지 않습니다.
  - X 슬롯 구조·재분배·중심화·Sinkhorn: analysis_v15/R12_xenc_clean_s242/r8lib.py (커널 셀 원문 exec)
  - 전체 OOF T: R12 r12_proxy_eval.py의 full_T와 같은 식(ntl_eval.XSlot.struct → h22lib.nested_T). 바탕 게이트 뒤 값만
    H3m2 교체(ntl_eval --cand H3m2=out/v15/H3/s1042/oof_mean2.npz:oof --mode replace --slot lora와 같은 B.run)로 바꿈
  - bootstrap: tools/eval/proxy_boot.py paired_group_boot, 키는 R7의 고친 프롬프트 키 (h3n_eval.py와 같음)
대리 점수 표는 v15·8B 더하기 경로가 고른 순서쌍만 있으므로, H3m 경로에서 빠진 순서쌍은 점수 0(그 짝은 X가 움직이지 않음)으로 둡니다(design.md 7.3).

사용: .venv/bin/python -I -W ignore analysis_v15/R15_h3m_proxy/r15_xeval.py [--kernel-out DIR] [--out DIR]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis_v15/R12_xenc_clean_s242"))
sys.path.insert(0, str(ROOT / "tools/eval"))
import ntl_eval as E  # noqa: E402
import r8lib as R  # noqa: E402
from proxy_boot import bas, paired_group_boot  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--kernel-out", default=str(ROOT / "out/v15/R15/eval"))
ap.add_argument("--out", default=str(ROOT / "out/v15/R15/eval"))
ap.add_argument("--oof", default="out/v15/R12/s_avg3/xenc_scores_clean_avg3.parquet")
ap.add_argument("--h3m2", default="H3m2=out/v15/H3/s1042/oof_mean2.npz:oof")
a = ap.parse_args()
KO, OUT = Path(a.kernel_out), Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)
K = 18
SETS = {"s42": [ROOT / "out/v15/R8/clean/r8_pxs_h41.parquet", ROOT / "out/v15/R8/px/r8_pxs_r7.parquet"],
        "s142": [ROOT / "out/v15/R11/clean/r8_pxs_h41.parquet", ROOT / "out/v15/R11/clean/r8_pxs_r7.parquet"],
        "s242": [ROOT / "out/v15/R12/clean/r8_pxs_h41.parquet", ROOT / "out/v15/R12/clean/r8_pxs_r7.parquet"]}
assert all(p.exists() for v in SETS.values() for p in v), SETS
g = R.load_kernel()
NAMES, CFG = g["NAMES"], g["CFG"]
T_B3K = {n: float(CFG["b3_x_T"][n]) for n in NAMES}
S = dict(px={k: [str(p) for p in v] for k, v in SETS.items()}, cmp={})

# ---------------------------------------------------------------- 전체 OOF T: v15 바탕(R12와 같음)과 H3m2 교체 바탕
B = E.Base()
L = {k: E.lsm(v, B.best_t(v)) for k, v in B.raw.items()}
r0 = B.run(L, E.FIXED)
ref = dict(blend=E.wba(B.y, r0["blend"]), gate=E.wba(B.y, r0["gate"]), sk=E.wba(B.y, r0["sk"]))
assert all(abs(ref[k] - E.REF[k]) <= 0.0005 for k in ref), ref
name, cand, have, cfolds, src = E.load_cand(a.h3m2, B)
assert have.all()
Lh = dict(L, lora=E.lsm(cand, B.best_t(cand)))
rh = B.run(Lh, E.FIXED)
print(f"기준 재현 {ref} | H3m2 교체 바탕: 게이트 뒤 {E.wba(B.y, rh['gate']):.4f}, SK {E.wba(B.y, rh['sk']):.4f} (ntl_eval 기록 0.647947 / 0.648688)")
X = E.XSlot(B, f"clean3={a.oof}", "avail")


def full_T(gate_lp):
    st, stat = X.struct(gate_lp, X.cl18, np.arange(B.n))
    TN, Tf = X.h.nested_T(X.h.zvals(st, X.xs), B.fold, B.y)
    return {n: float(Tf[n]) for n in NAMES}, stat


T_V15, st0 = full_T(r0["gate_lp"])
T_H3M, st1 = full_T(rh["gate_lp"])
print(f"전체 OOF T: v15 바탕 {T_V15} (X {st0['used']} / {st0['x']}) | H3m2 교체 바탕 {T_H3M} (X {st1['used']} / {st1['x']}) | B3k 상수 {T_B3K}")
S["T"] = dict(v15=T_V15, h3m=T_H3M, b3k=T_B3K)

# ---------------------------------------------------------------- 대리 점수 (세 시드 평균, R12와 같음)
PXS = {k: R.PxScores(v) for k, v in SETS.items()}
PX = R.PxScores(SETS["s42"])
common = set.intersection(*[set(x.s) for x in PXS.values()])
PX.s = {k: {n: float(np.mean([x.s[k][n] for x in PXS.values()])) for n in ("gem", "glm", "fg53", "fgfl")} for k in common}
PX.n = len(PX.s)
print(f"대리 순서쌍 점수: 시드 {list(PXS)} 평균 → (i, j) {PX.n:,}개")

# ---------------------------------------------------------------- 커널 출력 (대리 표본)
z = np.load(KO / "h3k_proxy.npz")
ids, y, part, cl = z["ids"].astype(str), z["y"], z["part"], z["clusters"]
G_v15, G_h3m = z["G_v15"], z["G_h3m"]
h41 = pd.read_parquet(ROOT / "out/v14/H41/proxy/h41_proxy.parquet")
ov = pd.read_parquet(ROOT / "out/v15/R7/proxy/r7_h41_overlap.parquet")
new = pd.read_parquet(ROOT / "out/v15/R7/proxy/r7_proxy.parquet")
meta = pd.concat([pd.DataFrame(dict(id=h41.id.astype(str).values, key=ov.prompt_key.values)), pd.DataFrame(dict(id=new.id.astype(str).values, key=new.prompt_key.values))],
                 ignore_index=True).set_index("id").loc[ids]
key = meta.key.values
n = len(y)
p_v15, p_h3m = R.final_path(g, G_v15, cl), R.final_path(g, G_h3m, cl)
d1, d2 = int((p_v15 != z["pred_v15"]).sum()), int((p_h3m != z["pred_h3m"]).sum())
print(f"표본 {n:,}행 (H41 {int((part == 0).sum()):,} + 새 행 {int((part == 1).sum()):,}), 묶음 {len(np.unique(cl)):,} | 서버 경로 1순위 = 커널 pred: v15 다른 행 {d1}, H3m 다른 행 {d2}")
S["reproduce"] = dict(v15_diff=d1, h3m_diff=d2)


def score_fn_zero(pairs, idv):
    out, miss = [], 0
    for i, j, nm in pairs:
        v = PX.s.get((idv[i], idv[j]))
        if v is None:
            miss += 1
            out.append(0.0)
        else:
            out.append(v[nm])
    return out, miss


def xrun(G0, T):
    st, nA, pairs, capped = g["b3_x_plan"](np.asarray(G0, dtype=np.float64), cl)
    s, miss = score_fn_zero(pairs, ids)
    r = R.x_path(g, G0, cl, lambda pp: s, T)
    return R.final_path(g, r["G2"], cl), dict(need=len(pairs), have=len(pairs) - miss, nx=int(sum(len(st[nm][0]) for nm in NAMES)))


P = dict(v15=p_v15, h3m=p_h3m)
P["v15x"], inf_v = xrun(G_v15, T_V15)
P["h3mx"], inf_h = xrun(G_h3m, T_H3M)
P["h3mx_b3k"], inf_hb = xrun(G_h3m, T_B3K)
for nm_, inf in (("v15 + X (v15 바탕 T)", inf_v), ("H3m + X (H3m2 바탕 T)", inf_h), ("H3m + X (B3k 상수 T)", inf_hb)):
    fr = inf["have"] / max(inf["need"], 1)
    print(f"{nm_}: X 슬롯 {inf['nx']}, 필요한 순서쌍 {inf['need']}개 중 표에 있는 것 {inf['have']}개 ({fr:.3f})" + (" ※ 90% 미만: 근사" if fr < 0.90 else ""))
S["pairs"] = dict(v15x=inf_v, h3mx=inf_h, h3mx_b3k=inf_hb)


def boot(pa, pb, keep=None):
    keep = np.ones(n, dtype=bool) if keep is None else keep
    r = paired_group_boot(y[keep], P[pa][keep], P[pb][keep], key[keep], K)
    r.pop("deltas")
    r["f"] = r["diff"] / r["n"]
    return r


rows = [("(H3m + X) − v15", "v15", "h3mx"), ("(H3m + X) − (v15 + X[clean3])", "v15x", "h3mx"), ("(H3m + X) − H3m", "h3m", "h3mx"),
        ("(v15 + X[clean3]) − v15 (재현 점검: R12 ③ 원 값 +0.0027, 표본 B)", "v15", "v15x"), ("H3m − v15 (h3n_eval 판정 대상과 같아야 함)", "v15", "h3m"),
        ("(H3m + X, B3k 상수 T) − v15", "v15", "h3mx_b3k")]
print("\n| 비교 | 부분 | ΔBA | 95% 구간 | P(Δ > 0) | 고침 / 망침 | f | 대리 BA | 행 / 프롬프트 |\n|---|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|")
for lab, pa, pb in rows:
    for sn, keep in [("모든 행", None)] + ([("H41 부분", part == 0), ("새 행 부분", part == 1)] if (part == 1).any() and (part == 0).any() else []):
        r = boot(pa, pb, keep)
        S["cmp"][f"{lab} [{sn}]"] = r
        print(f"| {lab} | {sn} | {r['delta']:+.4f} | [{r['lo']:+.4f}, {r['hi']:+.4f}] | {r['p_pos']:.3f} | {r['fix']} / {r['broke']} | {r['f']:.4f} | "
              f"{r['ba_a']:.4f} → {r['ba_b']:.4f} | {r['n']:,} / {r['n_groups']:,} |")
rr = S["cmp"]["(v15 + X[clean3]) − v15 (재현 점검: R12 ③ 원 값 +0.0027, 표본 B) [모든 행]"]
if n == 6295:
    ok = abs(rr["delta"] - 0.0027) <= 0.0005
    print(f"재현 점검(design.md 7.3): (v15 + X[clean3]) − v15 {rr['delta']:+.4f} 대 R12 +0.0027 → {'맞음' if ok else '어긋남'} (±0.0005)")
    S["reproduce"]["r12_ok"] = bool(ok)
m = S["cmp"]["(H3m + X) − v15 [모든 행]"]
line = (f"보고 입력(H3m + clean3 X, design.md 7.3, 문턱 없음): 표본 {n:,}행 (H3m + X) − v15 {m['delta']:+.4f} [{m['lo']:+.4f}, {m['hi']:+.4f}] P {m['p_pos']:.3f} "
        f"고침 {m['fix']} / 망침 {m['broke']} | 순서쌍 {inf_h['have']} / {inf_h['need']}")
print(line)
S["line"] = line
json.dump(S, open(OUT / "r15_xeval.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
print("### R15 XEVAL 끝")
