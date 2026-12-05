"""재는 일 v15-R14 ② 대리 test 경로 평가 (design.md 6.2). CPU, 모델 없음.

경로는 커널 셀 원문(analysis_v15/R11_xenc_clean_s142/r8lib: b3_x_plan·b3_x_cdict·b3_x_apply·b3_final_path), bootstrap은 tools/eval/proxy_boot.paired_group_boot,
전체 OOF T는 ntl_eval.XSlot + h22lib.nested_T(R11 r11_proxy_eval.py의 full_T와 같은 식)를 씁니다. 새 식은 몫 차이의 bootstrap(같은 재표본의 deltas끼리 뺌)뿐입니다.
- R8 clean s42: 네 쌍 이름 공간(r8lib.load_kernel), T는 R8 OOF 표로 고른 전체 OOF T(네 쌍 h22lib).
- R14: 일곱 쌍 이름 공간(r14lib.load_kernel7), T는 R14 OOF 표로 고른 전체 OOF T(일곱 쌍 h22lib). 네 쌍만 T(나눠 보기)는 R14 표의 네 쌍 행으로 네 쌍 h22lib에서.
  (네 쌍 T를 먼저 모두 계산한 뒤 r14lib을 import합니다: r14lib은 이 프로세스의 h22lib을 일곱 쌍으로 바꿈)
주 값: 몫_R14 − 몫_R8, 몫 = BA(v15 + X[점수]) − BA(v15 + X[점수 0]) (각자의 X 구조), 표본 B·구성 v15·모든 행.
사용: .venv/bin/python -I -W ignore analysis_v15/R14_xenc_pairs/r14_proxy_eval.py --r14-oof <OOF 표> --r14-px <표1,표2,…> [--r8-oof … --r8-px …] [--out …] [--tag …]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis_v15/R11_xenc_clean_s142"))
sys.path.insert(0, str(ROOT / "tools/eval"))
import ntl_eval as E  # noqa: E402
import r8lib as R  # noqa: E402
from proxy_boot import paired_group_boot  # noqa: E402

OLD = ("gem", "glm", "fg53", "fgfl")
ap = argparse.ArgumentParser()
ap.add_argument("--r14-oof", default="out/v15/R14/clean/xenc_scores_pairs7.parquet")
ap.add_argument("--r14-px", default="out/v15/R14/clean/r8_pxs_h41.parquet,out/v15/R14/clean/r8_pxs_r7.parquet,out/v15/R14/clean/r8_pxs_r14new.parquet")
ap.add_argument("--r8-oof", default="out/v15/R8/clean/xenc_scores_clean.parquet")
ap.add_argument("--r8-px", default="out/v15/R8/clean/r8_pxs_h41.parquet,out/v15/R8/px/r8_pxs_r7.parquet")
ap.add_argument("--out", default="out/v15/R14/eval")
ap.add_argument("--tag", default="pairs7")
a = ap.parse_args()
OUT = ROOT / a.out
OUT.mkdir(parents=True, exist_ok=True)
summary = dict(args=vars(a), checks={}, cmp={})
okall = True


def check(name, cond, detail=""):
    global okall
    okall &= bool(cond)
    summary["checks"][name] = dict(ok=bool(cond), detail=detail)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


# ---------------------------------------------------------------- 0. 전체 OOF T (네 쌍 먼저)
B = E.Base()
Lt = {k: E.lsm(v, B.best_t(v)) for k, v in B.raw.items()}
r0 = B.run(Lt, E.FIXED)
ref = dict(blend=E.wba(B.y, r0["blend"]), gate=E.wba(B.y, r0["gate"]), sk=E.wba(B.y, r0["sk"]))
check("기준 재현 (ntl_eval: 블렌드 0.6342, 게이트 뒤 0.6420, SK 0.6446)", all(abs(ref[k] - E.REF[k]) <= 0.0005 for k in ref),
      f"블렌드 {ref['blend']:.4f} 게이트 뒤 {ref['gate']:.4f} SK {ref['sk']:.4f}")
r14 = pd.read_parquet(ROOT / a.r14_oof)
old4 = OUT / f"xenc_scores_{a.tag}_old4.parquet"
r14[r14.pair.isin(OLD)].to_parquet(old4, index=False)


def full_T(spec):
    X = E.XSlot(B, spec, "avail")
    st, stat = X.struct(r0["gate_lp"], X.cl18, np.arange(B.n))
    _, Tf = X.h.nested_T(X.h.zvals(st, X.xs), B.fold, B.y)
    return {n: float(v) for n, v in Tf.items()}, stat


T8, st8 = full_T(f"r8={a.r8_oof}")
T14_4, _ = full_T(f"r14old4={old4}")
sys.path.insert(0, str(HERE))
import r14lib  # noqa: E402  (여기부터 h22lib 일곱 쌍)
T14, st14 = full_T(f"r14={a.r14_oof}")
NEW = tuple(r14lib.NEW)
print(f"전체 OOF T: R8 {T8} (X {st8['used']}/{st8['x']}) | R14 일곱 쌍 {T14} (X {st14['used']}/{st14['x']}) | R14 네 쌍만 {T14_4}", flush=True)
summary["T"] = dict(r8=T8, r14=T14, r14_old4=T14_4)

g4 = R.load_kernel()
g7 = r14lib.load_kernel7()
assert tuple(g4["NAMES"]) == OLD and tuple(g7["NAMES"]) == OLD + NEW


class Px:
    """대리 순서쌍 점수 표(id_i, id_j, s_<쌍>...) 여럿 -> {(id_i, id_j): {쌍: s}}."""

    def __init__(self, paths, names):
        df = pd.concat([pd.read_parquet(ROOT / p) for p in paths.split(",")], ignore_index=True).drop_duplicates(["id_i", "id_j"])
        self.n = len(df)
        self.s = {(i, j): {n: float(v) for n, v in zip(names, row)} for i, j, row in zip(df.id_i.astype(str), df.id_j.astype(str), df[[f"s_{n}" for n in names]].values)}

    def fn(self, ids):
        ids = np.asarray(ids).astype(str)
        return lambda pairs: [self.s[(ids[i], ids[j])][n] for i, j, n in pairs]

    def missing(self, ids, pairs):
        ids = np.asarray(ids).astype(str)
        return [(i, j, n) for i, j, n in pairs if (ids[i], ids[j]) not in self.s]


P8, P14 = Px(a.r8_px, OLD), Px(a.r14_px, OLD + NEW)
print(f"대리 점수: R8 (i, j) {P8.n:,}개 | R14 (i, j) {P14.n:,}개", flush=True)
K = 18
SAMPLES = {"H41": R.sample_h41()}
SAMPLES.update(R.samples_r7())
HEAD = "| 표본 | 비교 | 행 | ΔBA | 95% 구간 | P(Δ > 0) | 고침 / 망침 | f | BA |\n|---|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|"


def boot(S, pa, pb, keep=None):
    keep = np.ones(len(S["y"]), dtype=bool) if keep is None else keep
    r = paired_group_boot(S["y"][keep], pa[keep], pb[keep], S["key"][keep], K)
    r["f"] = r["diff"] / r["n"]
    return r


def fmt(r):
    return (f"{r['n']:,} | {r['delta']:+.4f} | [{r['lo']:+.4f}, {r['hi']:+.4f}] | {r['p_pos']:.3f} | {r['fix']} / {r['broke']} | {r['f']:.4f} | "
            f"{r['ba_a']:.4f} → {r['ba_b']:.4f}")


def dd(ra, rb):
    """몫 차이 rb − ra (같은 재표본의 deltas끼리)."""
    d = rb["deltas"] - ra["deltas"]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return dict(delta=rb["delta"] - ra["delta"], lo=float(lo), hi=float(hi), p_pos=float((d > 0).mean()), n=ra["n"])


def strip(r):
    return {k: v for k, v in r.items() if k != "deltas"}


LINES = []
for nm, S in SAMPLES.items():
    G0, cl, ids = np.asarray(S["G3"], dtype=np.float64), S["cl"], S["ids"]
    tag = f"{nm}·v15"
    p0 = R.final_path(g4, G0, cl)
    d0 = int((p0 != S["pred"]["v15"]).sum())
    check(f"V1 {tag}: 서버 경로 1순위 = 커널 pred_v15", d0 <= 0.002 * len(p0), f"다른 행 {d0} / {len(p0):,}")
    if "v15" in S["s_by_seed"] and "G3x" in S:
        xo = R.x_path(g4, G0, cl, R.saved_fn(S["pairs"]["v15"], S["s_by_seed"]["v15"].mean(0)), {n: float(g4["CFG"]["b3_x_T"][n]) for n in OLD})
        dm = float(np.abs(xo["G2"] - S["G3x"]).max())
        check(f"V2 {tag}: 커널 저장 점수·B3k 상수 T의 X 슬롯 뒤 값 = 커널 G3x (네 쌍 이름 공간)", dm <= 1e-5, f"최대 차이 {dm:.2e}")
    _, _, pairs4, _ = g4["b3_x_plan"](G0, cl)
    _, _, pairs7, cap7 = g7["b3_x_plan"](G0, cl)
    m8, m14 = P8.missing(ids, pairs4), P14.missing(ids, pairs7)
    check(f"V3 {tag}: 점수 표가 필요한 순서쌍을 모두 가짐", not m8 and not m14 and not cap7, f"R8 네 쌍 {len(pairs4)}개 중 빠짐 {len(m8)}, R14 일곱 쌍 {len(pairs7)}개 중 빠짐 {len(m14)}")
    if m8 or m14:
        continue
    zero = lambda pairs: [0.0] * len(pairs)
    x8 = R.x_path(g4, G0, cl, P8.fn(ids), T8)
    x8z = R.x_path(g4, G0, cl, zero, T8)
    x14 = R.x_path(g7, G0, cl, P14.fn(ids), T14)
    x14z = R.x_path(g7, G0, cl, zero, T14)
    x14o = R.x_path(g4, G0, cl, P14.fn(ids), T14_4)             # 나눠 보기 (가): R14 표의 네 쌍 머리만, 네 쌍 구조
    P = {k: R.final_path(g, x["G2"], cl) for k, (g, x) in dict(r8=(g4, x8), r8z=(g4, x8z), r14=(g7, x14), r14z=(g7, x14z), r14o=(g4, x14o)).items()}
    nx = {k: {n: len(x["st"][n][0]) for n in x["st"]} for k, x in dict(r8=x8, r14=x14).items()}
    ov = S["overlap"]
    C = {}
    print(f"\n== {tag}: {len(ids):,}행, X R8 {nx['r8']} | R14 {nx['r14']}\n{HEAD}", flush=True)
    for sn, keep in [("모든 행", None)] + ([("겹친 행 뺌", ~ov)] if ov.any() else []):
        rr = {"몫_R8 = (v15 + X4[R8]) − (v15 + X4[0])": boot(S, P["r8z"], P["r8"], keep),
              "몫_R14 = (v15 + X7[R14]) − (v15 + X7[0])": boot(S, P["r14z"], P["r14"], keep),
              "몫_R14 네 쌍만 = (v15 + X4[R14]) − (v15 + X4[0])": boot(S, P["r8z"], P["r14o"], keep),
              "바로: (v15 + X7[R14]) − (v15 + X4[R8])": boot(S, P["r8"], P["r14"], keep),
              "바로 네 쌍만: (v15 + X4[R14]) − (v15 + X4[R8])": boot(S, P["r8"], P["r14o"], keep),
              "새 쌍 머리 몫: (v15 + X7[R14]) − (v15 + X4[R14])": boot(S, P["r14o"], P["r14"], keep),
              "(v15 + X4[R8]) − v15": boot(S, p0, P["r8"], keep), "(v15 + X7[R14]) − v15": boot(S, p0, P["r14"], keep)}
        for k, r in rr.items():
            print(f"| {tag} [{sn}] | {k} | {fmt(r)} |", flush=True)
            C[f"{k} [{sn}]"] = strip(r)
        k8, k14 = "몫_R8 = (v15 + X4[R8]) − (v15 + X4[0])", "몫_R14 = (v15 + X7[R14]) − (v15 + X7[0])"
        D = dd(rr[k8], rr[k14])
        D4 = dd(rr[k8], rr["몫_R14 네 쌍만 = (v15 + X4[R14]) − (v15 + X4[0])"])
        C[f"몫_R14 − 몫_R8 [{sn}]"] = D
        C[f"몫_R14 네 쌍만 − 몫_R8 [{sn}]"] = D4
        print(f"| {tag} [{sn}] | **몫_R14 − 몫_R8** | {D['n']:,} | {D['delta']:+.4f} | [{D['lo']:+.4f}, {D['hi']:+.4f}] | {D['p_pos']:.3f} | | | |", flush=True)
        print(f"| {tag} [{sn}] | 몫_R14 네 쌍만 − 몫_R8 | {D4['n']:,} | {D4['delta']:+.4f} | [{D4['lo']:+.4f}, {D4['hi']:+.4f}] | {D4['p_pos']:.3f} | | | |", flush=True)
    rec = {}
    for n in NEW:
        for lab in r14lib.NEW[n]:
            k_ = S["labels"].index(lab)
            m = S["y"] == k_
            rec[lab] = (float((P["r8"][m] == k_).mean()), float((P["r14"][m] == k_).mean())) if m.any() else None
    C["recall_new_labels"] = rec
    C["X"] = nx
    print(f"  새 쌍 라벨 recall (v15 + X4[R8] → v15 + X7[R14]): " + ", ".join(f"{k} {v[0]:.3f} → {v[1]:.3f}" for k, v in rec.items() if v), flush=True)
    summary["cmp"][tag] = C
    if nm in ("B", "A", "H41"):
        D = C["몫_R14 − 몫_R8 [모든 행]"]
        r14m, r8m = C[f"{k14} [모든 행]"], C[f"{k8} [모든 행]"]
        word = "새 쌍이 대리 몫을 키움" if D["p_pos"] >= 0.90 else ("새 쌍이 대리 몫을 줄임" if D["p_pos"] <= 0.10 else "못 가림")
        LINES.append(f"판정 입력 ②[{tag}]: 몫_R14 − 몫_R8 {D['delta']:+.4f} [{D['lo']:+.4f}, {D['hi']:+.4f}] P(>0) {D['p_pos']:.3f} → \"{word}\" "
                     f"| 몫_R14 {r14m['delta']:+.4f} [{r14m['lo']:+.4f}, {r14m['hi']:+.4f}] P {r14m['p_pos']:.3f} 고침 {r14m['fix']} / 망침 {r14m['broke']} "
                     f"| 몫_R8 {r8m['delta']:+.4f} [{r8m['lo']:+.4f}, {r8m['hi']:+.4f}] P {r8m['p_pos']:.3f} "
                     f"| 바로 (v15 + X7[R14]) − (v15 + X4[R8]) {C['바로: (v15 + X7[R14]) − (v15 + X4[R8]) [모든 행]']['delta']:+.4f} "
                     f"P {C['바로: (v15 + X7[R14]) − (v15 + X4[R8]) [모든 행]']['p_pos']:.3f} | 네 쌍만 몫 차이 {C['몫_R14 네 쌍만 − 몫_R8 [모든 행]']['delta']:+.4f}")

print("\n== 판정 입력 (design.md 6.2, 주 = 표본 B; 판정은 S1)")
order = {"B": 0, "A": 1, "H41": 2}
LINES.sort(key=lambda s: order.get(s.split("[")[1].split("·")[0], 9))
print("\n".join(LINES) if LINES else "판정 입력 ②: 없음 (점검 실패)")
bad = [k for k, v in summary["checks"].items() if not v["ok"]]
summary["report_input"] = dict(lines=LINES, checks_ok=bool(okall), failed=bad)
with open(OUT / f"r14_proxy_eval_{a.tag}.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
print(f"저장: {OUT / f'r14_proxy_eval_{a.tag}.json'}")
print("### R14 PROXY EVAL 끝" if okall else f"### R14 PROXY EVAL 실패 {bad}")
sys.exit(0 if okall else 1)
