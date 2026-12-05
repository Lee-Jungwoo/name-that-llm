"""재는 일 v15-R8 대리 test 경로 평가 (design.md 6.2). CPU, 모델 없음.

비교: (구성 + X 슬롯[점수]) − 구성. 구성 = v15(G3) 또는 8B 더하기(G4, B3k 정의의 X 슬롯). 두 경로 모두 서버에서 커널 함수 원문으로 계산합니다(r8lib).
bootstrap은 tools/eval/proxy_boot.py의 paired_group_boot만 씁니다. T(전체 OOF)는 tools/eval/ntl_eval.py의 XSlot과 h22lib.nested_T가 돌려주는 값입니다.
- 주 값(미리 적은 해석 ②, 설계 6.3 · S1 msg_61c016f160a7): **점수가 더한 몫 = (v15 + X[clean]) − (v15 + X[점수 0])**, R7 표본 B, clean 표로 고른 전체 OOF T, 모든 행.
  P ≥ 0.90 "X 슬롯 test 전이 있음" / ≤ 0.60 "안 넘어감(추정)" / 그 사이 "못 가림". 원 ②((v15 + X[clean]) − v15)와 점수 0 대조, 8B 더하기 구성의 같은 몫은 보고만 합니다.
- 대조(설계 6.4, 결과 전에 더함): 점수를 모두 0으로 둔 X 슬롯(c = 0, 두 후보 라벨의 차이를 (1 − β)배로 줄이기만 함). (구성 + X[0]) − 구성과
  (구성 + X[clean]) − (구성 + X[0])를 같은 bootstrap으로 함께 냅니다. 뒤의 것이 "교차 인코더 점수가 더한 몫"입니다.
- R7 표본이 없으면 H41 2,700행(B3k 커널의 묶음·G3)으로 읽습니다.
- 재현 점검 V1(v15 경로 1순위 = 커널 저장값), V2(커널이 저장한 점수·B3k 상수 T를 넣은 X 슬롯 뒤 값 = 커널 저장값), V3(clean 점수 표에 빠진 순서쌍 0).

사용: .venv/bin/python -I -W ignore analysis_v15/R8_xenc_clean/r8_proxy_eval.py [--px 표 ...] [--oof 표] [--out DIR]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tools/eval"))
import ntl_eval as E  # noqa: E402
import r8lib as R  # noqa: E402
from proxy_boot import paired_group_boot  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--px", nargs="*", default=None)
ap.add_argument("--oof", default="out/v15/R8/clean/xenc_scores_clean.parquet")
ap.add_argument("--oof-s42", default="out/v14/H22/s42/xenc_scores_s42.parquet")
ap.add_argument("--r7", default=str(R.R7_PROXY))
ap.add_argument("--out", default=str(ROOT / "out/v15/R8/eval"))
a = ap.parse_args()
OUT = Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)
px_paths = [Path(p) for p in a.px] if a.px else [p for p in (ROOT / "out/v15/R8/clean/r8_pxs_h41.parquet", ROOT / "out/v15/R8/clean/r8_pxs_r7.parquet",
                                                             ROOT / "out/v15/R8/px/r8_pxs_r7.parquet") if p.exists()]
K = 18
g = R.load_kernel()
NAMES, CFG = g["NAMES"], g["CFG"]
T_B3K = {n: float(CFG["b3_x_T"][n]) for n in NAMES}
TARGET5 = ["gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash", "claude-fable-5"]
summary = dict(px=[str(p) for p in px_paths], checks={}, cmp={})
okall = True


def check(name, cond, detail=""):
    global okall
    okall &= bool(cond)
    summary["checks"][name] = dict(ok=bool(cond), detail=detail)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


# ---------------------------------------------------------------- 0. 전체 OOF T (v15 = V11 게이트 뒤, 표마다)
B = E.Base()
L = {k: E.lsm(v, B.best_t(v)) for k, v in B.raw.items()}
r0 = B.run(L, E.FIXED)
ref = dict(blend=E.wba(B.y, r0["blend"]), gate=E.wba(B.y, r0["gate"]), sk=E.wba(B.y, r0["sk"]))
check("기준 재현 (ntl_eval: 블렌드 0.6342, 게이트 뒤 0.6420, SK 0.6446)", all(abs(ref[k] - E.REF[k]) <= 0.0005 for k in ref),
      f"블렌드 {ref['blend']:.4f} 게이트 뒤 {ref['gate']:.4f} SK {ref['sk']:.4f}")


def full_T(spec):
    X = E.XSlot(B, spec, "avail")
    st, stat = X.struct(r0["gate_lp"], X.cl18, np.arange(B.n))
    TN, Tf = X.h.nested_T(X.h.zvals(st, X.xs), B.fold, B.y)
    return {n: float(Tf[n]) for n in NAMES}, {n: [float(v) for v in TN[n]] for n in NAMES}, stat


T_CLEAN, TN_CLEAN, st_c = full_T(f"clean={a.oof}")
T_S42, TN_S42, st_o = full_T(f"h22s42={a.oof_s42}")
print(f"전체 OOF T (v15 게이트 뒤, β {CFG['b3_x_beta']}): clean {T_CLEAN} (nested {TN_CLEAN}) | 원 seed 42 {T_S42} | B3k 상수 {T_B3K} | X {st_c['used']} / {st_c['x']}")
summary["T"] = dict(clean=T_CLEAN, clean_nested=TN_CLEAN, s42=T_S42, b3k=T_B3K)

PX = R.PxScores(px_paths)
print(f"clean 대리 순서쌍 점수 표: {[p.name for p in px_paths]} → (i, j) {PX.n:,}개")

# ---------------------------------------------------------------- 표본
SAMPLES = {"H41": R.sample_h41()}
if Path(a.r7).exists():
    SAMPLES.update(R.samples_r7(Path(a.r7)))
    src7 = R.kernel_sources(R.R7_NB)
    check("R7 커널 노트북의 X 슬롯·중심화·Sinkhorn·test 경로 원문 = B3k 노트북 원문", all(src7[k] == g["_src"][k] for k in ("xdef", "center", "sk", "final")))
else:
    print(f"R7 커널 출력이 없습니다({a.r7}). H41 2,700행만 봅니다.")
HEAD = ("| 표본 · 구성 | 점수 · T | 행 | ΔBA | 95% 구간 | P(Δ > 0) | 고침 / 망침 | f | 대리 BA | X 슬롯 / 순서쌍 |\n|---|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|")


def boot(S, pa, pb, keep=None, key="key"):
    keep = np.ones(len(S["y"]), dtype=bool) if keep is None else keep
    r = paired_group_boot(S["y"][keep], pa[keep], pb[keep], S[key][keep], K)
    r.pop("deltas")
    r["f"] = r["diff"] / r["n"]
    return r


def fmt(r):
    return (f"{r['n']:,} | {r['delta']:+.4f} | [{r['lo']:+.4f}, {r['hi']:+.4f}] | {r['p_pos']:.3f} | {r['fix']} / {r['broke']} | {r['f']:.4f} | "
            f"{r['ba_a']:.4f} → {r['ba_b']:.4f}")


def corr(c_a, c_b, keys):
    x, yv = np.array([c_a[k] for k in keys]), np.array([c_b[k] for k in keys])
    if len(x) < 3:
        return dict(n=len(x))
    return dict(n=len(x), sign_agree=float((np.sign(x) == np.sign(yv)).mean()), r=float(np.corrcoef(x, yv)[0, 1]), abs_clean=float(np.abs(x).mean()), abs_orig=float(np.abs(yv).mean()))


ROWS = {}
for nm, S in SAMPLES.items():
    for c, Gk, base_k, x_k, Gx_k in (("v15", "G3", "v15", "v15x", "G3x"), ("b3", "G4", "b3_noX", "b3", "G4x")):
        tag = f"{nm}·{c}"
        G0, cl, ids = np.asarray(S[Gk], dtype=np.float64), S["cl"], S["ids"]
        p0 = R.final_path(g, G0, cl)
        d0 = int((p0 != S["pred"][base_k]).sum())
        check(f"V1 {tag}: 서버 경로 1순위 = 커널 pred_{base_k}", d0 <= 0.002 * len(p0), f"다른 행 {d0} / {len(p0):,}")
        # 서버가 만든 순서쌍 목록과 clean 점수
        st, nA, pairs, capped = g["b3_x_plan"](G0, cl)
        if c in S["pairs"]:
            check(f"{tag}: 서버가 만든 순서쌍 목록 = 커널이 저장한 목록", pairs == S["pairs"][c], f"{len(pairs)}개 / {len(S['pairs'][c])}개")
        miss = PX.missing(ids, pairs)
        check(f"V3 {tag}: clean 점수 표가 필요한 순서쌍을 모두 가짐", not miss and all((j, i, n) in set(pairs) for i, j, n in pairs), f"필요 {len(pairs)}개, 빠진 것 {len(miss)}개")
        if miss:
            continue
        nx = int(sum(len(st[n][0]) for n in NAMES))
        res = {}
        xc = R.x_path(g, G0, cl, PX.fn(ids), T_CLEAN)
        res["clean · clean 전체 OOF T"] = (xc, R.final_path(g, xc["G2"], cl))
        xb = R.x_path(g, G0, cl, PX.fn(ids), T_B3K)
        res["clean · B3k 상수 T"] = (xb, R.final_path(g, xb["G2"], cl))
        xz = R.x_path(g, G0, cl, lambda pairs: [0.0] * len(pairs), T_CLEAN)  # 대조: 점수 0 (z = 0이라 T와 무관)
        pz = R.final_path(g, xz["G2"], cl)
        res["대조: 점수 0"] = (xz, pz)
        if c in S["s_by_seed"]:  # 원 모델 점수(커널이 저장)
            sv = S["s_by_seed"][c]
            xo2 = R.x_path(g, G0, cl, R.saved_fn(S["pairs"][c], sv.mean(0)), T_B3K)
            po2 = R.final_path(g, xo2["G2"], cl)
            if Gx_k in S:
                dm = float(np.abs(xo2["G2"] - S[Gx_k]).max())
                dp = int((po2 != S["pred"][x_k]).sum())
                check(f"V2 {tag}: 커널 저장 점수(두 시드 평균)·B3k 상수 T의 X 슬롯 뒤 값 = 커널 {Gx_k}", dm <= 1e-5 and dp <= 0.002 * len(po2),
                      f"최대 차이 {dm:.2e}, 1순위 다른 행 {dp} / {len(po2):,}")
            res["원 두 시드 평균 · B3k 상수 T (커널과 같은 것)"] = (xo2, po2)
            xo1 = R.x_path(g, G0, cl, R.saved_fn(S["pairs"][c], sv[0]), T_S42)
            res["원 seed 42 · s42 전체 OOF T"] = (xo1, R.final_path(g, xo1["G2"], cl))
        ROWS[tag] = dict(S=S, p0=p0, res=res, nx=nx, npairs=len(pairs), pairs=pairs)
        summary["cmp"][tag] = {}
        print(f"\n== {tag}: {len(ids):,}행, 묶음 {len(np.unique(cl))}개, A {nA}, X {({n: len(st[n][0]) for n in NAMES})} = {nx}, 순서쌍 {len(pairs)}개 (줄임 {capped}), 겹친 행 {int(S['overlap'].sum())}\n{HEAD}")
        ov = S["overlap"]
        for name, (xr, px_) in res.items():
            subs = [("모든 행", None)] + ([("겹친 행 뺌", ~ov), ("겹친 행만", ov)] if ov.any() else []) + (
                [("H41 부분", S["part"] == 0), ("새 행 부분", S["part"] == 1)] if nm == "B" else [])
            for sn, keep in subs:
                r = boot(S, p0, px_, keep)
                summary["cmp"][tag][f"{name} [{sn}]"] = r
                print(f"| {tag} [{sn}] | {name} | {fmt(r)} | {nx} / {len(pairs)} |")
            if (S["key_orig"] != S["key"]).any():
                r = boot(S, p0, px_, key="key_orig")
                summary["cmp"][tag][f"{name} [원래 키]"] = r
                print(f"| {tag} [모든 행, 원래 키] | {name} | {fmt(r)} | {nx} / {len(pairs)} |")
        print(f"  -- 점수가 더한 몫: (구성 + X[점수]) − (구성 + X[점수 0])\n{HEAD}")
        for name, (xr, px_) in res.items():
            if name.startswith("대조"):
                continue
            for sn, keep in [("모든 행", None)] + ([("겹친 행 뺌", ~ov)] if ov.any() else []):
                r = boot(S, pz, px_, keep)
                summary["cmp"][tag][f"{name} − 점수 0 [{sn}]"] = r
                print(f"| {tag} [{sn}] | ({name}) − 점수 0 | {fmt(r)} | {nx} / {len(pairs)} |")
        # 점수 비교 (clean 대 원 seed 42): 대칭화 c, 겹친 행이 든 순서쌍 / 그 밖
        if c in S["s_by_seed"]:
            cc = g["b3_x_cdict"](pairs, np.asarray(PX.fn(ids)(pairs), dtype=np.float64))
            co = g["b3_x_cdict"](pairs, S["s_by_seed"][c][0])
            keys = [(n, (i, j)) for i, j, n in pairs if i < j]
            fa, fb = {k: cc[k[0]][k[1]] for k in keys}, {k: co[k[0]][k[1]] for k in keys}
            ko = [k for k in keys if ov[k[1][0]] or ov[k[1][1]]]
            kn = [k for k in keys if not (ov[k[1][0]] or ov[k[1][1]])]
            cr = dict(all=corr(fa, fb, keys), overlap=corr(fa, fb, ko), rest=corr(fa, fb, kn))
            summary["cmp"][tag]["score_agree_clean_vs_s42"] = cr
            print(f"  대칭화 점수 c: clean 대 원 seed 42 (짝 {len(keys)}개) | 전체 {cr['all']} | 겹친 행이 든 짝 {cr['overlap']} | 그 밖 {cr['rest']}")
        # 목표 5개 라벨 recall 차이 (주 구성)
        pm = res["clean · clean 전체 OOF T"][1]
        rec = {lab: (float((p0[S["y"] == S["labels"].index(lab)] == S["labels"].index(lab)).mean()), float((pm[S["y"] == S["labels"].index(lab)] == S["labels"].index(lab)).mean()))
               for lab in TARGET5}
        summary["cmp"][tag]["recall_target5"] = rec
        print("  목표 5개 라벨 recall (구성 → + X 슬롯[clean]): " + ", ".join(f"{k} {v[0]:.3f} → {v[1]:.3f}" for k, v in rec.items())
              + f" | 1순위가 바뀐 행 {int((p0 != pm).sum())}")

# ---------------------------------------------------------------- 판정 입력
print("\n== 판정 입력 (판정은 S1)")
main = "B·v15" if "B·v15" in ROWS else "H41·v15" if "H41·v15" in ROWS else None
if main is None or not okall:
    line = f"판정 입력: 없음 (재현 점검 {'실패' if not okall else '통과'}, 주 표본 {main}). 위 FAIL 줄을 보세요."
    reading = "없음"
else:
    C = summary["cmp"][main]
    rd, ro, rz = C["clean · clean 전체 OOF T − 점수 0 [모든 행]"], C["clean · clean 전체 OOF T [모든 행]"], C["대조: 점수 0 [모든 행]"]
    rdb, rdn = C["clean · B3k 상수 T − 점수 0 [모든 행]"], C.get("clean · clean 전체 OOF T − 점수 0 [겹친 행 뺌]")
    reading = "X 슬롯 test 전이 있음" if rd["p_pos"] >= 0.90 else "X 슬롯 OOF 이득이 test로 안 넘어감(추정)" if rd["p_pos"] <= 0.60 else "못 가림"
    note = "" if main == "B·v15" else " (표본이 H41 2,700행: R7 표본 B 없음)"
    sh = lambda r: f"{r['delta']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] P {r['p_pos']:.3f} 고침 {r['fix']} / 망침 {r['broke']}"
    b3 = summary["cmp"].get(main.replace("v15", "b3"), {}).get("clean · clean 전체 OOF T − 점수 0 [모든 행]")
    line = (f"판정 입력: ② 점수가 더한 몫 (v15 + X[clean]) − (v15 + X[점수 0]), 표본 {main}{note} {rd['n']:,}행 ΔBA {rd['delta']:+.4f} [{rd['lo']:+.4f}, {rd['hi']:+.4f}] "
            f"P(Δ > 0) {rd['p_pos']:.3f} 고침 {rd['fix']} / 망침 {rd['broke']} f {rd['f']:.4f} | X 슬롯 {ROWS[main]['nx']}개, 순서쌍 {ROWS[main]['npairs']}개 | T {T_CLEAN} "
            f"→ 미리 적은 해석 \"{reading}\" | 보고만: 겹친 행 뺌 {sh(rdn) if rdn else '없음'} | B3k 상수 T {sh(rdb)} | 원 ② (v15 + X[clean]) − v15 {sh(ro)} | "
            f"대조 (v15 + X[점수 0]) − v15 {sh(rz)} | 8B 더하기 구성의 같은 몫 {sh(b3) if b3 else '없음'}")
print(line)
summary["verdict_input"] = dict(main=main, reading=reading, line=line, checks_ok=bool(okall))
with open(OUT / "r8_proxy_eval.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
print(f"저장: {OUT / 'r8_proxy_eval.json'}")
print("### R8 PROXY EVAL 끝" if okall else "### R8 PROXY EVAL 실패")
sys.exit(0 if okall else 1)
