"""재는 일 v15-R13 대리 test 경로 평가 (design.md 5.2). CPU, 모델 없음.
(analysis_v15/R11_xenc_clean_s142/r11_proxy_eval.py 사본. 더한 것: --ref 이름=표들 --ref-oof 표 로 견줄 점수 묶음 하나를 받아
 (v15 + X[주 점수]) − (v15 + X[견줄 점수]) 짝 차이를 같은 bootstrap(paired_group_boot)으로 냅니다. 견줄 점수의 T는 그 OOF 표로 고른 전체 OOF T.
 그 밖의 경로·점검은 R11 판 그대로이고 R11 설명이 아래에 이어집니다.)
R11 설명:
(analysis_v15/R8_xenc_clean/r8_proxy_eval.py를 복사해 점수 표를 인자로 받게 하고(시드별 표 묶음 여럿이면 (id_i, id_j)별 평균) 줄 이름을 --label로 바꿨습니다.
 경로 계산(r8lib = 커널 셀 원문), bootstrap(tools/eval/proxy_boot.py의 paired_group_boot), 전체 OOF T(ntl_eval.XSlot과 h22lib.nested_T), 재현 점검 V1~V3은 그대로입니다.)

비교: (구성 + X 슬롯[점수]) − 구성, 그리고 점수가 더한 몫 (구성 + X[점수]) − (구성 + X[점수 0]). 구성 = v15(G3) 또는 8B 더하기(G4).
- ③ (보고만): **(v15 + X[clean avg2]) − (v15 + X[점수 0])**, R7 표본 B, clean avg2 OOF 표로 고른 전체 OOF T, 모든 행. 문턱 없음(P를 적음).
- 점수 묶음: --scores 이름=표1,표2 를 시드마다 한 번. 여럿이면 모든 묶음에 있는 (id_i, id_j)의 s를 단순 평균(c = (s(i, j) − s(j, i)) / 2가 s에 선형).
  없는 파일은 건너뛰고 알립니다(R8 seed 42의 R7 순서쌍 표가 아직 없을 때: V3이 빠진 순서쌍을 세고 그 표본은 값을 내지 않음).
- R7 표본이 없거나 주 표본에서 점수가 빠지면 H41 2,700행으로 읽습니다.

사용(R13): .venv/bin/python -I -W ignore analysis_v15/R13_xenc_clean_ep2/r13_proxy_eval.py --label "clean ep2" --scores ep2=… --oof <ep2 OOF 표> --orig 0 \
            --ref s42=<R8 대리 표들> --ref-oof <R8 clean OOF 표> --judge --tag ep2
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
ap.add_argument("--scores", action="append", required=True, help="이름=표1,표2 (시드 하나의 대리 순서쌍 점수 표들). 여러 번 주면 시드 평균")
ap.add_argument("--label", required=True, help="줄 이름 (예: clean avg2, clean s142)")
ap.add_argument("--tag", required=True, help="산출 json 이름 꼬리표")
ap.add_argument("--orig", default="mean", choices=["0", "1", "mean"], help="점수 일치를 견줄 원 모델(커널이 저장한 시드별 점수의 줄: 0 = seed 42, 1 = seed 142, mean = 두 시드 평균)")
ap.add_argument("--oof", required=True, help="전체 OOF T를 고를 OOF 점수 표")
ap.add_argument("--oof-s42", default="out/v14/H22/s42/xenc_scores_s42.parquet")
ap.add_argument("--r7", default=str(R.R7_PROXY))
ap.add_argument("--ref", default=None, help="견줄 점수 묶음 이름=표1,표2 (R13: R8 clean s42)")
ap.add_argument("--ref-oof", default=None, help="견줄 점수의 전체 OOF T를 고를 OOF 표")
ap.add_argument("--ref-label", default="R8 clean s42")
ap.add_argument("--judge", action="store_true", help="② 판정 입력 줄로 적음 (ep2 대 R8 clean s42 한 번만)")
ap.add_argument("--out", default=str(ROOT / "out/v15/R13/eval"))
a = ap.parse_args()
OUT = Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)
LAB = a.label
K_MAIN, K_B3K = f"{LAB} · {LAB} 전체 OOF T", f"{LAB} · B3k 상수 T"
SETS = {}
for spec in a.scores:
    nm_, paths_ = spec.split("=", 1)
    have = [Path(q) for q in paths_.split(",") if Path(q).exists()]
    gone = [q for q in paths_.split(",") if not Path(q).exists()]
    if gone:
        print(f"점수 묶음 {nm_}: 없는 표 {gone} (건너뜀)")
    assert have, f"점수 묶음 {nm_}: 표가 하나도 없습니다."
    SETS[nm_] = have
REF = None
if a.ref:
    assert a.ref_oof, "--ref에는 --ref-oof가 필요합니다."
    rn_, rp_ = a.ref.split("=", 1)
    REF = [Path(q) for q in rp_.split(",") if Path(q).exists()]
    gone = [q for q in rp_.split(",") if not Path(q).exists()]
    if gone:
        print(f"견줄 점수 묶음 {rn_}: 없는 표 {gone} (건너뜀)")
    assert REF, "견줄 점수 표가 하나도 없습니다."
px_paths = [q for v in SETS.values() for q in v]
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


T_CLEAN, TN_CLEAN, st_c = full_T(f"cand={a.oof}")
T_S42, TN_S42, st_o = full_T(f"h22s42={a.oof_s42}")
print(f"전체 OOF T (v15 게이트 뒤, β {CFG['b3_x_beta']}): {LAB} [{a.oof}] {T_CLEAN} (nested {TN_CLEAN}) | 원 seed 42 {T_S42} | B3k 상수 {T_B3K} | X {st_c['used']} / {st_c['x']}")
summary["T"] = dict(clean=T_CLEAN, clean_nested=TN_CLEAN, s42=T_S42, b3k=T_B3K)
K_REF = f"{a.ref_label} · {a.ref_label} 전체 OOF T"
if REF:
    T_REF, TN_REF, st_r = full_T(f"ref={a.ref_oof}")
    PX_REF = R.PxScores(REF)
    print(f"견줄 점수 {a.ref_label}: 표 {[str(q) for q in REF]} → (i, j) {PX_REF.n:,}개 | 전체 OOF T [{a.ref_oof}] {T_REF} (nested {TN_REF}) | X {st_r['used']} / {st_r['x']}")
    summary["T"]["ref"], summary["T"]["ref_nested"], summary["ref"] = T_REF, TN_REF, dict(label=a.ref_label, px=[str(q) for q in REF], oof=a.ref_oof)

PXS = {k: R.PxScores(v) for k, v in SETS.items()}
PX = R.PxScores(next(iter(SETS.values())))
if len(PXS) > 1:  # 시드 평균: 모든 묶음에 있는 (id_i, id_j)만, 머리별 단순 평균
    common = set.intersection(*[set(x.s) for x in PXS.values()])
    PX.s = {k: {n: float(np.mean([x.s[k][n] for x in PXS.values()])) for n in ("gem", "glm", "fg53", "fgfl")} for k in common}
    PX.n = len(PX.s)
for k, x in PXS.items():
    print(f"대리 순서쌍 점수 묶음 {k}: {[str(q.relative_to(ROOT)) if q.is_absolute() and ROOT in q.parents else str(q) for q in SETS[k]]} → (i, j) {x.n:,}개")
print(f"{LAB} 대리 순서쌍 점수: 묶음 {list(PXS)}{' 의 평균' if len(PXS) > 1 else ''} → (i, j) {PX.n:,}개")
summary["label"], summary["sets"] = LAB, {k: [str(q) for q in v] for k, v in SETS.items()}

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
        check(f"V3 {tag}: {LAB} 점수 표가 필요한 순서쌍을 모두 가짐", not miss and all((j, i, n) in set(pairs) for i, j, n in pairs), f"필요 {len(pairs)}개, 빠진 것 {len(miss)}개")
        if REF:
            miss_r = PX_REF.missing(ids, pairs)
            check(f"V3 {tag}: {a.ref_label} 점수 표가 필요한 순서쌍을 모두 가짐", not miss_r, f"필요 {len(pairs)}개, 빠진 것 {len(miss_r)}개")
            miss = miss or miss_r
        if miss:
            continue
        nx = int(sum(len(st[n][0]) for n in NAMES))
        res = {}
        xc = R.x_path(g, G0, cl, PX.fn(ids), T_CLEAN)
        res[K_MAIN] = (xc, R.final_path(g, xc["G2"], cl))
        xb = R.x_path(g, G0, cl, PX.fn(ids), T_B3K)
        res[K_B3K] = (xb, R.final_path(g, xb["G2"], cl))
        if REF:
            xr_ = R.x_path(g, G0, cl, PX_REF.fn(ids), T_REF)
            res[K_REF] = (xr_, R.final_path(g, xr_["G2"], cl))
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
        if REF:  # R13 ②: (구성 + X[주 점수]) − (구성 + X[견줄 점수]) 짝 차이
            print(f"  -- 짝 차이: (구성 + X[{LAB}]) − (구성 + X[{a.ref_label}])\n{HEAD}")
            for sn, keep in [("모든 행", None)] + ([("겹친 행 뺌", ~ov)] if ov.any() else []) + (
                    [("H41 부분", S["part"] == 0), ("새 행 부분", S["part"] == 1)] if nm == "B" else []):
                r = boot(S, res[K_REF][1], res[K_MAIN][1], keep)
                summary["cmp"][tag][f"{K_MAIN} − {K_REF} [{sn}]"] = r
                print(f"| {tag} [{sn}] | ({LAB}) − ({a.ref_label}) | {fmt(r)} | {nx} / {len(pairs)} |")
            ca = g["b3_x_cdict"](pairs, np.asarray(PX.fn(ids)(pairs), dtype=np.float64))
            cb = g["b3_x_cdict"](pairs, np.asarray(PX_REF.fn(ids)(pairs), dtype=np.float64))
            keys_ = [(n, (i, j)) for i, j, n in pairs if i < j]
            crr = corr({k: ca[k[0]][k[1]] for k in keys_}, {k: cb[k[0]][k[1]] for k in keys_}, keys_)
            summary["cmp"][tag]["score_agree_vs_ref"] = crr
            print(f"  대칭화 점수 c: {LAB} 대 {a.ref_label} (짝 {len(keys_)}개) {crr} | 1순위가 다른 행 {int((res[K_REF][1] != res[K_MAIN][1]).sum())}")
        # 점수 비교 (clean 대 원 seed 42): 대칭화 c, 겹친 행이 든 순서쌍 / 그 밖
        if c in S["s_by_seed"]:
            cc = g["b3_x_cdict"](pairs, np.asarray(PX.fn(ids)(pairs), dtype=np.float64))
            co = g["b3_x_cdict"](pairs, S["s_by_seed"][c].mean(0) if a.orig == "mean" else S["s_by_seed"][c][int(a.orig)])
            keys = [(n, (i, j)) for i, j, n in pairs if i < j]
            fa, fb = {k: cc[k[0]][k[1]] for k in keys}, {k: co[k[0]][k[1]] for k in keys}
            ko = [k for k in keys if ov[k[1][0]] or ov[k[1][1]]]
            kn = [k for k in keys if not (ov[k[1][0]] or ov[k[1][1]])]
            cr = dict(all=corr(fa, fb, keys), overlap=corr(fa, fb, ko), rest=corr(fa, fb, kn))
            summary["cmp"][tag]["score_agree_vs_orig"] = dict(orig=a.orig, **cr)
            print(f"  대칭화 점수 c: {LAB} 대 원 모델({ {'0': 'seed 42', '1': 'seed 142', 'mean': '두 시드 평균'}[a.orig] }) (짝 {len(keys)}개) | 전체 {cr['all']} | 겹친 행이 든 짝 {cr['overlap']} | 그 밖 {cr['rest']}")
        # 목표 5개 라벨 recall 차이 (주 구성)
        pm = res[K_MAIN][1]
        rec = {lab: (float((p0[S["y"] == S["labels"].index(lab)] == S["labels"].index(lab)).mean()), float((pm[S["y"] == S["labels"].index(lab)] == S["labels"].index(lab)).mean()))
               for lab in TARGET5}
        summary["cmp"][tag]["recall_target5"] = rec
        print(f"  목표 5개 라벨 recall (구성 → + X 슬롯[{LAB}]): " + ", ".join(f"{k} {v[0]:.3f} → {v[1]:.3f}" for k, v in rec.items())
              + f" | 1순위가 바뀐 행 {int((p0 != pm).sum())}")

# ---------------------------------------------------------------- 보고 입력 (R11: 문턱 없음, 보고만)
print("\n== 보고 입력 (R13 design.md 5.2. 판정은 S1)")
sh = lambda r: f"{r['delta']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] P {r['p_pos']:.3f} 고침 {r['fix']} / 망침 {r['broke']}"
lines = []
for main in ("B·v15", "A·v15", "H41·v15"):
    if main not in ROWS:
        lines.append(f"보고 입력[{main}]: 없음 ({'점수 표에 빠진 순서쌍이 있거나 ' if main.split('·')[0] in SAMPLES else ''}표본 없음)")
        continue
    C = summary["cmp"][main]
    rd, ro, rz = C[f"{K_MAIN} − 점수 0 [모든 행]"], C[f"{K_MAIN} [모든 행]"], C["대조: 점수 0 [모든 행]"]
    rdb, rdn = C[f"{K_B3K} − 점수 0 [모든 행]"], C.get(f"{K_MAIN} − 점수 0 [겹친 행 뺌]")
    b3 = summary["cmp"].get(main.replace("v15", "b3"), {}).get(f"{K_MAIN} − 점수 0 [모든 행]")
    lines.append(f"보고 입력[{main}]: ③ 점수가 더한 몫 (v15 + X[{LAB}]) − (v15 + X[점수 0]), 표본 {main} {rd['n']:,}행 ΔBA {rd['delta']:+.4f} [{rd['lo']:+.4f}, {rd['hi']:+.4f}] "
                 f"P(Δ > 0) {rd['p_pos']:.3f} 고침 {rd['fix']} / 망침 {rd['broke']} f {rd['f']:.4f} | X 슬롯 {ROWS[main]['nx']}개, 순서쌍 {ROWS[main]['npairs']}개 | T {T_CLEAN} "
                 f"| 겹친 행 뺌 {sh(rdn) if rdn else '없음'} | B3k 상수 T {sh(rdb)} | 원 값 (v15 + X[{LAB}]) − v15 {sh(ro)} | "
                 f"대조 (v15 + X[점수 0]) − v15 {sh(rz)} | 8B 더하기 구성의 같은 몫 {sh(b3) if b3 else '없음'}")
    if REF:
        rr, rrn = C[f"{K_MAIN} − {K_REF} [모든 행]"], C.get(f"{K_MAIN} − {K_REF} [겹친 행 뺌]")
        rrz = C[f"{K_REF} − 점수 0 [모든 행]"]
        lines.append(f"보고 입력[{main}] 짝 차이: (v15 + X[{LAB}]) − (v15 + X[{a.ref_label}]) 표본 {main} {rr['n']:,}행 ΔBA {rr['delta']:+.4f} [{rr['lo']:+.4f}, {rr['hi']:+.4f}] "
                     f"P(Δ > 0) {rr['p_pos']:.3f} 고침 {rr['fix']} / 망침 {rr['broke']} f {rr['f']:.4f} | 겹친 행 뺌 {sh(rrn) if rrn else '없음'} | "
                     f"견줄 점수가 더한 몫 (v15 + X[{a.ref_label}]) − (v15 + X[점수 0]) {sh(rrz)}")
if REF and "B·v15" in ROWS:  # 미리 적은 ② (design.md 5.2): 주 점수가 ep2이고 견줄 점수가 R8 clean s42일 때만 판정 입력
    rr = summary["cmp"]["B·v15"][f"{K_MAIN} − {K_REF} [모든 행]"]
    rd_ = "대리 몫을 키움" if rr["p_pos"] >= 0.90 else ("대리 몫을 줄임" if rr["p_pos"] <= 0.10 else "못 가림")
    lines.append(f"판정 입력 ②{'' if a.judge else ' (보고만, 판정 입력 아님)'}: 표본 B (v15 + X[{LAB}]) − (v15 + X[{a.ref_label}]) ΔBA {rr['delta']:+.4f} "
                 f"[{rr['lo']:+.4f}, {rr['hi']:+.4f}] P(Δ > 0) {rr['p_pos']:.3f} (문턱 ≥ 0.90 / ≤ 0.10) → 미리 적은 해석 \"{rd_}\"")
print("\n".join(lines))
bad = [k for k, v in summary["checks"].items() if not v["ok"]]
hard = [k for k in bad if not k.startswith("V3 ")]   # V3(점수 표에 빠진 순서쌍)은 그 표본만 값을 내지 않음. 그 밖의 실패는 전체 실패
summary["report_input"] = dict(lines=lines, checks_ok=bool(okall), failed=bad)
with open(OUT / f"r13_proxy_eval_{a.tag}.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
print(f"저장: {OUT / f'r13_proxy_eval_{a.tag}.json'}")
if bad:
    print(f"통과하지 못한 점검 {len(bad)}개: {bad}")
print("### R13 PROXY EVAL 끝" if not hard else "### R13 PROXY EVAL 실패")
sys.exit(0 if not hard else 1)
