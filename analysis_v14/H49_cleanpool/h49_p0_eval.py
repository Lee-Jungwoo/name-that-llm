"""실험 14-H49 P0 평가 (design.md 5.2 B1~B8, 5.3 R1~R6, 5.4 판정 입력 줄). CPU만, 재학습 없음. 대회 지문 원문은 출력하지 않습니다.
틀: analysis_v14/H35_wavg/h35_p0_eval.py (하이브리드, bootstrap, G2 근사, 판정 입력 줄을 R4 앞에 출력). 군 이름만 바꿈:
  X = H49_s, 기준 = C_s (s ∈ 42·1042), 참고 V11s1_s = out/v14/H35/h35_fold0_logits.npz의 C0_s (없으면 B7 건너뜀).

입력 (out/v14/H49/, 이 PC GPU 실행 산출물): h49_fold0_logits.npz (ids, y, rows, H49_s, C_s, S1_H49, S1_C, S1b_H49, S1b_C), h49_gpu.json,
  h49_gpu.log (R2), deb_curve_v14h49_H49.csv·deb_curve_v14h49_C.csv (B6, R1).
비교 (읽기만): V11 = out/v11/H4/ntl_deb_v11h4_oof.npz (md5 0a60a248…), n-gram·LoRA = analysis_v10/oof_v10.npz, fold = analysis_v4/oof_v4.npz,
  R4(G2) = out/v12/H3/sim_runs.csv ba_BASE.
지표 (h35_p0_eval.py 정의 그대로):
  B1 단독: fold 0 540행 argmax BA, 평균 엔트로피 H(p_i)(온도 1), NLL(라벨 평활 없음). Δ_s = H49_s − C_s, Δ̄ = 두 시드 평균.
  B2 교체 블렌드 SK: V11 DeBERTa OOF에서 fold 0 행만 군 로짓으로 바꾼 하이브리드 -> h1lib Blend(분기별 온도, 0.6/0.2/0.2, 회사 게이트)
    -> sinkhorn_balance(ρ 0.35, 2,699행) -> fold 0 540행 BA. bootstrap: fold 0 30프롬프트 paired 1,000회(seed 0), 두 시드 평균.
  B3 고침/망침: H_{C_s} SK 오답 -> H_{H49_s} 정답(고침), 반대(망침), 두 시드 합.
  B4 G2 경로 fold 0 근사: sim_h23.py P 시나리오 7개(m18 R 1, 나머지 R 20). Δ̄_f0 = P 6개 평균 Δ의 평균(두 시드 평균), P7_f0 = 7개 중 최솟값.
  B5 라벨별 SK recall Δ (fold 0, 18라벨), 목표 4쌍 단독 쌍 AUC Δ.   B6 Stage 1만·1b만: 곡선 끝 값(train 2,699행 검증 손실·BA), fold 0 단독 BA.
  B7 H49 − V11s1, C − V11s1 (B1·B2·B3, 시드별).   B8 두 군 1순위 불일치율(단독, 시드별), 같은 군 시드 사이 불일치율.
출력 순서: R2·R3·R5·R1 -> B1·B2·B3·B4 -> **판정 입력 줄(P0-1~4)** -> JSON 저장 -> B5~B8, 시간 -> R4(마지막).
--selftest (R6): 모든 H49_s = C_s -> 모든 Δ 정확히 0, 고침 = 망침 = 0. npz가 없으면 C_s·S1·S1b 자리에 V11 fold 0 로짓을 씀.
사용: $PY -I -W ignore analysis_v14/H49_cleanpool/h49_p0_eval.py [--selftest]
끝 표시: "### H49 P0 평가 끝" (selftest: "### H49 P0 selftest 끝"), 실패: "### H49 P0 평가 실패".
"""
import argparse
import hashlib
import json
import math
import re
import sys
import time
import traceback
import warnings
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis_v12" / "H1_blend_w"))
sys.path.insert(0, str(ROOT / "analysis_v11" / "H1_assign"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from common import CLUSTER_DISTANCE, SINKHORN, SINKHORN_MIN_ROWS, _lsm, fast_clusters, load_oof  # noqa: E402
from common import bas as c_bas  # noqa: E402
from common import sinkhorn_balance as c_sinkhorn  # noqa: E402
from h1lib import DEB_PATHS, LABELS, W_BASE, Blend, bas, load_base, load_deb, lsm, sinkhorn_balance  # noqa: E402

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--dir", default=str(ROOT / "out/v14/H49"))
ap.add_argument("--R", type=int, default=20)
args = ap.parse_args()
P = Path(args.dir).resolve()
NPZ, GJSON, GLOG = P / "h49_fold0_logits.npz", P / "h49_gpu.json", P / "h49_gpu.log"
CURVE = {a: P / f"deb_curve_v14h49_{a}.csv" for a in ("H49", "C")}
OUT_JSON = P / ("p0_eval_selftest.json" if args.selftest else "p0_eval.json")
FAIL = "### H49 P0 평가 실패"
T0 = time.time()
V11_F0 = 0.6019
R1_S1B_MIN, R1_LO, R1_HI = 0.50, 0.55, 0.65
R4_REF, R4_TOL = dict(SK=0.6446, M2=0.6420), 0.0005
R4_LOCAL_M2 = 0.6431  # 12-04 개정: 이 PC(BLAS) 기준값 (H46 이 PC R4 M2). R4는 보고만, 멈추지 않음
NOISE = 0.007  # 12-04 개정: |Δ| < +0.007이면 "잡음 안"
V11_MD5 = "0a60a248727c24690b0f29f8a5097108"
BASE_MD5 = "917265658911f15661869fc4c06bb23c"
H35_NPZ, H35_MD5 = ROOT / "out/v14/H35/h35_fold0_logits.npz", "ef4a96dce8b0d9dd02ebcb1620d87621"
H3_CSV = ROOT / "out/v12/H3/sim_runs.csv"
SEEDS = [42, 1042]
X, B = "H49", "C"
PAIRS4 = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
          ("claude-fable-5", "glm-5.3")]
FOCUS = ["glm-5.3", "glm-5.3-flash", "gemini-3.7-flash", "gemini-3.8-flash"]
L2I = {l: i for i, l in enumerate(LABELS)}
K = len(LABELS)
N_BOOT = 1000
P6 = ["m18", "m12", "m9", "m6", "m3", "mvar"]
P7 = P6 + ["imb"]


def say(*a):
    print(f"[{(time.time() - T0) / 60:5.1f}분]", *a, flush=True)


def stop(msg, code=2):
    say(f"{FAIL}: {msg}")
    sys.exit(code)


def tf(v):
    return "참" if v else "거짓"


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def fast_ba(y, p):
    tot = np.bincount(y, minlength=K)
    hit = np.bincount(y[p == y], minlength=K)
    m = tot > 0
    return float((hit[m] / tot[m]).mean())


def ent_nll(Xl, y):
    lp = lsm(Xl.astype(np.float64))
    p = np.exp(lp)
    return float((-(p * lp).sum(1)).mean()), float(-lp[np.arange(len(y)), y].mean())


def pair_auc(Xl, y, a, b):
    lp = lsm(Xl.astype(np.float64))
    ia, ib = L2I[a], L2I[b]
    m = np.isin(y, [ia, ib])
    return float(roc_auc_score(y[m] == ia, lp[m, ia] - lp[m, ib]))


# ---------------------------------------------------------------- γ(n_c) 셀 (H6, 읽어서 exec만; sim_h23.py와 같음)
_ns = dict(np=np)
exec(compile((ROOT / "analysis_v11/H6_gamma_nc/gamma_cell.py").read_text(encoding="utf-8"), "gamma_cell.py", "exec"), _ns)
GAMMA_FNS, center_by_cluster_gamma = _ns["GAMMA_FNS"], _ns["center_by_cluster_gamma"]
G2 = GAMMA_FNS["G2"]


def arm_lp(S, cl, fn):
    lp = center_by_cluster_gamma(S, cl, fn)
    if len(S) >= SINKHORN_MIN_ROWS:
        lp = c_sinkhorn(lp, SINKHORN["rho"], SINKHORN["n_iter"], SINKHORN["damping"])
    return lp


def read_curve(arm):
    p = CURVE[arm]
    return pd.read_csv(p) if p.exists() else None


def r2_check(info):
    """R2: 군마다 행 N 같음, Stage 1·1b 스텝 같음, warmup(0.1·0.05), lr, 배치 seed 42·43, Stage 2 행 2,159·스텝 270·warmup 27, 사전학습 md5,
    토크나이저, float16, grad ckpt 켬, fold = oof_v4."""
    if not GLOG.exists():
        say(f"R2: {GLOG} 없음 -> 건너뜀")
        return None, {}
    s = GLOG.read_text(encoding="utf-8", errors="replace")
    N = info.get("N")
    mm = re.search(r"사전학습 가중치 .* md5 ([0-9a-f]{32})", s)
    mps = re.findall(r"연산 정밀도 (\S+)", s)
    mf = re.search(r"fold별 검증 행 수: (\[[\d, ]+\])", s)
    mt = re.search(r"R2 토크나이저: train ([\d,]+)행 중 .* 같은 행 ([\d,]+), 다른 행 (\d+) \(허용 (\d+)\)", s)
    items = [("사전학습 md5", mm and mm.group(1) == BASE_MD5, mm and mm.group(1)),
             ("연산 정밀도 (모든 build)", bool(mps) and all(p == "torch.float16" for p in mps), mps),
             ("fold = oof_v4", mf and mf.group(1) == "[540, 540, 540, 539, 540]", mf and mf.group(1)),
             ("토크나이저 (다른 행 ≤ 허용)", mt and int(mt.group(3)) <= int(mt.group(4)), mt and mt.group(0)[:160])]
    over, steps = {}, {}
    exp = {"stage1": (2e-5, 4e-4, 0.1, 42), "stage1b": (1e-5, 2e-4, 0.05, 43)}
    for arm in (X, B):
        for st, (lr, lh, wf, bseed) in exp.items():
            nm = re.escape(f"[{arm}-{st}]")
            m = re.search(nm + r" 행 ([\d,]+)개 \| 스텝 (\d+) .*\| warmup (\d+) \| 최대 lr 본체 ([\d.e+-]+) / 헤드 ([\d.e+-]+) \| 배치 seed (\d+)", s)
            md = re.search(nm + r" 완료: (\d+)스텝, 비정상 손실로 건너뜀 (\d+)회, fp16 overflow로 건너뛴 갱신 (\d+)회", s)
            gc_ = re.search(nm + r" grad ckpt 확인 .* -> (\S+)", s)
            n_st = math.ceil(math.ceil(N / 8) / 2) if N else None
            w_exp = max(1, int(n_st * wf)) if n_st else None
            items += [(f"{arm} {st} 행 = N {N}", m and N is not None and int(m.group(1).replace(",", "")) == N, m and m.group(1)),
                      (f"{arm} {st} 스텝 = ⌈⌈N/8⌉/2⌉ {n_st}", m and n_st is not None and int(m.group(2)) == n_st, m and m.group(2)),
                      (f"{arm} {st} warmup = {w_exp}", m and w_exp is not None and int(m.group(3)) == w_exp, m and m.group(3)),
                      (f"{arm} {st} lr 본체/헤드 {lr:g}/{lh:g}", m and float(m.group(4)) == lr and float(m.group(5)) == lh, m and f"{m.group(4)} / {m.group(5)}"),
                      (f"{arm} {st} 배치 seed {bseed}", m and m.group(6) == str(bseed), m and m.group(6)),
                      (f"{arm} {st} 끝까지", md and n_st is not None and int(md.group(1)) == n_st, md and md.group(0)),
                      (f"{arm} {st} grad ckpt 켬", gc_ and gc_.group(1) == "켬", gc_ and gc_.group(1))]
            over[f"{arm}-{st}"] = (int(md.group(2)), int(md.group(3))) if md else None
            steps[f"{arm}-{st}"] = int(m.group(2)) if m else None
        for sd in SEEDS:
            nm = re.escape(f"[{arm}-stage2-fold0-s{sd}]")
            m = re.search(nm + r" 행 ([\d,]+)개 \| 스텝 (\d+) .*\| warmup (\d+) \| 최대 lr 본체 ([\d.e+-]+) / 헤드 ([\d.e+-]+) \| 배치 seed (\d+)", s)
            md = re.search(nm + r" 완료: (\d+)스텝, 비정상 손실로 건너뜀 (\d+)회, fp16 overflow로 건너뛴 갱신 (\d+)회", s)
            gc_ = re.search(nm + r" grad ckpt 확인 .* -> (\S+)", s)
            items += [(f"{arm} s{sd} 행 2,159", m and m.group(1) == "2,159", m and m.group(1)),
                      (f"{arm} s{sd} 스텝 270", m and m.group(2) == "270", m and m.group(2)),
                      (f"{arm} s{sd} warmup 27", m and m.group(3) == "27", m and m.group(3)),
                      (f"{arm} s{sd} lr 1e-5/2e-4", m and float(m.group(4)) == 1e-5 and float(m.group(5)) == 2e-4, m and f"{m.group(4)} / {m.group(5)}"),
                      (f"{arm} s{sd} 배치 seed {sd}", m and m.group(6) == str(sd), m and m.group(6)),
                      (f"{arm} s{sd} 270스텝 끝까지", md and md.group(1) == "270", md and md.group(0)),
                      (f"{arm} s{sd} grad ckpt 켬", gc_ and gc_.group(1) == "켬", gc_ and gc_.group(1))]
            over[f"{arm}-s{sd}"] = (int(md.group(2)), int(md.group(3))) if md else None
    items.append(("Stage 1·1b 스텝 두 군 같음", steps.get("H49-stage1") is not None and steps.get("H49-stage1") == steps.get("C-stage1")
                  == steps.get("H49-stage1b") == steps.get("C-stage1b"), steps))
    for k, okk, txt in items:
        say(f"  R2 {k}: {txt} -> {'맞음' if okk else '틀림'}")
    ok = all(bool(o) for _, o, _ in items)
    say(f"  R2 -> {'맞음' if ok else '틀림'}")
    return ok, dict(items={k: str(t) for k, _, t in items}, skipped_overflow=over, steps=steps)


def main():
    say(f"== H49 P0 평가 시작 ({'selftest R6' if args.selftest else '본'}) ==")
    if md5(DEB_PATHS["H4"]) != V11_MD5:
        stop("V11 OOF md5 다름")
    D = load_base()
    y, folds, pid, fold = D["y"], D["folds"], D["pid"], D["fold"]
    N = len(y)
    v11 = load_deb(DEB_PATHS["H4"], D).astype(np.float32)
    f0 = folds[0][1]
    yf = y[f0]
    res = {"mode": "selftest" if args.selftest else "main"}
    info = {}
    L = {}
    if NPZ.exists():
        z = np.load(NPZ)
        say(f"입력 {NPZ.relative_to(ROOT)}: {NPZ.stat().st_size:,}B, md5 {md5(NPZ)}, 수정 {time.strftime('%F %T', time.localtime(NPZ.stat().st_mtime))}, "
            f"키 {sorted(z.files)}")
        if not ((z["ids"] == D["ids"][f0]).all() and (z["y"] == yf).all() and (z["rows"] == f0).all()):
            stop("npz ids/y/rows가 oof_v4 fold 0과 다름")
        L = {k: z[k].astype(np.float32) for k in z.files if k not in ("ids", "y", "rows")}
        if GJSON.exists():
            info = json.loads(GJSON.read_text())
            say(f"입력 {GJSON.relative_to(ROOT)}: md5 {md5(GJSON)}")
        res["npz_md5"] = md5(NPZ)
    elif not args.selftest:
        stop(f"{NPZ} 없음")
    if args.selftest:
        for k in [f"{B}_{s}" for s in SEEDS] + [f"S1_{X}", f"S1_{B}", f"S1b_{X}", f"S1b_{B}"]:
            if k not in L:
                say(f"selftest: {k} 없음 -> V11 fold 0 로짓을 씁니다.")
                L[k] = v11[f0].copy()
        for s in SEEDS:
            L[f"{X}_{s}"] = L[f"{B}_{s}"].copy()
        L[f"S1_{X}"], L[f"S1b_{X}"] = L[f"S1_{B}"].copy(), L[f"S1b_{B}"].copy()
        say("R6: 모든 H49_s = C_s (S1·S1b도 H49 = C)")
    need = [f"{a}_{s}" for a in (X, B) for s in SEEDS]
    if not all(k in L for k in need):
        stop(f"판정 로짓 {need} 중 없는 것: {[k for k in need if k not in L]}")
    if H35_NPZ.exists():
        hm = md5(H35_NPZ)
        zh = np.load(H35_NPZ)
        if (zh["rows"] == f0).all():
            for s in SEEDS:
                if f"C0_{s}" in zh.files:
                    L[f"V11s1_{s}"] = zh[f"C0_{s}"].astype(np.float32)
        say(f"참고 V11s1: {H35_NPZ.relative_to(ROOT)} md5 {hm} (기대 {H35_MD5}) -> {'같음' if hm == H35_MD5 else '다름'} | 키 "
            f"{[k for k in L if k.startswith('V11s1')]}")
        res["V11s1_md5"] = hm
    else:
        say(f"참고 V11s1: {H35_NPZ} 없음 -> B7 건너뜀")
    has_ref = all(f"V11s1_{s}" in L for s in SEEDS)
    say(f"로짓 {len(L)}개: {sorted(L)}")

    # ---- R2, R3, R5
    if not args.selftest:
        r2, r2d = r2_check(info)
        res["R2"] = dict(ok=r2, **r2d)
        bad = {k: int((~np.isfinite(v)).sum()) for k, v in L.items()}
        so = r2d.get("skipped_overflow", {})
        s2ok = all(so.get(f"{a}-s{s}") is not None and so[f"{a}-s{s}"][1] <= 3 for a in (X, B) for s in SEEDS)
        r3 = all(v == 0 for v in bad.values()) and s2ok
        say(f"R3 로짓 NaN/inf 개수 합 {sum(bad.values())} (키별 {bad}) | 단계별 (비정상 손실 건너뜀, fp16 overflow로 건너뛴 갱신) {so} "
            f"(Stage 2 overflow ≤ 3, Stage 1·1b는 보고) -> {'맞음' if r3 else '틀림'}" + ("" if r3 else " | S2에 알림"))
        res["R3"] = dict(ok=r3, nonfinite=bad, skipped_overflow=so)
        r5 = info.get("R5", {})
        r5p = info.get("r5_pre", {})
        say(f"R5 사전 점검(시작 모델 두 번): {r5p} | R5 두 군 Stage 1 0스텝 검증: H49 {r5.get('H49')} | C {r5.get('C')} | 차이 손실 "
            f"{r5.get('d_loss')} BA {r5.get('d_ba')} (≤ 1e-4) -> {'맞음' if r5.get('ok') and r5p.get('ok') else '틀림'}")
        res["R5"] = dict(ok=bool(r5.get("ok") and r5p.get("ok")), final=r5, pre=r5p)

    # ---- R1
    b1 = {k: bas(yf, L[k].argmax(1)) for k in L}
    b1["V11"] = bas(yf, v11[f0].argmax(1))
    cvC = read_curve(B)
    s1b_end = None
    if cvC is not None:
        c = cvC[(cvC.stage == f"{B}-stage1b") & cvC.val_ba.notna()]
        s1b_end = float(c.val_ba.iloc[-1]) if len(c) else None
    r1a = s1b_end is not None and s1b_end >= R1_S1B_MIN
    r1b = R1_LO <= b1[f"{B}_42"] <= R1_HI
    say(f"R1 C 군 Stage 1b 끝 train 2,699행 검증 BA {s1b_end} (≥ {R1_S1B_MIN}) -> {tf(r1a)} | C_42 fold 0 단독 BA {b1[f'{B}_42']:.4f} "
        f"([{R1_LO}, {R1_HI}]) -> {tf(r1b)} | 참고: V11 fold 0 {b1['V11']:.4f} (기록 {V11_F0}), v10 Stage 1 끝 0.557, H35 C0_42 0.6074"
        + (f", 이 파일 V11s1_42 {b1['V11s1_42']:.4f}" if has_ref else "") + f" -> R1 {'맞음' if (r1a and r1b) else '틀림'}")
    res["R1"] = dict(ok=bool(r1a and r1b), c_stage1b_end_val_ba=s1b_end, c42_f0=b1[f"{B}_42"])
    if not (r1a and r1b) and not args.selftest:
        say("R1 틀림: 설계 5.3에 따라 코드 문제로 보고 멈춤 대상 (아래 숫자는 참고). S3가 S2에 알림.")

    # ---- 하이브리드
    arms = [f"{a}_{s}" for a in (X, B) for s in SEEDS] + ([f"V11s1_{s}" for s in SEEDS] if has_ref else [])
    cache, GS = {}, {}

    def run_hyb(name, X0):
        deb = v11.copy()
        deb[f0] = X0
        b = Blend(D["ng"], D["lora"], deb, y, folds)
        G = b.gate(b.blend(W_BASE))
        S = sinkhorn_balance(G)
        cache[name] = dict(sk=S.argmax(1), gate=G.argmax(1), T=b.T, G=G)
        bh = Blend(D["ng"], D["lora"], deb, y, folds, lsm_fn=_lsm)
        GS[name] = bh.gate(bh.blend(W_BASE))
    t = time.time()
    run_hyb("V11", v11[f0])
    for k in arms:
        run_hyb(k, L[k])
    run_hyb("back", v11[f0])
    say(f"하이브리드 {len(cache)}개 Blend·게이트·SK (+ _lsm 게이트) {time.time() - t:.0f}초 | 온도 V11 {cache['V11']['T']} / C_42 {cache['C_42']['T']} / "
        f"H49_42 {cache['H49_42']['T']}")
    back = bool((cache["back"]["sk"] == cache["V11"]["sk"]).all() and np.array_equal(cache["back"]["G"], cache["V11"]["G"])
                and np.array_equal(GS["back"], GS["V11"]))
    say(f"되돌림 점검: 하이브리드 fold 0을 V11 로짓으로 되돌리면 SK 예측·게이트 점수(두 lsm)가 V11과 같음 -> {'맞음' if back else '틀림'}")
    if not back:
        stop("되돌림 점검 어긋남 (코드 문제)")
    skf = {k: fast_ba(yf, v["sk"][f0]) for k, v in cache.items()}

    pf = pid[f0]
    up = np.unique(pf)
    rows_of = [np.where(pf == p)[0] for p in up]
    rng = np.random.default_rng(0)
    picks = [np.concatenate([rows_of[i] for i in rng.integers(0, len(up), len(up))]) for _ in range(N_BOOT)]

    def boot_ds(xa, xb):
        pa_, pb_ = cache[xa]["sk"][f0], cache[xb]["sk"][f0]
        return np.array([fast_ba(yf[r], pa_[r]) - fast_ba(yf[r], pb_[r]) for r in picks])

    def bsum(ds):
        return dict(p=float((ds > 0).mean()), lo=float(np.quantile(ds, 0.025)), hi=float(np.quantile(ds, 0.975)))

    def fixbrk(xa, xb):
        pa_, pb_ = cache[xa]["sk"][f0], cache[xb]["sk"][f0]
        return int(((pb_ != yf) & (pa_ == yf)).sum()), int(((pb_ == yf) & (pa_ != yf)).sum()), int((pa_ != pb_).sum())

    # ---- B1
    say("== B1 fold 0 DeBERTa 단독 (540행): argmax BA | 평균 엔트로피 H(p_i) (온도 1) | NLL (라벨 평활 없음). Δ = H49 − C (같은 시드) ==")
    EN = {k: ent_nll(L[k], yf) for k in L}
    EN["V11"] = ent_nll(v11[f0], yf)
    B1 = {}
    for s in SEEDS:
        for a in (X, B):
            k, c = f"{a}_{s}", f"{B}_{s}"
            B1[k] = dict(ba=b1[k], ent=EN[k][0], nll=EN[k][1], d_ba=b1[k] - b1[c], d_ent=EN[k][0] - EN[c][0], d_nll=EN[k][1] - EN[c][1])
            say(f"  {k:9s}: BA {b1[k]:.4f} ({b1[k] - b1[c]:+.4f}) | H {EN[k][0]:.4f} ({EN[k][0] - EN[c][0]:+.4f}) | NLL {EN[k][1]:.4f} ({EN[k][1] - EN[c][1]:+.4f})")
    b1d = float(np.mean([B1[f"{X}_{s}"]["d_ba"] for s in SEEDS]))
    say(f"  B1 단독 BA Δ̄ (H49 − C, 두 시드 평균) {b1d:+.4f} ({b1d:+.6f}) | 시드별 " + ", ".join(f"{s} {B1[f'{X}_{s}']['d_ba']:+.4f}" for s in SEEDS))
    say(f"  V11       : BA {b1['V11']:.4f} | H {EN['V11'][0]:.4f} | NLL {EN['V11'][1]:.4f}")
    res["B1"] = dict(per=B1, dbar=b1d)

    # ---- B2·B3
    def b23(xn, bn):
        per, dss, fx_t, bk_t = {}, [], 0, 0
        for s in SEEDS:
            xa, xb = f"{xn}_{s}", f"{bn}_{s}"
            ds = boot_ds(xa, xb)
            dss.append(ds)
            fx, bk, ch = fixbrk(xa, xb)
            fx_t += fx
            bk_t += bk
            per[s] = dict(sk_x=skf[xa], sk_b=skf[xb], d=skf[xa] - skf[xb], boot=bsum(ds), fix=fx, brk=bk, changed=ch,
                          gate_x=fast_ba(yf, cache[xa]["gate"][f0]), gate_b=fast_ba(yf, cache[xb]["gate"][f0]),
                          sk_all_x=bas(y, cache[xa]["sk"]), sk_all_b=bas(y, cache[xb]["sk"]))
        return dict(per_seed={str(s): v for s, v in per.items()}, dbar=float(np.mean([per[s]["d"] for s in SEEDS])),
                    boot_mean=bsum((dss[0] + dss[1]) / 2), fix=fx_t, brk=bk_t)
    B2 = b23(X, B)
    say(f"== B2 교체 블렌드 SK fold 0 (540행) BA, Δ_s = H_H49_s − H_C_s | bootstrap(30프롬프트, {N_BOOT}회, seed 0) P(Δ > 0), 95% 구간 ==")
    for s in SEEDS:
        q = B2["per_seed"][str(s)]
        say(f"  시드 {s:4d}: H_H49 {q['sk_x']:.4f} vs H_C {q['sk_b']:.4f} -> Δ {q['d']:+.4f} ({q['d']:+.6f}) | P {q['boot']['p']:.3f} "
            f"[{q['boot']['lo']:+.4f}, {q['boot']['hi']:+.4f}] | 게이트 뒤 fold 0 {q['gate_x']:.4f} / {q['gate_b']:.4f} | 전체 2,699행 SK "
            f"{q['sk_all_x']:.4f} / {q['sk_all_b']:.4f}")
    bm = B2["boot_mean"]
    say(f"  두 시드 평균 Δ̄ {B2['dbar']:+.4f} ({B2['dbar']:+.6f}) | 두 시드 평균 bootstrap P(Δ̄ > 0) {bm['p']:.3f} [{bm['lo']:+.4f}, {bm['hi']:+.4f}]")
    say(f"  참고: H_V11 fold 0 SK {skf['V11']:.4f} | H_C_42 − V11 {skf['C_42'] - skf['V11']:+.4f} | H_C_1042 − V11 {skf['C_1042'] - skf['V11']:+.4f}")
    say("== B3 fold 0 SK 고침/망침 (H_C_s 기준 -> H_H49_s) ==")
    say("  " + " | ".join(f"시드 {s} 바뀜 {B2['per_seed'][str(s)]['changed']}, 고침 {B2['per_seed'][str(s)]['fix']}, 망침 {B2['per_seed'][str(s)]['brk']}"
                          for s in SEEDS) + f" || 두 시드 합 고침 {B2['fix']} / 망침 {B2['brk']}")
    res["B2"] = B2
    res["B3"] = dict(fix=B2["fix"], brk=B2["brk"])
    res["sk_f0"] = skf

    # ---- B4
    say(f"== B4 G2 경로 fold 0 근사 (P 시나리오 7개, R {args.R}, 거리 {CLUSTER_DISTANCE}) ==")
    _, y_o, train = load_oof()
    assert (y_o == y).all() and (train.id.values == D["ids"]).all()
    TEXT, PROMPT = train.text.values, train.prompt_id.values
    PROMPTS = np.unique(PROMPT)
    P_ROWS = {p: np.where(PROMPT == p)[0] for p in PROMPTS}
    ALL = np.arange(N)
    SCEN = {}

    def sub_m(rng, m):
        keep = []
        for p in PROMPTS:
            mm = m(rng) if callable(m) else m
            r = P_ROWS[p]
            keep.append(rng.choice(r, min(mm, len(r)), replace=False))
        return np.sort(np.concatenate(keep))

    def plain(rows):
        return dict(rows=rows, src=rows.copy(), yy=y[rows], merge=None)

    for m in (12, 9, 6, 3):
        SCEN[f"m{m}"] = (lambda rng, m=m: plain(sub_m(rng, m)), False)
    SCEN["m18"] = (lambda rng: plain(ALL.copy()), True)
    SCEN["mvar"] = (lambda rng: plain(sub_m(rng, lambda r: int(r.integers(2, 19)))), False)

    def _imb(rng):
        q = rng.uniform(0.4, 1.0, K)
        return plain(np.where(rng.random(N) < q[y])[0])
    SCEN["imb"] = (_imb, False)
    _CACHE = {}

    def clusters_for(rows, dist):
        key = (dist, zlib.crc32(rows.astype(np.int64).tobytes()), len(rows))
        if key not in _CACHE:
            _CACHE[key] = fast_clusters(TEXT[rows].tolist(), dist)
        return _CACHE[key]

    def make(name, seed):
        rng = np.random.default_rng([zlib.crc32(name.encode()), seed])
        return SCEN[name][0](rng)

    g2arms = ["V11"] + [f"{a}_{s}" for a in (X, B) for s in SEEDS]
    recs = []
    t = time.time()
    for name in P7:
        R = 1 if SCEN[name][1] else args.R
        for sd in range(R):
            dd = make(name, sd)
            rows, src, yy = dd["rows"], dd["src"], dd["yy"]
            cl = clusters_for(rows, CLUSTER_DISTANCE)
            m0 = fold[rows] == 0
            rec = dict(scen=name, seed=sd, n=len(rows), n_f0=int(m0.sum()))
            for a in g2arms:
                pr = arm_lp(GS[a][src], cl, G2).argmax(1)
                rec[f"f0_{a}"] = c_bas(yy[m0], pr[m0])
                rec[f"all_{a}"] = c_bas(yy, pr)
            recs.append(rec)
        say(f"  {name:5s} 끝 ({R}회) {time.time() - t:.0f}초")
    df = pd.DataFrame(recs)
    agg = df.groupby("scen", sort=False)
    B4 = {}
    for col in ("f0", "all"):
        sm = {s: {sc: float((agg.get_group(sc)[f"{col}_{X}_{s}"] - agg.get_group(sc)[f"{col}_{B}_{s}"]).mean()) for sc in P7} for s in SEEDS}
        dbar = {s: float(np.mean([sm[s][sc] for sc in P6])) for s in SEEDS}
        p7 = {s: float(min(sm[s].values())) for s in SEEDS}
        two = {sc: float(np.mean([sm[s][sc] for s in SEEDS])) for sc in P7}
        B4[col] = dict(scen_mean={str(s): v for s, v in sm.items()}, dbar={str(s): v for s, v in dbar.items()},
                       p7={str(s): v for s, v in p7.items()}, dbar2=float(np.mean(list(dbar.values()))), scen_mean2=two, p7_2=float(min(two.values())))
    for col, nm in (("f0", "fold 0 행"), ("all", "전체 행(참고)")):
        o = B4[col]
        say(f"  [{nm}] Δ̄ (P 6개) 시드 42 {o['dbar']['42']:+.4f} / 1042 {o['dbar']['1042']:+.4f} -> 두 시드 평균 {o['dbar2']:+.4f} ({o['dbar2']:+.6f}) | "
            f"P7 최솟값 시드 42 {o['p7']['42']:+.4f} / 1042 {o['p7']['1042']:+.4f} / 두 시드 평균 Δ의 최솟값 {o['p7_2']:+.4f} | 시나리오별 두 시드 평균 Δ: "
            + ", ".join(f"{sc} {v:+.4f}" for sc, v in o["scen_mean2"].items()))
    say("  참고 평균 BA (fold 0 행, 시나리오 평균): " + " | ".join(
        f"{sc}: V11 {agg.get_group(sc)['f0_V11'].mean():.4f}, C_42 {agg.get_group(sc)['f0_C_42'].mean():.4f}, H49_42 {agg.get_group(sc)['f0_H49_42'].mean():.4f}"
        for sc in P7))
    res["B4"] = B4
    csv_out = P / ("p0_sim_runs_selftest.csv" if args.selftest else "p0_sim_runs.csv")
    df.to_csv(csv_out, index=False)
    say(f"  반복별 값: {csv_out.relative_to(ROOT)} ({len(df)}행)")

    # ---- 판정 입력 줄 (R4 앞)
    say("== 판정 입력 (설계 5.4, 실행 전 고정. 판정은 S2. 12-04 개정: P0-1~4 모두 이 PC paired 값 H49_s − C_s) ==")
    p1 = b1d >= 0
    p2 = B2["dbar"] > 0
    p3 = B2["fix"] > B2["brk"]
    p4 = B4["f0"]["dbar2"] >= 0
    P0 = {"P0-1": bool(p1), "P0-2": bool(p2), "P0-3": bool(p3), "P0-4": bool(p4), "all": bool(p1 and p2 and p3 and p4)}
    say(f"  P0-1 입력: B1 단독 BA Δ̄ (H49 − C, 두 시드 평균) {b1d:+.4f} ({b1d:+.6f}) ≥ 0 -> {tf(p1)}")
    say(f"  P0-2 입력: B2 교체 블렌드 SK fold 0 Δ̄ {B2['dbar']:+.4f} ({B2['dbar']:+.6f}) > 0 -> {tf(p2)}")
    say(f"  P0-3 입력: B3 두 시드 합 고침 {B2['fix']} > 망침 {B2['brk']} -> {tf(p3)}")
    say(f"  P0-4 입력: B4 G2 경로 fold 0 근사 Δ̄_f0 {B4['f0']['dbar2']:+.4f} ({B4['f0']['dbar2']:+.6f}) ≥ 0 -> {tf(p4)} (참고 P7_f0 {B4['f0']['p7_2']:+.4f})")
    sdd = dict(B1=abs(B1[f"{X}_42"]["d_ba"] - B1[f"{X}_1042"]["d_ba"]), B2=abs(B2["per_seed"]["42"]["d"] - B2["per_seed"]["1042"]["d"]),
               B4=abs(B4["f0"]["dbar"]["42"] - B4["f0"]["dbar"]["1042"]))
    noise = {k: abs(v) < NOISE for k, v in (("B1", b1d), ("B2", B2["dbar"]), ("B4", B4["f0"]["dbar2"]))}
    say("  잡음 표시 (12-04 개정): " + " | ".join(f"{k} Δ̄ {v:+.4f} -> {'잡음 안 (|Δ| < +0.007)' if noise[k] else '잡음 밖'}, 두 시드 Δ 차이(1 SD 어림) {sdd[k]:.4f}"
                                             for k, v in (("B1", b1d), ("B2", B2["dbar"]), ("B4", B4["f0"]["dbar2"]))))
    res["noise"] = dict(in_noise=noise, seed_diff_sd=sdd)
    print(f"P0 입력 줄: P0-1 {tf(p1)} (B1 Δ̄ {b1d:+.4f}) | P0-2 {tf(p2)} (B2 Δ̄ {B2['dbar']:+.4f}) | P0-3 {tf(p3)} (고침 {B2['fix']} / 망침 {B2['brk']}) | "
          f"P0-4 {tf(p4)} (Δ̄_f0 {B4['f0']['dbar2']:+.4f}) | 넷 다 참: {tf(P0['all'])} | R1 {'맞음' if res['R1']['ok'] else '틀림'} "
          "(이 PC paired 값으로 판정, 12-04 개정)", flush=True)
    res["P0"] = P0
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    say(f"저장 {OUT_JSON.relative_to(ROOT)} (판정 입력까지)")

    # ---- B5 라벨별 SK recall Δ, 목표 4쌍 AUC Δ
    say("== B5 라벨별 SK recall (fold 0) Δ = H_H49_s − H_C_s, 두 시드 평균 ==")
    B5 = dict(recall={}, pair_auc={})
    for li, l in enumerate(LABELS):
        m = yf == li
        rx = [float((cache[f"{X}_{s}"]["sk"][f0][m] == li).mean()) for s in SEEDS]
        rb = [float((cache[f"{B}_{s}"]["sk"][f0][m] == li).mean()) for s in SEEDS]
        B5["recall"][l] = dict(n=int(m.sum()), H49=rx, C=rb, d_mean=float(np.mean(np.array(rx) - np.array(rb))))
    say("  " + " | ".join(f"{l}{'*' if l in FOCUS else ''} {B5['recall'][l]['d_mean']:+.3f} (n {B5['recall'][l]['n']})" for l in LABELS))
    say("== B5 목표 4쌍 fold 0 단독 쌍 AUC (log p(A) − log p(B)로 줄 세운 AUC), H49 − C ==")
    for a_, b_ in PAIRS4:
        r = {k: pair_auc(L[k], yf, a_, b_) for s in SEEDS for k in (f"{X}_{s}", f"{B}_{s}")}
        r["V11"] = pair_auc(v11[f0], yf, a_, b_)
        r["d_mean"] = float(np.mean([r[f"{X}_{s}"] - r[f"{B}_{s}"] for s in SEEDS]))
        B5["pair_auc"][f"{a_}|{b_}"] = r
        say(f"  {a_} · {b_}: " + " | ".join(f"시드 {s} C {r[f'{B}_{s}']:.4f}, H49 {r[f'{X}_{s}'] - r[f'{B}_{s}']:+.4f}" for s in SEEDS)
            + f" | 평균 Δ {r['d_mean']:+.4f} | V11 {r['V11']:.4f}")
    res["B5"] = B5

    # ---- B6 Stage 1만·1b만
    say("== B6 Stage 1만·1b만 모델 (H49 vs C): train 2,699행 검증 곡선 끝 값(손실·BA), fold 0 단독 BA ==")
    B6 = {}
    for st, key in (("stage1", "S1"), ("stage1b", "S1b")):
        r = {}
        for a in (X, B):
            cv = read_curve(a)
            row = None
            if cv is not None:
                c = cv[(cv.stage == f"{a}-{st}") & cv.val_loss.notna()]
                if len(c):
                    row = dict(step=int(c.step.iloc[-1]), val_loss=float(c.val_loss.iloc[-1]), val_ba=float(c.val_ba.iloc[-1]),
                               first_val_loss=float(c.val_loss.iloc[0]), first_val_ba=float(c.val_ba.iloc[0]),
                               curve=[(int(q.step), float(q.val_loss), float(q.val_ba)) for q in c.itertuples()])
            kk = f"{key}_{a}"
            r[a] = dict(curve_end=row, f0_ba=b1.get(kk), f0_nll=EN[kk][1] if kk in EN else None)
        B6[st] = r
        for a in (X, B):
            ce = r[a]["curve_end"]
            say(f"  {st} {a:3s}: 곡선 끝 " + (f"스텝 {ce['step']} 손실 {ce['val_loss']:.4f} BA {ce['val_ba']:.4f} (0스텝 손실 {ce['first_val_loss']:.4f} BA "
                                             f"{ce['first_val_ba']:.4f})" if ce else "없음")
                + f" | fold 0 단독 BA {r[a]['f0_ba'] if r[a]['f0_ba'] is None else round(r[a]['f0_ba'], 4)}")
        if r[X]["curve_end"] and r[B]["curve_end"]:
            say(f"  {st} H49 − C: 곡선 끝 손실 {r[X]['curve_end']['val_loss'] - r[B]['curve_end']['val_loss']:+.4f}, BA "
                f"{r[X]['curve_end']['val_ba'] - r[B]['curve_end']['val_ba']:+.4f} | fold 0 단독 BA {r[X]['f0_ba'] - r[B]['f0_ba']:+.4f}")
        for a in (X, B):
            ce = r[a]["curve_end"]
            if ce:
                say(f"    곡선 {st} {a} (스텝: 손실/BA): " + ", ".join(f"{s_}: {l_:.4f}/{b_:.4f}" for s_, l_, b_ in ce["curve"]))
    res["B6"] = B6

    # ---- B7 vs V11s1
    if has_ref:
        say("== B7 H49 − V11s1, C − V11s1 (V11s1 = H35 C0_s: v11 Stage 1b 가중치 + 같은 Stage 2 코드·시드, 이 PC) ==")
        B7 = {}
        for xn in (X, B):
            r = b23(xn, "V11s1")
            r["b1"] = {str(s): b1[f"{xn}_{s}"] - b1[f"V11s1_{s}"] for s in SEEDS}
            B7[xn] = r
            say(f"  {xn} − V11s1: B1 단독 BA Δ " + ", ".join(f"시드 {s} {r['b1'][str(s)]:+.4f}" for s in SEEDS)
                + f" (평균 {np.mean(list(r['b1'].values())):+.4f}) | B2 SK Δ " + ", ".join(f"시드 {s} {r['per_seed'][str(s)]['d']:+.4f}" for s in SEEDS)
                + f" (평균 {r['dbar']:+.4f}, P {r['boot_mean']['p']:.3f}) | B3 고침 {r['fix']} / 망침 {r['brk']} | V11s1 단독 BA "
                + ", ".join(f"{s} {b1[f'V11s1_{s}']:.4f}" for s in SEEDS))
        res["B7"] = B7

    # ---- B8 불일치율
    say("== B8 1순위 불일치율 (단독, fold 0 540행) ==")
    B8 = {}
    for s in SEEDS:
        B8[f"H49_vs_C_{s}"] = float((L[f"{X}_{s}"].argmax(1) != L[f"{B}_{s}"].argmax(1)).mean())
    for a in (X, B):
        B8[f"{a}_42_vs_1042"] = float((L[f"{a}_42"].argmax(1) != L[f"{a}_1042"].argmax(1)).mean())
    if has_ref:
        B8["V11s1_42_vs_1042"] = float((L["V11s1_42"].argmax(1) != L["V11s1_1042"].argmax(1)).mean())
    say("  " + " | ".join(f"{k} {v:.4f}" for k, v in B8.items()))
    res["B8"] = B8

    # ---- 시간·메모리
    if info:
        say("== 시간·메모리 (h49_gpu.json) ==")
        tm = {}
        for a, ai in info.get("arms", {}).items():
            for st, v in ai.items():
                if isinstance(v, dict):
                    mins = (v.get("secs_this_run") or v.get("secs") or 0) / 60
                    cl = v.get("curve_last") or {}
                    tm[f"{a}-{st}"] = dict(min_this_run=mins, curve_minutes=cl.get("minutes"), gpu_peak=v.get("gpu_peak_gib"))
                    say(f"  {a} {st}: 이번 실행 {mins:.1f}분 | 곡선 기록 분 {cl.get('minutes')} | GPU 최대 {v.get('gpu_peak_gib')}GiB")
        say(f"  GPU 스크립트 마지막 실행 전체 {info.get('total_minutes', float('nan')):.1f}분 | 실행 기록 {info.get('runs')}")
        res["time"] = tm

    # ---- R6 (selftest)
    if args.selftest:
        z1 = all(v["d_ba"] == 0 and v["d_ent"] == 0 and v["d_nll"] == 0 for v in B1.values())
        z2 = all(B2["per_seed"][str(s)]["d"] == 0 for s in SEEDS) and B2["dbar"] == 0
        z3 = B2["fix"] == 0 and B2["brk"] == 0
        z4 = all(float((df[f"{c}_{X}_{s}"] - df[f"{c}_{B}_{s}"]).abs().max()) == 0.0 for s in SEEDS for c in ("f0", "all"))
        z5 = all(v["d_mean"] == 0 for v in B5["recall"].values()) and all(v["d_mean"] == 0 for v in B5["pair_auc"].values())
        z8 = all(B8[f"H49_vs_C_{s}"] == 0 for s in SEEDS)
        res["R6"] = bool(z1 and z2 and z3 and z4 and z5 and z8 and back)
        say(f"R6 모든 H49 = C -> B1 Δ 0 {tf(z1)} | B2 Δ 정확히 0 {tf(z2)} | 고침 = 망침 = 0 {tf(z3)} | B4 G2 근사 Δ 0 (fold 0·전체 행) {tf(z4)} | "
            f"B5 Δ 0 {tf(z5)} | B8 불일치 0 {tf(z8)} | 되돌림 {tf(back)} -> {'맞음' if res['R6'] else '틀림'}")

    # ---- R4 (마지막)
    sk_v, m2_v = bas(y, cache["V11"]["sk"]), bas(y, cache["V11"]["gate"])
    r4a = abs(sk_v - R4_REF["SK"]) <= R4_TOL and abs(m2_v - R4_REF["M2"]) <= R4_TOL
    r4l = abs(m2_v - R4_LOCAL_M2) <= R4_TOL
    say(f"R4 H_V11 전체 2,699행: SK {sk_v:.4f} (서버 기대 0.6446) | M2 게이트 뒤 {m2_v:.4f} (서버 기대 0.6420) | ±{R4_TOL} -> 서버 기준 {'맞음' if r4a else '틀림'} | "
        f"이 PC 기준 M2 {R4_LOCAL_M2} -> {'맞음' if r4l else '틀림'} (12-04 개정: 보고만, 멈추지 않음)")
    h3 = pd.read_csv(H3_CSV)[["scen", "seed", "ba_BASE"]].rename(columns={"ba_BASE": "h3_BASE"})
    m3 = df[["scen", "seed", "all_V11"]].merge(h3, on=["scen", "seed"], how="left")
    miss3 = int(m3.h3_BASE.isna().sum())
    d3 = float((m3.all_V11 - m3.h3_BASE).abs().max())
    r4b = miss3 == 0 and d3 <= 1e-9 and (args.R != 20 or len(m3) == 121)
    say(f"R4 G2 근사 H_V11 전체 행 BA vs {H3_CSV.relative_to(ROOT)} ba_BASE: (scen, seed) {len(m3)}개 (기대 121) | 최대 절대 차이 {d3:.3g} | "
        f"없는 표본 {miss3}개 (기준 ≤ 1e-9) -> {'맞음' if r4b else '틀림'}")
    res["R4"] = dict(ok=bool(r4a and r4b), sk=sk_v, m2=m2_v, sk_m2_ok=bool(r4a), g2_ok=bool(r4b), g2_maxdiff=d3, local_m2_ref=R4_LOCAL_M2,
                     local_m2_ok=bool(r4l))
    res["back"] = back
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    say(f"저장 {OUT_JSON.relative_to(ROOT)}")
    if args.selftest:
        if not res["R6"]:
            stop("R6 어긋남", 1)
        say("### H49 P0 selftest 끝" + ("" if r4a and r4b else " (R4 틀림: 이 PC BLAS 차이일 수 있음, 서버 값으로 판단)"))
        return
    say("### H49 P0 평가 끝" + ("" if r4a and r4b else f" (R4 서버 기준과 다름: 이 PC 기준 M2 {R4_LOCAL_M2} {'맞음' if r4l else '틀림'}, G2 {'맞음' if r4b else '틀림'}; 12-04 개정에 따라 보고만)"))


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
