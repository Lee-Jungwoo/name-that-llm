"""실험 14-H35 P0 평가 (design.md 4장 지표, 5.2 B1~B9, 5.3 R1·R1b·R2·R3·R4·R5·R6, 5.4 판정 입력 줄, 3.4 T6). CPU만, 재학습 없음.
대회 지문 원문은 출력하지 않습니다.

입력 (out/v14/H35/, 이 PC GPU 실행 산출물): h35_fold0_logits.npz (ids, y, rows, C0_s·EMA_s·SWA_s (s ∈ 42·1042·2042·3042),
  EMA98_s·EMA995_s·SWA75_s (s ∈ 42·1042)), h35_gpu.json, h35_gpu.log (R2), deb_curve_v14h35.csv (B9).
비교 (읽기만): V11 = out/v11/H4/ntl_deb_v11h4_oof.npz (md5 0a60a248…), n-gram·LoRA = analysis_v10/oof_v10.npz, fold = analysis_v4/oof_v4.npz,
  R1b = out/v14/H30/h30_fold0_logits.npz B0 (md5 f0f0f9a9…), R4(G2) = out/v12/H3/sim_runs.csv ba_BASE.
지표 (h30_p0_eval.py 정의 그대로):
  단독: fold 0 540행 argmax BA, 평균 엔트로피 H(p_i)(온도 1), NLL(라벨 평활 없음).
  교체 블렌드 SK: V11 DeBERTa OOF에서 fold 0 행만 군 X 로짓으로 바꾼 하이브리드 H_X -> h1lib Blend(분기별 온도 OOF NLL 최소, 0.6/0.2/0.2,
    회사 게이트 fold 밖 LR) -> sinkhorn_balance(ρ 0.35, 2,699행) -> argmax -> fold 0 540행 BA. Δ_s(X) = H_{X_s} − H_{C0_s} (같은 시드).
    bootstrap: fold 0 30프롬프트 단위 paired 1,000회(seed 0), 시드별과 두 시드 평균(같은 프롬프트 표본을 두 시드에 함께 적용).
  고침/망침: fold 0에서 H_{C0_s} SK 오답 -> H_{X_s} 정답(고침), 반대(망침).
  G2 경로 fold 0 근사: analysis_v14/H23_topic_grl/sim_h23.py의 P 시나리오 7개(m18 R 1, m12·m9·m6·m3·mvar·imb R 20, 난수
    default_rng([crc32(이름), seed]))를 2,699행 전체로 만들고, 각 군의 하이브리드 G(게이트 뒤, Blend lsm_fn=_lsm) -> center_by_cluster_gamma(G2)
    -> 지문 200개 이상이면 Sinkhorn -> argmax. BA는 표본 안 fold 0 행만. Δ = BA_f0(H_{X_s}) − BA_f0(H_{C0_s}).
    Δ̄_f0 = P 6개(m18, m12, m9, m6, m3, mvar) 시나리오 평균 Δ의 평균. P7_f0 = 7개 시나리오 평균 Δ의 최솟값.
    두 시드: Δ̄_f0는 두 시드 Δ̄_f0의 평균, P7_f0는 시나리오마다 두 시드 평균 Δ를 낸 뒤 최솟값. 참고로 전체 행 BA의 Δ도 적습니다.
출력 순서: R2·R3·R5·R6·R1·R1b -> B1·B2·B3·B4 -> **판정 입력 줄(군 EMA·SWA 각각 P0-1~3)** -> JSON 저장 -> B5~B9, 시간 -> R4(마지막).
  (이 PC는 BLAS 차이로 R4가 어긋날 수 있어 판정 입력 줄을 R4 앞에 냅니다.)
--selftest (T6): 모든 X_s = C0_s -> 모든 Δ 정확히 0(B2·B4 fold 0·전체 행), 고침 = 망침 = 0, 하이브리드 fold 0을 V11로 되돌리면 V11과 같음.
  h35_fold0_logits.npz가 없거나 시드가 빠지면 그 C0_s 자리에 V11 fold 0 로짓을 씁니다(GPU 실행 전·중 점검용).
사용: $PY -I -W ignore analysis_v14/H35_wavg/h35_p0_eval.py [--selftest]
끝 표시: "### H35 P0 평가 끝" (selftest: "### H35 P0 selftest 끝"), 실패: "### H35 P0 평가 실패".
"""
import argparse
import hashlib
import json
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
ap.add_argument("--dir", default=str(ROOT / "out/v14/H35"))
ap.add_argument("--R", type=int, default=20)
args = ap.parse_args()
P = Path(args.dir)
NPZ, GJSON, GLOG, CURVE = P / "h35_fold0_logits.npz", P / "h35_gpu.json", P / "h35_gpu.log", P / "deb_curve_v14h35.csv"
OUT_JSON = P / ("p0_eval_selftest.json" if args.selftest else "p0_eval.json")
FAIL = "### H35 P0 평가 실패"
T0 = time.time()
V11_F0, C0H5_F0, R1_TOL = 0.6019, 0.6148, 0.004
R4_REF, R4_TOL = dict(SK=0.6446, M2=0.6420), 0.0005
V11_MD5 = "0a60a248727c24690b0f29f8a5097108"
H30_NPZ, H30_MD5 = ROOT / "out/v14/H30/h30_fold0_logits.npz", "f0f0f9a96c7cfe25dbda397abbcd5876"
H3_CSV = ROOT / "out/v12/H3/sim_runs.csv"
SEEDS, JUDGE = [42, 1042, 2042, 3042], [42, 1042]
GROUPS = ["EMA", "SWA"]                 # 판정 군 (EMA 주, SWA 부)
VARS = ["EMA98", "EMA995", "SWA75"]     # 보고만
PAIRS4 = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
          ("claude-fable-5", "glm-5.3")]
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
    """balanced accuracy (있는 라벨의 recall 평균). 중복 행(bootstrap)은 가중치처럼 셈 = sklearn과 같음."""
    tot = np.bincount(y, minlength=K)
    hit = np.bincount(y[p == y], minlength=K)
    m = tot > 0
    return float((hit[m] / tot[m]).mean())


def ent_nll(X, y):
    lp = lsm(X.astype(np.float64))
    p = np.exp(lp)
    return float((-(p * lp).sum(1)).mean()), float(-lp[np.arange(len(y)), y].mean())


def pair_auc(X, y, a, b):
    lp = lsm(X.astype(np.float64))
    ia, ib = L2I[a], L2I[b]
    m = np.isin(y, [ia, ib])
    return float(roc_auc_score(y[m] == ia, lp[m, ia] - lp[m, ib]))


# ---------------------------------------------------------------- γ(n_c) 셀 (H6, 읽어서 exec만; sim_h23.py와 같음)
_ns = dict(np=np)
exec(compile((ROOT / "analysis_v11/H6_gamma_nc/gamma_cell.py").read_text(encoding="utf-8"), "gamma_cell.py", "exec"), _ns)
GAMMA_FNS, center_by_cluster_gamma = _ns["GAMMA_FNS"], _ns["center_by_cluster_gamma"]
G2 = GAMMA_FNS["G2"]


def arm_lp(S, cl, fn):
    """sim_h23.py arm_lp와 같음: γ(n_c) 중심화 -> 지문 200개 이상이면 Sinkhorn."""
    lp = center_by_cluster_gamma(S, cl, fn)
    if len(S) >= SINKHORN_MIN_ROWS:
        lp = c_sinkhorn(lp, SINKHORN["rho"], SINKHORN["n_iter"], SINKHORN["damping"])
    return lp


def r2_check(seeds):
    """R2: 시드마다 Stage 2 로그 (행 2,159, 스텝 270, warmup 27, lr 1e-5 / 2e-4, 배치 seed s, 270스텝 끝까지) + 공통(시작 md5, float16, fold)."""
    if not GLOG.exists():
        say(f"R2: {GLOG} 없음 -> 건너뜀")
        return None, {}
    s = GLOG.read_text(encoding="utf-8", errors="replace")
    mm = re.search(r"시작 가중치 .* md5 ([0-9a-f]{32})", s)
    mp = re.search(r"연산 정밀도 (\S+)", s)
    mf = re.search(r"fold별 검증 행 수: (\[[\d, ]+\])", s)
    items = [("시작 md5", mm and mm.group(1) == "7e8c71a25a23d3d0ec04957bab563d6c", mm and mm.group(1)),
             ("연산 정밀도", mp and mp.group(1) == "torch.float16", mp and mp.group(1)),
             ("fold = oof_v4", mf and mf.group(1) == "[540, 540, 540, 539, 540]", mf and mf.group(1))]
    over = {}
    for sd in seeds:
        nm = re.escape(f"[deb-stage2-fold0-s{sd}]")
        m = re.search(nm + r" 행 ([\d,]+)개 \| 스텝 (\d+) .*\| warmup (\d+) \| 최대 lr 본체 ([\d.e+-]+) / 헤드 ([\d.e+-]+) \| 배치 seed (\d+)", s)
        md = re.search(nm + r" 완료: (\d+)스텝, 비정상 손실로 건너뜀 (\d+)회, fp16 overflow로 건너뛴 갱신 (\d+)회", s)
        items += [(f"s{sd} 행", m and m.group(1) == "2,159", m and m.group(1)), (f"s{sd} 스텝", m and m.group(2) == "270", m and m.group(2)),
                  (f"s{sd} warmup", m and m.group(3) == "27", m and m.group(3)),
                  (f"s{sd} lr 본체/헤드", m and float(m.group(4)) == 1e-5 and float(m.group(5)) == 2e-4, m and f"{m.group(4)} / {m.group(5)}"),
                  (f"s{sd} 배치 seed", m and m.group(6) == str(sd), m and m.group(6)),
                  (f"s{sd} Stage 2 끝까지", md and md.group(1) == "270", md and md.group(0))]
        over[sd] = (int(md.group(2)), int(md.group(3))) if md else None
    for k, okk, txt in items:
        say(f"  R2 {k}: {txt} -> {'맞음' if okk else '틀림'}")
    ok = all(bool(o) for _, o, _ in items)
    say(f"  R2 -> {'맞음' if ok else '틀림'}")
    return ok, dict(items={k: str(t) for k, _, t in items}, skipped_overflow=over)


def main():
    say(f"== H35 P0 평가 시작 ({'selftest T6' if args.selftest else '본'}) ==")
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
    elif args.selftest:
        say(f"{NPZ} 없음: selftest는 C0_s 자리에 V11 fold 0 로짓을 씁니다.")
        L = {f"C0_{s}": v11[f0].copy() for s in SEEDS}
    else:
        stop(f"{NPZ} 없음")
    if args.selftest:
        for s in SEEDS:
            if f"C0_{s}" not in L:
                say(f"selftest: C0_{s} 없음 -> V11 fold 0 로짓을 씁니다.")
                L[f"C0_{s}"] = v11[f0].copy()
    seeds = [s for s in SEEDS if f"C0_{s}" in L]
    if args.selftest:
        L = {f"{a}_{s}": L[f"C0_{s}"].copy() for s in seeds for a in ["C0"] + GROUPS + (VARS if s in JUDGE else [])}
        say("T6: 모든 X_s = C0_s")
    missing = [f"{a}_{s}" for s in SEEDS for a in ["C0"] + GROUPS + (VARS if s in JUDGE else []) if f"{a}_{s}" not in L]
    if missing:
        say(f"주의: 없는 로짓 {missing} (GPU 실행이 멈췄거나 변형을 뺐을 수 있음)")
    if not all(f"{a}_{s}" in L for s in JUDGE for a in ["C0"] + GROUPS):
        stop("판정 시드 42·1042의 C0·EMA·SWA가 다 있지 않음: 판정하지 않음 (설계 5.1-3)")
    say(f"시드 {seeds} | 로짓 {len(L)}개")

    # ---- R2, R3, R5, R6
    if not args.selftest:
        r2, r2d = r2_check(seeds)
        res["R2"] = dict(ok=r2, **r2d)
        bad = {k: int((~np.isfinite(v)).sum()) for k, v in L.items()}
        so = r2d.get("skipped_overflow", {})
        r3 = all(v == 0 for v in bad.values()) and all(so.get(s) is not None and so[s][1] <= 3 for s in seeds)
        say(f"R3 로짓 NaN/inf 개수 합 {sum(bad.values())} (군별 {bad}) | 시드별 (비정상 손실 건너뜀, fp16 overflow로 건너뛴 갱신) {so} (overflow ≤ 3) "
            f"-> {'맞음' if r3 else '틀림'}" + ("" if r3 else " | S2에 알림"))
        res["R3"] = dict(ok=r3, nonfinite=bad, skipped_overflow={str(k): v for k, v in so.items()})
        r5 = {}
        for s in seeds:
            h = info.get("seeds", {}).get(str(s), {}).get("hook")
            if h is None:
                r5[s] = False
                continue
            ok = h["calls"] == 270 and h["T"] == 270 and h["steps_consecutive"]
            for nm, v in h["specs"].items():
                if v["kind"] == "ema":
                    ok &= v["n"] == 270 and abs(v["wsum"] - 1) <= 1e-6
                else:
                    ok &= v["n"] == {"half": 135, "q3": 68}[v["rule"]] and v["first"] == v["s0"]
            r5[s] = bool(ok)
            say(f"R5 시드 {s}: 훅 호출 {h['calls']} (T {h['T']}, 연속 {h['steps_consecutive']}) | "
                + " | ".join(f"{nm} n {v['n']}" + (f" Σw {v['wsum']:.9f}" if v["kind"] == "ema" else f" s₀ {v['s0']}") for nm, v in h["specs"].items())
                + f" | 누적기 {h['device']} -> {'맞음' if ok else '틀림'}")
        res["R5"] = {str(k): v for k, v in r5.items()}
        mc = info.get("model_checks", {})
        r6m = mc.get("n_batchnorm") == 0 and mc.get("float_buffers") == []
        say(f"R6 GPU 모델: _BatchNorm {mc.get('n_batchnorm')}개, 부동소수 버퍼 {mc.get('float_buffers')} (LayerNorm {mc.get('n_layernorm')}개, "
            f"버퍼 {mc.get('buffers')}) -> {'맞음' if r6m else '틀림'}")
        res["R6"] = bool(r6m)
        if not (all(r5.values()) and r6m):
            say("R5 또는 R6 틀림: 설계 5.3에 따라 멈춤 대상 (아래 숫자는 참고). S3가 S2에 알림.")

    # ---- R1, R1b
    b1 = {k: bas(yf, L[k].argmax(1)) for k in L}
    b1["V11"] = bas(yf, v11[f0].argmax(1))
    d = b1["C0_42"] - V11_F0
    lo, hi = min(V11_F0, C0H5_F0) - R1_TOL, max(V11_F0, C0H5_F0) + R1_TOL
    r1 = "맞음" if abs(d) <= R1_TOL else ("재학습 잡음 범위" if lo <= b1["C0_42"] <= hi else "범위 밖")
    dis = float((L["C0_42"].argmax(1) != v11[f0].argmax(1)).mean())
    say(f"R1 C0_42 fold 0 단독 BA {b1['C0_42']:.4f} vs V11 {V11_F0} (재계산 {b1['V11']:.4f}) -> 차이 {d:+.4f} -> {r1} "
        f"(±{R1_TOL} 맞음, [{lo:.4f}, {hi:.4f}] 재학습 잡음 범위) | 참고: C0_42 vs V11 1순위 불일치율 {dis:.4f}")
    res["R1"] = dict(c0_42=b1["C0_42"], v11=b1["V11"], diff=d, verdict=r1, top1_disagree_v11=dis)
    if r1 == "범위 밖" and not args.selftest:
        say("R1 범위 밖: 설계 5.3 규칙에 따라 판정하지 않음(아래 숫자는 참고). S3가 S2에 알림.")
    if H30_NPZ.exists():
        hm = md5(H30_NPZ)
        b0 = np.load(H30_NPZ)["B0"].astype(np.float32)
        agree = float((b0.argmax(1) == L["C0_42"].argmax(1)).mean())
        say(f"R1b (참고) H30 B0 (md5 {hm}, 기대 {H30_MD5}): 단독 BA {bas(yf, b0.argmax(1)):.4f} vs C0_42 {b1['C0_42']:.4f} | 1순위 일치율 {agree:.4f}")
        res["R1b"] = dict(md5=hm, b0_ba=bas(yf, b0.argmax(1)), c0_42_ba=b1["C0_42"], top1_agree=agree)

    # ---- 하이브리드 (B2용 h1lib lsm, B4용 _lsm)
    arms = [k for k in ["C0_%d" % s for s in seeds] + [f"{a}_{s}" for s in seeds for a in GROUPS + VARS] if k in L]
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
    run_hyb("back", v11[f0])  # 하이브리드 fold 0을 V11로 되돌림
    say(f"하이브리드 {len(cache)}개 Blend·게이트·SK (+ _lsm 게이트) {time.time() - t:.0f}초 | 온도 V11 {cache['V11']['T']} / C0_42 {cache['C0_42']['T']} / "
        f"EMA_42 {cache['EMA_42']['T']} / SWA_42 {cache['SWA_42']['T']}")
    back = bool((cache["back"]["sk"] == cache["V11"]["sk"]).all() and np.array_equal(cache["back"]["G"], cache["V11"]["G"])
                and np.array_equal(GS["back"], GS["V11"]))
    say(f"되돌림 점검: 하이브리드 fold 0을 V11 로짓으로 되돌리면 SK 예측·게이트 점수(두 lsm)가 V11과 같음 -> {'맞음' if back else '틀림'}")
    if not back:
        stop("되돌림 점검 어긋남 (코드 문제)")
    skf = {k: fast_ba(yf, v["sk"][f0]) for k, v in cache.items()}

    # bootstrap (fold 0 30프롬프트 단위)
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
    say("== B1 fold 0 DeBERTa 단독 (540행): argmax BA | 평균 엔트로피 H(p_i) (온도 1) | NLL (라벨 평활 없음). X − C0는 같은 시드 ==")
    EN = {k: ent_nll(L[k], yf) for k in L}
    EN["V11"] = ent_nll(v11[f0], yf)
    B1 = {}
    for s in seeds:
        for a in ["C0"] + GROUPS + VARS:
            k = f"{a}_{s}"
            if k not in L:
                continue
            c = f"C0_{s}"
            B1[k] = dict(ba=b1[k], ent=EN[k][0], nll=EN[k][1], d_ba=b1[k] - b1[c], d_ent=EN[k][0] - EN[c][0], d_nll=EN[k][1] - EN[c][1])
            say(f"  {k:11s}: BA {b1[k]:.4f} ({b1[k] - b1[c]:+.4f}) | H {EN[k][0]:.4f} ({EN[k][0] - EN[c][0]:+.4f}) | NLL {EN[k][1]:.4f} "
                f"({EN[k][1] - EN[c][1]:+.4f})")
    say(f"  V11        : BA {b1['V11']:.4f} | H {EN['V11'][0]:.4f} | NLL {EN['V11'][1]:.4f}")
    res["B1"] = B1

    # ---- B2·B3 (판정 군, 판정 시드)
    B2, B3 = {}, {}
    for X in GROUPS + VARS:
        if not all(f"{X}_{s}" in L for s in JUDGE):
            continue
        per, dss, fx_t, bk_t = {}, [], 0, 0
        for s in JUDGE:
            xa, xb = f"{X}_{s}", f"C0_{s}"
            dsk = skf[xa] - skf[xb]
            ds = boot_ds(xa, xb)
            dss.append(ds)
            fx, bk, ch = fixbrk(xa, xb)
            fx_t += fx
            bk_t += bk
            per[s] = dict(sk_x=skf[xa], sk_c0=skf[xb], d=dsk, boot=bsum(ds), fix=fx, brk=bk, changed=ch,
                          gate_x=fast_ba(yf, cache[xa]["gate"][f0]), gate_c0=fast_ba(yf, cache[xb]["gate"][f0]),
                          sk_all_x=bas(y, cache[xa]["sk"]), sk_all_c0=bas(y, cache[xb]["sk"]))
        dbar = float(np.mean([per[s]["d"] for s in JUDGE]))
        B2[X] = dict(per_seed={str(s): v for s, v in per.items()}, dbar=dbar, boot_mean=bsum((dss[0] + dss[1]) / 2))
        B3[X] = dict(fix=fx_t, brk=bk_t, per_seed={str(s): (per[s]["fix"], per[s]["brk"], per[s]["changed"]) for s in JUDGE})
    say(f"== B2 교체 블렌드 SK fold 0 (540행) BA, Δ_s(X) = H_X_s − H_C0_s | bootstrap(30프롬프트, {N_BOOT}회, seed 0) P(Δ > 0), 95% 구간 ==")
    for X, r in B2.items():
        for s in JUDGE:
            q = r["per_seed"][str(s)]
            say(f"  {X:6s} 시드 {s:4d}: H_X {q['sk_x']:.4f} vs H_C0 {q['sk_c0']:.4f} -> Δ {q['d']:+.4f} ({q['d']:+.6f}) | P {q['boot']['p']:.3f} "
                f"[{q['boot']['lo']:+.4f}, {q['boot']['hi']:+.4f}] | 게이트 뒤 fold 0 {q['gate_x']:.4f} / {q['gate_c0']:.4f} | 전체 2,699행 SK "
                f"{q['sk_all_x']:.4f} / {q['sk_all_c0']:.4f}")
        bm = r["boot_mean"]
        say(f"  {X:6s} 두 시드 평균 Δ̄ {r['dbar']:+.4f} ({r['dbar']:+.6f}) | 두 시드 평균 bootstrap P(Δ̄ > 0) {bm['p']:.3f} [{bm['lo']:+.4f}, {bm['hi']:+.4f}]")
    say(f"  참고: H_V11 fold 0 SK {skf['V11']:.4f} | H_C0_42 − V11 {skf['C0_42'] - skf['V11']:+.4f} | H_C0_1042 − V11 {skf['C0_1042'] - skf['V11']:+.4f}")
    say("== B3 fold 0 SK 고침/망침 (H_C0_s 기준 -> H_X_s) ==")
    for X, r in B3.items():
        say(f"  {X:6s}: " + " | ".join(f"시드 {s} 바뀜 {r['per_seed'][str(s)][2]}, 고침 {r['per_seed'][str(s)][0]}, 망침 {r['per_seed'][str(s)][1]}"
                                     for s in JUDGE) + f" || 두 시드 합 고침 {r['fix']} / 망침 {r['brk']}")
    res["B2"], res["B3"] = B2, B3
    res["sk_f0"] = skf

    # ---- B4 G2 경로 fold 0 근사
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

    g2arms = ["V11"] + arms
    recs = []
    t = time.time()
    for name in P7:
        R = 1 if SCEN[name][1] else args.R
        for sd in range(R):
            dd = make(name, sd)
            rows, src, yy = dd["rows"], dd["src"], dd["yy"]
            assert (src == rows).all()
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
    for X in GROUPS + VARS:
        if not all(f"{X}_{s}" in L for s in JUDGE):
            continue
        out = {}
        for col in ("f0", "all"):
            sm = {s: {sc: float((agg.get_group(sc)[f"{col}_{X}_{s}"] - agg.get_group(sc)[f"{col}_C0_{s}"]).mean()) for sc in P7} for s in JUDGE}
            dbar = {s: float(np.mean([sm[s][sc] for sc in P6])) for s in JUDGE}
            p7 = {s: float(min(sm[s].values())) for s in JUDGE}
            two = {sc: float(np.mean([sm[s][sc] for s in JUDGE])) for sc in P7}
            out[col] = dict(scen_mean={str(s): v for s, v in sm.items()}, dbar={str(s): v for s, v in dbar.items()},
                            p7={str(s): v for s, v in p7.items()}, dbar2=float(np.mean(list(dbar.values()))), scen_mean2=two,
                            p7_2=float(min(two.values())))
        B4[X] = out
    for X, out in B4.items():
        for col, nm in (("f0", "fold 0 행"), ("all", "전체 행(참고)")):
            o = out[col]
            say(f"  {X:6s} [{nm}] Δ̄ (P 6개) 시드 42 {o['dbar']['42']:+.4f} / 1042 {o['dbar']['1042']:+.4f} -> 두 시드 평균 {o['dbar2']:+.4f} "
                f"({o['dbar2']:+.6f}) | P7 최솟값 시드 42 {o['p7']['42']:+.4f} / 1042 {o['p7']['1042']:+.4f} / 두 시드 평균 Δ의 최솟값 {o['p7_2']:+.4f} | "
                "시나리오별 두 시드 평균 Δ: " + ", ".join(f"{sc} {v:+.4f}" for sc, v in o["scen_mean2"].items()))
    say("  참고 평균 BA (fold 0 행, 시나리오 평균): " + " | ".join(
        f"{sc}: V11 {agg.get_group(sc)['f0_V11'].mean():.4f}, C0_42 {agg.get_group(sc)['f0_C0_42'].mean():.4f}, "
        f"EMA_42 {agg.get_group(sc)['f0_EMA_42'].mean():.4f}, SWA_42 {agg.get_group(sc)['f0_SWA_42'].mean():.4f}" for sc in P7))
    res["B4"] = B4
    csv_out = P / ("p0_sim_runs_selftest.csv" if args.selftest else "p0_sim_runs.csv")
    df.to_csv(csv_out, index=False)
    say(f"  반복별 값: {csv_out.relative_to(ROOT)} ({len(df)}행)")

    # ---- 판정 입력 줄 (R4 앞)
    say("== 판정 입력 (설계 5.4, 실행 전 고정. 판정은 S2) ==")
    P0 = {}
    for X in GROUPS:
        p1 = B2[X]["dbar"] > 0
        p2 = B3[X]["fix"] > B3[X]["brk"]
        p3 = B4[X]["f0"]["dbar2"] >= 0
        P0[X] = {"P0-1": bool(p1), "P0-2": bool(p2), "P0-3": bool(p3), "all": bool(p1 and p2 and p3)}
        say(f"  [{X}] P0-1 입력: B2 교체 블렌드 SK fold 0 Δ 두 시드 평균 {B2[X]['dbar']:+.4f} ({B2[X]['dbar']:+.6f}) > 0 -> {tf(p1)}")
        say(f"  [{X}] P0-2 입력: B3 두 시드 합 고침 {B3[X]['fix']} > 망침 {B3[X]['brk']} -> {tf(p2)}")
        say(f"  [{X}] P0-3 입력: B4 G2 경로 fold 0 근사 Δ̄_f0 두 시드 평균 {B4[X]['f0']['dbar2']:+.4f} ({B4[X]['f0']['dbar2']:+.6f}) ≥ 0 -> {tf(p3)} "
            f"(참고 P7_f0 {B4[X]['f0']['p7_2']:+.4f})")
    for X in GROUPS:
        print(f"P0 입력 줄 [{X}]: P0-1 {tf(P0[X]['P0-1'])} (Δ̄ {B2[X]['dbar']:+.4f}) | P0-2 {tf(P0[X]['P0-2'])} (고침 {B3[X]['fix']} / 망침 {B3[X]['brk']}) | "
              f"P0-3 {tf(P0[X]['P0-3'])} (Δ̄_f0 {B4[X]['f0']['dbar2']:+.4f}) | 셋 다 참: {tf(P0[X]['all'])} | R1 {r1}", flush=True)
    print(f"P0 입력 줄 [가설]: EMA 또는 SWA 중 하나 이상 셋 다 참 -> {tf(any(P0[X]['all'] for X in GROUPS))} (이 PC 참고값; 판정은 서버 값)", flush=True)
    res["P0"] = P0
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    say(f"저장 {OUT_JSON.relative_to(ROOT)} (판정 입력까지)")

    # ---- B5 시드 잡음
    say(f"== B5 시드 잡음 (보고): 군마다 시드 {seeds} ({len(seeds)}개) ==")
    B5 = {}
    from itertools import combinations
    for a in ["C0"] + GROUPS:
        ks = [f"{a}_{s}" for s in seeds if f"{a}_{s}" in L]
        if len(ks) < 2:
            continue
        prs = list(combinations(ks, 2))
        dis1 = float(np.mean([(L[i].argmax(1) != L[j].argmax(1)).mean() for i, j in prs]))
        sd_ba = float(np.std([b1[k] for k in ks], ddof=1))
        sd_sk = float(np.std([skf[k] for k in ks], ddof=1))
        dsk_f0 = float(np.mean([(cache[i]["sk"][f0] != cache[j]["sk"][f0]).sum() for i, j in prs]))
        dsk_all = float(np.mean([(cache[i]["sk"] != cache[j]["sk"]).sum() for i, j in prs]))
        B5[a] = dict(n_seeds=len(ks), pairs=len(prs), top1_disagree=dis1, sd_ba=sd_ba, sd_sk=sd_sk, sk_disagree_f0=dsk_f0, sk_disagree_all=dsk_all,
                     ba=[b1[k] for k in ks], sk=[skf[k] for k in ks])
        say(f"  {a:4s} (시드 {len(ks)}개, {len(prs)}쌍): ① 쌍별 단독 1순위 불일치율 평균 {dis1:.4f} | ② 단독 BA 표준편차(ddof 1) {sd_ba:.4f} "
            f"(값 {[round(b1[k], 4) for k in ks]}) | ③ 교체 블렌드 SK fold 0 BA 표준편차 {sd_sk:.4f} (값 {[round(skf[k], 4) for k in ks]}) | "
            f"④ 쌍별 SK 예측 불일치 지문 수 평균 fold 0 {dsk_f0:.1f} (전체 2,699행 {dsk_all:.1f})")
    for X in GROUPS:
        if X in B5 and "C0" in B5:
            say(f"  잡음이 줄었다({X}: ①과 ③ 모두 C0보다 작음) -> {tf(B5[X]['top1_disagree'] < B5['C0']['top1_disagree'] and B5[X]['sd_sk'] < B5['C0']['sd_sk'])} "
                f"(① {B5[X]['top1_disagree']:.4f} vs {B5['C0']['top1_disagree']:.4f}, ③ {B5[X]['sd_sk']:.4f} vs {B5['C0']['sd_sk']:.4f})")
    res["B5"] = B5

    # ---- B6 변형
    say("== B6 변형 (보고만): B1 단독 BA | B2 SK fold 0 Δ 두 시드 평균, P | B3 고침/망침 합 | (참고) B4 Δ̄_f0 ==")
    for X in VARS:
        if X not in B2:
            say(f"  {X}: 없음")
            continue
        say(f"  {X:6s}: 단독 BA Δ " + ", ".join(f"시드 {s} {B1[f'{X}_{s}']['d_ba']:+.4f}" for s in JUDGE)
            + f" | SK Δ " + ", ".join(f"시드 {s} {B2[X]['per_seed'][str(s)]['d']:+.4f}" for s in JUDGE)
            + f", 평균 {B2[X]['dbar']:+.4f} (P {B2[X]['boot_mean']['p']:.3f}) | 고침 {B3[X]['fix']} / 망침 {B3[X]['brk']} | "
            f"Δ̄_f0 {B4[X]['f0']['dbar2']:+.4f}, P7_f0 {B4[X]['f0']['p7_2']:+.4f}")

    # ---- B7 평평함 대리 (GPU json)
    say("== B7 평평함 대리 (보고): θ ← θ ⊙ (1 + σε) 2회 평균 fold 0 검증 CE 증가 (라벨 평활 없음). 가설 기제: EMA·SWA 증가 < C0 ==")
    B7 = {}
    for s in JUDGE:
        fl = info.get("seeds", {}).get(str(s), {}).get("flat", {})
        if not fl:
            continue
        B7[str(s)] = fl
        for sg in sorted(next(iter(fl.values())).keys()):
            c0v = fl["C0"][sg]["mean"]
            say(f"  시드 {s} σ {sg}: C0 {c0v:+.5f} | " + " | ".join(
                f"{X} {fl[X][sg]['mean']:+.5f} ({fl[X][sg]['mean'] - c0v:+.5f}, 증가 < C0: {tf(fl[X][sg]['mean'] < c0v)})" for X in GROUPS if X in fl))
    res["B7"] = B7

    # ---- B8 목표 4쌍
    say("== B8 목표 4쌍 fold 0 단독 쌍 AUC (log p(A) − log p(B)로 줄 세운 AUC), X − C0 ==")
    B8 = {}
    for a_, b_ in PAIRS4:
        r = {k: pair_auc(L[k], yf, a_, b_) for s in JUDGE for k in (f"C0_{s}", f"EMA_{s}", f"SWA_{s}")}
        r["V11"] = pair_auc(v11[f0], yf, a_, b_)
        B8[f"{a_}|{b_}"] = r
        say(f"  {a_} · {b_}: " + " | ".join(f"시드 {s} C0 {r[f'C0_{s}']:.4f}, EMA {r[f'EMA_{s}'] - r[f'C0_{s}']:+.4f}, SWA {r[f'SWA_{s}'] - r[f'C0_{s}']:+.4f}"
                                           for s in JUDGE) + f" | V11 {r['V11']:.4f}")
    res["B8"] = B8

    # ---- B9 가중치 거리·학습 곡선
    say("== B9 ‖θ_X − θ_T‖ / ‖θ_T‖ 와 학습 곡선 (보고) ==")
    B9 = {}
    for s in seeds:
        si = info.get("seeds", {}).get(str(s), {})
        if si:
            B9[str(s)] = si.get("rel_dist", {})
            say(f"  시드 {s}: " + ", ".join(f"{k} {v:.6f}" for k, v in si.get("rel_dist", {}).items()))
    if CURVE.exists():
        cv = pd.read_csv(CURVE)
        for s in seeds:
            c = cv[cv.stage == f"deb-stage2-fold0-s{s}"]
            if len(c):
                say(f"  곡선 시드 {s} (스텝: 검증 loss / BA): " + ", ".join(f"{int(r.step)}: {r.val_loss:.4f}/{r.val_ba:.4f}" for r in c.itertuples()))
    res["B9"] = B9

    # ---- 시간
    if info:
        say("== 시간 (본 단계 추정용) ==")
        tm = {}
        for s in seeds:
            si = info.get("seeds", {}).get(str(s), {})
            if si:
                tm[str(s)] = dict(train_min=si["train_secs"] / 60, acc_min=si["hook"]["acc_secs"] / 60, post_min=si["post_secs"] / 60,
                                  seed_min=si["seed_secs"] / 60, gpu_peak_train=si["gpu_peak_train_gib"], gpu_peak_all=si["gpu_peak_all_gib"],
                                  n_acc=len(si["hook"]["specs"]))
                q = tm[str(s)]
                say(f"  시드 {s}: Stage 2 {q['train_min']:.1f}분 (그중 누적 {q['acc_min']:.1f}분, 누적기 {q['n_acc']}개) | 예측·평평함 {q['post_min']:.1f}분 | "
                    f"시드 전체 {q['seed_min']:.1f}분 | GPU 최대 학습 {q['gpu_peak_train']:.2f}GiB / 전체 {q['gpu_peak_all']:.2f}GiB")
        say(f"  GPU 전체 {info.get('total_minutes', float('nan')):.1f}분")
        res["time"] = tm

    # ---- T6 (selftest)
    if args.selftest:
        z2 = all(B2[X]["per_seed"][str(s)]["d"] == 0 for X in B2 for s in JUDGE)
        z3 = all(B3[X]["fix"] == 0 and B3[X]["brk"] == 0 for X in B3)
        z4 = all(float((df[f"{c}_{X}_{s}"] - df[f"{c}_C0_{s}"]).abs().max()) == 0.0 for X in B4 for s in JUDGE for c in ("f0", "all"))
        z1 = all(v["d_ba"] == 0 and v["d_ent"] == 0 and v["d_nll"] == 0 for v in B1.values())
        res["T6"] = bool(z1 and z2 and z3 and z4 and back)
        say(f"T6 모든 X = C0 -> B1 Δ 0 {tf(z1)} | B2 Δ 정확히 0 {tf(z2)} | 고침 = 망침 = 0 {tf(z3)} | B4 G2 근사 Δ 0 (fold 0·전체 행) {tf(z4)} | "
            f"되돌림 {tf(back)} -> {'맞음' if res['T6'] else '틀림'}")

    # ---- R4 (마지막: 판정 입력 줄은 이미 출력됨)
    sk_v, m2_v = bas(y, cache["V11"]["sk"]), bas(y, cache["V11"]["gate"])
    r4a = abs(sk_v - R4_REF["SK"]) <= R4_TOL and abs(m2_v - R4_REF["M2"]) <= R4_TOL
    say(f"R4 H_V11 전체 2,699행: SK {sk_v:.4f} (기대 0.6446) | M2 게이트 뒤 {m2_v:.4f} (기대 0.6420) | ±{R4_TOL} -> {'맞음' if r4a else '틀림'}")
    h3 = pd.read_csv(H3_CSV)[["scen", "seed", "ba_BASE"]].rename(columns={"ba_BASE": "h3_BASE"})
    m3 = df[["scen", "seed", "all_V11"]].merge(h3, on=["scen", "seed"], how="left")
    miss3 = int(m3.h3_BASE.isna().sum())
    d3 = float((m3.all_V11 - m3.h3_BASE).abs().max())
    r4b = miss3 == 0 and d3 <= 1e-9 and (args.R != 20 or len(m3) == 121)
    say(f"R4 G2 근사 H_V11 전체 행 BA vs {H3_CSV.relative_to(ROOT)} ba_BASE: (scen, seed) {len(m3)}개 (기대 121) | 최대 절대 차이 {d3:.3g} | "
        f"없는 표본 {miss3}개 (기준 ≤ 1e-9) -> {'맞음' if r4b else '틀림'}")
    res["R4"] = dict(ok=bool(r4a and r4b), sk=sk_v, m2=m2_v, sk_m2_ok=bool(r4a), g2_ok=bool(r4b), g2_maxdiff=d3)
    res["back"] = back
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    say(f"저장 {OUT_JSON.relative_to(ROOT)}")
    if args.selftest:
        if not res["T6"]:
            stop("T6 어긋남", 1)
        say("### H35 P0 selftest 끝" + ("" if r4a and r4b else " (R4 틀림: 이 PC BLAS 차이일 수 있음, 서버 값으로 판단)"))
        return
    if not (r4a and r4b):
        stop("R4 어긋남 (판정 입력 줄은 위에 있음; 이 PC면 BLAS 차이일 수 있음, 서버 값으로 판단)")
    say("### H35 P0 평가 끝")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
