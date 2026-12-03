"""실험 14-H20 P0 평가 (design.md 5장 지표, 6.2 R1·R2·R3·R4·R5, 6.3 판정 입력 줄). CPU만, 재학습 없음.
틀: analysis_v14/H35_wavg/h35_p0_eval.py (DeBERTa 자리 교체 -> LoRA 자리 교체). 대회 지문 원문은 출력하지 않습니다.

입력 (out/v14/H20/, 이 PC GPU 산출물): h20_fold0_logits.npz (ids, y, rows, labels, b0, S1, 시드 s ∈ 42·1042·2042마다 C0_s, H20_s(보정 뒤),
  H20raw_s), h20_gpu.json (T1~T8, 시간).
비교 (읽기만): V11 LoRA = analysis_v10/oof_v10.npz lora_logits (fold 0 단독 BA 0.5870), n-gram = oof_v10 ng_logits,
  DeBERTa = out/v11/H4/ntl_deb_v11h4_oof.npz (md5 0a60a248…), fold = analysis_v4/oof_v4.npz, R4(G2) = out/v12/H3/sim_runs.csv ba_BASE.
지표 (설계 5장):
  단독: fold 0 540행 LoRA 로짓 argmax BA, 평균 엔트로피 H(p_i)(온도 1), NLL(라벨 평활 없음).
  4쌍: 쌍 안 정확도(정답이 A 또는 B인 행에서 log p(A) vs log p(B)로 맞힌 비율), 쌍 AUC(같은 행에서 log p(A) − log p(B)로 줄 세운 AUC).
  교체 블렌드 SK: V11 LoRA OOF에서 fold 0 행만 군 X 로짓으로 바꾼 하이브리드 H_X -> h1lib Blend(분기별 온도 OOF NLL 최소, lora 0.6 /
    deb 0.2 / ng 0.2, 회사 게이트 fold 밖 LR; DeBERTa = H4) -> sinkhorn_balance(ρ 0.35, 2,699행) -> argmax -> fold 0 540행 BA.
    Δ_s(X) = H_{X_s} − H_{C0_s} (같은 시드). bootstrap: fold 0 30프롬프트 단위 paired 1,000회(seed 0).
  고침/망침: fold 0에서 H_{C0_s} SK 오답 -> H_{X_s} 정답(고침), 반대(망침).
  G2 경로 fold 0 근사 (H35 정의 그대로): sim_h23.py P 시나리오 7개(m18 R 1, m12·m9·m6·m3·mvar·imb R 20, default_rng([crc32(이름), seed])),
    하이브리드 G(게이트 뒤, Blend lsm_fn=_lsm) -> center_by_cluster_gamma(G2) -> 지문 200개 이상이면 Sinkhorn -> argmax, BA는 표본 안 fold 0 행만.
    Δ̄_f0 = P 6개(m18, m12, m9, m6, m3, mvar) 시나리오 평균 Δ의 평균, P7_f0 = 7개 시나리오 평균 Δ의 최솟값. 두 시드 평균.
  라벨: fold 0 SK recall X − C0 (목표 3라벨, Claude 형제 4라벨, E 밖 11라벨 평균). 1순위 불일치율(LoRA 단독).
판정 군 H20 (보정 뒤), H20raw는 같은 값을 보고만. 판정 시드 42·1042, 시드 2042는 보고만.
출력 순서: R2·R3·R5·R1 -> B1·B2·B3·B4 -> **판정 입력 줄 (P0-1~4)** -> JSON 저장 -> B5~B8, 시드 2042, 시간 -> R4(마지막).
  (이 PC는 BLAS 차이로 R4가 어긋날 수 있어 판정 입력 줄을 R4 앞에 냅니다.)
--selftest (R5): 모든 H20_s = H20raw_s = C0_s (b = 0) -> 모든 Δ 정확히 0, 고침 = 망침 = 0, H20 = H20raw, 하이브리드 fold 0을 V11로 되돌리면 V11과 같음.
  h20_fold0_logits.npz가 없거나 시드가 빠지면 그 C0_s 자리에 V11 fold 0 로짓을 씁니다(GPU 실행 전·중 점검용).
사용: $PY -I -W ignore analysis_v14/H20_lora_s2_aug/h20_p0_eval.py [--selftest]
끝 표시: "### H20 P0 평가 끝" (selftest: "### H20 P0 selftest 끝"), 실패: "### H20 P0 평가 실패".
"""
import argparse
import hashlib
import json
import sys
import time
import traceback
import warnings
import zlib
from itertools import combinations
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
ap.add_argument("--dir", default=str(ROOT / "out/v14/H20"))
ap.add_argument("--R", type=int, default=20)
args = ap.parse_args()
P = Path(args.dir)
NPZ, GJSON = P / "h20_fold0_logits.npz", P / "h20_gpu.json"
OUT_JSON = P / ("p0_eval_selftest.json" if args.selftest else "p0_eval.json")
FAIL = "### H20 P0 평가 실패"
T0 = time.time()
V11_F0, R1_TOL, R1_NOISE = 0.5870, 0.004, 0.010
R4_REF, R4_TOL = dict(SK=0.6446, M2=0.6420), 0.0005
V11_DEB_MD5 = "0a60a248727c24690b0f29f8a5097108"
H3_CSV = ROOT / "out/v12/H3/sim_runs.csv"
SEEDS, JUDGE = [42, 1042, 2042], [42, 1042]
GROUPS = ["H20"]       # 판정 군 (보정 뒤)
VARS = ["H20raw"]      # 보고만 (보정 없음)
ARMS = GROUPS + VARS
PAIRS4 = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
          ("claude-fable-5", "glm-5.3")]
L2I = {l: i for i, l in enumerate(LABELS)}
K = len(LABELS)
TARGET3 = [L2I[l] for l in ("claude-fable-5", "glm-5.3", "glm-5.3-flash")]
SIB4 = [L2I[l] for l in ("claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5")]
OUT11 = [i for i in range(K) if i not in TARGET3 + SIB4]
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


def recall(y, p):
    tot = np.bincount(y, minlength=K)
    hit = np.bincount(y[p == y], minlength=K)
    return np.where(tot > 0, hit / np.maximum(tot, 1), np.nan)


def ent_nll(X, y):
    lp = lsm(X.astype(np.float64))
    p = np.exp(lp)
    return float((-(p * lp).sum(1)).mean()), float(-lp[np.arange(len(y)), y].mean())


def pair_stats(X, y, a, b):
    """(쌍 안 정확도, 쌍 AUC, 행 수): 정답이 a 또는 b인 행에서 log p(a) − log p(b)."""
    lp = lsm(X.astype(np.float64))
    ia, ib = L2I[a], L2I[b]
    m = np.isin(y, [ia, ib])
    d = lp[m, ia] - lp[m, ib]
    pos = y[m] == ia
    acc = float(np.mean(np.where(pos, d > 0, d < 0)))
    return acc, float(roc_auc_score(pos, d)), int(m.sum())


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


def r2_check(info, seeds):
    """R2 = 설계 4.2 T1~T8 (h20_gpu.json에 GPU 스크립트가 적은 점검 결과)."""
    items = [("T1", all(info.get("T1", {}).values()) and bool(info.get("T1")), info.get("T1")),
             ("T2", all(info.get("T2", {}).values()) and bool(info.get("T2")), {k: v for k, v in info.get("T2", {}).items()}),
             ("T3", all(info.get("T3", {}).values()) and bool(info.get("T3")), info.get("T3"))]
    over = {}
    for s in seeds:
        for g in ("C0", "H20"):
            r = info.get("groups", {}).get(f"stage2-{g}-s{s}-fold0")
            if r is None:
                items.append((f"{g}_{s}", False, "없음"))
                continue
            T = r.get("T", {})
            ok = bool(r.get("done")) and all(all(v.values()) if isinstance(v, dict) else bool(v) for k, v in T.items() if k != "T7")
            items.append((f"{g}_{s} T4·T5·T6·T8", ok, f"행 {r['rows']:,} 스텝 {r['step']}/{r['n_steps']} warmup {r['warmup']} lr {r['lr_body']:g}/{r['lr_head']:g} "
                                                    f"배치 seed {r['batch_seeds']} 가중 합 {r['weights_sum']} 첫 grad {r['first_grad']:.3e} "
                                                    f"checkpointing {r['grad_ckpt']} 스케일러 {r['scaler']}"))
            over[f"{g}_{s}"] = (int(r["skipped"]), int(r["overflow"]))
    for k, okk, txt in items:
        say(f"  R2 {k}: {txt} -> {'맞음' if okk else '틀림'}")
    ok = all(bool(o) for _, o, _ in items)
    say(f"  R2 -> {'맞음' if ok else '틀림'}")
    return ok, dict(items={k: str(t) for k, _, t in items}, skipped_overflow=over)


def main():
    say(f"== H20 P0 평가 시작 ({'selftest R5' if args.selftest else '본'}) ==")
    if md5(DEB_PATHS["H4"]) != V11_DEB_MD5:
        stop("V11 DeBERTa OOF md5 다름")
    D = load_base()
    y, folds, pid, fold = D["y"], D["folds"], D["pid"], D["fold"]
    N = len(y)
    deb = load_deb(DEB_PATHS["H4"], D).astype(np.float32)
    v11 = D["lora"]
    f0 = folds[0][1]
    yf = y[f0]
    res = {"mode": "selftest" if args.selftest else "main"}
    info, b0, S1 = {}, None, None
    if NPZ.exists():
        z = np.load(NPZ)
        say(f"입력 {NPZ.relative_to(ROOT)}: {NPZ.stat().st_size:,}B, md5 {md5(NPZ)}, 수정 {time.strftime('%F %T', time.localtime(NPZ.stat().st_mtime))}, "
            f"키 {sorted(z.files)}")
        if not ((z["ids"] == D["ids"][f0]).all() and (z["y"] == yf).all() and (z["rows"] == f0).all() and list(z["labels"]) == LABELS):
            stop("npz ids/y/rows/labels가 oof_v4 fold 0과 다름")
        b0, S1 = z["b0"].astype(np.float64), z["S1"].astype(np.float32)
        L = {k: z[k].astype(np.float32) for k in z.files if k not in ("ids", "y", "rows", "labels", "b0", "S1")}
        res["npz_md5"] = md5(NPZ)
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
        bz = np.zeros(K)
        L = {**{f"C0_{s}": L[f"C0_{s}"].copy() for s in seeds}, **{f"H20raw_{s}": L[f"C0_{s}"].copy() for s in seeds}}
        for s in seeds:
            L[f"H20_{s}"] = (L[f"H20raw_{s}"] - bz[None, :]).astype(np.float32)
        r5b = all(np.array_equal(L[f"H20_{s}"], L[f"H20raw_{s}"]) for s in seeds)
        say(f"R5 selftest: 모든 H20raw_s = C0_s, b = 0 -> H20 = H20raw 정확히 같음 {tf(r5b)}")
        res["R5_b0"] = bool(r5b)
    missing = [f"{a}_{s}" for s in SEEDS for a in ["C0"] + ARMS if f"{a}_{s}" not in L]
    if missing:
        say(f"주의: 없는 로짓 {missing} (GPU 실행이 시간 한도로 멈췄을 수 있음)")
    if not all(f"{a}_{s}" in L for s in JUDGE for a in ["C0"] + GROUPS):
        stop("판정 시드 42·1042의 C0·H20이 다 있지 않음: 판정하지 않음 (설계 6.1-2)")
    say(f"시드 {seeds} | 로짓 {len(L)}개")

    # ---- R2, R3, R5 (보정 일관)
    if not args.selftest:
        r2, r2d = r2_check(info, seeds)
        res["R2"] = dict(ok=r2, **r2d)
        bad = {k: int((~np.isfinite(v)).sum()) for k, v in L.items()}
        so = r2d.get("skipped_overflow", {})
        r3 = all(v == 0 for v in bad.values()) and np.isfinite(S1).all()
        t7 = all(v[1] <= 3 for v in so.values())
        say(f"R3 로짓 NaN/inf 개수 합 {sum(bad.values())} (군별 {bad}, S1 {int((~np.isfinite(S1)).sum())}) -> {'맞음' if r3 else '틀림'} | "
            f"T7 군별 (비정상 손실 건너뜀, fp16 overflow로 건너뛴 갱신) {so} (overflow ≤ 3) -> {'맞음' if t7 else '틀림 (S2에 알림)'}")
        res["R3"] = dict(ok=bool(r3), nonfinite=bad, T7=bool(t7), skipped_overflow=so)
        mx = max(float(np.abs(L[f"H20_{s}"] - (L[f"H20raw_{s}"] - b0[None, :]).astype(np.float32)).max()) for s in seeds if f"H20_{s}" in L)
        E7 = [L2I[l] for l in ("claude-fable-5", "glm-5.3", "glm-5.3-flash", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5")]
        b_ok = abs(b0[L2I["claude-fable-5"]] - 0.4887) <= 1e-4 and all(abs(b0[i] - 0.4855) <= 1e-4 for i in E7[1:]) and \
            all(b0[i] == 0 for i in range(K) if i not in E7)
        r5 = mx <= 1e-6 and b_ok
        say(f"R5 보정 일관: max |H20 − (H20raw − b0)| {mx:.3g} (≤ 1e-6) | b0 fable {b0[L2I['claude-fable-5']]:.4f}, 그 밖 E 6라벨 "
            f"{sorted(set(np.round(b0[E7[1:]], 4)))}, E 밖 11라벨 최대 |b| {np.abs(np.delete(b0, E7)).max()} (설계 3.3) -> {'맞음' if r5 else '틀림'}")
        res["R5"] = dict(ok=bool(r5), maxdiff=mx, b0=b0.tolist())
        if not (r2 and r3 and r5):
            say("R2·R3·R5 중 틀림: 설계 6.2에 따라 멈춤 대상 (아래 숫자는 참고). S3가 S2에 알림.")

    # ---- R1
    b1 = {k: bas(yf, L[k].argmax(1)) for k in L}
    b1["V11"] = bas(yf, v11[f0].argmax(1))
    d = b1["C0_42"] - V11_F0
    c0m = float(np.mean([b1[f"C0_{s}"] for s in seeds]))
    if abs(d) <= R1_TOL:
        r1 = "맞음"
    elif len(seeds) == 3 and abs(c0m - V11_F0) <= R1_NOISE:
        r1 = "재학습 잡음 범위"
    else:
        r1 = "범위 밖"
    dis = float((L["C0_42"].argmax(1) != v11[f0].argmax(1)).mean())
    say(f"R1 C0_42 fold 0 단독 BA {b1['C0_42']:.4f} vs V11 {V11_F0} (재계산 {b1['V11']:.4f}) -> 차이 {d:+.4f} | C0 시드 {seeds} 평균 {c0m:.4f} "
        f"(차이 {c0m - V11_F0:+.4f}) -> {r1} (±{R1_TOL} 맞음, 아니면 C0 세 시드 평균 ±{R1_NOISE} 재학습 잡음 범위) | 참고: C0_42 vs V11 1순위 불일치율 {dis:.4f}")
    if S1 is not None:
        say(f"  참고: Stage-1만 (npz S1) fold 0 단독 BA {bas(yf, S1.argmax(1)):.4f} (v9 로그 0.5611)")
    res["R1"] = dict(c0_42=b1["C0_42"], v11=b1["V11"], diff=d, c0_mean=c0m, verdict=r1, top1_disagree_v11=dis,
                     s1_ba=None if S1 is None else bas(yf, S1.argmax(1)))
    if r1 == "범위 밖" and not args.selftest:
        say("R1 범위 밖: 설계 6.2 규칙에 따라 판정하지 않음(아래 숫자는 참고). S3가 S2에 알림.")

    # ---- 하이브리드 (B2용 h1lib lsm, B4용 _lsm)
    arms = [k for k in [f"C0_{s}" for s in seeds] + [f"{a}_{s}" for s in seeds for a in ARMS] if k in L]
    cache, GS = {}, {}

    def run_hyb(name, X0):
        lora = v11.copy()
        lora[f0] = X0
        b = Blend(D["ng"], lora, deb, y, folds)
        G = b.gate(b.blend(W_BASE))
        S = sinkhorn_balance(G)
        cache[name] = dict(sk=S.argmax(1), gate=G.argmax(1), T=b.T, G=G)
        bh = Blend(D["ng"], lora, deb, y, folds, lsm_fn=_lsm)
        GS[name] = bh.gate(bh.blend(W_BASE))
    t = time.time()
    run_hyb("V11", v11[f0])
    for k in arms:
        run_hyb(k, L[k])
    run_hyb("back", v11[f0])  # 하이브리드 fold 0을 V11로 되돌림
    say(f"하이브리드 {len(cache)}개 Blend·게이트·SK (+ _lsm 게이트) {time.time() - t:.0f}초 | 온도 V11 {cache['V11']['T']} / C0_42 {cache['C0_42']['T']} / "
        f"H20_42 {cache['H20_42']['T']} / H20raw_42 {cache['H20raw_42']['T']}")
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
    say("== B1 fold 0 LoRA 단독 (540행): argmax BA | 평균 엔트로피 H(p_i) (온도 1) | NLL (라벨 평활 없음). X − C0는 같은 시드 ==")
    EN = {k: ent_nll(L[k], yf) for k in L}
    EN["V11"] = ent_nll(v11[f0], yf)
    B1 = {}
    for s in seeds:
        for a in ["C0"] + ARMS:
            k = f"{a}_{s}"
            if k not in L:
                continue
            c = f"C0_{s}"
            B1[k] = dict(ba=b1[k], ent=EN[k][0], nll=EN[k][1], d_ba=b1[k] - b1[c], d_ent=EN[k][0] - EN[c][0], d_nll=EN[k][1] - EN[c][1])
            say(f"  {k:11s}: BA {b1[k]:.4f} ({b1[k] - b1[c]:+.4f}) | H {EN[k][0]:.4f} ({EN[k][0] - EN[c][0]:+.4f}) | NLL {EN[k][1]:.4f} "
                f"({EN[k][1] - EN[c][1]:+.4f})")
    say(f"  V11        : BA {b1['V11']:.4f} | H {EN['V11'][0]:.4f} | NLL {EN['V11'][1]:.4f}")
    B1m = {X: float(np.mean([B1[f"{X}_{s}"]["d_ba"] for s in JUDGE])) for X in ARMS if all(f"{X}_{s}" in L for s in JUDGE)}
    for X, v in B1m.items():
        say(f"  {X}: 단독 BA Δ 두 시드(42·1042) 평균 {v:+.4f} ({v:+.6f})")
    res["B1"], res["B1_dmean"] = B1, B1m

    # ---- B2·B3 (판정 시드)
    B2, B3 = {}, {}
    for X in ARMS:
        if not all(f"{X}_{s}" in L for s in JUDGE):
            continue
        per, dss, fx_t, bk_t = {}, [], 0, 0
        for s in seeds:
            xa, xb = f"{X}_{s}", f"C0_{s}"
            if xa not in L:
                continue
            ds = boot_ds(xa, xb)
            fx, bk, ch = fixbrk(xa, xb)
            per[s] = dict(sk_x=skf[xa], sk_c0=skf[xb], d=skf[xa] - skf[xb], boot=bsum(ds), fix=fx, brk=bk, changed=ch,
                          gate_x=fast_ba(yf, cache[xa]["gate"][f0]), gate_c0=fast_ba(yf, cache[xb]["gate"][f0]),
                          sk_all_x=bas(y, cache[xa]["sk"]), sk_all_c0=bas(y, cache[xb]["sk"]))
            if s in JUDGE:
                dss.append(ds)
                fx_t += fx
                bk_t += bk
        dbar = float(np.mean([per[s]["d"] for s in JUDGE]))
        B2[X] = dict(per_seed={str(s): v for s, v in per.items()}, dbar=dbar, boot_mean=bsum((dss[0] + dss[1]) / 2))
        B3[X] = dict(fix=fx_t, brk=bk_t, per_seed={str(s): (per[s]["fix"], per[s]["brk"], per[s]["changed"]) for s in per})
    say(f"== B2 교체 블렌드 SK fold 0 (540행) BA, Δ_s(X) = H_X_s − H_C0_s | bootstrap(30프롬프트, {N_BOOT}회, seed 0) P(Δ > 0), 95% 구간 ==")
    for X, r in B2.items():
        for s in seeds:
            if str(s) not in r["per_seed"]:
                continue
            q = r["per_seed"][str(s)]
            say(f"  {X:6s} 시드 {s:4d}{'' if s in JUDGE else ' (보고)'}: H_X {q['sk_x']:.4f} vs H_C0 {q['sk_c0']:.4f} -> Δ {q['d']:+.4f} ({q['d']:+.6f}) | "
                f"P {q['boot']['p']:.3f} [{q['boot']['lo']:+.4f}, {q['boot']['hi']:+.4f}] | 게이트 뒤 fold 0 {q['gate_x']:.4f} / {q['gate_c0']:.4f} | "
                f"전체 2,699행 SK {q['sk_all_x']:.4f} / {q['sk_all_c0']:.4f}")
        bm = r["boot_mean"]
        say(f"  {X:6s} 두 시드 평균 Δ̄ {r['dbar']:+.4f} ({r['dbar']:+.6f}) | 두 시드 평균 bootstrap P(Δ̄ > 0) {bm['p']:.3f} [{bm['lo']:+.4f}, {bm['hi']:+.4f}]")
    say(f"  참고: H_V11 fold 0 SK {skf['V11']:.4f} | " + " | ".join(f"H_C0_{s} − V11 {skf[f'C0_{s}'] - skf['V11']:+.4f}" for s in seeds))
    say("== B3 fold 0 SK 고침/망침 (H_C0_s 기준 -> H_X_s) ==")
    for X, r in B3.items():
        say(f"  {X:6s}: " + " | ".join(f"시드 {s} 바뀜 {v[2]}, 고침 {v[0]}, 망침 {v[1]}" for s, v in r["per_seed"].items())
            + f" || 두 시드(42·1042) 합 고침 {r['fix']} / 망침 {r['brk']}")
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
    for X in ARMS:
        if not all(f"{X}_{s}" in L for s in JUDGE):
            continue
        ss = [s for s in seeds if f"{X}_{s}" in L]
        out = {}
        for col in ("f0", "all"):
            sm = {s: {sc: float((agg.get_group(sc)[f"{col}_{X}_{s}"] - agg.get_group(sc)[f"{col}_C0_{s}"]).mean()) for sc in P7} for s in ss}
            dbar = {s: float(np.mean([sm[s][sc] for sc in P6])) for s in ss}
            p7 = {s: float(min(sm[s].values())) for s in ss}
            two = {sc: float(np.mean([sm[s][sc] for s in JUDGE])) for sc in P7}
            out[col] = dict(scen_mean={str(s): v for s, v in sm.items()}, dbar={str(s): v for s, v in dbar.items()},
                            p7={str(s): v for s, v in p7.items()}, dbar2=float(np.mean([dbar[s] for s in JUDGE])), scen_mean2=two,
                            p7_2=float(min(two.values())))
        B4[X] = out
    for X, out in B4.items():
        for col, nm in (("f0", "fold 0 행"), ("all", "전체 행(참고)")):
            o = out[col]
            say(f"  {X:6s} [{nm}] Δ̄ (P 6개) " + " / ".join(f"시드 {s} {v:+.4f}" for s, v in o["dbar"].items())
                + f" -> 두 시드(42·1042) 평균 {o['dbar2']:+.4f} ({o['dbar2']:+.6f}) | P7 최솟값 " + " / ".join(f"시드 {s} {v:+.4f}" for s, v in o["p7"].items())
                + f" / 두 시드 평균 Δ의 최솟값 {o['p7_2']:+.4f} | 시나리오별 두 시드 평균 Δ: " + ", ".join(f"{sc} {v:+.4f}" for sc, v in o["scen_mean2"].items()))
    say("  참고 평균 BA (fold 0 행, 시나리오 평균): " + " | ".join(
        f"{sc}: V11 {agg.get_group(sc)['f0_V11'].mean():.4f}, C0_42 {agg.get_group(sc)['f0_C0_42'].mean():.4f}, "
        f"H20_42 {agg.get_group(sc)['f0_H20_42'].mean():.4f}" for sc in P7))
    res["B4"] = B4
    csv_out = P / ("p0_sim_runs_selftest.csv" if args.selftest else "p0_sim_runs.csv")
    df.to_csv(csv_out, index=False)
    say(f"  반복별 값: {csv_out.relative_to(ROOT)} ({len(df)}행)")

    # ---- 판정 입력 줄 (R4 앞)
    say("== 판정 입력 (설계 6.3, 실행 전 고정. 판정은 S2. 판정 군 H20, H20raw는 보고만) ==")
    P0 = {}
    for X in ARMS:
        p1 = B1m[X] >= -0.005
        p2 = B2[X]["dbar"] > 0
        p3 = B3[X]["fix"] > B3[X]["brk"]
        p4 = B4[X]["f0"]["dbar2"] >= 0
        P0[X] = {"P0-1": bool(p1), "P0-2": bool(p2), "P0-3": bool(p3), "P0-4": bool(p4), "all": bool(p1 and p2 and p3 and p4)}
        tag = "" if X in GROUPS else " (보고만)"
        say(f"  [{X}]{tag} P0-1 입력: 단독 BA Δ 두 시드 평균 {B1m[X]:+.4f} ({B1m[X]:+.6f}) ≥ −0.005 -> {tf(p1)}")
        say(f"  [{X}]{tag} P0-2 입력: 교체 블렌드 SK fold 0 Δ̄ 두 시드 평균 {B2[X]['dbar']:+.4f} ({B2[X]['dbar']:+.6f}) > 0 -> {tf(p2)} "
            f"(참고 P(Δ̄ > 0) {B2[X]['boot_mean']['p']:.3f})")
        say(f"  [{X}]{tag} P0-3 입력: 두 시드 합 고침 {B3[X]['fix']} > 망침 {B3[X]['brk']} -> {tf(p3)}")
        say(f"  [{X}]{tag} P0-4 입력: G2 경로 fold 0 근사 Δ̄_f0 두 시드 평균 {B4[X]['f0']['dbar2']:+.4f} ({B4[X]['f0']['dbar2']:+.6f}) ≥ 0 -> {tf(p4)} "
            f"(참고 P7_f0 {B4[X]['f0']['p7_2']:+.4f})")
    for X in ARMS:
        print(f"P0 입력 줄 [{X}]{'' if X in GROUPS else ' (보고만)'}: P0-1 {tf(P0[X]['P0-1'])} (단독 Δ {B1m[X]:+.4f}) | P0-2 {tf(P0[X]['P0-2'])} "
              f"(SK Δ̄ {B2[X]['dbar']:+.4f}) | P0-3 {tf(P0[X]['P0-3'])} (고침 {B3[X]['fix']} / 망침 {B3[X]['brk']}) | P0-4 {tf(P0[X]['P0-4'])} "
              f"(Δ̄_f0 {B4[X]['f0']['dbar2']:+.4f}) | 넷 다 참: {tf(P0[X]['all'])} | R1 {r1}", flush=True)
    print(f"P0 입력 줄 [가설]: 판정 군 H20 넷 다 참 -> {tf(P0['H20']['all'])} (이 PC 참고값; 판정은 서버 값)", flush=True)
    res["P0"] = P0
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    say(f"저장 {OUT_JSON.relative_to(ROOT)} (판정 입력까지)")

    # ---- B5 4쌍
    say("== B5 목표 4쌍 fold 0 단독: 쌍 안 정확도(정답 A·B 행에서 log p(A) vs log p(B)로 맞힌 비율) / 쌍 AUC(log p(A) − log p(B) 순위 AUC), X − C0 ==")
    B5 = {}
    for a_, b_ in PAIRS4:
        r = {k: pair_stats(L[k], yf, a_, b_) for k in L}
        r["V11"] = pair_stats(v11[f0], yf, a_, b_)
        B5[f"{a_}|{b_}"] = {k: dict(acc=v[0], auc=v[1], n=v[2]) for k, v in r.items()}
        parts = []
        for s in seeds:
            c = r[f"C0_{s}"]
            parts.append(f"시드 {s} C0 {c[0]:.4f}/{c[1]:.4f}, " + ", ".join(
                f"{X} {r[f'{X}_{s}'][0] - c[0]:+.4f}/{r[f'{X}_{s}'][1] - c[1]:+.4f}" for X in ARMS if f"{X}_{s}" in r))
        dm = {X: (float(np.mean([r[f"{X}_{s}"][0] - r[f"C0_{s}"][0] for s in JUDGE])), float(np.mean([r[f"{X}_{s}"][1] - r[f"C0_{s}"][1] for s in JUDGE])))
              for X in ARMS}
        say(f"  {a_} · {b_} ({r['V11'][2]}행): " + " | ".join(parts) + f" | 두 시드 평균 Δ " + ", ".join(f"{X} {v[0]:+.4f}/{v[1]:+.4f}" for X, v in dm.items())
            + f" | V11 {r['V11'][0]:.4f}/{r['V11'][1]:.4f}")
    res["B5_pairs"] = B5

    # ---- B6 라벨 recall
    say("== B6 fold 0 SK recall X − C0 (하이브리드 SK, 540행): 목표 3라벨 / Claude 형제 4라벨 / E 밖 11라벨 평균 ==")
    B6 = {}
    for X in ARMS:
        per = {}
        for s in seeds:
            if f"{X}_{s}" not in L:
                continue
            rx, rc = recall(yf, cache[f"{X}_{s}"]["sk"][f0]), recall(yf, cache[f"C0_{s}"]["sk"][f0])
            dd = rx - rc
            per[str(s)] = dict(target3=float(np.nanmean(dd[TARGET3])), sib4=float(np.nanmean(dd[SIB4])), out11=float(np.nanmean(dd[OUT11])),
                               per_label={LABELS[i]: float(dd[i]) for i in TARGET3 + SIB4})
            say(f"  {X:6s} 시드 {s}: 목표 3라벨 {per[str(s)]['target3']:+.4f} ("
                + ", ".join(f"{LABELS[i]} {dd[i]:+.4f}" for i in TARGET3) + f") | 형제 4라벨 {per[str(s)]['sib4']:+.4f} ("
                + ", ".join(f"{LABELS[i]} {dd[i]:+.4f}" for i in SIB4) + f") | E 밖 11라벨 평균 {per[str(s)]['out11']:+.4f}")
        mm = {k: float(np.mean([per[str(s)][k] for s in JUDGE])) for k in ("target3", "sib4", "out11")}
        say(f"  {X:6s} 두 시드 평균: 목표 3 {mm['target3']:+.4f} | 형제 4 {mm['sib4']:+.4f} | E 밖 11 {mm['out11']:+.4f}")
        B6[X] = dict(per_seed=per, mean2=mm)
    res["B6_recall"] = B6

    # ---- B7 1순위 불일치율
    say("== B7 1순위 불일치율 (LoRA 단독 fold 0 argmax가 다른 비율) ==")

    def dis1(a, b):
        A = v11[f0] if a == "V11" else L[a]
        B = v11[f0] if b == "V11" else L[b]
        return float((A.argmax(1) != B.argmax(1)).mean())
    B7 = {}
    for s in seeds:
        for X in ARMS:
            if f"{X}_{s}" in L:
                B7[f"{X}_{s}|C0_{s}"] = dis1(f"{X}_{s}", f"C0_{s}")
    for a_, b_ in list(combinations([f"C0_{s}" for s in seeds], 2)) + list(combinations([f"H20_{s}" for s in seeds if f"H20_{s}" in L], 2)) + \
            [("C0_42", "V11"), ("H20_42", "V11")]:
        B7[f"{a_}|{b_}"] = dis1(a_, b_)
    for s in seeds:
        if f"H20_{s}" in L:
            B7[f"H20_{s}|H20raw_{s}"] = dis1(f"H20_{s}", f"H20raw_{s}")
    say("  " + " | ".join(f"{k.replace('|', ' vs ')} {v:.4f}" for k, v in B7.items()))
    res["B7_top1"] = B7

    # ---- B8 시드 2042 (보고)
    if 2042 in seeds and "H20_2042" in L:
        say("== B8 시드 2042 (보고만): H20 − C0 ==")
        for X in ARMS:
            q = B2[X]["per_seed"].get("2042")
            v4 = B4[X]["f0"]["dbar"].get("2042")
            say(f"  [{X}] 단독 BA Δ {B1[f'{X}_2042']['d_ba']:+.4f} | SK fold 0 Δ {q['d']:+.4f} (P {q['boot']['p']:.3f}) | 고침 {q['fix']} / 망침 {q['brk']} | "
                f"G2 근사 Δ̄_f0 {v4:+.4f}, P7_f0 {B4[X]['f0']['p7']['2042']:+.4f}")
        res["B8_seed2042"] = {X: dict(d_ba=B1[f"{X}_2042"]["d_ba"], d_sk=B2[X]["per_seed"]["2042"]["d"], fix=B2[X]["per_seed"]["2042"]["fix"],
                                      brk=B2[X]["per_seed"]["2042"]["brk"], dbar_f0=B4[X]["f0"]["dbar"]["2042"], p7_f0=B4[X]["f0"]["p7"]["2042"])
                              for X in ARMS}
        sdc = float(np.std([b1[f"C0_{s}"] for s in seeds], ddof=1))
        sdh = float(np.std([b1[f"H20_{s}"] for s in seeds], ddof=1))
        sks = float(np.std([skf[f"C0_{s}"] for s in seeds], ddof=1))
        say(f"  시드 잡음 (세 시드, ddof 1): C0 단독 BA 표준편차 {sdc:.4f} | H20 단독 BA 표준편차 {sdh:.4f} | C0 하이브리드 SK fold 0 표준편차 {sks:.4f}")
        res["seed_noise"] = dict(sd_ba_c0=sdc, sd_ba_h20=sdh, sd_sk_c0=sks)

    # ---- 시간
    if info.get("groups"):
        say("== 시간 (본 단계 추정용) ==")
        tm = {}
        for nm, r in info["groups"].items():
            if "train_secs" not in r:
                continue
            tm[nm] = dict(train_min=r["train_secs"] / 60, predict_min=r.get("predict_secs", float("nan")) / 60,
                          group_min=r.get("group_secs", float("nan")) / 60, s_per_step=r["train_secs"] / max(1, r["step"]),
                          gpu_peak=r.get("gpu_peak_train_gib"))
            q = tm[nm]
            say(f"  {nm}: Stage 2 {q['train_min']:.1f}분 ({r['step']}스텝, {q['s_per_step']:.3f}초/스텝) | 예측 {q['predict_min']:.2f}분 | "
                f"군 전체 {q['group_min']:.1f}분 | GPU 최대 {q['gpu_peak']}GiB")
        say(f"  GPU 전체 {info.get('total_minutes', float('nan')):.1f}분")
        res["time"] = tm

    # ---- R5 (selftest)
    if args.selftest:
        z1 = all(v["d_ba"] == 0 and v["d_ent"] == 0 and v["d_nll"] == 0 for v in B1.values())
        z2 = all(v["d"] == 0 for X in B2 for v in B2[X]["per_seed"].values())
        z3 = all(B3[X]["fix"] == 0 and B3[X]["brk"] == 0 for X in B3)
        z4 = all(float((df[f"{c}_{X}_{s}"] - df[f"{c}_C0_{s}"]).abs().max()) == 0.0 for X in B4 for s in seeds for c in ("f0", "all"))
        res["R5"] = bool(z1 and z2 and z3 and z4 and back and res["R5_b0"])
        say(f"R5 selftest 모든 X = C0 -> 단독 Δ 0 {tf(z1)} | SK Δ 정확히 0 {tf(z2)} | 고침 = 망침 = 0 {tf(z3)} | G2 근사 Δ 0 (fold 0·전체 행) {tf(z4)} | "
            f"b = 0이면 H20 = H20raw {tf(res['R5_b0'])} | 되돌림 {tf(back)} -> {'맞음' if res['R5'] else '틀림'}")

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
        if not res["R5"]:
            stop("R5 selftest 어긋남", 1)
        say("### H20 P0 selftest 끝" + ("" if r4a and r4b else " (R4 틀림: 이 PC BLAS 차이일 수 있음, 서버 값으로 판단)"))
        return
    if not (r4a and r4b):
        stop("R4 어긋남 (판정 입력 줄은 위에 있음; 이 PC면 BLAS 차이일 수 있음, 서버 값으로 판단)")
    say("### H20 P0 평가 끝")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
