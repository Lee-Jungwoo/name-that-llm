"""실험 14-H46 P0 평가 (design.md 5장 지표, 6.1 R1~R5, 6.2 판정 입력 줄, 6.4 참고 분기 표). CPU만, 재학습 없음.
틀: analysis_v14/H20_lora_s2_aug/h20_p0_eval.py (B4 G2 경로 fold 0 근사, 판정 입력 줄을 R4 앞에), analysis_v14/H6_gemma_lora/p0_eval.py
(1순위 불일치율·Spearman·쌍 AUC·학습 기록), 4분기 블렌드·nested w는 analysis_v14/H46_llama_l24/s2_p0_ref.py를 그대로 옮김(함수 four_branch).
원본은 고치지 않았습니다. 대회 지문 원문은 출력하지 않습니다.

입력 (out/v14/H46/, 이 PC GPU 산출물): h46_fold0_logits.npz (ids, y, rows, labels, L_42, L_1042 = Stage 2 fold 0 로짓, S1 = Stage-1만),
  h46_gpu.json (T1~T8, 탐침, 시간, Stage 1 곡선).
비교 (읽기만): n-gram·v9 4B = analysis_v10/oof_v10.npz (ng_logits, lora_logits), DeBERTa H4 = out/v11/H4/ntl_deb_v11h4_oof.npz (md5 0a60a248…),
  v4 4B = analysis_v4/oof_v4.npz lora_oof, 8B = out/v12/H6/stage2/ntl_lora_v12h6_8b_oof.npz, Gemma = out/v14/H6/ntl_lora_v14h6_oof.npz,
  fold = analysis_v4/oof_v4.npz, R4(G2) = out/v12/H3/sim_runs.csv ba_BASE.
지표 (설계 5장):
  4분기 블렌드: fold 0 행만 BL_w = (1 − w)·V11 블렌드(h1lib Blend.blend(W_BASE)) + w·lsm(X / T_X), 나머지 행은 V11 블렌드(하이브리드).
    T_X = best_t(X, y_fold0). 게이트 = V11 Blend.gate(특화 LR은 V11 세 분기) -> sinkhorn_balance(ρ 0.35, 2,699행) -> argmax -> fold 0 BA.
    nested w: fold 0의 30프롬프트를 고정 5묶음(정렬한 고유 prompt_id에 default_rng(0).permutation, 묶음 g = 순열 g::5)으로 나누고,
    묶음 g의 w_g = 나머지 4묶음 행 SK BA가 가장 높은 W_GRID 값(SK는 fold 0 전체에 같은 w, 동률이면 작은 w). 행마다 w_g로 게이트 -> SK 한 번.
    Δ = BA(nested) − BA(V11 SK fold 0). 고침/망침: V11 SK 오답 -> nested SK 정답(고침), 반대(망침).
  G2 경로 fold 0 근사 (H20 B4 정의): sim_h23.py P 시나리오 7개(m18 R 1, 나머지 R 20, default_rng([crc32(이름), seed])),
    하이브리드 G = Blend(lsm_fn=_lsm) 게이트 뒤(fold 0 행은 위 nested w 그대로, X 온도는 _lsm으로 fold 0에서) -> center_by_cluster_gamma(G2)
    -> 지문 200개 이상이면 Sinkhorn -> argmax, BA는 표본 안 fold 0 행만. Δ̄_f0 = P 6개 시나리오 평균 Δ(X − V11)의 평균, P7_f0 = 7개 중 최솟값.
  오답 겹침(보고): 1순위 불일치율 vs v9 4B·n-gram·DeBERTa H4·v4 4B·8B·Gemma, V11 SK 오답 중 X 단독 정답 수, 둘 다 틀림 비율
    (X와 v9 4B가 같이 틀린 행 / X 단독 오답이면서 V11 SK 오답인 행, 540행 기준), 정답 클래스 log 확률 Spearman(vs v9, DeBERTa, n-gram),
    목표 4쌍 단독 쌍 안 정확도·쌍 AUC.
판정 입력 (설계 6.2, 실행 전 고정; 판정은 S2): P0-1 단독 BA 두 시드 평균 ≥ 0.5570, P0-2 nested SK Δ 두 시드 평균 > 0,
  P0-3 두 시드 합 고침 > 망침, P0-4 Δ̄_f0 두 시드 평균 ≥ 0. Stage-1만(S1)은 보고만.
출력 순서: R1 -> 참고 분기·R2·R3 -> R5 -> 군별 값 -> G2 근사 -> **판정 입력 줄 (P0-1~4)** -> JSON 저장 -> 오답 겹침·쌍·학습 기록·시간 -> R4(마지막).
  (이 PC는 BLAS 차이로 R4가 어긋날 수 있어 판정 입력 줄을 R4 앞에 냅니다.)
--selftest: X = v9 4B 사본(R2: nested w 모두 0, Δ 정확히 0, 고침 = 망침 = 0, G2 근사 Δ 정확히 0)과 X = v4 4B(R3: 단독 0.5426, nested w
  [0, 0, 0.15, 0, 0.15], Δ −0.0056, 고침 1 / 망침 4 = S2 logs/s2_p0_ref.log)만. GPU 산출물이 없어도 돕니다.
사용: $PY -I -W ignore analysis_v14/H46_llama_l24/h46_p0_eval.py [--selftest]
끝 표시: "### H46 P0 평가 끝" (selftest: "### H46 P0 selftest 끝"), 실패: "### H46 P0 평가 실패".
"""
import argparse
import hashlib
import json
import math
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
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from common import CLUSTER_DISTANCE, SINKHORN, SINKHORN_MIN_ROWS, _lsm, fast_clusters, load_oof  # noqa: E402
from common import bas as c_bas  # noqa: E402
from common import sinkhorn_balance as c_sinkhorn  # noqa: E402
from h1lib import DEB_PATHS, LABELS, W_BASE, Blend, bas, best_t, load_base, load_deb, lsm, sinkhorn_balance  # noqa: E402

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--dir", default=str(ROOT / "out/v14/H46"))
ap.add_argument("--R", type=int, default=20)
args = ap.parse_args()
P = Path(args.dir)
NPZ, GJSON = P / "h46_fold0_logits.npz", P / "h46_gpu.json"
OUT_JSON = P / ("p0_eval_selftest.json" if args.selftest else "p0_eval.json")
FAIL = "### H46 P0 평가 실패"
T0 = time.time()
V9_F0, P01_MIN = 0.5870, 0.5570                     # 설계 6.2 P0-1 (= v9 fold 0 − 0.03)
R1_REF = dict(sk=0.6296, wrong=200)                 # 설계 6.1 R1
R3_REF = dict(ba=0.5426, w=[0.0, 0.0, 0.15, 0.0, 0.15], d=-0.0056, fix=1, brk=4)  # 설계 6.1 R3 (S2 logs/s2_p0_ref.log)
R4_REF, R4_TOL = dict(SK=0.6446, M2=0.6420), 0.0005
V11_DEB_MD5 = "0a60a248727c24690b0f29f8a5097108"
H3_CSV = ROOT / "out/v12/H3/sim_runs.csv"
W_GRID = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]  # 설계 5장
SEEDS = [42, 1042]
GROUPS = [f"L_{s}" for s in SEEDS]                   # 판정 군 (두 시드)
PAIRS4 = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
          ("claude-fable-5", "glm-5.3")]
L2I = {l: i for i, l in enumerate(LABELS)}
K = len(LABELS)
N_BOOT = 1000
P6 = ["m18", "m12", "m9", "m6", "m3", "mvar"]
P7 = P6 + ["imb"]
REF_FILES = {"q8B_v12H6": "out/v12/H6/stage2/ntl_lora_v12h6_8b_oof.npz", "gemma_v14H6": "out/v14/H6/ntl_lora_v14h6_oof.npz"}
REF_NAMES = {"v9_copy": "v9 4B 사본 (점검)", "v4_4B": "v4 4B (같은 표본 Qwen3-4B)", "q8B_v12H6": "v12-H6 8B (같은 표본 Qwen3-8B)",
             "gemma_v14H6": "v14-H6 Gemma-4-E4B (같은 표본)", "L_42": "Llama L24 시드 42", "L_1042": "Llama L24 시드 1042",
             "S1": "Llama L24 Stage-1만 (보고)"}


def say(*a):
    print(f"[{(time.time() - T0) / 60:5.1f}분]", *a, flush=True)


def stop(msg, code=2):
    say(f"{FAIL}: {msg}")
    sys.exit(code)


def tf(v):
    return "참" if v else "거짓"


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def inner_groups(pid_f0):
    """s2_p0_ref.py 그대로: fold 0의 30프롬프트를 고정 5묶음으로."""
    up = np.unique(pid_f0)
    perm = np.random.default_rng(0).permutation(len(up))
    return [np.isin(pid_f0, up[perm[g::5]]) for g in range(5)]


# ---------------------------------------------------------------- γ(n_c) 셀 (H6, 읽어서 exec만; sim_h23.py·H20과 같음)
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


def pair_stats(LP, y, a, b):
    """(쌍 안 정확도, 쌍 AUC, 행 수): 정답이 a 또는 b인 행에서 log p(a) − log p(b)."""
    ia, ib = L2I[a], L2I[b]
    m = np.isin(y, [ia, ib])
    d = LP[m, ia] - LP[m, ib]
    pos = y[m] == ia
    return float(np.mean(np.where(pos, d > 0, d < 0))), float(roc_auc_score(pos, d)), int(m.sum())


def main():
    say(f"== H46 P0 평가 시작 ({'selftest R2·R3' if args.selftest else '본'}) ==")
    if md5(DEB_PATHS["H4"]) != V11_DEB_MD5:
        stop("V11 DeBERTa OOF md5 다름")
    D = load_base()
    y, folds, pid, fold = D["y"], D["folds"], D["pid"], D["fold"]
    N = len(y)
    deb = load_deb(DEB_PATHS["H4"], D)
    v9 = D["lora"]
    f0 = folds[0][1]
    yf = y[f0]
    res = {"mode": "selftest" if args.selftest else "main"}

    # ---- V11 (h1lib lsm: 판정용 SK / _lsm: G2 근사용)
    b = Blend(D["ng"], v9, deb, y, folds)
    base = b.blend(W_BASE)
    G_v11 = b.gate(base)
    sk_v11 = sinkhorn_balance(G_v11).argmax(1)
    v11f0 = bas(yf, sk_v11[f0])
    wrong = sk_v11[f0] != yf
    r1 = round(v11f0, 4) == R1_REF["sk"] and int(wrong.sum()) == R1_REF["wrong"]
    say(f"R1 V11 fold 0 SK BA {v11f0:.4f} ({v11f0:.6f}), 오답 {int(wrong.sum())} (기대 {R1_REF['sk']}, {R1_REF['wrong']}) -> {'맞음' if r1 else '틀림'} | "
        f"V11 온도 {b.T}")
    res["R1"] = dict(ok=bool(r1), sk_f0=v11f0, wrong=int(wrong.sum()))
    if not r1:
        stop("R1 어긋남 (설계 6.1: 멈춤)")
    bh = Blend(D["ng"], v9, deb, y, folds, lsm_fn=_lsm)
    base_h = bh.blend(W_BASE)
    GS = {"V11": bh.gate(base_h)}
    G = inner_groups(pid[f0])
    say(f"안쪽 묶음 행 수 {[int(g.sum()) for g in G]}")

    # ---- 군 X 모으기
    v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    assert (v4["y"] == y).all() and (v4["fold"] == fold).all()
    REF = {"v9_copy": v9[f0].copy(), "v4_4B": v4["lora_oof"][f0].astype(np.float32)}
    FULL = {"v9": v9, "v4_4B": v4["lora_oof"]}
    for name, p in REF_FILES.items():
        if (ROOT / p).exists():
            z = np.load(ROOT / p)
            assert (z["ids"] == D["ids"]).all() and (z["y"] == y).all()
            REF[name] = z["oof"][f0]
            FULL[name] = z["oof"]
            say(f"참고 분기 {name}: {p} md5 {md5(ROOT / p)}")
        else:
            say(f"참고 분기 {name}: {p} 없음 (표에서 뺌)")
    X = dict(REF)
    info = {}
    if not args.selftest:
        if not NPZ.exists():
            stop(f"{NPZ} 없음")
        z = np.load(NPZ)
        say(f"입력 {NPZ.relative_to(ROOT)}: {NPZ.stat().st_size:,}B, md5 {md5(NPZ)}, 수정 {time.strftime('%F %T', time.localtime(NPZ.stat().st_mtime))}, "
            f"키 {sorted(z.files)}")
        if not ((z["ids"] == D["ids"][f0]).all() and (z["y"] == yf).all() and (z["rows"] == f0).all() and list(z["labels"]) == LABELS):
            stop("npz ids/y/rows/labels가 oof_v4 fold 0과 다름")
        for k in GROUPS + ["S1"]:
            if k not in z.files:
                stop(f"npz에 {k} 없음: 판정하지 않음")
            X[k] = z[k].astype(np.float32)
            assert X[k].shape == (len(f0), K)
        res["npz_md5"] = md5(NPZ)
        if GJSON.exists():
            info = json.loads(GJSON.read_text())
            say(f"입력 {GJSON.relative_to(ROOT)}: md5 {md5(GJSON)}")
            res["gpu_json_md5"] = md5(GJSON)
        else:
            say(f"주의: {GJSON} 없음 (R5·학습 기록 생략)")

    # ---- 4분기 블렌드 (s2_p0_ref.py 그대로) + G2용 _lsm 게이트
    R = {}
    t = time.time()
    for name, Xa in X.items():
        pr = Xa.argmax(1)
        T = best_t(Xa, yf)
        LX = lsm(Xa, T)
        sk = {}
        for w in W_GRID:
            bl = base.copy()
            bl[f0] = (1 - w) * base[f0] + w * LX
            sk[w] = sinkhorn_balance(b.gate(bl)).argmax(1)[f0]
        wpick = []
        wrow = np.zeros(len(f0))
        for g in G:
            sc = [bas(yf[~g], sk[w][~g]) for w in W_GRID]
            wg = W_GRID[int(np.argmax(sc))]
            wpick.append(wg)
            wrow[g] = wg
        bl = base.copy()
        bl[f0] = (1 - wrow[:, None]) * base[f0] + wrow[:, None] * LX
        skn = sinkhorn_balance(b.gate(bl)).argmax(1)[f0]
        fix = int(((sk_v11[f0] != yf) & (skn == yf)).sum())
        brk = int(((sk_v11[f0] == yf) & (skn != yf)).sum())
        # G2 근사용: _lsm Blend에 같은 wrow, X 온도는 _lsm으로 fold 0에서
        Th = best_t(Xa, yf, lsm_fn=_lsm)
        blh = base_h.copy()
        blh[f0] = (1 - wrow[:, None]) * base_h[f0] + wrow[:, None] * _lsm(Xa, Th)
        GS[name] = bh.gate(blh)
        R[name] = dict(ba=bas(yf, pr), T=T, T_lsm2=Th, wpick=wpick, d=bas(yf, skn) - v11f0, sk_n=bas(yf, skn), fix=fix, brk=brk,
                       fixed={str(w): bas(yf, sk[w]) - v11f0 for w in W_GRID}, skn=skn, pr=pr,
                       dis_v9=float(np.mean(pr != v9[f0].argmax(1))), dis_ng=float(np.mean(pr != D["ng"][f0].argmax(1))),
                       dis_deb=float(np.mean(pr != deb[f0].argmax(1))), right_in_wrong=int((pr[wrong] == yf[wrong]).sum()),
                       both_v9=float(np.mean((pr != yf) & (v9[f0].argmax(1) != yf))), both_sk=float(np.mean((pr != yf) & wrong)))
    say(f"4분기 nested {len(X)}군 {time.time() - t:.0f}초")

    # bootstrap (fold 0 30프롬프트 단위, paired, nested SK vs V11 SK)
    pf = pid[f0]
    up = np.unique(pf)
    rows_of = [np.where(pf == p)[0] for p in up]
    rng = np.random.default_rng(0)
    picks = [np.concatenate([rows_of[i] for i in rng.integers(0, len(up), len(up))]) for _ in range(N_BOOT)]

    def fast_ba(yy, pp):
        tot = np.bincount(yy, minlength=K)
        hit = np.bincount(yy[pp == yy], minlength=K)
        m = tot > 0
        return float((hit[m] / tot[m]).mean())

    def boot(name):
        pa_, pb_ = R[name]["skn"], sk_v11[f0]
        return np.array([fast_ba(yf[r], pa_[r]) - fast_ba(yf[r], pb_[r]) for r in picks])
    BOOT = {k: boot(k) for k in X}

    def line(name):
        r = R[name]
        bt = BOOT[name]
        return (f"[{name}] 단독 BA {r['ba']:.4f} | 불일치 vs v9 {r['dis_v9']:.4f} / ng {r['dis_ng']:.4f} / deb {r['dis_deb']:.4f} | "
                f"V11 SK 오답 {int(wrong.sum())} 중 단독 정답 {r['right_in_wrong']} | 둘 다 틀림 vs v9 {r['both_v9']:.4f} vs V11 SK {r['both_sk']:.4f} | "
                f"T {r['T']} | nested w {r['wpick']} -> Δ {r['d']:+.4f} ({r['d']:+.6f}) (bootstrap P(Δ > 0) {(bt > 0).mean():.3f}) | "
                f"고침 {r['fix']} / 망침 {r['brk']}\n    SK fold 0 고정 w Δ: " + ", ".join(f"{w} {v:+.4f}" for w, v in r["fixed"].items()))

    say("== 참고 분기 (설계 6.4 표, 같은 코드로 다시 계산; 판정에 안 씀) ==")
    for name in REF:
        say(line(name))
    # ---- R2, R3
    r2v = R["v9_copy"]
    r2 = r2v["wpick"] == [0.0] * 5 and r2v["d"] == 0.0 and r2v["fix"] == 0 and r2v["brk"] == 0 and np.array_equal(GS["v9_copy"], GS["V11"])
    say(f"R2 X = v9 4B 사본: nested w {r2v['wpick']} (모두 0), Δ {r2v['d']!r} (정확히 0), 고침 {r2v['fix']} / 망침 {r2v['brk']} (0 / 0), "
        f"G2용 게이트 점수 = V11 정확히 {np.array_equal(GS['v9_copy'], GS['V11'])} -> {'맞음' if r2 else '틀림'}")
    r3v = R["v4_4B"]
    r3 = (round(r3v["ba"], 4) == R3_REF["ba"] and r3v["wpick"] == R3_REF["w"] and round(r3v["d"], 4) == R3_REF["d"]
          and r3v["fix"] == R3_REF["fix"] and r3v["brk"] == R3_REF["brk"])
    say(f"R3 X = v4 4B: 단독 {r3v['ba']:.4f}, nested w {r3v['wpick']}, Δ {r3v['d']:+.4f}, 고침 {r3v['fix']} / 망침 {r3v['brk']} "
        f"(기대 {R3_REF['ba']}, {R3_REF['w']}, {R3_REF['d']:+.4f}, {R3_REF['fix']} / {R3_REF['brk']}) -> {'맞음' if r3 else '틀림'}")
    res["R2"], res["R3"] = bool(r2), bool(r3)
    if not (r2 and r3):
        stop("R2·R3 어긋남 (설계 6.1: 멈춤)")

    # ---- R5 (T1~T8)
    r5 = None
    if not args.selftest and info:
        ch = info.get("checks", {})
        items = {}
        for k in ("T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"):
            v = ch.get(k)
            if v is None:
                items[k] = False
            elif "ok" in v:
                items[k] = bool(v["ok"])
            else:  # 단계별 하위 기록 (T4·T6)
                items[k] = bool(v) and all(bool(x.get("ok")) for x in v.values() if isinstance(x, dict))
        items["T4_stage2_fold0"] = all(f"stage2-fold0-s{s}" in ch.get("T4", {}) for s in SEEDS) and "stage1" in ch.get("T4", {})
        r5 = all(items.values())
        say(f"R5 설계 4.2 T1~T8 (h46_gpu.json checks): {items} -> {'맞음' if r5 else '틀림'}")
        for k in ("T2", "T3", "T5", "T7", "T8"):
            say(f"  {k}: {ch.get(k)}")
        res["R5"] = dict(ok=bool(r5), items=items)
        if not r5:
            say("R5 틀림: 설계 6.1에 따라 멈춤 대상 (아래 숫자는 참고). S3가 S2에 알림.")

    if not args.selftest:
        say("== Llama L24 (군) fold 0 값 ==")
        for name in GROUPS + ["S1"]:
            say(line(name))

    # ---- G2 경로 fold 0 근사 (H20 B4 정의)
    say(f"== G2 경로 fold 0 근사 (P 시나리오 7개, R {args.R}, 거리 {CLUSTER_DISTANCE}) ==")
    _, y_o, train = load_oof()
    assert (y_o == y).all() and (train.id.values == D["ids"]).all()
    TEXT, PROMPT = train.text.values, train.prompt_id.values
    PROMPTS = np.unique(PROMPT)
    P_ROWS = {p: np.where(PROMPT == p)[0] for p in PROMPTS}
    ALL = np.arange(N)
    SCEN = {}

    def sub_m(rng_, m):
        keep = []
        for p in PROMPTS:
            mm = m(rng_) if callable(m) else m
            r = P_ROWS[p]
            keep.append(rng_.choice(r, min(mm, len(r)), replace=False))
        return np.sort(np.concatenate(keep))

    for m in (12, 9, 6, 3):
        SCEN[f"m{m}"] = (lambda rng_, m=m: sub_m(rng_, m), False)
    SCEN["m18"] = (lambda rng_: ALL.copy(), True)
    SCEN["mvar"] = (lambda rng_: sub_m(rng_, lambda r: int(r.integers(2, 19))), False)

    def _imb(rng_):
        q = rng_.uniform(0.4, 1.0, K)
        return np.where(rng_.random(N) < q[y])[0]
    SCEN["imb"] = (_imb, False)
    g2arms = list(GS)
    recs = []
    t = time.time()
    for name in P7:
        Rr = 1 if SCEN[name][1] else args.R
        for sd in range(Rr):
            rows = SCEN[name][0](np.random.default_rng([zlib.crc32(name.encode()), sd]))
            cl = fast_clusters(TEXT[rows].tolist(), CLUSTER_DISTANCE)
            m0 = fold[rows] == 0
            yy = y[rows]
            rec = dict(scen=name, seed=sd, n=len(rows), n_f0=int(m0.sum()))
            for a in g2arms:
                pr = arm_lp(GS[a][rows], cl, G2).argmax(1)
                rec[f"f0_{a}"] = c_bas(yy[m0], pr[m0])
                rec[f"all_{a}"] = c_bas(yy, pr)
            recs.append(rec)
        say(f"  {name:5s} 끝 ({Rr}회) {time.time() - t:.0f}초")
    df = pd.DataFrame(recs)
    agg = df.groupby("scen", sort=False)
    B4 = {}
    for a in g2arms:
        if a == "V11":
            continue
        out = {}
        for col in ("f0", "all"):
            sm = {sc: float((agg.get_group(sc)[f"{col}_{a}"] - agg.get_group(sc)[f"{col}_V11"]).mean()) for sc in P7}
            out[col] = dict(scen_mean=sm, dbar=float(np.mean([sm[sc] for sc in P6])), p7=float(min(sm.values())))
        B4[a] = out
        say(f"  [{a}] fold 0 행: Δ̄_f0 (P 6개) {out['f0']['dbar']:+.4f} ({out['f0']['dbar']:+.6f}) | P7_f0 {out['f0']['p7']:+.4f} | 시나리오별 Δ "
            + ", ".join(f"{sc} {v:+.4f}" for sc, v in out["f0"]["scen_mean"].items()) + f" || 전체 행(참고) Δ̄ {out['all']['dbar']:+.4f}, P7 {out['all']['p7']:+.4f}")
    say("  참고 평균 BA (fold 0 행, 시나리오 평균): " + " | ".join(
        f"{sc}: V11 {agg.get_group(sc)['f0_V11'].mean():.4f}" + "".join(f", {a} {agg.get_group(sc)[f'f0_{a}'].mean():.4f}" for a in g2arms if a in GROUPS)
        for sc in P7))
    csv_out = P / ("p0_sim_runs_selftest.csv" if args.selftest else "p0_sim_runs.csv")
    df.to_csv(csv_out, index=False)
    say(f"  반복별 값: {csv_out.relative_to(ROOT)} ({len(df)}행)")
    g2_r2 = float(np.abs(df["f0_v9_copy"] - df["f0_V11"]).max()) == 0.0 and float(np.abs(df["all_v9_copy"] - df["all_V11"]).max()) == 0.0
    say(f"R2 (G2 근사) X = v9 4B 사본: 모든 표본 BA Δ 정확히 0 -> {'맞음' if g2_r2 else '틀림'}")
    res["R2_g2"] = bool(g2_r2)
    if not g2_r2:
        stop("R2 (G2 근사) 어긋남")
    res["ref"] = {k: {kk: vv for kk, vv in R[k].items() if kk not in ("skn", "pr")} for k in X}
    res["B4"] = B4

    # ---- 판정 입력 줄 (R4 앞)
    if not args.selftest:
        ba2 = float(np.mean([R[g]["ba"] for g in GROUPS]))
        d2 = float(np.mean([R[g]["d"] for g in GROUPS]))
        fx = int(sum(R[g]["fix"] for g in GROUPS))
        bk = int(sum(R[g]["brk"] for g in GROUPS))
        g2m = float(np.mean([B4[g]["f0"]["dbar"] for g in GROUPS]))
        p7m = float(np.mean([B4[g]["f0"]["p7"] for g in GROUPS]))
        bt2 = (BOOT[GROUPS[0]] + BOOT[GROUPS[1]]) / 2
        p1, p2, p3, p4 = ba2 >= P01_MIN, d2 > 0, fx > bk, g2m >= 0
        say("== 판정 입력 (설계 6.2, 실행 전 고정. 판정은 S2. 두 시드 = Stage 2 시드 42·1042) ==")
        say(f"  P0-1 입력: Llama 단독 fold 0 BA 시드 42 {R['L_42']['ba']:.4f} / 1042 {R['L_1042']['ba']:.4f} -> 두 시드 평균 {ba2:.4f} ({ba2:.6f}) "
            f"≥ {P01_MIN} (= v9 fold 0 {V9_F0} − 0.03) -> {tf(p1)}")
        say(f"  P0-2 입력: 4분기 nested SK fold 0 Δ(X − V11) 시드 42 {R['L_42']['d']:+.4f} / 1042 {R['L_1042']['d']:+.4f} -> 두 시드 평균 {d2:+.4f} "
            f"({d2:+.6f}) > 0 -> {tf(p2)} (참고 두 시드 평균 bootstrap P(Δ̄ > 0) {(bt2 > 0).mean():.3f}; nested w 시드 42 {R['L_42']['wpick']}, "
            f"1042 {R['L_1042']['wpick']})")
        say(f"  P0-3 입력: 고침 / 망침 시드 42 {R['L_42']['fix']} / {R['L_42']['brk']}, 1042 {R['L_1042']['fix']} / {R['L_1042']['brk']} -> "
            f"두 시드 합 고침 {fx} > 망침 {bk} -> {tf(p3)}")
        say(f"  P0-4 입력: G2 경로 fold 0 근사 Δ̄_f0 시드 42 {B4['L_42']['f0']['dbar']:+.4f} / 1042 {B4['L_1042']['f0']['dbar']:+.4f} -> 두 시드 평균 "
            f"{g2m:+.4f} ({g2m:+.6f}) ≥ 0 -> {tf(p4)} (참고 P7_f0 두 시드 평균 {p7m:+.4f})")
        allp = p1 and p2 and p3 and p4
        print(f"P0 입력 줄 [Llama L24]: P0-1 {tf(p1)} (단독 BA {ba2:.4f}) | P0-2 {tf(p2)} (SK Δ̄ {d2:+.4f}) | P0-3 {tf(p3)} (고침 {fx} / 망침 {bk}) | "
              f"P0-4 {tf(p4)} (Δ̄_f0 {g2m:+.4f}) | 넷 다 참: {tf(allp)} | R1 {'맞음' if r1 else '틀림'} R2 {'맞음' if r2 else '틀림'} "
              f"R3 {'맞음' if r3 else '틀림'} R5 {'맞음' if r5 else ('없음' if r5 is None else '틀림')} (이 PC 참고값; 판정은 서버 값)", flush=True)
        res["P0"] = {"P0-1": bool(p1), "P0-2": bool(p2), "P0-3": bool(p3), "P0-4": bool(p4), "all": bool(allp),
                     "inputs": dict(ba_mean=ba2, d_mean=d2, fix=fx, brk=bk, g2_dbar_mean=g2m, p7_mean=p7m, boot_p=float((bt2 > 0).mean()))}
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    say(f"저장 {OUT_JSON.relative_to(ROOT)} (판정 입력까지)")

    # ---- 보고: 오답 겹침·Spearman·쌍
    if not args.selftest:
        say("== 오답 겹침 (보고, fold 0 540행) ==")
        tops = {"v9 4B": v9[f0].argmax(1), "n-gram": D["ng"][f0].argmax(1), "DeBERTa H4": deb[f0].argmax(1)}
        for k, nm in (("v4_4B", "v4 4B"), ("q8B_v12H6", "8B"), ("gemma_v14H6", "Gemma")):
            if k in REF:
                tops[nm] = REF[k].argmax(1)
        OV = {}
        for g in GROUPS + ["S1"]:
            pr = R[g]["pr"]
            dis = {nm: float(np.mean(pr != tp)) for nm, tp in tops.items()}
            OV[g] = dict(dis=dis, right_in_wrong=R[g]["right_in_wrong"], both_v9=R[g]["both_v9"], both_sk=R[g]["both_sk"])
            say(f"  [{g}] 1순위 불일치율 " + ", ".join(f"vs {nm} {v:.4f}" for nm, v in dis.items())
                + f" | V11 SK 오답 {int(wrong.sum())} 중 단독 정답 {R[g]['right_in_wrong']} | 둘 다 틀림: X·v9 4B {R[g]['both_v9']:.4f}, "
                  f"X 오답 ∩ V11 SK 오답 {R[g]['both_sk']:.4f}")
        say(f"  시드 42 vs 1042 1순위 불일치율 {float(np.mean(R['L_42']['pr'] != R['L_1042']['pr'])):.4f} | S1 vs 시드 42 "
            f"{float(np.mean(R['S1']['pr'] != R['L_42']['pr'])):.4f}")
        ii = np.arange(len(f0))
        SP = {}
        for g in GROUPS:
            LX = lsm(X[g], R[g]["T"])
            SP[g] = {nm: float(spearmanr(LX[ii, yf], L[ii, yf]).correlation) for nm, L in
                     (("v9 4B", b.L["lora"][f0]), ("DeBERTa H4", b.L["deb"][f0]), ("n-gram", b.L["ng"][f0]))}
            say(f"  [{g}] 정답 클래스 log 확률 Spearman (X 온도 {R[g]['T']}, fold 0에서 고름; 나머지 V11 온도 {b.T}): "
                + ", ".join(f"vs {nm} {v:.4f}" for nm, v in SP[g].items()))
        say("  목표 4쌍 fold 0 단독: 쌍 안 정확도 / 쌍 AUC (log p(A) − log p(B), 정답 A·B 행만; 각 분기 온도는 fold 0 best_t, v9·DeBERTa·n-gram은 V11 온도)")
        LPS = {g: lsm(X[g], R[g]["T"]) for g in GROUPS}
        for k, nm in (("v4_4B", "v4 4B"), ("q8B_v12H6", "8B"), ("gemma_v14H6", "Gemma")):
            if k in REF:
                LPS[nm] = lsm(REF[k], R[k]["T"])
        LPS.update({"v9 4B": b.L["lora"][f0], "DeBERTa H4": b.L["deb"][f0], "n-gram": b.L["ng"][f0]})
        PR = {}
        for a_, b_ in PAIRS4:
            st = {nm: pair_stats(L, yf, a_, b_) for nm, L in LPS.items()}
            PR[f"{a_}|{b_}"] = {nm: dict(acc=v[0], auc=v[1], n=v[2]) for nm, v in st.items()}
            say(f"    {a_} · {b_} ({st['v9 4B'][2]}행): " + ", ".join(f"{nm} {v[0]:.3f}/{v[1]:.3f}" for nm, v in st.items()))
        res.update(overlap=OV, spearman=SP, pairs=PR)

    # ---- 학습 기록 (h46_gpu.json)
    if not args.selftest and info:
        say("== 학습 기록 (이 PC RTX 3060, h46_gpu.json) ==")
        pj = info.get("probe")
        if pj:
            say(f"  탐침: GPU {pj.get('gpu')} | 메모리 상한 {pj.get('mem_cap_gib')}GiB | 고른 설정 {pj['chosen']} ({pj['reason']}) | Stage 1 {pj.get('n_steps')}스텝 "
                f"예상 {pj.get('est_stage1_h', float('nan')):.2f}시간 | 탐침 {pj['minutes']:.1f}분 | 가짜 값 {pj.get('fake')}")
            say("  | 후보 | 마이크로 배치 × 누적 | checkpointing | OOM | 최대 메모리(GiB, 가장 긴 배치 3번) | 가장 긴 배치 토큰 | 최대 메모리(GiB, 갱신 20번 뒤) | s/스텝 |")
            for c in pj["candidates"]:
                f2 = lambda v, d=3: "—" if v is None else f"{v:.{d}f}"  # noqa: E731
                say(f"  | {c['name']}{' (고름)' if c['name'] == pj['chosen'] else ''} | {c['batch_size']} × {c['grad_accum']} | {'켬' if c['grad_ckpt'] else '끔'} | "
                    f"{c['oom']} | {f2(c['peak_gib'], 2)} | {c['longest_tokens']} | {f2(c['peak_all_gib'], 2)} | {f2(c['s_per_step'])} |")
        curve = info.get("stage1_curve", [])
        say(f"  Stage 1 곡선 (fold 0 540행, 기록만): {len(curve)}점")
        for q in curve:
            say(f"    스텝 {q['step']}/{q['n_steps']} ({q['step'] / q['n_steps']:.0%}): 검증 손실 {q['val_loss']:.4f}, BA {q['val_ba']:.4f}, 시작부터 {q['minutes']:.1f}분")
        run = info.get("run", {})
        for k in ["stage1"] + [f"stage2-fold0-s{s}" for s in SEEDS]:
            v = run.get(k)
            if v:
                say(f"  {k}: {v['step']}/{v['n_steps']}스텝 (warmup {v['warmup']}), 행 {v['rows']:,}, 건너뜀 {v['skipped']}/{v['n_micro']}, 끝 {v['done']}, "
                    f"{v['minutes']}분 (그중 검증 {v['eval_minutes']}분), 이어 한 시작 스텝 {v['resumed_from']}, {v['s_per_step']}초/스텝(검증 뺌), "
                    f"배치 {v['batch_size']} × {v['grad_accum']}, checkpointing {v['grad_ckpt']}, GPU 최대 {v['gpu_peak_gib']}GiB, "
                    f"첫 grad norm {v['first_grad_norm']}, 배치 해시 {v['batch_hash']}")
        say(f"  예측(분): {run.get('predict')} | BA: {run.get('ba')} | 실행 전체 {info.get('total_min')}분 | 최대 RSS {info.get('peak_rss_gb')}GB | 버전 {info.get('versions')}")
        st2 = [run[f"stage2-fold0-s{s}"] for s in SEEDS if f"stage2-fold0-s{s}" in run]
        if pj and pj.get("chosen") and st2:
            rate2 = float(np.mean([v["s_per_step"] for v in st2]))
            bs, ac = pj["batch_size"], pj["grad_accum"]
            stp = lambda n: 2 * math.ceil(math.ceil(n / bs) / ac)  # noqa: E731
            n_tr = [int((fold != k).sum()) for k in range(5)]
            main_steps = sum(stp(n) for n in n_tr[1:]) + stp(N)
            h46s_steps = sum(stp(n) for n in n_tr[1:])
            pred = run.get("predict", {})
            pmin = float(np.mean([pred[f"stage2-fold0-s{s}"] for s in SEEDS if f"stage2-fold0-s{s}" in pred]))
            h = (main_steps + h46s_steps) * rate2 / 3600 + (8 * pmin + 2 * 0.1) / 60 + 2 * 3 / 60
            say(f"== 본 단계 예상 GPU 시간 (추정, 설계 6.3 다시 셈): Stage 2 실측 {rate2:.3f}초/스텝(두 시드 평균) × (시드 42 fold 1~4 + 전체 {main_steps:,} + "
                f"시드 1042 fold 1~4 {h46s_steps:,} = {main_steps + h46s_steps:,}스텝) + 예측 fold당 {pmin:.2f}분 × 8 + 읽기 약 6분 = 약 {h:.2f}시간 "
                f"(설계 추정 2.8시간)")
            res["time_main_est_h"] = h

    # ---- R4 (마지막: 판정 입력 줄은 이미 출력됨)
    sk_v, m2_v = bas(y, sk_v11), bas(y, G_v11.argmax(1))
    r4a = abs(sk_v - R4_REF["SK"]) <= R4_TOL and abs(m2_v - R4_REF["M2"]) <= R4_TOL
    say(f"R4 V11 전체 2,699행: SK {sk_v:.4f} (기대 0.6446) | M2 게이트 뒤 {m2_v:.4f} (기대 0.6420) | ±{R4_TOL} -> {'맞음' if r4a else '틀림'}")
    h3 = pd.read_csv(H3_CSV)[["scen", "seed", "ba_BASE"]].rename(columns={"ba_BASE": "h3_BASE"})
    m3 = df[["scen", "seed", "all_V11"]].merge(h3, on=["scen", "seed"], how="left")
    miss3 = int(m3.h3_BASE.isna().sum())
    d3 = float((m3.all_V11 - m3.h3_BASE).abs().max())
    r4b = miss3 == 0 and d3 <= 1e-9 and (args.R != 20 or len(m3) == 121)
    say(f"R4 G2 근사 V11 전체 행 BA vs {H3_CSV.relative_to(ROOT)} ba_BASE: (scen, seed) {len(m3)}개 (기대 121) | 최대 절대 차이 {d3:.3g} | "
        f"없는 표본 {miss3}개 (기준 ≤ 1e-9) -> {'맞음' if r4b else '틀림'}")
    res["R4"] = dict(ok=bool(r4a and r4b), sk=sk_v, m2=m2_v, sk_m2_ok=bool(r4a), g2_ok=bool(r4b), g2_maxdiff=d3)
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    say(f"저장 {OUT_JSON.relative_to(ROOT)}")
    if args.selftest:
        say("### H46 P0 selftest 끝" + ("" if r4a and r4b else " (R4 틀림: 이 PC BLAS 차이일 수 있음, 서버 값으로 판단)"))
        return
    if not (r4a and r4b):
        stop("R4 어긋남 (판정 입력 줄은 위에 있음; 이 PC면 BLAS 차이일 수 있음, 서버 값으로 판단)")
    say("### H46 P0 평가 끝")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
