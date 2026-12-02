"""실험 14-H1 OOF 평가 (design.md 3.3, 4장, 5.1 P0, 5.2 OOF, 6장 표, 재현 점검 R1·R1b·R5·R6·R7·R9). CPU만, 분기 재학습 없음.

동결 문체 임베딩(StyleDistance, embed.py → out/v14/H1/se_emb.npz) 768차원을 행마다 L2 정규화 → fold 밖 train 행(가중치 12) +
풀 표본 36,000행(가중치 1)으로 StandardScaler → 18라벨 LR(C 1.0) → 온도 T_M → M = lsm(LR OOF log 확률, T_M).
MIX = 0.9 · BLEND(v11 0.6/0.2/0.2) + 0.1 · M → v11 회사 게이트(특화 LR 입력에 M 없음).
군: BASE(v11), SES(판정군, 임베딩 train + 풀), SER(SES를 길이 잔차로: fold 학습 행으로 OLS x ~ 1 + logwc + lognc),
SET(임베딩 train만, 가중치 1), STYP(문체 27개 train + 풀, 같은 가중치), STY(문체 27개 train만, = v12-H12 STY, R9).
analysis_v12/H12_rep_tail/h12_eval.py를 복사해 입력·군만 바꿨습니다(import하지 않음). 블렌드·게이트·Sinkhorn은
analysis_v12/H1_blend_w/h1lib.py를 import, 문체는 analysis_v12/H7_trio_stylo/h7lib.py를 import(h1se_lib 경유).
BOOT 생성 순서는 h12_eval.py와 같고, PAIRS·pair_stats는 analysis_v12/pair_table/pair_v10_v11.py에서 옮겨 썼습니다.
P0 쌍 AUC는 설계 5.1대로 18라벨 M에서 M[:, A] − M[:, B]로 줄 세운 AUC입니다(h12의 쌍별 이진 LR이 아님).

사용: .venv/bin/python -I -W ignore analysis_v14/H1_style_emb/h1se_eval.py [--nboot 1000]
      --quick: 점검용(bootstrap 100회, 출력 out/v14/H1/quick/). bootstrap 구간·P만 참고용이고 나머지는 본 실행과 같음.
      --selftest: 임베딩 자리에 가짜 입력(난수 768열, seed 0, train·풀 모두)을 넣고 w = 0으로 모든 군 = BASE를 만들어
                  모든 Δ가 정확히 0인지 확인(design 5.3 끝, 출력 out/v14/H1/selftest/). se_emb.npz 없이 돕니다.
"""
import argparse
import hashlib
import math
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "analysis_v12/H1_blend_w"))
sys.path.insert(0, str(HERE.parents[1] / "analysis_v12/H7_trio_stylo"))
sys.path.insert(0, str(HERE))
from h1lib import DEB_PATHS, LABELS, ROOT, W_BASE, Blend, bas, best_t, fmt, load_base, load_deb, lsm, sinkhorn_balance  # noqa: E402
from h1se_lib import C_FIX, DIM, MAX_ITER, W_FIX, W_TRAIN, l2n, load_se, lr_oof, stylo27, to_M  # noqa: E402
from h7lib import notebook_stylo_raw  # noqa: E402

DONE, FAIL = "### H1 평가 끝", "### H1 평가 실패"
T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--nboot", type=int, default=None)
ap.add_argument("--quick", action="store_true")
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--se", default=str(ROOT / "out/v14/H1/se_emb.npz"))
ap.add_argument("--outdir", default=None)
args = ap.parse_args()
QUICK, SELF = args.quick, args.selftest
NBOOT = args.nboot if args.nboot is not None else (100 if (QUICK or SELF) else 1000)
OUTD = Path(args.outdir) if args.outdir else ROOT / ("out/v14/H1/selftest" if SELF else "out/v14/H1/quick" if QUICK else "out/v14/H1")
POOL_PQ = ROOT / "out/v14/H1/pool_sample.parquet"
STYLO_CACHE = ROOT / "out/v14/H1/pool_stylo27.npz"
W_RUN = 0.0 if SELF else W_FIX          # 판정 w (selftest만 0)
TOL = 0.0005
K = len(LABELS)
W_TABLE = (0.05, 0.1, 0.2, 0.3)
C_TABLE = (0.01, 0.1, 1.0)
L2I = {l: i for i, l in enumerate(LABELS)}
# pair_v10_v11.py에서 옮김 (docs/08 8쌍)
PAIRS = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
         ("claude-fable-5", "glm-5.3"), ("gpt-5.6-luna", "gpt-5.6-sol"), ("gemini-3.6-flash", "gemini-3.7-flash"),
         ("gpt-5.6-sol", "gpt-5.6-terra"), ("gpt-5.5", "kimi-k3")]
# 설계 5.1 목표 4쌍
TARGET = [("claude-fable-5", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3"), ("glm-5.3", "glm-5.3-flash"),
          ("gemini-3.7-flash", "gemini-3.8-flash")]
STY_REF = 0.2997   # R9: v12-H12 STY M 단독 BA, T 1
WORD_RE = re.compile(r"[A-Za-z’']+")   # analysis_intra_org/features.py, h12feat.py와 같음


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def pmark(a, b):
    return "*" if (a, b) in TARGET else ""


def lens(texts):
    return (np.array([math.log(max(1, len(WORD_RE.findall(t)))) for t in texts]),
            np.array([math.log(max(1, len(t))) for t in texts]))


def load_train_text(ids, y, pid):
    """data/train.csv(없으면 data/name-that-llm/train.csv)를 OOF ids 순서로 (h7lib.load_train_text와 같음, 옮겨 씀)."""
    csv = next(p for p in (ROOT / "data/train.csv", ROOT / "data/name-that-llm/train.csv") if p.exists())
    train = pd.read_csv(csv).set_index("id").loc[ids].reset_index()
    assert (train.model.map(LABELS.index).values == y).all() and (train.prompt_id.values == pid).all()
    return train, csv


def pool_stylo(texts):
    """풀 표본 문체 27개 (h7lib, 계산이 몇 분 걸려 out/v14/H1/pool_stylo27.npz에 텍스트 sha1과 함께 저장·재사용)."""
    h = hashlib.sha1()
    for t in texts:
        h.update(hashlib.sha1(t.encode("utf-8")).digest())
    key = h.hexdigest()
    if STYLO_CACHE.exists():
        z = np.load(STYLO_CACHE)
        if str(z["sha"]) == key:
            return z["S"], f"저장된 {STYLO_CACHE.relative_to(ROOT)} 재사용 (텍스트 sha1 같음)"
    S, _ = stylo27(texts)
    STYLO_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(STYLO_CACHE, S=S, sha=np.array(key))
    return S, f"새로 계산해 {STYLO_CACHE.relative_to(ROOT)}에 저장"


def main():
    D = load_base()
    y, pid, folds, fold = D["y"], D["pid"], D["folds"], D["fold"]
    N = len(y)
    ids = np.asarray(D["ids"]).astype(str)
    ba = lambda pred, idx=slice(None): bas(y[idx], pred[idx])  # noqa: E731
    per_fold = lambda pred: [ba(pred, b) for _, b in folds]  # noqa: E731
    pf_str = lambda v: " / ".join(f"{x:.4f}" for x in v)  # noqa: E731

    # BOOT: h12_eval.py와 같은 생성 순서 (프롬프트 150개 복원 추출, rng seed 0, 1,000회)
    prompts = np.unique(pid)
    rows_of = {p: np.where(pid == p)[0] for p in prompts}
    rng = np.random.default_rng(0)
    BOOT = [np.concatenate([rows_of[p] for p in rng.choice(prompts, len(prompts))]) for _ in range(1000)][:NBOOT]

    def paired_num(pred_b, pred_a):
        d = np.array([bas(y[i], pred_b[i]) - bas(y[i], pred_a[i]) for i in BOOT])
        return ba(pred_b) - ba(pred_a), np.percentile(d, 2.5), np.percentile(d, 97.5), float(np.mean(d > 0))

    def ci(pred):
        d = np.array([bas(y[i], pred[i]) for i in BOOT])
        return f"{ba(pred):.4f} [{np.percentile(d, 2.5):.4f}, {np.percentile(d, 97.5):.4f}]"

    tag = " — SELFTEST (가짜 임베딩, w = 0)" if SELF else (" — QUICK 점검 (bootstrap 구간·P는 참고용)" if QUICK else "")
    log(f"== 0. 입력 {el()}{tag}")
    DEB = {"H4": load_deb(DEB_PATHS["H4"], D), "C0": load_deb(DEB_PATHS["C0"], D), "v10": D["deb_v10"]}
    log(f"  H4: {DEB_PATHS['H4']} | C0: {DEB_PATHS['C0']} | v10: analysis_v10/oof_v10.npz deb_logits")
    log(f"  n-gram·LoRA: analysis_v10/oof_v10.npz | fold: analysis_v4/oof_v4.npz | 지문 {N}개, 프롬프트 {len(prompts)}개 | "
        f"bootstrap {len(BOOT)}회 (seed 0){'' if len(BOOT) == 1000 else ' — 점검용'}")
    import sklearn
    log(f"  scikit-learn {sklearn.__version__} | LR: (L2 정규화 →) (잔차 →) StandardScaler → LogisticRegression(C {C_FIX}, "
        f"max_iter {MAX_ITER}, lbfgs 다항), 학습 = fold 밖 train(가중치 {W_TRAIN:g}) + 풀 전부(가중치 1) | 판정 w {W_RUN} | "
        f"블렌드 {fmt(W_BASE)} | 출력 {OUTD}")

    # ------------------------------------------------------------ 1. 임베딩, R7, 풀, 문체
    log(f"\n== 1. 문체 임베딩과 재현 점검 R7, 풀 표본, 문체 27개 {el()}")
    train, csv = load_train_text(ids, y, pid)
    texts = train.text.tolist()
    logwc, lognc = lens(texts)
    pool = pd.read_parquet(POOL_PQ)
    ptexts = pool.text.tolist()
    plogwc, plognc = lens(ptexts)
    log(f"  text: {csv.relative_to(ROOT)} | train log 단어 수 평균 {logwc.mean():.4f}, log 문자 수 평균 {lognc.mean():.4f} | "
        f"풀 {POOL_PQ.relative_to(ROOT)} {len(pool)}행, log 단어 수 평균 {plogwc.mean():.4f}, log 문자 수 평균 {plognc.mean():.4f}")
    if SELF:
        g = np.random.default_rng(0)
        X, Xp = g.normal(size=(N, DIM)), g.normal(size=(len(pool), DIM))
        yp = pool.y.values.astype(np.int64)
        ok7, SE = True, None
        log(f"  가짜 임베딩(난수 {DIM}열, seed 0, train {X.shape}·풀 {Xp.shape}) (selftest), R7 생략")
    else:
        SE = load_se(args.se, ids)
        X, Xp, yp = SE["X"], SE["Xp"], SE["yp"]
        fin = bool(np.isfinite(X).all() and np.isfinite(Xp).all() and np.isfinite(SE["Xt"]).all())
        nmin = min(float(np.linalg.norm(v, axis=1).min()) for v in (X, Xp, SE["Xt"]))
        pool_ok = bool((SE["pool_ids"] == pool.id.astype(str).values).all() and (yp == pool.y.values).all())
        ok7 = SE["same_set"] and SE["same_order"] and fin and nmin > 0 and X.shape == (N, DIM) and Xp.shape == (len(pool), DIM) and pool_ok
        log(f"  {args.se}: 메타 {SE['meta']}")
        log(f"  R7 se_emb train_ids ↔ oof_v10 ids: 같은 집합 {tf(SE['same_set'])}, 같은 순서 {tf(SE['same_order'])} | 모양 train "
            f"{X.shape}, 풀 {Xp.shape}, test {SE['Xt'].shape} | 모두 유한 {tf(fin)} | 행 노름 최소 {nmin:.4f} (> 0) | "
            f"풀 ids·라벨 = pool_sample.parquet {tf(pool_ok)} -> {'맞음' if ok7 else '틀림'}")
        log(f"  임베딩 행 노름 평균: train {np.linalg.norm(X, axis=1).mean():.4f}, 풀 {np.linalg.norm(Xp, axis=1).mean():.4f}")
    lab_n = np.bincount(yp, minlength=K)
    log(f"  풀 라벨별 행 수 최소 {lab_n.min()} 최대 {lab_n.max()}")
    S, SN = stylo27(texts)
    S_nb = notebook_stylo_raw()(texts)
    r8 = float(np.abs(S.astype(np.float64) - S_nb.astype(np.float64)).max())
    ok_s = S.shape == (N, 27) and r8 <= 1e-6
    log(f"  (참고) train 문체 27열(h7lib) vs v11 노트북 셀 16 stylo_raw 최대 절대 차이 {r8:.3g} (≤ 1e-6) -> {'맞음' if ok_s else '틀림'}")
    Sp, smsg = pool_stylo(ptexts)
    log(f"  풀 문체 27개 {Sp.shape}: {smsg} {el()}")
    if not (ok7 and ok_s):
        log(f"{FAIL}: 재현 점검 R7(또는 문체 일치) 어긋남 (R7 {tf(ok7)}, 문체 {tf(ok_s)})")
        sys.exit(2)
    S, Sp = S.astype(np.float64), Sp.astype(np.float64)
    Xn, Xpn = l2n(X), l2n(Xp)
    LZ, LZp = np.column_stack([logwc, lognc]), np.column_stack([plogwc, plognc])

    # ------------------------------------------------------------ 2. BASE와 R1·R1b
    log(f"\n== 2. BASE와 재현 점검 R1·R1b (허용 ±{TOL}) {el()}")
    BL = {dn: Blend(D["ng"], D["lora"], DEB[dn], y, folds) for dn in ("H4", "C0", "v10")}
    ok1 = True

    def chk(lab, v, ref):
        nonlocal ok1
        ok = abs(v - ref) <= TOL + 1e-12
        ok1 &= ok
        log(f"  {lab}: {v:.4f} (기대 {ref:.4f}) {'맞음' if ok else '틀림'}")

    def arm(bl, mix):
        g = bl.gate(mix)
        return dict(LP=g, M1=mix.argmax(1), M2=g.argmax(1), SK=sinkhorn_balance(g).argmax(1))

    PR = {(dn, "BASE"): arm(BL[dn], BL[dn].blend(W_BASE)) for dn in BL}
    for rid, dn, refs in (("R1", "H4", (0.6342, 0.6420, 0.6446)), ("R1b", "v10", (0.6320, 0.6383, 0.6390))):
        for lab, key, ref in zip(("M1 블렌드", "게이트 뒤(M2)", "게이트 + Sinkhorn(SK)"), ("M1", "M2", "SK"), refs):
            chk(f"{rid} {dn} BASE {lab}", ba(PR[(dn, 'BASE')][key]), ref)
    log(f"  참고 C0 BASE: M1 {ba(PR[('C0', 'BASE')]['M1']):.4f}, M2 {ba(PR[('C0', 'BASE')]['M2']):.4f}, SK {ba(PR[('C0', 'BASE')]['SK']):.4f}")
    for dn in BL:
        log(f"  온도 {dn}: {BL[dn].T}")
    if not ok1:
        log(f"{FAIL}: 재현 점검 R1·R1b 어긋남")
        sys.exit(2)

    # ------------------------------------------------------------ 3. 18라벨 LR 분기 M
    log(f"\n== 3. 18라벨 LR 분기 M (fold 밖 학습 → fold 행 predict_log_proba, 온도 T_M = best_t, M = lsm(·, T_M)) {el()}")
    INPUTS = {"SES": (dict(X=Xn, Xp=Xpn), f"문체 임베딩 {DIM} (L2), train(가중치 {W_TRAIN:g}) + 풀"),
              "SER": (dict(X=Xn, Xp=Xpn, resid_z=LZ, resid_zp=LZp), f"SES의 길이 잔차(학습 행 OLS x ~ 1 + logwc + lognc)"),
              "SET": (dict(X=Xn, w_train=1.0), f"문체 임베딩 {DIM} (L2), train만(가중치 1)"),
              "STYP": (dict(X=S, Xp=Sp), f"문체 27개, train(가중치 {W_TRAIN:g}) + 풀"),
              "STY": (dict(X=S, w_train=1.0), "문체 27개, train만(가중치 1, = v12-H12 STY)")}
    LR, MM, TT, leaks = {}, {}, {}, []
    for an, (kw, desc) in INPUTS.items():
        t1 = time.time()
        LR[an] = lr_oof(y=y, folds=folds, pid=pid, C=C_FIX, yp=yp if "Xp" in kw else None, **kw)
        MM[an], TT[an] = to_M(LR[an]["lp"], y, best_t, lsm)
        leaks += [(f"M {an}", k_, n_) for k_, n_ in enumerate(LR[an]["leak"])]
        nll0 = -LR[an]["lp"][np.arange(N), y].mean()
        nll = -MM[an][np.arange(N), y].mean()
        log(f"  [{an}] 입력 {desc} | 학습 행 fold별 {LR[an]['n_fit']} | lbfgs 반복 fold별 {LR[an]['n_iter']} (상한 {MAX_ITER}) | "
            f"{time.time() - t1:.0f}초")
        log(f"        T_M {TT[an]} | OOF NLL 온도 전 {nll0:.4f}, 뒤 {nll:.4f} (균등 {np.log(K):.4f}) | M 단독 argmax BA "
            f"{ba(MM[an].argmax(1)):.4f} | fold별 {pf_str(per_fold(MM[an].argmax(1)))} {el()}")
    REF = {}
    for nm, path, key in (("RTS", "out/v12/H12/rt_oof.npz", "M_RTS"), ("LMS", "out/v12/H8/lm_oof.npz", "M_LMS")):
        z = np.load(ROOT / path, allow_pickle=True)
        assert (np.asarray(z["ids"]).astype(str) == ids).all() and (z["y"] == y).all()
        REF[nm] = z[key]
        log(f"  참고 바깥 분기 {nm}: {path} {key} (읽기만) | M 단독 BA {ba(REF[nm].argmax(1)):.4f}")
    ok9 = abs(ba(MM["STY"].argmax(1)) - STY_REF) <= TOL + 1e-12 and TT["STY"] == 1
    log(f"  R9 STY(train만) M 단독 BA {ba(MM['STY'].argmax(1)):.4f} (기대 {STY_REF}, ±{TOL}), T_M {TT['STY']} (기대 1) -> "
        f"{'맞음' if ok9 else '틀림'}")
    zs = np.load(ROOT / "out/v12/H12/rt_oof.npz", allow_pickle=True)
    log(f"  (참고) STY M − v12-H12 rt_oof.npz M_STY 최대 절대 차이 {float(np.abs(MM['STY'] - zs['M_STY']).max()):.3g}")

    # ------------------------------------------------------------ 4. R6
    log(f"\n== 4. 재현 점검 R6 (누수) {el()}")
    ok6 = all(n_ == 0 for *_, n_ in leaks)
    log(f"  Scaler·LR·잔차 OLS 학습 train 행과 예측 행의 prompt_id 교집합: 학습 {len(leaks)}번, 최대 {max(n_ for *_, n_ in leaks)}개 "
        f"(기준 0) -> {'맞음' if ok6 else '틀림'} (풀 행은 train과 정규화 텍스트가 같은 행 0개, prep_pool R8)")
    if not (ok6 and ok9):
        log(f"{FAIL}: 재현 점검 R6·R9 어긋남 (R6 {tf(ok6)}, R9 {tf(ok9)}) {[l for l in leaks if l[2]][:5]}")
        sys.exit(2)

    # ------------------------------------------------------------ 5. P0
    log(f"\n== 5. 사전 점검 P0 (설계 5.1, 블렌드보다 먼저) {el()}")
    log("  (a) 단독 성능: 18라벨 M 단독 OOF BA(argmax), T_M, OOF NLL (우연 수준 1/18 = 0.056)")
    for an in MM:
        log(f"    {an:5s} BA {ba(MM[an].argmax(1)):.4f} | T_M {TT[an]} | NLL {-MM[an][np.arange(N), y].mean():.4f}")
    for an in REF:
        log(f"    {an:5s} BA {ba(REF[an].argmax(1)):.4f} (참고, v12)")
    PA = {}
    AUC_ARMS = list(MM) + ["RTS"]
    MSRC = {**MM, "RTS": REF["RTS"]}
    log("  쌍 AUC (두 라벨 정답 행에서 M[:, A] − M[:, B]로 줄 세운 AUC, 라벨 A = 1; * = 목표 4쌍)")
    log("  | 쌍 | 짝 행 | " + " | ".join(AUC_ARMS) + " | SES − STYP |")
    log("  |---|---|" + "---|" * (len(AUC_ARMS) + 1))
    for a, b in PAIRS:
        ia, ib = L2I[a], L2I[b]
        m = np.isin(y, [ia, ib])
        for an in AUC_ARMS:
            PA[(an, a, b)] = float(roc_auc_score(y[m] == ia, MSRC[an][m, ia] - MSRC[an][m, ib]))
        log(f"  | {pmark(a, b)}{a} · {b} | {int(m.sum())} | " + " | ".join(f"{PA[(an, a, b)]:.4f}" for an in AUC_ARMS)
            + f" | {PA[('SES', a, b)] - PA[('STYP', a, b)]:+.4f} |")
    tavg = {an: float(np.mean([PA[(an, a, b)] for a, b in TARGET])) for an in AUC_ARMS}
    log("  목표 4쌍 쌍 AUC 평균: " + ", ".join(f"{an} {tavg[an]:.4f}" for an in AUC_ARMS))

    # (b) 오차 겹침
    BLH = BL["H4"]
    v11sk = PR[("H4", "BASE")]["SK"]
    v11m1 = PR[("H4", "BASE")]["M1"]
    blp = log_softmax(BLH.blend(W_BASE), axis=1)
    BR = {"NG": BLH.L["ng"], "LoRA": BLH.L["lora"], "DEB": BLH.L["deb"], **{an: MM[an] for an in ("SES", "SER", "SET", "STYP")},
          "RTS": REF["RTS"], "LMS": REF["LMS"]}
    wrong = v11sk != y
    TROWS = np.isin(y, sorted({L2I[l] for p in TARGET for l in p}))
    OV = {}

    def overlap(rows):
        res = {}
        for bn, lp in BR.items():
            p = lp.argmax(1)
            ok_b = p == y
            w_, r_ = rows & wrong, rows & ~wrong
            Rb = float(ok_b[w_].mean()) if w_.any() else np.nan
            Rr = float(ok_b[r_].mean()) if r_.any() else np.nan
            res[bn] = dict(R=Rb, Rr=Rr, rho=Rb / Rr if Rr > 0 else np.nan, dsk=float((p[rows] != v11sk[rows]).mean()),
                           dm1=float((p[rows] != v11m1[rows]).mean()),
                           sp=float(spearmanr(lp[rows, y[rows]] if False else lp[np.where(rows)[0], y[rows]],
                                              blp[np.where(rows)[0], y[rows]]).statistic), acc=float(ok_b[rows].mean()))
        return res

    for nm, rows in (("전체 2,699행", np.ones(N, bool)), ("목표 4쌍 행 (정답이 목표 4쌍 라벨 5개 중 하나)", TROWS)):
        OV[nm] = overlap(rows)
        log(f"  (b) 오차 겹침 [{nm}: {int(rows.sum())}행, v11 SK 오답 {int((rows & wrong).sum())}행]: 구제율 R_b = P(b 맞음 | v11 SK 틀림), "
            "P(b 맞음 | v11 SK 맞음), 겹침 비 ρ_b = 둘의 비, 1순위 불일치율(vs v11 SK, vs v11 BLEND), Spearman(b log p(y), BLEND log p(y)), b 정확도")
        log("  | 분기 | R_b | P(맞음 | v11 맞음) | ρ_b | 불일치 vs SK | 불일치 vs BLEND | Spearman | 정확도 |")
        log("  |---|---|---|---|---|---|---|---|")
        for bn, r in OV[nm].items():
            log(f"  | {bn} | {r['R']:.4f} | {r['Rr']:.4f} | {r['rho']:.4f} | {r['dsk']:.4f} | {r['dm1']:.4f} | {r['sp']:+.4f} | {r['acc']:.4f} |")
    log("  목표 쌍별 ρ_b (두 라벨 중 하나가 정답인 행): ")
    for a, b in TARGET:
        rows = np.isin(y, [L2I[a], L2I[b]])
        o = overlap(rows)
        log(f"    {a} · {b} ({int(rows.sum())}행, v11 SK 오답 {int((rows & wrong).sum())}): " + ", ".join(
            f"{bn} {o[bn]['rho']:.3f}" for bn in o))

    # (c) 내용 분리 (참고)
    E = l2n(X)
    Cm = E @ E.T
    same_p, same_m = pid[:, None] == pid[None, :], y[:, None] == y[None, :]
    off = ~np.eye(N, dtype=bool)
    c1_, c2_, c3_ = Cm[same_p & ~same_m & off], Cm[~same_p & same_m & off], Cm[~same_p & ~same_m & off]
    log(f"  (c) 내용 분리 (참고, train L2 정규화 SES 임베딩 평균 코사인): 같은 프롬프트·다른 모델 {c1_.mean():.4f} ({c1_.size}쌍) / "
        f"같은 모델·다른 프롬프트 {c2_.mean():.4f} ({c2_.size}쌍) / 둘 다 다름 {c3_.mean():.4f} ({c3_.size}쌍) | "
        f"둘째 > 첫째 {tf(c2_.mean() > c1_.mean())}")
    del Cm, same_p, same_m, off

    p01 = ba(MM["SES"].argmax(1))
    p02 = tavg["SES"] >= tavg["STYP"]
    rho = {bn: OV["전체 2,699행"][bn]["rho"] for bn in BR}
    p03 = rho["SES"] > max(rho["NG"], rho["LoRA"], rho["DEB"])
    log(f"  P0 요약: P0-1 SES 단독 BA {p01:.4f} (≥ 0.200) {tf(p01 >= 0.200)} | P0-2 목표 4쌍 AUC 평균 SES {tavg['SES']:.4f} vs STYP "
        f"{tavg['STYP']:.4f} {tf(p02)} | P0-3 ρ_SES {rho['SES']:.4f} vs max(NG {rho['NG']:.4f}, LoRA {rho['LoRA']:.4f}, DEB {rho['DEB']:.4f}) "
        f"{tf(p03)}")

    # ------------------------------------------------------------ 6. 군별 BA
    log(f"\n== 6. 군별 OOF BA (MIX = (1 − w)·BLEND + w·M, w {W_RUN} → 회사 게이트; M1 = 게이트 전, M2 = 게이트 뒤, SK = 게이트 + Sinkhorn (주)) {el()}")
    MIX = lambda dn, M, w=W_RUN: (1 - w) * BL[dn].blend(W_BASE) + w * M  # noqa: E731
    for an in INPUTS:
        PR[("H4", an)] = arm(BL["H4"], MIX("H4", MM[an]))
    for dn in ("C0", "v10"):
        PR[(dn, "SES")] = arm(BL[dn], MIX(dn, MM["SES"]))
    ARMS = {"H4": ["BASE", *INPUTS], "C0": ["BASE", "SES"], "v10": ["BASE", "SES"]}
    log(f"  {'DeBERTa':8s} {'군':5s} {'M1':>7s} {'M2':>7s} {'SK':>7s} | M2 fold별 | SK fold별")
    for dn in ARMS:
        for an in ARMS[dn]:
            p = PR[(dn, an)]
            log(f"  {dn:8s} {an:5s} {ba(p['M1']):7.4f} {ba(p['M2']):7.4f} {ba(p['SK']):7.4f} | {pf_str(per_fold(p['M2']))} | "
                f"{pf_str(per_fold(p['SK']))}")
    log("  군별 95% 구간 (bootstrap):")
    for dn in ARMS:
        for an in ARMS[dn]:
            log(f"    {dn} {an}: M2 {ci(PR[(dn, an)]['M2'])} | SK {ci(PR[(dn, an)]['SK'])}")

    # ------------------------------------------------------------ 7. Δ
    log(f"\n== 7. 차이 Δ (같은 행에서 짝지은 BA 차이): 점 추정 [95% 구간] P(Δ>0) "
        f"(프롬프트 150개 paired bootstrap {len(BOOT)}회, seed 0) | fold별 Δ | Δ>0 fold 수 {el()}")
    NUM, FD = {}, {}
    DIFFS = [("H4", "SES", "BASE"), ("H4", "SER", "BASE"), ("H4", "SET", "BASE"), ("H4", "STYP", "BASE"), ("H4", "SES", "STYP"),
             ("H4", "STY", "BASE"), ("C0", "SES", "BASE"), ("v10", "SES", "BASE")]
    for dn, a, b in DIFFS:
        log(f"  [{dn}: {a} − {b}]")
        for key in ("SK", "M2"):
            pa, pb = PR[(dn, a)][key], PR[(dn, b)][key]
            v, lo, hi, p = NUM[(dn, a, b, key)] = paired_num(pa, pb)
            fd = FD[(dn, a, b, key)] = np.array(per_fold(pa)) - np.array(per_fold(pb))
            log(f"    {key}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f} | fold별 Δ "
                + " / ".join(f"{x:+.4f}" for x in fd) + f" | Δ>0 fold {int((fd > 0).sum())}/5")

    if SELF:
        log(f"\n== SELFTEST (w = 0): 모든 Δ가 정확히 0인지 {el()}")
        bad = [(k, NUM[k][0]) for k in NUM if NUM[k][0] != 0] + [(k, FD[k].tolist()) for k in FD if (FD[k] != 0).any()]
        same = all((PR[(dn, a)][m] == PR[(dn, "BASE")][m]).all() for dn in ARMS for a in ARMS[dn] for m in ("M1", "M2", "SK"))
        gmax = max(float(np.abs(PR[(dn, a)]["LP"] - PR[(dn, "BASE")]["LP"]).max()) for dn in ARMS for a in ARMS[dn])
        log(f"  Δ 점 추정 {len(NUM)}개·fold별 Δ {len(FD)}줄 중 0 아님 {len(bad)}개 {bad[:5]} | 예측이 BASE와 모두 같음 {tf(same)} | "
            f"게이트 뒤 log 확률 − BASE 최대 절대 차이 {gmax:.3g}")
        if bad or not same:
            log(f"{FAIL}: selftest 어긋남")
            sys.exit(2)
        log("  selftest 통과")

    # ------------------------------------------------------------ 8. 지문 단위 표 (H4)
    log(f"\n== 8. 바뀐 지문 (H4, BASE → 군) {el()}")
    for an in INPUTS:
        for key in ("M2", "SK"):
            pb, pa = PR[("H4", "BASE")][key], PR[("H4", an)][key]
            ch = pa != pb
            okb, oka = pb == y, pa == y
            log(f"  [{an} {key}] 바뀐 지문 {int(ch.sum())}개: 고침(BASE 오답 → 정답) {int((ch & ~okb & oka).sum())}, "
                f"망침(BASE 정답 → 오답) {int((ch & okb & ~oka).sum())}, 둘 다 오답 {int((ch & ~okb & ~oka).sum())}")

    # ------------------------------------------------------------ 9. 쌍 표 (pair_v10_v11.py pair_stats 옮김)
    def pair_stats(lp, p, a, b):
        ia, ib = L2I[a], L2I[b]
        ab, ba_ = int(((y == ia) & (p == ib)).sum()), int(((y == ib) & (p == ia)).sum())
        ra, rb = (p[y == ia] == ia).mean(), (p[y == ib] == ib).mean()
        m = np.isin(y, [ia, ib])
        auc = roc_auc_score(y[m] == ia, lp[m, ia] - lp[m, ib])
        return ab + ba_, ab, ba_, ra, rb, auc

    log(f"\n== 9. 8쌍 표 (H4, BASE → SER → SES): 상호 오답(A→B + B→A), A→B / B→A, recall A, recall B, "
        f"쌍 AUC(A·B 정답 행에서 log p(A) − log p(B)) {el()}")
    PS = {}
    SEQ = ("BASE", "SER", "SES")
    SKLP = {an: sinkhorn_balance(PR[("H4", an)]["LP"]) for an in SEQ}
    for key in ("M2", "SK"):
        lab = "게이트 뒤 (Sinkhorn 전)" if key == "M2" else "게이트 뒤 + Sinkhorn"
        log(f"  [{key}: {lab}]")
        log("  | 쌍 | 상호 오답 | A→B / B→A | recall A | recall B | 쌍 AUC |")
        log("  |---|---|---|---|---|---|")
        for a, b in PAIRS:
            s = []
            for an in SEQ:
                lp = PR[("H4", an)]["LP"] if key == "M2" else SKLP[an]
                s.append(PS.setdefault((key, an, a, b), pair_stats(lp, PR[("H4", an)][key], a, b)))
            log(f"  | {pmark(a, b)}{a} · {b} | {s[0][0]} → {s[1][0]} → {s[2][0]} ({s[2][0] - s[0][0]:+d}) | "
                + " → ".join(f"{x[1]}/{x[2]}" for x in s) + " | " + " → ".join(f"{x[3]:.3f}" for x in s) + " | "
                + " → ".join(f"{x[4]:.3f}" for x in s) + " | " + " → ".join(f"{x[5]:.3f}" for x in s)
                + f" ({s[2][5] - s[0][5]:+.3f}) |")
        tot = [sum(PS[(key, an, a, b)][0] for a, b in PAIRS) for an in SEQ]
        wr = [int((PR[("H4", an)][key] != y).sum()) for an in SEQ]
        log(f"  8쌍 상호 오답 합 {' → '.join(map(str, tot))} | 전체 오답 {' → '.join(map(str, wr))}")
        log("  목표 4쌍 상호 오답 (BASE → SES): " + ", ".join(
            f"{a} · {b} {PS[(key, 'BASE', a, b)][0]} → {PS[(key, 'SES', a, b)][0]}" for a, b in TARGET))

    # R5: BASE 8쌍 줄(게이트 뒤) vs pair_v10_v11.log "v11 게이트 뒤" (h12_eval.py와 같은 방식, 기록만)
    ref_log = ROOT / "analysis_v12/pair_table/logs/pair_v10_v11.log"
    sec = ref_log.read_text(encoding="utf-8").split("== v10 게이트 뒤 → v11 게이트 뒤")[1].split("== v10 test 경로")[0]
    mism = []
    for a, b in PAIRS:
        line = next(l for l in sec.splitlines() if l.startswith(f"| {a} · {b} |"))
        c = [x.strip() for x in line.strip("|").split("|")]
        ref = (int(c[1].split("→")[1].split("(")[0]), *map(int, c[2].split("→")[1].split("/")),
               float(c[3].split("→")[1]), float(c[4].split("→")[1]), float(c[5].split("→")[1].split("(")[0]))
        s = PS[("M2", "BASE", a, b)]
        mine = (s[0], s[1], s[2], round(s[3], 3), round(s[4], 3), round(s[5], 3))
        if mine != ref:
            mism.append((f"{a} · {b}", mine, ref))
    mt = re.search(r"쌍 8개 상호 오답 합 \d+ → (\d+) \| 전체 오답 \d+ → (\d+)", sec)
    ref_tot = (int(mt.group(1)), int(mt.group(2)))
    tot0 = (sum(PS[("M2", "BASE", a, b)][0] for a, b in PAIRS), int((PR[("H4", "BASE")]["M2"] != y).sum()))
    ok5 = not mism and ref_tot == tot0
    log(f"  R5 BASE 8쌍 줄(게이트 뒤) vs {ref_log.relative_to(ROOT)} 'v11 게이트 뒤' (8쌍 × 6개 값, 소수 셋째 자리) + "
        f"(8쌍 합, 전체 오답) {ref_tot} vs {tot0} -> {'같음' if ok5 else '다름 (기록만)'}" + (f" | 다른 줄 {mism}" if mism else ""))

    log("\n  라벨별 SK recall (H4, BASE → SES):")
    rec = lambda p, i: float((p[y == i] == i).mean())  # noqa: E731
    for i, l in enumerate(LABELS):
        r0_, r1_ = rec(PR[("H4", "BASE")]["SK"], i), rec(PR[("H4", "SES")]["SK"], i)
        log(f"    {l:24s} {r0_:.3f} → {r1_:.3f} ({r1_ - r0_:+.3f})")

    # ------------------------------------------------------------ 10. w 표, nested w, C 표 (참고)
    log(f"\n== 10. 참고 표 (판정에 안 씀) {el()}")
    bh = BL["H4"]
    base_sk, base_m2 = PR[("H4", "BASE")]["SK"], PR[("H4", "BASE")]["M2"]
    log(f"  w 표 (H4 SES, C {C_FIX}): w, M1, M2, SK, Δ_SK(− BASE) | BASE M2 {ba(base_m2):.4f}, SK {ba(base_sk):.4f}")
    WT = {}
    for w in W_TABLE:
        WT[w] = arm(bh, MIX("H4", MM["SES"], w))
        log(f"    w {w:.2f}: M1 {ba(WT[w]['M1']):.4f}, M2 {ba(WT[w]['M2']):.4f}, SK {ba(WT[w]['SK']):.4f}, "
            f"Δ_SK {ba(WT[w]['SK']) - ba(base_sk):+.4f} | SK fold별 {pf_str(per_fold(WT[w]['SK']))}")
    picks, nlp = [], np.zeros((N, K))
    for a, b in folds:
        i = int(np.argmax([ba(WT[w]["SK"], a) for w in W_TABLE]))
        picks.append(W_TABLE[i])
        nlp[b] = WT[W_TABLE[i]]["LP"][b]
    nm2, nsk = nlp.argmax(1), sinkhorn_balance(nlp).argmax(1)
    log(f"  nested w (fold k를 뺀 4개 fold의 SK BA가 가장 높은 w, 같으면 작은 w): 고른 w fold별 {picks} | "
        f"M2 {ba(nm2):.4f} (Δ {ba(nm2) - ba(base_m2):+.4f}), SK {ba(nsk):.4f} (Δ {ba(nsk) - ba(base_sk):+.4f})")
    log(f"  C 표 (H4 SES, w {W_RUN}): C, T_M, M 단독 BA, M2, SK, Δ_SK(− BASE), lbfgs 반복")
    for C in C_TABLE:
        if C == C_FIX:
            Mc, Tc, it = MM["SES"], TT["SES"], LR["SES"]["n_iter"]
        else:
            r = lr_oof(Xn, y, folds, pid, C=C, Xp=Xpn, yp=yp)
            Mc, Tc = to_M(r["lp"], y, best_t, lsm)
            it = r["n_iter"]
        r_ = arm(bh, MIX("H4", Mc))
        log(f"    C {C}: T_M {Tc}, M 단독 BA {ba(Mc.argmax(1)):.4f}, M2 {ba(r_['M2']):.4f}, SK {ba(r_['SK']):.4f}, "
            f"Δ_SK {ba(r_['SK']) - ba(base_sk):+.4f} | 반복 {it} {el()}")

    # ------------------------------------------------------------ 11. 저장
    sv = dict(ids=ids, y=y, fold=fold, w=np.array(W_RUN), c=np.array(C_FIX), w_train=np.array(W_TRAIN), quick=np.array(QUICK),
              selftest=np.array(SELF), logwc=logwc, lognc=lognc)
    for an in MM:
        sv[f"M_{an}"] = MM[an].astype(np.float64)
        sv[f"T_{an}"] = np.array(TT[an])
        sv[f"lp_{an}"] = LR[an]["lp"]
    OUTD.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTD / "se_oof.npz", **sv)
    log(f"\n== 11. 저장: {OUTD / 'se_oof.npz'} (키 {sorted(sv)}) {el()}")

    # ------------------------------------------------------------ 판정 입력
    log(f"\n== 판정 입력 (design 7장, 실행 전 고정. 판정은 S2){tag} {el()}")
    log(f"  P0-1 SES 단독 OOF BA {p01:.4f} ({p01:.6f}) (기준 ≥ 0.200) -> {tf(p01 >= 0.200)}")
    log(f"  P0-2 목표 4쌍 쌍 AUC 평균 SES {tavg['SES']:.4f} vs STYP {tavg['STYP']:.4f} (차 {tavg['SES'] - tavg['STYP']:+.4f}; "
        "쌍별 SES/STYP " + ", ".join(f"{a} · {b} {PA[('SES', a, b)]:.4f}/{PA[('STYP', a, b)]:.4f}" for a, b in TARGET)
        + f") (기준 SES ≥ STYP) -> {tf(p02)}")
    log(f"  P0-3 겹침 비 ρ (전체 2,699행) SES {rho['SES']:.4f} vs max(NG {rho['NG']:.4f}, LoRA {rho['LoRA']:.4f}, DEB {rho['DEB']:.4f}) "
        f"= {max(rho['NG'], rho['LoRA'], rho['DEB']):.4f} (기준 SES > max) -> {tf(p03)}")
    p0 = p01 >= 0.200 and p02 and p03
    log(f"  P0 (셋 모두 참) -> {tf(p0)}")
    v1, lo1, hi1, p1 = NUM[("H4", "SES", "BASE", "SK")]
    f1 = int((FD[("H4", "SES", "BASE", "SK")] > 0).sum())
    c1 = v1 >= 0.0040 and p1 >= 0.90 and f1 >= 4
    log(f"  C1 H4 Δ_SK(SES − BASE) {v1:+.4f} ({v1:+.6f}) [{lo1:+.4f}, {hi1:+.4f}] (≥ +0.0040), P(Δ>0) {p1:.3f} (≥ 0.90), "
        f"Δ>0 fold {f1}/5 (≥ 4/5) -> {tf(c1)}")
    v5 = NUM[("H4", "SER", "BASE", "SK")][0]
    log(f"  C5 H4 Δ_SK(SER − BASE) {v5:+.4f} ({v5:+.6f}) (> 0) -> {tf(v5 > 0)}")
    g1 = NUM[("C0", "SES", "BASE", "SK")][0]
    log(f"  G1 C0 DeBERTa(블렌드·게이트 다시, M 그대로) Δ_SK(SES − BASE) {g1:+.4f} ({g1:+.6f}) (≥ 0) -> {tf(g1 >= 0)}")
    g2 = NUM[("v10", "SES", "BASE", "SK")][0]
    log(f"  참고 v10 DeBERTa Δ_SK(SES − BASE) {g2:+.4f} | 참고 Δ_SK(SES − STYP) {NUM[('H4', 'SES', 'STYP', 'SK')][0]:+.4f}")
    log(f"  (기각 규칙 확인용) P0 거짓 -> {tf(not p0)} | Δ_SK(SES − BASE) ≤ 0 -> {tf(v1 <= 0)}. C2·C3은 sim_h1se.log")
    log(f"\n{DONE} {el()}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
