"""실험 12-H8 OOF 평가 (design.md 3.3·3.4, 4장, 5.1 P0, 5.2 OOF, 6장 표, 재현 점검 R1·R1b·R5·R6·R7). CPU만, 분기 재학습 없음.

Qwen3-4B-Base 토큰 확률 통계 26개(h8lib.lm_feats)로 fold 밖 18라벨 LR(StandardScaler → LogisticRegression C 1.0) → 온도 T_M →
M = lsm(LR OOF log 확률, T_M). MIX = 0.9 · BLEND(v11 0.6/0.2/0.2) + 0.1 · M → v11 회사 게이트(특화 LR 입력에 M 없음).
군: BASE(v11), LMS(판정군), LMR(통계마다 fold 밖 OLS x ~ 1 + log 단어 수의 잔차), LEN(log 단어 수·log 토큰 수 2개, 참고).
블렌드·게이트·Sinkhorn은 analysis_v12/H1_blend_w/h1lib.py를 import해서 씁니다(고치지 않음). LM 통계·LR 함수는 h8lib.py(sim_h8.py와 공통).
BOOT 생성 순서는 h3_eval.py 178~182행, PAIRS·pair_stats는 analysis_v12/pair_table/pair_v10_v11.py에서 옮겨 썼습니다(import하지 않음).

사용: .venv/bin/python -I -W ignore analysis_v12/H8_lm_stats/h8_eval.py [--nboot 1000] [--tok out/v12/H8/lm_tokens_train.npz]
      --quick: 점검용(bootstrap 100회, 출력 out/v12/H8/quick/). bootstrap 구간·P만 참고용이고 나머지는 본 실행과 같음.
      --selftest: 통계 자리에 가짜 입력(난수 26열, seed 0)을 넣고 w = 0으로 LMS = LMR = LEN = BASE를 만들어 모든 Δ가 정확히 0인지 확인
                  (design 5.3 끝, 출력 out/v12/H8/selftest/). GPU 결과 없이 돕니다.
"""
import argparse
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "H1_blend_w"))
sys.path.insert(0, str(HERE))
from h1lib import DEB_PATHS, LABELS, ROOT, W_BASE, Blend, bas, best_t, fmt, load_base, load_deb, lsm, sinkhorn_balance  # noqa: E402
from h8lib import (C_FIX, FEAT_NAMES, SKIP, W_FIX, lm_feats, log_word_count, lr_oof, pair_dz, pair_lr_auc,  # noqa: E402
                   to_M)

DONE, FAIL = "### H8 평가 끝", "### H8 평가 실패"
T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--nboot", type=int, default=None)
ap.add_argument("--quick", action="store_true")
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--tok", default=str(ROOT / "out/v12/H8/lm_tokens_train.npz"))
ap.add_argument("--outdir", default=None)
args = ap.parse_args()
QUICK, SELF = args.quick, args.selftest
NBOOT = args.nboot if args.nboot is not None else (100 if (QUICK or SELF) else 1000)
OUTD = Path(args.outdir) if args.outdir else ROOT / ("out/v12/H8/selftest" if SELF else "out/v12/H8/quick" if QUICK else "out/v12/H8")
W_RUN = 0.0 if SELF else W_FIX          # 판정 w (selftest만 0)
TOL = 0.0005
K = len(LABELS)
W_TABLE = (0.05, 0.1, 0.2, 0.3)
C_TABLE = (0.1, 0.3, 1.0, 3.0)
L2I = {l: i for i, l in enumerate(LABELS)}
# pair_v10_v11.py에서 옮김 (앞 4쌍이 주 목표 4쌍)
PAIRS = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
         ("claude-fable-5", "glm-5.3"), ("gpt-5.6-luna", "gpt-5.6-sol"), ("gemini-3.6-flash", "gemini-3.7-flash"),
         ("gpt-5.6-sol", "gpt-5.6-terra"), ("gpt-5.5", "kimi-k3")]
TARGET = PAIRS[:4]


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def load_train_text(ids, y, pid):
    """data/train.csv(없으면 data/name-that-llm/train.csv)를 OOF ids 순서로 (h7lib.load_train_text와 같음, 옮겨 씀)."""
    csv = next(p for p in (ROOT / "data/train.csv", ROOT / "data/name-that-llm/train.csv") if p.exists())
    train = pd.read_csv(csv).set_index("id").loc[ids].reset_index()
    assert (train.model.map(LABELS.index).values == y).all() and (train.prompt_id.values == pid).all()
    return train, csv


def main():
    D = load_base()
    y, pid, folds, fold = D["y"], D["pid"], D["folds"], D["fold"]
    N = len(y)
    ids = np.asarray(D["ids"]).astype(str)
    ba = lambda pred, idx=slice(None): bas(y[idx], pred[idx])  # noqa: E731
    per_fold = lambda pred: [ba(pred, b) for _, b in folds]  # noqa: E731
    pf_str = lambda v: " / ".join(f"{x:.4f}" for x in v)  # noqa: E731

    # BOOT: h4_eval.py와 같은 생성 순서 (h3_eval.py 178~182행에서 옮김. 프롬프트 150개 복원 추출, rng seed 0, 1,000회)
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

    tag = " — SELFTEST (가짜 통계, w = 0)" if SELF else (" — QUICK 점검 (bootstrap 구간·P는 참고용)" if QUICK else "")
    log(f"== 0. 입력 {el()}{tag}")
    DEB = {"H4": load_deb(DEB_PATHS["H4"], D), "C0": load_deb(DEB_PATHS["C0"], D), "v10": D["deb_v10"]}
    log(f"  H4: {DEB_PATHS['H4']} | C0: {DEB_PATHS['C0']} | v10: analysis_v10/oof_v10.npz deb_logits")
    log(f"  n-gram·LoRA: analysis_v10/oof_v10.npz | fold: analysis_v4/oof_v4.npz | 지문 {N}개, 프롬프트 {len(prompts)}개 | "
        f"bootstrap {len(BOOT)}회 (seed 0){'' if len(BOOT) == 1000 else ' — 점검용'}")
    import sklearn
    log(f"  scikit-learn {sklearn.__version__} | LR: StandardScaler → LogisticRegression(C {C_FIX}, max_iter 5000, lbfgs 다항) | "
        f"판정 w {W_RUN} | 블렌드 {fmt(W_BASE)} | 앞 {SKIP}개 텍스트 토큰 버림 | 출력 {OUTD}")

    # ------------------------------------------------------------ 1. LM 통계와 R7
    log(f"\n== 1. LM 통계 26개와 재현 점검 R7 {el()}")
    train, csv = load_train_text(ids, y, pid)
    logwc = log_word_count(train.text.tolist())
    if SELF:
        r0 = np.random.default_rng(0)
        X = r0.normal(size=(N, 26))
        ltc = logwc + r0.normal(0, 0.05, N)
        n_used = np.full(N, -1)
        tok_info = "가짜 통계(난수 26열, seed 0), log 토큰 수 = log 단어 수 + 잡음 (selftest)"
        okt = True
    else:
        z = np.load(args.tok, allow_pickle=True)
        t_ids, Xt, names, nu, nt = lm_feats(z)
        pos = {s: i for i, s in enumerate(t_ids)}
        okt = len(t_ids) == N and set(t_ids) == set(ids)
        order = np.array([pos[s] for s in ids]) if okt else None
        X, n_used, ltc = Xt[order], nu[order], np.log(nt[order].astype(np.float64))
        tok_info = (f"{args.tok} | 모델 sha {z['model_sha']} | dtype {z['dtype']} | R2 최대 차이 {float(z['r2_max']):.3e} | "
                    f"순전파 {float(z['fwd_sec']):.0f}초 | 최대 VRAM {float(z['peak_vram_gib']):.2f}GiB | 잘린 지문 {int(z['trunc'].sum())}개 | "
                    f"텍스트 토큰 {int(nt.sum())}개 | t ≥ {SKIP + 1} 토큰 수 최솟값 {int(nu.min())}")
    log(f"  {tok_info}")
    fin = bool(np.isfinite(X).all())
    ok7 = okt and X.shape == (N, 26) and fin
    log(f"  R7 lm_feats ids ↔ oof_v10 ids: 같은 집합 {tf(okt)}, 2,699행 모두 유한값 {tf(fin)} (모양 {X.shape}, oof_v10 순서로 정렬) -> "
        f"{'맞음' if ok7 else '틀림'}")
    log(f"  text: {csv.relative_to(ROOT)} | log 단어 수 평균 {logwc.mean():.3f} (단어 수 {np.exp(logwc).min():.0f}~{np.exp(logwc).max():.0f})")
    OUTD.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTD / "lm_feats.npz", ids=ids, X=X, names=np.array(FEAT_NAMES), logwc=logwc, logtc=ltc, n_used=n_used,
                        selftest=np.array(SELF))
    log(f"  저장 {OUTD / 'lm_feats.npz'} (ids, X, names, logwc, logtc, n_used)")
    if not ok7:
        log(f"{FAIL}: 재현 점검 R7 어긋남")
        sys.exit(2)
    rho = np.array([spearmanr(X[:, j], logwc).statistic for j in range(26)])
    log("  통계 26개: 이름, 평균, 표준편차, log 단어 수와의 Spearman ρ")
    for j, nm in enumerate(FEAT_NAMES):
        log(f"    {j + 1:2d} {nm:11s} {X[:, j].mean():+10.4f} {X[:, j].std():9.4f} ρ {rho[j]:+.3f}")
    top = np.argsort(-np.abs(rho))[:5]
    log("  |ρ| 상위 5개: " + ", ".join(f"{FEAT_NAMES[j]} {rho[j]:+.3f}" for j in top)
        + f" | 참고 log 토큰 수 ρ {spearmanr(ltc, logwc).statistic:+.3f}")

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

    XLEN = np.column_stack([logwc, ltc])
    INPUTS = {"LMS": (X, None, "통계 26개"), "LMR": (X, logwc, "통계 26개의 길이 잔차(fold 밖 OLS x ~ 1 + log 단어 수)"),
              "LEN": (XLEN, None, "log 단어 수, log 토큰 수")}
    leaks = []

    # ------------------------------------------------------------ 3. P0
    log(f"\n== 3. 사전 점검 P0: 쌍 LR AUC (두 라벨 행만, fold 밖 StandardScaler → 이진 LR(C {C_FIX}), fold 행 decision_function, A = 1) {el()}")
    P0 = {}
    log("  | 쌍 | 짝 행 | LMS | LMR | LEN |")
    log("  |---|---|---|---|---|")
    for i, (a, b) in enumerate(PAIRS):
        ia, ib = L2I[a], L2I[b]
        for an, (Xa, rz, _) in INPUTS.items():
            auc, lk = pair_lr_auc(Xa, y, folds, pid, ia, ib, resid_z=rz)
            P0[(an, a, b)] = auc
            leaks += [(f"P0 {an} {a}·{b}", k_, n_) for k_, n_ in enumerate(lk)]
        log(f"  | {'*' if i < 4 else ''}{a} · {b} | {int(np.isin(y, [ia, ib]).sum())} | {P0[('LMS', a, b)]:.4f} | "
            f"{P0[('LMR', a, b)]:.4f} | {P0[('LEN', a, b)]:.4f} |")
    log("  (* = 주 목표 4쌍)")
    log("  같은 프롬프트 짝 효과 크기 dz(짝마다 A − B, 평균 / 표준편차 ddof 1), 주 목표 4쌍의 |dz| 상위 3개 (참고):")
    for a, b in TARGET:
        dz, npair = pair_dz(X, y, pid, L2I[a], L2I[b])
        t3 = np.argsort(-np.abs(dz))[:3]
        dl = pair_dz(logwc[:, None], y, pid, L2I[a], L2I[b])[0][0]
        log(f"    {a} · {b} (짝 {npair}개): " + ", ".join(f"{FEAT_NAMES[j]} {dz[j]:+.3f}" for j in t3)
            + f" | 참고 log 단어 수 dz {dl:+.3f}")

    # ------------------------------------------------------------ 4. 18라벨 LR 분기 M
    log(f"\n== 4. 18라벨 LR 분기 M (fold 밖 학습 → fold 행 predict_log_proba, 온도 T_M = best_t, M = lsm(·, T_M)) {el()}")
    LR, MM, TT = {}, {}, {}
    for an, (Xa, rz, desc) in INPUTS.items():
        LR[an] = lr_oof(Xa, y, folds, pid, C=C_FIX, resid_z=rz)
        MM[an], TT[an] = to_M(LR[an]["lp"], y, best_t, lsm)
        leaks += [(f"M {an}", k_, n_) for k_, n_ in enumerate(LR[an]["leak"])]
        nll0 = -LR[an]["lp"][np.arange(N), y].mean()
        nll = -MM[an][np.arange(N), y].mean()
        log(f"  [{an}] 입력 {desc} | T_M {TT[an]} | OOF NLL 온도 전 {nll0:.4f}, 뒤 {nll:.4f} (균등 {np.log(K):.4f}) | "
            f"M 단독 argmax BA {ba(MM[an].argmax(1)):.4f} | fold별 {pf_str(per_fold(MM[an].argmax(1)))}")
    log("  M 단독 8쌍 쌍 AUC (A·B 정답 행에서 M의 log p(A) − log p(B)):")
    for a, b in PAIRS:
        ia, ib = L2I[a], L2I[b]
        m = np.isin(y, [ia, ib])
        log(f"    {a} · {b}: " + ", ".join(f"{an} {roc_auc_score(y[m] == ia, MM[an][m, ia] - MM[an][m, ib]):.4f}" for an in MM))

    # ------------------------------------------------------------ 5. R6
    log(f"\n== 5. 재현 점검 R6 (누수) {el()}")
    ok6 = all(n_ == 0 for *_, n_ in leaks)
    log(f"  Scaler·LR·잔차 OLS 학습 행과 예측 행의 prompt_id 교집합: 학습 {len(leaks)}번(P0 {sum(l[0].startswith('P0') for l in leaks)}번, "
        f"18라벨 {sum(l[0].startswith('M ') for l in leaks)}번), 최대 {max(n_ for *_, n_ in leaks)}개 (기준 0) -> {'맞음' if ok6 else '틀림'}")
    if not ok6:
        log(f"{FAIL}: 재현 점검 R6 어긋남 {[l for l in leaks if l[2]][:5]}")
        sys.exit(2)

    # ------------------------------------------------------------ 6. 군별 BA
    log(f"\n== 6. 군별 OOF BA (MIX = (1 − w)·BLEND + w·M, w {W_RUN} → 회사 게이트; M1 = 게이트 전, M2 = 게이트 뒤, SK = 게이트 + Sinkhorn (주)) {el()}")
    MIX = lambda dn, M, w=W_RUN: (1 - w) * BL[dn].blend(W_BASE) + w * M  # noqa: E731
    for an in ("LMS", "LMR", "LEN"):
        PR[("H4", an)] = arm(BL["H4"], MIX("H4", MM[an]))
    for dn in ("C0", "v10"):
        PR[(dn, "LMS")] = arm(BL[dn], MIX(dn, MM["LMS"]))
    ARMS = {"H4": ["BASE", "LMS", "LMR", "LEN"], "C0": ["BASE", "LMS"], "v10": ["BASE", "LMS"]}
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
    DIFFS = [("H4", "LMS", "BASE"), ("H4", "LMR", "BASE"), ("H4", "LEN", "BASE"), ("H4", "LMS", "LEN"),
             ("C0", "LMS", "BASE"), ("v10", "LMS", "BASE")]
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
    for an in ("LMS", "LMR", "LEN"):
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

    log(f"\n== 9. 8쌍 표 (H4, BASE → LMR → LMS): 상호 오답(A→B + B→A), A→B / B→A, recall A, recall B, "
        f"쌍 AUC(A·B 정답 행에서 log p(A) − log p(B)) {el()}")
    PS = {}
    SKLP = {an: sinkhorn_balance(PR[("H4", an)]["LP"]) for an in ("BASE", "LMR", "LMS")}
    SEQ = ("BASE", "LMR", "LMS")
    for key in ("M2", "SK"):
        lab = "게이트 뒤 (Sinkhorn 전)" if key == "M2" else "게이트 뒤 + Sinkhorn (참고)"
        log(f"  [{key}: {lab}]")
        log("  | 쌍 | 상호 오답 | A→B / B→A | recall A | recall B | 쌍 AUC |")
        log("  |---|---|---|---|---|---|")
        for a, b in PAIRS:
            s = []
            for an in SEQ:
                lp = PR[("H4", an)]["LP"] if key == "M2" else SKLP[an]
                s.append(PS.setdefault((key, an, a, b), pair_stats(lp, PR[("H4", an)][key], a, b)))
            log(f"  | {a} · {b} | {s[0][0]} → {s[1][0]} → {s[2][0]} ({s[2][0] - s[0][0]:+d}) | "
                + " → ".join(f"{x[1]}/{x[2]}" for x in s) + " | " + " → ".join(f"{x[3]:.3f}" for x in s) + " | "
                + " → ".join(f"{x[4]:.3f}" for x in s) + " | " + " → ".join(f"{x[5]:.3f}" for x in s)
                + f" ({s[2][5] - s[0][5]:+.3f}) |")
        tot = [sum(PS[(key, an, a, b)][0] for a, b in PAIRS) for an in SEQ]
        wr = [int((PR[("H4", an)][key] != y).sum()) for an in SEQ]
        log(f"  8쌍 상호 오답 합 {' → '.join(map(str, tot))} | 전체 오답 {' → '.join(map(str, wr))}")

    # R5: BASE 8쌍 줄(게이트 뒤) vs pair_v10_v11.log "v11 게이트 뒤" (h7_eval.py R6과 같은 방식, 기록만)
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

    log(f"\n  라벨별 SK recall (H4, BASE → LMS):")
    rec = lambda p, i: float((p[y == i] == i).mean())  # noqa: E731
    for i, l in enumerate(LABELS):
        r0_, r1_ = rec(PR[("H4", "BASE")]["SK"], i), rec(PR[("H4", "LMS")]["SK"], i)
        log(f"    {l:24s} {r0_:.3f} → {r1_:.3f} ({r1_ - r0_:+.3f})")

    # ------------------------------------------------------------ 10. w 표, nested w, C 표 (참고)
    log(f"\n== 10. 참고 표 (판정에 안 씀) {el()}")
    bh = BL["H4"]
    base_sk, base_m2 = PR[("H4", "BASE")]["SK"], PR[("H4", "BASE")]["M2"]
    log(f"  w 표 (H4 LMS, C {C_FIX}): w, M1, M2, SK, Δ_SK(− BASE) | BASE M2 {ba(base_m2):.4f}, SK {ba(base_sk):.4f}")
    WT = {}
    for w in W_TABLE:
        WT[w] = arm(bh, MIX("H4", MM["LMS"], w))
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
    log(f"  C 표 (H4 LMS, w {W_RUN}): C, T_M, M 단독 BA, M2, SK, Δ_SK(− BASE)")
    for C in C_TABLE:
        if C == C_FIX:
            Mc, Tc = MM["LMS"], TT["LMS"]
        else:
            Mc, Tc = to_M(lr_oof(X, y, folds, pid, C=C)["lp"], y, best_t, lsm)
        r_ = arm(bh, MIX("H4", Mc))
        log(f"    C {C}: T_M {Tc}, M 단독 BA {ba(Mc.argmax(1)):.4f}, M2 {ba(r_['M2']):.4f}, SK {ba(r_['SK']):.4f}, "
            f"Δ_SK {ba(r_['SK']) - ba(base_sk):+.4f}")

    # ------------------------------------------------------------ 11. LR 계수
    log(f"\n== 11. LMS LR 계수 (C {C_FIX}): |w| 18클래스 평균의 fold 평균 (표준화 뒤) {el()}")
    cf = np.mean([np.abs(c).mean(0) for c in LR["LMS"]["coef"]], axis=0)
    log("  상위 5개: " + ", ".join(f"{FEAT_NAMES[j]} {cf[j]:.3f}" for j in np.argsort(-cf)[:5])
        + f" | 26개 평균 {cf.mean():.3f}")

    # ------------------------------------------------------------ 12. 저장
    sv = dict(ids=ids, y=y, fold=fold, names=np.array(FEAT_NAMES), w=np.array(W_RUN), c=np.array(C_FIX),
              quick=np.array(QUICK), selftest=np.array(SELF))
    for an in MM:
        sv[f"M_{an}"] = MM[an].astype(np.float64)
        sv[f"T_{an}"] = np.array(TT[an])
        sv[f"lp_{an}"] = LR[an]["lp"]
    np.savez_compressed(OUTD / "lm_oof.npz", **sv)
    log(f"\n== 12. 저장: {OUTD / 'lm_oof.npz'} (키 {sorted(sv)}) {el()}")

    # ------------------------------------------------------------ 판정 입력
    log(f"\n== 판정 입력 (design 7장, 실행 전 고정. 판정은 S2){tag} {el()}")
    n55 = sum(P0[("LMS", a, b)] >= 0.55 for a, b in TARGET)
    log(f"  P0 주 목표 4쌍 LMS 쌍 LR AUC: " + ", ".join(f"{a} · {b} {P0[('LMS', a, b)]:.4f}" for a, b in TARGET)
        + f" | 0.55 이상 {n55}개 (기준 ≥ 1개) -> {tf(n55 >= 1)}")
    v1, lo1, hi1, p1 = NUM[("H4", "LMS", "BASE", "SK")]
    f1 = int((FD[("H4", "LMS", "BASE", "SK")] > 0).sum())
    c1 = v1 >= 0.0040 and p1 >= 0.90 and f1 >= 4
    log(f"  C1 H4 Δ_SK(LMS − BASE) {v1:+.4f} ({v1:+.6f}) [{lo1:+.4f}, {hi1:+.4f}] (≥ +0.0040), P(Δ>0) {p1:.3f} (≥ 0.90), "
        f"Δ>0 fold {f1}/5 (≥ 4/5) -> {tf(c1)}")
    red = sum(PS[("M2", "LMS", a, b)][0] < PS[("M2", "BASE", a, b)][0] for a, b in TARGET)
    log(f"  C4 주 목표 4쌍 중 게이트 뒤 상호 오답이 BASE보다 줄어든 쌍 {red}/4 ("
        + ", ".join(f"{a} · {b} {PS[('M2', 'BASE', a, b)][0]} → {PS[('M2', 'LMS', a, b)][0]}" for a, b in TARGET)
        + f") (≥ 2/4) -> {tf(red >= 2)}")
    v5 = NUM[("H4", "LMR", "BASE", "SK")][0]
    log(f"  C5 H4 Δ_SK(LMR − BASE) {v5:+.4f} ({v5:+.6f}) (> 0) -> {tf(v5 > 0)}")
    g1 = NUM[("C0", "LMS", "BASE", "SK")][0]
    g2 = NUM[("v10", "LMS", "BASE", "SK")][0]
    log(f"  G1 C0 DeBERTa(블렌드·게이트 다시, M 그대로) Δ_SK(LMS − BASE) {g1:+.4f} ({g1:+.6f}) (≥ 0) -> {tf(g1 >= 0)}")
    log(f"  G2 v10 DeBERTa(블렌드·게이트 다시, M 그대로) Δ_SK(LMS − BASE) {g2:+.4f} ({g2:+.6f}) (≥ −0.0020) -> {tf(g2 >= -0.0020)}")
    log(f"  (기각 규칙 확인용) P0 거짓 -> {tf(n55 < 1)} | Δ_SK(LMS − BASE) ≤ 0 -> {tf(v1 <= 0)}. C2·C3은 sim_h8.log")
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
