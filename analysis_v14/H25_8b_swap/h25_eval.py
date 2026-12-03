"""실험 14-H25 P0 OOF 평가 (design.md 2장 2.1 지표, 2.2 R1·R2·R4·R5·R6·R7, 3장 P0 규칙). CPU만, 학습 없음.
(analysis_v14/H12_lora_s1b_clean/h12_eval.py를 복사해 군만 바꿨습니다. 블렌드·게이트·Sinkhorn·bootstrap 식은 그대로입니다.)

군 (LoRA 자리 w 0.6의 로짓만 다름. n-gram = analysis_v10/oof_v10.npz ng_logits, DeBERTa = H4 out/v11/H4/ntl_deb_v11h4_oof.npz, 모든 군 같음):
  V11 = analysis_v10/oof_v10.npz lora_logits (v9 4B, 풀 전체, 기준)
  R8  = out/v12/H6/stage2/ntl_lora_v12h6_8b_oof.npz oof (v12-H6 8B, 표본 풀, 판정군)
  R4  = analysis_v4/oof_v4.npz lora_oof (v4 4B, 같은 표본 풀, 대조)
  (참고) S43 · S44 = out/v12/H4/s43·s44 OOF (v12-H4, 알려진 Stage 2 잡음). 모두 읽기만.
블렌드·게이트·Sinkhorn은 analysis_v12/H1_blend_w/h1lib.py를 import해서 씁니다(고치지 않음). 군마다 Blend(ng, lora = 그 군, deb H4)를
새로 만들어 T_lora와 회사별 특화 LR을 다시 계산합니다(v11 노트북과 같음).
  M0 LoRA 자리 단독(argmax), M1 블렌드(lora 0.6 / deb 0.2 / ng 0.2), M2 게이트 뒤, SK 게이트 뒤 + Sinkhorn(rho 0.35, n_iter 10, damping 0.5, 주 지표).
bootstrap: h4_eval.py BOOT와 같은 표본(프롬프트 150개 단위 1,000회, rng seed 0). 매 회 같은 프롬프트 표본으로 모든 군을 잽니다.
쌍 지표: analysis_v12/pair_table/pair_v10_v11.py의 pair_stats를 옮겨 씀(쌍 AUC = 두 라벨 정답 행에서 log p(A) − log p(B)로 줄 세운 AUC).
참고 nested 온도: fold k를 뺀 4개 fold의 OOF NLL로 T_lora를 골라(h1lib best_t, 같은 그리드) fold k 행에 쓰고, 회사별 특화 LR을
그 log 확률로 다시 학습(fold 밖)해 fold k 행의 게이트 뒤 점수를 얻은 뒤, 이어 붙여 Sinkhorn → SK. ng·deb 온도는 그대로.
G2 test 경로는 sim_h25.py가 냅니다.

사용: .venv/bin/python -I -W ignore analysis_v14/H25_8b_swap/h25_eval.py [--selftest] [--quick]
      --selftest: R8 = R4 = V11 로짓 사본 (R6: 모든 Δ가 정확히 0), 저장 out/v14/H25/h25_eval_selftest.json.
                  R4(M0)·R7 점검은 selftest에서도 실제 파일로 합니다.
      --quick   : bootstrap 100회 (점검용)
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "analysis_v12" / "H1_blend_w"))
sys.path.insert(0, str(HERE.parents[1] / "analysis_v12" / "H4_lora_seed_avg"))
from h1lib import (DEB_PATHS, FAMILIES, GATE_C, LABELS, ROOT, W_BASE, Blend, bas, best_t, fmt, load_base, load_deb,  # noqa: E402
                   lsm, sinkhorn_balance)
from h4lib import load_seed_oof, seed_path  # noqa: E402  (v12-H4, import만: OOF 읽기 + ids·y·fold 점검)

DONE, FAIL = "### H25 평가 끝", "### H25 평가 실패"
T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
OUT = ROOT / "out/v14/H25"
SUFFIX = "_selftest" if args.selftest else ""
NBOOT = 100 if args.quick else 1000
TOL = 0.0005
K = len(LABELS)
L2I = {l: i for i, l in enumerate(LABELS)}
R8_PATH = ROOT / "out/v12/H6/stage2/ntl_lora_v12h6_8b_oof.npz"
V4_PATH = ROOT / "analysis_v4/oof_v4.npz"
ARMS = ["V11", "R4", "R8", "S43", "S44"]
MAIN3 = ["V11", "R4", "R8"]
COMPS = [("R8", "V11"), ("R8", "R4"), ("R4", "V11"), ("S43", "V11"), ("S44", "V11")]
V11_REF = dict(M0=0.6072, M1=0.6342, M2=0.6420, SK=0.6446)  # R1
R2_REF = dict(S43=-0.0015, S44=-0.0044)                      # R2 (analysis_v12/H4_lora_seed_avg/logs/h4_eval.log, 게이트 + Sinkhorn Δ)
R2_TOL = 0.0002
R4_REF = dict(R8=0.5834, R4=0.5631)                          # 2.2 R4 (M0, v12-H6 result.md 3장)
R5_REF = (418, 966)                                          # 2.2 R5 (v12 pair_table 'v11 게이트 뒤': 8쌍 합, 전체 오답)
P0_R8V11, P0_R8R4 = 0.0, 0.004                               # 3장 P0 규칙
LB_THR = 0.0044                                              # 5장 문턱 (3장: R8 − V11로 LB 후보를 볼 때)
KNOWN = dict(H6_add=0.6475, D4B=0.6479)                      # 2.1 참고: v12-H6 H6(더하기) SK, D4B SK
FAB, G37, GLM, FLASH, KIMI = "claude-fable-5", "gemini-3.7-flash", "glm-5.3", "glm-5.3-flash", "kimi-k3"
PAIRS4 = [(G37, "gemini-3.8-flash"), (GLM, FLASH), (FAB, GLM), (FAB, FLASH)]  # design 2.1 4쌍
V12_PAIRS = [(G37, "gemini-3.8-flash"), (GLM, FLASH), (FAB, FLASH), (FAB, GLM), ("gpt-5.6-luna", "gpt-5.6-sol"),
             ("gemini-3.6-flash", G37), ("gpt-5.6-sol", "gpt-5.6-terra"), ("gpt-5.5", KIMI)]  # pair_v10_v11.py (R5)
METRICS = [("M0", "M0 LoRA 자리 단독"), ("M1", "M1 블렌드"), ("M2", "M2 게이트 뒤"), ("SK", "SK 게이트 뒤 + Sinkhorn (주)")]


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def ok_s(v):
    return "맞음" if v else "틀림"


def rel(p):
    p = Path(p)
    return p.relative_to(ROOT) if p.is_relative_to(ROOT) else p


def respec(b):
    """h1lib Blend.__init__의 회사별 특화 LR 계산을 그대로 다시 함 (b.L이 바뀐 뒤). h1lib는 고치지 않음."""
    y, folds = b.y, b.folds
    lps = [b.L["ng"], b.L["lora"], b.L["deb"]]
    for name, cols in FAMILIES.items():
        feat = np.hstack([lp[:, cols] for lp in lps])
        spec = np.zeros((len(y), len(cols)))
        for a, bb in folds:
            rows = a[np.isin(y[a], cols)]
            m = LogisticRegression(C=GATE_C, max_iter=3000).fit(feat[rows], np.searchsorted(cols, y[rows]))
            spec[bb] = m.predict_log_proba(feat[bb])
        b.spec[name] = spec


def main():
    D = load_base()
    y, pid, folds = D["y"], D["pid"], D["folds"]
    N = len(y)
    deb = load_deb(DEB_PATHS["H4"], D)
    mode = "selftest (R8 = R4 = V11 로짓 사본)" if args.selftest else "본 평가"
    log(f"== 0. 입력 — {mode} {el()}")
    log(f"  n-gram: analysis_v10/oof_v10.npz ng_logits | DeBERTa: {rel(DEB_PATHS['H4'])} (모든 군 같음)")
    LO = {"V11": D["lora"]}
    log("  V11 LoRA: analysis_v10/oof_v10.npz lora_logits (읽기만)")
    for a in ("S43", "S44"):
        LO[a], info = load_seed_oof(seed_path(int(a[1:])), D)
        log(f"  {a} LoRA (참고): {rel(seed_path(int(a[1:])))} | {info}")

    # ------------------------------------------------------------ R7: 실제 파일의 y·fold·ids (selftest에서도 실제 파일로)
    log(f"\n== 0b. 재현 점검 R7 (8B·v4 OOF의 y·fold = oof_v4.npz, 8B ids = oof_v10.npz ids, 정확히) {el()}")
    z8 = np.load(R8_PATH)
    z4 = np.load(V4_PATH, allow_pickle=True)
    z10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
    r7 = dict(r8_y=bool((z8["y"] == z4["y"]).all()), r8_fold=bool((z8["fold"] == z4["fold"]).all()),
              r8_ids=bool((z8["ids"].astype(str) == z10["ids"].astype(str)).all()),
              v4_y=bool((z4["y"] == D["y"]).all()), v4_fold=bool((z4["fold"] == D["fold"]).all()),
              v4_shape=z4["lora_oof"].shape == (N, K), r8_shape=z8["oof"].shape == (N, K))
    r7ok = all(r7.values())
    log(f"  {r7} -> R7 {ok_s(r7ok)}")
    log("  (v4 OOF에는 ids 키가 없습니다. v4 lora_oof는 load_base()의 y·fold·prompt_id와 같은 파일(oof_v4.npz)의 행 순서입니다.)")
    real = {}
    real["R8"], info = load_seed_oof(R8_PATH, D)
    log(f"  R8 LoRA: {rel(R8_PATH)} | 수정 시각 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(R8_PATH.stat().st_mtime))} | {info}")
    real["R4"] = z4["lora_oof"]
    assert np.isfinite(real["R4"]).all()
    log(f"  R4 LoRA: {rel(V4_PATH)} lora_oof | 모양 {real['R4'].shape} {real['R4'].dtype} | T_LORA(v4 파일 기록) {int(z4['T_LORA'])} (쓰지 않음, 다시 고름)")
    for a in ("R8", "R4"):
        if args.selftest:
            LO[a] = D["lora"].copy()
            log(f"  {a} LoRA: 가짜 입력 = V11 lora_logits 사본 (selftest)")
        else:
            LO[a] = real[a]
    for a in ARMS:
        assert LO[a].shape == (N, K) and np.isfinite(LO[a]).all(), a

    def fba(yy, pp):
        n = np.bincount(yy, minlength=K).astype(float)
        hit = np.bincount(yy[pp == yy], minlength=K).astype(float)
        m = n > 0
        return float((hit[m] / n[m]).mean())

    # ------------------------------------------------------------ 1. 군별 지표
    R, LP, T, BL = {}, {}, {}, {}
    for a in ARMS:
        b = Blend(D["ng"], LO[a], deb, y, folds)
        G = b.gate(b.blend(W_BASE))
        SKlp = sinkhorn_balance(G)
        LP[(a, "gate")], LP[(a, "sk")] = G, SKlp
        T[a] = b.T
        BL[a] = b
        R[a] = dict(M0=LO[a].argmax(1), M1=b.blend(W_BASE).argmax(1), M2=G.argmax(1), SK=SKlp.argmax(1))
    for a in ARMS:
        for key, _ in METRICS:
            assert abs(fba(y, R[a][key]) - bas(y, R[a][key])) < 1e-12
    ba = lambda pred, idx=slice(None): fba(y[idx], pred[idx])  # noqa: E731
    prompts = np.unique(pid)
    rows_of = {p: np.where(pid == p)[0] for p in prompts}
    rng = np.random.default_rng(0)
    BOOT = [np.concatenate([rows_of[p] for p in rng.choice(prompts, len(prompts))]) for _ in range(1000)][:NBOOT]
    PT = {(a, k): ba(R[a][k]) for a in ARMS for k, _ in METRICS}
    FD = {(a, k): np.array([ba(R[a][k], bb) for _, bb in folds]) for a in ARMS for k, _ in METRICS}
    BB = {(a, k): np.array([ba(R[a][k], i) for i in BOOT]) for a in ARMS for k, _ in METRICS}
    log(f"  bootstrap {len(BOOT)}회 (프롬프트 {len(prompts)}개 단위, seed 0) 끝 {el()}")

    def ci_of(v, d):
        return f"{v:.4f} [{np.percentile(d, 2.5):.4f}, {np.percentile(d, 97.5):.4f}]"

    log(f"\n== 1. 군별 OOF BA (n = {N}, 블렌드 {fmt(W_BASE)}, 회사 게이트, DeBERTa H4, 95% 구간은 프롬프트 bootstrap) {el()}")
    for a in ARMS:
        log(f"  [{a}] 온도 {T[a]}")
        for key, lab in METRICS:
            log(f"    {lab:24s} {ci_of(PT[(a, key)], BB[(a, key)])} | fold별 " + " / ".join(f"{x:.4f}" for x in FD[(a, key)]))
    log(f"\n== 2. 요약 표 (OOF BA) {el()}")
    log("| 군 | T_lora | " + " | ".join(k for k, _ in METRICS) + " | SK fold별 |")
    log("|---|---:|" + "---:|" * len(METRICS) + "---|")
    for a in ARMS:
        log(f"| {a} | {T[a]['lora']} | " + " | ".join(f"{PT[(a, k)]:.4f}" for k, _ in METRICS) + " | "
            + " / ".join(f"{x:.4f}" for x in FD[(a, "SK")]) + " |")
    log(f"  (참고, 알려진 값) v12-H6 H6(8B를 네 번째 분기로 더함) SK {KNOWN['H6_add']}, D4B SK {KNOWN['D4B']} | 이번 R8(교체) SK {PT[('R8', 'SK')]:.4f}")

    # ------------------------------------------------------------ 3. Δ
    def diff_stats(bn, an, key):
        dfold = FD[(bn, key)] - FD[(an, key)]
        dboot = BB[(bn, key)] - BB[(an, key)]
        return dict(v=float(PT[(bn, key)] - PT[(an, key)]), lo=float(np.percentile(dboot, 2.5)), hi=float(np.percentile(dboot, 97.5)),
                    p=float(np.mean(dboot > 0)), fd=list(map(float, dfold)), npos=int(sum(x > 0 for x in dfold)))

    def fmt_d(q):
        return (f"{q['v']:+.4f} [{q['lo']:+.4f}, {q['hi']:+.4f}] P(Δ>0) {q['p']:.3f} | fold별 " + " / ".join(f"{x:+.4f}" for x in q["fd"])
                + f" | Δ>0 fold {q['npos']}/5")

    NUM = {}
    log(f"\n== 3. Δ = BA(뒤 군) − BA(앞 군): 점 추정 [95% 구간] P(Δ>0) | fold별 Δ | Δ>0 fold 수 (프롬프트 bootstrap {len(BOOT)}회, seed 0) {el()}")
    for bn, an in COMPS:
        log(f"  [{bn} − {an}]")
        for key, lab in METRICS:
            q = NUM[(bn, an, key)] = diff_stats(bn, an, key)
            log(f"    {lab:24s}: {fmt_d(q)}")

    # ------------------------------------------------------------ 4. 재현 점검 R1, R2, R4
    log(f"\n== 4. 재현 점검 R1 (V11, 허용 ±{TOL}) / R2 (LoRA 자리 = S43·S44: SK Δ, h4_eval.log, 허용 ±{R2_TOL}) / R4 (M0, 실제 파일, 허용 ±{TOL})")
    r1 = True
    for key, ref in V11_REF.items():
        v = PT[("V11", key)]
        okk = abs(v - ref) <= TOL
        r1 &= okk
        log(f"  R1 V11 {key}: {v:.4f} (기대 {ref}) {ok_s(okk)}")
    r2 = True
    for a, ref in R2_REF.items():
        v = NUM[(a, "V11", "SK")]["v"]
        okk = abs(v - ref) <= R2_TOL
        r2 &= okk
        log(f"  R2 SK Δ({a} − V11): {v:+.4f} (기대 {ref:+.4f}) {ok_s(okk)}")
    r4 = True
    for a, ref in R4_REF.items():
        v = bas(y, real[a].argmax(1))
        okk = abs(v - ref) <= TOL
        r4 &= okk
        log(f"  R4 M0 {a} (실제 파일): {v:.4f} (기대 {ref}) {ok_s(okk)}")
    log(f"  R1 -> {ok_s(r1)} | R2 -> {ok_s(r2)} | R4 -> {ok_s(r4)} | R7 -> {ok_s(r7ok)} (위 0b)")

    # ------------------------------------------------------------ 5. 고침/망침 (SK 최종 예측)
    log(f"\n== 5. 고침/망침 (SK 최종 예측, 앞 군 → 뒤 군): 바뀐 지문 / 고침(뒤 군 정답) / 망침(앞 군 정답) {el()}")
    FB = {}
    for bn, an in (("R8", "V11"), ("R4", "V11"), ("R8", "R4")):
        pa, pb = R[an]["SK"], R[bn]["SK"]
        ch = pa != pb
        FB[f"{bn}-{an}"] = dict(chg=int(ch.sum()), fix=int((ch & (pb == y)).sum()), brk=int((ch & (pa == y)).sum()))
        q = FB[f"{bn}-{an}"]
        log(f"  {an} → {bn}: 바뀐 지문 {q['chg']} | 고침 {q['fix']} | 망침 {q['brk']} | 순 {q['fix'] - q['brk']:+d}")
    for x, z in (("R8", "V11"), ("R4", "V11"), ("R8", "R4"), ("S43", "V11")):
        log(f"  (참고) LoRA 자리 단독 1순위 불일치율 {x} vs {z}: {float((R[x]['M0'] != R[z]['M0']).mean()):.4f}")

    # ------------------------------------------------------------ 6. 쌍 표
    def pair_stats(p, lp, a, b):  # pair_v10_v11.py와 같음
        ia, ib = L2I[a], L2I[b]
        ab, ba_ = int(((y == ia) & (p == ib)).sum()), int(((y == ib) & (p == ia)).sum())
        ra, rb = (p[y == ia] == ia).mean(), (p[y == ib] == ib).mean()
        m = np.isin(y, [ia, ib])
        auc = roc_auc_score(y[m] == ia, lp[m, ia] - lp[m, ib])
        return ab + ba_, ab, ba_, float(ra), float(rb), float(auc)

    PS = {}
    arr = " → ".join(MAIN3)
    for pairs, pname in ((PAIRS4, "4쌍 (design 2.1)"), (V12_PAIRS, "v12 pair_table 8쌍")):
        for kind, lab in (("sk", "SK (게이트 뒤 + Sinkhorn)"), ("gate", "게이트 뒤")):
            log(f"\n== 6. {pname}, {lab}: {arr} {el()}")
            log("| 쌍 | 상호 오답 | A→B / B→A | recall A | recall B | 쌍 AUC |")
            log("|---|---|---|---|---|---|")
            for a, b in pairs:
                s = {arm: pair_stats(LP[(arm, kind)].argmax(1), LP[(arm, kind)], a, b) for arm in MAIN3}
                PS[(pname, kind, a, b)] = s
                j = lambda t, f: " → ".join(f.format(s[arm][t]) for arm in MAIN3)  # noqa: E731
                log(f"| {a} · {b} | {j(0, '{}')} | " + " → ".join(f"{s[arm][1]}/{s[arm][2]}" for arm in MAIN3)
                    + f" | {j(3, '{:.3f}')} | {j(4, '{:.3f}')} | {j(5, '{:.3f}')} |")
            tot = {arm: sum(PS[(pname, kind, a, b)][arm][0] for a, b in pairs) for arm in MAIN3}
            wrong = {arm: int((LP[(arm, kind)].argmax(1) != y).sum()) for arm in MAIN3}
            PS[(pname, kind, "tot")], PS[(kind, "wrong")] = tot, wrong
            log(f"{len(pairs)}쌍 상호 오답 합 {' → '.join(str(tot[a]) for a in MAIN3)} | 전체 오답 {' → '.join(str(wrong[a]) for a in MAIN3)}")
    r5v = (PS[("v12 pair_table 8쌍", "gate", "tot")]["V11"], PS[("gate", "wrong")]["V11"])
    r5 = r5v == R5_REF
    log(f"\n  R5 V11 게이트 뒤 v12 pair_table 8쌍 합 {r5v[0]}, 전체 오답 {r5v[1]} (기대 {R5_REF[0]}, {R5_REF[1]}) -> {ok_s(r5)}")

    # ------------------------------------------------------------ 7. 참고: nested 온도
    log(f"\n== 7. 참고 (판정 안 함): nested 온도 — fold k를 뺀 4개 fold의 OOF NLL로 T_lora를 골라 fold k에 씀, 특화 LR 다시 학습 {el()}")
    NST = {}
    for a in MAIN3:
        b = BL[a]
        Tk, Gn = [], np.zeros_like(LP[(a, "gate")])
        L0 = b.L["lora"]
        for k, (tr, te) in enumerate(folds):
            t = best_t(LO[a][tr], y[tr])
            Tk.append(t)
            b.L["lora"] = lsm(LO[a], t)
            respec(b)
            Gn[te] = b.gate(b.blend(W_BASE))[te]
        b.L["lora"] = L0
        respec(b)
        assert np.array_equal(b.gate(b.blend(W_BASE)), LP[(a, "gate")]), a   # 원래 상태로 돌아왔는지
        skn = sinkhorn_balance(Gn).argmax(1)
        NST[a] = dict(T=Tk, sk=float(bas(y, skn)), m2=float(bas(y, Gn.argmax(1))))
        log(f"  {a}: fold별 T_lora {Tk} (전체 OOF로 고른 T {T[a]['lora']}) | nested 게이트 뒤 {NST[a]['m2']:.4f}, nested SK {NST[a]['sk']:.4f} "
            f"(전체 T SK {PT[(a, 'SK')]:.4f}, 차이 {NST[a]['sk'] - PT[(a, 'SK')]:+.4f})")
    log(f"  nested SK Δ: R8 − V11 {NST['R8']['sk'] - NST['V11']['sk']:+.4f}, R8 − R4 {NST['R8']['sk'] - NST['R4']['sk']:+.4f}, "
        f"R4 − V11 {NST['R4']['sk'] - NST['V11']['sk']:+.4f}")

    d84 = NUM[("R8", "R4", "SK")]["v"]
    log(f"\n== 8. 참고 (판정 안 함): 풀 전체 8B 예상(추정) — '8B도 4B만큼 풀 효과를 얻는다'는 가정 아래 "
        f"Δ_SK(풀 전체 8B − V11) ≈ Δ_SK(R8 − R4) = {d84:+.4f} (추정), 예상 SK ≈ {PT[('V11', 'SK')] + d84:.4f} (추정)")

    OUT.mkdir(parents=True, exist_ok=True)
    sv = OUT / f"scores{SUFFIX}.npz"
    np.savez_compressed(sv, y=y, ids=D["ids"], **{f"gate_{a}": LP[(a, "gate")] for a in ARMS}, **{f"sk_{a}": LP[(a, "sk")] for a in ARMS})
    log(f"  저장: {rel(sv)} (gate_<군>, sk_<군>, y, ids)")

    # ------------------------------------------------------------ P0 판정 입력
    q1, q2, q3 = NUM[("R8", "V11", "SK")], NUM[("R8", "R4", "SK")], NUM[("R4", "V11", "SK")]
    a_ = q1["v"] <= P0_R8V11 + 1e-12
    b_ = q2["v"] <= P0_R8R4 + 1e-12
    p0_false = a_ and b_
    concl = "P0 거짓" if p0_false else "P0 참"
    lb = dict(sk=q1["v"] >= LB_THR - 1e-12, p=q1["p"] >= 0.90, fold=q1["npos"] >= 4)
    out = dict(mode=SUFFIX or "main", nboot=len(BOOT), T={a: T[a] for a in ARMS},
               PT={f"{a}|{k}": PT[(a, k)] for a in ARMS for k, _ in METRICS},
               deltas={f"{b}-{a}|{k}": NUM[(b, a, k)] for b, a in COMPS for k, _ in METRICS}, fixbreak=FB, nested=NST,
               pairs4={kind: {f"{a}|{b}": PS[("4쌍 (design 2.1)", kind, a, b)] for a, b in PAIRS4} for kind in ("sk", "gate")},
               v12pairs_tot={kind: PS[("v12 pair_table 8쌍", kind, "tot")] for kind in ("sk", "gate")},
               wrong={kind: PS[(kind, "wrong")] for kind in ("sk", "gate")},
               r1=r1, r2=r2, r4=r4, r5=r5, r7=r7ok, r7_detail=r7,
               p0=dict(d_r8_v11=q1["v"], d_r8_r4=q2["v"], d_r4_v11=q3["v"], cond_r8_v11_le0=a_, cond_r8_r4_le_0004=b_,
                       p0_false=p0_false, conclusion=concl, lb_eval=lb))
    log(f"\n== P0 판정 입력 (design 3장, 실행 전 고정. 판정은 S2){' — selftest' if args.selftest else ''}"
        f"{' — quick(bootstrap 100회)' if args.quick else ''} {el()}")
    for nm, q in (("Δ_SK(R8 − V11)", q1), ("Δ_SK(R8 − R4)", q2), ("Δ_SK(R4 − V11) (참고)", q3)):
        log(f"  {nm} {q['v']:+.4f} ({q['v']:+.6f}) | P(Δ>0) {q['p']:.3f} | Δ>0 fold {q['npos']}/5 | 95% 구간 [{q['lo']:+.4f}, {q['hi']:+.4f}] | "
            f"fold별 " + " / ".join(f"{x:+.4f}" for x in q["fd"]))
    log(f"  규칙 항 1: Δ_SK(R8 − V11) ≤ 0 -> {tf(a_)}")
    log(f"  규칙 항 2: Δ_SK(R8 − R4) ≤ +0.004 -> {tf(b_)}")
    log(f"  P0 거짓(중단) = 항 1 그리고 항 2 -> {tf(p0_false)}")
    log(f"  (참고, 3장 마지막 문단) R8 − V11 LB 후보 OOF 조건: SK ≥ +{LB_THR} -> {tf(lb['sk'])}, P ≥ 0.90 -> {tf(lb['p'])}, "
        f"fold ≥ 4/5 -> {tf(lb['fold'])} | G2 Δ̄ > 0·P7 ≥ −0.003은 sim_h25.log")
    log(f"  결론: {concl}")
    log(f"  재현 점검: R1 {ok_s(r1)}, R2 {ok_s(r2)}, R4 {ok_s(r4)}, R5 {ok_s(r5)}, R7 {ok_s(r7ok)} (R3은 sim_h25.log)")
    ok = r1 and r2 and r4 and r5 and r7ok
    if args.selftest:
        zero = all(NUM[(b, a, k)]["v"] == 0 and all(x == 0 for x in NUM[(b, a, k)]["fd"]) and NUM[(b, a, k)]["lo"] == 0 == NUM[(b, a, k)]["hi"]
                   for b, a in COMPS if "S4" not in b for k, _ in METRICS)
        zero &= all(PS[(pn, kind, a, b)]["R8"] == PS[(pn, kind, a, b)]["R4"] == PS[(pn, kind, a, b)]["V11"]
                    for pn, pairs in (("4쌍 (design 2.1)", PAIRS4), ("v12 pair_table 8쌍", V12_PAIRS)) for kind in ("gate", "sk") for a, b in pairs)
        zero &= all(q["chg"] == 0 for q in FB.values()) and NST["R8"]["sk"] == NST["R4"]["sk"] == NST["V11"]["sk"]
        zero &= T["R8"] == T["R4"] == T["V11"]
        log(f"  R6 selftest: R8 − V11·R8 − R4·R4 − V11의 모든 Δ(점 추정·fold별·bootstrap 구간), 쌍 표, 고침/망침, nested, 온도가 "
            f"정확히 0 / 같음 -> {ok_s(zero)}")
        out["r6"] = zero
        ok &= zero
    out["ok"] = ok
    jf = OUT / f"h25_eval{SUFFIX}.json"
    jf.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    log(f"  저장: {rel(jf)}")
    if not ok:
        log(f"{FAIL}: 재현 점검{'·selftest' if args.selftest else ''} 어긋남")
        sys.exit(2)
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
