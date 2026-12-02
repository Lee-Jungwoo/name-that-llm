"""실험 14-H7 OOF 평가 (design.md 4장, 4.1 R1·R7·R8, 5장 사후 P0, 6장, 7장 C1·C4·C5). CPU만, 재학습 없음.
(analysis_v14/H3_kimi_pool/h3k_eval.py를 복사해 바꿨습니다. 군 이름 K0·K1·KH0 → M0·M1·Q0, 쌍 표 목표 4쌍, 손대지 않은 13개 라벨.)

군 (n-gram OOF만 다름. DeBERTa = H4 out/v11/H4/ntl_deb_v11h4_oof.npz, LoRA = v9 analysis_v10/oof_v10.npz lora_logits, 모든 군 같음):
  V11 = analysis_v10/oof_v10.npz ng_logits (커널 n-gram), C0 = out/pool/ngram_oof_n5000_bal.npz, C1 = out/v11_H3/A1/ngram_oof_n5000_bal.npz,
  M0 · M1 · Q0 = out/v14/H7/<군>/ngram_oof_n5000_bal.npz. 모두 읽기만.
블렌드·게이트·Sinkhorn은 analysis_v12/H1_blend_w/h1lib.py를 import해서 씁니다(고치지 않음). 군마다 Blend(ng = 그 군)를 새로 만들어
T_ng와 회사별 특화 LR을 그 n-gram으로 다시 계산합니다(v11 노트북과 같음).
  지표 이름(설계 6장): BA0 n-gram 단독(argmax), BA1 블렌드(lora 0.6 / deb 0.2 / ng 0.2), BA2 게이트 뒤,
  SK 게이트 뒤 + Sinkhorn(rho 0.35, n_iter 10, damping 0.5, 주 지표). (설계의 "M0·M1·M2" 지표 = 여기 BA0·BA1·BA2; 군 M0·M1과 헷갈리지 않게 이름만 바꿈)
판 효과 Δ = ½[(M0 − C0) + (M1 − C1)], 시드 잡음 = ½[|C1 − C0| + |M1 − M0|] (점 추정, bootstrap 매 회, fold별). 기제 몫 = M0 − Q0 (참고).
bootstrap: h4_eval.py BOOT와 같은 표본(프롬프트 150개 단위 1,000회, rng seed 0). 매 회 같은 프롬프트 표본으로 모든 군을 잽니다.
쌍 지표: analysis_v12/pair_table/pair_v10_v11.py의 PAIRS·pair_stats를 옮겨 씀.
C2·C3(G2 test 경로)는 sim_h7.py가 냅니다.

사용: .venv/bin/python -I -W ignore analysis_v14/H7_matched_pool/h7_eval.py [--dir out/v14/H7] [--quick] [--selftest]
      --selftest: M0 = Q0 = C0, M1 = C1 (모든 판 효과 Δ가 정확히 0이어야 함), 저장은 out/v14/H7/selftest/
      --quick: bootstrap 100회
"""
import argparse
import json
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "analysis_v12" / "H1_blend_w"))
from h1lib import DEB_PATHS, LABELS, ROOT, W_BASE, Blend, bas, fmt, load_base, load_deb, sinkhorn_balance  # noqa: E402

DONE, FAIL = "### H7 평가 끝", "### H7 평가 실패"
T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--dir", default=str(ROOT / "out/v14/H7"))
ap.add_argument("--quick", action="store_true")
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
D3DIR = Path(args.dir)
SAVE = D3DIR / "selftest" if args.selftest else D3DIR
NBOOT = 100 if args.quick else 1000
TOL = 0.0005
K = len(LABELS)
L2I = {l: i for i, l in enumerate(LABELS)}
TARGETS = ["claude-fable-5", "glm-5.3", "glm-5.3-flash", "gemini-3.7-flash", "gemini-3.8-flash"]
PAIRS = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
         ("claude-fable-5", "glm-5.3"), ("gpt-5.6-luna", "gpt-5.6-sol"), ("gemini-3.6-flash", "gemini-3.7-flash"),
         ("gpt-5.6-sol", "gpt-5.6-terra"), ("gpt-5.5", "kimi-k3")]  # pair_v10_v11.py
TPAIRS = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3"),
          ("claude-fable-5", "glm-5.3-flash")]  # 설계 목표 4쌍 (A, B)
UNTOUCHED13 = [l for l in LABELS if l not in TARGETS]
assert len(UNTOUCHED13) == 13
ARMS = ["V11", "C0", "C1", "M0", "M1", "Q0"]
NEW = ("M0", "M1", "Q0")
SELF_OF = {"M0": "C0", "M1": "C1", "Q0": "C0"}
NG_PATHS = {"C0": ROOT / "out/pool/ngram_oof_n5000_bal.npz", "C1": ROOT / "out/v11_H3/A1/ngram_oof_n5000_bal.npz",
            **{a: D3DIR / f"{a}/ngram_oof_n5000_bal.npz" for a in NEW}}
METAS = {"C0": ROOT / "out/pool/cache_n5000/meta.json", "C1": ROOT / "out/v11_H3/A1/cache_n5000/meta.json",
         **{a: D3DIR / f"{a}/cache_n5000/meta.json" for a in NEW}}
V11_REF = dict(BA1=0.6342, BA2=0.6420, SK=0.6446)  # R1 (h4_eval.log H4 줄: M1 / M2 / SK)
V11_M0_NOTE = 0.5016                               # 커널 n-gram 단독 OOF BA (기록만)
R8_REF = dict(C0=0.5012, C1=0.5068)                # R8 (v11-H9 result)
R7_LOG = ROOT / "analysis_v12/pair_table/logs/pair_v10_v11.log"
METRICS = [("BA0", "BA0 n-gram 단독"), ("BA1", "BA1 블렌드"), ("BA2", "BA2 게이트 뒤"), ("SK", "SK 게이트 뒤 + Sinkhorn (주)")]


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def rel(p):
    p = Path(p)
    return p.relative_to(ROOT) if p.is_relative_to(ROOT) else p


def main():
    D = load_base()
    y, pid, folds = D["y"], D["pid"], D["folds"]
    N = len(y)
    deb = load_deb(DEB_PATHS["H4"], D)
    log(f"DeBERTa (모든 군): {rel(DEB_PATHS['H4'])} | LoRA: analysis_v10/oof_v10.npz lora_logits")
    NG = {"V11": D["ng"]}
    log(f"V11 n-gram: analysis_v10/oof_v10.npz ng_logits (커널 n-gram, 읽기만)")
    for a in ("C0", "C1"):
        NG[a] = np.load(NG_PATHS[a])["oof_ng"]
        log(f"{a} n-gram: {rel(NG_PATHS[a])} (읽기만)")
    if args.selftest:
        log("== selftest: M0 = Q0 = C0, M1 = C1 (모든 판 효과 Δ가 정확히 0이어야 함)")
        for a in NEW:
            NG[a] = NG[SELF_OF[a]].copy()
    else:
        for a in NEW:
            if not NG_PATHS[a].exists():
                log(f"{FAIL}: 평가 입력 없음 {NG_PATHS[a]}")
                sys.exit(2)
            z = np.load(NG_PATHS[a])
            NG[a] = z["oof_ng"]
            log(f"{a} n-gram: {rel(NG_PATHS[a])} | 수정 시각 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(NG_PATHS[a].stat().st_mtime))} | "
                f"풀 {int(z['rows']):,}행 (R0 {int(z['R0']):,})")
    for a, s in NG.items():
        assert s.shape == (N, K) and np.isfinite(s).all(), a

    def fba(yy, pp):
        n = np.bincount(yy, minlength=K).astype(float)
        hit = np.bincount(yy[pp == yy], minlength=K).astype(float)
        m = n > 0
        return float((hit[m] / n[m]).mean())

    # ------------------------------------------------------------ 1. 군별 지표
    R, LP, T = {}, {}, {}
    for a in ARMS:
        b = Blend(NG[a], D["lora"], deb, y, folds)
        G = b.gate(b.blend(W_BASE))
        SKlp = sinkhorn_balance(G)
        LP[(a, "gate")], LP[(a, "sk")] = G, SKlp
        T[a] = b.T
        R[a] = dict(BA0=NG[a].argmax(1), BA1=b.blend(W_BASE).argmax(1), BA2=G.argmax(1), SK=SKlp.argmax(1))
    for a in ARMS:
        for key, _ in METRICS:
            assert abs(fba(y, R[a][key]) - bas(y, R[a][key])) < 1e-12
    ba = lambda pred, idx=slice(None): fba(y[idx], pred[idx])
    per_fold = lambda pred: [ba(pred, bb) for _, bb in folds]
    prompts = np.unique(pid)
    rows_of = {p: np.where(pid == p)[0] for p in prompts}
    rng = np.random.default_rng(0)
    BOOT = [np.concatenate([rows_of[p] for p in rng.choice(prompts, len(prompts))]) for _ in range(NBOOT)]
    PT = {(a, k): ba(R[a][k]) for a in ARMS for k, _ in METRICS}
    FD = {(a, k): np.array(per_fold(R[a][k])) for a in ARMS for k, _ in METRICS}
    BB = {(a, k): np.array([ba(R[a][k], i) for i in BOOT]) for a in ARMS for k, _ in METRICS}
    log(f"  bootstrap {NBOOT}회 (프롬프트 {len(prompts)}개 단위, seed 0) 끝 {el()}")

    def ci_of(v, d):
        return f"{v:.4f} [{np.percentile(d, 2.5):.4f}, {np.percentile(d, 97.5):.4f}]"

    log(f"\n== 1. 군별 OOF BA (n = {N}, 블렌드 {fmt(W_BASE)}, 회사 게이트, DeBERTa H4, 95% 구간은 프롬프트 bootstrap) {el()}")
    for a in ARMS:
        log(f"  [{a}] 온도 {T[a]}")
        for key, lab in METRICS:
            log(f"    {lab:24s} {ci_of(PT[(a, key)], BB[(a, key)])} | fold별 " + " / ".join(f"{x:.4f}" for x in FD[(a, key)]))
    log(f"\n== 2. 요약 표 (OOF BA) {el()}")
    log("| 군 | " + " | ".join(k for k, _ in METRICS) + " | SK fold별 |")
    log("|---|" + "---:|" * len(METRICS) + "---|")
    for a in ARMS:
        log(f"| {a} | " + " | ".join(f"{PT[(a, k)]:.4f}" for k, _ in METRICS) + " | " + " / ".join(f"{x:.4f}" for x in FD[(a, "SK")]) + " |")

    # ------------------------------------------------------------ 3. 재현 점검 R1, R8
    log(f"\n== 3. 재현 점검 R1 (V11, h4_eval.log H4 줄) / R8 (C0·C1 n-gram 단독, v11-H9 result), 허용 ±{TOL}")
    r1 = r8 = True
    for key, ref in V11_REF.items():
        v = PT[("V11", key)]
        okk = abs(v - ref) <= TOL
        r1 &= okk
        log(f"  R1 V11 {key}: {v:.4f} (기대 {ref}) {'맞음' if okk else '틀림'}")
    log(f"  (기록) V11 BA0 커널 n-gram 단독 {PT[('V11', 'BA0')]:.4f} (H3 설계 4장 {V11_M0_NOTE})")
    for a, ref in R8_REF.items():
        v = PT[(a, "BA0")]
        okk = abs(v - ref) <= TOL
        r8 &= okk
        log(f"  R8 {a} BA0: {v:.4f} (기대 {ref}) {'맞음' if okk else '틀림'}")
    d_ng = float(np.abs(NG["C0"] - NG["V11"]).max())
    log(f"  (기록) C0 대 V11 n-gram 로짓 최대 절대 차이 {d_ng:.4f}, argmax 다른 행 {int((R['C0']['BA0'] != R['V11']['BA0']).sum())} (H3 설계 4장 0.0205 / 10)")
    log(f"  R1 -> {'맞음' if r1 else '틀림'} | R8 -> {'맞음' if r8 else '틀림'}")

    # ------------------------------------------------------------ 4. 판 효과
    def eff(f):
        return 0.5 * ((f("M0") - f("C0")) + (f("M1") - f("C1")))

    def noise(f):
        return 0.5 * (abs(f("C1") - f("C0")) + abs(f("M1") - f("M0")))

    def diff_stats(dpt, dfold, dboot):
        return dict(v=float(dpt), lo=float(np.percentile(dboot, 2.5)), hi=float(np.percentile(dboot, 97.5)), p=float(np.mean(dboot > 0)),
                    fd=list(map(float, dfold)), npos=int(sum(x > 0 for x in dfold)))

    def fmt_d(q):
        return (f"{q['v']:+.4f} [{q['lo']:+.4f}, {q['hi']:+.4f}] P(Δ>0) {q['p']:.3f} | fold별 " + " / ".join(f"{x:+.4f}" for x in q["fd"])
                + f" | Δ>0 fold {q['npos']}/5")

    NUM = {}
    log(f"\n== 4. 판 효과 Δ = ½[(M0 − C0) + (M1 − C1)], 시드 잡음 = ½[|C1 − C0| + |M1 − M0|] "
        f"(점 추정 [95% 구간] P(Δ>0) | fold별 Δ | Δ>0 fold 수; 프롬프트 bootstrap {NBOOT}회, seed 0) {el()}")
    for key, lab in METRICS:
        q = NUM[("eff", key)] = diff_stats(eff(lambda a: PT[(a, key)]), eff(lambda a: FD[(a, key)]), eff(lambda a: BB[(a, key)]))
        nz = NUM[("noise", key)] = noise(lambda a: PT[(a, key)])
        log(f"  {lab:24s} 판 효과 Δ {fmt_d(q)} | 시드 잡음 {nz:.4f}")
    COMPS = [("M0", "C0"), ("M1", "C1"), ("C1", "C0"), ("M1", "M0"), ("M0", "Q0"), ("Q0", "C0"), ("M0", "V11"), ("C0", "V11")]
    for bn, an in COMPS:
        log(f"  [{bn} − {an}]{' (기제 몫: 짝 우선 추출만)' if (bn, an) == ('M0', 'Q0') else ' (정제 + NIM 몫)' if (bn, an) == ('Q0', 'C0') else ''}")
        for key, lab in METRICS:
            q = NUM[(bn, an, key)] = diff_stats(PT[(bn, key)] - PT[(an, key)], FD[(bn, key)] - FD[(an, key)], BB[(bn, key)] - BB[(an, key)])
            log(f"    {lab:24s}: {fmt_d(q)}")

    # ------------------------------------------------------------ 5. 쌍 표
    def pair_stats(p, lp, a, b):  # pair_v10_v11.py와 같음
        ia, ib = L2I[a], L2I[b]
        ab, ba_ = int(((y == ia) & (p == ib)).sum()), int(((y == ib) & (p == ia)).sum())
        ra, rb = (p[y == ia] == ia).mean(), (p[y == ib] == ib).mean()
        m = np.isin(y, [ia, ib])
        auc = roc_auc_score(y[m] == ia, lp[m, ia] - lp[m, ib])
        return ab + ba_, ab, ba_, ra, rb, auc

    PS = {}
    arr = " → ".join(ARMS)
    for kind, lab in (("gate", "게이트 뒤"), ("sk", "SK (게이트 뒤 + Sinkhorn)")):
        log(f"\n== 5. 8쌍 표, {lab}: {arr} {el()}")
        log("| 쌍 | 상호 오답 | A→B / B→A | recall A | recall B | 쌍 AUC |")
        log("|---|---|---|---|---|---|")
        for a, b in PAIRS:
            s = {arm: pair_stats(LP[(arm, kind)].argmax(1), LP[(arm, kind)], a, b) for arm in ARMS}
            PS[(kind, a, b)] = s
            j = lambda t, f: " → ".join(f.format(s[arm][t]) for arm in ARMS)
            log(f"| {a} · {b} | {j(0, '{}')} | " + " → ".join(f"{s[arm][1]}/{s[arm][2]}" for arm in ARMS)
                + f" | {j(3, '{:.3f}')} | {j(4, '{:.3f}')} | {j(5, '{:.3f}')} |")
        tot = {arm: sum(PS[(kind, a, b)][arm][0] for a, b in PAIRS) for arm in ARMS}
        wrong = {arm: int((LP[(arm, kind)].argmax(1) != y).sum()) for arm in ARMS}
        log(f"쌍 8개 상호 오답 합 {' → '.join(str(tot[a]) for a in ARMS)} | 전체 오답 {' → '.join(str(wrong[a]) for a in ARMS)} | "
            f"전체 BA {' → '.join(f'{ba(LP[(a, kind)].argmax(1)):.4f}' for a in ARMS)}")
        PS[(kind, "tot")], PS[(kind, "wrong")] = tot, wrong
        e_tot = eff(lambda a: tot[a])
        e_wr = eff(lambda a: wrong[a])
        log(f"  판 효과 Δ: 8쌍 합 {e_tot:+.1f} (M0 − C0 {tot['M0'] - tot['C0']:+d}, M1 − C1 {tot['M1'] - tot['C1']:+d}, M0 − Q0 {tot['M0'] - tot['Q0']:+d}) | "
            f"전체 오답 {e_wr:+.1f} (M0 − C0 {wrong['M0'] - wrong['C0']:+d}, M1 − C1 {wrong['M1'] - wrong['C1']:+d}, M0 − Q0 {wrong['M0'] - wrong['Q0']:+d})")

    # ------------------------------------------------------------ 6. 목표 4쌍
    log(f"\n== 6. 목표 4쌍 (쌍 AUC = 두 라벨 정답 행에서 log p(A) − log p(B)로 줄 세운 AUC) {el()}")
    TP = {}
    for kind, lab in (("gate", "게이트 뒤"), ("sk", "SK")):
        for a, b in TPAIRS:
            key = (a, b) if (a, b) in [(p, q) for p, q in PAIRS] else (b, a)
            s = PS[(kind, *key)]
            flip = key != (a, b)
            log(f"  [{lab}] {a} · {b} | 군 | 상호 오답 (A→B + B→A) | recall {a} | recall {b} | 쌍 AUC")
            vals = {}
            for arm in ARMS:
                mut, ab, ba_, ra, rb, auc = s[arm]
                if flip:
                    ab, ba_, ra, rb, auc = ba_, ab, rb, ra, 1 - auc
                vals[arm] = (mut, ra, rb, auc)
                log(f"    {arm:4s} | {mut} ({ab} + {ba_}) | {ra:.3f} | {rb:.3f} | {auc:.4f}")
            TP[(kind, a, b)] = vals
            for t, nm in ((0, "상호 오답"), (1, f"recall {a}"), (2, f"recall {b}"), (3, "쌍 AUC")):
                e = eff(lambda x: vals[x][t])
                log(f"    판 효과 Δ {nm}: {e:+.4f} (M0 − C0 {vals['M0'][t] - vals['C0'][t]:+.4f}, M1 − C1 {vals['M1'][t] - vals['C1'][t]:+.4f}) | "
                    f"시드 잡음 {noise(lambda x: vals[x][t]):.4f} | M0 − Q0 {vals['M0'][t] - vals['Q0'][t]:+.4f} | M0 − V11 {vals['M0'][t] - vals['V11'][t]:+.4f}")
        sm = {arm: sum(TP[(kind, a, b)][arm][0] for a, b in TPAIRS) for arm in ARMS}
        TP[(kind, "sum")] = sm
        log(f"  [{lab}] 목표 4쌍 상호 오답 합: " + " / ".join(f"{arm} {sm[arm]}" for arm in ARMS)
            + f" | 판 효과 Δ {eff(lambda x: sm[x]):+.1f} (M0 − C0 {sm['M0'] - sm['C0']:+d}, M1 − C1 {sm['M1'] - sm['C1']:+d}) | M0 − Q0 {sm['M0'] - sm['Q0']:+d}")

    # 사후 P0 (설계 5장): n-gram 단독 4쌍 쌍 AUC와 같은 프롬프트 짝 정확도 (v14-H3 5.1과 같은 정의, a = A, b = B)
    PK = pd.Series(pid).astype(str).values
    where = {(PK[r], int(y[r])): r for r in range(N)}
    plist = sorted(set(PK))
    NGP = {}
    log(f"\n  [사후 P0: n-gram 단독] 쌍 AUC (n-gram 점수 z_A − z_B, A 양성; log p(A) − log p(B)와 순서가 같음) | 같은 프롬프트 짝 정확도 "
        f"(s = (z_A[A 행] − z_B[A 행]) − (z_A[B 행] − z_B[B 행]) > 0인 비율) | recall A / B (단독 argmax)")
    for a, b in TPAIRS:
        ia, ib = L2I[a], L2I[b]
        prs = [(where[(p, ia)], where[(p, ib)]) for p in plist if (p, ia) in where and (p, ib) in where]
        ra_, rb_ = np.array([t[0] for t in prs]), np.array([t[1] for t in prs])
        mk = np.isin(y, [ia, ib])
        log(f"    {a} · {b} (짝 {len(prs)}개)")
        for arm in ARMS:
            z = NG[arm]
            s_ = (z[ra_, ia] - z[ra_, ib]) - (z[rb_, ia] - z[rb_, ib])
            auc = roc_auc_score(y[mk] == ia, z[mk, ia] - z[mk, ib])
            acc = float((s_ > 0).mean())
            NGP[(arm, a, b)] = (auc, acc)
            log(f"      {arm:4s} | {auc:.4f} | {acc:.4f} | {(R[arm]['BA0'][y == ia] == ia).mean():.3f} / {(R[arm]['BA0'][y == ib] == ib).mean():.3f}")
        log(f"      판 효과 Δ: 쌍 AUC {eff(lambda x: NGP[(x, a, b)][0]):+.4f}, 짝 정확도 {eff(lambda x: NGP[(x, a, b)][1]):+.4f} | "
            f"M0 − Q0: 쌍 AUC {NGP[('M0', a, b)][0] - NGP[('Q0', a, b)][0]:+.4f}, 짝 정확도 {NGP[('M0', a, b)][1] - NGP[('Q0', a, b)][1]:+.4f}")
    ng_auc4 = {arm: float(np.mean([NGP[(arm, a, b)][0] for a, b in TPAIRS])) for arm in ARMS}
    ng_acc4 = {arm: float(np.mean([NGP[(arm, a, b)][1] for a, b in TPAIRS])) for arm in ARMS}
    ng_auc_e, ng_acc_e = eff(lambda x: ng_auc4[x]), eff(lambda x: ng_acc4[x])
    log(f"    4쌍 평균: 쌍 AUC " + " / ".join(f"{arm} {ng_auc4[arm]:.4f}" for arm in ARMS) + f" | 판 효과 Δ {ng_auc_e:+.4f} | M0 − Q0 {ng_auc4['M0'] - ng_auc4['Q0']:+.4f}")
    log(f"    4쌍 평균: 짝 정확도 " + " / ".join(f"{arm} {ng_acc4[arm]:.4f}" for arm in ARMS) + f" | 판 효과 Δ {ng_acc_e:+.4f} | M0 − Q0 {ng_acc4['M0'] - ng_acc4['Q0']:+.4f}")

    # ------------------------------------------------------------ 7. R7
    log(f"\n== 7. 재현 점검 R7 (V11 게이트 뒤 8쌍 줄 = {rel(R7_LOG)} 'v11 게이트 뒤', 기록만)")
    txt = R7_LOG.read_text(encoding="utf-8")
    sec = txt.split("== v10 게이트 뒤 → v11 게이트 뒤")[1].split("\n== ")[0]
    good = True
    for a, b in PAIRS:
        m = re.search(rf"\| {re.escape(a)} · {re.escape(b)} \| \d+ → (\d+) \([+-]?\d+\) \| \d+/\d+ → (\d+)/(\d+) \| [\d.]+ → ([\d.]+) \| "
                      rf"[\d.]+ → ([\d.]+) \| [\d.]+ → ([\d.]+)", sec)
        s = PS[("gate", a, b)]["V11"]
        mine = (s[0], s[1], s[2], f"{s[3]:.3f}", f"{s[4]:.3f}", f"{s[5]:.3f}")
        ref = (int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4), m.group(5), m.group(6)) if m else None
        good &= ref == mine
        if ref != mine:
            log(f"  {a} · {b}: 내 값 {mine} / 로그 {ref} -> 다름")
    mt = re.search(r"쌍 8개 상호 오답 합 \d+ → (\d+) \| 전체 오답 \d+ → (\d+)", sec)
    r7 = good and bool(mt) and (int(mt.group(1)), int(mt.group(2))) == (PS[("gate", "tot")]["V11"], PS[("gate", "wrong")]["V11"])
    log(f"  8쌍 줄 {'같음' if good else '다름'} | 합 {PS[('gate', 'tot')]['V11']} (로그 {mt.group(1) if mt else None}, 기대 418), "
        f"전체 오답 {PS[('gate', 'wrong')]['V11']} (로그 {mt.group(2) if mt else None}, 기대 966) -> R7 {'같음' if r7 else '다름'} (기록만)")

    # ------------------------------------------------------------ 8. 라벨별 recall
    rc = lambda pr, k: float((pr[y == k] == k).mean())
    log(f"\n== 8. 라벨별 SK recall ({' / '.join(ARMS)}) | 판 효과 Δ | 시드 잡음 | M0 − Q0 | (게이트 뒤 판 효과 Δ) {el()}")
    for k, lname in enumerate(LABELS):
        tag = "목표" if lname in TARGETS else "그대로"
        e_sk = eff(lambda a: rc(R[a]["SK"], k))
        e_g = eff(lambda a: rc(R[a]["BA2"], k))
        log(f"  {lname:<24} [{tag}] " + " / ".join(f"{rc(R[a]['SK'], k):.3f}" for a in ARMS)
            + f" | {e_sk:+.3f} | {noise(lambda a: rc(R[a]['SK'], k)):.3f} | {rc(R['M0']['SK'], k) - rc(R['Q0']['SK'], k):+.3f} | ({e_g:+.3f})")
    ks13 = [L2I[l] for l in UNTOUCHED13]
    kst = [L2I[l] for l in TARGETS]
    M13 = {key: {a: float(np.mean([rc(R[a][key], k) for k in ks13])) for a in ARMS} for key in ("SK", "BA2")}
    MT5 = {key: {a: float(np.mean([rc(R[a][key], k) for k in kst])) for a in ARMS} for key in ("SK", "BA2")}
    for key, nm in (("SK", "SK"), ("BA2", "게이트 뒤")):
        for lab_, mm in (("손대지 않은 13개 라벨", M13[key]), ("목표 5개 라벨", MT5[key])):
            log(f"  {lab_} {nm} recall 평균: " + " / ".join(f"{a} {mm[a]:.4f}" for a in ARMS)
                + f" | 판 효과 Δ {eff(lambda a: mm[a]):+.4f} (M0 − C0 {mm['M0'] - mm['C0']:+.4f}, M1 − C1 {mm['M1'] - mm['C1']:+.4f}), "
                f"시드 잡음 {noise(lambda a: mm[a]):.4f} | M0 − Q0 {mm['M0'] - mm['Q0']:+.4f}")
    c5v = eff(lambda a: M13["SK"][a])

    # ------------------------------------------------------------ 9. 진단 D3~D5
    log(f"\n== 9. 진단 (설계 6장, 판정에 쓰지 않음; D1은 h7_cand.log·h7_check.log) {el()}")
    log("  D3 표본·fit: 군 | 풀 행 수 | 목표 5개 라벨 행 수 | 행 가중치 (목표 5개) | 특성 수 | train 대 표본 AUC | liblinear 반복 수 | fold별 분 | 최대 메모리 | T_ng")
    for a in ARMS:
        if a == "V11":
            log(f"    V11 | (커널) | | | | | | | | {T[a]['ng']}")
            continue
        src = SELF_OF[a] if (args.selftest and a in NEW) else a
        mt = json.loads(METAS[src].read_text())
        cnt = np.array(mt["counts"])
        r0 = mt.get("R0", mt["rows"])
        w = r0 / K / cnt
        z = np.load(NG_PATHS[src])
        fm = [round(float(x), 1) for x in z["fold_min"]] if "fold_min" in z.files else "-"
        log(f"    {a} | {mt['rows']:,} | {'/'.join(f'{cnt[L2I[l]]:,}' for l in TARGETS)} | {'/'.join(f'{w[L2I[l]]:.4f}' for l in TARGETS)} | "
            f"{mt['n_features']:,} | {mt['drift_auc']:.3f} | {z['n_iter'].tolist() if 'n_iter' in z.files else '-'} | {fm} | "
            f"{float(z['peak_anon_gb']) if 'peak_anon_gb' in z.files else float('nan'):.1f}GB | {T[a]['ng']}")
    tmask = np.isin(y, kst)
    for an, bn in (("C0", "M0"), ("C1", "M1"), ("Q0", "M0"), ("C0", "Q0")):
        pa, pb = R[an]["SK"], R[bn]["SK"]
        ch = pa != pb
        log(f"  D4 {an} → {bn} SK 예측이 바뀐 지문 {int(ch.sum())}개 | 고침 {int((ch & (pb == y)).sum())}, 망침 {int((ch & (pa == y)).sum())} | "
            f"그중 정답 목표 5개 라벨: 바뀜 {int((ch & tmask).sum())}, 고침 {int((ch & tmask & (pb == y)).sum())}, 망침 {int((ch & tmask & (pa == y)).sum())}")
    for key in ("SK", "BA2"):
        q = NUM[("M0", "V11", key)]
        log(f"  D5 M0 − V11 (커널 n-gram, 참고) {key}: {fmt_d(q)}")

    SAVE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SAVE / "scores.npz", y=y, ids=D["ids"], **{f"gate_{a}": LP[(a, "gate")] for a in ARMS},
                        **{f"sk_{a}": LP[(a, "sk")] for a in ARMS}, **{f"ng_{a}": NG[a] for a in ARMS})
    log(f"  저장: {rel(SAVE / 'scores.npz')} (gate_<군> 게이트 뒤 점수, sk_<군> SK 점수, ng_<군> n-gram 로짓, y, ids)")

    # ------------------------------------------------------------ 판정 입력
    c1 = NUM[("eff", "SK")]
    c1ok = c1["v"] >= 0.0040 - 1e-12 and c1["p"] >= 0.90 and c1["npos"] >= 4
    d0, d1 = NUM[("M0", "C0", "SK")]["v"], NUM[("M1", "C1", "SK")]["v"]
    c4ok = d0 > 0 and d1 > 0
    c5ok = c5v >= -0.005 - 1e-12
    rej = c1["v"] <= 0
    auc_up_ba_not = ng_auc_e > 0 and c1["v"] <= 0
    mq = NUM[("M0", "Q0", "SK")]["v"]
    msum = TP[("sk", "sum")]
    if mq > 0 and msum["M0"] < msum["Q0"]:
        part = "지지"
    elif mq <= 0 and msum["M0"] >= msum["Q0"]:
        part = "지지 안 됨"
    else:
        part = "불분명"
    log(f"\n== 판정 입력 (design 7장, 실행 전 고정. 판정은 S2){' — selftest' if args.selftest else ''}{' — quick(bootstrap 100회)' if args.quick else ''} {el()}")
    log(f"  P0: p0.json / h7_p0.log '== P0 판정 입력'")
    log(f"  C1 판 효과 Δ_SK {c1['v']:+.4f} ({c1['v']:+.6f}) (기준 ≥ +0.0040) -> {tf(c1['v'] >= 0.0040 - 1e-12)} | P(Δ>0) {c1['p']:.3f} (기준 ≥ 0.90) -> "
        f"{tf(c1['p'] >= 0.90)} | Δ>0 fold {c1['npos']}/5 (기준 ≥ 4) -> {tf(c1['npos'] >= 4)} | 95% 구간 [{c1['lo']:+.4f}, {c1['hi']:+.4f}] | "
        f"시드 잡음 {NUM[('noise', 'SK')]:.4f} | C1 -> {tf(c1ok)}")
    log(f"  C2·C3: sim_h7.log '판정 입력' 줄")
    log(f"  C4 Δ_SK(M0 − C0) {d0:+.4f} > 0 -> {tf(d0 > 0)} 이고 Δ_SK(M1 − C1) {d1:+.4f} > 0 -> {tf(d1 > 0)} | C4 -> {tf(c4ok)}")
    log(f"  C5 손대지 않은 13개 라벨 SK recall 평균 판 효과 Δ {c5v:+.4f} ({c5v:+.6f}) (기준 ≥ −0.005) -> {tf(c5ok)}")
    log(f"  (기각 규칙) 판 효과 Δ_SK ≤ 0 -> {tf(rej)} | (C2의 Δ̄ < −0.0020은 sim_h7.log)")
    log(f"  쌍 AUC는 올랐는데 BA가 안 오름 (n-gram 단독 4쌍 평균 쌍 AUC 판 효과 Δ {ng_auc_e:+.4f} > 0 이고 Δ_SK {c1['v']:+.4f} ≤ 0) -> {tf(auc_up_ba_not)}")
    log(f"  부분 주장 '짝 추출 자체가 도움': M0 − Q0 SK {mq:+.4f} (> 0 -> {tf(mq > 0)}) 그리고 목표 4쌍 상호 오답 합(SK) M0 {msum['M0']} < Q0 {msum['Q0']} "
        f"-> {tf(msum['M0'] < msum['Q0'])} | -> {part}")
    log(f"  꼭 보고: 목표 4쌍 상호 오답 합 게이트 뒤 판 효과 Δ {eff(lambda x: TP[('gate', 'sum')][x]):+.1f}, SK {eff(lambda x: msum[x]):+.1f} | "
        f"목표 5개 라벨 SK recall 평균 판 효과 Δ {eff(lambda a: MT5['SK'][a]):+.4f} | M0 − Q0: SK {mq:+.4f}, 4쌍 상호 오답 합(SK) {msum['M0'] - msum['Q0']:+d} "
        f"(m18은 sim_h7.log)")
    log(f"  재현 점검: R1 {'맞음' if r1 else '틀림'}, R8 {'맞음' if r8 else '틀림'}, R7 {'같음' if r7 else '다름'} (기록만)")
    ok = r1 and r8
    if args.selftest:
        zero = all(NUM[("eff", k)]["v"] == 0 and all(x == 0 for x in NUM[("eff", k)]["fd"]) and NUM[("eff", k)]["lo"] == 0 == NUM[("eff", k)]["hi"]
                   for k, _ in METRICS)
        zero &= all(NUM[(bn, an, k)]["v"] == 0 and all(x == 0 for x in NUM[(bn, an, k)]["fd"])
                    for bn, an in (("M0", "C0"), ("M1", "C1"), ("M0", "Q0"), ("Q0", "C0")) for k, _ in METRICS)
        zero &= all(PS[(kind, a, b)]["M0"] == PS[(kind, a, b)]["C0"] == PS[(kind, a, b)]["Q0"] and PS[(kind, a, b)]["M1"] == PS[(kind, a, b)]["C1"]
                    for kind in ("gate", "sk") for a, b in PAIRS)
        zero &= c5v == 0 and ng_auc_e == 0 and ng_acc_e == 0 and mq == 0 and msum["M0"] == msum["Q0"]
        log(f"  selftest: 판 효과 Δ(점 추정·fold별·bootstrap 구간), M0 − C0·M1 − C1·M0 − Q0·Q0 − C0, 8쌍 표, C5, n-gram 4쌍 지표가 정확히 0 / 같음 -> "
            f"{'맞음' if zero else '틀림'}")
        ok &= zero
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
