"""실험 14-H11 OOF 평가 (design.md 4장, 4.1 R1·R7·R8, 5장 사후 P0, 6장, 7장 C1·C4·C5). CPU만, 재학습 없음.
(analysis_v14/H7_matched_pool/h7_eval.py를 복사해 바꿨습니다. 군 이름 M0·M1·Q0 → Y0·Y1·YQ0, 쌍 표 5장 6쌍, 7개 라벨, 손대지 않은 11개 라벨,
 부분 주장, D6. YQ0 OOF가 없으면 YQ0 줄만 "없음"으로 두고 진행.)

군 (n-gram OOF만 다름. DeBERTa = H4 out/v11/H4/ntl_deb_v11h4_oof.npz, LoRA = v9 analysis_v10/oof_v10.npz lora_logits, 모든 군 같음):
  V11 = analysis_v10/oof_v10.npz ng_logits (커널 n-gram), C0 = out/pool/ngram_oof_n5000_bal.npz, C1 = out/v11_H3/A1/ngram_oof_n5000_bal.npz,
  Y0 · Y1 · YQ0 = out/v14/H11/<군>/ngram_oof_n5000_bal.npz. 모두 읽기만.
블렌드·게이트·Sinkhorn은 analysis_v12/H1_blend_w/h1lib.py를 import해서 씁니다(고치지 않음). 군마다 Blend(ng = 그 군)를 새로 만들어
T_ng와 회사별 특화 LR을 그 n-gram으로 다시 계산합니다(v11 노트북과 같음).
  지표 이름(설계 6장): BA0 n-gram 단독(argmax) = 설계 M0, BA1 블렌드 = M1, BA2 게이트 뒤 = M2,
  SK 게이트 뒤 + Sinkhorn(rho 0.35, n_iter 10, damping 0.5, 주 지표).
판 효과 Δ = ½[(Y0 − C0) + (Y1 − C1)], 시드 잡음 = ½[|C1 − C0| + |Y1 − Y0|] (점 추정, bootstrap 매 회, fold별). 진단 D6: YQ0 − Y0, YQ0 − C0.
bootstrap: h4_eval.py BOOT와 같은 표본(프롬프트 150개 단위 1,000회, rng seed 0). 매 회 같은 프롬프트 표본으로 모든 군을 잽니다.
쌍 지표: analysis_v12/pair_table/pair_v10_v11.py의 PAIRS·pair_stats를 옮겨 씀.
C2·C3(G2 test 경로)는 sim_h11.py가 냅니다.

사용: .venv/bin/python -I -W ignore analysis_v14/H11_ystsuji_pool/h11_eval.py [--dir out/v14/H11] [--quick] [--selftest]
      --selftest: Y0 = YQ0 = C0, Y1 = C1 (모든 판 효과 Δ가 정확히 0이어야 함), 저장은 out/v14/H11/selftest/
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

DONE, FAIL = "### H11 평가 끝", "### H11 평가 실패"
T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--dir", default=str(ROOT / "out/v14/H11"))
ap.add_argument("--quick", action="store_true")
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
D3DIR = Path(args.dir)
SAVE = D3DIR / "selftest" if args.selftest else D3DIR
NBOOT = 100 if args.quick else 1000
TOL = 0.0005
K = len(LABELS)
L2I = {l: i for i, l in enumerate(LABELS)}
FABLE = "claude-fable-5"
TARGETS = [FABLE, "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5", "glm-5.3", "glm-5.3-flash"]
PAIRS = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
         ("claude-fable-5", "glm-5.3"), ("gpt-5.6-luna", "gpt-5.6-sol"), ("gemini-3.6-flash", "gemini-3.7-flash"),
         ("gpt-5.6-sol", "gpt-5.6-terra"), ("gpt-5.5", "kimi-k3")]  # pair_v10_v11.py
TPAIRS = [("glm-5.3", "glm-5.3-flash"), (FABLE, "glm-5.3"), (FABLE, "glm-5.3-flash"), ("claude-opus-4-8", "claude-sonnet-5"),
          (FABLE, "claude-opus-4-8"), (FABLE, "claude-sonnet-5")]  # 설계 5장 6쌍 (A, B)
CLAIM = [(FABLE, "glm-5.3"), (FABLE, "glm-5.3-flash")]  # 7장 부분 주장
UNTOUCHED = [l for l in LABELS if l not in TARGETS]
assert len(UNTOUCHED) == 11
NEW = ("Y0", "Y1", "YQ0")
SELF_OF = {"Y0": "C0", "Y1": "C1", "YQ0": "C0"}
NG_PATHS = {"C0": ROOT / "out/pool/ngram_oof_n5000_bal.npz", "C1": ROOT / "out/v11_H3/A1/ngram_oof_n5000_bal.npz",
            **{a: D3DIR / f"{a}/ngram_oof_n5000_bal.npz" for a in NEW}}
METAS = {"C0": ROOT / "out/pool/cache_n5000/meta.json", "C1": ROOT / "out/v11_H3/A1/cache_n5000/meta.json",
         **{a: D3DIR / f"{a}/cache_n5000/meta.json" for a in NEW}}
HAS_YQ = args.selftest or NG_PATHS["YQ0"].exists()
ARMS = ["V11", "C0", "C1", "Y0", "Y1"] + (["YQ0"] if HAS_YQ else [])
V11_REF = dict(BA1=0.6342, BA2=0.6420, SK=0.6446)  # R1 (h4_eval.log H4 줄: M1 / M2 / SK)
V11_M0_NOTE = 0.5016                               # 커널 n-gram 단독 OOF BA (기록만)
R8_REF = dict(C0=0.5012, C1=0.5068)                # R8 (v11-H9 result)
R7_LOG = ROOT / "analysis_v12/pair_table/logs/pair_v10_v11.log"
METRICS = [("BA0", "BA0 n-gram 단독 (M0)"), ("BA1", "BA1 블렌드 (M1)"), ("BA2", "BA2 게이트 뒤 (M2)"), ("SK", "SK 게이트 뒤 + Sinkhorn (주)")]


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
        log("== selftest: Y0 = YQ0 = C0, Y1 = C1 (모든 판 효과 Δ가 정확히 0이어야 함)")
        for a in NEW:
            NG[a] = NG[SELF_OF[a]].copy()
    else:
        for a in NEW:
            if not NG_PATHS[a].exists():
                if a == "YQ0":
                    log(f"YQ0 n-gram: {rel(NG_PATHS[a])} 없음 → YQ0 줄은 '없음' (설계 4장: 판정에 영향 없음)")
                    continue
                log(f"{FAIL}: 평가 입력 없음 {NG_PATHS[a]}")
                sys.exit(2)
            z = np.load(NG_PATHS[a])
            NG[a] = z["oof_ng"]
            log(f"{a} n-gram: {rel(NG_PATHS[a])} | 수정 시각 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(NG_PATHS[a].stat().st_mtime))} | "
                f"풀 {int(z['rows']):,}행 (R0 {int(z['R0']):,})")
    for a, s in NG.items():
        assert s.shape == (N, K) and np.isfinite(s).all(), a
    NONE = "없음 (YQ0 OOF 없음)"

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
            log(f"    {lab:28s} {ci_of(PT[(a, key)], BB[(a, key)])} | fold별 " + " / ".join(f"{x:.4f}" for x in FD[(a, key)]))
    if not HAS_YQ:
        log(f"  [YQ0] {NONE}")
    log(f"\n== 2. 요약 표 (OOF BA; BA0 = M0, BA1 = M1, BA2 = M2) {el()}")
    log("| 군 | " + " | ".join(k for k, _ in METRICS) + " | SK fold별 |")
    log("|---|" + "---:|" * len(METRICS) + "---|")
    for a in ARMS:
        log(f"| {a} | " + " | ".join(f"{PT[(a, k)]:.4f}" for k, _ in METRICS) + " | " + " / ".join(f"{x:.4f}" for x in FD[(a, "SK")]) + " |")
    if not HAS_YQ:
        log("| YQ0 | 없음 | 없음 | 없음 | 없음 | 없음 |")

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
        return 0.5 * ((f("Y0") - f("C0")) + (f("Y1") - f("C1")))

    def noise(f):
        return 0.5 * (abs(f("C1") - f("C0")) + abs(f("Y1") - f("Y0")))

    def diff_stats(dpt, dfold, dboot):
        return dict(v=float(dpt), lo=float(np.percentile(dboot, 2.5)), hi=float(np.percentile(dboot, 97.5)), p=float(np.mean(dboot > 0)),
                    fd=list(map(float, dfold)), npos=int(sum(x > 0 for x in dfold)))

    def fmt_d(q):
        return (f"{q['v']:+.4f} [{q['lo']:+.4f}, {q['hi']:+.4f}] P(Δ>0) {q['p']:.3f} | fold별 " + " / ".join(f"{x:+.4f}" for x in q["fd"])
                + f" | Δ>0 fold {q['npos']}/5")

    NUM = {}
    log(f"\n== 4. 판 효과 Δ = ½[(Y0 − C0) + (Y1 − C1)], 시드 잡음 = ½[|C1 − C0| + |Y1 − Y0|] "
        f"(점 추정 [95% 구간] P(Δ>0) | fold별 Δ | Δ>0 fold 수; 프롬프트 bootstrap {NBOOT}회, seed 0) {el()}")
    for key, lab in METRICS:
        q = NUM[("eff", key)] = diff_stats(eff(lambda a: PT[(a, key)]), eff(lambda a: FD[(a, key)]), eff(lambda a: BB[(a, key)]))
        nz = NUM[("noise", key)] = noise(lambda a: PT[(a, key)])
        log(f"  {lab:28s} 판 효과 Δ {fmt_d(q)} | 시드 잡음 {nz:.4f}")
    COMPS = [("Y0", "C0"), ("Y1", "C1"), ("C1", "C0"), ("Y1", "Y0"), ("YQ0", "Y0"), ("YQ0", "C0"), ("Y0", "V11"), ("C0", "V11")]
    NOTE = {("YQ0", "Y0"): " (D6: 정제 + NIM의 몫, ystsuji가 있을 때)", ("YQ0", "C0"): " (D6)", ("Y0", "V11"): " (D5, 참고)"}
    for bn, an in COMPS:
        log(f"  [{bn} − {an}]{NOTE.get((bn, an), '')}")
        if bn not in ARMS:
            log(f"    {NONE}")
            continue
        for key, lab in METRICS:
            q = NUM[(bn, an, key)] = diff_stats(PT[(bn, key)] - PT[(an, key)], FD[(bn, key)] - FD[(an, key)], BB[(bn, key)] - BB[(an, key)])
            log(f"    {lab:28s}: {fmt_d(q)}")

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
        log(f"\n== 5. 8쌍 표 (v12 pair_table), {lab}: {arr} {el()}")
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
        yq = (lambda d: f"{d['YQ0'] - d['Y0']:+d}") if HAS_YQ else (lambda d: "없음")
        log(f"  판 효과 Δ: 8쌍 합 {eff(lambda a: tot[a]):+.1f} (Y0 − C0 {tot['Y0'] - tot['C0']:+d}, Y1 − C1 {tot['Y1'] - tot['C1']:+d}, YQ0 − Y0 {yq(tot)}) | "
            f"전체 오답 {eff(lambda a: wrong[a]):+.1f} (Y0 − C0 {wrong['Y0'] - wrong['C0']:+d}, Y1 − C1 {wrong['Y1'] - wrong['C1']:+d}, YQ0 − Y0 {yq(wrong)})")

    # ------------------------------------------------------------ 6. 설계 5장 6쌍
    log(f"\n== 6. 설계 5장 6쌍 (쌍 AUC = 두 라벨 정답 행에서 log p(A) − log p(B)로 줄 세운 AUC) {el()}")
    TP = {}
    pairs_ord = [(p, q) for p, q in PAIRS]
    for kind, lab in (("gate", "게이트 뒤"), ("sk", "SK")):
        for a, b in TPAIRS:
            if (a, b) in pairs_ord or (b, a) in pairs_ord:
                key = (a, b) if (a, b) in pairs_ord else (b, a)
                s = PS[(kind, *key)]
                flip = key != (a, b)
            else:
                s = {arm: pair_stats(LP[(arm, kind)].argmax(1), LP[(arm, kind)], a, b) for arm in ARMS}
                flip = False
            log(f"  [{lab}] {a} · {b} | 군 | 상호 오답 (A→B + B→A) | recall {a} | recall {b} | 쌍 AUC")
            vals = {}
            for arm in ARMS:
                mut, ab, ba_, ra, rb, auc = s[arm]
                if flip:
                    ab, ba_, ra, rb, auc = ba_, ab, rb, ra, 1 - auc
                vals[arm] = (mut, ra, rb, auc, ab, ba_)
                log(f"    {arm:4s} | {mut} ({ab} + {ba_}) | {ra:.3f} | {rb:.3f} | {auc:.4f}")
            TP[(kind, a, b)] = vals
            for t, nm in ((0, "상호 오답"), (1, f"recall {a}"), (2, f"recall {b}"), (3, "쌍 AUC")):
                e = eff(lambda x: vals[x][t])
                yqs = f"{vals['YQ0'][t] - vals['Y0'][t]:+.4f}" if HAS_YQ else "없음"
                log(f"    판 효과 Δ {nm}: {e:+.4f} (Y0 − C0 {vals['Y0'][t] - vals['C0'][t]:+.4f}, Y1 − C1 {vals['Y1'][t] - vals['C1'][t]:+.4f}) | "
                    f"시드 잡음 {noise(lambda x: vals[x][t]):.4f} | YQ0 − Y0 {yqs} | Y0 − V11 {vals['Y0'][t] - vals['V11'][t]:+.4f}")
        sm = {arm: sum(TP[(kind, a, b)][arm][0] for a, b in TPAIRS) for arm in ARMS}
        TP[(kind, "sum")] = sm
        log(f"  [{lab}] 6쌍 상호 오답 합: " + " / ".join(f"{arm} {sm[arm]}" for arm in ARMS)
            + f" | 판 효과 Δ {eff(lambda x: sm[x]):+.1f} (Y0 − C0 {sm['Y0'] - sm['C0']:+d}, Y1 − C1 {sm['Y1'] - sm['C1']:+d}) | "
            f"YQ0 − Y0 {(sm['YQ0'] - sm['Y0']) if HAS_YQ else '없음'}")
        cs = {arm: sum(TP[(kind, a, b)][arm][0] for a, b in CLAIM) for arm in ARMS}
        TP[(kind, "claim")] = cs
        log(f"  [{lab}] fable · glm-5.3 + fable · flash 상호 오답 합: " + " / ".join(f"{arm} {cs[arm]}" for arm in ARMS)
            + f" | 판 효과 Δ {eff(lambda x: cs[x]):+.1f} (Y0 − C0 {cs['Y0'] - cs['C0']:+d}, Y1 − C1 {cs['Y1'] - cs['C1']:+d})")

    # 짝 손실 표 (설계 6장, S1 지시, 부 지표): 6쌍마다 두 라벨 recall Δ와 A→B, B→A 오답 수 Δ (판 효과, 시드 짝)
    LOSS = {}
    for kind, lab in (("gate", "게이트 뒤"), ("sk", "SK")):
        log(f"\n== 6b. 짝 손실 표 ({lab}, 부 지표): 판 효과 Δ ½[(Y0 − C0) + (Y1 − C1)] (Y0 − C0 / Y1 − C1) {el()}")
        log("| 쌍 A · B | recall A Δ | recall B Δ | A→B 오답 Δ | B→A 오답 Δ | 상호 오답 Δ |")
        log("|---|---|---|---|---|---|")
        for a, b in TPAIRS:
            vals = TP[(kind, a, b)]
            cellv = lambda t, f: (f"{eff(lambda x: vals[x][t]):{f}} ({vals['Y0'][t] - vals['C0'][t]:{f}} / {vals['Y1'][t] - vals['C1'][t]:{f}})")
            log(f"| {a} · {b} | {cellv(1, '+.3f')} | {cellv(2, '+.3f')} | {cellv(4, '+.1f')} | {cellv(5, '+.1f')} | {cellv(0, '+.1f')} |")
        rk = "SK" if kind == "sk" else "BA2"
        d7 = {l: eff(lambda x: float((R[x][rk][y == L2I[l]] == L2I[l]).mean())) for l in TARGETS}
        up7 = [l for l, v in d7.items() if v > 0]
        dn7 = [l for l, v in d7.items() if v < 0]
        LOSS[kind] = (len(up7), len(dn7), float(sum(d7[l] for l in dn7)), dn7)
        log(f"  [{lab}] 요약: recall이 오른 라벨 {len(up7)}개 / 내린 라벨 {len(dn7)}개 (7개 중, 판 효과 Δ), 내린 라벨 Δ 합 {LOSS[kind][2]:+.4f}"
            + (f" (내린 라벨: " + ", ".join(f"{l} {d7[l]:+.4f}" for l in dn7) + ")" if dn7 else ""))

    # 사후 P0 (설계 5장): n-gram 단독 6쌍 쌍 AUC와 같은 프롬프트 짝 정확도 (v14-H3 5.1과 같은 정의, a = A, b = B)
    PK = pd.Series(pid).astype(str).values
    where = {(PK[r], int(y[r])): r for r in range(N)}
    plist = sorted(set(PK))
    NGP = {}
    log(f"\n  [사후 P0: n-gram 단독, 판정에 안 씀] 쌍 AUC (n-gram 점수 z_A − z_B, A 양성; log p(A) − log p(B)와 순서가 같음) | 같은 프롬프트 짝 정확도 "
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
        yqs = (f"쌍 AUC {NGP[('YQ0', a, b)][0] - NGP[('Y0', a, b)][0]:+.4f}, 짝 정확도 {NGP[('YQ0', a, b)][1] - NGP[('Y0', a, b)][1]:+.4f}"
               if HAS_YQ else "없음")
        log(f"      판 효과 Δ: 쌍 AUC {eff(lambda x: NGP[(x, a, b)][0]):+.4f}, 짝 정확도 {eff(lambda x: NGP[(x, a, b)][1]):+.4f} | YQ0 − Y0: {yqs}")
    ng_auc6 = {arm: float(np.mean([NGP[(arm, a, b)][0] for a, b in TPAIRS])) for arm in ARMS}
    ng_acc6 = {arm: float(np.mean([NGP[(arm, a, b)][1] for a, b in TPAIRS])) for arm in ARMS}
    ng_auc_e, ng_acc_e = eff(lambda x: ng_auc6[x]), eff(lambda x: ng_acc6[x])
    log(f"    6쌍 평균: 쌍 AUC " + " / ".join(f"{arm} {ng_auc6[arm]:.4f}" for arm in ARMS) + f" | 판 효과 Δ {ng_auc_e:+.4f}"
        + (f" | YQ0 − Y0 {ng_auc6['YQ0'] - ng_auc6['Y0']:+.4f}" if HAS_YQ else ""))
    log(f"    6쌍 평균: 짝 정확도 " + " / ".join(f"{arm} {ng_acc6[arm]:.4f}" for arm in ARMS) + f" | 판 효과 Δ {ng_acc_e:+.4f}"
        + (f" | YQ0 − Y0 {ng_acc6['YQ0'] - ng_acc6['Y0']:+.4f}" if HAS_YQ else ""))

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
    log(f"\n== 8. 라벨별 SK recall ({' / '.join(ARMS)}) | 판 효과 Δ | 시드 잡음 | YQ0 − Y0 | (게이트 뒤 판 효과 Δ) {el()}")
    for k, lname in enumerate(LABELS):
        tag = "7개" if lname in TARGETS else "그대로"
        e_sk = eff(lambda a: rc(R[a]["SK"], k))
        e_g = eff(lambda a: rc(R[a]["BA2"], k))
        yqs = f"{rc(R['YQ0']['SK'], k) - rc(R['Y0']['SK'], k):+.3f}" if HAS_YQ else "없음"
        log(f"  {lname:<24} [{tag}] " + " / ".join(f"{rc(R[a]['SK'], k):.3f}" for a in ARMS)
            + f" | {e_sk:+.3f} | {noise(lambda a: rc(R[a]['SK'], k)):.3f} | {yqs} | ({e_g:+.3f})")
    ksu = [L2I[l] for l in UNTOUCHED]
    kst = [L2I[l] for l in TARGETS]
    MU = {key: {a: float(np.mean([rc(R[a][key], k) for k in ksu])) for a in ARMS} for key in ("SK", "BA2")}
    MT = {key: {a: float(np.mean([rc(R[a][key], k) for k in kst])) for a in ARMS} for key in ("SK", "BA2")}
    yq_txt = (lambda mm: f"{mm['YQ0'] - mm['Y0']:+.4f}") if HAS_YQ else (lambda mm: "없음")
    for key, nm in (("SK", "SK"), ("BA2", "게이트 뒤")):
        for lab_, mm in (("손대지 않은 11개 라벨", MU[key]), ("7개 라벨", MT[key])):
            log(f"  {lab_} {nm} recall 평균: " + " / ".join(f"{a} {mm[a]:.4f}" for a in ARMS)
                + f" | 판 효과 Δ {eff(lambda a: mm[a]):+.4f} (Y0 − C0 {mm['Y0'] - mm['C0']:+.4f}, Y1 − C1 {mm['Y1'] - mm['C1']:+.4f}), "
                f"시드 잡음 {noise(lambda a: mm[a]):.4f} | YQ0 − Y0 {yq_txt(mm)}")
    c5v = eff(lambda a: MU["SK"][a])
    fab_e = eff(lambda a: rc(R[a]["SK"], L2I[FABLE]))

    # ------------------------------------------------------------ 9. 진단 D3~D6
    log(f"\n== 9. 진단 (설계 6장, 판정에 쓰지 않음; D1은 h11_add.log·h11_check.log) {el()}")
    log("  D3 표본·fit: 군 | 풀 행 수 | 7개 라벨 행 수 | 행 가중치 (7개) | 특성 수 | train 대 표본 AUC | liblinear 반복 수 | fold별 분 | 최대 메모리 | T_ng")
    for a in ARMS:
        if a == "V11":
            log(f"    V11 | (커널) | | | | | | | | {T[a]['ng']}")
            continue
        src = SELF_OF[a] if (args.selftest and a in NEW) else a
        if not METAS[src].exists():  # out/v11_H3/A1/cache_n5000이 2026-12-03 05:28에 지워짐 (C1 OOF npz는 남음)
            log(f"    {a} | 캐시 meta 없음 ({rel(METAS[src])}, 지워짐) | | | | | | | | {T[a]['ng']}")
            continue
        mt = json.loads(METAS[src].read_text())
        cnt = np.array(mt["counts"])
        r0 = mt.get("R0", mt["rows"])
        w = r0 / K / cnt
        z = np.load(NG_PATHS[src])
        fm = [round(float(x), 1) for x in z["fold_min"]] if "fold_min" in z.files else "-"
        log(f"    {a} | {mt['rows']:,} | {'/'.join(f'{cnt[L2I[l]]:,}' for l in TARGETS)} | {'/'.join(f'{w[L2I[l]]:.4f}' for l in TARGETS)} | "
            f"{mt['n_features']:,} | {mt['drift_auc']:.3f} | {z['n_iter'].tolist() if 'n_iter' in z.files else '-'} | {fm} | "
            f"{float(z['peak_anon_gb']) if 'peak_anon_gb' in z.files else float('nan'):.1f}GB | {T[a]['ng']}")
    if not HAS_YQ:
        log(f"    YQ0 | {NONE}")
    tmask = np.isin(y, kst)
    for an, bn in (("C0", "Y0"), ("C1", "Y1"), ("Y0", "YQ0"), ("C0", "YQ0")):
        if bn not in ARMS:
            log(f"  D4 {an} → {bn}: {NONE}")
            continue
        pa, pb = R[an]["SK"], R[bn]["SK"]
        ch = pa != pb
        log(f"  D4 {an} → {bn} SK 예측이 바뀐 지문 {int(ch.sum())}개 | 고침 {int((ch & (pb == y)).sum())}, 망침 {int((ch & (pa == y)).sum())} | "
            f"그중 정답 7개 라벨: 바뀜 {int((ch & tmask).sum())}, 고침 {int((ch & tmask & (pb == y)).sum())}, 망침 {int((ch & tmask & (pa == y)).sum())}")
    for key in ("SK", "BA2"):
        log(f"  D5 Y0 − V11 (커널 n-gram, 참고) {key}: {fmt_d(NUM[('Y0', 'V11', key)])}")
    for bn, an in (("YQ0", "Y0"), ("YQ0", "C0")):
        for key in ("SK", "BA2"):
            log(f"  D6 {bn} − {an} {key}: " + (fmt_d(NUM[(bn, an, key)]) if HAS_YQ else NONE) + " (Δ̄는 sim_h11.log)")

    SAVE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SAVE / "scores.npz", y=y, ids=D["ids"], **{f"gate_{a}": LP[(a, "gate")] for a in ARMS},
                        **{f"sk_{a}": LP[(a, "sk")] for a in ARMS}, **{f"ng_{a}": NG[a] for a in ARMS})
    log(f"  저장: {rel(SAVE / 'scores.npz')} (gate_<군> 게이트 뒤 점수, sk_<군> SK 점수, ng_<군> n-gram 로짓, y, ids; 군 {ARMS})")

    # ------------------------------------------------------------ 판정 입력
    c1 = NUM[("eff", "SK")]
    c1ok = c1["v"] >= 0.0040 - 1e-12 and c1["p"] >= 0.90 and c1["npos"] >= 4
    d0, d1 = NUM[("Y0", "C0", "SK")]["v"], NUM[("Y1", "C1", "SK")]["v"]
    c4ok = d0 > 0 and d1 > 0
    c5ok = c5v >= -0.005 - 1e-12
    rej = c1["v"] <= 0
    auc_up_ba_not = ng_auc_e > 0 and c1["v"] <= 0
    cs = TP[("sk", "claim")]
    ce = eff(lambda x: cs[x])
    c_d0, c_d1 = cs["Y0"] - cs["C0"], cs["Y1"] - cs["C1"]
    if ce < 0 and c_d0 < 0 and c_d1 < 0:
        part = "지지"
    elif ce >= 0:
        part = "지지 안 됨"
    else:
        part = "불분명"
    log(f"\n== 판정 입력 (design 7장, 실행 전 고정. 판정은 S2){' — selftest' if args.selftest else ''}{' — quick(bootstrap 100회)' if args.quick else ''} {el()}")
    log(f"  P0: p0.json / h11_p0.log '== P0 판정 입력'")
    log(f"  C1 판 효과 Δ_SK {c1['v']:+.4f} ({c1['v']:+.6f}) (기준 ≥ +0.0040) -> {tf(c1['v'] >= 0.0040 - 1e-12)} | P(Δ>0) {c1['p']:.3f} (기준 ≥ 0.90) -> "
        f"{tf(c1['p'] >= 0.90)} | Δ>0 fold {c1['npos']}/5 (기준 ≥ 4) -> {tf(c1['npos'] >= 4)} | 95% 구간 [{c1['lo']:+.4f}, {c1['hi']:+.4f}] | "
        f"시드 잡음 {NUM[('noise', 'SK')]:.4f} | C1 -> {tf(c1ok)}")
    log(f"  C2·C3: sim_h11.log '판정 입력' 줄")
    log(f"  C4 Δ_SK(Y0 − C0) {d0:+.4f} > 0 -> {tf(d0 > 0)} 이고 Δ_SK(Y1 − C1) {d1:+.4f} > 0 -> {tf(d1 > 0)} | C4 -> {tf(c4ok)}")
    log(f"  C5 손대지 않은 11개 라벨 SK recall 평균 판 효과 Δ {c5v:+.4f} ({c5v:+.6f}) (기준 ≥ −0.005) -> {tf(c5ok)}")
    log(f"  (기각 규칙) 판 효과 Δ_SK ≤ 0 -> {tf(rej)} | (C2의 Δ̄ < −0.0020은 sim_h11.log)")
    log(f"  쌍 AUC는 올랐는데 BA가 안 오름 (n-gram 단독 6쌍 평균 쌍 AUC 판 효과 Δ {ng_auc_e:+.4f} > 0 이고 Δ_SK {c1['v']:+.4f} ≤ 0) -> {tf(auc_up_ba_not)}")
    log(f"  부분 주장 'fable-5 · GLM 오답이 준다': fable · glm-5.3 + fable · flash SK 상호 오답 합 판 효과 {ce:+.1f} (< 0 -> {tf(ce < 0)}) | "
        f"Y0 − C0 {c_d0:+d}, Y1 − C1 {c_d1:+d} (두 시드 짝 모두 줄어듦 -> {tf(c_d0 < 0 and c_d1 < 0)}) | -> {part}")
    yqd = NUM.get(("YQ0", "Y0", "SK"))
    yqd_txt = f"{yqd['v']:+.4f}" if yqd else "없음"
    log(f"  꼭 보고: 6쌍 상호 오답 합 게이트 뒤 판 효과 Δ {eff(lambda x: TP[('gate', 'sum')][x]):+.1f}, SK {eff(lambda x: TP[('sk', 'sum')][x]):+.1f} | "
        f"7개 라벨 SK recall 평균 판 효과 Δ {eff(lambda a: MT['SK'][a]):+.4f} | fable-5 SK recall 판 효과 Δ {fab_e:+.4f} | "
        f"YQ0 − Y0 SK {yqd_txt} (m18은 sim_h11.log)")
    log(f"  꼭 보고 (6b 짝 손실 표, SK): recall 오른 라벨 {LOSS['sk'][0]} / 내린 라벨 {LOSS['sk'][1]} (7개 중), 내린 라벨 Δ 합 {LOSS['sk'][2]:+.4f} | "
        f"게이트 뒤: {LOSS['gate'][0]} / {LOSS['gate'][1]}, {LOSS['gate'][2]:+.4f} (m18은 sim_h11.log)")
    log(f"  재현 점검: R1 {'맞음' if r1 else '틀림'}, R8 {'맞음' if r8 else '틀림'}, R7 {'같음' if r7 else '다름'} (기록만)")
    ok = r1 and r8
    if args.selftest:
        zero = all(NUM[("eff", k)]["v"] == 0 and all(x == 0 for x in NUM[("eff", k)]["fd"]) and NUM[("eff", k)]["lo"] == 0 == NUM[("eff", k)]["hi"]
                   for k, _ in METRICS)
        zero &= all(NUM[(bn, an, k)]["v"] == 0 and all(x == 0 for x in NUM[(bn, an, k)]["fd"])
                    for bn, an in (("Y0", "C0"), ("Y1", "C1"), ("YQ0", "Y0"), ("YQ0", "C0")) for k, _ in METRICS)
        zero &= all(PS[(kind, a, b)]["Y0"] == PS[(kind, a, b)]["C0"] == PS[(kind, a, b)]["YQ0"] and PS[(kind, a, b)]["Y1"] == PS[(kind, a, b)]["C1"]
                    for kind in ("gate", "sk") for a, b in PAIRS)
        zero &= all(TP[(kind, a, b)]["Y0"] == TP[(kind, a, b)]["C0"] == TP[(kind, a, b)]["YQ0"] and TP[(kind, a, b)]["Y1"] == TP[(kind, a, b)]["C1"]
                    for kind in ("gate", "sk") for a, b in TPAIRS)
        zero &= all(LOSS[k_][0] == 0 == LOSS[k_][1] for k_ in ("gate", "sk"))
        zero &= c5v == 0 and ng_auc_e == 0 and ng_acc_e == 0 and ce == 0 and fab_e == 0
        log(f"  selftest: 판 효과 Δ(점 추정·fold별·bootstrap 구간), Y0 − C0·Y1 − C1·YQ0 − Y0·YQ0 − C0, 8쌍·6쌍 표, C5, n-gram 6쌍 지표, 부분 주장이 "
            f"정확히 0 / 같음 -> {'맞음' if zero else '틀림'}")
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
