"""실험 14-H18 부 셀 OOF 평가 (design.md 4.2절 군, 6장 지표, 6.3절 R1·R2·R5, 7.2절 PC1·PC4·PC5·PC6, 8장 부 셀 보고 항목). CPU만, 재학습 없음.
(analysis_v14/H15_charlm/h15p_eval.py(그 위 H10 h10_eval.py)를 복사해 z 자리만 구문 SVC 점수 차로 바꾸고(H15P → H18P, H15Ps → H18Ps, D4P·NGP 그대로),
 재현 점검 이름(H10의 R4·R5·R6 -> 설계 6.3절 R5)과 판정 이름(C -> PC)만 바꿨습니다. 원본은 고치지 않았습니다.
 H10 전문가 산출 out/v14/H10/은 읽지 않습니다.)

군 (G = V11 게이트 뒤 log 확률 하나. 게이트 특화 LR 입력 ng·4B·deb는 V11 그대로):
  V11   G 그대로                                                                       (기준)
  H18P  redistribute(G, 4쌍 z = oof_a − oof_b (구문 SVC 점수 차, ntl_syntax_v14h18_oof.npz oof), β 0.5)   판정군
  H18Ps 같은 식, H18s 점수 (oof_s, 프롬프트 80% 표본, rng 1)                                   데이터 잡음 대조
  D4P   redistribute(G, v4 4B(analysis_v4/oof_v4.npz lora_oof) 로짓 a − b, β 0.5)              블렌드 밖 모델 대조
  NGP   redistribute(G, v11 n-gram v8(analysis_v10/oof_v10.npz ng_logits) 로짓 a − b, β 0.5)    같은 틀의 n-gram 대조
T_e는 군·쌍마다 h18plib.pair_T(정답 쌍 안 지문에서 이진 NLL 최소). 재분배 함수는 s2_ref.py(H9·H10)와 같은 h18plib.redistribute.
지표: M2 게이트 뒤(재분배 뒤) argmax, SK = sinkhorn_balance(G′)(ρ 0.35, 10회, damping 0.5, 2,699행) argmax(주 지표).
bootstrap: 프롬프트 150개 단위 1,000회, rng seed 0. 8쌍 지표는 analysis_v12/pair_table/pair_v10_v11.py의 PAIRS·pair_stats를 옮겨 씀.
PC2·PC3(G2 test 경로)는 sim_h18p.py. 판정 숫자는 out/v14/H18/h18p_eval[_selftest].json에도 씁니다(sim_h18p.py가 종합 줄에 씀).

사용: .venv/bin/python -I -W ignore analysis_v14/H18_syntax_ngram/h18p_eval.py [--oof <npz>]
      --selftest: H18P·H18Ps z 자리에 v9 4B 로짓(analysis_v10/oof_v10.npz lora_logits) a − b를 넣은 가짜 입력 (설계 6.3절 R1·R2·R5)
"""
import argparse
import json
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "analysis_v12/H1_blend_w"))
sys.path.insert(0, str(HERE))
from h1lib import DEB_PATHS, LABELS, ROOT, W_BASE, Blend, bas, load_base, load_deb, sinkhorn_balance  # noqa: E402
from h18plib import BETA, PAIRS as EXP, OOF_PATH, TARGET5, ab, branch_z, load_syn_oof, make_zmap, redistribute, redistribute_prob, top2  # noqa: E402

DONE, FAIL = "### H18P 평가 끝", "### H18 실패"
T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--oof", default=str(OOF_PATH))
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--json", default="", help="판정 숫자 JSON 경로 (기본: out/v14/H18/<이름>[_selftest].json)")
args = ap.parse_args()
TOL = 0.0005
K = len(LABELS)
L2I = {l: i for i, l in enumerate(LABELS)}
NAMES = list(EXP)  # gem, glm, fg53, fgfl
PAIRS = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
         ("claude-fable-5", "glm-5.3"), ("gpt-5.6-luna", "gpt-5.6-sol"), ("gemini-3.6-flash", "gemini-3.7-flash"),
         ("gpt-5.6-sol", "gpt-5.6-terra"), ("gpt-5.5", "kimi-k3")]  # pair_v10_v11.py
V11_REF = dict(LORA=0.6072, M1=0.6342, M2=0.6420, SK=0.6446)  # 설계 6.3절 R1
# 설계 6.3절 R5: D4P 4쌍 게이트 뒤 / SK, NGP 4쌍 게이트 뒤 / SK, gem A / S, V11 쌍 안 정확도·쌍 AUC (+ H10 설계 2.2절 gem 값)
R4_REF = dict(M2=0.6457, SK=0.6472, SK_gem=0.6461, acc_gem=0.6698)  # R5 D4P
R5_REF = (226, 215, 0.6465, 0.6913)  # R5 gem
R6_REF = dict(M2=0.6416, SK=0.6446, acc_gem=0.6233)  # R5 NGP
BGRID = [0.0, 0.25, 0.5, 0.75, 1.0]  # 참고 (설계 7장)
JSON_OUT = Path(args.json) if args.json else ROOT / ("out/v14/H18/h18p_eval_selftest.json" if args.selftest else "out/v14/H18/h18p_eval.json")


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def main():
    D = load_base()
    y, fold, pid, folds = D["y"], D["fold"], D["pid"], D["folds"]
    N = len(y)
    deb = load_deb(DEB_PATHS["H4"], D)
    v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    assert (v4["y"] == y).all() and (v4["fold"] == fold).all()
    b = Blend(D["ng"], D["lora"], deb, y, folds)  # V11 (h1lib, 기본 lsm)
    BL = b.blend(W_BASE)
    G = b.gate(BL)
    log(f"== 0. 입력 {el()}")
    log(f"  n-gram·4B(v9): analysis_v10/oof_v10.npz | DeBERTa: {DEB_PATHS['H4']} | 지문 {N}개, 프롬프트 {len(np.unique(pid))}개 | β {BETA}")
    Z = {}  # 키: 군 -> {쌍: z}
    if args.selftest:
        for arm in ("H18P", "H18Ps"):
            Z[arm] = {n: branch_z(D["lora"], n) for n in NAMES}
        log("  selftest: H18P·H18Ps z 자리 = analysis_v10/oof_v10.npz lora_logits(v9 4B) 로짓 a − b (가짜 입력)")
    else:
        SS, info = load_syn_oof(args.oof, D["ids"], y, fold)
        log(f"  구문 OOF: {info}")
        Z["H18P"] = {n: branch_z(SS["oof"], n) for n in NAMES}
        Z["H18Ps"] = {n: branch_z(SS["oof_s"], n) for n in NAMES}
        log("  z = oof_a − oof_b: H18P = oof, H18Ps = oof_s")
    Z["D4P"] = {n: branch_z(v4["lora_oof"], n) for n in NAMES}
    Z["NGP"] = {n: branch_z(D["ng"], n) for n in NAMES}
    log("  D4P: analysis_v4/oof_v4.npz lora_oof (v4 4B) 로짓 a − b | NGP: analysis_v10/oof_v10.npz ng_logits (v11 n-gram v8) 로짓 a − b")
    ZM = {arm: make_zmap(Z[arm], y) for arm in Z}
    ARMS = ["V11", "H18P", "H18Ps", "D4P", "NGP"]
    GT = {"V11": G}
    for arm in ARMS[1:]:
        GT[arm] = redistribute(G, ZM[arm], BETA)
    SKL = {a: sinkhorn_balance(GT[a]) for a in ARMS}
    R = {a: dict(M2=GT[a].argmax(1), SK=SKL[a].argmax(1)) for a in ARMS}
    for arm in ("H18P", "H18Ps", "D4P", "NGP"):
        log(f"  T_e {arm}: " + ", ".join(f"{n} {ZM[arm][ab(n)][1]}" for n in NAMES))

    ba = lambda pred, idx=slice(None): bas(y[idx], pred[idx])
    per_fold = lambda pred: [ba(pred, bb) for _, bb in folds]
    prompts = np.unique(pid)
    rows_of = {p: np.where(pid == p)[0] for p in prompts}
    rng = np.random.default_rng(0)
    BOOT = [np.concatenate([rows_of[p] for p in rng.choice(prompts, len(prompts))]) for _ in range(1000)]

    def ci(pred):
        d = np.array([bas(y[i], pred[i]) for i in BOOT])
        return f"{ba(pred):.4f} [{np.percentile(d, 2.5):.4f}, {np.percentile(d, 97.5):.4f}]"

    def paired(pb, pa):
        d = np.array([bas(y[i], pb[i]) - bas(y[i], pa[i]) for i in BOOT])
        fd = [x - z for x, z in zip(per_fold(pb), per_fold(pa))]
        return dict(v=ba(pb) - ba(pa), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5), p=float(np.mean(d > 0)), fd=fd,
                    npos=int(sum(x > 0 for x in fd)))

    def qline(q):
        return (f"{q['v']:+.4f} [{q['lo']:+.4f}, {q['hi']:+.4f}] P(Δ>0) {q['p']:.3f} | fold별 " + " / ".join(f"{x:+.4f}" for x in q["fd"])
                + f" | Δ>0 fold {q['npos']}/5")

    METRICS = [("M2", "M2 게이트 뒤(재분배 뒤)"), ("SK", "SK 게이트 뒤 + Sinkhorn (주)")]
    log(f"\n== 1. 군별 OOF BA (n = {N}, 95% 구간은 프롬프트 bootstrap) {el()}")
    for a in ARMS:
        log(f"  [{a}]")
        for key, lab in METRICS:
            log(f"    {lab:24s} {ci(R[a][key])} | fold별 " + " / ".join(f"{x:.4f}" for x in per_fold(R[a][key])))

    # ------------------------------------------------------------ 재현 점검
    log(f"\n== 2. 재현 점검 (설계 5.3절, 하나라도 어긋나면 멈추고 S2에 알림) {el()}")
    r1 = True
    for key, ref in V11_REF.items():
        v = ba(D["lora"].argmax(1)) if key == "LORA" else ba(BL.argmax(1)) if key == "M1" else ba(R["V11"][key])
        okk = abs(v - ref) <= TOL
        r1 &= okk
        log(f"  R1 V11 {key}: {v:.4f} (기대 {ref} ± {TOL}) {'맞음' if okk else '틀림'}")
    g0 = redistribute(G, ZM["H18P"], 0.0)
    d_m2 = int((g0.argmax(1) != R["V11"]["M2"]).sum())
    d_sk = int((sinkhorn_balance(g0).argmax(1) != R["V11"]["SK"]).sum())
    r2 = d_m2 == 0 and d_sk == 0 and float(np.abs(g0 - G).max()) < 1e-9
    log(f"  R2 H18P 경로에서 β = 0: V11과 argmax가 다른 지문 게이트 뒤 {d_m2}개, SK {d_sk}개 (기대 0), G′ − G 최대 절대 차이 "
        f"{float(np.abs(g0 - G).max()):.2g} {'맞음' if r2 else '틀림'}")
    gem = ab("gem")
    Gd_gem = redistribute(G, {gem: ZM["D4P"][gem]}, BETA)
    inp_g = np.isin(y, list(gem))
    ya_g = y == gem[0]
    A_g = (top2(G) == np.sort(list(gem))).all(1)
    S_g = A_g & inp_g
    dG_g = G[:, gem[0]] - G[:, gem[1]]
    dm_g = (1 - BETA) * dG_g + BETA * ZM["D4P"][gem][0] / ZM["D4P"][gem][1]
    mine4 = dict(M2=ba(R["D4P"]["M2"]), SK=ba(R["D4P"]["SK"]), SK_gem=ba(sinkhorn_balance(Gd_gem).argmax(1)),
                 acc_gem=float(((dm_g[S_g] > 0) == ya_g[S_g]).mean()))
    r4 = all(abs(mine4[k] - R4_REF[k]) <= TOL for k in R4_REF)
    log(f"  R5 D4P: 4쌍 게이트 뒤 {mine4['M2']:.4f} / SK {mine4['SK']:.4f}, gem만 SK {mine4['SK_gem']:.4f}, gem S 섞은 쌍 안 정확도 "
        f"{mine4['acc_gem']:.4f} (기대 {R4_REF['M2']} / {R4_REF['SK']}, {R4_REF['SK_gem']}, {R4_REF['acc_gem']} ± {TOL}) {'맞음' if r4 else '틀림'}")
    mine5 = (int(A_g.sum()), int(S_g.sum()), round(float(((dG_g[S_g] > 0) == ya_g[S_g]).mean()), 4),
             round(float(roc_auc_score(ya_g[inp_g], dG_g[inp_g])), 4))
    r5 = mine5 == R5_REF
    log(f"  R5 gem A / S 행 수, V11 쌍 안 정확도, 쌍 AUC {mine5} (기대 {R5_REF}) {'맞음' if r5 else '틀림'}")
    Gn_gem = redistribute(G, {gem: ZM["NGP"][gem]}, BETA)
    dn_g = (1 - BETA) * dG_g + BETA * ZM["NGP"][gem][0] / ZM["NGP"][gem][1]
    mine6 = dict(M2=ba(R["NGP"]["M2"]), SK=ba(R["NGP"]["SK"]), acc_gem=float(((dn_g[S_g] > 0) == ya_g[S_g]).mean()))
    r6 = all(abs(mine6[k] - R6_REF[k]) <= TOL for k in R6_REF)
    log(f"  R5 NGP: 4쌍 게이트 뒤 {mine6['M2']:.4f} / SK {mine6['SK']:.4f}, gem S 섞은 쌍 안 정확도 {mine6['acc_gem']:.4f} "
        f"(기대 {R6_REF['M2']} / {R6_REF['SK']}, {R6_REF['acc_gem']} ± {TOL}) {'맞음' if r6 else '틀림'} | 참고 NGP gem만 SK "
        f"{ba(sinkhorn_balance(Gn_gem).argmax(1)):.4f} (설계 0.6435)")
    log("  R3(test 경로 V11 = out/v12/H3/sim_runs.csv BASE)는 sim_h18p.py, R4(주 셀)는 h18_eval.py·p0_eval.py, R6~R8은 h18_fit.py·tag.py 로그")

    log(f"\n== 3. 요약 표 (OOF BA) {el()}")
    log(f"  {'군':4s} " + " ".join(f"{k:>7s}" for k, _ in METRICS))
    for a in ARMS:
        log(f"  {a:4s} " + " ".join(f"{ba(R[a][k]):7.4f}" for k, _ in METRICS))

    log("\n== 4. 차이: 점 추정 [95% 구간] P(Δ>0) | fold별 Δ | Δ>0 fold 수 (프롬프트 150개 paired bootstrap 1,000회, seed 0)")
    COMPS = [("H18P", "V11"), ("H18Ps", "V11"), ("D4P", "V11"), ("NGP", "V11"), ("H18P", "D4P"), ("H18P", "NGP"), ("H18P", "H18Ps")]
    NUM = {}
    for bn, an in COMPS:
        log(f"  [{bn} − {an}]")
        for key, lab in METRICS:
            q = NUM[(bn, an, key)] = paired(R[bn][key], R[an][key])
            log(f"    {lab:24s}: {qline(q)}")

    # ------------------------------------------------------------ 4b. 쌍마다
    log(f"\n== 4b. 쌍마다 (A = V11 게이트 뒤 1·2순위가 쌍, S = A 중 정답 쌍 안, 300행 = 정답 쌍 안) {el()}")
    t2 = top2(G)
    skV = R["V11"]["SK"]
    PAIR_SK = {}
    for n in NAMES:
        a, bb = ab(n)
        inp = np.isin(y, [a, bb])
        ya = y == a
        A = (t2 == np.sort([a, bb])).all(1)
        S = A & inp
        dG = G[:, a] - G[:, bb]
        acc = lambda dd: float(((dd[S] > 0) == ya[S]).mean())
        auc = lambda dd: float(roc_auc_score(ya[inp], dd[inp]))
        log(f"  [{n}] {EXP[n][0]} · {EXP[n][1]}: A {int(A.sum())}행, S {int(S.sum())}행 | V11 쌍 안 정확도(S) {acc(dG):.4f}, 쌍 AUC(300행) {auc(dG):.4f}")
        zng = Z["NGP"][n]
        for arm in ("H18P", "H18Ps", "D4P", "NGP"):
            z, T = ZM[arm][(a, bb)]
            dm = (1 - BETA) * dG + BETA * z / T
            Gx = redistribute(G, {(a, bb): (z, T)}, BETA)
            skx = sinkhorn_balance(Gx).argmax(1)
            PAIR_SK[(arm, n)] = ba(skx) - ba(skV)
            full_sk = R[arm]["SK"] if arm in R else skx
            fix = int((S & (skV != y) & (full_sk == y)).sum())
            brk = int((S & (skV == y) & (full_sk != y)).sum())
            log(f"    {arm:4s} T_e {T:<4} | z 단독 쌍 안 정확도(S) {acc(z):.4f}, 쌍 AUC(300행) {auc(z):.4f} | 섞은 d′ 쌍 안 정확도(S) {acc(dm):.4f}, "
                f"쌍 AUC(300행) {auc(dm):.4f} | 이 쌍만 넣은 SK Δ {PAIR_SK[(arm, n)]:+.4f} | S에서 SK 고침 {fix} / 망침 {brk} (4쌍 군 SK 기준) | "
                f"Spearman(z, v11 n-gram a − b)(300행) {spearmanr(z[inp], zng[inp])[0]:.4f}")

    # ------------------------------------------------------------ 5. 8쌍 표
    def pair_stats(p, lp, a, bb):  # pair_v10_v11.py와 같음
        ia, ib = L2I[a], L2I[bb]
        ab_, ba_ = int(((y == ia) & (p == ib)).sum()), int(((y == ib) & (p == ia)).sum())
        ra, rb = (p[y == ia] == ia).mean(), (p[y == ib] == ib).mean()
        m = np.isin(y, [ia, ib])
        auc = roc_auc_score(y[m] == ia, lp[m, ia] - lp[m, ib])
        return ab_ + ba_, ab_, ba_, ra, rb, auc

    ORD = ["V11", "D4P", "H18Ps", "H18P"]
    LPK = {"gate": GT, "sk": SKL}
    PS = {}
    for kind, lab in (("gate", "게이트 뒤(재분배 뒤)"), ("sk", "SK (게이트 뒤 + Sinkhorn)")):
        log(f"\n== 5. 8쌍 표, {lab}: V11 → D4P → H18Ps → H18P {el()}")
        log("| 쌍 | 상호 오답 | A→B / B→A | recall A | recall B | 쌍 AUC |")
        log("|---|---|---|---|---|---|")
        for a, bb in PAIRS:
            s = {arm: pair_stats(LPK[kind][arm].argmax(1), LPK[kind][arm], a, bb) for arm in ARMS}
            PS[(kind, a, bb)] = s
            v, c, e, h = (s[x] for x in ORD)
            log(f"| {a} · {bb} | {v[0]} → {c[0]} → {e[0]} → {h[0]} ({h[0] - v[0]:+d}) | {v[1]}/{v[2]} → {c[1]}/{c[2]} → {e[1]}/{e[2]} → {h[1]}/{h[2]} | "
                f"{v[3]:.3f} → {c[3]:.3f} → {e[3]:.3f} → {h[3]:.3f} | {v[4]:.3f} → {c[4]:.3f} → {e[4]:.3f} → {h[4]:.3f} | "
                f"{v[5]:.3f} → {c[5]:.3f} → {e[5]:.3f} → {h[5]:.3f} ({h[5] - v[5]:+.3f}) |")
        tot = {arm: sum(PS[(kind, a, bb)][arm][0] for a, bb in PAIRS) for arm in ARMS}
        wrong = {arm: int((LPK[kind][arm].argmax(1) != y).sum()) for arm in ARMS}
        log(f"쌍 8개 상호 오답 합 " + " → ".join(str(tot[x]) for x in ORD) + " | 전체 오답 " + " → ".join(str(wrong[x]) for x in ORD))
        PS[(kind, "tot")], PS[(kind, "wrong")] = tot, wrong
    log("  목표 4쌍 상호 오답 V11 → H18P (게이트 뒤 | SK): " + ", ".join(
        f"{a}·{bb} {PS[('gate', a, bb)]['V11'][0]} → {PS[('gate', a, bb)]['H18P'][0]} | {PS[('sk', a, bb)]['V11'][0]} → {PS[('sk', a, bb)]['H18P'][0]}"
        for a, bb in PAIRS[:4]))

    log("\n== 6. 참고 점검 (V11 8쌍 게이트 뒤 = analysis_v12/pair_table/logs/pair_v10_v11.log 'v11 게이트 뒤'. 어긋나면 기록만)")
    txt = (ROOT / "analysis_v12/pair_table/logs/pair_v10_v11.log").read_text(encoding="utf-8")
    sec = txt.split("== v10 게이트 뒤 → v11 게이트 뒤")[1].split("\n== ")[0]
    good = True
    for a, bb in PAIRS:
        m = re.search(rf"\| {re.escape(a)} · {re.escape(bb)} \| \d+ → (\d+) \([+-]?\d+\) \| \d+/\d+ → (\d+)/(\d+) \| [\d.]+ → ([\d.]+) \| "
                      rf"[\d.]+ → ([\d.]+) \| [\d.]+ → ([\d.]+)", sec)
        s = PS[("gate", a, bb)]["V11"]
        mine = (s[0], s[1], s[2], f"{s[3]:.3f}", f"{s[4]:.3f}", f"{s[5]:.3f}")
        ref = (int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4), m.group(5), m.group(6)) if m else None
        good &= ref == mine
        if ref != mine:
            log(f"  {a} · {bb}: 내 값 {mine} / 로그 {ref} -> 다름")
    log(f"  8쌍 줄 {'같음' if good else '다름'} | 합 {PS[('gate', 'tot')]['V11']} (기대 418), 전체 오답 {PS[('gate', 'wrong')]['V11']} (기대 966)")

    # ------------------------------------------------------------ 6b. 목표 밖 recall (PC6)
    tgt = [L2I[l] for l in TARGET5]
    others = [k for k in range(K) if k not in tgt]
    rec = lambda p: np.array([(p[y == k] == k).mean() for k in range(K)])
    rV, rH = rec(R["V11"]["SK"]), rec(R["H18P"]["SK"])
    c6 = float(rH[others].mean() - rV[others].mean())
    log(f"\n== 6b. 목표 밖 13개 라벨 SK recall 평균: V11 {rV[others].mean():.4f}, H18P {rH[others].mean():.4f}, Δ {c6:+.4f} | "
        f"H18Ps {rec(R['H18Ps']['SK'])[others].mean():.4f}, D4P {rec(R['D4P']['SK'])[others].mean():.4f}")
    log("  라벨별 SK recall V11 → H18P: " + ", ".join(f"{LABELS[k]} {rV[k]:.3f}→{rH[k]:.3f}" for k in range(K)))

    # ------------------------------------------------------------ 7. 참고
    log(f"\n== 7. 참고 (판정 안 함) {el()}")
    log("  β별 SK (H18P 구문 z, T_e 같음): " + ", ".join(f"{bt} {ba(sinkhorn_balance(redistribute(G, ZM['H18P'], bt)).argmax(1)):.4f}" for bt in BGRID))
    log("  β별 게이트 뒤: " + ", ".join(f"{bt} {ba(redistribute(G, ZM['H18P'], bt).argmax(1)):.4f}" for bt in BGRID))
    skp = sinkhorn_balance(redistribute_prob(G, ZM["H18P"], BETA)).argmax(1)
    log(f"  확률 공간 섞기 ((1 − β)·r + β·q, β {BETA}): SK {ba(skp):.4f} | − V11 {qline(paired(skp, R['V11']['SK']))}")
    log("  쌍 하나씩만 넣은 SK Δ (− V11): " + " | ".join(f"{arm} " + ", ".join(f"{n} {PAIR_SK[(arm, n)]:+.4f}" for n in NAMES)
                                                          for arm in ("H18P", "H18Ps", "D4P", "NGP")))

    # ------------------------------------------------------------ 판정 입력
    c1 = NUM[("H18P", "V11", "SK")]
    c4 = NUM[("H18P", "D4P", "SK")]
    c5 = NUM[("H18Ps", "V11", "SK")]
    c1_ok = c1["v"] >= 0.004 - 1e-12 and c1["p"] >= 0.90 and c1["npos"] >= 4
    log(f"\n== 판정 입력 (design 7.2절, 실행 전 고정. 판정은 S2){' — selftest(z = v9 4B 가짜 입력)' if args.selftest else ''} {el()}")
    log(f"  PC1 Δ_SK(H18P − V11) {c1['v']:+.4f} ({c1['v']:+.6f}) (기준 ≥ +0.004) -> {tf(c1['v'] >= 0.004 - 1e-12)} | "
        f"P(Δ>0) {c1['p']:.3f} (기준 ≥ 0.90) -> {tf(c1['p'] >= 0.90)} | Δ>0 fold {c1['npos']}/5 (기준 ≥ 4) -> {tf(c1['npos'] >= 4)} "
        f"| 95% 구간 [{c1['lo']:+.4f}, {c1['hi']:+.4f}] | fold별 " + " / ".join(f"{x:+.4f}" for x in c1["fd"]) + f" | PC1 -> {tf(c1_ok)}")
    log("  PC2·PC3: sim_h18p.log '판정 입력' 줄")
    log(f"  PC4 Δ_SK(H18P − D4P) {c4['v']:+.4f} ({c4['v']:+.6f}) (기준 > 0) -> {tf(c4['v'] > 0)} | P(Δ>0) {c4['p']:.3f}, Δ>0 fold {c4['npos']}/5 "
        f"| 95% 구간 [{c4['lo']:+.4f}, {c4['hi']:+.4f}]")
    log(f"  PC5 Δ_SK(H18Ps − V11) {c5['v']:+.4f} ({c5['v']:+.6f}) (기준 > 0) -> {tf(c5['v'] > 0)} | P(Δ>0) {c5['p']:.3f}, Δ>0 fold {c5['npos']}/5 "
        f"| 95% 구간 [{c5['lo']:+.4f}, {c5['hi']:+.4f}]")
    log(f"  PC6 목표 밖 13개 라벨 SK recall 평균 Δ(H18P − V11) {c6:+.4f} ({c6:+.6f}) (기준 ≥ −0.005) -> {tf(c6 >= -0.005)}")
    log(f"  (기각 규칙, 부 셀) Δ_SK(H18P − V11) ≤ 0 -> {tf(c1['v'] <= 0)} | P(Δ>0) < 0.70 -> {tf(c1['p'] < 0.70)} | "
        f"Δ_SK(H18P − D4P) ≤ 0 -> {tf(c4['v'] <= 0)} | (PC2의 Δ̄ < −0.0020은 sim_h18p.log, P0는 p0_eval.log)")
    q = NUM[("D4P", "V11", "SK")]
    log(f"  (참고) D4P: 게이트 뒤 {ba(R['D4P']['M2']):.4f}, SK {ba(R['D4P']['SK']):.4f} | Δ_SK(D4P − V11) {qline(q)}")
    q = NUM[("NGP", "V11", "SK")]
    log(f"  (참고) NGP: 게이트 뒤 {ba(R['NGP']['M2']):.4f}, SK {ba(R['NGP']['SK']):.4f} | Δ_SK(NGP − V11) {qline(q)}")
    q = NUM[("H18P", "NGP", "SK")]
    log(f"  (참고) Δ_SK(H18P − NGP) {qline(q)}")
    log(f"  재현 점검: R1 {'맞음' if r1 else '틀림'}, R2 {'맞음' if r2 else '틀림'}, R5 (D4P {'맞음' if r4 else '틀림'}, gem {'맞음' if r5 else '틀림'}, "
        f"NGP {'맞음' if r6 else '틀림'}), R3은 sim_h18p.log")
    if args.selftest:
        log(f"  selftest: z 자리에 같은 v9 4B를 넣었으므로 H18P = H18Ps (SK argmax 다른 지문 {int((R['H18P']['SK'] != R['H18Ps']['SK']).sum())}개, 기대 0)")
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    js = dict(selftest=args.selftest, PC1=dict(v=c1["v"], p=c1["p"], npos=c1["npos"], lo=c1["lo"], hi=c1["hi"], fd=c1["fd"], ok=bool(c1_ok)),
              PC4=dict(v=c4["v"], p=c4["p"], npos=c4["npos"], ok=bool(c4["v"] > 0)), PC5=dict(v=c5["v"], p=c5["p"], npos=c5["npos"], ok=bool(c5["v"] > 0)),
              PC6=dict(v=c6, ok=bool(c6 >= -0.005)), R=dict(R1=bool(r1), R2=bool(r2), R5_D4P=bool(r4), R5_gem=bool(r5), R5_NGP=bool(r6)),
              SK={a: ba(R[a]["SK"]) for a in ARMS}, M2={a: ba(R[a]["M2"]) for a in ARMS},
              T={arm: {n: ZM[arm][ab(n)][1] for n in NAMES} for arm in ZM})
    JSON_OUT.write_text(json.dumps(js, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"  판정 숫자 저장: {JSON_OUT}")
    if not (r1 and r2 and r4 and r5 and r6):
        log(f"{FAIL}: 재현 점검 R1·R2·R5 어긋남")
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
