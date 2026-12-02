"""실험 14-H13 OOF 평가 (design.md 6.1·6.2·6.4절, 7장 C1·C4·C5·C6, 8장). CPU만, 재학습 없음.
(analysis_v14/H9_pair_expert/h9_eval.py를 복사해 군 만드는 부분만 설계 3.2절 세 라벨 재분배로 바꿨습니다. 원본은 고치지 않았습니다.)

군 (G = V11 게이트 뒤 log 확률 하나. 게이트 특화 LR 입력 ng·4B·deb는 V11 그대로):
  V11   G 그대로                                                                   (기준)
  H13   redistribute3(G, 전문가 E2 OOF z (seed 42), T_e, β 0.5, A1)                  판정군
  H13s  같은 식, 전문가 E2 OOF z (seed 142, 처음부터 다시)                             학습 잡음 대조
  D4T   같은 식, v4 4B(analysis_v4/oof_v4.npz lora_oof)의 세 칸 로짓                  "아무 다른 모델" 대조
  (진단) H13e1  같은 식, E1 z (train 안 봄)                                           판정 안 씀
T_e는 군마다 h13lib.temp3(정답이 세 라벨인 449행에서 3칸 NLL 최소). A1 = G 1순위 ∈ 세 라벨. 재분배 함수는 s2_p0_ref.py에서 옮긴 h13lib.redistribute3.
지표: M2 게이트 뒤(재분배 뒤) argmax, SK = sinkhorn_balance(G′)(ρ 0.35, 10회, damping 0.5, 2,699행) argmax(주 지표).
bootstrap: 프롬프트 150개 단위 1,000회, rng seed 0. 8쌍 지표는 analysis_v12/pair_table/pair_v10_v11.py의 PAIRS·pair_stats를 옮겨 씀.
C2·C3(G2 test 경로)는 sim_h13.py. 판정 숫자는 out/v14/H13/h13_eval[_selftest].json에도 씁니다(sim_h13.py가 C2·C3과 종합을 덧붙임).
이 PC(WSL)에서는 R1 M2가 서버와 어긋나는 것이 알려져 있어 표시만 합니다(판정은 서버 값, 설계 6.3절).

사용: $PY -I -W ignore analysis_v14/H13_fg3_expert/h13_eval.py [--selftest]
      --selftest: H13·H13s·H13e1 전문가 자리에 v9 4B 세 칸 로짓(analysis_v10/oof_v10.npz lora_logits)을 넣은 가짜 입력 (설계 6.4절 R1~R5)
"""
import argparse
import json
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "analysis_v12/H1_blend_w"))
sys.path.insert(0, str(HERE))
from h1lib import DEB_PATHS, LABELS, ROOT, W_BASE, Blend, bas, load_base, load_deb, sinkhorn_balance  # noqa: E402
from h13lib import (BETA, LABELS3, OOF_H13, OOF_H13S, SITE, T3, acc3, apply_A1, apply_A2, branch_z3, load_expert,  # noqa: E402
                    redistribute3, redistribute3_prob, site_line, temp3, y3_of)

DONE, FAIL = "### H13 평가 끝", "### H13 평가 실패"
T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--oof", default=str(OOF_H13))
ap.add_argument("--oof-s", default=str(OOF_H13S))
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
TOL = 0.0005
K = len(LABELS)
L2I = {l: i for i, l in enumerate(LABELS)}
PAIRS = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
         ("claude-fable-5", "glm-5.3"), ("gpt-5.6-luna", "gpt-5.6-sol"), ("gemini-3.6-flash", "gemini-3.7-flash"),
         ("gpt-5.6-sol", "gpt-5.6-terra"), ("gpt-5.5", "kimi-k3")]  # pair_v10_v11.py
PAIRS3 = [("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3"), ("claude-fable-5", "glm-5.3-flash")]
V11_REF = dict(LORA=0.6072, M1=0.6342, M2=0.6420, SK=0.6446)  # 설계 6.4절 R1 (서버)
R4_REF = dict(T=1.5, SK=0.6442, accS=0.4499, fix=22)          # 설계 2.3절 D4T (이 PC)
R5_REF = dict(n3=449, W=183, accG=0.4499, accS=0.4521, A1=426)  # 설계 2.2절 (이 PC)
BGRID = [0.0, 0.25, 0.5, 0.75, 1.0]  # 참고 (설계 8장)
JSON_OUT = ROOT / ("out/v14/H13/h13_eval_selftest.json" if args.selftest else "out/v14/H13/h13_eval.json")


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
    y3 = y3_of(y)
    inT = y3 >= 0
    A1 = apply_A1(G)
    log(f"== 0. 입력 {el()} | {site_line()}")
    log(f"  n-gram·4B(v9): analysis_v10/oof_v10.npz | DeBERTa: {DEB_PATHS['H4']} | 지문 {N}개, 프롬프트 {len(np.unique(pid))}개 | β {BETA} | "
        f"세 라벨 {LABELS3} | A1 {int(A1.sum())}행")
    Z = {}
    if args.selftest:
        for arm in ("H13", "H13s", "H13e1"):
            Z[arm] = branch_z3(D["lora"])
        log("  selftest: H13·H13s·H13e1 전문가 자리 = analysis_v10/oof_v10.npz lora_logits(v9 4B) 세 칸 (가짜 입력)")
    else:
        zz, info = load_expert(args.oof, D["ids"], y, fold)
        log(f"  H13: {info}")
        zs, info_s = load_expert(args.oof_s, D["ids"], y, fold)
        log(f"  H13s: {info_s}")
        Z["H13"], Z["H13s"], Z["H13e1"] = zz["z"], zs["z"], zz["z_e1"]
    Z["D4T"] = branch_z3(v4["lora_oof"])
    log("  D4T: analysis_v4/oof_v4.npz lora_oof (v4 4B) 세 칸 로짓")
    TE = {arm: temp3(Z[arm], inT, y3) for arm in Z}
    log("  T_e: " + ", ".join(f"{a} {TE[a]}" for a in Z))
    ARMS = ["V11", "H13", "H13s", "D4T"]
    GT = {"V11": G}
    for arm in ARMS[1:]:
        GT[arm] = redistribute3(G, Z[arm], TE[arm], BETA, A1)
    SKL = {a: sinkhorn_balance(GT[a]) for a in ARMS}
    R = {a: dict(M2=GT[a].argmax(1), SK=SKL[a].argmax(1)) for a in ARMS}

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
    log(f"\n== 2. 재현 점검 (설계 6.4절) {el()}")
    r1 = True
    for key, ref in V11_REF.items():
        v = ba(D["lora"].argmax(1)) if key == "LORA" else ba(BL.argmax(1)) if key == "M1" else ba(R["V11"][key])
        okk = abs(v - ref) <= TOL
        known = SITE == "wsl" and key == "M2"  # 이 PC: 게이트 LR BLAS 차이 (설계 6.3절)
        r1 &= okk or known
        log(f"  R1 V11 {key}: {v:.4f} (기대 {ref} ± {TOL}, 서버) {'맞음' if okk else '틀림'}"
            + (" (이 PC 알려진 어긋남: 표시만, 이 PC 기준 0.6431)" if known and not okk else ""))
    g0 = redistribute3(G, Z["H13"], TE["H13"], 0.0, A1)
    d_m2 = int((g0.argmax(1) != R["V11"]["M2"]).sum())
    d_sk = int((sinkhorn_balance(g0).argmax(1) != R["V11"]["SK"]).sum())
    r2 = d_m2 == 0 and d_sk == 0 and float(np.abs(g0 - G).max()) < 1e-9
    log(f"  R2 H13 경로에서 β = 0: V11과 argmax가 다른 지문 게이트 뒤 {d_m2}개, SK {d_sk}개 (기대 0), G′ − G 최대 절대 차이 "
        f"{float(np.abs(g0 - G).max()):.2g} {'맞음' if r2 else '틀림'}")
    W = inT & np.isin(R["V11"]["SK"], T3) & (R["V11"]["SK"] != y)
    mine4 = dict(T=TE["D4T"], SK=round(ba(R["D4T"]["SK"]), 4), accS=round(acc3(SKL["D4T"], inT, y3), 4), fix=int((W & (R["D4T"]["SK"] == y)).sum()))
    r4 = mine4 == R4_REF if SITE == "wsl" else (mine4["T"] == R4_REF["T"] and abs(mine4["SK"] - R4_REF["SK"]) <= 0.0010)
    log(f"  R4 D4T: {mine4} (기대 {R4_REF}, {'이 PC 같음' if SITE == 'wsl' else '서버 T 같음·SK BA ±0.0010'}) {'맞음' if r4 else '틀림'}")
    mine5 = dict(n3=int(inT.sum()), W=int(W.sum()), accG=round(acc3(G, inT, y3), 4), accS=round(acc3(SKL["V11"], inT, y3), 4), A1=int(A1.sum()))
    r5 = mine5 == R5_REF if SITE == "wsl" else (mine5["n3"] == 449 and abs(mine5["W"] - 183) <= 3 and abs(mine5["A1"] - 426) <= 3
                                                 and abs(mine5["accG"] - 0.4499) <= 0.003 and abs(mine5["accS"] - 0.4521) <= 0.003)
    log(f"  R5 행 집합·기준값: {mine5} (기대 {R5_REF}, {'이 PC 같음' if SITE == 'wsl' else '서버 ±0.003·±3행'}) {'맞음' if r5 else '틀림'}")
    log("  R3(test 경로 V11 = out/v12/H3/sim_runs.csv BASE)는 sim_h13.py")

    log(f"\n== 3. 요약 표 (OOF BA) {el()}")
    log(f"  {'군':5s} " + " ".join(f"{k:>7s}" for k, _ in METRICS))
    for a in ARMS:
        log(f"  {a:5s} " + " ".join(f"{ba(R[a][k]):7.4f}" for k, _ in METRICS))

    log("\n== 4. 차이: 점 추정 [95% 구간] P(Δ>0) | fold별 Δ | Δ>0 fold 수 (프롬프트 150개 paired bootstrap 1,000회, seed 0)")
    COMPS = [("H13", "V11"), ("H13s", "V11"), ("D4T", "V11"), ("H13", "D4T"), ("H13", "H13s")]
    NUM = {}
    for bn, an in COMPS:
        log(f"  [{bn} − {an}]")
        for key, lab in METRICS:
            q = NUM[(bn, an, key)] = paired(R[bn][key], R[an][key])
            log(f"    {lab:24s}: {qline(q)}")

    # ------------------------------------------------------------ 4b. 세 라벨
    log(f"\n== 4b. 세 라벨 (정답 세 라벨 {int(inT.sum())}행, W = V11 SK 세 라벨 안 오답 {int(W.sum())}행, A1 {int(A1.sum())}행) {el()}")
    skV = R["V11"]["SK"]
    for arm in ARMS:
        recG = [float((R[arm]["M2"][y == t] == t).mean()) for t in T3]
        recS = [float((R[arm]["SK"][y == t] == t).mean()) for t in T3]
        fix = int((W & (R[arm]["SK"] == y)).sum())
        brk = int((inT & (skV == y) & (R[arm]["SK"] != y)).sum())
        log(f"  [{arm:4s}] T_e {TE.get(arm, '-')} | recall 게이트 뒤 " + " / ".join(f"{x:.3f}" for x in recG) + " | SK "
            + " / ".join(f"{x:.3f}" for x in recS) + f" ({' / '.join(LABELS3)}) | 3라벨 안 정확도 G {acc3(GT[arm], inT, y3):.4f}, "
            f"SK {acc3(SKL[arm], inT, y3):.4f} | W 고침 {fix} / 세 라벨 망침 {brk} (SK)")
    for kind, lab in (("M2", "게이트 뒤"), ("SK", "SK")):
        log(f"  상호 오답 세 쌍 ({lab}) V11 → D4T → H13s → H13: " + ", ".join(
            f"{a}·{bb} " + " → ".join(str(int(((y == L2I[a]) & (R[arm][kind] == L2I[bb])).sum() + ((y == L2I[bb]) & (R[arm][kind] == L2I[a])).sum()))
                                      for arm in ("V11", "D4T", "H13s", "H13")) for a, bb in PAIRS3))
    errV = (SKL["V11"][:, T3].argmax(1) != y3) & inT
    log(f"  세 라벨 오답 겹침 (z 단독 세 칸 argmax 오답 ∧ V11 SK 3칸 오답) / V11 SK 3칸 오답 {int(errV.sum())} (설계 2.2절 표 + H13·H13s 열):")
    v4l = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)["lora_oof"]
    OV = {"v4 4B": branch_z3(v4l), "v9 4B": branch_z3(D["lora"]), "DeBERTa H4": branch_z3(deb), "n-gram v8": branch_z3(D["ng"]),
          "H13": Z["H13"], "H13s": Z["H13s"], "H13e1": Z["H13e1"]}
    for nm, z3 in OV.items():
        wz = (z3.argmax(1) != y3) & inT
        log(f"    {nm:10s} 3라벨 안 정확도(단독) {1 - wz.sum() / inT.sum():.4f} | W 중 정답 {int((W & (z3.argmax(1) == y3)).sum())}/{int(W.sum())} | "
            f"둘 다 틀림 {int((wz & errV).sum())} / {int(errV.sum())} = {(wz & errV).sum() / errV.sum():.4f}")

    # ------------------------------------------------------------ 5. 8쌍 표
    def pair_stats(p, lp, a, bb):  # pair_v10_v11.py와 같음
        ia, ib = L2I[a], L2I[bb]
        ab_, ba_ = int(((y == ia) & (p == ib)).sum()), int(((y == ib) & (p == ia)).sum())
        ra, rb = (p[y == ia] == ia).mean(), (p[y == ib] == ib).mean()
        m = np.isin(y, [ia, ib])
        auc = roc_auc_score(y[m] == ia, lp[m, ia] - lp[m, ib])
        return ab_ + ba_, ab_, ba_, ra, rb, auc

    ORD = ["V11", "D4T", "H13s", "H13"]
    LPK = {"gate": GT, "sk": SKL}
    PS = {}
    for kind, lab in (("gate", "게이트 뒤(재분배 뒤)"), ("sk", "SK (게이트 뒤 + Sinkhorn)")):
        log(f"\n== 5. 8쌍 표, {lab}: V11 → D4T → H13s → H13 {el()}")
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
    log(f"  8쌍 줄 {'같음' if good else '다름'} | 합 {PS[('gate', 'tot')]['V11']} (기대 418), 전체 오답 {PS[('gate', 'wrong')]['V11']} (기대 966)"
        + (" (이 PC는 게이트 뒤가 서버와 달라 다를 수 있음)" if SITE == "wsl" else ""))

    # ------------------------------------------------------------ 6b. 세 라벨 밖 recall (C6)
    others = [k for k in range(K) if k not in T3]
    rec = lambda p: np.array([(p[y == k] == k).mean() for k in range(K)])
    rV, rH = rec(R["V11"]["SK"]), rec(R["H13"]["SK"])
    c6 = float(rH[others].mean() - rV[others].mean())
    log(f"\n== 6b. 세 라벨 밖 15개 라벨 SK recall 평균: V11 {rV[others].mean():.4f}, H13 {rH[others].mean():.4f}, Δ {c6:+.4f} | "
        f"H13s {rec(R['H13s']['SK'])[others].mean():.4f}, D4T {rec(R['D4T']['SK'])[others].mean():.4f}")
    log("  라벨별 SK recall V11 → H13: " + ", ".join(f"{LABELS[k]} {rV[k]:.3f}→{rH[k]:.3f}" for k in range(K)))

    # ------------------------------------------------------------ 7. 참고
    log(f"\n== 7. 참고 (판정 안 함) {el()}")
    log("  β별 SK (H13 z, T_e 같음, A1): " + ", ".join(f"{bt} {ba(sinkhorn_balance(redistribute3(G, Z['H13'], TE['H13'], bt, A1)).argmax(1)):.4f}"
                                                   for bt in BGRID) + " (G2 Δ̄는 sim_h13.log)")
    log("  β별 게이트 뒤: " + ", ".join(f"{bt} {ba(redistribute3(G, Z['H13'], TE['H13'], bt, A1).argmax(1)):.4f}" for bt in BGRID))
    A2 = apply_A2(G)
    sk2 = sinkhorn_balance(redistribute3(G, Z["H13"], TE["H13"], BETA, A2)).argmax(1)
    log(f"  A2 적용 집합 ({int(A2.sum())}행): SK {ba(sk2):.4f} | − V11 {qline(paired(sk2, R['V11']['SK']))}")
    ske = sinkhorn_balance(redistribute3(G, Z["H13e1"], TE["H13e1"], BETA, A1)).argmax(1)
    log(f"  H13e1 (E1 z, T_e {TE['H13e1']}): SK {ba(ske):.4f} | − V11 {qline(paired(ske, R['V11']['SK']))}")
    skp = sinkhorn_balance(redistribute3_prob(G, Z["H13"], TE["H13"], BETA, A1)).argmax(1)
    log(f"  확률 공간 섞기 ((1 − β)·p + β·q, β {BETA}): SK {ba(skp):.4f} | − V11 {qline(paired(skp, R['V11']['SK']))}")

    # ------------------------------------------------------------ 판정 입력
    c1 = NUM[("H13", "V11", "SK")]
    c4 = NUM[("H13", "D4T", "SK")]
    c5 = NUM[("H13s", "V11", "SK")]
    c1_ok = c1["v"] >= 0.004 - 1e-12 and c1["p"] >= 0.90 and c1["npos"] >= 4
    log(f"\n== 판정 입력 (design 7장, 실행 전 고정. 판정은 S2){' — selftest(전문가 = v9 4B 가짜 입력)' if args.selftest else ''}"
        f"{' — 이 PC 참고값(판정은 서버)' if SITE == 'wsl' else ''} {el()}")
    log(f"  C1 Δ_SK(H13 − V11) {c1['v']:+.4f} ({c1['v']:+.6f}) (기준 ≥ +0.004) -> {tf(c1['v'] >= 0.004 - 1e-12)} | "
        f"P(Δ>0) {c1['p']:.3f} (기준 ≥ 0.90) -> {tf(c1['p'] >= 0.90)} | Δ>0 fold {c1['npos']}/5 (기준 ≥ 4) -> {tf(c1['npos'] >= 4)} "
        f"| 95% 구간 [{c1['lo']:+.4f}, {c1['hi']:+.4f}] | fold별 " + " / ".join(f"{x:+.4f}" for x in c1["fd"]) + f" | C1 -> {tf(c1_ok)}")
    log("  C2·C3: sim_h13.log '판정 입력' 줄")
    log(f"  C4 Δ_SK(H13 − D4T) {c4['v']:+.4f} ({c4['v']:+.6f}) (기준 > 0) -> {tf(c4['v'] > 0)} | P(Δ>0) {c4['p']:.3f}, Δ>0 fold {c4['npos']}/5 "
        f"| 95% 구간 [{c4['lo']:+.4f}, {c4['hi']:+.4f}]")
    log(f"  C5 Δ_SK(H13s − V11) {c5['v']:+.4f} ({c5['v']:+.6f}) (기준 > 0) -> {tf(c5['v'] > 0)} | P(Δ>0) {c5['p']:.3f}, Δ>0 fold {c5['npos']}/5 "
        f"| 95% 구간 [{c5['lo']:+.4f}, {c5['hi']:+.4f}]")
    log(f"  C6 세 라벨 밖 15개 라벨 SK recall 평균 Δ(H13 − V11) {c6:+.4f} ({c6:+.6f}) (기준 ≥ −0.005) -> {tf(c6 >= -0.005)}")
    log(f"  (기각 규칙) Δ_SK(H13 − V11) ≤ 0 -> {tf(c1['v'] <= 0)} | P(Δ>0) < 0.70 -> {tf(c1['p'] < 0.70)} | "
        f"Δ_SK(H13 − D4T) ≤ 0 -> {tf(c4['v'] <= 0)} | (C2의 Δ̄ < −0.0020은 sim_h13.log, P0는 p0_eval.log)")
    q = NUM[("D4T", "V11", "SK")]
    log(f"  (참고) D4T: 게이트 뒤 {ba(R['D4T']['M2']):.4f}, SK {ba(R['D4T']['SK']):.4f} | Δ_SK(D4T − V11) {qline(q)}")
    log(f"  재현 점검: R1 {'맞음' if r1 else '틀림'}{' (이 PC M2 표시만)' if SITE == 'wsl' else ''}, R2 {'맞음' if r2 else '틀림'}, "
        f"R4 {'맞음' if r4 else '틀림'}, R5 {'맞음' if r5 else '틀림'}, R3은 sim_h13.log")
    if args.selftest:
        log(f"  selftest: 전문가 자리에 같은 v9 4B를 넣었으므로 H13 = H13s (SK argmax 다른 지문 {int((R['H13']['SK'] != R['H13s']['SK']).sum())}개, 기대 0)")
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    js = dict(selftest=args.selftest, site=SITE,
              C1=dict(v=c1["v"], p=c1["p"], npos=c1["npos"], lo=c1["lo"], hi=c1["hi"], fd=c1["fd"], ok=bool(c1_ok)),
              C4=dict(v=c4["v"], p=c4["p"], npos=c4["npos"], ok=bool(c4["v"] > 0)), C5=dict(v=c5["v"], p=c5["p"], npos=c5["npos"], ok=bool(c5["v"] > 0)),
              C6=dict(v=c6, ok=bool(c6 >= -0.005)), R=dict(R1=bool(r1), R2=bool(r2), R4=bool(r4), R5=bool(r5)),
              SK={a: ba(R[a]["SK"]) for a in ARMS}, M2={a: ba(R[a]["M2"]) for a in ARMS}, T=TE)
    JSON_OUT.write_text(json.dumps(js, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log(f"  판정 숫자 저장: {JSON_OUT}")
    if not (r1 and r2 and r4 and r5):
        log(f"{FAIL}: 재현 점검 R1·R2·R4·R5 어긋남")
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
