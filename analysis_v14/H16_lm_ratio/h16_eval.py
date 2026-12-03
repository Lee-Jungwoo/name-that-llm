"""실험 14-H16 OOF 평가 (design.md 6장, 6.3절 R1·R2·R4·R5·R6·R8, 7장 C1·C4·C5·C6, 8장 함께 보고). CPU만, 학습 없음.
(analysis_v14/H19_pair_wide/h19_eval.py의 bootstrap·fold별 Δ·고침/망침·8쌍 표·목표 밖 recall 코드를 복사해 군을 바꿨습니다. 원본은 고치지 않음.)

군 (G = V11 게이트 뒤 log 확률, 4쌍 고정 gem·glm·fg53·fgfl, 게이트 뒤 G 1·2순위가 쌍인 행만, β 0.5):
  V11     G 그대로                                                         기준
  H16     z = 100·(s_a − s_b), seed 0 E2 OOF 점수, fold 밖 치우침 + T(격자 0.05 ~ 50)        판정군
  H16s    같은 계산, seed 1 E2 OOF 점수 (C5, --interim이면 없음)
  C4      v4 4B 로짓 a − b, fold 밖 T만(격자 0.05 ~ 3) (= H19 C4, S2 s2_ref.py)
  H16e1   seed 0 E1 점수(train 안 봄), H16과 같은 보정                        진단
  C4b     v4 4B, H16 보정(치우침 + T)                                         참고
  H16_b0.25 / b0.75 / b1   H16과 같은 z̃, β만 다름                            참고(사후 선택 금지)
점수: out/v14/H16/k_p0/h16_scores_G_s0.npz, k_m1/h16_scores_F_s0.npz, k_m2/h16_scores_{G,F}_s1.npz.
--selftest: v9 4B 로짓 / 100을 가짜 점수로 경로를 돌고(숫자 무관), v4 로짓 / 100 가짜 점수의 H16이 C4b와 같은지(점검) 봅니다.
지표: M2 게이트 뒤(재분배 뒤) argmax, SK = sinkhorn_balance(G′)(ρ 0.35, 10회, damping 0.5) argmax (주).
bootstrap: 프롬프트 150개 단위 paired 1,000회, rng seed 0. 판정 숫자 out/v14/H16/h16_eval.json (sim_h16.py가 종합에 씀).
사용: .venv/bin/python -I -W ignore analysis_v14/H16_lm_ratio/h16_eval.py [--interim] [--selftest]
"""
import argparse
import json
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
from h1lib import DEB_PATHS, LABELS as LABELS_H1, ROOT, W_BASE, Blend, bas, load_base, load_deb, sinkhorn_balance  # noqa: E402
from h16lib import (BETA, K, LABELS, OUT, PAIRS, TARGET_LABELS, TGRID_H16, L, fake_scores, load_scores, nested_cal,  # noqa: E402
                    pair_sets, redistribute, save_fake_npz, top2, zmap_lm, zmap_v4)

ap = argparse.ArgumentParser()
ap.add_argument("--interim", action="store_true", help="본 1 뒤: H16s 없이 (design 5.1절 중간 멈춤)")
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
DONE, FAIL = "### H16 평가 끝", "### H16 평가 실패"
T0 = time.time()
TOL = 0.0005
V11_REF = dict(LORA=0.6072, M1=0.6342, M2=0.6420, SK=0.6446)                       # R1
R4_REF = dict(C4_M2=0.6457, C4_SK=0.6468, C4_gem_acc=0.6698, C4_gem_SK=0.6457, C4b_SK=0.6475)  # R4 (s2_ref.log)
R5_REF = {"gem": (226, 215, 300, 0.6465, 0.6913), "glm": (168, 118, 300, 0.5847, 0.6275),
          "fg53": (88, 52, 299, 0.5000, 0.6333), "fgfl": (97, 56, 299, 0.6250, 0.6971)}  # A, S, P, V11 쌍 안 정확도, V11 쌍 AUC
PAIRS8 = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
          ("claude-fable-5", "glm-5.3"), ("gpt-5.6-luna", "gpt-5.6-sol"), ("gemini-3.6-flash", "gemini-3.7-flash"),
          ("gpt-5.6-sol", "gpt-5.6-terra"), ("gpt-5.5", "kimi-k3")]  # h19_eval.py와 같음
SUB = "selftest/" if args.selftest else ""
JSON_OUT = OUT / f"{SUB}h16_eval{'_interim' if args.interim else ''}.json"


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def main():
    assert LABELS == LABELS_H1
    D = load_base()
    y, fold, pid, folds = D["y"], D["fold"], D["pid"], D["folds"]
    N = len(y)
    deb = load_deb(DEB_PATHS["H4"], D)
    v4f = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    assert (v4f["y"] == y).all() and (v4f["fold"] == fold).all() and list(v4f["labels"]) == LABELS
    v4 = v4f["lora_oof"].astype(np.float64)
    b = Blend(D["ng"], D["lora"], deb, y, folds)
    BL = b.blend(W_BASE)
    G = b.gate(BL)
    SK0 = sinkhorn_balance(G)
    log(f"== 0. 입력 {el()} | {'selftest: 가짜 점수 = v9 4B 로짓 / 100' if args.selftest else 'out/v14/H16/k_*'} | interim {args.interim}")
    paths = {("G", 0): OUT / f"{SUB}k_p0/h16_scores_G_s0.npz", ("F", 0): OUT / f"{SUB}k_m1/h16_scores_F_s0.npz",
             ("G", 1): OUT / f"{SUB}k_m2/h16_scores_G_s1.npz", ("F", 1): OUT / f"{SUB}k_m2/h16_scores_F_s1.npz"}
    if args.selftest:
        fk = fake_scores(D["lora"], D)
        fk1 = fake_scores(D["lora"] * 0.9 + D["ng"] * 0.1, D)
        save_fake_npz(fk, D, {"G": paths[("G", 0)], "F": paths[("F", 0)]})
        save_fake_npz(fk1, D, {"G": paths[("G", 1)], "F": paths[("F", 1)]})
    SC = {k: load_scores(p, D) for k, p in paths.items() if not (args.interim and k[1] == 1)}
    for k, s in SC.items():
        log(f"  [R8] {k[0]} seed {k[1]}: {s['path']} | labels {s['labels']} | ids·y·fold = oof_v10·oof_v4, s_e2·s_e1 유한 -> 맞음")
    S0 = {"G": SC[("G", 0)], "F": SC[("F", 0)]}
    zH, calH, ztH = zmap_lm(S0, y, fold, "s_e2")
    zE1, calE1, ztE1 = zmap_lm(S0, y, fold, "s_e1")
    zC4, calC4, ztC4 = zmap_v4(v4, y, fold, False)
    zC4b, calC4b, ztC4b = zmap_v4(v4, y, fold, True)
    GT = {"V11": G, "H16": redistribute(G, zH, BETA), "C4": redistribute(G, zC4, BETA), "H16e1": redistribute(G, zE1, BETA),
          "C4b": redistribute(G, zC4b, BETA)}
    if not args.interim:
        zS, calS, ztS = zmap_lm({"G": SC[("G", 1)], "F": SC[("F", 1)]}, y, fold, "s_e2")
        GT["H16s"] = redistribute(G, zS, BETA)
    for bt in (0.25, 0.75, 1.0):
        GT[f"H16_b{bt:g}"] = redistribute(G, zH, bt)
    ARMS = list(GT)
    SKL = {a: (SK0 if a == "V11" else sinkhorn_balance(GT[a])) for a in ARMS}
    R = {a: dict(M2=GT[a].argmax(1), SK=SKL[a].argmax(1)) for a in ARMS}
    ba = lambda pred, idx=slice(None): bas(y[idx], pred[idx])
    per_fold = lambda pred: [ba(pred, bb) for _, bb in folds]

    # ------------------------------------------------------------ 재현 점검
    log(f"\n== 1. 재현 점검 (design 6.3절, 하나라도 어긋나면 멈추고 S2에 알림) {el()}")
    r1 = True
    for key, ref in V11_REF.items():
        v = ba(D["lora"].argmax(1)) if key == "LORA" else ba(BL.argmax(1)) if key == "M1" else ba(R["V11"][key])
        okk = abs(v - ref) <= TOL
        r1 &= okk
        log(f"  R1 V11 {key}: {v:.4f} (기대 {ref} ± {TOL}) {'맞음' if okk else '틀림'}")
    g0 = redistribute(G, zH, 0.0)
    mx = float(np.abs(g0 - G).max())
    dm2, dsk = int((g0.argmax(1) != R["V11"]["M2"]).sum()), int((sinkhorn_balance(g0).argmax(1) != R["V11"]["SK"]).sum())
    r2 = mx < 1e-9 and dm2 == 0 and dsk == 0
    log(f"  R2 β = 0 (H16 z̃): G′ − G 최대 절대 차이 {mx:.2g}, argmax 다른 지문 게이트 뒤 {dm2} / SK {dsk} (기대 0) {'맞음' if r2 else '틀림'}")
    a0, b0 = L[PAIRS["gem"][0]], L[PAIRS["gem"][1]]
    Agem, Sgem, Pgem, yagem = pair_sets(G, y, *PAIRS["gem"])
    dgem = G[:, a0] - G[:, b0]
    mine4 = dict(C4_M2=ba(R["C4"]["M2"]), C4_SK=ba(R["C4"]["SK"]),
                 C4_gem_acc=float((((0.5 * dgem + 0.5 * ztC4["gem"]) > 0) == yagem)[Sgem].mean()),
                 C4_gem_SK=ba(sinkhorn_balance(redistribute(G, {(a0, b0): zC4[(a0, b0)]}, BETA)).argmax(1)), C4b_SK=ba(R["C4b"]["SK"]))
    r4 = all(abs(mine4[k] - R4_REF[k]) <= TOL for k in R4_REF)
    log(f"  R4 C4: 4쌍 게이트 뒤 {mine4['C4_M2']:.4f} / SK {mine4['C4_SK']:.4f}, gem 섞은 쌍 안 정확도 {mine4['C4_gem_acc']:.4f}, gem만 SK "
        f"{mine4['C4_gem_SK']:.4f}; C4b 4쌍 SK {mine4['C4b_SK']:.4f} (기대 {R4_REF} ± {TOL}) {'맞음' if r4 else '틀림'} | "
        f"C4 T {[calC4[p][1] for p in PAIRS]}")
    r5 = True
    for nm, (la, lb) in PAIRS.items():
        A, S, P, ya = pair_sets(G, y, la, lb)
        d = G[:, L[la]] - G[:, L[lb]]
        acc, auc = float(((d > 0) == ya)[S].mean()), float(roc_auc_score(ya[P], d[P]))
        ref = R5_REF[nm]
        okk = (int(A.sum()), int(S.sum()), int(P.sum())) == ref[:3] and abs(acc - ref[3]) < 6e-5 and abs(auc - ref[4]) < 6e-5
        r5 &= okk
        log(f"  R5 {nm}: A {A.sum()} / S {S.sum()} / P {P.sum()}, V11 쌍 안 정확도 {acc:.4f}, 쌍 AUC {auc:.4f} (기대 {ref}) {'맞음' if okk else '틀림'}")
    r6 = True
    for nm, (la, lb) in PAIRS.items():
        a, bb = L[la], L[lb]
        for key, scs, cal in (("s_e2", S0, calH),) + ((("s_e2", {"G": SC[("G", 1)], "F": SC[("F", 1)]}, calS),) if not args.interim else ()):
            sc = scs["G" if nm == "gem" else "F"]
            z = 100.0 * (sc[key][:, sc["labels"].index(la)] - sc[key][:, sc["labels"].index(lb)])
            for k in range(5):
                yk = y.copy()
                m = np.where(fold == k)[0]
                yk[m] = np.random.default_rng(100 + k).permutation(y[m])
                _, Ts2, bs2 = nested_cal(z, yk, fold, a, bb, True, TGRID_H16)
                r6 &= Ts2[k] == cal[nm][1][k] and bs2[k] == cal[nm][0][k]
    log(f"  R6 nested 누수: fold k 행의 y를 섞어(seed 100 + k) 다시 정한 b_k·T_k가 같음 (4쌍 × 5 fold{' × seed 2개' if not args.interim else ''}) -> "
        f"{'맞음' if r6 else '틀림'}")
    rself = True
    if args.selftest:  # v4 로짓 / 100 가짜 점수의 H16 계산 = C4b
        f4 = fake_scores(v4, D)
        z4, _, _ = zmap_lm(f4, y, fold, "s_e2")
        g4 = redistribute(G, z4, BETA)
        dd = float(np.abs(g4 - GT["C4b"]).max())
        same_sk = (sinkhorn_balance(g4).argmax(1) == R["C4b"]["SK"]).all()
        rself = dd < 1e-6 and same_sk
        log(f"  selftest: v4 로짓 / 100 가짜 점수로 만든 H16 G′ − C4b G′ 최대 절대 차이 {dd:.2g}, SK argmax 같음 {same_sk} -> {'맞음' if rself else '틀림'}")
    log("  R3(test 경로 V11 = out/v12/H3/sim_runs.csv ba_BASE)는 sim_h16.py, R7은 build_data.log, R8 커널 부분은 커널 로그")
    if not (r1 and r2 and r4 and r5 and r6 and rself):
        log(f"{FAIL}: 재현 점검 어긋남 (R1 {tf(r1)}, R2 {tf(r2)}, R4 {tf(r4)}, R5 {tf(r5)}, R6 {tf(r6)}, selftest {tf(rself)})")
        sys.exit(2)

    # ------------------------------------------------------------ bootstrap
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
        return (f"{q['v']:+.4f} ({q['v']:+.6f}) [{q['lo']:+.4f}, {q['hi']:+.4f}] P(Δ>0) {q['p']:.3f} | fold별 "
                + " / ".join(f"{x:+.4f}" for x in q["fd"]) + f" | Δ>0 fold {q['npos']}/5")

    METRICS = [("M2", "M2 게이트 뒤(재분배 뒤)"), ("SK", "SK 게이트 뒤 + Sinkhorn (주)")]
    log(f"\n== 2. 군별 OOF BA (n = {N}, 95% 구간은 프롬프트 bootstrap) {el()}")
    for a in ARMS:
        log(f"  [{a}]")
        for key, lab in METRICS:
            log(f"    {lab:24s} {ci(R[a][key])} | fold별 " + " / ".join(f"{x:.4f}" for x in per_fold(R[a][key])))
    log(f"\n  요약 표   {'M2':>7s} {'SK':>7s}")
    for a in ARMS:
        log(f"  {a:10s} {ba(R[a]['M2']):7.4f} {ba(R[a]['SK']):7.4f}")

    log("\n== 3. 차이: 점 추정 [95% 구간] P(Δ>0) | fold별 Δ | Δ>0 fold 수 (프롬프트 150개 paired bootstrap 1,000회, seed 0)")
    COMPS = [("H16", "V11"), ("C4", "V11"), ("H16", "C4"), ("H16e1", "V11"), ("C4b", "V11")]
    if not args.interim:
        COMPS.insert(1, ("H16s", "V11"))
    COMPS += [(f"H16_b{bt:g}", "V11") for bt in (0.25, 0.75, 1.0)]
    NUM = {}
    for bn, an in COMPS:
        log(f"  [{bn} − {an}]{' (참고, 판정 안 함)' if bn.startswith('H16_b') or bn in ('H16e1', 'C4b') else ''}")
        for key, lab in METRICS:
            q = NUM[(bn, an, key)] = paired(R[bn][key], R[an][key])
            log(f"    {lab:24s}: {qline(q)}")

    skV = R["V11"]["SK"]
    okV = skV == y
    FB = {}
    log(f"\n== 4. 고침 / 망침 (SK argmax, 2,699행, 기준 V11) {el()}")
    for a in ARMS[1:]:
        p = R[a]["SK"]
        ch = p != skV
        fix, brk = int((ch & (p == y) & ~okV).sum()), int((ch & okV & (p != y)).sum())
        FB[a] = (fix, brk)
        log(f"  {a:10s} vs V11: SK 예측이 바뀐 지문 {int(ch.sum())}, 고침 {fix} / 망침 {brk} (고침 − 망침 {fix - brk:+d})")

    # ------------------------------------------------------------ 쌍별 표 (8장)
    log(f"\n== 5. 쌍별 표 (S = G 1·2순위가 쌍이고 정답 쌍 안, P = 정답 쌍 안) {el()}")
    v9 = D["lora"].astype(np.float64)
    PT = {}
    skH, skC = R["H16"]["SK"], R["C4"]["SK"]
    for nm, (la, lb) in PAIRS.items():
        a, bb = L[la], L[lb]
        A, S, P, ya = pair_sets(G, y, la, lb)
        d = G[:, a] - G[:, bb]
        okG = (d > 0) == ya
        okv9 = ((v9[:, a] - v9[:, bb]) > 0) == ya
        row = dict(A=int(A.sum()), S=int(S.sum()), P=int(P.sum()), accG=float(okG[S].mean()), aucG=float(roc_auc_score(ya[P], d[P])))
        arms = [("H16", ztH, calH), ("H16e1", ztE1, calE1), ("C4", ztC4, calC4)] + ([("H16s", ztS, calS)] if not args.interim else [])
        for an, zt, cal in arms:
            zc = zt[nm]
            dm = 0.5 * d + 0.5 * zc
            okz, okm = (zc > 0) == ya, (dm > 0) == ya
            wG, wv9 = S & ~okG, S & ~okv9
            skA = R[an]["SK"]
            row[an] = dict(b=cal[nm][0], T=cal[nm][1], acc_z=float(okz[S].mean()), auc_z=float(roc_auc_score(ya[P], zc[P])),
                           acc_mix=float(okm[S].mean()), auc_mix=float(roc_auc_score(ya[P], dm[P])),
                           ov_G=float((wG & ~okz).sum() / max(wG.sum(), 1)), ov_v9=float((wv9 & ~okz).sum() / max(wv9.sum(), 1)),
                           fix_S=int((S & (skA == y) & ~okV).sum()), brk_S=int((S & okV & (skA != y)).sum()),
                           sp_G=float(spearmanr(zc[P], d[P])[0]))
        PT[nm] = row
        log(f"  [{nm}] {la} · {lb} | A {row['A']} | S {row['S']} | P {row['P']} | V11 쌍 안 정확도(S) {row['accG']:.4f}, 쌍 AUC(P) {row['aucG']:.4f}")
        for an, _, _ in arms:
            r = row[an]
            log(f"    {an:6s} b_k {r['b']} T_k {r['T']}{' (T 격자 끝 50)' if 50 in r['T'] else ''} | z̃ 단독 쌍 안 정확도 {r['acc_z']:.4f} / 쌍 AUC "
                f"{r['auc_z']:.4f} | 섞은 d′ 쌍 안 정확도 {r['acc_mix']:.4f} / 쌍 AUC {r['auc_mix']:.4f} | 오답 겹침 vs V11 G {r['ov_G']:.4f}, "
                f"vs v9 {r['ov_v9']:.4f} | S에서 SK 고침 {r['fix_S']} / 망침 {r['brk_S']} | Spearman(z̃, G_a − G_b) {r['sp_G']:.4f}")
    log("\n  쌍 하나씩만 넣었을 때 SK Δ (쌍별 몫, 같은 z̃·β 0.5):")
    ONE = {}
    for nm, (la, lb) in PAIRS.items():
        key = (L[la], L[lb])
        vals = []
        for an, zm in (("H16", zH), ("C4", zC4)):
            sk1 = sinkhorn_balance(redistribute(G, {key: zm[key]}, BETA)).argmax(1)
            vals.append(ba(sk1) - ba(skV))
        ONE[nm] = vals
        log(f"    {nm}: H16 {vals[0]:+.4f} | C4 {vals[1]:+.4f}")

    def pair_stats(p, lp, a, bb):  # h19_eval.py(= pair_v10_v11.py)와 같음
        ia, ib = L[a], L[bb]
        ab_, ba_ = int(((y == ia) & (p == ib)).sum()), int(((y == ib) & (p == ia)).sum())
        ra, rb = (p[y == ia] == ia).mean(), (p[y == ib] == ib).mean()
        m = np.isin(y, [ia, ib])
        auc = roc_auc_score(y[m] == ia, lp[m, ia] - lp[m, ib])
        return ab_ + ba_, ab_, ba_, ra, rb, auc

    ORD = ["V11", "C4", "H16"]
    LPK = {"gate": GT, "sk": SKL}
    MUT8 = {}
    for kind, lab in (("gate", "게이트 뒤(재분배 뒤)"), ("sk", "SK (게이트 뒤 + Sinkhorn)")):
        log(f"\n== 6. 8쌍 표, {lab}: V11 → C4 → H16 {el()}")
        log("| 쌍 | 상호 오답 | A→B / B→A | recall A | recall B | 쌍 AUC |")
        log("|---|---|---|---|---|---|")
        tot = {x: 0 for x in ORD}
        for a, bb in PAIRS8:
            s = {x: pair_stats(LPK[kind][x].argmax(1), LPK[kind][x], a, bb) for x in ORD}
            v, c, h = (s[x] for x in ORD)
            for x in ORD:
                tot[x] += s[x][0]
            log(f"| {a} · {bb} | {v[0]} → {c[0]} → {h[0]} ({h[0] - v[0]:+d}) | {v[1]}/{v[2]} → {c[1]}/{c[2]} → {h[1]}/{h[2]} | "
                f"{v[3]:.3f} → {c[3]:.3f} → {h[3]:.3f} | {v[4]:.3f} → {c[4]:.3f} → {h[4]:.3f} | {v[5]:.3f} → {c[5]:.3f} → {h[5]:.3f} |")
        wrong = {x: int((LPK[kind][x].argmax(1) != y).sum()) for x in ORD}
        MUT8[kind] = dict(tot=tot, wrong=wrong)
        log("쌍 8개 상호 오답 합 " + " → ".join(str(tot[x]) for x in ORD) + " | 전체 오답 " + " → ".join(str(wrong[x]) for x in ORD))

    others = [k for k in range(K) if LABELS[k] not in TARGET_LABELS]
    rec = lambda p: np.array([(p[y == k] == k).mean() for k in range(K)])
    rV = rec(skV)
    RECD = {}
    log(f"\n== 7. 목표 밖 recall: 목표 5개 라벨을 뺀 {len(others)}개 라벨 SK recall 평균 {el()}")
    for a in [x for x in ("H16", "H16s", "C4") if x in R]:
        rA = rec(R[a]["SK"])
        RECD[a] = float(rA[others].mean() - rV[others].mean())
        log(f"  {a}: V11 {rV[others].mean():.4f} → {rA[others].mean():.4f}, Δ {RECD[a]:+.4f} ({RECD[a]:+.6f}) | 목표 라벨 recall V11 → {a}: "
            + ", ".join(f"{LABELS[k]} {rV[k]:.3f}→{rA[k]:.3f}" for k in range(K) if LABELS[k] in TARGET_LABELS))

    log("\n== 8. LM 점수 정보 (train 지문 평균 s_e2, nats/토큰; 라벨 LM별 × 정답 라벨)")
    for key, sc in SC.items():
        hdr = " | ".join(sc["labels"])
        log(f"  [{key[0]} seed {key[1]}] LM: {hdr}")
        for t in TARGET_LABELS + ["(목표 밖 13개)"]:
            m = np.isin(y, others) if t.startswith("(") else (y == L[t])
            log(f"    정답 {t:22s} ({int(m.sum()):4d}) " + " | ".join(f"{sc['s_e2'][m, j].mean():.4f}" for j in range(len(sc["labels"]))))

    # ------------------------------------------------------------ 판정 입력
    c1 = NUM[("H16", "V11", "SK")]
    c4 = NUM[("H16", "C4", "SK")]
    c1_ok = c1["v"] >= 0.004 - 1e-12 and c1["p"] >= 0.90 and c1["npos"] >= 4
    c4_ok = c4["v"] > 0
    c6_ok = RECD["H16"] >= -0.005 - 1e-12
    c5 = NUM.get(("H16s", "V11", "SK"))
    log(f"\n== 판정 입력 (design 7장 C1·C4·C5·C6, 실행 전 고정. 판정은 S2; C2·C3은 sim_h16.log){' — 본 1 중간 평가(H16s 없음)' if args.interim else ''} {el()}")
    log(f"  C1 Δ_SK(H16 − V11) {c1['v']:+.4f} ({c1['v']:+.6f}) (기준 ≥ +0.004) -> {tf(c1['v'] >= 0.004 - 1e-12)} | P(Δ>0) {c1['p']:.3f} "
        f"(기준 ≥ 0.90) -> {tf(c1['p'] >= 0.90)} | Δ>0 fold {c1['npos']}/5 (기준 ≥ 4) -> {tf(c1['npos'] >= 4)} | 95% 구간 "
        f"[{c1['lo']:+.4f}, {c1['hi']:+.4f}] | fold별 " + " / ".join(f"{x:+.4f}" for x in c1["fd"]) + f" | C1 -> {tf(c1_ok)}")
    log(f"  C4 Δ_SK(H16 − C4) {c4['v']:+.4f} ({c4['v']:+.6f}) (기준 > 0) -> {tf(c4_ok)} | P(Δ>0) {c4['p']:.3f}, Δ>0 fold {c4['npos']}/5")
    if c5 is not None:
        log(f"  C5 Δ_SK(H16s − V11) {c5['v']:+.4f} ({c5['v']:+.6f}) (기준 > 0) -> {tf(c5['v'] > 0)} | P(Δ>0) {c5['p']:.3f}, Δ>0 fold {c5['npos']}/5")
    else:
        log("  C5 Δ_SK(H16s − V11): 본 2 뒤 (이번은 중간 평가)")
    log(f"  C6 목표 밖 13개 라벨 SK recall 평균 Δ(H16 − V11) {RECD['H16']:+.4f} ({RECD['H16']:+.6f}) (기준 ≥ −0.005) -> {tf(c6_ok)}")
    log(f"  (중간 멈춤·기각 규칙) Δ_SK(H16 − V11) ≤ 0 -> {tf(c1['v'] <= 0)} | P(Δ>0) < 0.70 -> {tf(c1['p'] < 0.70)} | Δ_SK(H16 − C4) ≤ 0 -> "
        f"{tf(c4['v'] <= 0)} | (C2 Δ̄ < −0.0020은 sim_h16.log)")
    q = NUM[("C4", "V11", "SK")]
    log(f"  (참고) Δ_SK(C4 − V11) {qline(q)} | H16e1 − V11 {NUM[('H16e1', 'V11', 'SK')]['v']:+.4f} | C4b − V11 {NUM[('C4b', 'V11', 'SK')]['v']:+.4f} | "
        f"β 0.25 / 0.75 / 1: " + " / ".join(f"{NUM[(f'H16_b{bt:g}', 'V11', 'SK')]['v']:+.4f}" for bt in (0.25, 0.75, 1.0)))
    log(f"  (부 지표) 게이트 뒤 BA V11 {ba(R['V11']['M2']):.4f}, H16 {ba(R['H16']['M2']):.4f}, C4 {ba(R['C4']['M2']):.4f} | 고침/망침 H16 "
        f"{FB['H16'][0]}/{FB['H16'][1]} | 8쌍 상호 오답 SK V11 → C4 → H16 " + " → ".join(str(MUT8['sk']['tot'][x]) for x in ORD))
    log(f"  재현 점검: R1 {tf(r1)}, R2 {tf(r2)}, R4 {tf(r4)}, R5 {tf(r5)}, R6 {tf(r6)}{', selftest ' + tf(rself) if args.selftest else ''} (모두 맞음), R3은 sim_h16.log")
    js = dict(interim=args.interim, selftest=args.selftest,
              C1=dict(v=c1["v"], p=c1["p"], npos=c1["npos"], lo=c1["lo"], hi=c1["hi"], fd=c1["fd"], ok=bool(c1_ok)),
              C4=dict(v=c4["v"], p=c4["p"], npos=c4["npos"], lo=c4["lo"], hi=c4["hi"], fd=c4["fd"], ok=bool(c4_ok)),
              C5=(dict(v=c5["v"], p=c5["p"], npos=c5["npos"], ok=bool(c5["v"] > 0)) if c5 else None),
              C6=dict(v=RECD["H16"], ok=bool(c6_ok)), recall_out=RECD,
              diff={f"{bn}-{an}": {k2: (NUM[(bn, an, k2)]["v"], NUM[(bn, an, k2)]["p"], NUM[(bn, an, k2)]["npos"]) for k2 in ("M2", "SK")}
                    for bn, an in COMPS},
              fixbrk={a: list(v) for a, v in FB.items()}, pair_table=PT, one_pair=ONE, mut8=MUT8,
              SK={a: ba(R[a]["SK"]) for a in ARMS}, M2={a: ba(R[a]["M2"]) for a in ARMS},
              cal=dict(H16=calH, H16e1=calE1, C4=calC4, C4b=calC4b, **({"H16s": calS} if not args.interim else {})),
              R=dict(R1=bool(r1), R2=bool(r2), R4=bool(r4), R5=bool(r5), R6=bool(r6)))
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(js, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log(f"  판정 숫자 저장: {JSON_OUT}")
    log(f"{DONE} {el()}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
