"""실험 14-H22 OOF 평가 (design.md 4.4절 군, 5.3절 SK, 5.5절 R1·R2·R4·R5·R6, 6장 보고 항목, 7장 C1·C4·C5·C6). CPU만, 재학습 없음.
(analysis_v14/H10_pair_ngram/h10_eval.py를 복사해 군 만드는 부분을 바꿨습니다: 전문가 OOF z 대신 교차 인코더 짝 점수로 OOF m18 묶음에서
 행마다 z를 계산하고(h22lib), X_p 슬롯만 nested T로 재분배합니다. D4P는 H19 C4(nested T)와 같은 군입니다. 원본은 고치지 않았습니다.)

군 (G = V11 게이트 뒤 log 확률 하나. 게이트 특화 LR 입력 ng·4B·deb는 V11 그대로). OOF m18 = 2,699행, 묶음 = fast_clusters(0.9, train 197묶음):
  V11       G 그대로                                                                          (기준)
  H22       교차 인코더 z(학습 후 s), X_p 슬롯만, T_{p,k} nested(H22 격자), β 0.5                  판정군
  D4P       v4 4B 로짓 a − b, A_p 모든 슬롯, nested T (H19 C4와 같음), β 0.5                     대조 (C4)
  H22s      H22와 같고 학습 seed 142 (xenc_scores_s142.parquet이 있을 때만)                       대조 (C5)
  참고(판정 안 함): H22_fullT (T 전체 OOF), H22_S1H (학습 전 s_s1h, nested T), H22_b0.25·b0.75·b1 (β만 바꿈),
           D4P_X (D4P를 X_p 슬롯에만, D4P T), H22_sign (c 대신 부호 ±1, nested T)
지표: M2 게이트 뒤(재분배 뒤) argmax, SK = sinkhorn_balance(G′)(ρ 0.35, 10회, damping 0.5, 2,699행) argmax(주 지표).
bootstrap: 프롬프트 150개 단위 1,000회, rng seed 0. 8쌍 지표는 analysis_v12/pair_table/pair_v10_v11.py의 PAIRS·pair_stats를 옮겨 씀.
C2·C3(G2 test 경로)와 R3·R5(시나리오)는 sim_h22.py. 판정 숫자는 out/v14/H22/h22_eval[_selftest].json에도 씁니다(sim_h22.py가 종합 줄에 씀).

사용: .venv/bin/python -I -W ignore analysis_v14/H22_pair_xenc/h22_eval.py [--scores ...s42.parquet] [--scores_s ...s142.parquet]
      --selftest: 교차 인코더 s 자리에 가짜 s(i, j) = d_i − d_j (d = v9 4B 로짓 a − b, analysis_v10/oof_v10.npz lora_logits) (설계 5.5절)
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
sys.path.insert(0, str(HERE.parent.parent / "analysis_v12/H1_blend_w"))
sys.path.insert(0, str(HERE.parent.parent / "analysis_v11/H1_assign"))
sys.path.insert(0, str(HERE))
from h1lib import DEB_PATHS, LABELS, ROOT, W_BASE, Blend, bas, load_base, load_deb, sinkhorn_balance  # noqa: E402
from common import CLUSTER_DISTANCE, fast_clusters, load_oof  # noqa: E402
from h22lib import (BETA, NAMES, PAIRS as EXP, SCORES, TARGET5, XScores, ab, d4p_T_table, d4p_lists, fake_scores,  # noqa: E402
                    inference_pairs, nested_T, partner_struct, redistribute_nested, redistribute_slots, sign_scores, top2, v4_zx, zvals)

DONE, FAIL = "### H22 평가 끝", "### H22 평가 실패"
T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--scores", default=str(SCORES[42]))
ap.add_argument("--scores_s", default=str(SCORES[142]), help="H22s (seed 142). 없으면 H22s 군 없이")
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--json_out", default="", help="판정 숫자 JSON 경로(기본: out/v14/H22/h22_eval[_selftest].json). H51용 선택 인자")
args = ap.parse_args()
TOL = 0.0005
K = len(LABELS)
L2I = {l: i for i, l in enumerate(LABELS)}
PAIRS8 = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
          ("claude-fable-5", "glm-5.3"), ("gpt-5.6-luna", "gpt-5.6-sol"), ("gemini-3.6-flash", "gemini-3.7-flash"),
          ("gpt-5.6-sol", "gpt-5.6-terra"), ("gpt-5.5", "kimi-k3")]  # pair_v10_v11.py
V11_REF = dict(LORA=0.6072, M1=0.6342, M2=0.6420, SK=0.6446)  # 설계 5.5절 R1
R4_REF = dict(M2=0.6457, SK=0.6468, dSK=0.0022, P=0.807)        # R4 (H19 C4)
R5_REF = {"gem": (226, 215, 171, 160), "glm": (168, 118, 114, 76), "fg53": (88, 52, 52, 26), "fgfl": (97, 56, 56, 29)}  # 설계 2.2절
R5_SUM = dict(v11=174, d4pn=179, xs=291)
BREF = [0.25, 0.75, 1.0]
JSON_OUT = ROOT / ("out/v14/H22/h22_eval_selftest.json" if args.selftest else "out/v14/H22/h22_eval.json")
if args.json_out:
    JSON_OUT = Path(args.json_out).resolve()


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def load_scores(path, ids, lab):
    df = pd.read_parquet(path)
    ok = bool((df.id_i.astype(str).values == ids[df.i.values]).all() and (df.id_j.astype(str).values == ids[df.j.values]).all())
    assert ok, f"{path}: id_i·id_j가 train id와 다릅니다"
    log(f"  {lab}: {path} | {len(df):,}행 | 수정 시각 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(Path(path).stat().st_mtime))} | id 같음 {ok}")
    return df


def main():
    D = load_base()
    y, fold, pid, folds = D["y"], D["fold"], D["pid"], D["folds"]
    N = len(y)
    _, _, train = load_oof()
    assert (train.id.values == D["ids"]).all()
    ids = train.id.astype(str).values
    deb = load_deb(DEB_PATHS["H4"], D)
    v4f = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    assert (v4f["y"] == y).all() and (v4f["fold"] == fold).all()
    v4 = v4f["lora_oof"]
    b = Blend(D["ng"], D["lora"], deb, y, folds)  # V11 (h1lib, 기본 lsm)
    BL = b.blend(W_BASE)
    G = b.gate(BL)
    cl = fast_clusters(train.text.values.tolist(), CLUSTER_DISTANCE)
    log(f"== 0. 입력 {el()}")
    log(f"  n-gram·4B(v9): analysis_v10/oof_v10.npz | DeBERTa: {DEB_PATHS['H4']} | 지문 {N}개, 프롬프트 {len(np.unique(pid))}개, "
        f"묶음(fast_clusters {CLUSTER_DISTANCE}) {len(np.unique(cl))}개 | β {BETA}")
    INF = inference_pairs(pid, y)
    XS = {}
    if args.selftest:
        fk = fake_scores(D["lora"], INF)
        XS["H22"] = XScores(fk, "s", "H22")
        XS["H22_S1H"] = XScores(fk, "s_s1h", "H22_S1H")
        XS["H22s"] = XScores(fk, "s", "H22s")
        log(f"  selftest: 교차 인코더 s 자리 = 가짜 s(i, j) = d_i − d_j (d = v9 4B 로짓 a − b), 순서쌍 {len(fk):,}개 (needed ∪ 진짜 짝)")
    else:
        df = load_scores(args.scores, ids, "H22 (seed 42)")
        XS["H22"] = XScores(df, "s", "H22")
        XS["H22_S1H"] = XScores(df, "s_s1h", "H22_S1H")
        if Path(args.scores_s).exists():
            XS["H22s"] = XScores(load_scores(args.scores_s, ids, "H22s (seed 142)"), "s", "H22s")
        else:
            log(f"  H22s: {args.scores_s} 없음 -> H22s 군 없이 (C5 못 잼)")
    XS["H22_sign"] = sign_scores(XS["H22"])

    # ------------------------------------------------------------ OOF m18 짝 상대·z·T
    src = np.arange(N)
    ST, nA = partner_struct(G, cl, src)
    ZX = {a: zvals(ST, XS[a]) for a in XS}
    TN, TF = {}, {}
    for a in XS:
        TN[a], TF[a] = nested_T(ZX[a], fold, y)
    lists4 = d4p_lists(G, v4, y, fold, sinkhorn_balance)
    T4 = d4p_T_table(lists4)
    log(f"  T_(p,k) nested (fold 0~4) / 전체: " + " | ".join(f"{a} " + ", ".join(f"{n} {TN[a][n]}/{TF[a][n]}" for n in NAMES)
                                                         for a in XS))
    log(f"  D4P T_(p,k) (H19 C4): " + ", ".join(f"{n} {T4[n]}" for n in NAMES))

    GT = {"V11": G}
    for a in [x for x in ("H22", "H22s") if x in XS]:
        GT[a] = redistribute_slots(G, ZX[a], TN[a], BETA, fold)
    GT["D4P"] = redistribute_nested(G, v4, fold, lists4, BETA)
    GT["H22_fullT"] = redistribute_slots(G, ZX["H22"], TF["H22"], BETA)
    GT["H22_S1H"] = redistribute_slots(G, ZX["H22_S1H"], TN["H22_S1H"], BETA, fold)
    for bt in BREF:
        GT[f"H22_b{bt}"] = redistribute_slots(G, ZX["H22"], TN["H22"], bt, fold)
    GT["D4P_X"] = redistribute_slots(G, v4_zx(ST, v4), T4, BETA, fold)
    GT["H22_sign"] = redistribute_slots(G, ZX["H22_sign"], TN["H22_sign"], BETA, fold)
    ARMS = list(GT)
    MAIN = [a for a in ("V11", "H22", "D4P", "H22s") if a in GT]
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
    for a in MAIN:
        log(f"  [{a}]")
        for key, lab in METRICS:
            log(f"    {lab:24s} {ci(R[a][key])} | fold별 " + " / ".join(f"{x:.4f}" for x in per_fold(R[a][key])))

    # ------------------------------------------------------------ 재현 점검
    log(f"\n== 2. 재현 점검 (설계 5.5절, 하나라도 어긋나면 멈추고 S2에 알림) {el()}")
    r1 = True
    for key, ref in V11_REF.items():
        v = ba(D["lora"].argmax(1)) if key == "LORA" else ba(BL.argmax(1)) if key == "M1" else ba(R["V11"][key])
        okk = abs(v - ref) <= TOL
        r1 &= okk
        log(f"  R1 V11 {key}: {v:.4f} (기대 {ref} ± {TOL}) {'맞음' if okk else '틀림'}")
    g0 = redistribute_slots(G, ZX["H22"], TN["H22"], 0.0, fold)
    d_m2 = int((g0.argmax(1) != R["V11"]["M2"]).sum())
    d_sk = int((sinkhorn_balance(g0).argmax(1) != R["V11"]["SK"]).sum())
    r2 = d_m2 == 0 and d_sk == 0 and float(np.abs(g0 - G).max()) < 1e-9
    log(f"  R2 H22 경로에서 β = 0: V11과 argmax가 다른 지문 게이트 뒤 {d_m2}개, SK {d_sk}개 (기대 0), G′ − G 최대 절대 차이 "
        f"{float(np.abs(g0 - G).max()):.2g} {'맞음' if r2 else '틀림'} (시나리오 R2는 sim_h22.py)")
    q4 = paired(R["D4P"]["SK"], R["V11"]["SK"])
    mine4 = dict(M2=ba(R["D4P"]["M2"]), SK=ba(R["D4P"]["SK"]), dSK=q4["v"], P=q4["p"])
    r4 = all(abs(mine4[k] - R4_REF[k]) <= (0.01 if k == "P" else TOL) for k in R4_REF)
    log(f"  R4 D4P(nested T): 게이트 뒤 {mine4['M2']:.4f} / SK {mine4['SK']:.4f}, Δ_SK(D4P − V11) {mine4['dSK']:+.4f}, P {mine4['P']:.3f} "
        f"(기대 {R4_REF['M2']} / {R4_REF['SK']}, +{R4_REF['dSK']}, {R4_REF['P']}; 허용 ±{TOL}, P ±0.01) {'맞음' if r4 else '틀림'}")
    t2 = top2(G)
    r5, tot = True, dict(v11=0, d4pn=0, xs=0)
    XSM = {}
    for n in NAMES:
        a, bb = ab(n)
        A = (t2 == np.sort([a, bb])).all(1)
        S = A & np.isin(y, [a, bb])
        X = np.zeros(N, bool)
        X[ZX["H22"][n][0]] = True
        XSM[n] = (A, S, X, X & S)
        mine = (int(A.sum()), int(S.sum()), int(X.sum()), int((X & S).sum()))
        okk = mine == R5_REF[n] and nA[n] == mine[0]
        r5 &= okk
        d = G[:, a] - G[:, bb]
        dd = GT["D4P"][:, a] - GT["D4P"][:, bb]
        m = X & S
        tot["v11"] += int(((d[m] > 0) == (y[m] == a)).sum())
        tot["d4pn"] += int(((dd[m] > 0) == (y[m] == a)).sum())
        tot["xs"] += int(m.sum())
        log(f"  R5 {n}: A / S / X / X ∩ S {mine} (기대 {R5_REF[n]}) {'맞음' if okk else '틀림'}")
    okk = tot == R5_SUM
    r5 &= okk
    log(f"  R5 4쌍 X ∩ S {tot['xs']}행: V11 sign(d) 맞은 행 {tot['v11']} ({tot['v11'] / tot['xs']:.4f}), D4P 섞음(nested T) 맞은 행 {tot['d4pn']} "
        f"({tot['d4pn'] / tot['xs']:.4f}) (기대 {R5_SUM}) {'맞음' if okk else '틀림'} | 시나리오 X 평균·needed_pairs 재생성은 sim_h22.py")
    r6 = True
    for a in ("H22", "H22_S1H", "H22s"):
        if a in XS:
            am, mr = XS[a].antisym_max(), len(XS[a].missing_rev)
            r6 &= am == 0 and mr == 0
            log(f"  R6 {a}: c(i, j) + c(j, i) 최대 절대값 {am:.3g} (기대 0), 반대 순서가 없는 순서쌍 {mr}개 (기대 0), "
                f"OOF m18 짝 상대 c 모두 있음 (zvals 성공)")
    cover = set(zip(INF.i, INF.j, INF.pair))
    have = set(XS["H22"].s)
    r6 &= cover <= have
    log(f"  R6 needed_pairs ∪ 진짜 짝 {len(cover):,}개 중 점수 표에 없는 순서쌍 {len(cover - have)}개 (기대 0) -> {'맞음' if r6 else '틀림'}")

    log(f"\n== 3. 요약 표 (OOF BA) {el()}")
    log(f"  {'군':10s} " + " ".join(f"{k:>7s}" for k, _ in METRICS))
    for a in ARMS:
        log(f"  {a:10s} " + " ".join(f"{ba(R[a][k]):7.4f}" for k, _ in METRICS))

    log("\n== 4. 차이: 점 추정 [95% 구간] P(Δ>0) | fold별 Δ | Δ>0 fold 수 (프롬프트 150개 paired bootstrap 1,000회, seed 0)")
    COMPS = [("H22", "V11"), ("D4P", "V11"), ("H22", "D4P")] + ([("H22s", "V11"), ("H22", "H22s")] if "H22s" in GT else [])
    NUM = {}
    for bn, an in COMPS:
        log(f"  [{bn} − {an}]")
        for key, lab in METRICS:
            q = NUM[(bn, an, key)] = paired(R[bn][key], R[an][key])
            log(f"    {lab:24s}: {qline(q)}")

    # ------------------------------------------------------------ 4b. 쌍마다
    log(f"\n== 4b. 쌍마다 (A = V11 게이트 뒤 1·2순위가 쌍, S = A 중 정답 쌍 안, X = A 중 같은 묶음에 짝 상대가 있음) {el()}")
    skV = R["V11"]["SK"]
    PAIR_SK = {}
    for n in NAMES:
        a, bb = ab(n)
        A, S, X, XSm = XSM[n]
        ya = y == a
        d = G[:, a] - G[:, bb]
        acc = lambda v, m: float(((v[m] > 0) == ya[m]).mean()) if m.sum() else float("nan")
        log(f"  [{n}] {EXP[n][0]} · {EXP[n][1]}: A {int(A.sum())}, S {int(S.sum())}, X {int(X.sum())}, X ∩ S {int(XSm.sum())} | "
            f"V11 쌍 안 정확도 X ∩ S {acc(d, XSm):.4f}, S {acc(d, S):.4f}")
        for arm in [x for x in ("H22", "H22s", "H22_S1H", "H22_sign", "D4P", "D4P_X") if x in GT]:
            Gx = GT[arm]
            dm = Gx[:, a] - Gx[:, bb]
            zfull = np.full(N, np.nan)
            if arm in ZX:
                zfull[ZX[arm][n][0]] = ZX[arm][n][1]
            only = {n: ZX[arm][n]} if arm in ZX else None
            if arm in ZX:
                Gp = redistribute_slots(G, only, TN[arm], BETA, fold)
            elif arm == "D4P":
                Gp = redistribute_nested(G, v4, fold, [[(p, T) for p, T in lst if tuple(p) == tuple(sorted((a, bb)))] for lst in lists4], BETA)
            else:
                Gp = redistribute_slots(G, {n: v4_zx(ST, v4)[n]}, T4, BETA, fold)
            skx = sinkhorn_balance(Gp).argmax(1)
            PAIR_SK[(arm, n)] = ba(skx) - ba(skV)
            full_sk = R[arm]["SK"]
            fix = int((XSm & (skV != y) & (full_sk == y)).sum())
            brk = int((XSm & (skV == y) & (full_sk != y)).sum())
            zs = f"z 단독 X ∩ S {acc(zfull, XSm & np.isfinite(zfull)):.4f}" if arm in ZX else "z 단독 -"
            tt = f"T {TN[arm][n]}" if arm in TN else f"T {T4[n]}"
            log(f"    {arm:9s} {tt} | {zs} | 섞은 d′ X ∩ S {acc(dm, XSm):.4f}, S {acc(dm, S):.4f} | 이 쌍만 넣은 SK Δ {PAIR_SK[(arm, n)]:+.4f} | "
                f"X ∩ S에서 SK 고침 {fix} / 망침 {brk} (4쌍 군 SK 기준)")

    # ------------------------------------------------------------ 5. 8쌍 표
    def pair_stats(p, lp, a, bb):  # pair_v10_v11.py와 같음
        ia, ib = L2I[a], L2I[bb]
        ab_, ba_ = int(((y == ia) & (p == ib)).sum()), int(((y == ib) & (p == ia)).sum())
        ra, rb = (p[y == ia] == ia).mean(), (p[y == ib] == ib).mean()
        m = np.isin(y, [ia, ib])
        auc = roc_auc_score(y[m] == ia, lp[m, ia] - lp[m, ib])
        return ab_ + ba_, ab_, ba_, ra, rb, auc

    ORD = ["V11", "D4P"] + (["H22s"] if "H22s" in GT else []) + ["H22"]
    LPK = {"gate": GT, "sk": SKL}
    PS = {}
    for kind, lab in (("gate", "게이트 뒤(재분배 뒤)"), ("sk", "SK (게이트 뒤 + Sinkhorn)")):
        log(f"\n== 5. 8쌍 표, {lab}: {' → '.join(ORD)} {el()}")
        log("| 쌍 | 상호 오답 | A→B / B→A | recall A | recall B | 쌍 AUC |")
        log("|---|---|---|---|---|---|")
        for a, bb in PAIRS8:
            s = {arm: pair_stats(LPK[kind][arm].argmax(1), LPK[kind][arm], a, bb) for arm in ORD}
            PS[(kind, a, bb)] = s
            v, h = s["V11"], s["H22"]
            log(f"| {a} · {bb} | " + " → ".join(str(s[x][0]) for x in ORD) + f" ({h[0] - v[0]:+d}) | "
                + " → ".join(f"{s[x][1]}/{s[x][2]}" for x in ORD) + " | " + " → ".join(f"{s[x][3]:.3f}" for x in ORD) + " | "
                + " → ".join(f"{s[x][4]:.3f}" for x in ORD) + " | " + " → ".join(f"{s[x][5]:.3f}" for x in ORD) + f" ({h[5] - v[5]:+.3f}) |")
        tot8 = {arm: sum(PS[(kind, a, bb)][arm][0] for a, bb in PAIRS8) for arm in ORD}
        wrong = {arm: int((LPK[kind][arm].argmax(1) != y).sum()) for arm in ORD}
        log(f"쌍 8개 상호 오답 합 " + " → ".join(str(tot8[x]) for x in ORD) + " | 전체 오답 " + " → ".join(str(wrong[x]) for x in ORD))
        PS[(kind, "tot")], PS[(kind, "wrong")] = tot8, wrong

    log("\n== 6. 참고 점검 (V11 8쌍 게이트 뒤 = analysis_v12/pair_table/logs/pair_v10_v11.log 'v11 게이트 뒤'. 어긋나면 기록만)")
    txt = (ROOT / "analysis_v12/pair_table/logs/pair_v10_v11.log").read_text(encoding="utf-8")
    sec = txt.split("== v10 게이트 뒤 → v11 게이트 뒤")[1].split("\n== ")[0]
    good = True
    for a, bb in PAIRS8:
        m = re.search(rf"\| {re.escape(a)} · {re.escape(bb)} \| \d+ → (\d+) \([+-]?\d+\) \| \d+/\d+ → (\d+)/(\d+) \| [\d.]+ → ([\d.]+) \| "
                      rf"[\d.]+ → ([\d.]+) \| [\d.]+ → ([\d.]+)", sec)
        s = PS[("gate", a, bb)]["V11"]
        mine = (s[0], s[1], s[2], f"{s[3]:.3f}", f"{s[4]:.3f}", f"{s[5]:.3f}")
        ref = (int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4), m.group(5), m.group(6)) if m else None
        good &= ref == mine
        if ref != mine:
            log(f"  {a} · {bb}: 내 값 {mine} / 로그 {ref} -> 다름")
    log(f"  8쌍 줄 {'같음' if good else '다름'} | 합 {PS[('gate', 'tot')]['V11']} (기대 418), 전체 오답 {PS[('gate', 'wrong')]['V11']} (기대 966)")

    # ------------------------------------------------------------ 6b. 목표 밖 recall (C6)
    tgt = [L2I[l] for l in TARGET5]
    others = [k for k in range(K) if k not in tgt]
    rec = lambda p: np.array([(p[y == k] == k).mean() for k in range(K)])
    rV, rH = rec(R["V11"]["SK"]), rec(R["H22"]["SK"])
    c6 = float(rH[others].mean() - rV[others].mean())
    log(f"\n== 6b. 목표 밖 13개 라벨 SK recall 평균: V11 {rV[others].mean():.4f}, H22 {rH[others].mean():.4f}, Δ {c6:+.4f} | "
        + ", ".join(f"{a} {rec(R[a]['SK'])[others].mean():.4f}" for a in ("D4P", "H22s") if a in R))
    log("  라벨별 SK recall V11 → H22: " + ", ".join(f"{LABELS[k]} {rV[k]:.3f}→{rH[k]:.3f}" for k in range(K)))

    # ------------------------------------------------------------ 7. 참고 군
    log(f"\n== 7. 참고 군 (판정 안 함) {el()}")
    REFS = ["H22_fullT", "H22_S1H", *[f"H22_b{bt}" for bt in BREF], "D4P_X", "H22_sign"]
    for a in REFS:
        log(f"  {a:10s} 게이트 뒤 {ba(R[a]['M2']):.4f}, SK {ba(R[a]['SK']):.4f} | Δ_SK(− V11) {qline(paired(R[a]['SK'], R['V11']['SK']))}")
    log(f"  T 전체 OOF(H22_fullT): " + ", ".join(f"{n} {TF['H22'][n]}" for n in NAMES))
    log("  쌍 하나씩만 넣은 SK Δ (− V11): " + " | ".join(f"{arm} " + ", ".join(f"{n} {PAIR_SK[(arm, n)]:+.4f}" for n in NAMES)
                                                     for arm in ("H22", "H22s", "D4P", "D4P_X", "H22_S1H") if (arm, "gem") in PAIR_SK))
    pr = train.prompt_id.values
    sp = [(pr[si] == pr[sj]) for n in NAMES for si, js in zip(ST[n][1], ST[n][2]) for sj in js]
    log(f"  m18 짝 상대 순서쌍 {len(sp)}개 중 같은 프롬프트 비율 {np.mean(sp):.4f} (묶음 오류 정도)")
    abs_s = np.abs(np.array([v for (i, j, p), v in XS["H22"].s.items()]))
    log(f"  |s| 분포(학습 후, 점수 표 전체): 중앙값 {np.median(abs_s):.3f}, 90% {np.percentile(abs_s, 90):.3f}, 99% {np.percentile(abs_s, 99):.3f}, "
        f"최대 {abs_s.max():.3f} | 순서 일관성 sign(s(i, j)) = −sign(s(j, i)) {XS['H22'].order_consistency():.4f} "
        f"(학습 전 {XS['H22_S1H'].order_consistency():.4f})")

    # ------------------------------------------------------------ 판정 입력
    c1 = NUM[("H22", "V11", "SK")]
    c4 = NUM[("H22", "D4P", "SK")]
    c5 = NUM.get(("H22s", "V11", "SK"))
    c1_ok = c1["v"] >= 0.004 - 1e-12 and c1["p"] >= 0.90 and c1["npos"] >= 4
    log(f"\n== 판정 입력 (design 7장, 실행 전 고정. 판정은 S2){' — selftest(교차 인코더 = v9 4B 가짜 s)' if args.selftest else ''} {el()}")
    log(f"  C1 Δ_SK(H22 − V11) {c1['v']:+.4f} ({c1['v']:+.6f}) (기준 ≥ +0.004) -> {tf(c1['v'] >= 0.004 - 1e-12)} | "
        f"P(Δ>0) {c1['p']:.3f} (기준 ≥ 0.90) -> {tf(c1['p'] >= 0.90)} | Δ>0 fold {c1['npos']}/5 (기준 ≥ 4) -> {tf(c1['npos'] >= 4)} "
        f"| 95% 구간 [{c1['lo']:+.4f}, {c1['hi']:+.4f}] | fold별 " + " / ".join(f"{x:+.4f}" for x in c1["fd"]) + f" | C1 -> {tf(c1_ok)}")
    log("  C2·C3: sim_h22.log '판정 입력' 줄")
    log(f"  C4 Δ_SK(H22 − D4P) {c4['v']:+.4f} ({c4['v']:+.6f}) (기준 > 0) -> {tf(c4['v'] > 0)} | P(Δ>0) {c4['p']:.3f}, Δ>0 fold {c4['npos']}/5 "
        f"| 95% 구간 [{c4['lo']:+.4f}, {c4['hi']:+.4f}]")
    if c5:
        log(f"  C5 Δ_SK(H22s − V11) {c5['v']:+.4f} ({c5['v']:+.6f}) (기준 > 0) -> {tf(c5['v'] > 0)} | P(Δ>0) {c5['p']:.3f}, Δ>0 fold {c5['npos']}/5 "
            f"| 95% 구간 [{c5['lo']:+.4f}, {c5['hi']:+.4f}]")
    else:
        log("  C5: H22s 산출 없음 (못 잼)")
    log(f"  C6 목표 밖 13개 라벨 SK recall 평균 Δ(H22 − V11) {c6:+.4f} ({c6:+.6f}) (기준 ≥ −0.005) -> {tf(c6 >= -0.005)}")
    log(f"  (기각 규칙) Δ_SK(H22 − V11) ≤ 0 -> {tf(c1['v'] <= 0)} | P(Δ>0) < 0.70 -> {tf(c1['p'] < 0.70)} | "
        f"Δ_SK(H22 − D4P) ≤ 0 -> {tf(c4['v'] <= 0)} | (C2의 Δ̄ < −0.0020은 sim_h22.log, P0는 p0_eval.log)")
    log(f"  (참고) D4P: 게이트 뒤 {ba(R['D4P']['M2']):.4f}, SK {ba(R['D4P']['SK']):.4f} | Δ_SK(D4P − V11) {qline(q4)}")
    log(f"  재현 점검: R1 {'맞음' if r1 else '틀림'}, R2 {'맞음' if r2 else '틀림'}, R4 {'맞음' if r4 else '틀림'}, R5(OOF) {'맞음' if r5 else '틀림'}, "
        f"R6 {'맞음' if r6 else '틀림'}, R3·R5(시나리오)는 sim_h22.log")
    if args.selftest:
        log(f"  selftest: H22s 자리에 같은 가짜 s를 넣었으므로 H22 = H22s (SK argmax 다른 지문 {int((R['H22']['SK'] != R['H22s']['SK']).sum())}개, 기대 0)")
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    js = dict(selftest=args.selftest, C1=dict(v=c1["v"], p=c1["p"], npos=c1["npos"], lo=c1["lo"], hi=c1["hi"], fd=c1["fd"], ok=bool(c1_ok)),
              C4=dict(v=c4["v"], p=c4["p"], npos=c4["npos"], ok=bool(c4["v"] > 0)),
              C5=(dict(v=c5["v"], p=c5["p"], npos=c5["npos"], ok=bool(c5["v"] > 0)) if c5 else None),
              C6=dict(v=c6, ok=bool(c6 >= -0.005)), R=dict(R1=bool(r1), R2=bool(r2), R4=bool(r4), R5=bool(r5), R6=bool(r6)),
              SK={a: ba(R[a]["SK"]) for a in ARMS}, M2={a: ba(R[a]["M2"]) for a in ARMS},
              T_nested={a: TN[a] for a in TN}, T_full={a: TF[a] for a in TF}, T_D4P=T4)
    JSON_OUT.write_text(json.dumps(js, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log(f"  판정 숫자 저장: {JSON_OUT}")
    if not (r1 and r2 and r4 and r5 and r6):
        log(f"{FAIL}: 재현 점검 R1·R2·R4·R5·R6 어긋남")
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
