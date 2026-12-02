"""실험 14-H5 OOF 평가 (design.md 4장 군, 6장 지표·R1·R3(w = 0)·R4, 7장 C1·C4·C5·C6, 8장 보고 항목). CPU만, 재학습 없음.
(analysis_v14/H15_charlm/h15_eval.py(주 셀)를 복사해 군 이름(H15 → H5, H15s → H5s), 입력(MIL OOF), 변형(H15r·n4/n5/n7 → H5mean·H5max·H5lr),
 창 수로 나눈 표(H5doc1), 목표 4쌍 MIL 단독 쌍 AUC만 바꿨습니다. 원본은 고치지 않았습니다.)

군 (블렌드 ng / 4B / deb / 추가):
  V11  0.2  / 0.6  / 0.2  / —     (기준)
  H5   0.18 / 0.54 / 0.18 / 0.10  추가 = 문장 창 MIL 분기 z = ½ mean ℓ + ½ max ℓ (out/v14/H5/ntl_mil_v14h5_oof.npz `oof`)  판정군
  H5s  0.18 / 0.54 / 0.18 / 0.10  추가 = 풀 시드 1 MIL (같은 파일 `oof_s`)  데이터 잡음 대조
  D10  0.18 / 0.54 / 0.18 / 0.10  추가 = v4 4B LoRA (analysis_v4/oof_v4.npz `lora_oof`)  "아무 네 번째 분기" 대조
  NG10 0.18 / 0.54 / 0.18 / 0.10  추가 = v11 n-gram v8 (analysis_v10/oof_v10.npz `ng_logits`)  같은 피처 글 단위를 더 세게 (분할·집계의 몫)
분기 로짓: ng·4B = analysis_v10/oof_v10.npz, deb = out/v11/H4/ntl_deb_v11h4_oof.npz.
analysis_v12/H1_blend_w/h1lib.py의 Blend(ng, 4B, deb)를 import해 V11 객체를 만들고(고치지 않음), 군의 블렌드 log 확률은
  0.9 · V11.blend(W_BASE) + 0.1 · lsm(z_add / T_add)  (T_add = 추가 분기 자기 온도, best_t, 전체 OOF)
로 만들어 V11.gate(), sinkhorn_balance()에 넣습니다. 게이트의 회사별 특화 LR은 모든 군에서 V11의 것(ng, 4B, deb)입니다.
지표: M0 추가 분기 단독, M1 블렌드, M2 게이트 뒤, SK 게이트 뒤 + Sinkhorn(rho 0.35, OOF 2,699행 전체, 주 지표).
bootstrap: 프롬프트 150개 단위 1,000회, rng seed 0.
8쌍 지표: analysis_v12/pair_table/pair_v10_v11.py의 PAIRS·pair_stats를 옮겨 씀(import하면 실행되므로). 경로 두 개(게이트 뒤, SK).
C2·C3(G2 test 경로)는 sim_h5.py가 냅니다. 이 스크립트의 판정 숫자는 out/v14/H5/h5_eval[_selftest].json에도 씁니다(sim_h5.py가 종합 줄에 씀).

사용: .venv/bin/python -I -W ignore analysis_v14/H5_para_mil/h5_eval.py [--oof <npz>]
      --selftest: H5·H5s·변형 자리에 v9 4B 로짓(analysis_v10/oof_v10.npz lora_logits) 사본을 넣은 가짜 입력 (설계 6.3절 R1·R3·R4)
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
from h1lib import DEB_PATHS, LABELS, ROOT, W_BASE, Blend, bas, best_t, fmt, load_base, load_deb, lsm, sinkhorn_balance  # noqa: E402
sys.path.insert(0, str(HERE))
from h5common import OOF_PATH, VARIANTS, load_mil, r4_check, train_m  # noqa: E402

DONE, FAIL = "### H5 평가 끝", "### H5 실패"
T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--oof", default=str(OOF_PATH))
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--json", default="", help="판정 숫자 JSON 경로 (기본: out/v14/H5/h5_eval[_selftest].json)")
args = ap.parse_args()
TOL = 0.0005
K = len(LABELS)
L2I = {l: i for i, l in enumerate(LABELS)}
PAIRS = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
         ("claude-fable-5", "glm-5.3"), ("gpt-5.6-luna", "gpt-5.6-sol"), ("gemini-3.6-flash", "gemini-3.7-flash"),
         ("gpt-5.6-sol", "gpt-5.6-terra"), ("gpt-5.5", "kimi-k3")]  # pair_v10_v11.py
MAIN4 = PAIRS[:4]
V11_REF = dict(LORA=0.6072, M1=0.6342, M2=0.6420, SK=0.6446)  # 설계 6.3절 R1
W_ADD = 0.10  # 설계 1장 (실행 전 고정)
W_GRID = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3]  # 참고
JSON_OUT = Path(args.json) if args.json else ROOT / ("out/v14/H5/h5_eval_selftest.json" if args.selftest else "out/v14/H5/h5_eval.json")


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
    ADD = {"D10": v4["lora_oof"].astype(np.float32), "NG10": D["ng"]}
    log(f"== 0. 입력 {el()}")
    log(f"  n-gram·4B(v9): analysis_v10/oof_v10.npz | DeBERTa: {DEB_PATHS['H4']} | 지문 {N}개, 프롬프트 {len(np.unique(pid))}개")
    log(f"  D10 추가 분기: analysis_v4/oof_v4.npz lora_oof (v4 4B) 모양 {ADD['D10'].shape} | NG10 추가 분기: analysis_v10/oof_v10.npz ng_logits (v11 n-gram v8)")
    Z, ZF = load_mil(D, args.oof, args.selftest, need=("oof", "oof_s", "oof_mean", "oof_max", "oof_lr"), log=log)
    M_WIN = train_m()  # train 지문의 창 수 (seg.py)
    if ZF is not None:
        assert ZF["done"].tolist() == [0, 1, 2, 3, 4] and ZF["done_s"].tolist() == [0, 1, 2, 3, 4], "MIL OOF의 fold가 다 없습니다 (main agg 전)"
        assert (ZF["m"] == M_WIN).all()
        log(f"  τ (창 best_t) 시드 0 {float(ZF['tau'])}, 시드 1 {float(ZF['tau_s'])} | 창 단위 OOF BA 시드 0 {float(ZF['win_ba']):.4f}, 시드 1 "
            f"{float(ZF['win_ba_s']):.4f} | npz T 시드 0 {float(ZF['T'])}, 시드 1 {float(ZF['T_s'])}")
    ADD["H5"], ADD["H5s"] = Z["oof"], Z["oof_s"]
    REFV = {name: Z[key] for key, name in VARIANTS if key != "oof"}  # H5mean, H5max, H5lr (참고)
    for a, v in list(ADD.items()) + list(REFV.items()):
        assert v.shape == (N, K) and np.isfinite(v).all(), a

    b = Blend(D["ng"], D["lora"], deb, y, folds)  # V11 (h1lib, 기본 lsm)
    T_ADD = {a: best_t(v, y) for a, v in ADD.items()}
    L_ADD = {a: lsm(v, T_ADD[a]) for a, v in ADD.items()}
    BASE_BL = b.blend(W_BASE)
    BL = {"V11": BASE_BL}
    ADDS = ["H5", "H5s", "D10", "NG10"]
    for a in ADDS:
        BL[a] = (1 - W_ADD) * BASE_BL + W_ADD * L_ADD[a]
    ARMS = ["V11"] + ADDS
    GT = {a: b.gate(BL[a]) for a in ARMS}
    SKL = {a: sinkhorn_balance(GT[a]) for a in ARMS}
    R = {a: dict(M1=BL[a].argmax(1), M2=GT[a].argmax(1), SK=SKL[a].argmax(1)) for a in ARMS}
    R["V11"]["M0"] = D["lora"].argmax(1)  # V11은 추가 분기가 없으므로 M0 자리에 4B 단독을 둠
    for a in ADDS:
        R[a]["M0"] = ADD[a].argmax(1)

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

    NAME = {"H5": "문장 창 MIL", "H5s": "풀 시드 1 MIL", "D10": "v4 4B", "NG10": "v11 n-gram v8"}
    METRICS = [("M0", "M0 추가 분기 단독"), ("M1", "M1 블렌드"), ("M2", "M2 게이트 뒤"), ("SK", "SK 게이트 뒤 + Sinkhorn (주)")]
    log(f"\n== 1. 군별 OOF BA (n = {N}, 회사 게이트(특화 LR = V11의 ng·4B·deb), Sinkhorn rho 0.35, 95% 구간은 프롬프트 bootstrap) {el()}")
    log(f"  온도 (V11 분기) {b.T} | 추가 분기 온도: " + ", ".join(f"{NAME[a]}({a}) {T_ADD[a]}" for a in ADDS))
    for a in ARMS:
        log(f"  [{a}] 블렌드 " + (fmt(W_BASE) if a == "V11" else f"0.9 x ({fmt(W_BASE)}) + {W_ADD} x {NAME[a]} = ng 0.18 / 4B 0.54 / deb 0.18 / {NAME[a]} 0.10"))
        for key, lab in METRICS:
            lab2 = "M0 4B(v9) 단독 (참고)" if (a == "V11" and key == "M0") else lab
            log(f"    {lab2:26s} {ci(R[a][key])} | fold별 " + " / ".join(f"{x:.4f}" for x in per_fold(R[a][key])))

    # ------------------------------------------------------------ 재현 점검
    log(f"\n== 2. 재현 점검 (설계 6.3절, 하나라도 어긋나면 멈추고 S2에 알림) {el()}")
    r1 = True
    for key, ref in V11_REF.items():
        v = ba(D["lora"].argmax(1)) if key == "LORA" else ba(R["V11"][key])
        okk = abs(v - ref) <= TOL
        r1 &= okk
        log(f"  R1 V11 {key}: {v:.4f} (기대 {ref} ± {TOL}) {'맞음' if okk else '틀림'}")
    bl0 = 1.0 * BASE_BL + 0.0 * L_ADD["H5"]
    g0 = b.gate(bl0)
    d_m2 = int((g0.argmax(1) != R["V11"]["M2"]).sum())
    d_sk = int((sinkhorn_balance(g0).argmax(1) != R["V11"]["SK"]).sum())
    r2 = d_m2 == 0 and d_sk == 0
    log(f"  R3 H5 경로에서 w = 0 (1.0 x V11 블렌드 + 0 x MIL): V11과 argmax가 다른 지문 M2 {d_m2}개, SK {d_sk}개 (기대 0) "
        f"{'맞음' if r2 else '틀림'}")
    f0m = fold == 0
    r4 = r4_check(b, BASE_BL, R["V11"]["SK"], y, f0m, {"D10": v4["lora_oof"], "NG10": D["ng"]}, log, TOL)
    log("  R3 test 경로(V11 = out/v12/H3/sim_runs.csv BASE)는 sim_h5.py, R2·R5·R6·R7은 h5_mil.py 로그")

    log(f"\n== 3. 요약 표 (OOF BA. V11의 M0 칸은 4B(v9) 단독) {el()}")
    log(f"  {'군':5s} " + " ".join(f"{k:>7s}" for k, _ in METRICS))
    for a in ARMS:
        log(f"  {a:5s} " + " ".join(f"{ba(R[a][k]):7.4f}" for k, _ in METRICS))

    log("\n== 4. 차이: 점 추정 [95% 구간] P(Δ>0) | fold별 Δ | Δ>0 fold 수 (프롬프트 150개 paired bootstrap 1,000회, seed 0)")
    COMPS = [("H5", "V11"), ("H5s", "V11"), ("D10", "V11"), ("NG10", "V11"), ("H5", "D10"), ("H5", "NG10")]
    NUM = {}
    for bn, an in COMPS:
        log(f"  [{bn} − {an}]")
        for key, lab in METRICS[1:] + ([METRICS[0]] if an != "V11" else []):
            q = NUM[(bn, an, key)] = paired(R[bn][key], R[an][key])
            log(f"    {lab:26s}: {qline(q)}")

    # ------------------------------------------------------------ 4b. MIL 단독
    log(f"\n== 4b. MIL 단독 (단독 OOF BA, 같은 행 paired bootstrap) {el()}")
    pc, pcs, p4, p9, pdb, png = (ADD["H5"].argmax(1), ADD["H5s"].argmax(1), ADD["D10"].argmax(1), D["lora"].argmax(1),
                                 deb.argmax(1), D["ng"].argmax(1))
    log(f"  H5 단독 {ci(pc)} | fold별 " + " / ".join(f"{x:.4f}" for x in per_fold(pc)))
    log(f"  H5s 단독 {ci(pcs)} | fold별 " + " / ".join(f"{x:.4f}" for x in per_fold(pcs)))
    log(f"  H5 − H5s 단독: {qline(paired(pc, pcs))}")
    log(f"  참고 단독: v4 4B {ci(p4)} | v9 4B {ci(p9)} | DeBERTa H4 {ci(pdb)} | n-gram v8 {ci(png)}")
    log(f"  H5 − n-gram v8 단독: {qline(paired(pc, png))}")

    # ------------------------------------------------------------ 4c. 오차 겹침
    log(f"\n== 4c. 오차 겹침 (전체 {N}행). 가설의 'v8 n-gram과 오차가 덜 겹침'은 n-gram 줄로 봅니다 {el()}")
    for n2, x2 in (("n-gram v8", png), ("v9 4B", p9), ("DeBERTa H4", pdb), ("v4 4B", p4)):
        log(f"  단독 1순위 불일치 H5 vs {n2}: {(pc != x2).mean():.4f} ({int((pc != x2).sum())}개) | 참고 v4 4B vs {n2}: {(p4 != x2).mean():.4f}")
    ii = np.arange(N)
    for n2, k2 in (("n-gram v8", "ng"), ("v9 4B", "lora"), ("DeBERTa H4", "deb")):
        log(f"  정답 클래스 log 확률(온도 뒤) Spearman H5 vs {n2}: {spearmanr(L_ADD['H5'][ii, y], b.L[k2][ii, y]).correlation:.4f} | "
            f"참고 v4 4B vs {n2}: {spearmanr(L_ADD['D10'][ii, y], b.L[k2][ii, y]).correlation:.4f}")
    wrong_v11 = R["V11"]["SK"] != y
    log(f"  V11 SK 오답 {int(wrong_v11.sum())}개 중 추가 분기 단독 정답: H5 {int((wrong_v11 & (pc == y)).sum())}개, "
        f"H5s {int((wrong_v11 & (pcs == y)).sum())}개, v4 4B {int((wrong_v11 & (p4 == y)).sum())}개, "
        f"DeBERTa H4 {int((wrong_v11 & (pdb == y)).sum())}개, n-gram v8 {int((wrong_v11 & (png == y)).sum())}개")
    for a in ADDS:
        A, B = R["V11"]["SK"], R[a]["SK"]
        log(f"  SK 최종 예측 {a} vs V11: 다른 지문 {int((A != B).sum())}개 | 고침 {int(((A != y) & (B == y)).sum())}개, "
            f"망침 {int(((A == y) & (B != y)).sum())}개")
    log(f"  창 수로 나눈 같은 표 (H5doc1, 판정 안 함; 창 1개 지문 {int((M_WIN == 1).sum())}행, 2개 이상 {int((M_WIN >= 2).sum())}행)")
    DOC1 = {}
    for nm, msk in (("창 1개", M_WIN == 1), ("창 2개 이상", M_WIN >= 2)):
        A, B = R["V11"]["SK"], R["H5"]["SK"]
        DOC1[nm] = dict(n=int(msk.sum()), single=ba(pc, msk), ng_single=ba(png, msk), fix_alone=int((wrong_v11 & msk & (pc == y)).sum()),
                        dis_ng=float((pc[msk] != png[msk]).mean()), dis9=float((pc[msk] != p9[msk]).mean()), dis_deb=float((pc[msk] != pdb[msk]).mean()),
                        sk_v11=ba(A, msk), sk_h5=ba(B, msk), chg=int((msk & (A != B)).sum()), fix=int((msk & (A != y) & (B == y)).sum()),
                        brk=int((msk & (A == y) & (B != y)).sum()))
        d = DOC1[nm]
        log(f"    {nm} ({d['n']}행): H5 단독 BA {d['single']:.4f} (n-gram v8 {d['ng_single']:.4f}) | V11 SK 오답 중 단독 정답 {d['fix_alone']} | 불일치 vs n-gram v8 "
            f"{d['dis_ng']:.4f}, v9 4B {d['dis9']:.4f}, DeBERTa H4 {d['dis_deb']:.4f} | SK BA V11 {d['sk_v11']:.4f} → H5 {d['sk_h5']:.4f}, "
            f"SK 다른 지문 {d['chg']} (고침 {d['fix']} / 망침 {d['brk']})")

    # ------------------------------------------------------------ 5. 8쌍 표
    def pair_stats(p, lp, a, bb):  # pair_v10_v11.py와 같음
        ia, ib = L2I[a], L2I[bb]
        ab, ba_ = int(((y == ia) & (p == ib)).sum()), int(((y == ib) & (p == ia)).sum())
        ra, rb = (p[y == ia] == ia).mean(), (p[y == ib] == ib).mean()
        m = np.isin(y, [ia, ib])
        auc = roc_auc_score(y[m] == ia, lp[m, ia] - lp[m, ib])
        return ab + ba_, ab, ba_, ra, rb, auc

    LPK = {"gate": GT, "sk": SKL}
    PS = {}
    ORD = ["V11", "D10", "NG10", "H5"]
    for kind, lab in (("gate", "게이트 뒤"), ("sk", "SK (게이트 뒤 + Sinkhorn)")):
        log(f"\n== 5. 8쌍 표, {lab}: V11 → D10 → NG10 → H5 {el()}")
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
    log("  목표 4쌍 SK 상호 오답 V11 → H5 (H5s, D10, NG10): " + ", ".join(
        f"{a}·{bb} {PS[('sk', a, bb)]['V11'][0]} → {PS[('sk', a, bb)]['H5'][0]} ({PS[('sk', a, bb)]['H5s'][0]}, {PS[('sk', a, bb)]['D10'][0]}, "
        f"{PS[('sk', a, bb)]['NG10'][0]})" for a, bb in MAIN4))
    log("  목표 4쌍 MIL 단독 쌍 AUC (전체 OOF, 두 라벨 행): H5 lsm(z / T)_a − _b vs n-gram v8 같은 값")
    PAIR_AUC = {}
    for a, bb in MAIN4:
        ia, ib = L2I[a], L2I[bb]
        m = np.isin(y, [ia, ib])
        auc = lambda d: roc_auc_score(y[m] == ia, d[m])
        PAIR_AUC[f"{a}·{bb}"] = dict(h5=auc(L_ADD['H5'][:, ia] - L_ADD['H5'][:, ib]), ng=auc(b.L['ng'][:, ia] - b.L['ng'][:, ib]))
        log(f"    {a} · {bb} ({int(m.sum())}행): H5 {PAIR_AUC[f'{a}·{bb}']['h5']:.3f}, H5s {auc(L_ADD['H5s'][:, ia] - L_ADD['H5s'][:, ib]):.3f} | n-gram v8 "
            f"{PAIR_AUC[f'{a}·{bb}']['ng']:.3f}, v9 4B {auc(b.L['lora'][:, ia] - b.L['lora'][:, ib]):.3f}, DeBERTa H4 {auc(b.L['deb'][:, ia] - b.L['deb'][:, ib]):.3f}")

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

    # ------------------------------------------------------------ 7. 참고 w 그리드, 변형
    log(f"\n== 7. 참고 (판정 안 함): MIL 몫 w ∈ {W_GRID} (기존 몫은 1 − w배)별 SK, fold-nested w {el()}")
    SKP = {w: sinkhorn_balance(b.gate((1 - w) * BASE_BL + w * L_ADD["H5"])).argmax(1) for w in W_GRID}
    nest, picks = np.zeros(N, dtype=int), []
    for a_, b_ in folds:
        w = W_GRID[int(np.argmax([ba(SKP[w], a_) for w in W_GRID]))]
        picks.append(w)
        nest[b_] = SKP[w][b_]
    log("  w별 SK (OOF 전체): " + ", ".join(f"{w:.2f} {ba(SKP[w]):.4f}" for w in W_GRID))
    log(f"  fold별 고른 w {picks} | nested SK {ba(nest):.4f} | nested − V11 SK {qline(paired(nest, R['V11']['SK']))}")
    log(f"  변형 (3.4절, 판정 안 함): 단독 BA / w {W_ADD} SK (온도는 변형마다 best_t)")
    VAR = {}
    for name, zz in REFV.items():
        Tv = best_t(zz, y)
        skv = sinkhorn_balance(b.gate((1 - W_ADD) * BASE_BL + W_ADD * lsm(zz, Tv))).argmax(1)
        VAR[name] = dict(single=ba(zz.argmax(1)), sk=ba(skv), T=Tv)
        log(f"    {name:7s} T {Tv:<4} 단독 {ba(zz.argmax(1)):.4f} | SK {ba(skv):.4f} (− V11 {ba(skv) - ba(R['V11']['SK']):+.4f})")

    # ------------------------------------------------------------ 판정 입력
    c1 = NUM[("H5", "V11", "SK")]
    c4 = NUM[("H5", "D10", "SK")]
    c5 = NUM[("H5", "NG10", "SK")]
    c6 = NUM[("H5s", "V11", "SK")]
    c1_ok = c1["v"] >= 0.004 - 1e-12 and c1["p"] >= 0.90 and c1["npos"] >= 4
    log(f"\n== 판정 입력 (design 7장, 실행 전 고정. 판정은 S2){' — selftest(MIL = v9 4B 가짜 입력)' if args.selftest else ''} {el()}")
    log(f"  C1 Δ_SK(H5 − V11) {c1['v']:+.4f} ({c1['v']:+.6f}) (기준 ≥ +0.004) -> {tf(c1['v'] >= 0.004 - 1e-12)} | "
        f"P(Δ>0) {c1['p']:.3f} (기준 ≥ 0.90) -> {tf(c1['p'] >= 0.90)} | Δ>0 fold {c1['npos']}/5 (기준 ≥ 4) -> {tf(c1['npos'] >= 4)} "
        f"| 95% 구간 [{c1['lo']:+.4f}, {c1['hi']:+.4f}] | fold별 " + " / ".join(f"{x:+.4f}" for x in c1["fd"]) + f" | C1 -> {tf(c1_ok)}")
    log("  C2·C3: sim_h5.log '판정 입력' 줄")
    for nm, q, lab in (("C4", c4, "H5 − D10"), ("C5", c5, "H5 − NG10"), ("C6", c6, "H5s − V11")):
        log(f"  {nm} Δ_SK({lab}) {q['v']:+.4f} ({q['v']:+.6f}) (기준 > 0) -> {tf(q['v'] > 0)} | P(Δ>0) {q['p']:.3f}, Δ>0 fold {q['npos']}/5 "
            f"| 95% 구간 [{q['lo']:+.4f}, {q['hi']:+.4f}]")
    log(f"  (기각 규칙) Δ_SK(H5 − V11) ≤ 0 -> {tf(c1['v'] <= 0)} | P(Δ>0) < 0.70 -> {tf(c1['p'] < 0.70)} | "
        f"Δ_SK(H5 − D10) ≤ 0 -> {tf(c4['v'] <= 0)} | (C2의 Δ̄ < −0.0020은 sim_h5.log, P0는 p0_eval.log)")
    for a in ("D10", "NG10"):
        q = NUM[(a, "V11", "SK")]
        log(f"  (S1 보고용) {a}: 추가 분기 단독 {ba(R[a]['M0']):.4f}, M1 {ba(R[a]['M1']):.4f}, M2 {ba(R[a]['M2']):.4f}, SK {ba(R[a]['SK']):.4f} | "
            f"Δ_SK({a} − V11) {qline(q)}")
    log(f"  재현 점검: R1 {'맞음' if r1 else '틀림'}, R3 w = 0 {'맞음' if r2 else '틀림'}, R4 {'맞음' if r4 else '틀림'}, R3 test 경로는 sim_h5.log")
    if args.selftest:
        log(f"  selftest: MIL 자리에 v9 4B를 넣었으므로 H5 = H5s (SK argmax 다른 지문 {int((R['H5']['SK'] != R['H5s']['SK']).sum())}개, 기대 0), "
            f"온도 {T_ADD['H5']} (v9 4B {b.T['lora']})")
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    js = dict(selftest=args.selftest, C1=dict(v=c1["v"], p=c1["p"], npos=c1["npos"], lo=c1["lo"], hi=c1["hi"], fd=c1["fd"], ok=bool(c1_ok)),
              C4=dict(v=c4["v"], p=c4["p"], npos=c4["npos"], ok=bool(c4["v"] > 0)), C5=dict(v=c5["v"], p=c5["p"], npos=c5["npos"], ok=bool(c5["v"] > 0)),
              C6=dict(v=c6["v"], p=c6["p"], npos=c6["npos"], ok=bool(c6["v"] > 0)),
              R=dict(R1=bool(r1), R3w0=bool(r2), R4=bool(r4)), T=T_ADD, variants=VAR, doc1=DOC1, pair_auc=PAIR_AUC,
              SK={a: ba(R[a]["SK"]) for a in ARMS}, M0={a: ba(R[a]["M0"]) for a in ARMS})
    JSON_OUT.write_text(json.dumps(js, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log(f"  판정 숫자 저장: {JSON_OUT}")
    if not (r1 and r2 and r4):
        log(f"{FAIL}: 재현 점검 R1·R3·R4 어긋남")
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
