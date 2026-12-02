"""실험 14-H18 P0 평가 (design.md 5.3절: P0-1a, 주 P0-1 ~ P0-3, 부 P0-P0 ~ P0-P1, 함께 보고할 값; 6.3절 R4·R5, R7 (iv)). CPU만, 재학습 없음.
(analysis_v14/H15_charlm/p0_eval.py를 복사해 입력(구문 SVC OOF), P0 문턱(설계 5.3절), 부 셀 z(설계 3.5절 z_a − z_b),
 P0-1a(p0a.json), P0-P0(gem z 단독 쌍 AUC), TP(설계 3.7절)만 바꿨습니다. 원본은 고치지 않았습니다.)

주 셀은 fold 0 행(540행)만 출력합니다. T_H18은 전체 OOF로 맞춘 스칼라 하나(main과 같은 값)입니다.
  P0-1a 부분 표본(라벨당 1,000) H18 fold 0 단독 BA ≥ 0.45 (h18_fit.py p0a가 쓴 out/v14/H18/p0a.json)
  P0-1  H18 단독 fold 0 BA (OOF 점수 argmax) ≥ 0.45
  P0-2  V11 SK 오답 200개(fold 0) 중 H18 단독 정답 ≥ 40
  P0-3  fold 0 행만 w 0.1로 섞은 SK(s2_ref.py (a) 계산)에서 V11 대비 고침 > 망침 (fold 0 행)
부 셀은 gem 쌍 하나, 전체 OOF 행(H10·H15 P0와 같은 방식):
  z = oof_gemini-3.7 − oof_gemini-3.8 (구문 SVC 점수 차), T_e = pair_T, 섞은 d′ = 0.5 · (G_a − G_b) + 0.5 · z / T_e
  P0-P0 z 단독 쌍 AUC(정답 쌍 안 300행) > 0.6446 | P0-P1 S 215행 쌍 안 정확도(섞은 d′) ≥ 0.6765
TP (판정 안 함, 설계 3.7절): fold 0 R 373행, BASE = H18 fold 0 OOF, D3 = oof_tp_f0. R7 (iv): v8 ΔTP +0.0885를 같은 tp()로 재현.
마지막 줄: "P0 주 통과|거짓, 부 통과|거짓". 판정 숫자는 out/v14/H18/p0[_selftest].json에도 씁니다.

사용: .venv/bin/python -I -W ignore analysis_v14/H18_syntax_ngram/p0_eval.py [--oof <npz>] [--p0a <json>] [--json <json>]
      --selftest: 구문 분기 자리(oof·oof_tp_f0)에 v9 4B 로짓 사본(부 셀 z = v9 a − b)을 넣은 가짜 입력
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
from h1lib import DEB_PATHS, W_BASE, Blend, bas, load_base, load_deb, sinkhorn_balance  # noqa: E402
from h18common import (H8_SCORES, L2I, OOF_PATH, OUT, P0A_PATH, ROOT, TARGET, TP_V8_F0, load_syn, mix_stats, r4_check,  # noqa: E402
                       tp, tp_sets)
from h18plib import BETA, ab, branch_z, make_zmap, pair_T, redistribute, top2  # noqa: E402

DONE, FAIL = "### H18 P0 평가 끝", "### H18 실패"
ap = argparse.ArgumentParser()
ap.add_argument("--oof", default=str(OOF_PATH))
ap.add_argument("--p0a", default=str(P0A_PATH))
ap.add_argument("--json", default="")
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
JSON_OUT = Path(args.json) if args.json else OUT / ("p0_selftest.json" if args.selftest else "p0.json")
T0 = time.time()
CRIT = dict(P01a=0.45, P01=0.45, P02=40, PP0=0.6446, PP1=0.6765)  # 설계 5.3절 (실행 전 고정)
MIX_AUC_REF = 0.7013  # 참고 (V11 + 0.01), 판정 안 함
R5_REF = (226, 215, 0.6465, 0.6913)
D4P_REF = (0.6698, 0.6936, 0.6461)  # H10 설계 2.2절 D4P gem: 섞은 쌍 안 정확도(S), 섞은 쌍 AUC, gem만 SK
NGP_REF = (0.6233, 0.6860, 0.6435)  # H10 설계 2.2절 NGP gem
V11_SK_REF = 0.6446
TOL = 0.0005


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def main():
    D = load_base()
    y, fold, pid = D["y"], D["fold"], D["pid"]
    f0 = fold == 0
    deb = load_deb(DEB_PATHS["H4"], D)
    b = Blend(D["ng"], D["lora"], deb, y, D["folds"])
    BL = b.blend(W_BASE)
    G = b.gate(BL)
    SK = sinkhorn_balance(G)
    sk = SK.argmax(1)
    sk_ba = bas(y, sk)
    log(f"== 0. 기준{' (selftest: 구문 분기 자리 = v9 4B)' if args.selftest else ''}")
    log(f"  V11 SK(게이트 뒤 + Sinkhorn) OOF BA {sk_ba:.4f} (기대 {V11_SK_REF} ± {TOL}) -> {'맞음' if abs(sk_ba - V11_SK_REF) <= TOL else '틀림'} | "
        f"V11 게이트 뒤 BA {bas(y, G.argmax(1)):.4f}")
    w0 = f0 & (sk != y)
    log(f"  fold 0 {int(f0.sum())}행, V11 SK 오답 {int(w0.sum())}개, fold 0 SK BA {bas(y[f0], sk[f0]):.4f} (설계 0.6296)")
    v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    assert (v4["y"] == y).all() and (v4["fold"] == fold).all()
    Z = load_syn(D, args.oof, args.selftest, need=("oof", "oof_tp_f0"), log=log)
    p0a = json.loads(Path(args.p0a).read_text()) if Path(args.p0a).exists() else None
    if p0a is not None:
        log(f"  P0a: {args.p0a} | P0-1a {p0a['P01a']:.4f}, NG1k fold 0 BA {p0a.get('NG1k')}")
    else:
        log(f"  P0a: {args.p0a} 없음{' (selftest)' if args.selftest else ''}")

    # ------------------------------------------------------------ R4 (주 셀 대조)
    log("\n== 1. 재현 점검 R4 (설계 2.2절 표: s2_ref.py와 같은 계산)")
    r4 = r4_check(b, BL, sk, y, f0, {"D10": v4["lora_oof"], "NG10": D["ng"]}, log, TOL)

    # ------------------------------------------------------------ 주 셀 fold 0
    log("\n== 2. 주 셀 fold 0 (540행). T = best_t(전체 OOF). (a) = fold 0 행만 0.9 · V11 블렌드 + 0.1 · lsm(z / T) -> 게이트 -> SK")
    p_ng, p9, pdb = D["ng"].argmax(1), D["lora"].argmax(1), deb.argmax(1)
    ii = np.where(f0)[0]
    yy = y[ii]
    r = mix_stats(b, BL, sk, y, f0, Z["oof"], full=False)
    p1 = r["L"].argmax(1)
    r.update(dis_ng=float((p1[f0] != p_ng[f0]).mean()), dis9=float((p1[f0] != p9[f0]).mean()), dis_deb=float((p1[f0] != pdb[f0]).mean()))
    r["sp"] = {n: float(spearmanr(r["L"][ii, yy], L[ii, yy]).correlation) for n, L in
               (("n-gram v8", b.L["ng"]), ("v9 4B", b.L["lora"]), ("DeBERTa H4", b.L["deb"]))}
    log(f"  [H18] T {r['T']} | 단독 BA {r['single']:.4f} | V11 SK 오답 {int(w0.sum())}개 중 단독 정답 {r['fix']} | 1순위 불일치율 vs n-gram v8 "
        f"{r['dis_ng']:.4f}, vs v9 4B {r['dis9']:.4f}, vs DeBERTa H4 {r['dis_deb']:.4f}")
    log(f"      정답 클래스 log 확률 Spearman: " + ", ".join(f"vs {n} {v:.4f}" for n, v in r["sp"].items())
        + f" | (a) fold 0 SK BA Δ {r['a_d']:+.4f}, 바뀐 / 고침 / 망침 {r['a_fb'][0]} / {r['a_fb'][1]} / {r['a_fb'][2]}")
    log("  참고 fold 0 단독 BA: " + ", ".join(f"{n} {bas(yy, p[ii]):.4f}" for n, p in (("n-gram v8", p_ng), ("v9 4B", p9), ("DeBERTa H4", pdb))))
    log("  목표 4쌍 fold 0 단독 쌍 AUC (두 라벨 행만): H18 점수 차 z_a − z_b (온도와 무관) vs 다른 분기 lsm 차")
    LH = Z["oof"]
    pair_auc = {}
    for a_, b_ in TARGET:
        ia, ib = L2I[a_], L2I[b_]
        m = np.isin(yy, [ia, ib])
        rows = ii[m]
        auc = lambda d: roc_auc_score(y[rows] == ia, d[rows])
        pair_auc[f"{a_}·{b_}"] = float(auc(LH[:, ia] - LH[:, ib]))
        log(f"    {a_} · {b_} ({int(m.sum())}행): H18 {pair_auc[f'{a_}·{b_}']:.3f} | "
            + ", ".join(f"{n} {auc(L[:, ia] - L[:, ib]):.3f}" for n, L in (("n-gram v8", b.L["ng"]), ("v9 4B", b.L["lora"]), ("DeBERTa H4", b.L["deb"]))))

    # ------------------------------------------------------------ TP (설계 3.7절) + R7 (iv)
    log("\n== 2b. 주제 끌림 탐침 TP (설계 2.3·3.7절, 판정 안 함): fold 0 R(검증 행 − sel, 프롬프트에 sel 행 있음)에서 단독 argmax가 같은 프롬프트 sel 행 라벨인 비율")
    sel, selfold, insel, Ls = tp_sets(y, pid)
    assert (fold[sel] == selfold).all(), "sel_fold가 fold와 다름"
    S8 = np.load(H8_SCORES, allow_pickle=True)
    assert (S8["y"] == y).all() and (S8["fold"] == fold).all()
    v8b, nR = tp(S8["ng_BASE"].argmax(1), f0, insel, Ls, pid)
    v8d, _ = tp(S8["ng_D3"].argmax(1), f0, insel, Ls, pid)
    r7iv = (nR, round(v8b, 4), round(v8d, 4), round(v8d - v8b, 4)) == TP_V8_F0
    log(f"  R7 (iv) v8 n-gram 단독 fold 0 (out/v11/H8/scores.npz ng_BASE·ng_D3): R {nR}행, BASE {v8b:.4f} -> D3 {v8d:.4f}, ΔTP {v8d - v8b:+.4f} "
        f"(기대 {TP_V8_F0}) -> {'맞음' if r7iv else '틀림'}")
    tb, nR2 = tp(Z["oof"].argmax(1), f0, insel, Ls, pid)
    td, _ = tp(Z["oof_tp_f0"].argmax(1), f0, insel, Ls, pid)
    tpv = dict(R=nR2, BASE=tb, D3=td, dTP=td - tb, sel_f0=int((insel & f0).sum()), v8=dict(BASE=v8b, D3=v8d, dTP=v8d - v8b))
    log(f"  H18 단독 fold 0: R {nR2}행, BASE {tb:.4f} -> D3 {td:.4f}, ΔTP {td - tb:+.4f} | v8 n-gram ΔTP {v8d - v8b:+.4f} | fold 0 sel 행 {tpv['sel_f0']}")
    log(f"      참고: TP fit 단독 fold 0 BA {bas(yy, Z['oof_tp_f0'][ii].argmax(1)):.4f} (BASE {r['single']:.4f})")

    # ------------------------------------------------------------ 부 셀 gem
    a, bb = ab("gem")
    inpair = np.isin(y, [a, bb])
    ya = y == a
    A = (top2(G) == np.sort([a, bb])).all(1)
    Sg = A & inpair
    dG = G[:, a] - G[:, bb]
    zng = branch_z(D["ng"], "gem")
    acc = lambda dd, m: float(((dd[m] > 0) == ya[m]).mean())
    aucf = lambda dd, m: float(roc_auc_score(ya[m], dd[m]))
    r5 = (int(A.sum()), int(Sg.sum()), round(acc(dG, Sg), 4), round(aucf(dG, inpair), 4))
    ok5 = r5 == R5_REF
    log(f"\n== 3. 부 셀 gem (전체 OOF). 재현 점검 R5: gem A / S 행 수, V11 쌍 안 정확도(S), 쌍 AUC(정답 쌍 안 {int(inpair.sum())}행) {r5} "
        f"(기대 {R5_REF}) -> {'맞음' if ok5 else '틀림'}")
    ctrl = {}
    for nm, zc, ref in (("D4P(v4 4B)", branch_z(v4["lora_oof"], "gem"), D4P_REF), ("NGP(v11 n-gram v8)", zng, NGP_REF)):
        Tc = pair_T(zc, inpair, ya)
        dc = (1 - BETA) * dG + BETA * zc / Tc
        Gc = redistribute(G, make_zmap({"gem": zc}, y), BETA)
        v = (round(acc(dc, Sg), 4), round(aucf(dc, inpair), 4), round(bas(y, sinkhorn_balance(Gc).argmax(1)), 4))
        okc = all(abs(u - w) <= TOL for u, w in zip(v, ref))
        ctrl[nm] = (v, okc)
        log(f"  R5 대조 {nm} gem: T {Tc} | 섞은 쌍 안 정확도(S) / 섞은 쌍 AUC / gem만 SK {v} (기대 {ref}) -> {'맞음' if okc else '틀림'}")
    okd = all(o for _, o in ctrl.values())
    ng_alone = aucf(zng, inpair)
    log(f"  참고: v11 n-gram v8 단독 쌍 안 정확도(S) {acc(zng, Sg):.4f}, 쌍 AUC(300행) {ng_alone:.4f} (설계 0.6446)")
    z = branch_z(Z["oof"], "gem")
    T = pair_T(z, inpair, ya)
    dm = (1 - BETA) * dG + BETA * z / T
    Gx = redistribute(G, make_zmap({"gem": z}, y), BETA)
    skx = sinkhorn_balance(Gx).argmax(1)
    pv = dict(T=T, pp1=acc(dm, Sg), mix_auc=aucf(dm, inpair), pp0=aucf(z, inpair), alone_acc=acc(z, Sg),
              sp_ng=float(spearmanr(z[inpair], zng[inpair])[0]), sp_G=float(spearmanr(z[inpair], dG[inpair])[0]),
              m2=bas(y, Gx.argmax(1)), sk=bas(y, skx), fix=int(((sk != y) & (skx == y) & Sg).sum()), brk=int(((sk == y) & (skx != y) & Sg).sum()))
    log(f"  [H18P gem] z = oof_a − oof_b (구문 SVC 점수 차) | T_e {T} | z 단독 쌍 AUC(300행) {pv['pp0']:.4f} | 섞은 쌍 안 정확도(S {int(Sg.sum())}행) "
        f"{pv['pp1']:.4f} ({int(round(pv['pp1'] * Sg.sum()))}행) | 섞은 쌍 AUC(300행) {pv['mix_auc']:.4f} (참고 {MIX_AUC_REF}) | z 단독 쌍 안 정확도(S) {pv['alone_acc']:.4f}")
    log(f"      Spearman(z, v11 n-gram a − b)(300행) {pv['sp_ng']:.4f} | Spearman(z, G_a − G_b)(300행) {pv['sp_G']:.4f} | gem만 재분배: 게이트 뒤 BA "
        f"{pv['m2']:.4f}, SK BA {pv['sk']:.4f} (V11 {sk_ba:.4f}) | S에서 SK 고침 {pv['fix']} / 망침 {pv['brk']}")
    log("      fold별 (섞은 쌍 안 정확도 / 섞은 쌍 AUC / z 단독 쌍 AUC): " + " | ".join(
        f"f{k} {acc(dm, Sg & (fold == k)):.4f} / {aucf(dm, inpair & (fold == k)):.4f} / {aucf(z, inpair & (fold == k)):.4f}" for k in range(5)))

    # ------------------------------------------------------------ 판정 입력
    m0 = (p0a is not None) and p0a["P01a"] >= CRIT["P01a"] - 1e-12
    m1, m2, m3 = r["single"] >= CRIT["P01"] - 1e-12, r["fix"] >= CRIT["P02"], r["a_fb"][1] > r["a_fb"][2]
    q0, q1 = pv["pp0"] > CRIT["PP0"], pv["pp1"] >= CRIT["PP1"] - 1e-12
    main_ok, sub_ok = m0 and m1 and m2 and m3, m0 and q0 and q1
    log(f"\n== 판정 입력 (design 5.3절, 실행 전 고정. 판정은 S2){' — selftest(v9 4B 가짜 입력)' if args.selftest else ''}")
    log(f"  P0-1a 부분 표본 H18 fold 0 단독 BA {('%.4f' % p0a['P01a']) if p0a else '없음'} (기준 ≥ {CRIT['P01a']}) -> {tf(m0)}")
    log(f"  P0-1 H18 단독 fold 0 BA {r['single']:.4f} (기준 ≥ {CRIT['P01']}) -> {tf(m1)}")
    log(f"  P0-2 V11 SK 오답 {int(w0.sum())}개 중 H18 단독 정답 {r['fix']}개 (기준 ≥ {CRIT['P02']}) -> {tf(m2)}")
    log(f"  P0-3 fold 0 행만 w 0.1로 섞은 SK: 고침 {r['a_fb'][1]} / 망침 {r['a_fb'][2]} (바뀐 {r['a_fb'][0]}, fold 0 SK BA Δ {r['a_d']:+.4f}) "
        f"(기준 고침 > 망침) -> {tf(m3)}")
    log(f"  P0-P0 gem z 단독 쌍 AUC(정답 쌍 안 {int(inpair.sum())}행) {pv['pp0']:.4f} (기준 > {CRIT['PP0']}) -> {tf(q0)}")
    log(f"  P0-P1 gem S {int(Sg.sum())}행 쌍 안 정확도(섞은 d′) {pv['pp1']:.4f} ({int(round(pv['pp1'] * Sg.sum()))}행) (기준 ≥ {CRIT['PP1']} = 146행 이상) -> {tf(q1)}")
    log(f"  TP fold 0 BASE {tpv['BASE']:.4f} -> D3 {tpv['D3']:.4f}, ΔTP {tpv['dTP']:+.4f} (v8 +0.0885, 판정 안 함)")
    log(f"  주 P0 (P0-1a·P0-1~3 모두 참) -> {tf(main_ok)} | 부 P0 (P0-1a·P0-P0·P0-P1 모두 참) -> {tf(sub_ok)} | 재현 점검 R4 {'맞음' if r4 else '틀림'}, "
        f"R5 {'맞음' if ok5 else '틀림'}, D4P·NGP {'맞음' if okd else '틀림'}, R7 (iv) {'맞음' if r7iv else '틀림'}")
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    clean = {k: v for k, v in r.items() if k != "L"}
    JSON_OUT.write_text(json.dumps(dict(selftest=args.selftest, P01a=(p0a or {}).get("P01a"),
                                        main=dict(P01=r["single"], P02=r["fix"], P03=list(r["a_fb"]), a_d=r["a_d"]),
                                        sub=dict(PP0=pv["pp0"], PP1=pv["pp1"]),
                                        ok=dict(P01a=bool(m0), P01=bool(m1), P02=bool(m2), P03=bool(m3), PP0=bool(q0), PP1=bool(q1),
                                                main=bool(main_ok), sub=bool(sub_ok)),
                                        H18=clean, pair_auc_f0=pair_auc, TP=tpv, gem=pv, ctrl={k: list(x[0]) for k, x in ctrl.items()},
                                        R4=bool(r4), R5=bool(ok5), ctrl_ok=bool(okd), R7iv=bool(r7iv)),
                                   ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log(f"  판정 숫자 저장: {JSON_OUT}")
    if not (r4 and ok5 and okd and r7iv) or abs(sk_ba - V11_SK_REF) > TOL:
        log(f"{FAIL}: 재현 점검 어긋남")
        sys.exit(2)
    log(f"{DONE} [{(time.time() - T0) / 60:.1f}분]")
    log(f"P0 주 {'통과' if main_ok else '거짓'}, 부 {'통과' if sub_ok else '거짓'}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
