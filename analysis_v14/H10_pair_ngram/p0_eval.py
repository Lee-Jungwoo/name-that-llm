"""실험 14-H10 P0 평가 (design.md 4.3절 P0-1 ~ P0-3과 함께 보고할 값). CPU만, 재학습 없음.
(analysis_v14/H9_pair_expert/p0_eval.py를 복사해 OOF 경로·전문가 키(z·zs·z_em)·P0-3 문턱·학습 기록 부분만 바꾸고,
 설계 4.3절 '함께 보고' 항목 Spearman·NGP를 더했습니다. 원본은 고치지 않았습니다.)

V11 게이트 뒤 G = analysis_v12/H1_blend_w/h1lib.py Blend(ng, 4B v9, DeBERTa H4).gate(blend(W_BASE)) (s2_ref.py와 같음).
gem 전문가 OOF z(out/v14/H10/ntl_pairng_v14h10_gem_oof.npz)로:
  A = G 1·2순위가 gem 쌍인 지문, S = A 중 정답이 쌍 안, 정답 쌍 안 지문(300행)
  T_e = pair_T(z, 정답 쌍 안, y == a), 섞은 d′ = 0.5 · (G_a − G_b) + 0.5 · z / T_e
  P0-1 S 쌍 안 정확도(섞은 d′) ≥ 0.6765 | P0-2 쌍 AUC(300행, 섞은 d′) ≥ 0.7013 | P0-3 쌍 AUC(300행, z 단독) ≥ 0.6646
함께 보고: z 단독 쌍 안 정확도(S), fold별 값, H10s·EM의 같은 세 값, T_e, Spearman(z, v11 n-gram a − b)·Spearman(z, G_a − G_b)(300행),
S에서 SK 고침/망침, gem만 재분배했을 때 게이트 뒤·SK BA (V11 0.6420 / 0.6446, D4P 0.6461, NGP 0.6435), 시간·메모리(times.json).
재현 점검 R5(gem A 226 / S 215, V11 쌍 안 정확도 0.6465, 쌍 AUC 0.6913), 대조 D4P(v4 4B) gem 값(설계 2.2절: 0.6698 / 0.6936 / gem만 SK 0.6461),
대조 NGP(v11 n-gram v8) gem 값(0.6233 / 0.6860 / gem만 SK 0.6435).
마지막 줄: "P0 통과" 또는 "P0 거짓". 판정 숫자는 out/v14/H10/p0[_selftest].json에도 씁니다.

사용: .venv/bin/python -I -W ignore analysis_v14/H10_pair_ngram/p0_eval.py [--z <npz>] [--times <json>]
      --selftest: 전문가 자리에 v4 4B 로짓 a − b(D4P와 같은 값)를 넣은 가짜 입력. 섞은 값이 설계 2.2절 D4P 값과 같아야 함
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
from h10lib import BETA, OOF_P0, OUT, ROOT, ab, branch_z, load_expert, make_zmap, pair_T, redistribute, top2  # noqa: E402

DONE, FAIL = "### H10 P0 평가 끝", "### H10 P0 평가 실패"
ap = argparse.ArgumentParser()
ap.add_argument("--z", default=str(OOF_P0).format("gem"))
ap.add_argument("--times", default=str(OUT / "times.json"))
ap.add_argument("--json", default="")
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
JSON_OUT = Path(args.json) if args.json else OUT / ("p0_selftest.json" if args.selftest else "p0.json")
T0 = time.time()
CRIT = dict(P01=0.6765, P02=0.7013, P03=0.6646)  # 설계 4.3절 (실행 전 고정)
R5_REF = (226, 215, 0.6465, 0.6913)
D4P_REF = (0.6698, 0.6936, 0.6461)  # 설계 2.2절 D4P gem: 섞은 쌍 안 정확도(S), 섞은 쌍 AUC, gem만 SK
NGP_REF = (0.6233, 0.6860, 0.6435)  # 설계 2.2절 NGP gem (s2_ref.log)
TOL = 0.0005
KEYS = (("z", "H10 (U, 판정)"), ("zs", "H10s (U 프롬프트 80%)"), ("z_em", "EM (짝 파일만, 진단)"))


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def main():
    D = load_base()
    y, fold = D["y"], D["fold"]
    deb = load_deb(DEB_PATHS["H4"], D)
    b = Blend(D["ng"], D["lora"], deb, y, D["folds"])
    G = b.gate(b.blend(W_BASE))
    SK = sinkhorn_balance(G)
    ba_g, ba_sk = bas(y, G.argmax(1)), bas(y, SK.argmax(1))
    log(f"== 0. 입력 | V11 게이트 뒤 BA {ba_g:.4f}, SK BA {ba_sk:.4f} (기대 0.6420 / 0.6446)")
    v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    assert (v4["y"] == y).all() and (v4["fold"] == fold).all()
    a, bb = ab("gem")
    if args.selftest:
        Z = {k: branch_z(v4["lora_oof"], "gem") for k, _ in KEYS}
        log("  selftest: 전문가 z 자리(H10·H10s·EM 모두) = v4 4B 로짓 a − b (D4P와 같은 값, 가짜 입력)")
    else:
        Z, info = load_expert(args.z, D["ids"], y, fold, keys=tuple(k for k, _ in KEYS))
        log(f"  gem 전문가: {info}")

    inpair = np.isin(y, [a, bb])
    ya = y == a
    A = (top2(G) == np.sort([a, bb])).all(1)
    S = A & inpair
    dG = G[:, a] - G[:, bb]
    zng = branch_z(D["ng"], "gem")
    acc = lambda dd, m: float(((dd[m] > 0) == ya[m]).mean())
    auc = lambda dd, m: float(roc_auc_score(ya[m], dd[m]))

    # R5
    r5 = (int(A.sum()), int(S.sum()), round(acc(dG, S), 4), round(auc(dG, inpair), 4))
    ok5 = r5 == R5_REF
    log(f"\n== 1. 재현 점검 R5 (gem A / S 행 수, V11 쌍 안 정확도(S), 쌍 AUC(정답 쌍 안 {int(inpair.sum())}행)) {r5} (기대 {R5_REF}) "
        f"-> {'맞음' if ok5 else '틀림'}")
    log(f"  fold별 S 행 수 " + " ".join(str(int((S & (fold == k)).sum())) for k in range(5)))

    # 대조 D4P·NGP (설계 2.2절)
    ctrl = {}
    for nm, zc, ref in (("D4P(v4 4B)", branch_z(v4["lora_oof"], "gem"), D4P_REF), ("NGP(v11 n-gram v8)", zng, NGP_REF)):
        Tc = pair_T(zc, inpair, ya)
        dc = (1 - BETA) * dG + BETA * zc / Tc
        Gc = redistribute(G, make_zmap({"gem": zc}, y), BETA)
        v = (round(acc(dc, S), 4), round(auc(dc, inpair), 4), round(bas(y, sinkhorn_balance(Gc).argmax(1)), 4))
        okc = all(abs(u - w) <= TOL for u, w in zip(v, ref))
        ctrl[nm] = (v, okc)
        log(f"  대조 {nm} gem: T {Tc} | 섞은 쌍 안 정확도(S) / 섞은 쌍 AUC / gem만 SK {v} (기대 {ref}) -> {'맞음' if okc else '틀림'}")
    okd = all(o for _, o in ctrl.values())
    d4p = ctrl["D4P(v4 4B)"][0]

    # 전문가
    log(f"\n== 2. gem 전문가 (β = {BETA}, 섞은 d′ = (1 − β)·(G_a − G_b) + β·z/T_e)")
    vals = {}
    for key, lab in KEYS:
        z = Z[key]
        T = pair_T(z, inpair, ya)
        dm = (1 - BETA) * dG + BETA * z / T
        Gx = redistribute(G, make_zmap({"gem": z}, y), BETA)
        skx = sinkhorn_balance(Gx).argmax(1)
        v = dict(T=T, p01=acc(dm, S), p02=auc(dm, inpair), p03=auc(z, inpair), alone_acc=acc(z, S), alone_auc_S=auc(z, S),
                 m2=bas(y, Gx.argmax(1)), sk=bas(y, skx),
                 fix=int(((SK.argmax(1) != y) & (skx == y) & S).sum()), brk=int(((SK.argmax(1) == y) & (skx != y) & S).sum()),
                 sp_ng=float(spearmanr(z[inpair], zng[inpair])[0]), sp_G=float(spearmanr(z[inpair], dG[inpair])[0]))
        v["fold"] = [(acc(dm, S & (fold == k)), auc(dm, inpair & (fold == k)), auc(z, inpair & (fold == k))) for k in range(5)]
        vals[key] = v
        log(f"  [{lab}] T_e {T} | 섞은 쌍 안 정확도(S {int(S.sum())}행) {v['p01']:.4f} ({int(round(v['p01'] * S.sum()))}행) | "
            f"섞은 쌍 AUC(300행) {v['p02']:.4f} | z 단독 쌍 AUC(300행) {v['p03']:.4f} | z 단독 쌍 안 정확도(S) {v['alone_acc']:.4f} | "
            f"z 단독 쌍 AUC(S) {v['alone_auc_S']:.4f}")
        log(f"      Spearman(z, v11 n-gram a − b)(300행) {v['sp_ng']:.4f} | Spearman(z, G_a − G_b)(300행) {v['sp_G']:.4f}")
        log(f"      gem만 재분배: 게이트 뒤 BA {v['m2']:.4f} (V11 {ba_g:.4f}), SK BA {v['sk']:.4f} (V11 {ba_sk:.4f}, D4P gem만 {d4p[2]:.4f}, "
            f"NGP gem만 {ctrl['NGP(v11 n-gram v8)'][0][2]:.4f}) | S에서 SK 고침 {v['fix']} / 망침 {v['brk']}")
        log("      fold별 (섞은 쌍 안 정확도 / 섞은 쌍 AUC / z 단독 쌍 AUC): "
            + " | ".join(f"f{k} {p:.4f} / {q:.4f} / {r:.4f}" for k, (p, q, r) in enumerate(v["fold"])))
    log(f"  참고: V11 fold별 쌍 안 정확도(S) / 쌍 AUC: " + " | ".join(
        f"f{k} {acc(dG, S & (fold == k)):.4f} / {auc(dG, inpair & (fold == k)):.4f}" for k in range(5)))
    log(f"  참고: v11 n-gram v8 단독 쌍 안 정확도(S) {acc(zng, S):.4f}, 쌍 AUC(300행) {auc(zng, inpair):.4f} (설계 2.2절 0.6186 / 0.6446)")

    # 학습 기록
    log("\n== 3. 학습 기록 (times.json)")
    tp = Path(args.times)
    if args.selftest or not tp.exists():
        log(f"  {'selftest: 건너뜀' if args.selftest else f'{tp} 없음'}")
    else:
        Tj = json.loads(tp.read_text(encoding="utf-8"))
        log(f"  환경 {Tj.get('env')}")
        for var, r in Tj["pairs"].get("gem", {}).items():
            fl = r.get("folds", [])
            log(f"  gem {var}: 행 {r.get('rows'):,}, 피처 {r.get('n_features'):,}, 어휘 fit + train transform {r.get('vec_sec')}초 | "
                f"LR fold별 초 {[f['sec'] for f in fl]}, 반복 {[f['n_iter'] for f in fl]}, 수렴 {all(f['converged'] for f in fl)}, "
                f"fold k 지문 {[f['fold_k_rows_in_fit'] for f in fl]}"
                + (f" | full {r['full']['sec']}초, 반복 {r['full']['n_iter']}" if "full" in r else "")
                + f" | 변형 전체 {r.get('total_sec')}초, 최대 RSS {r.get('maxrss_gb')}GB")

    v = vals["z"]
    p1, p2, p3 = v["p01"] >= CRIT["P01"] - 1e-12, v["p02"] >= CRIT["P02"] - 1e-12, v["p03"] >= CRIT["P03"] - 1e-12
    p0 = p1 and p2 and p3
    log(f"\n== 판정 입력 (design 4.3절, 실행 전 고정. 판정은 S2){' — selftest(v4 4B 가짜 입력)' if args.selftest else ''}")
    log(f"  P0-1 gem S {int(S.sum())}행 쌍 안 정확도(섞은 d′) {v['p01']:.4f} ({int(round(v['p01'] * S.sum()))}행) (기준 ≥ {CRIT['P01']} = 146행 이상) -> {tf(p1)}")
    log(f"  P0-2 gem 쌍 AUC(정답 쌍 안 {int(inpair.sum())}행, 섞은 d′) {v['p02']:.4f} (기준 ≥ {CRIT['P02']}) -> {tf(p2)}")
    log(f"  P0-3 gem 쌍 AUC(300행, 전문가 z 단독) {v['p03']:.4f} (기준 ≥ {CRIT['P03']}) -> {tf(p3)}")
    log(f"  P0 (모두 참) -> {tf(p0)} | T_e {v['T']} | 재현 점검 R5 {'맞음' if ok5 else '틀림'}, D4P·NGP {'맞음' if okd else '틀림'}")
    if args.selftest:
        same = all(abs(a_ - b_) <= TOL for a_, b_ in zip((v["p01"], v["p02"], v["sk"]), D4P_REF))
        log(f"  selftest: 전문가 = v4 4B이므로 P0-1·P0-2·gem만 SK가 D4P 값 {D4P_REF}와 같아야 함 -> {'맞음' if same else '틀림'} "
            f"({v['p01']:.4f}, {v['p02']:.4f}, {v['sk']:.4f}) | P0-3 = v4 4B 쌍 AUC {v['p03']:.4f} (기대 0.6656)")
        okd = okd and same and abs(v["p03"] - 0.6656) <= TOL
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(dict(selftest=args.selftest, P01=v["p01"], P02=v["p02"], P03=v["p03"], ok=dict(P01=bool(p1), P02=bool(p2), P03=bool(p3), P0=bool(p0)),
                                        vals={k: {kk: vv for kk, vv in x.items()} for k, x in vals.items()},
                                        ctrl={k: list(x[0]) for k, x in ctrl.items()}, R5=bool(ok5), ctrl_ok=bool(okd)),
                                   ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"  판정 숫자 저장: {JSON_OUT}")
    if not (ok5 and okd):
        log(f"{FAIL}: 재현 점검 어긋남")
        sys.exit(2)
    log(f"{DONE} [{(time.time() - T0) / 60:.1f}분]")
    log("P0 통과" if p0 else "P0 거짓")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
