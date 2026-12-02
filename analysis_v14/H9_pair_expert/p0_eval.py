"""실험 14-H9 P0 평가 (design.md 4.4절 P0-1 ~ P0-3과 함께 보고할 값). CPU만, 재학습 없음.

V11 게이트 뒤 G = analysis_v12/H1_blend_w/h1lib.py Blend(ng, 4B v9, DeBERTa H4).gate(blend(W_BASE)) (s2_p0_ref.py와 같음).
gem 전문가 OOF z(out/v14/H9/p0/ntl_pairexp_v14h9_gem_oof.npz)로:
  A = G 1·2순위가 gem 쌍인 지문, S = A 중 정답이 쌍 안, 정답 쌍 안 지문(300행)
  T_e = pair_T(z, 정답 쌍 안, y == a), 섞은 d′ = 0.5 · (G_a − G_b) + 0.5 · z / T_e
  P0-1 S 쌍 안 정확도(섞은 d′) ≥ 0.6765 | P0-2 쌍 AUC(300행, 섞은 d′) ≥ 0.7013 | P0-3 쌍 AUC(300행, z 단독) ≥ 0.6466
함께 보고: z 단독 쌍 안 정확도(S), fold별 값, E2s·E1·S1H의 같은 세 값, T_e, gem만 재분배했을 때 게이트 뒤·SK BA, s/스텝·시간·GPU 메모리(times.json).
재현 점검 R5(gem A 226 / S 215, V11 쌍 안 정확도 0.6465, 쌍 AUC 0.6913)와 대조 D4P(v4 4B) gem 값(설계 2.3절: 0.6698 / 0.6936 / gem만 SK 0.6461).

사용: .venv/bin/python -I -W ignore analysis_v14/H9_pair_expert/p0_eval.py [--z <npz>] [--times <json>]
      --selftest: 전문가 자리에 v4 4B 로짓 a − b(D4P와 같은 값)를 넣은 가짜 입력. 섞은 값이 설계 2.3절 D4P 값과 같아야 함
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "analysis_v12/H1_blend_w"))
sys.path.insert(0, str(HERE))
from h1lib import DEB_PATHS, W_BASE, Blend, bas, load_base, load_deb, sinkhorn_balance  # noqa: E402
from h9lib import BETA, OOF_P0, ROOT, ab, branch_z, load_expert, make_zmap, pair_T, redistribute, top2  # noqa: E402

DONE, FAIL = "### H9 P0 평가 끝", "### H9 P0 평가 실패"
ap = argparse.ArgumentParser()
ap.add_argument("--z", default=str(OOF_P0).format("gem"))
ap.add_argument("--times", default=str(ROOT / "out/v14/H9/p0/times.json"))
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
T0 = time.time()
CRIT = dict(P01=0.6765, P02=0.7013, P03=0.6466)  # 설계 4.4절 (실행 전 고정)
R5_REF = (226, 215, 0.6465, 0.6913)
D4P_REF = (0.6698, 0.6936, 0.6461)  # 설계 2.3절 D4P gem: 섞은 쌍 안 정확도(S), 섞은 쌍 AUC, gem만 SK
TOL = 0.0005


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
        Z = {k: branch_z(v4["lora_oof"], "gem") for k in ("z", "zs", "z_e1", "z_s1h")}
        log("  selftest: 전문가 z 자리(E2·E2s·E1·S1H 모두) = v4 4B 로짓 a − b (D4P와 같은 값, 가짜 입력)")
    else:
        Z, info = load_expert(args.z, D["ids"], y, fold)
        log(f"  gem 전문가: {info}")

    inpair = np.isin(y, [a, bb])
    ya = y == a
    A = (top2(G) == np.sort([a, bb])).all(1)
    S = A & inpair
    dG = G[:, a] - G[:, bb]
    acc = lambda dd, m: float(((dd[m] > 0) == ya[m]).mean())
    auc = lambda dd, m: float(roc_auc_score(ya[m], dd[m]))

    # R5
    r5 = (int(A.sum()), int(S.sum()), round(acc(dG, S), 4), round(auc(dG, inpair), 4))
    ok5 = r5 == R5_REF
    log(f"\n== 1. 재현 점검 R5 (gem A / S 행 수, V11 쌍 안 정확도(S), 쌍 AUC(정답 쌍 안 {int(inpair.sum())}행)) {r5} (기대 {R5_REF}) "
        f"-> {'맞음' if ok5 else '틀림'}")
    log(f"  fold별 S 행 수 " + " ".join(str(int((S & (fold == k)).sum())) for k in range(5)) + " (설계 45 42 42 41 45)")

    # D4P 대조 (설계 2.3절)
    zd = branch_z(v4["lora_oof"], "gem")
    Td = pair_T(zd, inpair, ya)
    dd = (1 - BETA) * dG + BETA * zd / Td
    Gd = redistribute(G, make_zmap({"gem": zd}, y), BETA)
    d4p = (round(acc(dd, S), 4), round(auc(dd, inpair), 4), round(bas(y, sinkhorn_balance(Gd).argmax(1)), 4))
    okd = all(abs(u - v) <= TOL for u, v in zip(d4p, D4P_REF))
    log(f"  대조 D4P(v4 4B) gem: T {Td} | 섞은 쌍 안 정확도(S) / 섞은 쌍 AUC / gem만 SK {d4p} (기대 {D4P_REF}) -> {'맞음' if okd else '틀림'}")

    # 전문가
    log(f"\n== 2. gem 전문가 (β = {BETA}, 섞은 d′ = (1 − β)·(G_a − G_b) + β·z/T_e)")
    vals = {}
    for key, lab in (("z", "E2 (판정)"), ("zs", "E2s (시드 +100)"), ("z_e1", "E1 (E2 전, 참고)"), ("z_s1h", "S1H (학습 전, 참고)")):
        z = Z[key]
        T = pair_T(z, inpair, ya)
        dm = (1 - BETA) * dG + BETA * z / T
        Gx = redistribute(G, make_zmap({"gem": z}, y), BETA)
        skx = sinkhorn_balance(Gx).argmax(1)
        v = dict(T=T, p01=acc(dm, S), p02=auc(dm, inpair), p03=auc(z, inpair), alone_acc=acc(z, S), alone_auc_S=auc(z, S),
                 m2=bas(y, Gx.argmax(1)), sk=bas(y, skx),
                 fix=int(((SK.argmax(1) != y) & (skx == y) & S).sum()), brk=int(((SK.argmax(1) == y) & (skx != y) & S).sum()))
        v["fold"] = [(acc(dm, S & (fold == k)), auc(dm, inpair & (fold == k)), auc(z, inpair & (fold == k))) for k in range(5)]
        vals[key] = v
        log(f"  [{lab}] T_e {T} | 섞은 쌍 안 정확도(S {int(S.sum())}행) {v['p01']:.4f} ({int(round(v['p01'] * S.sum()))}행) | "
            f"섞은 쌍 AUC(300행) {v['p02']:.4f} | z 단독 쌍 AUC(300행) {v['p03']:.4f} | z 단독 쌍 안 정확도(S) {v['alone_acc']:.4f} | "
            f"z 단독 쌍 AUC(S) {v['alone_auc_S']:.4f}")
        log(f"      gem만 재분배: 게이트 뒤 BA {v['m2']:.4f} (V11 {ba_g:.4f}), SK BA {v['sk']:.4f} (V11 {ba_sk:.4f}, D4P gem만 {d4p[2]:.4f}) | "
            f"S에서 SK 고침 {v['fix']} / 망침 {v['brk']}")
        log("      fold별 (섞은 쌍 안 정확도 / 섞은 쌍 AUC / z 단독 쌍 AUC): "
            + " | ".join(f"f{k} {p:.4f} / {q:.4f} / {r:.4f}" for k, (p, q, r) in enumerate(v["fold"])))
    log(f"  참고: V11 fold별 쌍 안 정확도(S) / 쌍 AUC: " + " | ".join(
        f"f{k} {acc(dG, S & (fold == k)):.4f} / {auc(dG, inpair & (fold == k)):.4f}" for k in range(5)))

    # 학습 기록
    log("\n== 3. 학습 기록 (times.json)")
    tp = Path(args.times)
    if args.selftest or not tp.exists():
        log(f"  {'selftest: 건너뜀' if args.selftest else f'{tp} 없음'}")
    else:
        Tj = json.loads(tp.read_text(encoding="utf-8"))
        g = Tj["pairs"]["gem"]
        e1 = g["runs"].get("e1", {})
        log(f"  GPU {Tj.get('gpu')} | torch {Tj.get('torch')} | transformers {Tj.get('transformers')} | T2 {Tj['checks'].get('T2')}")
        log(f"  E1: 스텝 {e1.get('steps')}/{e1.get('n_steps')}, 시간 점검 s/스텝(스텝 5~55) {e1.get('probe_s_per_step')}, 평균 s/스텝 {e1.get('s_per_step')}, "
            f"{e1.get('minutes')}분, 건너뜀 {e1.get('skipped')}, fp16 overflow {e1.get('overflow')}")
        for k, r in g["runs"].items():
            if k != "e1":
                log(f"  {k}: 단위 {r.get('n_units')} (짝 {r.get('n_pairs')}), 스텝 {r.get('steps')}, {r.get('minutes', 0):.2f}분, {r.get('s_per_step', 0):.3f}초/스텝")
        log(f"  단계별 분 {g.get('stages_min')} | GPU 메모리 최대 {g.get('gpu_peak_gib')}GiB | 쌍 전체 {g['stages_min'].get('total')}분 | "
            f"노트북 전체 {Tj.get('total_min')}분 | 점검 " + ", ".join(f"{c} {g['checks'][c].get('ok') if isinstance(g['checks'][c], dict) else g['checks'][c]}"
                                                                         for c in g["checks"]))
        log(f"  E1 잘린 비율(512토큰) {g.get('e1_trunc_rate')}")

    v = vals["z"]
    p1, p2, p3 = v["p01"] >= CRIT["P01"] - 1e-12, v["p02"] >= CRIT["P02"] - 1e-12, v["p03"] >= CRIT["P03"] - 1e-12
    log(f"\n== 판정 입력 (design 4.4절, 실행 전 고정. 판정은 S2){' — selftest(v4 4B 가짜 입력)' if args.selftest else ''}")
    log(f"  P0-1 gem S {int(S.sum())}행 쌍 안 정확도(섞은 d′) {v['p01']:.4f} ({int(round(v['p01'] * S.sum()))}행) (기준 ≥ {CRIT['P01']} = 146행 이상) -> {tf(p1)}")
    log(f"  P0-2 gem 쌍 AUC(정답 쌍 안 {int(inpair.sum())}행, 섞은 d′) {v['p02']:.4f} (기준 ≥ {CRIT['P02']}) -> {tf(p2)}")
    log(f"  P0-3 gem 쌍 AUC(300행, 전문가 z 단독) {v['p03']:.4f} (기준 ≥ {CRIT['P03']}) -> {tf(p3)}")
    log(f"  P0 (모두 참) -> {tf(p1 and p2 and p3)} | T_e {v['T']} | 재현 점검 R5 {'맞음' if ok5 else '틀림'}, D4P {'맞음' if okd else '틀림'}")
    if args.selftest:
        same = all(abs(a_ - b_) <= TOL for a_, b_ in zip((v["p01"], v["p02"], v["sk"]), D4P_REF))
        log(f"  selftest: 전문가 = v4 4B이므로 P0-1·P0-2·gem만 SK가 D4P 값 {D4P_REF}와 같아야 함 -> {'맞음' if same else '틀림'} "
            f"({v['p01']:.4f}, {v['p02']:.4f}, {v['sk']:.4f}) | P0-3 = v4 4B 쌍 AUC {v['p03']:.4f} (설계 2.2절 0.6656)")
        okd = okd and same and abs(v["p03"] - 0.6656) <= TOL
    if not (ok5 and okd):
        log(f"{FAIL}: 재현 점검 어긋남")
        sys.exit(2)
    log(f"{DONE} [{(time.time() - T0) / 60:.1f}분]")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
