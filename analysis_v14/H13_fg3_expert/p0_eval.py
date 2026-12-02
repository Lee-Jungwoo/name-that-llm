"""실험 14-H13 P0 평가 (design.md 4.4절 P0-1 ~ P0-3과 함께 보고할 값). CPU만, 재학습 없음.
(analysis_v14/H9_pair_expert/p0_eval.py를 복사해 세 라벨 전문가 판단으로 바꿨습니다. 원본은 고치지 않았습니다.)

V11 게이트 뒤 G = analysis_v12/H1_blend_w/h1lib.py Blend(ng, 4B v9, DeBERTa H4).gate(blend(W_BASE)) (s2_p0_ref.py와 같음), SK = sinkhorn_balance(G).
행 집합: 정답이 세 라벨인 지문 449행(inT), W = V11 SK 세 라벨 안 오답 183행, A1 = G 1순위 ∈ 세 라벨 426행.
전문가 E2 OOF z(out/v14/H13/ntl_fg3_v14h13_oof.npz, seed 42)로:
  P0-1 z 단독 3라벨 안 정확도(449행) ≥ 216행 (0.4811)
  P0-2 W 183행 중 z 단독 정답 ≥ 54행 (0.2951)
  P0-3 섞은 뒤(A1, β 0.5, T_e) Sinkhorn 3라벨 안 정확도(449행) ≥ 210행 (0.4677)
  P0-4 세 라벨 안 오답 겹침, z 단독 vs V11 블렌드 게이트 뒤 G (둘 다 세 칸 argmax 오답 / G 오답 247) ≤ 0.6883 (170행 이하)
  P0-5 같은 정의로 vs v9 4B (oof_v10 lora_logits, 오답 247) ≤ 0.7126 (176행 이하)   (P0-4·P0-5: S1 요청으로 P0 결과 전 추가, 설계 6f030a6)
함께 보고: fold 0 값(스펙 문장 정의), fold별 값, 세 라벨 오답 겹침, 라벨별 recall, W 고침 / 세 라벨 망침, T_e, E1 z의 같은 값, 섞은 뒤 SK BA,
세 라벨 밖 15개 recall, 탐침·s/스텝·시간·GPU 메모리(probe.json, times.json), E1 곡선(e1_curve.csv).
재현 점검 R5(449 / W 183 / V11 G·SK 3라벨 안 정확도 0.4499·0.4521 / A1 426)와 대조 D4T(v4 4B: T 1.5, SK BA 0.6442, 섞은 SK 3라벨 안 정확도 0.4499, W 고침 22).

사용: $PY -I -W ignore analysis_v14/H13_fg3_expert/p0_eval.py [--z <npz>] [--run <작업 폴더>]
      --selftest: 전문가 자리(E2·E1 모두)에 v9 4B 세 칸 로짓(analysis_v10/oof_v10.npz lora_logits). s2_p0_ref.log의 v9 4B A1 줄과 같아야 함
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "analysis_v12/H1_blend_w"))
sys.path.insert(0, str(HERE))
from h1lib import DEB_PATHS, W_BASE, Blend, bas, load_base, load_deb, sinkhorn_balance  # noqa: E402
from h13lib import (BETA, LABELS, LABELS3, OOF_H13, ROOT, SITE, T3, acc3, apply_A1, branch_z3, load_expert, n_right3,  # noqa: E402
                    redistribute3, site_line, temp3, y3_of, z_alone_right)

DONE, FAIL = "### H13 P0 평가 끝", "### H13 P0 평가 실패"
ap = argparse.ArgumentParser()
ap.add_argument("--z", default=str(OOF_H13))
ap.add_argument("--run", default=str(ROOT / "out/v14/H13/run"))
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
T0 = time.time()
CRIT = dict(P01=216, P02=54, P03=210, P04=170, P05=176)  # 설계 4.4절 (실행 전 고정, 행 수. P0-4·P0-5는 둘 다 틀린 행 수 상한)
OVL5_REF = dict(v4_G=(170, 247), v4_v9=(176, 247))  # R5 추가: v4 4B 겹침 0.6883 / 0.7126 (s2_p0_ref.log 끝 절)
R5_REF = dict(n3=449, W=183, accG=0.4499, accS=0.4521, A1=426, fold3=[90, 90, 90, 89, 90], Wfold=[34, 35, 31, 43, 40])
D4T_REF = dict(T=1.5, SK=0.6442, accS=0.4499, fix=22)        # 설계 2.3절 (이 PC 값)
V9_REF = dict(T=1.5, SK=0.6435, accG=0.4454, accS=0.4454, fix=7, brk=11, alone=0.4499, W=27)  # s2_p0_ref.log v9 4B (selftest)
OVL_REF = {"v4 4B": 0.6870, "v9 4B": 0.8415, "DeBERTa H4": 0.7398, "n-gram v8": 0.7398}
JSON_OUT = ROOT / ("out/v14/H13/p0_eval_selftest.json" if args.selftest else "out/v14/H13/p0_eval.json")


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def _z18(z3):
    """세 칸 z를 18칸 자리(T3 열)에 넣은 배열 (wrong3가 S[:, T3]를 쓰므로)."""
    out = np.full((len(z3), len(LABELS)), -1e9)
    out[:, T3] = z3
    return out


def main():
    log(f"== 0. 입력 | {site_line()}")
    D = load_base()
    y, fold = D["y"], D["fold"]
    deb = load_deb(DEB_PATHS["H4"], D)
    b = Blend(D["ng"], D["lora"], deb, y, D["folds"])
    G = b.gate(b.blend(W_BASE))
    SK = sinkhorn_balance(G)
    pG, pS = G.argmax(1), SK.argmax(1)
    log(f"  V11 게이트 뒤 BA {bas(y, pG):.4f}, SK BA {bas(y, pS):.4f} (이 PC 0.6431 / 0.6446, 서버 0.6420 / 0.6446)")
    v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    assert (v4["y"] == y).all() and (v4["fold"] == fold).all()
    if args.selftest:
        Z = {k: branch_z3(D["lora"]) for k in ("z", "z_e1")}
        log("  selftest: 전문가 z 자리(E2·E1 모두) = analysis_v10/oof_v10.npz lora_logits(v9 4B) 세 칸 (가짜 입력)")
    else:
        Z, info = load_expert(args.z, D["ids"], y, fold)
        log(f"  전문가: {info}")

    y3 = y3_of(y)
    inT = y3 >= 0
    W = inT & np.isin(pS, T3) & (pS != y)
    A1 = apply_A1(G)
    others = [c for c in range(len(LABELS)) if c not in T3]
    rec_out = lambda p: float(np.mean([np.mean(p[y == c] == c) for c in others]))

    # R5
    r5 = dict(n3=int(inT.sum()), W=int(W.sum()), accG=round(acc3(G, inT, y3), 4), accS=round(acc3(SK, inT, y3), 4), A1=int(A1.sum()),
              fold3=[int((inT & (fold == k)).sum()) for k in range(5)], Wfold=[int((W & (fold == k)).sum()) for k in range(5)])
    ok5 = r5 == R5_REF if SITE == "wsl" else (r5["n3"] == 449 and abs(r5["W"] - 183) <= 3 and abs(r5["accG"] - 0.4499) <= 0.003
                                               and abs(r5["accS"] - 0.4521) <= 0.003 and abs(r5["A1"] - 426) <= 3)
    log(f"\n== 1. 재현 점검 R5 (설계 2.2절) {r5}\n  기대 {R5_REF} ({'이 PC 같음' if SITE == 'wsl' else '서버 ±0.003·±3행'}) -> "
        f"{'맞음' if ok5 else '틀림'} | 세 라벨 밖으로 틀린 지문 {int((inT & ~np.isin(pS, T3)).sum())} (설계 105)")

    # D4T 대조 (설계 2.3절)
    zd = branch_z3(v4["lora_oof"])
    Td = temp3(zd, inT, y3)
    Gd = redistribute3(G, zd, Td, BETA, A1)
    Sd = sinkhorn_balance(Gd)
    pd_ = Sd.argmax(1)
    d4t = dict(T=Td, SK=round(bas(y, pd_), 4), accS=round(acc3(Sd, inT, y3), 4), fix=int((W & (pd_ == y)).sum()))
    okd = d4t == D4T_REF if SITE == "wsl" else (d4t["T"] == 1.5 and abs(d4t["SK"] - 0.6442) <= 0.0010)
    log(f"  대조 D4T(v4 4B) A1: {d4t} (기대 {D4T_REF}, {'이 PC 같음' if SITE == 'wsl' else '서버 BA ±0.0010'}) -> {'맞음' if okd else '틀림'}")
    assert float(np.abs(redistribute3(G, zd, Td, 0.0, A1) - G).max()) < 1e-9
    log("  β = 0 재분배 = V11 G (최대 차이 < 1e-9) 확인")

    # 세 라벨 안 오답 겹침 (설계 2.2절 추가 표, P0-4·P0-5)
    wrong3 = lambda S: (S[:, T3].argmax(1) != y3) & inT
    REFS = {"V11 G": wrong3(G), "V11 SK": wrong3(SK), "v9 4B": wrong3(D["lora"])}
    deb3 = load_deb(DEB_PATHS["H4"], D)
    CANDS = {"v4 4B": v4["lora_oof"], "DeBERTa H4": deb3, "n-gram v8": D["ng"], "v9 4B": D["lora"]}
    def ovl(S, rn):
        wr = REFS[rn]
        return int((wrong3(S) & wr).sum()), int(wr.sum())
    r5o = dict(v4_G=ovl(v4["lora_oof"], "V11 G"), v4_v9=ovl(v4["lora_oof"], "v9 4B"))
    ok5o = r5o == OVL5_REF if SITE == "wsl" else all(abs(r5o[k][0] - OVL5_REF[k][0]) <= 3 for k in r5o)
    log(f"  R5 추가: v4 4B 세 라벨 안 오답 겹침 vs V11 G / vs v9 4B (둘 다 틀림, 기준 오답) {r5o} (기대 {OVL5_REF} = 0.6883 / 0.7126, "
        f"{'이 PC 같음' if SITE == 'wsl' else '서버 ±3행'}) -> {'맞음' if ok5o else '틀림'}")
    ok5 = ok5 and ok5o
    OVT = {}

    # 전문가
    log(f"\n== 2. 전문가 (β = {BETA}, 적용 집합 A1 {int(A1.sum())}행)")
    vals = {}
    for key, lab in (("z", "E2 OOF (판정)"), ("z_e1", "E1 z (train 안 봄, 참고)")):
        z = Z[key]
        T = temp3(z, inT, y3)
        Gx = redistribute3(G, z, T, BETA, A1)
        Sx = sinkhorn_balance(Gx)
        px, pgx = Sx.argmax(1), Gx.argmax(1)
        zw = (z.argmax(1) != y3) & inT
        both = int((zw & (SK[:, T3].argmax(1) != y3)).sum())
        errV = int(((SK[:, T3].argmax(1) != y3) & inT).sum())
        v = dict(T=T, p01=z_alone_right(z, inT, y3), p02=z_alone_right(z, W, y3), p03=n_right3(Sx, inT, y3),
                 accG_mix=acc3(Gx, inT, y3), m2=bas(y, pgx), sk=bas(y, px), fix=int((W & (px == y)).sum()),
                 brk=int((inT & (pS == y) & (px != y)).sum()), brk_all=int(((pS == y) & (px != y)).sum()),
                 fix_all=int(((pS != y) & (px == y)).sum()), both=both, errZ=int(zw.sum()), errV=errV, rec_out=rec_out(px),
                 rec_alone={LABELS3[k]: float((z[y3 == k].argmax(1) == k).mean()) for k in range(3)},
                 rec_sk={LABELS3[k]: float((px[y3 == k] == T3[k]).mean()) for k in range(3)},
                 fold=[dict(n3=int((inT & (fold == k)).sum()), p01=z_alone_right(z, inT & (fold == k), y3),
                            nW=int((W & (fold == k)).sum()), p02=z_alone_right(z, W & (fold == k), y3),
                            p03=n_right3(Sx, inT & (fold == k), y3), v11G=n_right3(G, inT & (fold == k), y3),
                            v11S=n_right3(SK, inT & (fold == k), y3)) for k in range(5)])
        v["ovl"] = {rn: ovl(_z18(z), rn) for rn in REFS}
        vals[key] = v
        n3 = int(inT.sum())
        log(f"  [{lab}] T_e {T}")
        log(f"    z 단독 3라벨 안 정확도 {v['p01'] / n3:.4f} ({v['p01']}/{n3}행) | W 중 z 단독 정답 {v['p02']}/{int(W.sum())} "
            f"({v['p02'] / W.sum():.4f}) | 섞은 뒤 3라벨 안 정확도 G {v['accG_mix']:.4f}, SK {v['p03'] / n3:.4f} ({v['p03']}/{n3}행)")
        log(f"    섞은 뒤 게이트 뒤 BA {v['m2']:.4f}, SK BA {v['sk']:.4f} (V11 {bas(y, pS):.4f}, Δ {v['sk'] - bas(y, pS):+.4f}; D4T {d4t['SK']:.4f}) | "
            f"W 고침 {v['fix']}/{int(W.sum())}, 세 라벨 망침 {v['brk']} | 전체 고침 {v['fix_all']} / 망침 {v['brk_all']} | "
            f"세 라벨 밖 15개 SK recall 평균 {v['rec_out']:.4f} (V11 {rec_out(pS):.4f})")
        log(f"    세 라벨 오답 겹침: 둘 다 틀림 {both} / V11 SK 3칸 오답 {errV} = {both / errV:.4f} (전문가 3칸 오답 {v['errZ']}) | 참고 "
            + ", ".join(f"{k} {x:.4f}" for k, x in OVL_REF.items()))
        log("    라벨별 recall z 단독(세 칸) " + ", ".join(f"{k} {x:.3f}" for k, x in v["rec_alone"].items())
            + " | 섞은 뒤 SK(18칸) " + ", ".join(f"{k} {x:.3f}" for k, x in v["rec_sk"].items())
            + " | V11 SK " + ", ".join(f"{LABELS3[k]} {float((pS[y3 == k] == T3[k]).mean()):.3f}" for k in range(3)))
        log("    fold별 (z 단독 3라벨 안 정답 / 세 라벨 행 | W 중 z 단독 정답 / W | 섞은 SK 3라벨 안 정답 | V11 G / SK 3라벨 안 정답): "
            + " || ".join(f"f{k} {f['p01']}/{f['n3']} ({f['p01'] / f['n3']:.4f}) | {f['p02']}/{f['nW']} | {f['p03']} | {f['v11G']} / {f['v11S']}"
                          for k, f in enumerate(v["fold"])))

    log("\n== 2b. 세 라벨 안 오답 겹침 표 (정답 세 라벨 449행, 세 칸 argmax; 둘 다 틀림 / 기준 오답, 작을수록 기준의 오답을 덜 따라 함)")
    log("  | 후보 \\ 기준 | " + " | ".join(f"{rn} (오답 {int(REFS[rn].sum())})" for rn in REFS) + " | 자기 오답 |")
    log("  |---|" + "---|" * len(REFS) + "---|")
    rows_ = [(cn, S) for cn, S in CANDS.items()] + [("전문가 z (E2 OOF)", _z18(Z["z"])), ("E1 z", _z18(Z["z_e1"]))]
    for cn, S in rows_:
        cells = []
        for rn in REFS:
            if cn == "v9 4B" and rn == "v9 4B":
                cells.append("—")
                continue
            a_, b_ = ovl(S, rn)
            cells.append(f"{a_ / b_:.4f} ({a_})")
        log(f"  | {cn} | " + " | ".join(cells) + f" | {int(wrong3(S).sum())} |")

    # 학습 기록
    log("\n== 3. 학습 기록 (probe.json, times.json, e1_curve.csv)")
    run = Path(args.run)
    if args.selftest or not (run / "times.json").exists():
        log(f"  {'selftest: 건너뜀' if args.selftest else f'{run}/times.json 없음'}")
    else:
        pj = json.loads((run / "probe.json").read_text(encoding="utf-8"))
        tj = json.loads((run / "times.json").read_text(encoding="utf-8"))
        log(f"  환경 {tj.get('env')} | 탐침 {pj.get('gpu')}, 상한 {pj.get('mem_cap_gib')}GiB, {pj.get('minutes', 0):.1f}분")
        log("  | 후보 | 마이크로 배치 x 누적 | checkpointing | OOM | 최대 메모리(가장 긴 배치) GiB | 갱신 뒤 GiB | s/스텝 |")
        log("  |---|---|---|---|---|---|---|")
        for c in pj["candidates"]:
            log(f"  | {c['name']} | {c['batch_size']} x {c['grad_accum']} | {c['grad_ckpt']} | {c['oom']} | "
                f"{'-' if c['peak_gib'] is None else f'{c["peak_gib"]:.2f}'} | "
                f"{'-' if c['peak_all_gib'] is None else f'{c["peak_all_gib"]:.2f}'} | "
                f"{'-' if c['s_per_step'] is None else f'{c["s_per_step"]:.3f}'} |")
        log(f"  고른 설정 {pj.get('chosen')} ({pj.get('reason')}) | E1 스텝 {pj.get('n_steps')} | 예상 E1 {pj.get('est_stage1_h', 0):.2f}시간")
        e1 = tj.get("e1", {})
        log(f"  E1: 스텝 {e1.get('step')}/{e1.get('n_steps')}, {e1.get('minutes')}분(곡선 {e1.get('eval_minutes')}분 포함), "
            f"실측 s/스텝 {e1.get('s_per_step')}, 건너뜀 {e1.get('skipped')}/{e1.get('n_micro')}, 나뉜 3자 짝 {e1.get('split_units')}, "
            f"이어 한 스텝 {e1.get('resumed_from')} | E1 GPU 최대 {tj.get('e1_gpu_peak_gib')}GiB, 전체 최대 {tj.get('gpu_peak_gib_all')}GiB")
        for k in [k for k in tj if k.startswith("e2-") and not k.endswith("_first_grad")]:
            r = tj[k]
            log(f"  {k}: {r['rows']}행, 스텝 {r['step']}/{r['n_steps']}, {r['minutes']}분, {r['s_per_step']}초/스텝")
        log(f"  예측 분 {tj.get('predict')} | 전체 {tj.get('total_min')}분 ({tj.get('total_min', 0) / 60:.2f}시간) | 최대 RSS {tj.get('peak_rss_gb')}GB")
        log(f"  T7 384토큰 넘어 잘린 지문 {({k: v['truncated'] for k, v in tj.get('tok', {}).items()})}")
        sps = e1.get("s_per_step") or 0
        h13s_h = (sps * (e1.get("n_steps") or 0) + 60 * (e1.get("eval_minutes") or 0)) / 3600
        e2m = sum(tj[k]["minutes"] for k in tj if k.startswith("e2-fold") and not k.endswith("_first_grad"))
        prm = sum(v for k, v in (tj.get("predict") or {}).items())
        log(f"  H13s 예상 GPU 시간(실측 s/스텝 기준, 추정): E1 {sps:.3f} s/스텝 x {e1.get('n_steps')}스텝 + 곡선 = {h13s_h:.2f}시간, "
            f"E2 fold 5개 {e2m / 60:.2f}시간, 예측(E1 z + OOF) {prm / 60:.2f}시간, 준비·탐침 약 {(pj.get('minutes', 0) + 3) / 60:.2f}시간 "
            f"-> 합 약 {h13s_h + e2m / 60 + prm / 60 + (pj.get('minutes', 0) + 3) / 60:.2f}시간 (full 없음)")
        cp = run / "e1_curve.csv"
        if cp.exists():
            cv = pd.read_csv(cp)
            log("  E1 곡선 (train 세 라벨 449행, 기록만): " + " | ".join(f"{int(r.step)} ({r.frac:.0%}) 손실 {r.loss3:.4f} 정확도 {r.acc3:.4f}"
                                                               for r in cv.itertuples()))

    v = vals["z"]
    p1, p2, p3 = v["p01"] >= CRIT["P01"], v["p02"] >= CRIT["P02"], v["p03"] >= CRIT["P03"]
    (o4, n4), (o5, n5) = v["ovl"]["V11 G"], v["ovl"]["v9 4B"]
    p4, p5 = o4 <= CRIT["P04"], o5 <= CRIT["P05"]
    f0 = v["fold"][0]
    log(f"\n== 판정 입력 (design 4.4절, 실행 전 고정. 판정은 S2){' — selftest(v9 4B 가짜 입력)' if args.selftest else ''}")
    log(f"  P0-1 z 단독 3라벨 안 정확도(정답 세 라벨 449행) {v['p01'] / 449:.4f} ({v['p01']}행) (기준 ≥ 216행 = 0.4811) -> {tf(p1)}")
    log(f"  P0-2 W(V11 SK 세 라벨 안 오답 {int(W.sum())}행) 중 z 단독 정답 {v['p02']}행 ({v['p02'] / W.sum():.4f}) (기준 ≥ 54행 = 0.2951) -> {tf(p2)}")
    log(f"  P0-3 섞은 뒤(A1, β {BETA}, T_e {v['T']}) SK 3라벨 안 정확도(449행) {v['p03'] / 449:.4f} ({v['p03']}행) (기준 ≥ 210행 = 0.4677) -> {tf(p3)}")
    log(f"  P0-4 세 라벨 안 오답 겹침 z 단독 vs V11 블렌드 게이트 뒤 G {o4 / n4:.4f} ({o4}/{n4}행) (기준 ≤ 0.6883 = 170행 이하) -> {tf(p4)}")
    log(f"  P0-5 세 라벨 안 오답 겹침 z 단독 vs v9 4B {o5 / n5:.4f} ({o5}/{n5}행) (기준 ≤ 0.7126 = 176행 이하) -> {tf(p5)}")
    log(f"  P0 (P0-1 ~ P0-5 모두 참) -> {tf(p1 and p2 and p3 and p4 and p5)} | 재현 점검 R5 {'맞음' if ok5 else '틀림'}, D4T {'맞음' if okd else '틀림'}")
    log(f"  (함께 보고, 판정 안 함) fold 0만: z 단독 3라벨 안 정확도 {f0['p01'] / f0['n3']:.4f} ({f0['p01']}/{f0['n3']}행, 스펙 문장 기준 V11 G 0.4778 + 0.03 = 0.5078) "
          f"-> {tf(f0['p01'] / f0['n3'] >= 0.5078 - 1e-12)} | W fold 0 중 z 단독 정답 {f0['p02']}/{f0['nW']} ({f0['p02'] / max(1, f0['nW']):.4f}, 스펙 25%) "
          f"-> {tf(f0['p02'] / max(1, f0['nW']) >= 0.25)}")
    log(f"  (함께 보고) E1 z: z 단독 {vals['z_e1']['p01']}행 ({vals['z_e1']['p01'] / 449:.4f}), W 중 정답 {vals['z_e1']['p02']}, "
        f"섞은 SK 3라벨 안 {vals['z_e1']['p03']}행 ({vals['z_e1']['p03'] / 449:.4f}), T_e {vals['z_e1']['T']}, 섞은 SK BA {vals['z_e1']['sk']:.4f}")
    ok = ok5 and okd
    if args.selftest:
        same = (v["T"] == V9_REF["T"] and round(v["sk"], 4) == V9_REF["SK"] and round(v["accG_mix"], 4) == V9_REF["accG"]
                and round(v["p03"] / 449, 4) == V9_REF["accS"] and v["fix"] == V9_REF["fix"] and v["brk"] == V9_REF["brk"]
                and round(v["p01"] / 449, 4) == V9_REF["alone"] and v["p02"] == V9_REF["W"])
        if SITE != "wsl":
            same = v["T"] == V9_REF["T"] and abs(v["sk"] - V9_REF["SK"]) <= 0.0010
        log(f"  selftest: 전문가 = v9 4B이므로 s2_p0_ref.log의 v9 4B A1 줄 {V9_REF}와 같아야 함 -> {'맞음' if same else '틀림'} "
            f"(T {v['T']}, SK {v['sk']:.4f}, 섞은 G {v['accG_mix']:.4f} / SK {v['p03'] / 449:.4f}, W 고침 {v['fix']}, 망침 {v['brk']}, "
            f"단독 {v['p01'] / 449:.4f}, W 정답 {v['p02']})")
        ok = ok and same
    js = dict(selftest=args.selftest, site=SITE, P01=v["p01"], P02=v["p02"], P03=v["p03"], P04=o4, P05=o5, P0=bool(p1 and p2 and p3 and p4 and p5),
              ok=dict(P01=p1, P02=p2, P03=p3, P04=bool(p4), P05=bool(p5)), ovl={k: vv["ovl"] for k, vv in vals.items()},
              T_e=v["T"], sk=v["sk"], m2=v["m2"], fix=v["fix"], brk=v["brk"], overlap=v["both"] / v["errV"], rec_out=v["rec_out"],
              fold=v["fold"], e1=dict(P01=vals["z_e1"]["p01"], P02=vals["z_e1"]["p02"], P03=vals["z_e1"]["p03"], T=vals["z_e1"]["T"]),
              R5=bool(ok5), D4T=bool(okd))
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(js, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log(f"  저장: {JSON_OUT}")
    if not ok:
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
