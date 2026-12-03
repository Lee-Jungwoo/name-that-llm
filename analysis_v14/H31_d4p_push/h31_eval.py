"""실험 14-H31 OOF 평가: SK (design 4.2), m 18 G2 경로 OOF (4.3), 재현 점검 R1·R2·R4·R6·R7 (8장). CPU만.

1. 입력: h31lib.load_inputs() (v11 G, D4P GC4 nested T, GC4_fullT, H29 (k_f, a_f) = out/v14/H29/sel_d0.json SEL).
2. R1 V11 M1 / 게이트 뒤 / SK, R2 D4P 게이트 뒤 / SK, Δ_SK P fold.
3. SK (묶음 없음 = 모든 n_i = 1, 게이트 → 보정 → Sinkhorn, 2,699행): 군 BASE·D4P·H29·H31 (+ H29_full·H31_full 참고).
   Δ(군 − V11) 점 추정, 95% 구간, P(Δ > 0), fold별 Δ, Δ > 0 fold 수, 고침/망침 (프롬프트 150개 paired bootstrap 1,000회 seed 0,
   h19_eval.py와 같은 방식). R4: SK 경로에서 H31 예측 = D4P 예측, H29 예측 = BASE 예측.
4. m 18 G2 경로 OOF: 묶음 = fast_clusters(train text, 0.9), 6군 BA, Δ(군 − 기준) [95%] P fold별, 고침/망침. R6·R7.
판정 숫자는 out/v14/H31/h31_eval.json (selftest는 R1·R2·R4만 보고 json을 쓰지 않음).

사용: .venv/bin/python -I -W ignore analysis_v14/H31_d4p_push/h31_eval.py [--selftest]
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
sys.path.insert(0, str(HERE))
from h31lib import (ARMS, BETA, C4_NAMES, CLUSTER_DISTANCE, DIFFS, H29_SEL_JSON, KA_FULL, LABELS, OUT, SINKHORN,  # noqa: E402
                    T_FULL_EXPECT, arm_preds, bas, cname, corrected, fast_clusters, load_inputs, pname, sinkhorn_balance,
                    sizes, t_full_ok)

ap = argparse.ArgumentParser()
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
SELF = args.selftest
DONE, FAIL = "### H31 평가 끝", "### H31 평가 실패"
T0 = time.time()
TOL = 0.0005
R1_REF = dict(M1=0.6342, gate=0.6420, SK=0.6446)
R2_REF = dict(gate=0.6457, SK=0.6468, d=0.0022, p=0.807, npos=4)


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def fail(msg):
    log(f"{FAIL}: {msg}")
    sys.exit(2)


def main():
    log(f"== 0. 입력 {el()}{' — SELFTEST (R1·R2·R4만)' if SELF else ''}")
    X = load_inputs()
    G, GC4, GC4F, BL, y, fold, PROMPT, TEXT = (X[k] for k in ("G", "GC4", "GC4F", "BL", "y", "fold", "PROMPT", "TEXT"))
    PICKS = X["PICKS"]
    N = len(y)
    log(f"  OOF {N}행, 라벨 {len(LABELS)}개, 프롬프트 {len(np.unique(PROMPT))}개 | 군 {ARMS}")
    log(f"  H29 (k_f, a_f) = {H29_SEL_JSON.relative_to(H29_SEL_JSON.parents[3])} picks.SEL (수정 시각 "
        f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(H29_SEL_JSON.stat().st_mtime))}): " + " / ".join(cname(c) for c in PICKS)
        + f" | full_SEL {cname(X['FULL_SEL'])} | _full 군 (k, a) = {cname(KA_FULL)}")
    log("  D4P nested 목록·T (fold별, h24lib.load_all c4_lists): " + " || ".join(
        f"f{k}: " + ", ".join(f"{n} T {T}" for n, (_, T) in zip(C4_NAMES, ls)) for k, ls in enumerate(X["c4_lists"])))
    okT, gotT = t_full_ok(X["T_full"])
    log(f"  D4P 전체 OOF T (_full 군, h19lib.redistribute_full, β {BETA}): " + ", ".join(f"{n} ({pname(p)}) T {T}" for n, (p, T) in zip(C4_NAMES, X["T_full"]))
        + f" | 기대 {T_FULL_EXPECT} -> {'같음' if okT else '다름'}")
    if not okT:
        fail(f"전체 OOF T가 design 1장 값과 다름: {gotT}")
    sk = lambda S: sinkhorn_balance(S, SINKHORN["rho"], SINKHORN["n_iter"], SINKHORN["damping"])

    prompts = np.unique(PROMPT)
    rows_of = {p: np.where(PROMPT == p)[0] for p in prompts}
    rng = np.random.default_rng(0)
    BOOT = [np.concatenate([rows_of[p] for p in rng.choice(prompts, len(prompts))]) for _ in range(1000)]
    folds = [np.where(fold == k)[0] for k in range(5)]

    def paired(pb, pa):  # h19_eval.py·h29_p0.py paired와 같음
        d = np.array([bas(y[i], pb[i]) - bas(y[i], pa[i]) for i in BOOT])
        fd = [bas(y[b], pb[b]) - bas(y[b], pa[b]) for b in folds]
        ch = pb != pa
        oka = pa == y
        return dict(v=bas(y, pb) - bas(y, pa), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)),
                    p=float(np.mean(d > 0)), fd=[float(x) for x in fd], npos=int(sum(x > 0 for x in fd)),
                    chg=int(ch.sum()), fix=int((ch & (pb == y) & ~oka).sum()), brk=int((ch & oka & (pb != y)).sum()))

    def qline(q):
        return (f"{q['v']:+.4f} ({q['v']:+.6f}) [{q['lo']:+.4f}, {q['hi']:+.4f}] P(Δ>0) {q['p']:.3f} | fold별 "
                + " / ".join(f"{x:+.4f}" for x in q["fd"]) + f" | Δ>0 fold {q['npos']}/5 | 바뀜 {q['chg']}, 고침 {q['fix']} / 망침 {q['brk']}")

    # ------------------------------------------------------------ SK 경로 (묶음 없음)
    cl1 = np.arange(N)
    GhS = corrected(ARMS, G, GC4, GC4F, fold, cl1, PICKS)
    SKP = {a: sk(GhS[a]).argmax(1) for a in ARMS}
    GATEP = {a: GhS[a].argmax(1) for a in ARMS}

    # ------------------------------------------------------------ R1·R2·R4
    log(f"\n== 1. 재현 점검 R1·R2·R4 (design 8장) {el()}")
    r1v = dict(M1=bas(y, BL.argmax(1)), gate=bas(y, GATEP["BASE"]), SK=bas(y, SKP["BASE"]))
    r1 = all(abs(r1v[k] - v) <= TOL for k, v in R1_REF.items())
    log(f"  R1 V11 M1 / 게이트 뒤 / SK: {r1v['M1']:.4f} / {r1v['gate']:.4f} / {r1v['SK']:.4f} "
        f"(기대 {R1_REF['M1']} / {R1_REF['gate']} / {R1_REF['SK']} ± {TOL}) -> {'맞음' if r1 else '틀림'}")
    qd = paired(SKP["D4P"], SKP["BASE"])
    r2v = dict(gate=bas(y, GATEP["D4P"]), SK=bas(y, SKP["D4P"]))
    r2 = (abs(r2v["gate"] - R2_REF["gate"]) <= TOL and abs(r2v["SK"] - R2_REF["SK"]) <= TOL and abs(qd["v"] - R2_REF["d"]) <= TOL
          and abs(qd["p"] - R2_REF["p"]) <= 0.01 and qd["npos"] == R2_REF["npos"])
    log(f"  R2 D4P 게이트 뒤 / SK: {r2v['gate']:.4f} / {r2v['SK']:.4f}, Δ_SK(D4P − V11) {qd['v']:+.4f} ({qd['v']:+.6f}) P {qd['p']:.3f} "
        f"fold {qd['npos']}/5 (기대 {R2_REF['gate']} / {R2_REF['SK']}, +{R2_REF['d']} P {R2_REF['p']} {R2_REF['npos']}/5, "
        f"허용 ± {TOL}, P ± 0.01) -> {'맞음' if r2 else '틀림'}")
    nH31 = int((SKP["H31"] != SKP["D4P"]).sum())
    nH29 = int((SKP["H29"] != SKP["BASE"]).sum())
    dmax = max(float(np.abs(GhS["H31"] - GC4).max()), float(np.abs(GhS["H29"] - G).max()))
    nF = int((SKP["H31_full"] != sk(GC4F).argmax(1)).sum()) + int((SKP["H29_full"] != SKP["BASE"]).sum())
    r4 = nH31 == 0 and nH29 == 0
    log(f"  R4 SK 경로(묶음 없음, 모든 n_i = 1): 예측이 다른 지문 H31 − D4P {nH31}개, H29 − BASE {nH29}개 (기준 정확히 0) | "
        f"max|Ĝ − 입력| {dmax:.3g} | (참고) _full 군도 같은 방식 다른 지문 {nF}개 -> {'맞음' if r4 else '틀림'}")
    if not (r1 and r2 and r4):
        fail(f"재현 점검 어긋남 (R1 {tf(r1)}, R2 {tf(r2)}, R4 {tf(r4)})")
    if SELF:
        log(f"  재현 점검: R1 {tf(r1)}, R2 {tf(r2)}, R4 {tf(r4)} (selftest라 여기서 끝)")
        log(f"{DONE} {el()}")
        return

    # ------------------------------------------------------------ 2. SK 표 (4.2)
    log(f"\n== 2. SK (design 4.2): 묶음 없음, 2,699행. 게이트 뒤 = 보정 뒤 argmax, SK = sinkhorn_balance(보정 뒤) argmax. "
        f"Δ는 군 − V11(BASE), 프롬프트 150개 paired bootstrap 1,000회 seed 0 {el()}")
    log("  | 군 | 게이트 뒤 BA | SK BA | Δ_SK(군 − V11) [95%] P(Δ>0) | fold별 Δ | Δ>0 fold | 바뀜 / 고침 / 망침 |")
    SKT = {}
    for a in ARMS:
        q = paired(SKP[a], SKP["BASE"])
        q["gate"], q["sk"] = bas(y, GATEP[a]), bas(y, SKP[a])
        SKT[a] = q
        if a == "BASE":
            log(f"  | {a} | {q['gate']:.4f} | {q['sk']:.4f} | — | — | — | — |")
        else:
            log(f"  | {a}{' (참고)' if a.endswith('_full') else ''} | {q['gate']:.4f} | {q['sk']:.4f} | {q['v']:+.4f} ({q['v']:+.6f}) "
                f"[{q['lo']:+.4f}, {q['hi']:+.4f}] P {q['p']:.3f} | " + " / ".join(f"{x:+.4f}" for x in q["fd"])
                + f" | {q['npos']}/5 | {q['chg']} / {q['fix']} / {q['brk']} |")
    for a, b in (("H31", "D4P"), ("H31", "H29"), ("H31_full", "D4P")):
        log(f"  [SK {a} − {b}] {qline(paired(SKP[a], SKP[b]))}")

    # ------------------------------------------------------------ 3. m 18 OOF (4.3)
    cl18 = fast_clusters(TEXT.tolist(), CLUSTER_DISTANCE)
    sz = pd.Series(cl18).value_counts()
    n18 = sizes(cl18)
    log(f"\n== 3. m 18 G2 경로 OOF (design 4.3): 2,699행, 묶음 {len(sz)}개 (크기 1 {(sz == 1).sum()}개, 2~9 "
        f"{((sz >= 2) & (sz <= 9)).sum()}개, 10~18 {((sz >= 10) & (sz <= 18)).sum()}개, 18 초과 {(sz > 18).sum()}개), "
        f"n_i ≤ 9 지문 {(n18 <= 9).sum()}개 {el()}")
    P18, Gh18 = arm_preds(ARMS, G, GC4, GC4F, fold, cl18, PICKS)
    log("  | 군 − 기준 | 군 BA | Δ [95%] P(Δ>0) | fold별 Δ | Δ>0 fold | 바뀜 / 고침 / 망침 |")
    log(f"  | BASE | {bas(y, P18['BASE']):.4f} | — | — | — | — |")
    M18 = {}
    for a, b in DIFFS:
        q = paired(P18[a], P18[b])
        q["ba"] = bas(y, P18[a])
        M18[f"{a}-{b}"] = q
        log(f"  | {a} − {b} | {q['ba']:.4f} | {q['v']:+.4f} ({q['v']:+.6f}) [{q['lo']:+.4f}, {q['hi']:+.4f}] P {q['p']:.3f} | "
            + " / ".join(f"{x:+.4f}" for x in q["fd"]) + f" | {q['npos']}/5 | {q['chg']} / {q['fix']} / {q['brk']} |")
    ch = P18["H31"] != P18["H29"]
    cnt = pd.Series([(LABELS[t], LABELS[o], LABELS[n]) for t, o, n in zip(y[ch], P18["H29"][ch], P18["H31"][ch])]).value_counts()
    log("  [m18] H31이 H29와 다르게 예측한 지문 (정답, H29 예측 → H31 예측) 상위 10개: "
        + "; ".join(f"({t}, {o} → {n}) {c}{' 고침' if n == t else ' 망침' if o == t else ''}" for (t, o, n), c in cnt.head(10).items()))

    # R6 순서 무관
    log(f"\n== 4. 재현 점검 R6·R7 (m18) {el()}")
    perm = np.random.default_rng(0).permutation(N)
    clp = fast_clusters(TEXT[perm].tolist(), CLUSTER_DISTANCE)
    ct = pd.crosstab(cl18[perm], clp).astype(bool)
    same_part = bool(ct.sum(1).max() == 1 and ct.sum(0).max() == 1)
    Ghp = corrected(["H31"], G[perm], GC4[perm], GC4F[perm], fold[perm], clp, PICKS)["H31"]
    back = np.empty_like(Ghp)
    back[perm] = Ghp
    r6d = float(np.abs(back - Gh18["H31"]).max())
    r6 = r6d <= 1e-10
    log(f"  R6 순서 무관: m18 행 순서를 섞어(seed 0) 묶음을 다시 만들고(분할 같음: {same_part}) 계산한 H31 Ĝ를 되돌린 값 − 원래 값 "
        f"최대 절대 차이 {r6d:.3g} (기준 ≤ 1e-10) -> {'맞음' if r6 else '틀림'}")
    # R7 크기 제한
    kf = np.array([float(PICKS[f][0]) for f in range(5)])[fold]
    chg = np.abs(Gh18["H31"] - GC4).max(1) > 0
    bad = int((chg & ~((n18 <= kf) & (n18 >= 2))).sum())
    r7 = bad == 0
    log(f"  R7 크기 제한: m18에서 H31의 H29 단계가 바꾼 지문(Ĝ ≠ GC4) {int(chg.sum())}개 중 2 ≤ n_i ≤ k_fold(i)가 아닌 지문 {bad}개 "
        f"(기준 0) -> {'맞음' if r7 else '틀림'}")
    if not (r6 and r7):
        fail(f"재현 점검 어긋남 (R6 {tf(r6)}, R7 {tf(r7)})")

    js = dict(R=dict(R1=r1, R2=r2, R4=r4, R6=r6, R7=r7), R1=r1v, R2=dict(**r2v, d=qd["v"], p=qd["p"], npos=qd["npos"]),
              R4=dict(H31_D4P=nH31, H29_BASE=nH29), R6=r6d, R7=dict(changed=int(chg.sum()), bad=bad),
              T_full={n: float(T) for n, (_, T) in zip(C4_NAMES, X["T_full"])}, picks=[cname(c) for c in PICKS],
              SK={a: {k: v for k, v in q.items()} for a, q in SKT.items()}, M18=M18)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "h31_eval.json").write_text(json.dumps(js, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log(f"  판정 숫자 저장: {OUT / 'h31_eval.json'}")
    log(f"  재현 점검: R1 {tf(r1)}, R2 {tf(r2)}, R4 {tf(r4)}, R6 {tf(r6)}, R7 {tf(r7)} (R3·R3b·R5는 sim_h31.log)")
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
