"""실험 14-H19 OOF 평가 (design.md 7장 R1·R2·R4·R5·R6 → 5장 P0 → 5.2절 P0 기각 규칙, 6장 C1·C4와 부 지표). CPU만, 학습 없음.
(analysis_v14/H10_pair_ngram/h10_eval.py의 bootstrap·fold별 Δ·8쌍 표 코드를 복사해 군을 바꿨습니다. 원본은 고치지 않았습니다.)

군 (G = V11 게이트 뒤 log 확률 하나, z = v4 4B(analysis_v4/oof_v4.npz lora_oof) 로짓 a − b):
  V11       G 그대로                                                       (기준 C0)
  M         규칙 B, fold k 행에는 fold 밖으로 고른 쌍 목록·T, β 0.5            판정 셀
  C4        4쌍 고정(gem, glm, fg53, fgfl), T는 fold 밖, β 0.5                 대조 ("4쌍만")
  MA / MC   규칙 A / C, fold 밖, β 0.5                                         진단
  M_b0.3 / M_b0.7  M과 같은 목록·T, β 0.3 / 0.7                               진단
  M_full    규칙 B, 전체 OOF 목록·T (커널 목록의 낙관값, 참고만)
  D4P_fullT 4쌍 고정, 전체 OOF T (R4 재현 점검만)
지표: M2 게이트 뒤(재분배 뒤) argmax, SK = sinkhorn_balance(G′)(ρ 0.35, 10회, damping 0.5, 2,699행) argmax(주 지표).
bootstrap: 프롬프트 150개 단위 paired 1,000회, rng seed 0 (h10_eval.py와 같음).
판정 숫자는 out/v14/H19/h19_eval.json에 씁니다(sim_h19.py가 종합 줄에 씀). 로그 끝(끝 표시 바로 앞)에 'P0 통과' 또는 'P0 거짓'.

사용: .venv/bin/python -I -W ignore analysis_v14/H19_pair_wide/h19_eval.py
"""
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
from h1lib import DEB_PATHS, LABELS as LABELS_H1, ROOT, W_BASE, Blend, bas, load_base, load_deb, sinkhorn_balance  # noqa: E402
from h19lib import (BETA, C4_LIST, K, LABELS, OUT, Selector, applied_mask, nested_lists, pname, redistribute_full,  # noqa: E402
                    redistribute_nested, top2)

DONE, FAIL = "### H19 평가 끝", "### H19 평가 실패"
T0 = time.time()
TOL = 0.0005
L2I = {l: i for i, l in enumerate(LABELS)}
V11_REF = dict(LORA=0.6072, M1=0.6342, M2=0.6420, SK=0.6446)          # R1
R4_REF = dict(M2=0.6457, SK=0.6472, SK_gem=0.6461)                    # R4
# R5 (design 2.3절 표, logs/s2_ref.log·s2_ref_alt.log)
R5_FULL = {"A": ["claude-fable-5·glm-5.3", "claude-opus-5·glm-5.3", "glm-5.3·glm-5.3-flash"],
           "B": ["gpt-5.5·qwen3.8-max", "gpt-5.6-luna·gpt-5.6-terra", "gemini-3.7-flash·gemini-3.8-flash", "claude-fable-5·glm-5.3",
                 "claude-opus-4-6·claude-opus-4-8", "claude-opus-5·glm-5.3", "glm-5.3·glm-5.3-flash"]}
R5_NFULL = {"A": 3, "B": 7, "C": 36}
R5_FOLDS = {"A": [4, 5, 4, 4, 4], "B": [9, 5, 7, 7, 9], "C": [34, 31, 32, 33, 30]}
R5_ROWS = {"A": 408, "B": 834, "C": 2296}
R5_A_FOLD = [  # s2_ref.log nested 줄
    ["gpt-5.6-sol·kimi-k3", "claude-fable-5·glm-5.3", "claude-opus-5·glm-5.3", "glm-5.3·glm-5.3-flash"],
    ["gpt-5.6-luna·gpt-5.6-terra", "claude-fable-5·glm-5.3", "claude-opus-4-6·claude-opus-4-8", "qwen3.8-max·kimi-k3", "glm-5.3·glm-5.3-flash"],
    ["gpt-5.5·qwen3.8-max", "claude-fable-5·glm-5.3", "claude-opus-5·glm-5.3", "glm-5.3·glm-5.3-flash"],
    ["claude-fable-5·glm-5.3", "claude-opus-4-6·claude-opus-4-8", "claude-opus-5·glm-5.3", "glm-5.3·glm-5.3-flash"],
    ["gpt-5.6-luna·gpt-5.6-sol", "claude-fable-5·glm-5.3", "claude-opus-5·glm-5.3", "glm-5.3·glm-5.3-flash"]]
PAIRS8 = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
          ("claude-fable-5", "glm-5.3"), ("gpt-5.6-luna", "gpt-5.6-sol"), ("gemini-3.6-flash", "gemini-3.7-flash"),
          ("gpt-5.6-sol", "gpt-5.6-terra"), ("gpt-5.5", "kimi-k3")]  # pair_v10_v11.py
JSON_OUT = OUT / "h19_eval.json"


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def lists_str(ls):
    return ", ".join(f"{pname(p)} (T {T})" for p, T in ls)


def main():
    assert LABELS == LABELS_H1
    D = load_base()
    y, fold, pid, folds = D["y"], D["fold"], D["pid"], D["folds"]
    N = len(y)
    deb = load_deb(DEB_PATHS["H4"], D)
    v4f = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    assert (v4f["y"] == y).all() and (v4f["fold"] == fold).all() and list(v4f["labels"]) == LABELS
    v4 = v4f["lora_oof"]
    b = Blend(D["ng"], D["lora"], deb, y, folds)  # V11 (h1lib, 기본 lsm; s2_ref*.py와 같음)
    BL = b.blend(W_BASE)
    G = b.gate(BL)
    SK0 = sinkhorn_balance(G)
    pk = SK0.argmax(1)
    log(f"== 0. 입력 {el()}")
    log(f"  n-gram·4B(v9): analysis_v10/oof_v10.npz | DeBERTa: {DEB_PATHS['H4']} | v4 4B z: analysis_v4/oof_v4.npz lora_oof ({v4.dtype}) | "
        f"지문 {N}개, 프롬프트 {len(np.unique(pid))}개 | β {BETA}")

    # ------------------------------------------------------------ 고르기 (design 3.2절)
    sel = Selector(G, pk, v4, y)
    full = np.ones(N, bool)
    NL = {r: nested_lists(sel, fold, r) for r in "ABC"}
    NL["C4"] = nested_lists(sel, fold, pairs=C4_LIST)
    FL = {r: sel.select(full, r) for r in "ABC"}
    FL["C4"] = sel.fixed(C4_LIST, full)
    log(f"\n== 1. 고른 쌍과 T (fold k 목록은 fold ≠ k 행으로 고름) {el()}")
    for r, nm in (("B", "M (규칙 B)"), ("A", "MA (규칙 A)"), ("C4", "C4 (4쌍 고정)"), ("C", "MC (규칙 C)")):
        log(f"  [{nm}]")
        for k in range(5):
            log(f"    fold {k}: {len(NL[r][k])}쌍 | {lists_str(NL[r][k])}")
        log(f"    전체 OOF{' (M_full, 커널 목록)' if r == 'B' else ''}: {len(FL[r])}쌍 | {lists_str(FL[r])}")

    # ------------------------------------------------------------ 군
    GT = {"V11": G,
          "M": redistribute_nested(G, v4, fold, NL["B"], BETA),
          "C4": redistribute_nested(G, v4, fold, NL["C4"], BETA),
          "MA": redistribute_nested(G, v4, fold, NL["A"], BETA),
          "MC": redistribute_nested(G, v4, fold, NL["C"], BETA),
          "M_b0.3": redistribute_nested(G, v4, fold, NL["B"], 0.3),
          "M_b0.7": redistribute_nested(G, v4, fold, NL["B"], 0.7),
          "M_full": redistribute_full(G, v4, FL["B"], BETA),
          "D4P_fullT": redistribute_full(G, v4, FL["C4"], BETA)}
    ARMS = list(GT)
    SKL = {a: (SK0 if a == "V11" else sinkhorn_balance(GT[a])) for a in ARMS}
    R = {a: dict(M2=GT[a].argmax(1), SK=SKL[a].argmax(1)) for a in ARMS}
    ba = lambda pred, idx=slice(None): bas(y[idx], pred[idx])
    per_fold = lambda pred: [ba(pred, bb) for _, bb in folds]

    # ------------------------------------------------------------ 재현 점검
    log(f"\n== 2. 재현 점검 (design 7장, 하나라도 어긋나면 멈추고 S2에 알림) {el()}")
    r1 = True
    for key, ref in V11_REF.items():
        v = ba(D["lora"].argmax(1)) if key == "LORA" else ba(BL.argmax(1)) if key == "M1" else ba(R["V11"][key])
        okk = abs(v - ref) <= TOL
        r1 &= okk
        log(f"  R1 V11 {key}: {v:.4f} (기대 {ref} ± {TOL}) {'맞음' if okk else '틀림'}")
    r2 = True
    for nm, ls in (("M", NL["B"]), ("C4", NL["C4"]), ("MC", NL["C"])):
        g0 = redistribute_nested(G, v4, fold, ls, 0.0)
        mx = float(np.abs(g0 - G).max())
        d_m2 = int((g0.argmax(1) != R["V11"]["M2"]).sum())
        d_sk = int((sinkhorn_balance(g0).argmax(1) != R["V11"]["SK"]).sum())
        okk = mx < 1e-9 and d_m2 == 0 and d_sk == 0
        r2 &= okk
        log(f"  R2 {nm} 목록으로 β = 0: G′ − G 최대 절대 차이 {mx:.2g} (기준 < 1e-9), argmax 다른 지문 게이트 뒤 {d_m2}개 / SK {d_sk}개 (기대 0) "
            f"{'맞음' if okk else '틀림'}")
    gem = C4_LIST[0]
    Tgem = dict(FL["C4"])[gem]
    mine4 = dict(M2=ba(R["D4P_fullT"]["M2"]), SK=ba(R["D4P_fullT"]["SK"]),
                 SK_gem=ba(sinkhorn_balance(redistribute_full(G, v4, [(gem, Tgem)], BETA)).argmax(1)))
    r4 = all(abs(mine4[k] - R4_REF[k]) <= TOL for k in R4_REF)
    log(f"  R4 D4P_fullT: 4쌍 게이트 뒤 {mine4['M2']:.4f} / SK {mine4['SK']:.4f}, gem만 SK {mine4['SK_gem']:.4f} "
        f"(기대 {R4_REF['M2']} / {R4_REF['SK']}, {R4_REF['SK_gem']} ± {TOL}) {'맞음' if r4 else '틀림'} | T: {lists_str(FL['C4'])}")
    r5 = True
    for r in "ABC":
        nfold = [len(x) for x in NL[r]]
        rows = int(applied_mask(G, fold, NL[r])[0].sum())
        names = [pname(p) for p, _ in FL[r]]
        okk = len(FL[r]) == R5_NFULL[r] and nfold == R5_FOLDS[r] and rows == R5_ROWS[r]
        if r in R5_FULL:
            okk &= names == R5_FULL[r]
        if r == "A":
            okk &= [[pname(p) for p, _ in x] for x in NL[r]] == R5_A_FOLD
        r5 &= okk
        log(f"  R5 규칙 {r}: 전체 OOF {len(FL[r])}쌍 (기대 {R5_NFULL[r]}){' 목록 ' + ('같음' if names == R5_FULL[r] else '다름') if r in R5_FULL else ''}, "
            f"fold별 {nfold} (기대 {R5_FOLDS[r]}){', fold별 목록(s2_ref.log) ' + ('같음' if [[pname(p) for p, _ in x] for x in NL[r]] == R5_A_FOLD else '다름') if r == 'A' else ''}, "
            f"nested 적용 행 {rows} / {N} (기대 {R5_ROWS[r]}) {'맞음' if okk else '틀림'}")
    # R6: fold k 행의 y를 무작위로 섞어 fold k 목록·T를 다시 고름 -> 같아야 함
    r6 = True
    diffs = []
    for k in range(5):
        yk = y.copy()
        m = np.where(fold == k)[0]
        yk[m] = np.random.default_rng(100 + k).permutation(y[m])
        assert (yk[m] != y[m]).any()
        s2 = Selector(G, pk, v4, yk)  # pk = SK(G) argmax는 라벨을 안 씀
        for r in "ABC":
            same = s2.select(fold != k, r) == NL[r][k]
            r6 &= same
            if not same:
                diffs.append(f"fold {k} 규칙 {r}")
        same = s2.fixed(C4_LIST, fold != k) == NL["C4"][k]
        r6 &= same
        if not same:
            diffs.append(f"fold {k} C4 T")
    log(f"  R6 nested 누수: fold k 행의 y를 섞어(seed 100 + k) 다시 고른 규칙 A·B·C 목록·T와 C4 T가 같음 -> {'맞음' if r6 else '틀림'}"
        f"{' (다름: ' + ', '.join(diffs) + ')' if diffs else ''} (5 fold × 4)")
    log("  R3(test 경로 V11 = out/v12/H3/sim_runs.csv ba_BASE)는 sim_h19.py")
    if not (r1 and r2 and r4 and r5 and r6):
        log(f"  재현 점검: R1 {tf(r1)}, R2 {tf(r2)}, R4 {tf(r4)}, R5 {tf(r5)}, R6 {tf(r6)}")
        log(f"{FAIL}: 재현 점검 R1·R2·R4·R5·R6 어긋남")
        sys.exit(2)

    # ------------------------------------------------------------ P0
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
    log(f"\n== 3. 군별 OOF BA (n = {N}, 95% 구간은 프롬프트 bootstrap) {el()}")
    for a in ARMS:
        log(f"  [{a}]")
        for key, lab in METRICS:
            log(f"    {lab:24s} {ci(R[a][key])} | fold별 " + " / ".join(f"{x:.4f}" for x in per_fold(R[a][key])))
    log(f"\n  요약 표   {'M2':>7s} {'SK':>7s}")
    for a in ARMS:
        log(f"  {a:9s} {ba(R[a]['M2']):7.4f} {ba(R[a]['SK']):7.4f}")

    log("\n== 4. 차이: 점 추정 [95% 구간] P(Δ>0) | fold별 Δ | Δ>0 fold 수 (프롬프트 150개 paired bootstrap 1,000회, seed 0)")
    COMPS = [("M", "V11"), ("C4", "V11"), ("MA", "V11"), ("MC", "V11"), ("M_b0.3", "V11"), ("M_b0.7", "V11"), ("M", "C4"),
             ("M_full", "V11"), ("D4P_fullT", "V11")]
    NUM = {}
    for bn, an in COMPS:
        log(f"  [{bn} − {an}]{' (참고, 판정 안 함)' if bn in ('M_full', 'D4P_fullT') else ''}")
        for key, lab in METRICS:
            q = NUM[(bn, an, key)] = paired(R[bn][key], R[an][key])
            log(f"    {lab:24s}: {qline(q)}")

    # 고침 / 망침 (SK argmax, 2,699행)
    skV = R["V11"]["SK"]
    okV = skV == y
    FB = {}
    log(f"\n== 5. 고침 / 망침 (SK argmax, 2,699행 전체, 기준 V11) {el()}")
    for a in ("M", "C4", "MA", "MC", "M_b0.3", "M_b0.7"):
        p = R[a]["SK"]
        ch = p != skV
        fix, brk = int((ch & (p == y) & ~okV).sum()), int((ch & okV & (p != y)).sum())
        FB[a] = (fix, brk)
        log(f"  {a:7s} vs V11: SK 예측이 바뀐 지문 {int(ch.sum())}, 고침 {fix} / 망침 {brk} (고침 − 망침 {fix - brk:+d})")

    # 쌍별 표 (M)
    cover, which = applied_mask(G, fold, NL["B"])
    skM = R["M"]["SK"]
    dG = lambda a, bb: G[:, a] - G[:, bb]
    union = sorted({p for ls in NL["B"] for p, _ in ls})
    log(f"\n== 6. 바뀐 쌍별 표 (M, 규칙 B nested). 재분배 행 = fold k 행 중 G 1·2순위가 그 fold에서 고른 쌍. 고침/망침 = 그 행의 SK(M vs V11). "
        f"쌍 안 정확도 = 재분배 행 중 정답이 쌍 안인 행. 'v4 단독 약함' = 전체 OOF S에서 v4 단독 쌍 안 정확도 < V11 (s2_ref.log 두 열) {el()}")
    log("| 쌍 | 골린 fold 수 | 재분배 행 | SK 고침 / 망침 / 고침 − 망침 | 섞은 쌍 안 정확도 (fold별 T) | V11 쌍 안 정확도 | 행(정답 쌍 안) | "
        "전체 OOF S: V11 / v4 단독 | 표시 |")
    log("|---|---|---|---|---|---|---|---|---|")
    PT = []
    for p in union:
        a, bb = p
        nf = sum(any(q == p for q, _ in ls) for ls in NL["B"])
        rows = (which == list(p)).all(1) & cover
        inp = rows & np.isin(y, [a, bb])
        ya = y == a
        z = (v4[:, a] - v4[:, bb]).astype(np.float64)
        Trow = np.ones(N)
        for k in range(5):
            Tk = dict(NL["B"][k]).get(p)
            if Tk is not None:
                Trow[fold == k] = Tk
        dm = 0.5 * dG(a, bb) + 0.5 * z / Trow
        accM = float(((dm[inp] > 0) == ya[inp]).mean()) if inp.any() else float("nan")
        accG = float(((dG(a, bb)[inp] > 0) == ya[inp]).mean()) if inp.any() else float("nan")
        fix = int((rows & (skM == y) & ~okV).sum())
        brk = int((rows & okV & (skM != y)).sum())
        st = sel.stats(a, bb, full)
        weak = st["nS"] > 0 and st["acc4"] < st["accG"]
        PT.append(dict(pair=pname(p), nfold=nf, rows=int(rows.sum()), fix=fix, brk=brk, accM=accM, accG=accG, n_in=int(inp.sum()),
                       full_accG=st.get("accG"), full_acc4=st.get("acc4"), weak=bool(weak)))
        log(f"| {pname(p)} | {nf} | {int(rows.sum())} | {fix} / {brk} / {fix - brk:+d} | {accM:.4f} | {accG:.4f} | {int(inp.sum())} | "
            f"{st.get('accG', float('nan')):.4f} / {st.get('acc4', float('nan')):.4f} | {'v4 단독 약함' if weak else ''} |")
    chM = skM != skV
    rip = chM & ~cover
    rip_fix, rip_brk = int((rip & (skM == y)).sum()), int((rip & okV).sum())
    log(f"  재분배 행 합 {int(cover.sum())} | 재분배 행 안에서 SK 바뀜 {int((chM & cover).sum())}, 고침 {int((chM & cover & (skM == y)).sum())} / "
        f"망침 {int((chM & cover & okV).sum())}")
    log(f"  Sinkhorn 파급 (재분배 행 밖에서 SK 예측이 바뀐 지문): {int(rip.sum())}개, 고침 {rip_fix} / 망침 {rip_brk}")
    weak_fb = [(r["fix"], r["brk"]) for r in PT if r["weak"]]
    log(f"  'v4 단독 약함' 쌍 합: 고침 {sum(f for f, _ in weak_fb)} / 망침 {sum(b_ for _, b_ in weak_fb)} | 그 밖 쌍 합: "
        f"고침 {sum(r['fix'] for r in PT if not r['weak'])} / 망침 {sum(r['brk'] for r in PT if not r['weak'])}")

    # 8쌍 표 V11 → C4 → M
    def pair_stats(p, lp, a, bb):  # pair_v10_v11.py와 같음
        ia, ib = L2I[a], L2I[bb]
        ab_, ba_ = int(((y == ia) & (p == ib)).sum()), int(((y == ib) & (p == ia)).sum())
        ra, rb = (p[y == ia] == ia).mean(), (p[y == ib] == ib).mean()
        m = np.isin(y, [ia, ib])
        auc = roc_auc_score(y[m] == ia, lp[m, ia] - lp[m, ib])
        return ab_ + ba_, ab_, ba_, ra, rb, auc

    ORD = ["V11", "C4", "M"]
    LPK = {"gate": GT, "sk": SKL}
    MUT8 = {}
    for kind, lab in (("gate", "게이트 뒤(재분배 뒤)"), ("sk", "SK (게이트 뒤 + Sinkhorn)")):
        log(f"\n== 7. 8쌍 표, {lab}: V11 → C4 → M {el()}")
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

    # 목표 밖 recall
    sel_labels = sorted({i for p in union for i in p})
    others = [k for k in range(K) if k not in sel_labels]
    rec = lambda p: np.array([(p[y == k] == k).mean() for k in range(K)])
    rV, rM = rec(skV), rec(skM)
    rec_d = float(rM[others].mean() - rV[others].mean())
    log(f"\n== 8. 목표 밖 recall: M에 골린 쌍(fold 5개 중 하나라도)의 라벨 {len(sel_labels)}개를 뺀 {len(others)}개 라벨 SK recall 평균 "
        f"V11 {rV[others].mean():.4f}, M {rM[others].mean():.4f}, Δ {rec_d:+.4f} ({rec_d:+.6f})")
    log("  뺀 라벨: " + ", ".join(LABELS[k] for k in sel_labels))
    log("  라벨별 SK recall V11 → M: " + ", ".join(f"{LABELS[k]} {rV[k]:.3f}→{rM[k]:.3f}" for k in range(K)))

    # ------------------------------------------------------------ P0 기각 규칙과 판정 입력
    c1 = NUM[("M", "V11", "SK")]
    c4 = NUM[("M", "C4", "SK")]
    fixM, brkM = FB["M"]
    p01 = c1["v"] <= 0.0026 + 1e-12
    p02 = c4["v"] <= 0
    p03 = fixM <= brkM
    p0_pass = not (p01 or p02 or p03)
    c1_ok = c1["v"] >= 0.004 - 1e-12 and c1["p"] >= 0.90 and c1["npos"] >= 4
    log(f"\n== 판정 입력 (design 5.2절 P0, 6장 C1·C4, 실행 전 고정. 판정은 S2) {el()}")
    log(f"  P0-1 Δ_SK(M − V11) {c1['v']:+.4f} ({c1['v']:+.6f}) ≤ +0.0026 -> {tf(p01)}")
    log(f"  P0-2 Δ_SK(M − C4) {c4['v']:+.4f} ({c4['v']:+.6f}) ≤ 0 -> {tf(p02)}")
    log(f"  P0-3 M 고침 {fixM} ≤ 망침 {brkM} -> {tf(p03)}")
    log(f"  C1 Δ_SK(M − V11) {c1['v']:+.4f} ({c1['v']:+.6f}) (기준 ≥ +0.004) -> {tf(c1['v'] >= 0.004 - 1e-12)} | "
        f"P(Δ>0) {c1['p']:.3f} (기준 ≥ 0.90) -> {tf(c1['p'] >= 0.90)} | Δ>0 fold {c1['npos']}/5 (기준 ≥ 4) -> {tf(c1['npos'] >= 4)} "
        f"| 95% 구간 [{c1['lo']:+.4f}, {c1['hi']:+.4f}] | fold별 " + " / ".join(f"{x:+.4f}" for x in c1["fd"]) + f" | C1 -> {tf(c1_ok)}")
    log(f"  C4 Δ_SK(M − C4) {c4['v']:+.4f} ({c4['v']:+.6f}) (기준 > 0) -> {tf(c4['v'] > 0)} | P(Δ>0) {c4['p']:.3f}, Δ>0 fold {c4['npos']}/5 "
        f"| 95% 구간 [{c4['lo']:+.4f}, {c4['hi']:+.4f}] | fold별 " + " / ".join(f"{x:+.4f}" for x in c4["fd"]))
    q = NUM[("C4", "V11", "SK")]
    log(f"  (참고) Δ_SK(C4 − V11) {qline(q)} | C4 고침 {FB['C4'][0]} / 망침 {FB['C4'][1]}")
    log(f"  (기각 규칙) Δ_SK(M − V11) ≤ 0 -> {tf(c1['v'] <= 0)} | P(Δ>0) < 0.70 -> {tf(c1['p'] < 0.70)} | (C2 Δ̄ < −0.0020은 sim_h19.log)")
    log(f"  (부 지표) 게이트 뒤 BA V11 {ba(R['V11']['M2']):.4f}, M {ba(R['M']['M2']):.4f}, C4 {ba(R['C4']['M2']):.4f} | 목표 밖 recall Δ(M − V11) "
        f"{rec_d:+.4f} | 8쌍 상호 오답 SK V11 → C4 → M " + " → ".join(str(MUT8['sk']['tot'][x]) for x in ORD))
    log(f"  재현 점검: R1 {tf(r1)}, R2 {tf(r2)}, R4 {tf(r4)}, R5 {tf(r5)}, R6 {tf(r6)} (모두 맞음), R3은 sim_h19.log")

    sl = lambda ls: [[int(p[0]), int(p[1]), float(T)] for p, T in ls]
    js = dict(P0=dict(pass_=bool(p0_pass), P0_1=bool(p01), P0_2=bool(p02), P0_3=bool(p03), fix=fixM, brk=brkM),
              C1=dict(v=c1["v"], p=c1["p"], npos=c1["npos"], lo=c1["lo"], hi=c1["hi"], fd=c1["fd"], ok=bool(c1_ok)),
              C4=dict(v=c4["v"], p=c4["p"], npos=c4["npos"], lo=c4["lo"], hi=c4["hi"], fd=c4["fd"], ok=bool(c4["v"] > 0)),
              diff={f"{bn}-{an}": dict(v=NUM[(bn, an, 'SK')]["v"], p=NUM[(bn, an, 'SK')]["p"], npos=NUM[(bn, an, 'SK')]["npos"],
                                       lo=NUM[(bn, an, 'SK')]["lo"], hi=NUM[(bn, an, 'SK')]["hi"]) for bn, an in COMPS},
              fixbrk={a: list(v) for a, v in FB.items()}, ripple=dict(n=int(rip.sum()), fix=rip_fix, brk=rip_brk),
              pair_table=PT, recall_out=dict(v=rec_d, labels_out=[LABELS[k] for k in sel_labels]), mut8=MUT8,
              R=dict(R1=bool(r1), R2=bool(r2), R4=bool(r4), R5=bool(r5), R6=bool(r6)),
              SK={a: ba(R[a]["SK"]) for a in ARMS}, M2={a: ba(R[a]["M2"]) for a in ARMS},
              lists=dict(nested={r: [sl(x) for x in NL[r]] for r in NL}, full={r: sl(FL[r]) for r in FL}))
    js["P0"]["pass"] = js["P0"].pop("pass_")
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(js, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"  판정 숫자 저장: {JSON_OUT}")
    log(f"\nP0 {'통과' if p0_pass else '거짓'} (P0-1 {tf(p01)}, P0-2 {tf(p02)}, P0-3 {tf(p03)}; 하나라도 참이면 거짓)")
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
