"""실험 12-H6 OOF 평가 (design.md 4.1·4.2·4.3절, 6장 C1·C2·C5, 7장). CPU만, 재학습 없음.

군 (블렌드 ng / 4B / 추가 / deb):
  V11 0.2 / 0.6 / —   / 0.2  (기준)
  H6  0.2 / 0.4 / 0.2 / 0.2  추가 = Qwen3-8B-Base LoRA (out/v12/H6/stage2/ntl_lora_v12h6_8b_oof.npz `oof`)  판정군
  D4B 0.2 / 0.4 / 0.2 / 0.2  추가 = v4 4B LoRA (analysis_v4/oof_v4.npz `lora_oof`, 같은 표본 데이터의 4B)  대조군
분기 로짓: ng·4B = analysis_v10/oof_v10.npz, deb = out/v11/H4/ntl_deb_v11h4_oof.npz.
analysis_v12/H1_blend_w/h1lib.py의 Blend(ng, 4B, deb)를 import해 V11 객체를 만들고(고치지 않음), 군의 블렌드 log 확률은
  V11.blend(ng 0.2 / 4B 0.4 / deb 0.2) + 0.2 · lsm(z_add / T_add)  (T_add = 추가 분기 자기 온도, best_t)
로 만들어 V11.gate(), sinkhorn_balance()에 넣습니다. 게이트의 회사별 특화 LR은 세 군 모두 V11의 것(ng, 4B, deb)입니다.
지표: M0 추가 분기 단독, M1 블렌드, M2 게이트 뒤, SK 게이트 뒤 + Sinkhorn(rho 0.35, OOF 2,699행 전체, 주 지표).
bootstrap: 프롬프트 150개 단위 1,000회, rng seed 0 (h4_eval.py·h5_eval.py BOOT와 같은 표본).
8쌍 지표: analysis_v12/pair_table/pair_v10_v11.py의 PAIRS·pair_stats를 옮겨 씀(import하면 실행되므로). 경로 두 개(게이트 뒤, SK).
C3·C4(G2 test 경로)는 sim_h6.py가 냅니다.

사용: .venv/bin/python -I -W ignore analysis_v12/H6_qwen8b_lora/h6_eval.py [--h6 <npz>] [--h4-log <log>]
      --selftest: H6의 8B 자리에 v9 4B 로짓(analysis_v10/oof_v10.npz lora_logits)을 넣은 가짜 입력 (설계 4.3절 R1~R5)
"""
import argparse
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "H1_blend_w"))
from h1lib import DEB_PATHS, LABELS, ROOT, W_BASE, Blend, bas, best_t, fmt, load_base, load_deb, lsm, sinkhorn_balance  # noqa: E402

DONE, FAIL = "### H6 평가 끝", "### H6 평가 실패"
T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--h6", default=str(ROOT / "out/v12/H6/stage2/ntl_lora_v12h6_8b_oof.npz"))
ap.add_argument("--h4-log", default=str(ROOT / "analysis_v12/H4_lora_seed_avg/logs/h4_eval.log"))
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
TOL = 0.0005
K = len(LABELS)
L2I = {l: i for i, l in enumerate(LABELS)}
PAIRS = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
         ("claude-fable-5", "glm-5.3"), ("gpt-5.6-luna", "gpt-5.6-sol"), ("gemini-3.6-flash", "gemini-3.7-flash"),
         ("gpt-5.6-sol", "gpt-5.6-terra"), ("gpt-5.5", "kimi-k3")]  # pair_v10_v11.py
MAIN4 = PAIRS[:4]
V11_REF = dict(LORA=0.6072, M1=0.6342, M2=0.6420, SK=0.6446)  # 설계 4.3절 R1
D4B_REF = 0.5631  # R4
W_REST = dict(lora=0.4, deb=0.2, ng=0.2)  # 추가 분기 0.2를 뺀 나머지 (설계 3.4절)
W_ADD = 0.2
W8_GRID = [0.0, 0.1, 0.2, 0.3, 0.4]  # 참고 H6-nested


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def n_l_from_h4(path):
    """설계 4.2절: N_L = max(|SK(S43) − SK(BASE)|, |SK(S44) − SK(BASE)|). SK 줄이 없으면 게이트 뒤 BA. 로그가 없으면 0.004."""
    p = Path(path)
    if not p.exists():
        return 0.004, f"기본값 0.004 ({p} 없음)"
    txt = p.read_text(encoding="utf-8", errors="replace")
    if "selftest" in p.name:
        return 0.004, f"기본값 0.004 ({p.name}은 selftest 로그)"
    sec = txt.split("== 1. 군별 OOF BA")[1].split("\n== ")[0] if "== 1. 군별 OOF BA" in txt else ""
    vals = {}
    for arm in ("BASE", "S43", "S44"):
        blk = re.search(rf"\[{arm}\] 온도[^\n]*\n((?:    [^\n]*\n)+)", sec)
        if not blk:
            continue
        sk = re.search(r"게이트 \+ Sinkhorn\(rho 0\.35\) ([\d.]+)", blk.group(1))
        m2 = re.search(r"게이트 뒤 ([\d.]+)", blk.group(1))
        vals[arm] = (float(sk.group(1)) if sk else None, float(m2.group(1)) if m2 else None)
    if not all(a in vals for a in ("BASE", "S43", "S44")):
        return 0.004, f"기본값 0.004 ({p}에서 BASE·S43·S44 줄을 못 찾음)"
    j = 0 if all(vals[a][0] is not None for a in vals) else 1
    nl = max(abs(vals["S43"][j] - vals["BASE"][j]), abs(vals["S44"][j] - vals["BASE"][j]))
    return nl, (f"H4 ({p.relative_to(ROOT)}, {'SK' if j == 0 else '게이트 뒤'}: BASE {vals['BASE'][j]:.4f}, "
                f"S43 {vals['S43'][j]:.4f}, S44 {vals['S44'][j]:.4f})")


def main():
    D = load_base()
    y, fold, pid, folds = D["y"], D["fold"], D["pid"], D["folds"]
    N = len(y)
    deb = load_deb(DEB_PATHS["H4"], D)
    v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    assert (v4["y"] == y).all() and (v4["fold"] == fold).all()
    ADD = {"D4B": v4["lora_oof"].astype(np.float32)}
    log(f"== 0. 입력 {el()}")
    log(f"  n-gram·4B(v9): analysis_v10/oof_v10.npz | DeBERTa: {DEB_PATHS['H4']} | 지문 {N}개, 프롬프트 {len(np.unique(pid))}개")
    log(f"  D4B 추가 분기: analysis_v4/oof_v4.npz lora_oof (v4 4B, 라벨당 2,500개 표본 Stage 1) 모양 {ADD['D4B'].shape}")
    if args.selftest:
        ADD["H6"] = D["lora"].copy()
        log("  selftest: H6의 8B 자리 = analysis_v10/oof_v10.npz lora_logits 사본 (v9 4B, 가짜 입력)")
    else:
        z = np.load(args.h6)
        assert sorted(z.files) == sorted(["oof", "test", "y", "fold", "ids", "test_ids"]), z.files
        same = dict(ids=bool((z["ids"] == D["ids"].astype(str)).all()), y=bool((z["y"] == y).all()), fold=bool((z["fold"] == fold).all()))
        log(f"  H6 8B: {args.h6} | 키 {sorted(z.files)}, 모양 {z['oof'].shape} {z['oof'].dtype} | T8 ids·y·fold가 oof_v10·oof_v4와 같음 {same} "
            f"| 수정 시각 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(Path(args.h6).stat().st_mtime))}")
        assert all(same.values()), "T8: 8B OOF의 ids·y·fold가 기준과 다릅니다."
        ADD["H6"] = z["oof"]
    for a, v in ADD.items():
        assert v.shape == (N, K) and np.isfinite(v).all(), a

    b = Blend(D["ng"], D["lora"], deb, y, folds)  # V11 (h1lib, 기본 lsm)
    T_ADD = {a: best_t(v, y) for a, v in ADD.items()}
    L_ADD = {a: lsm(v, T_ADD[a]) for a, v in ADD.items()}
    BL = {"V11": b.blend(W_BASE)}
    for a in ("H6", "D4B"):
        BL[a] = b.blend(W_REST) + W_ADD * L_ADD[a]
    ARMS = ["V11", "H6", "D4B"]
    GT = {a: b.gate(BL[a]) for a in ARMS}
    SKL = {a: sinkhorn_balance(GT[a]) for a in ARMS}
    R = {a: dict(M1=BL[a].argmax(1), M2=GT[a].argmax(1), SK=SKL[a].argmax(1)) for a in ARMS}
    R["V11"]["M0"] = D["lora"].argmax(1)  # V11은 추가 분기가 없으므로 M0 자리에 4B 단독을 둠
    for a in ("H6", "D4B"):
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

    METRICS = [("M0", "M0 추가 분기 단독"), ("M1", "M1 블렌드"), ("M2", "M2 게이트 뒤"), ("SK", "SK 게이트 뒤 + Sinkhorn (주)")]
    log(f"\n== 1. 군별 OOF BA (n = {N}, 회사 게이트(특화 LR = V11의 ng·4B·deb), Sinkhorn rho 0.35, 95% 구간은 프롬프트 bootstrap) {el()}")
    log(f"  온도 (V11 분기) {b.T} | 추가 분기 온도: 8B(H6) {T_ADD['H6']}, v4 4B(D4B) {T_ADD['D4B']}")
    for a in ARMS:
        log(f"  [{a}] 블렌드 " + (fmt(W_BASE) if a == "V11" else f"ng 0.2 / 4B 0.4 / {'8B' if a == 'H6' else 'v4 4B'} 0.2 / deb 0.2"))
        for key, lab in METRICS:
            lab2 = "M0 4B(v9) 단독 (참고)" if (a == "V11" and key == "M0") else lab
            log(f"    {lab2:26s} {ci(R[a][key])} | fold별 " + " / ".join(f"{x:.4f}" for x in per_fold(R[a][key])))

    # ------------------------------------------------------------ 재현 점검
    log(f"\n== 2. 재현 점검 (설계 4.3절, 하나라도 어긋나면 멈추고 S2에 알림) {el()}")
    r1 = True
    for key, ref in V11_REF.items():
        v = ba(D["lora"].argmax(1)) if key == "LORA" else ba(R["V11"][key])
        okk = abs(v - ref) <= TOL
        r1 &= okk
        log(f"  R1 V11 {key}: {v:.4f} (기대 {ref} ± {TOL}) {'맞음' if okk else '틀림'}")
    bl0 = b.blend(dict(lora=0.6, deb=0.2, ng=0.2)) + 0.0 * L_ADD["H6"]
    g0 = b.gate(bl0)
    d_m2 = int((g0.argmax(1) != R["V11"]["M2"]).sum())
    d_sk = int((sinkhorn_balance(g0).argmax(1) != R["V11"]["SK"]).sum())
    r2 = d_m2 == 0 and d_sk == 0
    log(f"  R2 H6 경로에서 추가 분기 몫 0 (0.2 / 0.6 / 0 / 0.2): V11과 argmax가 다른 지문 M2 {d_m2}개, SK {d_sk}개 (기대 0) "
        f"{'맞음' if r2 else '틀림'}")
    v4ba = ba(ADD["D4B"].argmax(1))
    r4 = abs(v4ba - D4B_REF) <= TOL
    log(f"  R4 D4B 추가 분기 단독 OOF BA {v4ba:.4f} (기대 {D4B_REF} ± {TOL}) {'맞음' if r4 else '틀림'}")
    log("  R3(test 경로 V11 = out/v12/H3/sim_runs.csv BASE)는 sim_h6.py, R5(8쌍)는 아래 5장")

    log(f"\n== 3. 요약 표 (OOF BA. V11의 M0 칸은 4B(v9) 단독) {el()}")
    log(f"  {'군':4s} " + " ".join(f"{k:>7s}" for k, _ in METRICS))
    for a in ARMS:
        log(f"  {a:4s} " + " ".join(f"{ba(R[a][k]):7.4f}" for k, _ in METRICS))

    log("\n== 4. 차이: 점 추정 [95% 구간] P(Δ>0) | fold별 Δ | Δ>0 fold 수 (프롬프트 150개 paired bootstrap 1,000회, seed 0)")
    COMPS = [("H6", "V11"), ("D4B", "V11"), ("H6", "D4B")]
    NUM = {}
    for bn, an in COMPS:
        log(f"  [{bn} − {an}]")
        for key, lab in METRICS[1:] + ([METRICS[0]] if (bn, an) == ("H6", "D4B") else []):
            q = NUM[(bn, an, key)] = paired(R[bn][key], R[an][key])
            log(f"    {lab:26s}: {qline(q)}")

    # ------------------------------------------------------------ 4b. 8B 단독 vs 4B
    log(f"\n== 4b. 추가 분기 단독 vs 4B (단독 OOF BA, 같은 행 paired bootstrap) {el()}")
    p8, p4, p9 = ADD["H6"].argmax(1), ADD["D4B"].argmax(1), D["lora"].argmax(1)
    log(f"  8B 단독 {ci(p8)} | fold별 " + " / ".join(f"{x:.4f}" for x in per_fold(p8)))
    log(f"  v4 4B 단독 {ci(p4)} | v9 4B 단독 {ci(p9)}")
    log(f"  8B − v4 4B(같은 표본 Stage 1): {qline(paired(p8, p4))}")
    log(f"  8B − v9 4B(풀 전체 Stage 1): {qline(paired(p8, p9))}")

    # ------------------------------------------------------------ 4c. 오차 겹침
    log(f"\n== 4c. 오차 겹침 {el()}")
    L9 = b.L["lora"]
    for n1, x1, n2, x2 in (("8B", p8, "v9 4B", p9), ("v4 4B", p4, "v9 4B", p9), ("8B", p8, "v4 4B", p4)):
        log(f"  단독 1순위 불일치 {n1} vs {n2}: {(x1 != x2).mean():.4f} ({int((x1 != x2).sum())}개)")
    ii = np.arange(N)
    for n1, La, n2, Lb in (("8B", L_ADD["H6"], "v9 4B", L9), ("v4 4B", L_ADD["D4B"], "v9 4B", L9), ("8B", L_ADD["H6"], "v4 4B", L_ADD["D4B"])):
        log(f"  정답 클래스 log 확률(온도 뒤) Spearman {n1} vs {n2}: {spearmanr(La[ii, y], Lb[ii, y]).correlation:.4f}")
    wrong_v11 = R["V11"]["SK"] != y
    log(f"  V11 SK 오답 {int(wrong_v11.sum())}개 중 추가 분기 단독 정답: 8B {int((wrong_v11 & (p8 == y)).sum())}개, "
        f"v4 4B {int((wrong_v11 & (p4 == y)).sum())}개")
    for a in ("H6", "D4B"):
        A, B = R["V11"]["SK"], R[a]["SK"]
        log(f"  SK 최종 예측 {a} vs V11: 다른 지문 {int((A != B).sum())}개 | 고침 {int(((A != y) & (B == y)).sum())}개, "
            f"망침 {int(((A == y) & (B != y)).sum())}개")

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
    for kind, lab in (("gate", "게이트 뒤"), ("sk", "SK (게이트 뒤 + Sinkhorn)")):
        log(f"\n== 5. 8쌍 표, {lab}: V11 → D4B → H6 {el()}")
        log("| 쌍 | 상호 오답 | A→B / B→A | recall A | recall B | 쌍 AUC |")
        log("|---|---|---|---|---|---|")
        for a, bb in PAIRS:
            s = {arm: pair_stats(LPK[kind][arm].argmax(1), LPK[kind][arm], a, bb) for arm in ARMS}
            PS[(kind, a, bb)] = s
            v, c, h = s["V11"], s["D4B"], s["H6"]
            log(f"| {a} · {bb} | {v[0]} → {c[0]} → {h[0]} ({h[0] - v[0]:+d}) | {v[1]}/{v[2]} → {c[1]}/{c[2]} → {h[1]}/{h[2]} | "
                f"{v[3]:.3f} → {c[3]:.3f} → {h[3]:.3f} | {v[4]:.3f} → {c[4]:.3f} → {h[4]:.3f} | {v[5]:.3f} → {c[5]:.3f} → {h[5]:.3f} ({h[5] - v[5]:+.3f}) |")
        tot = {arm: sum(PS[(kind, a, bb)][arm][0] for a, bb in PAIRS) for arm in ARMS}
        wrong = {arm: int((LPK[kind][arm].argmax(1) != y).sum()) for arm in ARMS}
        log(f"쌍 8개 상호 오답 합 {tot['V11']} → {tot['D4B']} → {tot['H6']} | 전체 오답 {wrong['V11']} → {wrong['D4B']} → {wrong['H6']}")
        PS[(kind, "tot")], PS[(kind, "wrong")] = tot, wrong

    log("\n== 6. 재현 점검 R5 (V11 8쌍 게이트 뒤 = analysis_v12/pair_table/logs/pair_v10_v11.log 'v11 게이트 뒤'. 어긋나면 기록만)")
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
    mt = re.search(r"쌍 8개 상호 오답 합 \d+ → (\d+) \| 전체 오답 \d+ → (\d+)", sec)
    r5 = good and bool(mt) and (int(mt.group(1)), int(mt.group(2))) == (PS[("gate", "tot")]["V11"], PS[("gate", "wrong")]["V11"]) == (418, 966)
    log(f"  8쌍 줄 {'같음' if good else '다름'} | 합 {PS[('gate', 'tot')]['V11']} (로그 {mt.group(1) if mt else None}, 기대 418), "
        f"전체 오답 {PS[('gate', 'wrong')]['V11']} (로그 {mt.group(2) if mt else None}, 기대 966) -> R5 {'맞음' if r5 else '틀림'}")

    # ------------------------------------------------------------ 7. 참고 H6-nested
    log(f"\n== 7. 참고 (판정 안 함): H6-nested. fold k를 뺀 4개 fold에서 SK가 가장 높은 w8 ∈ {W8_GRID} (4B = 0.6 − w8) {el()}")
    SKP = {w: sinkhorn_balance(b.gate(b.blend(dict(lora=0.6 - w, deb=0.2, ng=0.2)) + w * L_ADD["H6"])).argmax(1) for w in W8_GRID}
    nest, picks = np.zeros(N, dtype=int), []
    for a_, b_ in folds:
        w = W8_GRID[int(np.argmax([ba(SKP[w], a_) for w in W8_GRID]))]
        picks.append(w)
        nest[b_] = SKP[w][b_]
    log("  w8별 SK (OOF 전체): " + ", ".join(f"{w:.1f} {ba(SKP[w]):.4f}" for w in W8_GRID))
    log(f"  fold별 고른 w8 {picks} | nested SK {ba(nest):.4f} | nested − V11 SK {qline(paired(nest, R['V11']['SK']))}")

    # ------------------------------------------------------------ 판정 입력
    n_l, n_l_src = n_l_from_h4(args.h4_log)
    thr = max(0.0030, n_l)
    c1 = NUM[("H6", "V11", "SK")]
    c2 = NUM[("H6", "D4B", "SK")]
    red = {(a, bb): PS[("sk", a, bb)]["H6"][0] < PS[("sk", a, bb)]["V11"][0] for a, bb in MAIN4}
    n5 = sum(red.values())
    c1_ok = c1["v"] >= thr - 1e-12 and c1["p"] >= 0.90 and c1["npos"] >= 4
    log(f"\n== 판정 입력 (design 6장, 실행 전 고정. 판정은 S2){' — selftest(8B = v9 4B 가짜 입력)' if args.selftest else ''} {el()}")
    log(f"  N_L = {n_l:.4f} ({n_l:.6f}), 출처: {n_l_src} | C1 기준 Δ ≥ max(+0.0030, N_L) = {thr:+.4f}")
    log(f"  C1 Δ_SK(H6 − V11) {c1['v']:+.4f} ({c1['v']:+.6f}) (기준 ≥ {thr:+.4f}) -> {tf(c1['v'] >= thr - 1e-12)} | "
        f"P(Δ>0) {c1['p']:.3f} (기준 ≥ 0.90) -> {tf(c1['p'] >= 0.90)} | Δ>0 fold {c1['npos']}/5 (기준 ≥ 4) -> {tf(c1['npos'] >= 4)} "
        f"| 95% 구간 [{c1['lo']:+.4f}, {c1['hi']:+.4f}] | fold별 " + " / ".join(f"{x:+.4f}" for x in c1["fd"]) + f" | C1 -> {tf(c1_ok)}")
    log(f"  C2 Δ_SK(H6 − D4B) {c2['v']:+.4f} ({c2['v']:+.6f}) (기준 > 0) -> {tf(c2['v'] > 0)} | P(Δ>0) {c2['p']:.3f}, Δ>0 fold {c2['npos']}/5 "
        f"| 95% 구간 [{c2['lo']:+.4f}, {c2['hi']:+.4f}]")
    log("  C3·C4: sim_h6.log '판정 입력' 줄")
    log(f"  C5 주 목표 쌍 4개 SK 경로 상호 오답 V11 → H6: "
        + ", ".join(f"{a}·{bb} {PS[('sk', a, bb)]['V11'][0]} → {PS[('sk', a, bb)]['H6'][0]}" for a, bb in MAIN4)
        + f" | 줄어든 쌍 {n5}/4 (기준 ≥ 2) -> {tf(n5 >= 2)}")
    log(f"  (기각 규칙) Δ_SK(H6 − V11) ≤ 0 -> {tf(c1['v'] <= 0)} | P(Δ>0) < 0.70 -> {tf(c1['p'] < 0.70)} | "
        f"Δ_SK(H6 − D4B) ≤ 0 -> {tf(c2['v'] <= 0)} | (C3의 Δ̄ < −0.0020은 sim_h6.log)")
    q = NUM[("D4B", "V11", "SK")]
    log(f"  (S1 보고용) D4B: 추가 분기 단독 {ba(p4):.4f}, M1 {ba(R['D4B']['M1']):.4f}, M2 {ba(R['D4B']['M2']):.4f}, SK {ba(R['D4B']['SK']):.4f} | "
        f"Δ_SK(D4B − V11) {qline(q)}")
    log(f"  재현 점검: R1 {'맞음' if r1 else '틀림'}, R2 {'맞음' if r2 else '틀림'}, R4 {'맞음' if r4 else '틀림'}, "
        f"R5 {'맞음' if r5 else '틀림'} (R5는 기록만), R3은 sim_h6.log")
    if args.selftest:
        same_t = T_ADD["H6"] == b.T["lora"]
        d_sk0 = int((R["H6"]["SK"] != R["V11"]["SK"]).sum())
        log("  selftest: 8B 자리에 v9 4B를 넣었으므로 H6 블렌드 = 4B 0.4 + 같은 4B 0.2 = V11 블렌드(온도가 같을 때). "
            f"온도 같음 {same_t} (8B 자리 {T_ADD['H6']}, v9 4B {b.T['lora']}) | SK argmax가 V11과 다른 지문 {d_sk0}개 "
            f"(온도가 같으면 부동소수 차이로만 생김) | H6 − V11 SK {ba(R['H6']['SK']) - ba(R['V11']['SK']):+.4f}")
    if not (r1 and r2 and r4):
        log(f"{FAIL}: 재현 점검 R1·R2·R4 어긋남")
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
