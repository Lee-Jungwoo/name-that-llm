"""실험 14-H12 OOF 평가 (design.md 6장, 6.1 R1·R2·R4·R5, 7장 C1·C2·C5·C6, 중간 멈춤). CPU만, 재학습 없음.
(analysis_v14/H3_kimi_pool/h3k_eval.py를 복사해 바꿨습니다. 그때는 n-gram을 바꿨고, 이번에는 LoRA 로짓만 군별로 바꿉니다.)

군 (LoRA OOF만 다름. n-gram = analysis_v10/oof_v10.npz ng_logits, DeBERTa = H4 out/v11/H4/ntl_deb_v11h4_oof.npz, 모든 군 같음):
  V11 = analysis_v10/oof_v10.npz lora_logits (v9 LoRA, 커널 재계산본), C0 · H12 · H12r = out/v14/H12/<군>/ntl_lora_<tag>_oof.npz,
  (참고) S43 · S44 = out/v12/H4/s43·s44 OOF (v12-H4, 알려진 Stage 2 잡음). 모두 읽기만.
블렌드·게이트·Sinkhorn은 analysis_v12/H1_blend_w/h1lib.py를 import해서 씁니다(고치지 않음). 군마다 Blend(lora = 그 군)를 새로 만들어
T_lora와 회사별 특화 LR을 다시 계산합니다(v11 노트북과 같음).
  M0 LoRA 단독(argmax), M1 블렌드(lora 0.6 / deb 0.2 / ng 0.2), M2 게이트 뒤, SK 게이트 뒤 + Sinkhorn(rho 0.35, n_iter 10, damping 0.5, 주 지표).
bootstrap: h4_eval.py BOOT와 같은 표본(프롬프트 150개 단위 1,000회, rng seed 0). 매 회 같은 프롬프트 표본으로 모든 군을 잽니다.
쌍 지표: analysis_v12/pair_table/pair_v10_v11.py의 pair_stats를 옮겨 씀(쌍 AUC = 두 라벨 정답 행에서 log p(A) − log p(B)로 줄 세운 AUC).
C3·C4(G2 test 경로)는 sim_h12.py가 냅니다.

사용: .venv/bin/python -I -W ignore analysis_v14/H12_lora_s1b_clean/h12_eval.py [--selftest | --interim] [--quick]
      --selftest: C0 = H12 = H12r = V11 로짓 사본 (R5: 모든 Δ가 정확히 0), 저장 out/v14/H12/h12_eval_selftest.json
      --interim : 중간 평가 (VM 1 뒤, design 7장 중간 멈춤): V11 · H12 (+ 참고 S43·S44)만, 저장 out/v14/H12/h12_eval_interim.json
      --quick   : bootstrap 100회 (점검용)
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
sys.path.insert(0, str(HERE.parents[1] / "analysis_v12" / "H1_blend_w"))
sys.path.insert(0, str(HERE.parents[1] / "analysis_v12" / "H4_lora_seed_avg"))
from h1lib import DEB_PATHS, LABELS, ROOT, W_BASE, Blend, bas, fmt, load_base, load_deb, sinkhorn_balance  # noqa: E402
from h4lib import load_seed_oof, seed_path  # noqa: E402  (v12-H4, import만: OOF 읽기 + T6 점검)

DONE, FAIL = "### H12 평가 끝", "### H12 평가 실패"
T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--interim", action="store_true")
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
assert not (args.selftest and args.interim)
OUT = ROOT / "out/v14/H12"
SUFFIX = "_selftest" if args.selftest else "_interim" if args.interim else ""
NBOOT = 100 if args.quick else 1000
TOL = 0.0005
K = len(LABELS)
L2I = {l: i for i, l in enumerate(LABELS)}
LORA_PATHS = {"C0": OUT / "C0/ntl_lora_v14h12c0_oof.npz", "H12": OUT / "H12/ntl_lora_v14h12_oof.npz", "H12r": OUT / "H12r/ntl_lora_v14h12r_oof.npz"}
ARMS = ["V11", "H12", "S43", "S44"] if args.interim else ["V11", "C0", "H12", "H12r", "S43", "S44"]
V11_REF = dict(M1=0.6342, M2=0.6420, SK=0.6446)  # R1
R2_REF = dict(S43=-0.0015, S44=-0.0044)          # R2 (analysis_v12/H4_lora_seed_avg/logs/h4_eval.log, 게이트 + Sinkhorn Δ)
R2_TOL = 0.0002
R4_REF = (418, 966)                               # R4 (v12 pair_table 'v11 게이트 뒤': 8쌍 합, 전체 오답)
THR = 0.0044                                      # 7장 문턱
MIDSTOP = -0.0040                                 # 7장 중간 멈춤
FAB, G37, GLM, FLASH, KIMI = "claude-fable-5", "gemini-3.7-flash", "glm-5.3", "glm-5.3-flash", "kimi-k3"
T_PAIRS = [(G37, "gemini-3.8-flash"), (GLM, FLASH), (FAB, GLM), (FAB, FLASH), ("gpt-5.5", KIMI),
           ("claude-opus-4-8", "claude-sonnet-5"), (FAB, "claude-opus-4-8"), (FAB, "claude-sonnet-5")]  # design 5장 T
V12_PAIRS = [(G37, "gemini-3.8-flash"), (GLM, FLASH), (FAB, FLASH), (FAB, GLM), ("gpt-5.6-luna", "gpt-5.6-sol"),
             ("gemini-3.6-flash", G37), ("gpt-5.6-sol", "gpt-5.6-terra"), ("gpt-5.5", KIMI)]  # pair_v10_v11.py (R4)
UNTOUCHED7 = ["gpt-5.6-luna", "gemini-3.6-flash", "gpt-5.6-terra", "gpt-5.6-sol", "gpt-6-astra", "gemini-3.1-pro-preview", "qwen3.8-max"]
REPORT_LABELS = [G37, FAB, KIMI, GLM, FLASH, "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"]
METRICS = [("M0", "M0 LoRA 단독"), ("M1", "M1 블렌드"), ("M2", "M2 게이트 뒤"), ("SK", "SK 게이트 뒤 + Sinkhorn (주)")]


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def rel(p):
    p = Path(p)
    return p.relative_to(ROOT) if p.is_relative_to(ROOT) else p


def main():
    D = load_base()
    y, pid, folds = D["y"], D["pid"], D["folds"]
    N = len(y)
    deb = load_deb(DEB_PATHS["H4"], D)
    mode = "selftest (C0 = H12 = H12r = V11 로짓 사본)" if args.selftest else "중간 평가 (V11 · H12 + 참고 S43·S44)" if args.interim else "본 평가"
    log(f"== 0. 입력 — {mode} {el()}")
    log(f"  n-gram: analysis_v10/oof_v10.npz ng_logits | DeBERTa: {rel(DEB_PATHS['H4'])} (모든 군 같음)")
    LO = {"V11": D["lora"]}
    log("  V11 LoRA: analysis_v10/oof_v10.npz lora_logits (읽기만)")
    for a in ("S43", "S44"):
        LO[a], info = load_seed_oof(seed_path(int(a[1:])), D)
        log(f"  {a} LoRA (참고): {rel(seed_path(int(a[1:])))} | {info}")
    for a in [x for x in ARMS if x in LORA_PATHS]:
        if args.selftest:
            LO[a] = D["lora"].copy()
            log(f"  {a} LoRA: 가짜 입력 = V11 lora_logits 사본")
            continue
        p = LORA_PATHS[a]
        if not p.exists():
            log(f"{FAIL}: 평가 입력 없음 {rel(p)}")
            sys.exit(2)
        LO[a], info = load_seed_oof(p, D)
        log(f"  {a} LoRA: {rel(p)} | 수정 시각 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(p.stat().st_mtime))} | T6 {info}")
    for a in ARMS:
        assert LO[a].shape == (N, K) and np.isfinite(LO[a]).all(), a

    def fba(yy, pp):
        n = np.bincount(yy, minlength=K).astype(float)
        hit = np.bincount(yy[pp == yy], minlength=K).astype(float)
        m = n > 0
        return float((hit[m] / n[m]).mean())

    # ------------------------------------------------------------ 1. 군별 지표
    R, LP, T = {}, {}, {}
    for a in ARMS:
        b = Blend(D["ng"], LO[a], deb, y, folds)
        G = b.gate(b.blend(W_BASE))
        SKlp = sinkhorn_balance(G)
        LP[(a, "gate")], LP[(a, "sk")] = G, SKlp
        T[a] = b.T
        R[a] = dict(M0=LO[a].argmax(1), M1=b.blend(W_BASE).argmax(1), M2=G.argmax(1), SK=SKlp.argmax(1))
    for a in ARMS:
        for key, _ in METRICS:
            assert abs(fba(y, R[a][key]) - bas(y, R[a][key])) < 1e-12
    ba = lambda pred, idx=slice(None): fba(y[idx], pred[idx])  # noqa: E731
    prompts = np.unique(pid)
    rows_of = {p: np.where(pid == p)[0] for p in prompts}
    rng = np.random.default_rng(0)
    BOOT = [np.concatenate([rows_of[p] for p in rng.choice(prompts, len(prompts))]) for _ in range(1000)][:NBOOT]
    PT = {(a, k): ba(R[a][k]) for a in ARMS for k, _ in METRICS}
    FD = {(a, k): np.array([ba(R[a][k], bb) for _, bb in folds]) for a in ARMS for k, _ in METRICS}
    BB = {(a, k): np.array([ba(R[a][k], i) for i in BOOT]) for a in ARMS for k, _ in METRICS}
    log(f"  bootstrap {len(BOOT)}회 (프롬프트 {len(prompts)}개 단위, seed 0) 끝 {el()}")

    def ci_of(v, d):
        return f"{v:.4f} [{np.percentile(d, 2.5):.4f}, {np.percentile(d, 97.5):.4f}]"

    log(f"\n== 1. 군별 OOF BA (n = {N}, 블렌드 {fmt(W_BASE)}, 회사 게이트, DeBERTa H4, 95% 구간은 프롬프트 bootstrap) {el()}")
    for a in ARMS:
        log(f"  [{a}] 온도 {T[a]}")
        for key, lab in METRICS:
            log(f"    {lab:24s} {ci_of(PT[(a, key)], BB[(a, key)])} | fold별 " + " / ".join(f"{x:.4f}" for x in FD[(a, key)]))
    log(f"\n== 2. 요약 표 (OOF BA) {el()}")
    log("| 군 | " + " | ".join(k for k, _ in METRICS) + " | SK fold별 |")
    log("|---|" + "---:|" * len(METRICS) + "---|")
    for a in ARMS:
        log(f"| {a} | " + " | ".join(f"{PT[(a, k)]:.4f}" for k, _ in METRICS) + " | " + " / ".join(f"{x:.4f}" for x in FD[(a, "SK")]) + " |")

    # ------------------------------------------------------------ 3. Δ
    def diff_stats(bn, an, key):
        dfold = FD[(bn, key)] - FD[(an, key)]
        dboot = BB[(bn, key)] - BB[(an, key)]
        return dict(v=float(PT[(bn, key)] - PT[(an, key)]), lo=float(np.percentile(dboot, 2.5)), hi=float(np.percentile(dboot, 97.5)),
                    p=float(np.mean(dboot > 0)), fd=list(map(float, dfold)), npos=int(sum(x > 0 for x in dfold)))

    def fmt_d(q):
        return (f"{q['v']:+.4f} [{q['lo']:+.4f}, {q['hi']:+.4f}] P(Δ>0) {q['p']:.3f} | fold별 " + " / ".join(f"{x:+.4f}" for x in q["fd"])
                + f" | Δ>0 fold {q['npos']}/5")

    COMPS = ([("H12", "V11"), ("S43", "V11"), ("S44", "V11")] if args.interim else
             [("H12", "C0"), ("H12", "V11"), ("H12r", "C0"), ("C0", "V11"), ("H12r", "V11"), ("H12", "H12r"), ("S43", "V11"), ("S44", "V11")])
    NUM = {}
    log(f"\n== 3. Δ = BA(뒤 군) − BA(앞 군): 점 추정 [95% 구간] P(Δ>0) | fold별 Δ | Δ>0 fold 수 (프롬프트 bootstrap {len(BOOT)}회, seed 0) {el()}")
    for bn, an in COMPS:
        log(f"  [{bn} − {an}]")
        for key, lab in METRICS:
            q = NUM[(bn, an, key)] = diff_stats(bn, an, key)
            log(f"    {lab:24s}: {fmt_d(q)}")

    # ------------------------------------------------------------ 4. 재현 점검 R1, R2
    log(f"\n== 4. 재현 점검 R1 (V11, 허용 ±{TOL}) / R2 (LoRA 자리 = S43·S44: SK Δ, h4_eval.log, 허용 ±{R2_TOL})")
    r1 = True
    for key, ref in V11_REF.items():
        v = PT[("V11", key)]
        okk = abs(v - ref) <= TOL
        r1 &= okk
        log(f"  R1 V11 {key}: {v:.4f} (기대 {ref}) {'맞음' if okk else '틀림'}")
    log(f"  (기록) V11 M0 LoRA 단독 {PT[('V11', 'M0')]:.4f} (h4_eval.log BASE 0.6072)")
    r2 = True
    for a, ref in R2_REF.items():
        v = NUM[(a, "V11", "SK")]["v"]
        okk = abs(v - ref) <= R2_TOL
        r2 &= okk
        log(f"  R2 SK Δ({a} − V11): {v:+.4f} (기대 {ref:+.4f}) {'맞음' if okk else '틀림'}")
    log(f"  R1 -> {'맞음' if r1 else '틀림'} | R2 -> {'맞음' if r2 else '틀림'}")

    # ------------------------------------------------------------ 5. 쌍 표
    def pair_stats(p, lp, a, b):  # pair_v10_v11.py와 같음
        ia, ib = L2I[a], L2I[b]
        ab, ba_ = int(((y == ia) & (p == ib)).sum()), int(((y == ib) & (p == ia)).sum())
        ra, rb = (p[y == ia] == ia).mean(), (p[y == ib] == ib).mean()
        m = np.isin(y, [ia, ib])
        auc = roc_auc_score(y[m] == ia, lp[m, ia] - lp[m, ib])
        return ab + ba_, ab, ba_, float(ra), float(rb), float(auc)

    PS = {}
    arr = " → ".join(ARMS)
    for pairs, pname in ((T_PAIRS, "T 8쌍 (design 5장)"), (V12_PAIRS, "v12 pair_table 8쌍")):
        for kind, lab in (("gate", "게이트 뒤"), ("sk", "SK (게이트 뒤 + Sinkhorn)")):
            log(f"\n== 5. {pname}, {lab}: {arr} {el()}")
            log("| 쌍 | 상호 오답 | A→B / B→A | recall A | recall B | 쌍 AUC |")
            log("|---|---|---|---|---|---|")
            for a, b in pairs:
                s = {arm: pair_stats(LP[(arm, kind)].argmax(1), LP[(arm, kind)], a, b) for arm in ARMS}
                PS[(kind, a, b)] = s
                j = lambda t, f: " → ".join(f.format(s[arm][t]) for arm in ARMS)  # noqa: E731
                log(f"| {a} · {b} | {j(0, '{}')} | " + " → ".join(f"{s[arm][1]}/{s[arm][2]}" for arm in ARMS)
                    + f" | {j(3, '{:.3f}')} | {j(4, '{:.3f}')} | {j(5, '{:.3f}')} |")
            tot = {arm: sum(PS[(kind, a, b)][arm][0] for a, b in pairs) for arm in ARMS}
            wrong = {arm: int((LP[(arm, kind)].argmax(1) != y).sum()) for arm in ARMS}
            PS[(pname, kind, "tot")], PS[(kind, "wrong")] = tot, wrong
            log(f"8쌍 상호 오답 합 {' → '.join(str(tot[a]) for a in ARMS)} | 전체 오답 {' → '.join(str(wrong[a]) for a in ARMS)}")
    r4v = (PS[("v12 pair_table 8쌍", "gate", "tot")]["V11"], PS[("gate", "wrong")]["V11"])
    r4 = r4v == R4_REF
    log(f"\n  R4 V11 게이트 뒤 v12 pair_table 8쌍 합 {r4v[0]}, 전체 오답 {r4v[1]} (기대 {R4_REF[0]}, {R4_REF[1]}) -> {'맞음' if r4 else '틀림'}")

    # ------------------------------------------------------------ 6. 라벨별 recall
    rc = lambda pr, k: float((pr[y == k] == k).mean())  # noqa: E731
    base = "V11" if args.interim else "C0"
    log(f"\n== 6. 라벨별 SK recall ({' / '.join(ARMS)}) | Δ(H12 − {base}) | (게이트 뒤 Δ(H12 − {base})) {el()}")
    REC = {}
    for k, lname in enumerate(LABELS):
        tag = "손대지 않음" if lname in UNTOUCHED7 else "바뀜"
        REC[lname] = {a: rc(R[a]["SK"], k) for a in ARMS}
        log(f"  {lname:<24} [{tag}] " + " / ".join(f"{REC[lname][a]:.3f}" for a in ARMS)
            + f" | {REC[lname]['H12'] - REC[lname][base]:+.3f} | ({rc(R['H12']['M2'], k) - rc(R[base]['M2'], k):+.3f})")
    M7 = {a: float(np.mean([REC[l][a] for l in UNTOUCHED7])) for a in ARMS}
    c6v = M7["H12"] - M7[base]
    log(f"  손대지 않은 7개 라벨 SK recall 평균: " + " / ".join(f"{a} {M7[a]:.4f}" for a in ARMS) + f" | Δ(H12 − {base}) {c6v:+.4f}")
    log("  꼭 보고 라벨 SK recall Δ: " + ", ".join(
        f"{l} H12 − {base} {REC[l]['H12'] - REC[l][base]:+.3f}" + ("" if args.interim else f" (C0 − V11 {REC[l]['C0'] - REC[l]['V11']:+.3f})")
        for l in REPORT_LABELS))

    # ------------------------------------------------------------ 7. 진단 D2~D5
    log(f"\n== 7. 진단 (판정에 쓰지 않음) {el()}")
    for g in ("H12", "C0"):
        f = OUT / g / "curve_stage1b.csv"
        if f.exists() and not args.selftest:
            cv = pd.read_csv(f)
            log(f"  D2 Stage 1b 전이 곡선 {g} ({rel(f)}): " + "; ".join(
                f"{int(r.step)}/{int(r.n_steps)} 손실 {r.train_loss:.4f} BA {r.train_ba:.4f} fold0 {r.fold0_ba:.4f}" for r in cv.itertuples()))
        lg = OUT / g / f"{g}.log"
        if lg.exists() and not args.selftest:
            txt = lg.read_text(errors="replace")
            m = re.findall(r"stage1 fold 0 BA: ([\d.]+)", txt)
            log(f"  D3 Stage 1b 뒤 Stage-1만 fold 0 BA {g}: {m[-1] if m else '-'} ({rel(lg)})")
    if not args.interim:
        pa, pb = R["C0"]["SK"], R["H12"]["SK"]
        ch = pa != pb
        log(f"  D4 C0 → H12 SK 예측이 바뀐 지문 {int(ch.sum())}개 | 고침 {int((ch & (pb == y)).sum())}, 망침 {int((ch & (pa == y)).sum())}")
        for x, z in (("H12", "C0"), ("H12", "H12r"), ("C0", "V11"), ("S43", "V11")):
            log(f"  D5 LoRA 단독 1순위 불일치율 {x} vs {z}: {float((R[x]['M0'] != R[z]['M0']).mean()):.4f}")
    else:
        log(f"  D5 LoRA 단독 1순위 불일치율 H12 vs V11: {float((R['H12']['M0'] != R['V11']['M0']).mean()):.4f}, "
            f"S43 vs V11: {float((R['S43']['M0'] != R['V11']['M0']).mean()):.4f}")

    OUT.mkdir(parents=True, exist_ok=True)
    sv = OUT / f"scores{SUFFIX}.npz"
    np.savez_compressed(sv, y=y, ids=D["ids"], **{f"gate_{a}": LP[(a, "gate")] for a in ARMS}, **{f"sk_{a}": LP[(a, "sk")] for a in ARMS})
    log(f"  저장: {rel(sv)} (gate_<군>, sk_<군>, y, ids)")

    # ------------------------------------------------------------ 판정 입력
    out = dict(mode=SUFFIX or "main", nboot=len(BOOT), PT={f"{a}|{k}": PT[(a, k)] for a in ARMS for k, _ in METRICS},
               deltas={f"{b}-{a}|{k}": NUM[(b, a, k)] for b, a in COMPS for k, _ in METRICS}, r1=r1, r2=r2, r4=r4,
               untouched7=M7, c6=c6v, recall_sk=REC)
    log(f"\n== 판정 입력 (design 7장, 실행 전 고정. 판정은 S2){' — selftest' if args.selftest else ''}{' — 중간 평가' if args.interim else ''}"
        f"{' — quick(bootstrap 100회)' if args.quick else ''} {el()}")
    c2 = NUM[("H12", "V11", "SK")]
    if args.interim:
        mid = c2["v"] < MIDSTOP
        log(f"  중간 멈춤: Δ_SK(H12 − V11) {c2['v']:+.4f} ({c2['v']:+.6f}) < −0.0040 -> {tf(mid)} | P(Δ>0) {c2['p']:.3f} | Δ>0 fold {c2['npos']}/5 | "
            f"95% 구간 [{c2['lo']:+.4f}, {c2['hi']:+.4f}]")
        log("  M0/M1/M2 Δ(H12 − V11): " + ", ".join(f"{k} {NUM[('H12', 'V11', k)]['v']:+.4f}" for k in ("M0", "M1", "M2"))
            + " | H12 " + ", ".join(f"{k} {PT[('H12', k)]:.4f}" for k, _ in METRICS))
        out.update(midstop_reject=mid)
    else:
        c1 = NUM[("H12", "C0", "SK")]
        ok_ = lambda q: q["v"] >= THR - 1e-12 and q["p"] >= 0.90 and q["npos"] >= 4  # noqa: E731
        c5 = NUM[("H12r", "C0", "SK")]
        c6ok = c6v >= -0.005 - 1e-12
        for nm, q in (("C1 Δ_SK(H12 − C0)", c1), ("C2 Δ_SK(H12 − V11)", c2)):
            log(f"  {nm} {q['v']:+.4f} ({q['v']:+.6f}) (기준 ≥ +{THR}) -> {tf(q['v'] >= THR - 1e-12)} | P(Δ>0) {q['p']:.3f} (≥ 0.90) -> {tf(q['p'] >= 0.90)} | "
                f"Δ>0 fold {q['npos']}/5 (≥ 4) -> {tf(q['npos'] >= 4)} | 95% 구간 [{q['lo']:+.4f}, {q['hi']:+.4f}] | -> {tf(ok_(q))}")
        log(f"  C3·C4: sim_h12.log '판정 입력' 줄")
        log(f"  C5 Δ_SK(H12r − C0) {c5['v']:+.4f} ({c5['v']:+.6f}) > 0 -> {tf(c5['v'] > 0)} | P(Δ>0) {c5['p']:.3f} | Δ>0 fold {c5['npos']}/5")
        log(f"  C6 손대지 않은 7개 라벨 SK recall 평균 Δ(H12 − C0) {c6v:+.4f} ({c6v:+.6f}) (기준 ≥ −0.005) -> {tf(c6ok)}")
        log(f"  (기각 규칙) Δ_SK(H12 − C0) ≤ 0 -> {tf(c1['v'] <= 0)} | (C3의 Δ̄ < −0.0020은 sim_h12.log)")
        p0f = OUT / "p0.json"
        p0a = json.loads(p0f.read_text())["p0a_ok"] if p0f.exists() else None
        log(f"  P0-a 참이고 Δ_SK(H12 − C0) ≤ 0 -> {tf(bool(p0a) and c1['v'] <= 0)} (P0-a {p0a})")
        g = REC[G37]["H12"] - REC[G37]["C0"]
        part = "지지" if g >= 0 else "지지 안 됨" if g < -0.02 else "불분명"
        log(f"  부분 주장 'colajia를 빼면 gemini-3.7이 떨어지지 않는다': gemini-3.7 SK recall Δ(H12 − C0) {g:+.4f} -> {part}")
        log(f"  (보고) C0 − V11 Δ_SK {NUM[('C0', 'V11', 'SK')]['v']:+.4f}, H12r − V11 Δ_SK {NUM[('H12r', 'V11', 'SK')]['v']:+.4f}, "
            f"H12 − H12r Δ_SK {NUM[('H12', 'H12r', 'SK')]['v']:+.4f}")
        out.update(c1=c1, c2=c2, c5=c5, c1_ok=ok_(c1), c2_ok=ok_(c2), c5_ok=c5["v"] > 0, c6_ok=c6ok, reject_c1=c1["v"] <= 0,
                   gem37_claim=part, p0a=p0a)
    log(f"  재현 점검: R1 {'맞음' if r1 else '틀림'}, R2 {'맞음' if r2 else '틀림'}, R4 {'맞음' if r4 else '틀림'} (R3은 sim_h12.log)")
    ok = r1 and r2 and r4
    if args.selftest:
        zero = all(NUM[(b, a, k)]["v"] == 0 and all(x == 0 for x in NUM[(b, a, k)]["fd"]) and NUM[(b, a, k)]["lo"] == 0 == NUM[(b, a, k)]["hi"]
                   for b, a in COMPS if "S4" not in b for k, _ in METRICS)
        zero &= all(PS[(kind, a, b)]["H12"] == PS[(kind, a, b)]["C0"] == PS[(kind, a, b)]["H12r"] == PS[(kind, a, b)]["V11"]
                    for kind in ("gate", "sk") for a, b in T_PAIRS + V12_PAIRS)
        zero &= c6v == 0 and all(REC[l]["H12"] == REC[l]["C0"] == REC[l]["V11"] for l in LABELS)
        log(f"  R5 selftest: H12 − C0·H12 − V11·H12r − C0·C0 − V11·H12r − V11·H12 − H12r의 모든 Δ(점 추정·fold별·bootstrap 구간), 쌍 표, "
            f"라벨 recall, C6이 정확히 0 / 같음 -> {'맞음' if zero else '틀림'}")
        out["r5"] = zero
        ok &= zero
    out["ok"] = ok
    jf = OUT / f"h12_eval{SUFFIX}.json"
    jf.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    log(f"  저장: {rel(jf)}")
    if not ok:
        log(f"{FAIL}: 재현 점검{'·selftest' if args.selftest else ''} 어긋남")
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
