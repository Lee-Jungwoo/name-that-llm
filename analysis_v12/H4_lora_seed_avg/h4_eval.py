"""실험 12-H4 OOF 평가 (design.md 4.1, 4.2, 4.4 R1·R2·R4의 T6). CPU만, 재학습 없음.

군 (LoRA 점수 s만 바꿈. n-gram = analysis_v10/oof_v10.npz ng_logits, DeBERTa = out/v11/H4/ntl_deb_v11h4_oof.npz):
  BASE  v9 원본 = analysis_v10/oof_v10.npz lora_logits (v11)
  AVG3  (lsm(v9) + lsm(s43) + lsm(s44)) / 3  [판정군]  (계산 방법은 h4lib.avg_lsm 설명)
  S43, S44  그 시드의 OOF 로짓 (잡음 보고)
  AVG2  (lsm(s43) + lsm(s44)) / 2 (참고), V9C  out/v9/ntl_lora_v9_oof.npz oof (v9 Colab 학습 때 OOF, 참고)
블렌드 0.6/0.2/0.2, 분기별 온도(OOF NLL 최소), 회사 게이트: analysis_v12/H1_blend_w/h1lib.py Blend (h4_eval.py(v11)와 같은 lsm).
Δ = BA(군) − BA(BASE): 프롬프트 150개 paired bootstrap 1,000회, rng seed 0 (h1_eval.py·v11 h4_eval.py의 BOOT와 같은 생성 순서).

사용: .venv/bin/python -I -W ignore analysis_v12/H4_lora_seed_avg/h4_eval.py            # 본 평가 (out/v12/H4/s43, s44 필요)
      .venv/bin/python -I -W ignore analysis_v12/H4_lora_seed_avg/h4_eval.py --selftest # s43 = s44 = v9 가짜 입력 (R1·R2)
"""
import argparse
import itertools
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "H1_blend_w"))
from h1lib import DEB_PATHS, LABELS, W_A1, W_BASE, Blend, bas, fmt, load_base, load_deb, sinkhorn_balance  # noqa: E402
from h4lib import SEEDS, V9C_PATH, avg_lsm, avg_lsm_direct, load_seed_oof, seed_path  # noqa: E402

DONE, FAIL = "### H4 평가 끝", "### H4 평가 실패"
T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--nboot", type=int, default=1000)
args = ap.parse_args()
TOL = 0.0005
# design 4.2b: docs/08_hard_pairs.md의 쌍 8개. 목록과 지표는 analysis_v12/pair_table/pair_v10_v11.py(feadfb8)의 PAIRS·pair_stats를
# 복사했습니다(그 파일은 import하면 맨 위에서 계산을 돌리므로 import하지 않고 고치지도 않음). 기준표: logs/pair_v10_v11.log
HARD_PAIRS = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
              ("claude-fable-5", "glm-5.3"), ("gpt-5.6-luna", "gpt-5.6-sol"), ("gemini-3.6-flash", "gemini-3.7-flash"),
              ("gpt-5.6-sol", "gpt-5.6-terra"), ("gpt-5.5", "kimi-k3")]
PAIR_LOG = HERE.parent / "pair_table/logs/pair_v10_v11.log"
L2I = {l: i for i, l in enumerate(LABELS)}


def pair_stats(y, p, lp, a, b):
    """pair_v10_v11.py pair_stats와 같은 계산 (P[k], LP[k] 대신 예측 p와 게이트 뒤 log 확률 lp를 받음).
    반환: 상호 오답, A→B, B→A, recall A, recall B, 쌍 AUC(A·B 정답 행에서 lp[A] − lp[B])."""
    ia, ib = L2I[a], L2I[b]
    ab, ba_ = int(((y == ia) & (p == ib)).sum()), int(((y == ib) & (p == ia)).sum())
    ra, rb = (p[y == ia] == ia).mean(), (p[y == ib] == ib).mean()
    m = np.isin(y, [ia, ib])
    auc = roc_auc_score(y[m] == ia, lp[m, ia] - lp[m, ib])
    return ab + ba_, ab, ba_, ra, rb, auc


def pair_ref_v11():
    """기준표의 '== v10 게이트 뒤 → v11 게이트 뒤' 표에서 v11 쪽 값을 문자열로 읽음."""
    import re
    out, on = {}, False
    for line in PAIR_LOG.read_text(encoding="utf-8").splitlines():
        if line.startswith("== "):
            on = line.startswith("== v10 게이트 뒤 → v11 게이트 뒤")
            continue
        m = re.match(r"\| (.+?) · (.+?) \| \d+ → (\d+) \(.*?\) \| \d+/\d+ → (\d+)/(\d+) \| \S+ → (\S+) \| \S+ → (\S+) \| \S+ → (\S+) ", line)
        if on and m:
            out[(m.group(1), m.group(2))] = tuple(m.group(i) for i in range(3, 9))
    return out


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def main():
    D = load_base()
    y, pid, folds = D["y"], D["pid"], D["folds"]
    ba = lambda pred, idx=slice(None): bas(y[idx], pred[idx])  # noqa: E731
    per_fold = lambda pred: np.array([ba(pred, b) for _, b in folds])  # noqa: E731
    pf_str = lambda v: " / ".join(f"{x:.4f}" for x in v)  # noqa: E731

    prompts = np.unique(pid)
    rows_of = {p: np.where(pid == p)[0] for p in prompts}
    rng = np.random.default_rng(0)
    BOOT = [np.concatenate([rows_of[p] for p in rng.choice(prompts, len(prompts))]) for _ in range(1000)][:args.nboot]

    def paired_num(pred_b, pred_a):
        d = np.array([bas(y[i], pred_b[i]) - bas(y[i], pred_a[i]) for i in BOOT])
        return ba(pred_b) - ba(pred_a), np.percentile(d, 2.5), np.percentile(d, 97.5), float(np.mean(d > 0))

    def ci(pred):
        d = np.array([bas(y[i], pred[i]) for i in BOOT])
        return f"{ba(pred):.4f} [{np.percentile(d, 2.5):.4f}, {np.percentile(d, 97.5):.4f}]"

    # ------------------------------------------------------------ 0. 입력
    log(f"== 0. 입력{' (selftest: s43 = s44 = v9 가짜 입력)' if args.selftest else ''} {el()}")
    deb = load_deb(DEB_PATHS["H4"], D)
    v9 = D["lora"]
    S = {}
    for sd in SEEDS:
        if args.selftest:
            S[sd] = v9.copy()
            log(f"  s{sd}: 가짜 입력 = analysis_v10/oof_v10.npz lora_logits 사본")
        else:
            S[sd], info = load_seed_oof(seed_path(sd), D)
            log(f"  s{sd}: {seed_path(sd)} | T6 {info}")
    v9c, info = load_seed_oof(V9C_PATH, D)
    log(f"  V9C: {V9C_PATH} | {info} | BASE 로짓과 최대 절대 차이 {float(np.abs(v9c - v9).max()):.4g}")
    log(f"  n-gram·LoRA(BASE): analysis_v10/oof_v10.npz | DeBERTa: {DEB_PATHS['H4']} | 지문 {len(y)}개, 프롬프트 {len(prompts)}개 | "
        f"bootstrap {len(BOOT)}회 (seed 0){'' if len(BOOT) == 1000 else ' — 점검용'}")
    SC = {"BASE": v9, "AVG3": avg_lsm(v9, [S[43], S[44]]), "S43": S[43], "S44": S[44],
          "AVG2": avg_lsm(S[43], [S[44]]), "V9C": v9c}
    direct = avg_lsm_direct([v9, S[43], S[44]])
    log("  AVG3 계산 점검(행 상수만 다른지): (AVG3 − 직접 평균) 행 안 최대 − 최소의 최댓값 "
        f"{float(np.ptp(SC['AVG3'].astype(np.float64) - direct, axis=1).max()):.3g} (float32 반올림 크기)")

    # ------------------------------------------------------------ 1. 군별 계산
    log(f"\n== 1. 군별 OOF BA (블렌드 {fmt(W_BASE)}, 분기별 온도, 회사 게이트) [95% 구간] {el()}")
    R, BL = {}, {}
    for an, s in SC.items():
        bl = BL[an] = Blend(D["ng"], s, deb, y, folds)
        lp = bl.blend(W_BASE)
        g = bl.gate(lp)
        R[an] = dict(M0=s.argmax(1), M1=lp.argmax(1), M2=g.argmax(1), SK=sinkhorn_balance(g).argmax(1), T=bl.T, G=g)
        r = R[an]
        log(f"  [{an}] 온도 {bl.T}")
        log(f"    LoRA 단독 {ci(r['M0'])} | fold별 {pf_str(per_fold(r['M0']))}")
        log(f"    M1 블렌드 {ci(r['M1'])} | fold별 {pf_str(per_fold(r['M1']))}")
        log(f"    게이트 뒤 {ci(r['M2'])} | fold별 {pf_str(per_fold(r['M2']))}")
        log(f"    게이트 + Sinkhorn(rho 0.35) {ci(r['SK'])} | fold별 {pf_str(per_fold(r['SK']))}")
    g_direct = Blend(D["ng"], direct, deb, y, folds)
    pd_ = g_direct.gate(g_direct.blend(W_BASE)).argmax(1)
    log(f"  참고: AVG3을 직접 평균(float64)으로 넣은 게이트 뒤 {ba(pd_):.4f} (위 AVG3 {ba(R['AVG3']['M2']):.4f}), "
        f"argmax가 다른 지문 {int((pd_ != R['AVG3']['M2']).sum())}개, 온도 {g_direct.T}")

    # ------------------------------------------------------------ 2. 재현 점검
    log(f"\n== 2. 재현 점검 (design 4.4) {el()}")
    ok_all = True
    for lab, key, ref in (("LoRA 단독", "M0", 0.6072), ("M1 블렌드", "M1", 0.6342), ("게이트 뒤", "M2", 0.6420), ("게이트 + Sinkhorn", "SK", 0.6446)):
        v = ba(R["BASE"][key])
        ok = abs(v - ref) <= TOL + 1e-12
        ok_all &= ok
        log(f"  R1 BASE {lab}: {v:.4f} (기대 {ref:.4f} ± {TOL}) {'맞음' if ok else '틀림'}")
    if args.selftest:
        same = {k: bool((R["AVG3"][k] == R["BASE"][k]).all()) for k in ("M0", "M1", "M2", "SK")}
        exact = bool((SC["AVG3"] == SC["BASE"]).all())
        ok = all(same.values()) and exact and ba(R["AVG3"]["M2"]) == ba(R["BASE"]["M2"])
        ok_all &= ok
        log(f"  R2 가짜 평균(s43 = s44 = v9): AVG3 점수가 BASE 로짓과 비트까지 같음 {exact}, 예측이 같음 {same}, "
            f"게이트 뒤 BA {ba(R['AVG3']['M2']):.6f} = BASE {ba(R['BASE']['M2']):.6f} -> {'맞음' if ok else '틀림'}")
    else:
        log("  R2: selftest에서 확인 (logs/h4_selftest.log)")
    log(f"  R1{'·R2' if args.selftest else ''}: {'모두 맞음' if ok_all else '틀림 있음'}")
    if not ok_all:
        log(f"{FAIL}: 재현 점검 어긋남")
        sys.exit(2)

    # ------------------------------------------------------------ 3. Δ
    log(f"\n== 3. Δ = BA(군) − BA(BASE): 점 추정 [95% 구간] P(Δ>0) | fold별 Δ | Δ>0 fold 수 "
        f"(프롬프트 150개 paired bootstrap {len(BOOT)}회, seed 0) {el()}")
    NUM, FD = {}, {}
    for an in ("AVG3", "S43", "S44", "AVG2", "V9C"):
        log(f"  [{an} − BASE]")
        for key, lab in (("M0", "LoRA 단독"), ("M1", "M1 블렌드"), ("M2", "게이트 뒤"), ("SK", "게이트 + Sinkhorn")):
            v, lo, hi, p = NUM[(an, key)] = paired_num(R[an][key], R["BASE"][key])
            fd = FD[(an, key)] = per_fold(R[an][key]) - per_fold(R["BASE"][key])
            log(f"    {lab:14s}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f} | fold별 Δ "
                + " / ".join(f"{x:+.4f}" for x in fd) + f" | Δ>0 fold {int((fd > 0).sum())}/5")

    # ------------------------------------------------------------ 4. 잡음 보고
    log(f"\n== 4. 잡음 보고 (LoRA Stage 2 재학습 잡음, v9 = BASE의 LoRA, s43, s44) {el()}")
    TRIO = [("v9", "BASE"), ("s43", "S43"), ("s44", "S44")]
    log(f"  {'시드':5s} {'LoRA 단독':>9s} {'게이트 뒤':>9s} | 게이트 뒤 fold별")
    for nm, an in TRIO:
        log(f"  {nm:5s} {ba(R[an]['M0']):9.4f} {ba(R[an]['M2']):9.4f} | {pf_str(per_fold(R[an]['M2']))}")
    for key, lab in (("M0", "LoRA 단독 OOF BA"), ("M2", "게이트 뒤 OOF BA")):
        v = np.array([ba(R[an][key]) for _, an in TRIO])
        log(f"  {lab}: 범위(최대 − 최소) {np.ptp(v):.4f} ({np.ptp(v):.6f}), 표준편차(ddof 1) {np.std(v, ddof=1):.4f} "
            f"({np.std(v, ddof=1):.6f}), 평균 {v.mean():.4f}")
    for (n1, a1), (n2, a2) in itertools.combinations(TRIO, 2):
        dis = float(np.mean(R[a1]["M0"] != R[a2]["M0"]))
        dis_g = float(np.mean(R[a1]["M2"] != R[a2]["M2"]))
        log(f"  1순위 불일치 {n1}·{n2}: LoRA 단독 {dis:.4f} ({dis * 100:.1f}%) | 참고 게이트 뒤 {dis_g:.4f} ({dis_g * 100:.1f}%)")
    pf = np.stack([per_fold(R[an]["M2"]) for _, an in TRIO])
    fstd = pf.std(axis=0, ddof=1)
    log(f"  fold별 게이트 뒤 BA의 시드 간 표준편차: {pf_str(fstd)} | 평균 {fstd.mean():.4f} ({fstd.mean():.6f})")
    trio_mean = float(np.mean([ba(R[an]["M2"]) for _, an in TRIO]))
    gain = ba(R["AVG3"]["M2"]) - trio_mean
    log(f"  평균 이득 = BA(AVG3) {ba(R['AVG3']['M2']):.4f} − 세 단독 게이트 뒤 평균 {trio_mean:.4f} = {gain:+.4f} ({gain:+.6f})")
    log(f"  참고 V9C(Colab 학습 때 OOF) − BASE(커널 재계산 OOF): LoRA 단독 {NUM[('V9C', 'M0')][0]:+.4f}, 게이트 뒤 {NUM[('V9C', 'M2')][0]:+.4f}, "
        f"1순위 불일치 LoRA 단독 {float(np.mean(R['V9C']['M0'] != R['BASE']['M0'])):.4f} (재계산 잡음 바닥)")

    # ------------------------------------------------------------ 5. 참고: 0.4/0.3/0.3 (v12-H1 A1)
    log(f"\n== 5. 참고 (판정 안 함): 블렌드 {fmt(W_A1)} (v12-H1 A1) {el()}")
    pa = {an: BL[an].gate(BL[an].blend(W_A1)).argmax(1) for an in ("BASE", "AVG3")}
    v, lo, hi, p = paired_num(pa["AVG3"], pa["BASE"])
    fd = per_fold(pa["AVG3"]) - per_fold(pa["BASE"])
    log(f"  A1 BASE 게이트 뒤 {ba(pa['BASE']):.4f} | A1 AVG3 게이트 뒤 {ba(pa['AVG3']):.4f} | AVG3 − BASE {v:+.4f} [{lo:+.4f}, {hi:+.4f}] "
        f"P(Δ>0) {p:.3f} | fold별 Δ " + " / ".join(f"{x:+.4f}" for x in fd) + f" | Δ>0 fold {int((fd > 0).sum())}/5")
    v, lo, hi, p = paired_num(pa["AVG3"], R["BASE"]["M2"])
    log(f"  A1 AVG3 − v11 BASE(0.6/0.2/0.2) 게이트 뒤 {v:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f}")

    # ------------------------------------------------------------ 6. 어려운 쌍 8개 (design 4.2b, 보고용)
    log(f"\n== 6. 어려운 쌍 8개 (design 4.2b, 보고용, 판정 안 함): 게이트 뒤 예측. 상호 오답(A→B + B→A), recall A / B, "
        f"쌍 AUC(A·B 정답 행에서 게이트 뒤 log p(A) − log p(B)) {el()}")
    ref = pair_ref_v11()
    ok_p = len(ref) == len(HARD_PAIRS)
    PS = {an: {pr: pair_stats(y, R[an]["M2"], R[an]["G"], *pr) for pr in HARD_PAIRS} for an in ("BASE", "AVG3", "S43", "S44")}
    for pr in HARD_PAIRS:
        st = PS["BASE"][pr]
        mine = (str(st[0]), str(st[1]), str(st[2]), f"{st[3]:.3f}", f"{st[4]:.3f}", f"{st[5]:.3f}")
        same = ref.get(pr) == mine
        ok_p &= same
        if not same:
            log(f"  점검 어긋남 {pr}: BASE {mine} / 기준표 v11 {ref.get(pr)}")
    log(f"  점검: BASE 줄이 {PAIR_LOG.relative_to(HERE.parent.parent)}의 v11 게이트 뒤 값과 같음(상호 오답·A→B/B→A·recall·AUC, "
        f"소수 셋째 자리) -> {'맞음' if ok_p else '틀림'} (멈추지 않음)")
    log("| 쌍 | 군 | 상호 오답 | A→B / B→A | recall A | recall B | 쌍 AUC |")
    log("|---|---|---|---|---|---|---|")
    for pr in HARD_PAIRS:
        b0 = PS["BASE"][pr]
        for an in ("BASE", "AVG3", "S43", "S44"):
            st = PS[an][pr]
            dd = "" if an == "BASE" else f" ({st[0] - b0[0]:+d})"
            da = "" if an == "BASE" else f" ({st[5] - b0[5]:+.3f})"
            log(f"| {pr[0]} · {pr[1]} | {an} | {st[0]}{dd} | {st[1]}/{st[2]} | {st[3]:.3f} | {st[4]:.3f} | {st[5]:.3f}{da} |")
    for an in ("BASE", "AVG3", "S43", "S44"):
        tot = sum(PS[an][pr][0] for pr in HARD_PAIRS)
        log(f"  {an}: 쌍 8개 상호 오답 합 {tot} | 전체 오답 {int((R[an]['M2'] != y).sum())}")

    # ------------------------------------------------------------ 판정 입력
    v1, lo1, hi1, p1 = NUM[("AVG3", "M2")]
    f1 = int((FD[("AVG3", "M2")] > 0).sum())
    log(f"\n== 판정 입력 (design 5장, 실행 전 고정. 판정은 S2){' — selftest 가짜 입력이라 의미 없음' if args.selftest else ''} {el()}")
    log(f"  C1 AVG3 게이트 뒤 OOF BA {ba(R['AVG3']['M2']):.4f} (BASE {ba(R['BASE']['M2']):.4f}) | Δ {v1:+.4f} ({v1:+.6f}) "
        f"[{lo1:+.4f}, {hi1:+.4f}] (기준 ≥ +0.0030) | P(Δ>0) {p1:.3f} (기준 ≥ 0.90) | Δ>0 fold {f1}/5 (기준 ≥ 4/5) -> "
        f"{tf(v1 >= 0.0030 and p1 >= 0.90 and f1 >= 4)}")
    log(f"  C3 평균 이득 {gain:+.4f} ({gain:+.6f}) (기준 ≥ +0.0015) -> {tf(gain >= 0.0015)}")
    log(f"  기각 조건 일부: Δ ≤ 0 {tf(v1 <= 0)}, P(Δ>0) < 0.70 {tf(p1 < 0.70)} (C2 Δ̄ < −0.0020은 sim_h4.log)")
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
