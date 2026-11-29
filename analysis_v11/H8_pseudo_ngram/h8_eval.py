"""실험 11-H8 평가 (design.md 3.3절 2~4번, 3.4~3.5절, 5장). CPU만.

입력: out/v11/H8/ngram_oof_<군>.npz (h8_fit.py), out/pool/ngram_oof_n5000_bal.npz (BASE, 읽기만),
      analysis_v10/oof_v10.npz, analysis_v4/oof_v4.npz.
- gated, best_t, lsm, boot 표본은 analysis_hard_pairs/ngram_source_balance_eval.py와 같은 코드(옮겨 씀).
- 가짜 라벨 select()와 conf는 pl_precheck.py와 같은 코드(h8_fit.py에 옮긴 것을 재계산해 npz와 맞춰 봄).
- M3 후처리(topic_clusters, base_lp)와 bas는 analysis_v11/H1_assign/common.py를 import.
판정은 S2가 합니다. 이 스크립트는 5장 조건의 숫자·참/거짓과 결론 후보 한 줄만 찍습니다.

사용: .venv/bin/python -I -W ignore analysis_v11/H8_pseudo_ngram/h8_eval.py [--dir <npz 폴더, 점검용>]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax, logsumexp, softmax
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "H1_assign"))
from common import CLUSTER_DISTANCE, IX, K, LABELS, ROOT, bas, base_lp, topic_clusters  # noqa: E402

T0 = time.time()
OUT = Path(sys.argv[sys.argv.index("--dir") + 1]) if "--dir" in sys.argv else ROOT / "out/v11/H8"  # --dir: 점검용 가짜 입력
FAIL = "### H8 실패"
ARM_CFG = {
    "P1": dict(tau=0.7, cap=0.5, w_pl=4.0, label="pred"),
    "D1": dict(tau=0.9, cap=0.5, w_pl=4.0, label="pred"),
    "D2": dict(tau=0.7, cap=0.5, w_pl=12.0, label="pred"),
    "D3": dict(tau=0.7, cap=0.5, w_pl=4.0, label="true"),
}
ARMS = list(ARM_CFG)
FAMILIES = {p: [i for i, l in enumerate(LABELS) if l.startswith(p)] for p in ("gpt", "gemini", "claude", "glm")}
GATE_ALPHA = dict(gpt=0.75, gemini=0.25, claude=0.5, glm=1.0)
FIXED = dict(lora=0.6, deb=0.2, ng=0.2)
GRID = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3)
WEAK = [IX[l] for l in ("claude-fable-5", "glm-5.3", "glm-5.3-flash")]


def log(*a):
    print(*a, flush=True)


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def tf(v):
    return "참" if v else "거짓"


v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
y, fold, prompt = v4["y"], v4["fold"], v4["prompt_id"]
N = len(y)
folds = [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(5)]
z = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
assert (z["y"] == y).all()


# ---------------------------------------------------------------- ngram_source_balance_eval.py와 같은 코드
def lsm(x, t):
    x = x / t
    return x - logsumexp(x, axis=1, keepdims=True)


def best_t(s):
    return GRID[int(np.argmin([-lsm(s, t)[np.arange(len(y)), y].mean() for t in GRID]))]


def gated(ng):
    L = {"ng": lsm(ng, best_t(ng))}
    for k in ("lora", "deb"):
        L[k] = lsm(z[f"{k}_logits"], best_t(z[f"{k}_logits"]))
    blend = sum(FIXED[k] * L[k] for k in FIXED)
    out = blend.copy()
    for name, cols in FAMILIES.items():
        feat = np.hstack([L[k][:, cols] for k in ("ng", "lora", "deb")])
        spec = np.zeros((len(y), len(cols)))
        for a, b in folds:
            r = a[np.isin(y[a], cols)]
            spec[b] = LogisticRegression(C=1.0, max_iter=3000).fit(
                feat[r], np.searchsorted(cols, y[r])).predict_log_proba(feat[b])
        sub = out[:, cols]
        mass = logsumexp(sub, axis=1, keepdims=True)
        new = log_softmax((1 - GATE_ALPHA[name]) * (sub - mass) + GATE_ALPHA[name] * spec, axis=1) + mass
        out[:, cols] = np.where(np.isin(out.argmax(1), cols)[:, None], new, sub)
    return blend, out


# ---------------------------------------------------------------- pl_precheck.py와 같은 코드
def select(conf, pred, idx, tau, cap_frac):
    cand = idx[conf[idx] >= tau]
    if cap_frac is None:
        return cand
    cap = int(np.floor(cap_frac * len(idx) / 18))
    keep = []
    for c in range(18):
        r = cand[pred[cand] == c]
        keep.append(r[np.argsort(-conf[r], kind="stable")][:cap])
    return np.sort(np.concatenate(keep))


# bootstrap 표본 (boot()와 같은 표본: seed 0, 프롬프트 150개 복원 추출 1,000회)
_rng = np.random.default_rng(0)
_ups = np.unique(prompt)
_rows = {u: np.where(prompt == u)[0] for u in _ups}
BOOT = [np.concatenate([_rows[u] for u in _rng.choice(_ups, len(_ups))]) for _ in range(1000)]


def boot_d(pa, pb):
    d = np.array([bas(y[i], pb[i]) - bas(y[i], pa[i]) for i in BOOT])
    return bas(y, pb) - bas(y, pa), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float(np.mean(d > 0))


def fmt(r):
    return f"{r[0]:+.4f} [{r[1]:+.4f}, {r[2]:+.4f}] P {r[3]:.3f}"


def main():
    log(f"== 0. 입력 {el()}")
    log(f"  OOF {N}행, 라벨 {K}개, 프롬프트 {len(_ups)}개, fold 행 수 {np.bincount(fold).tolist()}")
    base_ng = np.load(ROOT / "out/pool/ngram_oof_n5000_bal.npz")["oof_ng"]
    NPZ = {a: np.load(OUT / f"ngram_oof_{a}.npz", allow_pickle=True) for a in ARMS}
    csv = next(p for p in (ROOT / "data/train.csv", ROOT / "data/name-that-llm/train.csv") if p.exists())
    train = pd.read_csv(csv).set_index("id").loc[z["ids"]].reset_index()
    assert (train.model.map(IX).values == y).all() and (train.prompt_id.values == prompt).all()

    # ------------------------------------------------------------ 재현 점검 2~4
    log(f"\n== 1. 재현 점검 (design 3.3절 2~4번; 1번은 h8_fit.py repro) {el()}")
    _, G_k = gated(z["ng_logits"])
    blend_b, G_b = gated(base_ng)
    m2_k, m2_b = bas(y, G_k.argmax(1)), bas(y, G_b.argmax(1))
    ok2 = f"{m2_b:.4f}" == "0.6390" and f"{m2_k:.4f}" == "0.6387"
    log(f"  점검 2: gated(n5000_bal) 게이트 뒤 OOF BA {m2_b:.4f} (기대 0.6390), gated(v10 커널 n-gram) {m2_k:.4f} "
        f"(기대 0.6387) -> {'통과' if ok2 else '실패'}")
    conf, pred = softmax(G_k, axis=1).max(1), G_k.argmax(1)
    SEL = {}
    ok_sel = True
    for a in ARMS:
        c = ARM_CFG[a]
        sel = [select(conf, pred, b, c["tau"], c["cap"]) for _, b in folds]
        lab = pred if c["label"] == "pred" else y
        same = (np.array_equal(np.concatenate(sel), NPZ[a]["sel"])
                and np.array_equal(lab[np.concatenate(sel)], NPZ[a]["pl_label"])
                and NPZ[a]["n_sel"].tolist() == [len(s) for s in sel])
        ok_sel &= same
        SEL[a] = dict(sel=sel, lab=lab)
    s1 = np.concatenate(SEL["P1"]["sel"])
    n_p1, acc_p1, fn_p1 = len(s1), float((pred[s1] == y[s1]).mean()), [len(s) for s in SEL["P1"]["sel"]]
    ok3 = n_p1 == 805 and f"{acc_p1:.3f}" == "0.925" and fn_p1 == [167, 170, 162, 156, 150]
    log(f"  점검 3: P1 가짜 행 {n_p1}개 (기대 805), 가짜 라벨 정확도 {acc_p1:.3f} (기대 0.925), fold별 행 수 {fn_p1} "
        f"(기대 [167, 170, 162, 156, 150]) -> {'통과' if ok3 else '실패'} | 저장된 가짜 행 번호·라벨이 다시 고른 것과 같음 (4군) {ok_sel}")
    log(f"  topic_clusters 계산 중 (약 90초) {el()}")
    cl = topic_clusters(train.text.tolist(), CLUSTER_DISTANCE)
    lp_b = base_lp(G_b, cl)
    m3_b = bas(y, lp_b.argmax(1))
    m3_k = bas(y, base_lp(G_k, cl).argmax(1))
    # 설계 기대값 0.6586(H1 check_cell.log)은 v10 커널 n-gram 경로의 M3입니다. n5000_bal 경로의 M3는 다른 값이라
    # 점검 4는 커널 경로로 재현을 확인하고, M3 Δ의 BASE는 n5000_bal 경로 값을 씁니다(S2 승인, 안 A).
    ok4 = f"{m3_k:.4f}" == "0.6586"
    log(f"  점검 4: v10 커널 n-gram 경로 M3 (test 경로 OOF BA: topic_clusters 거리 0.9 묶음 {len(np.unique(cl))}개, "
        f"크기 2~18 중심화 0.5 → Sinkhorn ρ 0.35) {m3_k:.4f} (기대 0.6586) -> {'통과' if ok4 else '실패'} | "
        f"BASE(n5000_bal) 경로 M3 {m3_b:.4f} (M3 Δ의 기준) {el()}")
    if not (ok2 and ok3 and ok4 and ok_sel):
        log(f"{FAIL}: 재현 점검")
        sys.exit(2)

    # ------------------------------------------------------------ 군 계산
    R = {"BASE": dict(ng=base_ng, blend=blend_b, G=G_b, lp=lp_b, T=best_t(base_ng))}
    for a in ARMS:
        ng = NPZ[a]["oof_ng"]
        bl, G = gated(ng)
        R[a] = dict(ng=ng, blend=bl, G=G, lp=base_lp(G, cl), T=best_t(ng))
    for v in R.values():
        v["p0"], v["pb"], v["p2"], v["p3"] = v["ng"].argmax(1), v["blend"].argmax(1), v["G"].argmax(1), v["lp"].argmax(1)
    NAMES = list(R)
    log(f"\n== 2. 지표 (design 3.4절) {el()}")
    log("  M0 = n-gram 단독 argmax OOF BA, Mb = 게이트 전 블렌드 argmax OOF BA, M2 = 게이트 뒤 OOF BA, "
        "M3 = test 경로 OOF BA (M2 점수 + 중심화 + Sinkhorn), T_ng = 새 OOF에서 고른 n-gram 온도")
    log(f"  {'군':5s} {'T_ng':>5s} {'M0':>7s} {'Mb':>7s} {'M2':>7s} {'M3':>7s}")
    for a in NAMES:
        v = R[a]
        log(f"  {a:5s} {v['T']:5g} {bas(y, v['p0']):7.4f} {bas(y, v['pb']):7.4f} {bas(y, v['p2']):7.4f} {bas(y, v['p3']):7.4f}")

    log("\n-- 2-1. Δ = 군 − BASE: 점 추정 [프롬프트 150개 단위 paired bootstrap 1,000회 seed 0 95% 구간] P(Δ>0)")
    log(f"  {'군':5s} | {'M0':^34s} | {'Mb':^34s} | {'M2':^34s} | {'M3':^34s}")
    RES = {}
    for a in ARMS:
        cells = []
        for m in ("0", "b", "2", "3"):
            RES[(a, m)] = boot_d(R["BASE"][f"p{m}"], R[a][f"p{m}"])
            cells.append(fmt(RES[(a, m)]))
        log(f"  {a:5s} | " + " | ".join(f"{c:34s}" for c in cells))

    log("\n-- 2-2. fold별 M2 Δ (그 fold 행의 게이트 뒤 BA 차이), 양수 fold 수 (Δ = 0은 양수 아님)")
    POS = {}
    for a in ARMS:
        dk = [bas(y[b], R[a]["p2"][b]) - bas(y[b], R["BASE"]["p2"][b]) for _, b in folds]
        POS[a] = int(sum(d > 0 for d in dk))
        log(f"  {a:5s} " + " ".join(f"{d:+.4f}" for d in dk) + f" | 양수 {POS[a]}/5")

    log("\n-- 2-3. 참고: v10 커널 n-gram 기준 (gated(oof_v10 ng_logits) 게이트 뒤 OOF BA 0.6387) 대비 M2 Δ")
    p_k = G_k.argmax(1)
    for a in ARMS:
        log(f"  {a:5s} {fmt(boot_d(p_k, R[a]['p2']))}")
    log(f"  참고 (S2 지시): v10 커널 n-gram 경로 M3 ({m3_k:.4f}) 대비 M3 Δ")
    p3_k = base_lp(G_k, cl).argmax(1)
    for a in ARMS:
        log(f"  {a:5s} {fmt(boot_d(p3_k, R[a]['p3']))}")

    # ------------------------------------------------------------ 진단
    log(f"\n== 3. 진단 (design 3.5절, 판정에 쓰지 않음) {el()}")
    pB2 = R["BASE"]["p2"]
    for a in ARMS:
        sel, lab = SEL[a]["sel"], SEL[a]["lab"]
        allsel = np.concatenate(sel)
        cnt = np.bincount(lab[allsel], minlength=K)
        p2 = R[a]["p2"]
        log(f"\n  [{a}] 설정 {ARM_CFG[a]}")
        log(f"    가짜 라벨 품질: 가짜 행 {len(allsel)}개, 정확도 {(lab[allsel] == y[allsel]).mean():.3f}, 덮인 라벨 {(cnt > 0).sum()}개 | "
            f"fold별 행 수 {[len(s) for s in sel]}, fold별 정확도 {[round(float((lab[s] == y[s]).mean()), 3) for s in sel]}")
        log("    라벨별 가짜 행 수: " + ", ".join(f"{LABELS[c]} {cnt[c]}" for c in range(K)))
        rows_s, rows_r = [], []
        pull_b, pull_a, n_r = 0, 0, 0
        for k, (_, b) in enumerate(folds):
            S = sel[k]
            Rk = np.setdiff1d(b, S)
            rows_s.append(f"{(pB2[S] == y[S]).mean():.3f}→{(p2[S] == y[S]).mean():.3f}" if len(S) else "-")
            rows_r.append(f"{(pB2[Rk] == y[Rk]).mean():.3f}→{(p2[Rk] == y[Rk]).mean():.3f}")
            # 주제 끌림: R_k 행 중 게이트 뒤 예측이 같은 프롬프트 가짜 행의 라벨 중 하나인 것
            plabs = {}
            for i in S:
                plabs.setdefault(prompt[i], set()).add(int(lab[i]))
            for i in Rk:
                s = plabs.get(prompt[i], ())
                pull_b += int(pB2[i]) in s
                pull_a += int(p2[i]) in s
            n_r += len(Rk)
        log(f"    게이트 뒤 정확도 BASE→{a}, 가짜 행 S_k (fold 0~4): {rows_s}")
        log(f"    게이트 뒤 정확도 BASE→{a}, 나머지 R_k (fold 0~4): {rows_r}")
        log(f"    주제 끌림 비율 (R_k {n_r}행 중 게이트 뒤 예측이 같은 프롬프트 가짜 행 라벨 중 하나): "
            f"BASE {pull_b / n_r:.4f} → {a} {pull_a / n_r:.4f} ({pull_b} → {pull_a}행)")
        ch = p2 != pB2
        log(f"    바뀐 지문 (게이트 뒤): {int(ch.sum())}개 | 고침 {int((ch & (p2 == y)).sum())}, 망침 {int((ch & (pB2 == y)).sum())}")
        recs = []
        for c in range(K):
            d = (p2[y == c] == c).mean() - (pB2[y == c] == c).mean()
            if abs(d) >= 0.01:
                recs.append(f"{LABELS[c]} {d:+.3f}")
        weak = np.mean([(p2[y == c] == c).mean() - (pB2[y == c] == c).mean() for c in WEAK])
        log(f"    라벨별 recall 변화 (게이트 뒤, |변화| ≥ 0.01): {', '.join(recs) if recs else '없음'}")
        log(f"    약한 셋(claude-fable-5 · glm-5.3 · glm-5.3-flash) 평균 recall 변화 {weak:+.4f}")
        f = NPZ[a]
        log(f"    T_ng BASE {R['BASE']['T']:g} → {a} {R[a]['T']:g} | fit {float(f['fit_min']):.1f}분 "
            f"(fold별 {np.round(f['fold_min'], 1).tolist()}), liblinear 반복 수 {f['n_iter'].tolist()}, "
            f"최대 메모리 {float(f['peak_anon_gb']):.1f}GB")

    # ------------------------------------------------------------ 저장
    np.savez_compressed(OUT / "scores.npz", y=y, ids=z["ids"], fold=fold, arms=np.array(NAMES),
                        **{f"G_{a}": R[a]["G"] for a in NAMES}, **{f"M3lp_{a}": R[a]["lp"] for a in NAMES},
                        **{f"ng_{a}": R[a]["ng"] for a in NAMES}, clusters=cl)
    log(f"\n  저장: {OUT / 'scores.npz'} (군별 게이트 뒤 점수 G_<군>, M3 점수 M3lp_<군>, n-gram OOF ng_<군>)")

    # ------------------------------------------------------------ 5장 조건
    d, lo, hi, P = RES[("P1", "2")]
    c1, c2, c3 = d >= 0.003 - 1e-12, P >= 0.90, POS["P1"] >= 4
    r1, r2 = d <= 0, P < 0.70
    log(f"\n== 4. 판정 기준 (design 5장, 판정은 S2가 합니다) {el()}")
    log(f"  P1 M2 (게이트 뒤 OOF BA) {bas(y, R['P1']['p2']):.4f}, BASE {m2_b:.4f}, Δ {d:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {P:.3f}, "
        f"양수 fold {POS['P1']}/5")
    log(f"  채택 조건: Δ ≥ +0.003 {tf(c1)} | P ≥ 0.90 {tf(c2)} | 양수 fold ≥ 4 {tf(c3)} -> 모두 {tf(c1 and c2 and c3)}")
    log(f"  기각 조건: Δ ≤ 0 {tf(r1)} | P < 0.70 {tf(r2)} -> 하나라도 {tf(r1 or r2)}")
    cand = "채택" if (c1 and c2 and c3) else "기각" if (r1 or r2) else "보류"
    log(f"  결론 후보 (5장 규칙): {cand}")
    log(f"### H8 평가 끝 {el()}")


if __name__ == "__main__":
    main()
