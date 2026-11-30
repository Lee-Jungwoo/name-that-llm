"""실험 12-H5 OOF 평가 (design.md 4장, 5장 R1·R2, 6장 C1·C2·C5, 7장). CPU만, 재학습 없음.

군: V11(DeBERTa = out/v11/H4/ntl_deb_v11h4_oof.npz), C0(같은 VM의 CE 재실행), H5(짝 순위 손실 + KL). n-gram·LoRA는 v10 OOF 그대로.
블렌드·게이트·Sinkhorn은 analysis_v12/H1_blend_w/h1lib.py를 import해서 씁니다(고치지 않음). 기본 lsm = h4_eval.py·노트북 식.
  M0 DeBERTa 단독, M1 블렌드(lora 0.6 / deb 0.2 / ng 0.2), M2 게이트 뒤, SK 게이트 뒤 + Sinkhorn(rho 0.35, OOF 2,699행 전체, 주 지표),
  M3 게이트 뒤 + 점수 중심화 0.5(h4_eval.py와 같은 center_by_cluster, 군집 out/v11/H2/clusters.npy).
bootstrap: h4_eval.py BOOT와 같은 표본(프롬프트 150개 단위 1,000회, rng seed 0).
8쌍 지표: analysis_v12/pair_table/pair_v10_v11.py의 PAIRS·pair_stats를 옮겨 씀(import하면 실행되므로). test 경로(m18)도 같은 파일의
  "v11 test 경로" 정의(군집 중심화 G2 γ(n) = 0.5 + 0.5(n−2)/16 -> 그 파일의 Sinkhorn)를 옮겨 씀.
C3·C4(G2 test 경로 시뮬레이션)는 sim_h5.py가 냅니다.

사용: .venv/bin/python -I -W ignore analysis_v12/H5_pair_rank/h5_eval.py [--h5 <npz>] [--c0 <npz>] [--curve <csv>] [--pref <npz>] [--train-log <log>]
      --selftest: H5 = C0 = V11 OOF (모든 Δ가 정확히 0이어야 함)
"""
import argparse
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "H1_blend_w"))
from h1lib import DEB_PATHS, LABELS, ROOT, W_BASE, Blend, bas, fmt, load_base, load_deb, lsm, sinkhorn_balance  # noqa: E402

DONE, FAIL = "### H5 평가 끝", "### H5 평가 실패"
T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--h5", default=str(ROOT / "out/v12/H5/ntl_deb_v12h5_oof.npz"))
ap.add_argument("--c0", default=str(ROOT / "out/v12/H5/ntl_deb_v12h5c0_oof.npz"))
ap.add_argument("--curve", default=str(ROOT / "out/v12/H5/deb_curve_v12h5.csv"))
ap.add_argument("--pref", default=str(ROOT / "out/v12/H5/ntl_deb_v12h5_pref.npz"))
ap.add_argument("--train-log", default=str(ROOT / "out/v12/H5/v12h5.log"))
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
TOL = 0.0005
K = len(LABELS)
L2I = {l: i for i, l in enumerate(LABELS)}
PAIRS = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
         ("claude-fable-5", "glm-5.3"), ("gpt-5.6-luna", "gpt-5.6-sol"), ("gemini-3.6-flash", "gemini-3.7-flash"),
         ("gpt-5.6-sol", "gpt-5.6-terra"), ("gpt-5.5", "kimi-k3")]  # pair_v10_v11.py
MAIN4 = PAIRS[:4]
OTHER7 = ["gpt-6-astra", "gemini-3.1-pro-preview", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5", "qwen3.8-max"]
V11_REF = dict(M0=0.5972, M1=0.6342, M2=0.6420, SK=0.6446)  # h4_eval.log H4 줄
# 설계 2장 사전 계산(V11 DeBERTa 단독): 짝 수, 짝 정확도, s < 1 비율, s 중앙값, 쌍 AUC
DESIGN_MECH = [(150, 0.673, 0.727, 0.35, 0.627), (150, 0.573, 0.973, 0.09, 0.595), (149, 0.792, 0.503, 1.00, 0.709),
               (149, 0.664, 0.644, 0.61, 0.635), (150, 0.887, 0.220, 2.50, 0.850), (150, 0.913, 0.213, 3.03, 0.861),
               (150, 0.853, 0.280, 1.84, 0.833), (150, 0.913, 0.140, 4.26, 0.911)]


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def main():
    D = load_base()
    y, fold, pid, folds = D["y"], D["fold"], D["pid"], D["folds"]
    N = len(y)
    DEB = {"V11": load_deb(DEB_PATHS["H4"], D)}
    log(f"V11 DeBERTa OOF: {DEB_PATHS['H4']} (읽기만)")
    if args.selftest:
        log("== selftest: H5 = C0 = V11 OOF (모든 Δ가 정확히 0이어야 함)")
        DEB["C0"], DEB["H5"] = DEB["V11"].copy(), DEB["V11"].copy()
    else:
        for name, path in (("C0", args.c0), ("H5", args.h5)):
            DEB[name] = load_deb(path, D)
            z = np.load(path)
            log(f"{name} DeBERTa OOF: {path} | 모양 {DEB[name].shape} | fold는 analysis_v4/oof_v4.npz와 {'같음' if 'fold' in z.files else '(없음)'} | "
                f"수정 시각 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(Path(path).stat().st_mtime))}")
    for name, d in DEB.items():
        assert d.shape == (N, K) and np.isfinite(d).all(), name
    ARMS = list(DEB)
    CL = np.load(ROOT / "out/v11/H2/clusters.npy")
    assert len(CL) == N

    def center_by_cluster(lp, clusters, strength):  # h4_eval.py와 같음
        out = lp.copy()
        for c in np.unique(clusters):
            idx = np.where(clusters == c)[0]
            if 2 <= len(idx) <= 18:
                out[idx] = lp[idx] - strength * lp[idx].mean(0)
        return out

    # pair_v10_v11.py의 test 경로 정의 (군집 중심화 G2 + 그 파일의 Sinkhorn)
    def center_g2(lp):
        out = lp.copy()
        for c in np.unique(CL):
            idx = np.where(CL == c)[0]
            if 2 <= len(idx) <= 18:
                out[idx] = lp[idx] - (0.5 + 0.5 * (len(idx) - 2) / 16) * lp[idx].mean(0)
        return out

    def sinkhorn_pt(lp, rho=0.35, n_iter=10, damping=0.5):
        sm = lambda v: np.exp(v - logsumexp(v, axis=1, keepdims=True))
        target = (1 - rho) * sm(lp).mean(0) + rho / lp.shape[1]
        bias = np.zeros(lp.shape[1])
        for _ in range(n_iter):
            bias += damping * (np.log(target) - np.log(sm(lp + bias).mean(0)))
        return lp + bias

    # ------------------------------------------------------------ 1. 군별 지표
    R, LP = {}, {}
    for a in ARMS:
        b = Blend(D["ng"], D["lora"], DEB[a], y, folds)
        G = b.gate(b.blend(W_BASE))
        LP[(a, "gate")] = G
        LP[(a, "test")] = sinkhorn_pt(center_g2(G))
        R[a] = dict(T=b.T, M0=DEB[a].argmax(1), M1=b.blend(W_BASE).argmax(1), M2=G.argmax(1), SK=sinkhorn_balance(G).argmax(1),
                    M3=center_by_cluster(G, CL, 0.5).argmax(1), nll=float(-b.L["deb"][np.arange(N), y].mean()))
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

    METRICS = [("M0", "M0 DeBERTa 단독"), ("M1", "M1 블렌드"), ("M2", "M2 게이트 뒤"), ("SK", "SK 게이트 뒤 + Sinkhorn (주)"), ("M3", "M3 게이트 + 중심화 0.5")]
    log(f"\n== 1. 군별 OOF BA (n = {N}, 블렌드 {fmt(W_BASE)}, 회사 게이트, 95% 구간은 프롬프트 bootstrap) {el()}")
    for a in ARMS:
        r = R[a]
        log(f"  [{a}] 온도 {r['T']} | DeBERTa OOF NLL(온도 {r['T']['deb']} 뒤) {r['nll']:.4f}")
        for key, lab in METRICS:
            log(f"    {lab:24s} {ci(r[key])} | fold별 " + " / ".join(f"{x:.4f}" for x in per_fold(r[key])))

    log(f"\n== 2. 재현 점검 R1 (V11, h4_eval.log H4 줄, 허용 ±{TOL})")
    r1 = True
    for key, ref in V11_REF.items():
        v = ba(R["V11"][key])
        okk = abs(v - ref) <= TOL
        r1 &= okk
        log(f"  {key}: {v:.4f} (기대 {ref}) {'맞음' if okk else '틀림'}")
    log(f"  R1 -> {'맞음' if r1 else '틀림'}")

    log(f"\n== 3. 요약 표 (OOF BA) {el()}")
    log(f"  {'군':4s} " + " ".join(f"{k:>7s}" for k, _ in METRICS))
    for a in ARMS:
        log(f"  {a:4s} " + " ".join(f"{ba(R[a][k]):7.4f}" for k, _ in METRICS))

    log("\n== 4. 차이: 점 추정 [95% 구간] P(Δ>0) | fold별 Δ | Δ>0 fold 수 (프롬프트 150개 paired bootstrap 1,000회, seed 0)")
    COMPS = [("H5", "V11"), ("H5", "C0"), ("C0", "V11")]
    NUM = {}
    for bn, an in COMPS:
        log(f"  [{bn} − {an}]")
        for key, lab in METRICS:
            q = NUM[(bn, an, key)] = paired(R[bn][key], R[an][key])
            log(f"    {lab:24s}: {q['v']:+.4f} [{q['lo']:+.4f}, {q['hi']:+.4f}] P(Δ>0) {q['p']:.3f} | fold별 "
                + " / ".join(f"{x:+.4f}" for x in q["fd"]) + f" | Δ>0 fold {q['npos']}/5")

    # ------------------------------------------------------------ 5. 8쌍 표
    def pair_stats(p, lp, a, b):  # pair_v10_v11.py와 같음
        ia, ib = L2I[a], L2I[b]
        ab, ba_ = int(((y == ia) & (p == ib)).sum()), int(((y == ib) & (p == ia)).sum())
        ra, rb = (p[y == ia] == ia).mean(), (p[y == ib] == ib).mean()
        m = np.isin(y, [ia, ib])
        auc = roc_auc_score(y[m] == ia, lp[m, ia] - lp[m, ib])
        return ab + ba_, ab, ba_, ra, rb, auc

    PS = {}
    for kind, lab in (("gate", "게이트 뒤"), ("test", "test 경로 m18 (pair_v10_v11.py 'v11 test 경로' 정의)")):
        log(f"\n== 5. 8쌍 표, {lab}: V11 → C0 → H5 {el()}")
        log("| 쌍 | 상호 오답 | A→B / B→A | recall A | recall B | 쌍 AUC |")
        log("|---|---|---|---|---|---|")
        for a, b in PAIRS:
            s = {arm: pair_stats(LP[(arm, kind)].argmax(1), LP[(arm, kind)], a, b) for arm in ARMS}
            PS[(kind, a, b)] = s
            v, c, h = s["V11"], s["C0"], s["H5"]
            log(f"| {a} · {b} | {v[0]} → {c[0]} → {h[0]} ({h[0] - v[0]:+d}) | {v[1]}/{v[2]} → {c[1]}/{c[2]} → {h[1]}/{h[2]} | "
                f"{v[3]:.3f} → {c[3]:.3f} → {h[3]:.3f} | {v[4]:.3f} → {c[4]:.3f} → {h[4]:.3f} | {v[5]:.3f} → {c[5]:.3f} → {h[5]:.3f} ({h[5] - v[5]:+.3f}) |")
        tot = {arm: sum(PS[(kind, a, b)][arm][0] for a, b in PAIRS) for arm in ARMS}
        wrong = {arm: int((LP[(arm, kind)].argmax(1) != y).sum()) for arm in ARMS}
        log(f"쌍 8개 상호 오답 합 {tot['V11']} → {tot['C0']} → {tot['H5']} | 전체 오답 {wrong['V11']} → {wrong['C0']} → {wrong['H5']} | "
            f"전체 BA {ba(LP[('V11', kind)].argmax(1)):.4f} → {ba(LP[('C0', kind)].argmax(1)):.4f} → {ba(LP[('H5', kind)].argmax(1)):.4f}")
        PS[(kind, "tot")], PS[(kind, "wrong")] = tot, wrong

    # R2: V11 줄 = pair_v10_v11.log
    log("\n== 6. 재현 점검 R2 (V11 8쌍 줄 = analysis_v12/pair_table/logs/pair_v10_v11.log, 정확히. 어긋나면 기록만)")
    txt = (ROOT / "analysis_v12/pair_table/logs/pair_v10_v11.log").read_text(encoding="utf-8")
    r2 = {}
    for kind, head in (("gate", "== v10 게이트 뒤 → v11 게이트 뒤"), ("test", "== v10 test 경로 → v11 test 경로")):
        sec = txt.split(head)[1].split("\n== ")[0]
        good = True
        for a, b in PAIRS:
            m = re.search(rf"\| {re.escape(a)} · {re.escape(b)} \| \d+ → (\d+) \([+-]?\d+\) \| \d+/\d+ → (\d+)/(\d+) \| [\d.]+ → ([\d.]+) \| "
                          rf"[\d.]+ → ([\d.]+) \| [\d.]+ → ([\d.]+)", sec)
            s = PS[(kind, a, b)]["V11"]
            mine = (s[0], s[1], s[2], f"{s[3]:.3f}", f"{s[4]:.3f}", f"{s[5]:.3f}")
            ref = (int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4), m.group(5), m.group(6)) if m else None
            same = ref == mine
            good &= same
            if not same:
                log(f"  [{kind}] {a} · {b}: 내 값 {mine} / 로그 {ref} -> 다름")
        mt = re.search(r"쌍 8개 상호 오답 합 \d+ → (\d+) \| 전체 오답 \d+ → (\d+)", sec)
        tot_ok = mt and (int(mt.group(1)), int(mt.group(2))) == (PS[(kind, "tot")]["V11"], PS[(kind, "wrong")]["V11"])
        r2[kind] = good and bool(tot_ok)
        log(f"  [{'게이트 뒤' if kind == 'gate' else 'test 경로'}] 8쌍 줄(상호 오답, A→B/B→A, recall, 쌍 AUC 소수 셋째 자리) "
            f"{'같음' if good else '다름'} | 합 {PS[(kind, 'tot')]['V11']} (로그 {mt.group(1) if mt else None}), 전체 오답 "
            f"{PS[(kind, 'wrong')]['V11']} (로그 {mt.group(2) if mt else None}) -> {'맞음' if r2[kind] else '틀림'}")
    log(f"  R2 (게이트 뒤, 기준: 상호 오답 합 418, 전체 오답 966) -> {'맞음' if r2['gate'] else '틀림'}")

    # ------------------------------------------------------------ 7. 기전 점검
    log(f"\n== 7. 기전 점검 (DeBERTa 단독 OOF, 같은 프롬프트 짝마다 s = (z_a[i] − z_a[j]) − (z_b[i] − z_b[j]), 판정 안 함) {el()}")
    PK = pd.Series(pid).astype(str).values
    where = {(PK[r], int(y[r])): r for r in range(N)}
    plist = sorted(set(PK))
    log("| 쌍 | 짝 수 | 짝 정확도(s>0) V11 → C0 → H5 | s 중앙값 | 평균 softplus(1−s) | s<1 비율 | DeBERTa 단독 쌍 AUC |")
    log("|---|---|---|---|---|---|---|")
    MECH = {}
    for q, (a, b) in enumerate(PAIRS):
        i, j = L2I[a], L2I[b]
        pr_ = [(where[(p, i)], where[(p, j)]) for p in plist if (p, i) in where and (p, j) in where]
        ra, rb = np.array([t[0] for t in pr_]), np.array([t[1] for t in pr_])
        cells = {}
        for arm in ARMS:
            z = DEB[arm].astype(np.float64)
            s = (z[ra, i] - z[ra, j]) - (z[rb, i] - z[rb, j])
            m = np.isin(y, [i, j])
            auc = roc_auc_score(y[m] == i, z[m, i] - z[m, j])
            cells[arm] = (float((s > 0).mean()), float(np.median(s)), float(np.log1p(np.exp(1 - s)).mean()), float((s < 1).mean()), auc)
        MECH[(a, b)] = (len(pr_), cells)
        f = lambda t: " → ".join(f"{cells[arm][t]:.3f}" for arm in ARMS)
        log(f"| {a} · {b} | {len(pr_)} | {f(0)} | " + " → ".join(f"{cells[arm][1]:.2f}" for arm in ARMS) + f" | {f(2)} | {f(3)} | {f(4)} |")
    mech_ok = all(MECH[p][0] == DESIGN_MECH[q][0] and abs(MECH[p][1]["V11"][0] - DESIGN_MECH[q][1]) <= 0.0005 + 1e-9
                  and abs(MECH[p][1]["V11"][3] - DESIGN_MECH[q][2]) <= 0.0005 + 1e-9 and abs(MECH[p][1]["V11"][1] - DESIGN_MECH[q][3]) <= 0.005 + 1e-9
                  and abs(MECH[p][1]["V11"][4] - DESIGN_MECH[q][4]) <= 0.0005 + 1e-9 for q, p in enumerate(PAIRS))
    log(f"  V11 열 = 설계 2장 사전 계산(짝 수, 짝 정확도, s<1 비율, s 중앙값, 쌍 AUC): {'같음' if mech_ok else '다름'}")
    for arm in ARMS:
        n_all = sum(MECH[p][0] for p in PAIRS)
        acc = sum(MECH[p][0] * MECH[p][1][arm][0] for p in PAIRS) / n_all
        acc4 = sum(MECH[p][0] * MECH[p][1][arm][0] for p in MAIN4) / sum(MECH[p][0] for p in MAIN4)
        log(f"  [{arm}] 8쌍 전체 짝 정확도 {acc:.4f} ({n_all}짝) | 주 목표 4쌍 짝 정확도 {acc4:.4f}")

    # ------------------------------------------------------------ 8. 라벨별 recall
    log(f"\n== 8. 라벨별 recall: DeBERTa 단독 | 게이트 뒤 ({' / '.join(ARMS)}) {el()}")
    for k, lname in enumerate(LABELS):
        m = y == k
        rc = lambda pr: (pr[m] == k).mean()
        log(f"  {lname:<24} " + " / ".join(f"{rc(R[a]['M0']):.3f}" for a in ARMS) + " | " + " / ".join(f"{rc(R[a]['M2']):.3f}" for a in ARMS)
            + f" (H5 − V11 게이트 뒤 {rc(R['H5']['M2']) - rc(R['V11']['M2']):+.3f})")
    o7 = [L2I[l] for l in OTHER7]
    mrec = {a: float(np.mean([(R[a]["M2"][y == k] == k).mean() for k in o7])) for a in ARMS}
    log(f"  8쌍에 들지 않는 7개 라벨 {OTHER7} 게이트 뒤 recall 평균: " + " / ".join(f"{a} {mrec[a]:.4f}" for a in ARMS)
        + f" | H5 − V11 {mrec['H5'] - mrec['V11']:+.4f}, H5 − C0 {mrec['H5'] - mrec['C0']:+.4f}")
    for bn, an in COMPS:
        A, B = R[an]["M2"], R[bn]["M2"]
        log(f"  게이트 뒤 {bn} vs {an}: 예측이 바뀐 지문 {(A != B).sum()}개 | 고침 {((A != y) & (B == y)).sum()}개, 망침 {((A == y) & (B != y)).sum()}개")

    # ------------------------------------------------------------ 9. 학습 곡선
    log(f"\n== 9. 학습 곡선과 학습 로그 {el()}")
    if args.selftest or not Path(args.curve).exists():
        log(f"  곡선 없음 ({'selftest' if args.selftest else args.curve})")
    else:
        cv = pd.read_csv(args.curve)
        log(f"  {args.curve} ({len(cv)}줄)")
        order = [f"deb-{a}-fold{k}" for k in range(5) for a in ("c0", "h5")] + ["deb-c0-full", "deb-h5-full"]
        for st in [s for s in order if s in set(cv.stage)]:
            s = cv[cv.stage == st]
            e = s.iloc[-1]
            v = s.dropna(subset=["val_loss"])
            line = (f"  {st}: {int(e.step)}/{int(e.n_steps)}스텝, {e.minutes:.1f}분, 학습 손실 끝 {e.train_loss:.4f}, 건너뜀 {int(e.skipped)}, "
                    f"fp16 overflow {int(e.overflow)}")
            if st.startswith("deb-h5"):
                line += (f" | 끝 이동 평균 CE {e.train_ce:.4f}, 짝 {e.train_pair:.4f}, KL {e.train_kl:.5f}, 학습 짝 정확도 {e.pair_acc:.3f}, λ {e.lam:.3f}")
            log(line)
            if len(v):
                log("      검증 (step: 손실 / BA" + (" / 학습 CE / 짝 / KL / 짝 정확도" if st.startswith("deb-h5") else "") + "): " + "; ".join(
                    f"{int(r.step)}: {r.val_loss:.4f} / {r.val_ba:.4f}"
                    + (f" / {r.train_ce:.3f} / {r.train_pair:.3f} / {r.train_kl:.4f} / {r.pair_acc:.3f}" if st.startswith("deb-h5") else "")
                    for _, r in v.iterrows()))
    if not args.selftest and Path(args.pref).exists():
        pz = np.load(args.pref)
        log("  H5 0스텝 KL(p_ref ‖ Stage 1) (학습 지문 평균): " + ", ".join(
            f"fold {k} {float(pz[f'kl0_{k}']):.5f}" for k in range(5) if f"kl0_{k}" in pz.files)
            + (f", 전체 {float(pz['kl0_full']):.5f}" if "kl0_full" in pz.files else ""))
        for k in range(5):
            if f"rows{k}" in pz.files:
                leak = int((fold[pz[f"rows{k}"]] == k).sum())
                log(f"  R6 p_ref fold {k}: 행 {len(pz[f'rows{k}'])}개, fold {k} 행 {leak}개, fold 밖 행과 같음 "
                    f"{bool(np.array_equal(np.sort(pz[f'rows{k}']), np.where(fold != k)[0]))}")
    if not args.selftest and Path(args.train_log).exists():
        tl = Path(args.train_log).read_text(encoding="utf-8", errors="replace")
        log(f"  학습 로그 {args.train_log}: R5 줄과 짝 수")
        for l in tl.splitlines():
            if re.search(r"fold \d: C0 DeBERTa BA|fold \d: H5 DeBERTa BA|학습 짝 \d+개|v12-H5 짝: |짝 사용|완료: |GPU 메모리|== DEB RUN DONE", l):
                log("    " + l.strip()[:260])

    # ------------------------------------------------------------ 판정 입력
    c1 = NUM[("H5", "V11", "SK")]
    c2 = NUM[("H5", "C0", "SK")]
    red = {(a, b): PS[("gate", a, b)]["H5"][0] < PS[("gate", a, b)]["V11"][0] for a, b in MAIN4}
    n5 = sum(red.values())
    log(f"\n== 판정 입력 (design 6장, 실행 전 고정. 판정은 S2){' — selftest' if args.selftest else ''} {el()}")
    log(f"  C1 Δ_SK(H5 − V11) {c1['v']:+.4f} ({c1['v']:+.6f}) (기준 ≥ +0.0030) -> {tf(c1['v'] >= 0.0030 - 1e-12)} | "
        f"P(Δ>0) {c1['p']:.3f} (기준 ≥ 0.90) -> {tf(c1['p'] >= 0.90)} | Δ>0 fold {c1['npos']}/5 (기준 ≥ 4) -> {tf(c1['npos'] >= 4)} "
        f"| 95% 구간 [{c1['lo']:+.4f}, {c1['hi']:+.4f}] | C1 -> {tf(c1['v'] >= 0.0030 - 1e-12 and c1['p'] >= 0.90 and c1['npos'] >= 4)}")
    log(f"  C2 Δ_SK(H5 − C0) {c2['v']:+.4f} ({c2['v']:+.6f}) (기준 > 0) -> {tf(c2['v'] > 0)} | P(Δ>0) {c2['p']:.3f}, Δ>0 fold {c2['npos']}/5")
    log(f"  C5 주 목표 쌍 4개 중 게이트 뒤 상호 오답이 V11보다 줄어든 쌍 {n5}/4 (기준 ≥ 3) -> {tf(n5 >= 3)} | "
        + ", ".join(f"{a}·{b} {PS[('gate', a, b)]['V11'][0]} → {PS[('gate', a, b)]['H5'][0]}" for a, b in MAIN4))
    log("  C3·C4: sim_h5.log '판정 입력' 줄")
    log(f"  (기각 규칙) Δ_SK(H5 − V11) ≤ 0 -> {tf(c1['v'] <= 0)} | Δ_SK(H5 − C0) ≤ 0 -> {tf(c2['v'] <= 0)} | (C3의 Δ̄ < −0.0020은 sim_h5.log)")
    log(f"  재현 점검: R1 {'맞음' if r1 else '틀림'}, R2 {'맞음' if r2['gate'] else '틀림'} (test 경로 표 {'같음' if r2['test'] else '다름'}, 기록만)")
    if args.selftest:
        zero = all(abs(NUM[k]["v"]) == 0 and all(x == 0 for x in NUM[k]["fd"]) for k in NUM) \
            and all(PS[(kind, a, b)]["H5"] == PS[(kind, a, b)]["V11"] == PS[(kind, a, b)]["C0"] for kind in ("gate", "test") for a, b in PAIRS)
        log(f"  selftest: 모든 Δ(점 추정·fold별)와 8쌍 표가 정확히 0 / 같음 -> {'맞음' if zero else '틀림'}")
        if not (zero and r1):
            log(f"{FAIL}: selftest 어긋남")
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
