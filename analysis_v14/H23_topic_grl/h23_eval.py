"""실험 14-H23 OOF 평가 (design.md 6.2 지표, 6.3 R1·R2, 7장 C1·C4·C5 입력). CPU만, 재학습 없음. 대회 지문 원문은 출력하지 않습니다.
(analysis_v12/H9_clean_pool_s1b/h9_eval.py를 복사해 군·판정 입력·학습 기록 절을 바꾸고, 주제 탐침·D4P 판 절을 더했습니다.)

군: V11(DeBERTa = out/v11/H4/ntl_deb_v11h4_oof.npz), C0h5(out/v12/H5/ntl_deb_v12h5c0_oof.npz, H4 Stage 1b에서 Stage 2만 재실행),
    H23(H4 Stage 1b + GRL 주제 헤드 -> Stage 2, fold 0은 P0b), H23r(H23 Stage 1b에서 Stage 2 fold만 다시). n-gram·LoRA는 v10 OOF 그대로.
블렌드·게이트·Sinkhorn은 analysis_v12/H1_blend_w/h1lib.py를 import해서 씁니다(고치지 않음).
  M0 DeBERTa 단독, M1 블렌드(lora 0.6 / deb 0.2 / ng 0.2), M2 게이트 뒤, SK 게이트 뒤 + Sinkhorn(rho 0.35, OOF 2,699행 전체, 주 지표),
  M3 게이트 뒤 + 점수 중심화 0.5(h4_eval.py와 같은 center_by_cluster, 군집 out/v11/H2/clusters.npy), NG nested 게이트(h1lib Blend.nested).
bootstrap: h4_eval.py BOOT와 같은 표본(프롬프트 150개 단위 1,000회, rng seed 0).
8쌍 지표: analysis_v12/pair_table/pair_v10_v11.py의 PAIRS·pair_stats를 옮겨 씀. test 경로(m18)도 같은 파일의 "v11 test 경로" 정의.
주제 탐침(6.2): A1(K8, 프롬프트 그룹 5 fold, 우연 수준 포함)과 A3 T를 H23 OOF 로짓으로 (p0a_eval.py 함수, H4 OOF 대비).
D4P 판(6.2, 보고만): analysis_v14/H19_pair_wide/h19lib.py C4(D4P 4쌍 고정, nested T, β 0.5)를 게이트 출력만 군마다 바꿔 계산(SK만).
C2·C3(G2 test 경로 시뮬레이션)는 sim_h23.py가 냅니다. 판정 입력은 out/v14/H23/h23_eval.json에도 씁니다.

사용: .venv/bin/python -I -W ignore analysis_v14/H23_topic_grl/h23_eval.py [--h23 <npz>] [--h23r <npz>] [--c0 <npz>]
      --selftest: H23 = H23r = V11 OOF (Δ(H23 − V11), Δ(H23r − V11), Δ(H23 − H23r)가 정확히 0이어야 함)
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
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "analysis_v12" / "H1_blend_w"))
sys.path.insert(0, str(HERE.parent / "H19_pair_wide"))
sys.path.insert(0, str(HERE))
from h1lib import DEB_PATHS, LABELS, ROOT, W_BASE, Blend, bas, fmt, load_base, load_deb, lsm, sinkhorn_balance  # noqa: E402

DONE, FAIL = "### H23 평가 끝", "### H23 평가 실패"
T0 = time.time()
D9 = ROOT / "out/v14/H23"
ap = argparse.ArgumentParser()
ap.add_argument("--h23", default=str(D9 / "main/ntl_deb_v14h23_oof.npz"))
ap.add_argument("--h23r", default=str(D9 / "main/h23r/ntl_deb_v14h23r_oof.npz"))
ap.add_argument("--c0", default=str(ROOT / "out/v12/H5/ntl_deb_v12h5c0_oof.npz"))
ap.add_argument("--curve-p0b", default=str(D9 / "p0b/deb_curve_v14h23.csv"))
ap.add_argument("--topic-log", default=str(D9 / "p0b/deb_topic_v14h23.csv"))
ap.add_argument("--curve", default=str(D9 / "main/deb_curve_v14h23.csv"))
ap.add_argument("--curve-r", default=str(D9 / "main/h23r/deb_curve_v14h23r.csv"))
ap.add_argument("--curve-h4", default=str(ROOT / "analysis_v11/H4_deb_stage1_ep2/logs/deb_curve_v11h4.csv"))
ap.add_argument("--train-log", default=str(D9 / "main/h23_h23_stage2.log"))
ap.add_argument("--train-log-r", default=str(D9 / "main/h23r/h23_h23r_stage2.log"))
ap.add_argument("--json", default=str(D9 / "h23_eval.json"))
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
if args.selftest and args.json == str(D9 / "h23_eval.json"):
    args.json = str(D9 / "selftest/h23_eval_selftest.json")
TOL = 0.0005
K = len(LABELS)
L2I = {l: i for i, l in enumerate(LABELS)}
PAIRS = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
         ("claude-fable-5", "glm-5.3"), ("gpt-5.6-luna", "gpt-5.6-sol"), ("gemini-3.6-flash", "gemini-3.7-flash"),
         ("gpt-5.6-sol", "gpt-5.6-terra"), ("gpt-5.5", "kimi-k3")]  # pair_v10_v11.py
TARGET3 = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("gpt-5.5", "kimi-k3")]
SUB2 = [("claude-fable-5", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3")]
V11_REF = dict(M0=0.5972, M1=0.6342, M2=0.6420, SK=0.6446)  # R1: h4_eval.log H4 줄
C0H5_REF = dict(M0=0.6039, M2=0.6431, SK=0.6446)            # R2: v12-H5 result.md
V11_FOLD_M0 = [0.6019, 0.5889, 0.6056, 0.5899, 0.6000]       # V11 Stage 2 fold별 BA (v12-H9 설계 7장)
V11_D4P_SK = 0.6468                                           # 설계 6.2 "V11 + D4P(SK 0.6468 근처)"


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
    DEB["C0h5"] = load_deb(args.c0, D)
    log(f"C0h5 DeBERTa OOF: {args.c0} (읽기만)")
    if args.selftest:
        log("== selftest: H23 = H23r = V11 OOF (Δ(H23 − V11)가 정확히 0이어야 함)")
        DEB["H23"], DEB["H23r"] = DEB["V11"].copy(), DEB["V11"].copy()
    else:
        for name, path in (("H23", args.h23), ("H23r", args.h23r)):
            DEB[name] = load_deb(path, D)
            z = np.load(path)
            ref = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
            log(f"{name} DeBERTa OOF: {path} | 모양 {DEB[name].shape} | 키 {sorted(z.files)} | fold가 커널 분할과 "
                f"{'같음' if 'fold' in z.files and (z['fold'] == ref['fold']).all() else '다름/없음'} | "
                f"수정 시각 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(Path(path).stat().st_mtime))}")
    for name, d in DEB.items():
        assert d.shape == (N, K) and np.isfinite(d).all(), name
    ARMS = list(DEB)  # V11, C0h5, H23, H23r
    CL = np.load(ROOT / "out/v11/H2/clusters.npy")
    assert len(CL) == N

    def center_by_cluster(lp, clusters, strength):  # h4_eval.py와 같음
        out = lp.copy()
        for c in np.unique(clusters):
            idx = np.where(clusters == c)[0]
            if 2 <= len(idx) <= 18:
                out[idx] = lp[idx] - strength * lp[idx].mean(0)
        return out

    def center_g2(lp):  # pair_v10_v11.py의 test 경로 정의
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
        picks, nlp = b.nested()
        R[a] = dict(T=b.T, M0=DEB[a].argmax(1), M1=b.blend(W_BASE).argmax(1), M2=G.argmax(1), SK=sinkhorn_balance(G).argmax(1),
                    M3=center_by_cluster(G, CL, 0.5).argmax(1), NG=b.gate(nlp).argmax(1), picks=picks,
                    nll=float(-b.L["deb"][np.arange(N), y].mean()))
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

    METRICS = [("M0", "M0 DeBERTa 단독"), ("M1", "M1 블렌드"), ("M2", "M2 게이트 뒤"), ("SK", "SK 게이트 뒤 + Sinkhorn (주)"),
               ("M3", "M3 게이트 + 중심화 0.5"), ("NG", "nested 게이트")]
    log(f"\n== 1. 군별 OOF BA (n = {N}, 블렌드 {fmt(W_BASE)}, 회사 게이트, 95% 구간은 프롬프트 bootstrap) {el()}")
    for a in ARMS:
        r = R[a]
        log(f"  [{a}] 온도 {r['T']} | DeBERTa OOF NLL(온도 {r['T']['deb']} 뒤) {r['nll']:.4f} | nested 고른 GRID 번호 {r['picks']}")
        for key, lab in METRICS:
            log(f"    {lab:24s} {ci(r[key])} | fold별 " + " / ".join(f"{x:.4f}" for x in per_fold(r[key])))

    log(f"\n== 2. 재현 점검 R1 (V11, h4_eval.log H4 줄) / R2 (C0h5, v12-H5 result.md), 허용 ±{TOL}")
    r1 = r2c = True
    for key, ref in V11_REF.items():
        v = ba(R["V11"][key])
        okk = abs(v - ref) <= TOL
        r1 &= okk
        log(f"  R1 V11 {key}: {v:.4f} (기대 {ref}) {'맞음' if okk else '틀림'}")
    for key, ref in C0H5_REF.items():
        v = ba(R["C0h5"][key])
        okk = abs(v - ref) <= TOL
        r2c &= okk
        log(f"  R2 C0h5 {key}: {v:.4f} (기대 {ref}) {'맞음' if okk else '틀림'}")
    log(f"  R1 -> {'맞음' if r1 else '틀림'} | R2 -> {'맞음' if r2c else '틀림'}")
    log("  V11 Stage 2 fold별 DeBERTa 단독 BA: " + " / ".join(f"{x:.4f}" for x in per_fold(R["V11"]["M0"]))
        + f" (설계 7장 {' / '.join(f'{x:.4f}' for x in V11_FOLD_M0)})")

    log(f"\n== 3. 요약 표 (OOF BA) {el()}")
    log("| 군 | " + " | ".join(k for k, _ in METRICS) + " |")
    log("|---|" + "---:|" * len(METRICS))
    for a in ARMS:
        log(f"| {a} | " + " | ".join(f"{ba(R[a][k]):.4f}" for k, _ in METRICS) + " |")

    log("\n== 4. 차이: 점 추정 [95% 구간] P(Δ>0) | fold별 Δ | Δ>0 fold 수 (프롬프트 150개 paired bootstrap 1,000회, seed 0)")
    COMPS = [("H23", "V11"), ("H23", "C0h5"), ("H23r", "V11"), ("H23", "H23r"), ("C0h5", "V11")]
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
    arr = " → ".join(ARMS)
    for kind, lab in (("gate", "게이트 뒤"), ("test", "test 경로 m18 (pair_v10_v11.py 'v11 test 경로' 정의)")):
        log(f"\n== 5. 8쌍 표, {lab}: {arr} {el()}")
        log("| 쌍 | 역할 | 상호 오답 | A→B / B→A | recall A | recall B | 쌍 AUC |")
        log("|---|---|---|---|---|---|---|")
        for a, b in PAIRS:
            s = {arm: pair_stats(LP[(arm, kind)].argmax(1), LP[(arm, kind)], a, b) for arm in ARMS}
            PS[(kind, a, b)] = s
            role = "**목표**" if (a, b) in TARGET3 else "**부 지표**" if (a, b) in SUB2 else ""
            j = lambda t, f: " → ".join(f.format(s[arm][t]) for arm in ARMS)
            log(f"| {a} · {b} | {role} | {j(0, '{}')} ({s['H23'][0] - s['V11'][0]:+d}) | "
                + " → ".join(f"{s[arm][1]}/{s[arm][2]}" for arm in ARMS)
                + f" | {j(3, '{:.3f}')} | {j(4, '{:.3f}')} | {j(5, '{:.3f}')} ({s['H23'][5] - s['V11'][5]:+.3f}) |")
        tot = {arm: sum(PS[(kind, a, b)][arm][0] for a, b in PAIRS) for arm in ARMS}
        wrong = {arm: int((LP[(arm, kind)].argmax(1) != y).sum()) for arm in ARMS}
        log(f"쌍 8개 상호 오답 합 {' → '.join(str(tot[a]) for a in ARMS)} | 전체 오답 {' → '.join(str(wrong[a]) for a in ARMS)} | "
            f"전체 BA {' → '.join(f'{ba(LP[(a, kind)].argmax(1)):.4f}' for a in ARMS)}")
        PS[(kind, "tot")], PS[(kind, "wrong")] = tot, wrong

    log("\n== 6. 재현 점검 R3 (V11 8쌍 줄 = analysis_v12/pair_table/logs/pair_v10_v11.log, 정확히)")
    txt = (ROOT / "analysis_v12/pair_table/logs/pair_v10_v11.log").read_text(encoding="utf-8")
    r3 = {}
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
        r3[kind] = good and bool(tot_ok)
        log(f"  [{'게이트 뒤' if kind == 'gate' else 'test 경로'}] 8쌍 줄 {'같음' if good else '다름'} | 합 {PS[(kind, 'tot')]['V11']} "
            f"(로그 {mt.group(1) if mt else None}), 전체 오답 {PS[(kind, 'wrong')]['V11']} (로그 {mt.group(2) if mt else None}) -> {'맞음' if r3[kind] else '틀림'}")
    log(f"  R3 (게이트 뒤, 기준: 상호 오답 합 418, 전체 오답 966) -> {'맞음' if r3['gate'] else '틀림'}")

    # ------------------------------------------------------------ 7. 목표 쌍 DeBERTa 단독 (v12-H5 기전 점검과 같은 정의)
    log(f"\n== 7. 목표 3쌍 + 부 지표 2쌍, DeBERTa 단독 OOF: 같은 프롬프트 짝 정확도(s = (z_a[i] − z_a[j]) − (z_b[i] − z_b[j]) > 0), "
        f"쌍 AUC ({arr}) {el()}")
    PK = pd.Series(pid).astype(str).values
    where = {(PK[r], int(y[r])): r for r in range(N)}
    plist = sorted(set(PK))
    log("| 쌍 | 역할 | 짝 수 | 짝 정확도 | DeBERTa 단독 쌍 AUC | DeBERTa 단독 recall A | recall B |")
    log("|---|---|---|---|---|---|---|")
    for a, b in TARGET3 + SUB2:
        i, j = L2I[a], L2I[b]
        pr_ = [(where[(p, i)], where[(p, j)]) for p in plist if (p, i) in where and (p, j) in where]
        ra, rb = np.array([t[0] for t in pr_]), np.array([t[1] for t in pr_])
        acc, auc, rca, rcb = [], [], [], []
        for arm in ARMS:
            z = DEB[arm].astype(np.float64)
            s = (z[ra, i] - z[ra, j]) - (z[rb, i] - z[rb, j])
            m = np.isin(y, [i, j])
            acc.append(float((s > 0).mean()))
            auc.append(roc_auc_score(y[m] == i, z[m, i] - z[m, j]))
            rca.append((R[arm]["M0"][y == i] == i).mean())
            rcb.append((R[arm]["M0"][y == j] == j).mean())
        f = lambda v: " → ".join(f"{x:.3f}" for x in v)
        log(f"| {a} · {b} | {'목표' if (a, b) in TARGET3 else '부 지표'} | {len(pr_)} | {f(acc)} | {f(auc)} | {f(rca)} | {f(rcb)} |")

    # ------------------------------------------------------------ 8. 라벨별 recall
    log(f"\n== 8. 라벨별 recall: DeBERTa 단독 | 게이트 뒤 ({' / '.join(ARMS)}) {el()}")
    rc = lambda pr, k: float((pr[y == k] == k).mean())
    for k, lname in enumerate(LABELS):
        log(f"  {lname:<24} " + " / ".join(f"{rc(R[a]['M0'], k):.3f}" for a in ARMS) + " | "
            + " / ".join(f"{rc(R[a]['M2'], k):.3f}" for a in ARMS)
            + f" (H23 − V11 단독 {rc(R['H23']['M0'], k) - rc(R['V11']['M0'], k):+.3f}, 게이트 뒤 {rc(R['H23']['M2'], k) - rc(R['V11']['M2'], k):+.3f})")
    for bn, an in COMPS:
        A, B = R[an]["M2"], R[bn]["M2"]
        log(f"  게이트 뒤 {bn} vs {an}: 예측이 바뀐 지문 {(A != B).sum()}개 | 고침 {((A != y) & (B == y)).sum()}개, 망침 {((A == y) & (B != y)).sum()}개")
        A, B = R[an]["SK"], R[bn]["SK"]
        log(f"  SK {bn} vs {an}: 예측이 바뀐 지문 {(A != B).sum()}개 | 고침 {((A != y) & (B == y)).sum()}개, 망침 {((A == y) & (B != y)).sum()}개")

    # ------------------------------------------------------------ 9. 학습 곡선·로그
    log(f"\n== 9. 학습 곡선과 학습 로그 (Stage 1b 점검 R5는 P0b: logs/p0b_eval.log) {el()}")
    if args.selftest:
        log("  selftest: 곡선·학습 로그 없음")
    else:
        h4c = pd.read_csv(args.curve_h4)
        h4s = h4c[h4c.stage == "deb-stage1"].dropna(subset=["val_loss"])
        for nm, path in (("H23 (P0b: Stage 1b + fold 0)", args.curve_p0b), ("H23 (본 학습: fold 1~4 + 전체)", args.curve),
                         ("H23r", args.curve_r)):
            if not Path(path).exists():
                log(f"  [{nm}] 곡선 없음 ({path})")
                continue
            cv = pd.read_csv(path)
            log(f"  [{nm}] {path} ({len(cv)}줄)")
            for st in [s_ for s_ in ["deb-stage1"] + [f"deb-stage2-fold{k}" for k in range(5)] + ["deb-stage2-full"] if s_ in set(cv.stage)]:
                s_ = cv[cv.stage == st]
                e = s_.iloc[-1]
                v = s_.dropna(subset=["val_loss"])
                log(f"    {st}: {int(e.step)}/{int(e.n_steps)}스텝, {e.minutes:.1f}분, 학습 손실 끝 {e.train_loss:.4f}, 건너뜀 {int(e.skipped)}, "
                    f"fp16 overflow {int(e.overflow)}")
                if len(v):
                    log("      검증 (step: 손실 / BA): " + "; ".join(f"{int(r.step)}: {r.val_loss:.4f} / {r.val_ba:.4f}" for _, r in v.iterrows()))
                if st == "deb-stage1" and len(v):
                    v0, ve, he = v.iloc[0], v.iloc[-1], h4s.iloc[-1]
                    log(f"      0스텝 {v0.val_loss:.4f} / {v0.val_ba:.4f} (H4 0스텝 {h4s.iloc[0].val_loss:.4f} / {h4s.iloc[0].val_ba:.4f}) | "
                        f"끝 {ve.val_loss:.4f} / {ve.val_ba:.4f} (H4 끝 {he.val_loss:.4f} / {he.val_ba:.4f}, 차이 {ve.val_loss - he.val_loss:+.4f} / "
                        f"{ve.val_ba - he.val_ba:+.4f})")
        if Path(args.topic_log).exists():
            tl = pd.read_csv(args.topic_log)
            log(f"  주제 헤드 기록 {args.topic_log} (step: 라벨 손실 / 주제 손실 / 주제 헤드 학습 정확도 / λ / overflow): "
                + "; ".join(f"{int(r.step)}: {r.label_loss:.3f} / {r.topic_loss:.3f} / {r.topic_acc:.3f} / {r.lam:.4f} / {int(r.overflow)}"
                            for _, r in tl.iloc[::5].iterrows())
                + f" | 끝 {int(tl.step.iloc[-1])}: {tl.label_loss.iloc[-1]:.3f} / {tl.topic_loss.iloc[-1]:.3f} / {tl.topic_acc.iloc[-1]:.3f} / "
                  f"{tl.lam.iloc[-1]:.4f}")
        log("  Stage 2 fold별 DeBERTa 단독 BA: " + " | ".join(f"{a} " + " / ".join(f"{x:.4f}" for x in per_fold(R[a]["M0"])) for a in ARMS))
        for nm, path in (("H23", args.train_log), ("H23r", args.train_log_r)):
            if not Path(path).exists():
                log(f"  [{nm}] 학습 로그 없음 ({path})")
                continue
            tr = Path(path).read_text(encoding="utf-8", errors="replace")
            log(f"  [{nm}] 학습 로그 {path}")
            for l in tr.splitlines():
                if re.search(r"시작 가중치:|Stage 1b 없음|저장된 DeBERTa Stage 1 가중치|Kaggle 커널 분할\(oof_v4 fold\)과 같은가|이어 하기: 이미 끝난 fold|"
                             r"Stage 1 fold 0 BA|fold \d: DeBERTa BA|DeBERTa OOF BA|deb_skip_full|GPU 메모리|== H23", l):
                    log("    " + l.strip()[:260])
            mf = re.findall(r"Kaggle 커널 분할\(oof_v4 fold\)과 같은가: (True|False)", tr)
            mfs = re.findall(r"fold별 검증 행 수: (\[[\d, ]+\])", tr)
            okf = bool(mfs) and all(x == "[540, 540, 540, 539, 540]" for x in mfs)  # oof_v4 fold를 씀 (StratifiedGroupKFold 같음 여부 mf는 기록만)
            log(f"    StratifiedGroupKFold가 oof_v4 fold와 같은가(기록): {mf}")
            extra = ""
            if nm == "H23r":
                extra = f", Stage 1b 건너뜀 {'맞음' if '[deb-stage1]' not in tr and 'Stage 1b 없음' in tr else '틀림'}"
            else:
                extra = f", fold 0은 P0b 부분 파일 {'맞음' if '이미 끝난 fold [0]' in tr else '틀림'}"
            log(f"    -> fold = oof_v4 fold(커널 분할) {'맞음' if okf else '틀림'}{extra}")

    # ------------------------------------------------------------ 10. 주제 탐침 (6.2: B4 (a)·(c)를 OOF 로짓으로)
    log(f"\n== 10. 주제 탐침: OOF 로짓으로 A1(K8 탐침, 우연 수준)과 A3 T (H4 OOF = V11 대비) {el()}")
    import p0a_eval as pa
    import topic_build as tb
    train = tb.load_train()
    tt = pd.read_csv(D9 / "topic/train_topic.csv")
    assert (train["id"].astype(str).values == D["ids"]).all() and (tt["id"].astype(str).values == D["ids"]).all()
    pids = sorted(train.prompt_id.astype(str).unique())
    row_pidx = train.prompt_id.astype(str).map(dict(zip(pids, range(len(pids))))).values
    p_c8 = np.zeros(len(pids), dtype=np.int64)
    p_c64 = np.zeros(len(pids), dtype=np.int64)
    p_c8[row_pidx], p_c64[row_pidx] = tt.c8.values, tt.c64.values
    gfolds = list(pa.GroupKFold(5).split(train, groups=row_pidx))
    pool = tb.load_s1b_pool(train, check_h8=False)
    pt = pd.read_parquet(D9 / "topic/pool_topic.parquet")
    assert (pt["id"].astype(str).values == pool["id"].values).all()
    tab = np.ones((tb.K64, K))
    np.add.at(tab, (pt.c64.values.astype(np.int64), pool.y.values), 1)
    ql = np.bincount(pool.y.values, minlength=K) + 1.0
    u = np.log(tab / tab.sum(1, keepdims=True)) - np.log(ql / ql.sum())[None, :]
    del pool
    TOPIC = {}
    probe_arms = ["V11", "H23"] if args.selftest else ["V11", "H23", "H23r", "C0h5"]
    for a in probe_arms:
        TOPIC[a] = dict(A1=pa.probe_with_chance(f"A1 {a} OOF 로짓 → K8", pa.center(DEB[a].astype(np.float64)), p_c8, row_pidx, gfolds,
                                                pa.N_PERM_A1),
                        A3=pa.a3(f"{a} OOF 로짓", DEB[a].astype(np.float64), u, p_c64, row_pidx))
    log("  | 군 | A1 탐침 정확도 | 우연 수준 | 비율 | A3 T | z |")
    log("  |---|---:|---:|---:|---:|---:|")
    for a in probe_arms:
        t1, t3 = TOPIC[a]["A1"], TOPIC[a]["A3"]
        log(f"  | {a} | {t1['acc']:.4f} | {t1['chance']:.4f} | {t1['ratio']:.3f} | {t3['T']:.5f} | {t3['z']:.2f} |")

    # ------------------------------------------------------------ 11. D4P 판 (보고만)
    log(f"\n== 11. D4P와 함께 쓴 판 (h19lib C4: 4쌍 고정, nested T, β 0.5, z = v4 4B 로짓; 군마다 게이트 출력만 바꿈, SK만) {el()}")
    from h19lib import BETA, C4_LIST, Selector, nested_lists, redistribute_nested
    v4f = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    assert (v4f["y"] == y).all() and (v4f["fold"] == fold).all()
    v4 = v4f["lora_oof"]
    D4P = {}
    for a in ARMS:
        G = LP[(a, "gate")]
        sel = Selector(G, sinkhorn_balance(G).argmax(1), v4, y)
        G4 = redistribute_nested(G, v4, fold, nested_lists(sel, fold, pairs=C4_LIST), BETA)
        D4P[a] = sinkhorn_balance(G4).argmax(1)
    log(f"  V11 + D4P SK {ba(D4P['V11']):.4f} (설계 6.2 '0.6468 근처') | V11 SK {ba(R['V11']['SK']):.4f} -> D4P 이득 {ba(D4P['V11']) - ba(R['V11']['SK']):+.4f}")
    for a in ARMS:
        if a == "V11":
            continue
        q = paired(D4P[a], D4P["V11"])
        log(f"  {a} + D4P SK {ba(D4P[a]):.4f} | Δ({a} + D4P − V11 + D4P) {q['v']:+.4f} [{q['lo']:+.4f}, {q['hi']:+.4f}] P(Δ>0) {q['p']:.3f} | "
            f"fold별 " + " / ".join(f"{x:+.4f}" for x in q["fd"]) + f" | Δ>0 fold {q['npos']}/5")
        NUM[(a + "+D4P", "V11+D4P", "SK")] = q
    log("  (D4P 판의 G2 test 경로는 계산하지 않음: sim_h23.py는 D4P 없는 군만)")

    # ------------------------------------------------------------ 판정 입력
    c1 = NUM[("H23", "V11", "SK")]
    c4 = NUM[("H23", "C0h5", "SK")]
    c5 = NUM[("H23r", "V11", "SK")]
    c1ok = c1["v"] >= 0.0040 - 1e-12 and c1["p"] >= 0.90 and c1["npos"] >= 4
    log(f"\n== 판정 입력 (design 7장, 실행 전 고정. 판정은 S2){' — selftest' if args.selftest else ''} {el()}")
    log(f"  C1 Δ_SK(H23 − V11) {c1['v']:+.4f} ({c1['v']:+.6f}) (기준 ≥ +0.0040) -> {tf(c1['v'] >= 0.0040 - 1e-12)} | "
        f"P(Δ>0) {c1['p']:.3f} (기준 ≥ 0.90) -> {tf(c1['p'] >= 0.90)} | Δ>0 fold {c1['npos']}/5 (기준 ≥ 4) -> {tf(c1['npos'] >= 4)} "
        f"| 95% 구간 [{c1['lo']:+.4f}, {c1['hi']:+.4f}] | C1 -> {tf(c1ok)}")
    log("  C2·C3: sim_h23.log '판정 입력' 줄")
    log(f"  C4 Δ_SK(H23 − C0h5) {c4['v']:+.4f} ({c4['v']:+.6f}) (기준 ≥ +0.0040) -> {tf(c4['v'] >= 0.0040 - 1e-12)} | P(Δ>0) {c4['p']:.3f}, "
        f"Δ>0 fold {c4['npos']}/5, 95% 구간 [{c4['lo']:+.4f}, {c4['hi']:+.4f}]")
    h23r_ok = args.selftest or Path(args.h23r).exists()
    log(f"  C5 Δ_SK(H23r − V11) {c5['v']:+.4f} ({c5['v']:+.6f}) (기준 > 0) -> {tf(c5['v'] > 0)} | P(Δ>0) {c5['p']:.3f}, Δ>0 fold {c5['npos']}/5, "
        f"95% 구간 [{c5['lo']:+.4f}, {c5['hi']:+.4f}]" + ("" if h23r_ok else " (H23r 없음: C5 볼 수 없음 -> 최대 보류)"))
    log(f"  (기각 규칙) Δ_SK(H23 − V11) ≤ 0 -> {tf(c1['v'] <= 0)} | Δ_SK(H23 − C0h5) ≤ 0 -> {tf(c4['v'] <= 0)} | (C2의 Δ̄ < −0.0020은 sim_h23.log)")
    log(f"  재현 점검: R1 {'맞음' if r1 else '틀림'}, R2 {'맞음' if r2c else '틀림'} | 8쌍 V11 줄 = pair_v10_v11.log: 게이트 뒤 "
        f"{'같음' if r3['gate'] else '다름'}, test 경로 {'같음' if r3['test'] else '다름'} (기록만)")
    out = dict(C1=dict(delta=c1["v"], lo=c1["lo"], hi=c1["hi"], p=c1["p"], npos=c1["npos"], fold_delta=c1["fd"], ok=bool(c1ok)),
               C4=dict(delta=c4["v"], lo=c4["lo"], hi=c4["hi"], p=c4["p"], npos=c4["npos"], fold_delta=c4["fd"], ok=bool(c4["v"] >= 0.0040 - 1e-12)),
               C5=dict(delta=c5["v"], lo=c5["lo"], hi=c5["hi"], p=c5["p"], npos=c5["npos"], fold_delta=c5["fd"], ok=bool(c5["v"] > 0)),
               reject=dict(h23_v11_le0=bool(c1["v"] <= 0), h23_c0h5_le0=bool(c4["v"] <= 0)),
               ba={a: {k: ba(R[a][k]) for k, _ in METRICS} for a in ARMS},
               d4p={a: ba(D4P[a]) for a in ARMS},
               topic={a: dict(A1_acc=TOPIC[a]["A1"]["acc"], A1_chance=TOPIC[a]["A1"]["chance"], A3_T=TOPIC[a]["A3"]["T"], A3_z=TOPIC[a]["A3"]["z"])
                      for a in TOPIC},
               R1=bool(r1), R2=bool(r2c), selftest=bool(args.selftest), sim="sim_h23.log (C2, C3)")
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    log(f"  저장 {args.json}")
    if args.selftest:
        zero_keys = [k for k in NUM if k[:2] in (("H23", "V11"), ("H23r", "V11"), ("H23", "H23r"), ("H23+D4P", "V11+D4P"), ("H23r+D4P", "V11+D4P"))]
        zero = all(abs(NUM[k]["v"]) == 0 and all(x == 0 for x in NUM[k]["fd"]) for k in zero_keys) \
            and all(PS[(kind, a, b)]["H23"] == PS[(kind, a, b)]["V11"] == PS[(kind, a, b)]["H23r"] for kind in ("gate", "test") for a, b in PAIRS) \
            and TOPIC["H23"]["A1"]["acc"] == TOPIC["V11"]["A1"]["acc"] and TOPIC["H23"]["A3"]["T"] == TOPIC["V11"]["A3"]["T"]
        log(f"  selftest: Δ(H23 − V11)·Δ(H23r − V11)·Δ(H23 − H23r)·D4P 판 Δ(점 추정·fold별), 8쌍 표, 주제 탐침이 정확히 0 / 같음 -> "
            f"{'맞음' if zero else '틀림'}")
        if not (zero and r1 and r2c and r3["gate"]):
            log(f"{FAIL}: selftest 어긋남")
            sys.exit(2)
    if not (r1 and r2c):
        log(f"{FAIL}: R1 또는 R2 어긋남")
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
