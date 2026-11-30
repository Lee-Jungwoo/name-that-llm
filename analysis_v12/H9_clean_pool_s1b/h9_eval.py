"""실험 12-H9 OOF 평가 (design.md 4장, 5장 R1·R2·R3·D4, 6장 C1·C2·C3·C6·C7, 7장). CPU만, 재학습 없음.
(analysis_v12/H5_pair_rank/h5_eval.py를 복사해 군과 판정 입력을 바꿨습니다.)

군: V11(DeBERTa = out/v11/H4/ntl_deb_v11h4_oof.npz), C0h5(out/v12/H5/ntl_deb_v12h5c0_oof.npz, H4 Stage 1b에서 Stage 2만 재실행),
    H9(정제 풀 + 새 데이터 Stage 1b -> Stage 2), H9r(H9 Stage 1b에서 Stage 2 fold만 다시). n-gram·LoRA는 v10 OOF 그대로. 모두 읽기만.
블렌드·게이트·Sinkhorn은 analysis_v12/H1_blend_w/h1lib.py를 import해서 씁니다(고치지 않음).
  M0 DeBERTa 단독, M1 블렌드(lora 0.6 / deb 0.2 / ng 0.2), M2 게이트 뒤, SK 게이트 뒤 + Sinkhorn(rho 0.35, OOF 2,699행 전체, 주 지표),
  M3 게이트 뒤 + 점수 중심화 0.5(h4_eval.py와 같은 center_by_cluster, 군집 out/v11/H2/clusters.npy), NG nested 게이트(h1lib Blend.nested).
bootstrap: h4_eval.py BOOT와 같은 표본(프롬프트 150개 단위 1,000회, rng seed 0).
8쌍 지표: analysis_v12/pair_table/pair_v10_v11.py의 PAIRS·pair_stats를 옮겨 씀. test 경로(m18)도 같은 파일의 "v11 test 경로" 정의.
C4·C5(G2 test 경로 시뮬레이션)는 sim_h9.py가 냅니다.

사용: .venv/bin/python -I -W ignore analysis_v12/H9_clean_pool_s1b/h9_eval.py [--h9 <npz>] [--h9r <npz>] [--c0 <npz>]
      --selftest: H9 = H9r = V11 OOF (Δ(H9 − V11), Δ(H9r − V11), Δ(H9 − H9r)가 정확히 0이어야 함)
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

DONE, FAIL = "### H9 평가 끝", "### H9 평가 실패"
T0 = time.time()
D9 = ROOT / "out/v12/H9"
ap = argparse.ArgumentParser()
ap.add_argument("--h9", default=str(D9 / "ntl_deb_v12h9_oof.npz"))
ap.add_argument("--h9r", default=str(D9 / "h9r/ntl_deb_v12h9r_oof.npz"))
ap.add_argument("--c0", default=str(ROOT / "out/v12/H5/ntl_deb_v12h5c0_oof.npz"))
ap.add_argument("--curve", default=str(D9 / "deb_curve_v12h9.csv"))
ap.add_argument("--curve-r", default=str(D9 / "h9r/deb_curve_v12h9r.csv"))
ap.add_argument("--curve-h4", default=str(ROOT / "analysis_v11/H4_deb_stage1_ep2/logs/deb_curve_v11h4.csv"))
ap.add_argument("--train-log", default=str(D9 / "v12h9.log"))
ap.add_argument("--train-log-r", default=str(D9 / "v12h9r.log"))
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
TOL = 0.0005
K = len(LABELS)
L2I = {l: i for i, l in enumerate(LABELS)}
PAIRS = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
         ("claude-fable-5", "glm-5.3"), ("gpt-5.6-luna", "gpt-5.6-sol"), ("gemini-3.6-flash", "gemini-3.7-flash"),
         ("gpt-5.6-sol", "gpt-5.6-terra"), ("gpt-5.5", "kimi-k3")]  # pair_v10_v11.py
TARGET3 = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("gpt-5.5", "kimi-k3")]
SUB2 = [("claude-fable-5", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3")]
CHANGED5 = ["gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
UNTOUCHED13 = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra", "gemini-3.1-pro-preview", "gemini-3.6-flash",
               "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5", "qwen3.8-max"]  # 설계 2.3
assert sorted(CHANGED5 + UNTOUCHED13) == sorted(LABELS)
V11_REF = dict(M0=0.5972, M1=0.6342, M2=0.6420, SK=0.6446)  # R1: h4_eval.log H4 줄
C0H5_REF = dict(M0=0.6039, M2=0.6431, SK=0.6446)            # R2: v12-H5 result.md
V11_FOLD_M0 = [0.6019, 0.5889, 0.6056, 0.5899, 0.6000]       # 설계 7장 V11 Stage 2 fold별 BA
H4_S1B_VAL0 = (1.1683, 0.5572)                                # 설계 3.3 / D4
D4_EXPECT = dict(rows="233,002", wmin="0.472", wmax="3.618", steps="14563", warmup="728", seed="43")
POOL_MD5 = None


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def main():
    global POOL_MD5
    D = load_base()
    y, fold, pid, folds = D["y"], D["fold"], D["pid"], D["folds"]
    N = len(y)
    DEB = {"V11": load_deb(DEB_PATHS["H4"], D)}
    log(f"V11 DeBERTa OOF: {DEB_PATHS['H4']} (읽기만)")
    DEB["C0h5"] = load_deb(args.c0, D)
    log(f"C0h5 DeBERTa OOF: {args.c0} (읽기만)")
    if args.selftest:
        log("== selftest: H9 = H9r = V11 OOF (Δ(H9 − V11)가 정확히 0이어야 함)")
        DEB["H9"], DEB["H9r"] = DEB["V11"].copy(), DEB["V11"].copy()
    else:
        for name, path in (("H9", args.h9), ("H9r", args.h9r)):
            DEB[name] = load_deb(path, D)
            z = np.load(path)
            ref = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
            log(f"{name} DeBERTa OOF: {path} | 모양 {DEB[name].shape} | 키 {sorted(z.files)} | fold가 커널 분할과 "
                f"{'같음' if 'fold' in z.files and (z['fold'] == ref['fold']).all() else '다름/없음'} | "
                f"수정 시각 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(Path(path).stat().st_mtime))}")
    for name, d in DEB.items():
        assert d.shape == (N, K) and np.isfinite(d).all(), name
    ARMS = list(DEB)  # V11, C0h5, H9, H9r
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
    COMPS = [("H9", "V11"), ("H9", "C0h5"), ("H9r", "V11"), ("H9", "H9r"), ("C0h5", "V11")]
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
            log(f"| {a} · {b} | {role} | {j(0, '{}')} ({s['H9'][0] - s['V11'][0]:+d}) | "
                + " → ".join(f"{s[arm][1]}/{s[arm][2]}" for arm in ARMS)
                + f" | {j(3, '{:.3f}')} | {j(4, '{:.3f}')} | {j(5, '{:.3f}')} ({s['H9'][5] - s['V11'][5]:+.3f}) |")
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
        tag = "바꿈" if lname in CHANGED5 else "그대로"
        log(f"  {lname:<24} [{tag}] " + " / ".join(f"{rc(R[a]['M0'], k):.3f}" for a in ARMS) + " | "
            + " / ".join(f"{rc(R[a]['M2'], k):.3f}" for a in ARMS)
            + f" (H9 − V11 단독 {rc(R['H9']['M0'], k) - rc(R['V11']['M0'], k):+.3f}, 게이트 뒤 {rc(R['H9']['M2'], k) - rc(R['V11']['M2'], k):+.3f})")
    MREC = {}
    for grp, labs in (("바꾼 5개 라벨", CHANGED5), ("건드리지 않은 13개 라벨", UNTOUCHED13)):
        ks = [L2I[l] for l in labs]
        for key in ("M0", "M2"):
            MREC[(grp, key)] = {a: float(np.mean([rc(R[a][key], k) for k in ks])) for a in ARMS}
            mm = MREC[(grp, key)]
            log(f"  {grp} {'DeBERTa 단독' if key == 'M0' else '게이트 뒤'} recall 평균: " + " / ".join(f"{a} {mm[a]:.4f}" for a in ARMS)
                + f" | H9 − V11 {mm['H9'] - mm['V11']:+.4f}, H9 − C0h5 {mm['H9'] - mm['C0h5']:+.4f}, H9r − V11 {mm['H9r'] - mm['V11']:+.4f}")
    for bn, an in COMPS:
        A, B = R[an]["M2"], R[bn]["M2"]
        log(f"  게이트 뒤 {bn} vs {an}: 예측이 바뀐 지문 {(A != B).sum()}개 | 고침 {((A != y) & (B == y)).sum()}개, 망침 {((A == y) & (B != y)).sum()}개")

    # ------------------------------------------------------------ 9. 학습 곡선·로그 (D4)
    log(f"\n== 9. 학습 곡선과 학습 로그, 필수 점검 D4 {el()}")
    d4 = None
    if args.selftest:
        log("  selftest: 곡선·학습 로그 없음")
    else:
        h4c = pd.read_csv(args.curve_h4)
        h4s = h4c[h4c.stage == "deb-stage1"].dropna(subset=["val_loss"])
        for nm, path in (("H9", args.curve), ("H9r", args.curve_r)):
            if not Path(path).exists():
                log(f"  [{nm}] 곡선 없음 ({path})")
                continue
            cv = pd.read_csv(path)
            log(f"  [{nm}] {path} ({len(cv)}줄)")
            for st in [s for s in ["deb-stage1"] + [f"deb-stage2-fold{k}" for k in range(5)] + ["deb-stage2-full"] if s in set(cv.stage)]:
                s = cv[cv.stage == st]
                e = s.iloc[-1]
                v = s.dropna(subset=["val_loss"])
                log(f"    {st}: {int(e.step)}/{int(e.n_steps)}스텝, {e.minutes:.1f}분, 학습 손실 끝 {e.train_loss:.4f}, 건너뜀 {int(e.skipped)}, "
                    f"fp16 overflow {int(e.overflow)}")
                if st == "deb-stage1" and len(v):
                    log("      검증 (step: 손실 / BA): " + "; ".join(f"{int(r.step)}: {r.val_loss:.4f} / {r.val_ba:.4f}" for _, r in v.iterrows()))
                    v0, ve, he = v.iloc[0], v.iloc[-1], h4s.iloc[-1]
                    log(f"      0스텝 {v0.val_loss:.4f} / {v0.val_ba:.4f} (H4 0스텝 {h4s.iloc[0].val_loss:.4f} / {h4s.iloc[0].val_ba:.4f}) | "
                        f"끝 {ve.val_loss:.4f} / {ve.val_ba:.4f} (H4 끝 {he.val_loss:.4f} / {he.val_ba:.4f}, 차이 {ve.val_loss - he.val_loss:+.4f} / "
                        f"{ve.val_ba - he.val_ba:+.4f}) | {len(v)}점")
                elif len(v):
                    log("      검증 (step: 손실 / BA): " + "; ".join(f"{int(r.step)}: {r.val_loss:.4f} / {r.val_ba:.4f}" for _, r in v.iterrows()))
        log("  Stage 2 fold별 DeBERTa 단독 BA: " + " | ".join(f"{a} " + " / ".join(f"{x:.4f}" for x in per_fold(R[a]["M0"])) for a in ARMS))
        # D4 학습 로그 (VM이 바뀌어 이어 했으면 앞 VM 로그 v12h9.<시각>.prevvm.log도 봄)
        logs = sorted(Path(args.train_log).parent.glob("v12h9.*.prevvm.log")) + [Path(args.train_log)]
        tl = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in logs if p.exists())
        log(f"  D4 학습 로그: {[str(p.relative_to(ROOT)) for p in logs if p.exists()]}")
        for l in tl.splitlines():
            if re.search(r"Stage 1b 풀|시작 가중치:|행 가중치\(라벨 균형\)|Stage 1 데이터|\[deb-stage1\] 행|\[deb-stage1\] val 0/|"
                         r"Kaggle 커널 분할과 같은가|train prompt_id와 같은 풀 행|체크포인트에서 이어 하기|fold \d: DeBERTa BA|DeBERTa OOF BA|"
                         r"GPU 메모리|Stage 1 fold 0 BA|== DEB RUN DONE", l):
                log("    " + l.strip()[:260])
        mrow = re.search(r"\[deb-stage1\] 행 ([\d,]+)개 \| 스텝 (\d+) .*\| warmup (\d+) \| 최대 lr 본체 ([\d.e-]+) / 헤드 ([\d.e-]+) \| 배치 seed (\d+)", tl)
        mw = re.search(r"DeBERTa Stage 1 행 가중치\(라벨 균형\): 최소 ([\d.]+) / 최대 ([\d.]+)", tl)
        mv = re.search(r"\[deb-stage1\] val 0/\d+: loss ([\d.]+), BA ([\d.]+)", tl)
        mf = re.findall(r"Kaggle 커널 분할과 같은가: (True|False)", tl)
        mm5 = re.search(r"Stage 1b 풀 파일: \S+ \(md5 ([0-9a-f]{32})\)", tl)
        import json
        POOL_MD5 = json.load(open(D9 / "pool_manifest.json", encoding="utf-8"))["md5"]
        got = dict(rows=mrow.group(1) if mrow else None, wmin=mw.group(1) if mw else None, wmax=mw.group(2) if mw else None,
                   steps=mrow.group(2) if mrow else None, warmup=mrow.group(3) if mrow else None, seed=mrow.group(6) if mrow else None)
        items = [(k, got[k] == v, f"{got[k]} (기대 {v})") for k, v in D4_EXPECT.items()]
        items.append(("fold 분할 = 커널", bool(mf) and all(x == "True" for x in mf), f"{mf}"))
        items.append(("풀 md5", bool(mm5) and mm5.group(1) == POOL_MD5, f"{mm5.group(1) if mm5 else None} (매니페스트 {POOL_MD5})"))
        v0ok = bool(mv) and abs(float(mv.group(1)) - H4_S1B_VAL0[0]) <= 0.003 and abs(float(mv.group(2)) - H4_S1B_VAL0[1]) <= 0.003
        items.append(("0스텝 검증", v0ok, f"{mv.groups() if mv else None} (기대 {H4_S1B_VAL0[0]} / {H4_S1B_VAL0[1]} ± 0.003)"))
        for k, okk, txt_ in items:
            log(f"    D4 {k}: {txt_} -> {'맞음' if okk else '틀림'}")
        d4 = all(okk for _, okk, _ in items)
        log(f"  D4 -> {'맞음' if d4 else '틀림'}")
        if Path(args.train_log_r).exists():
            tr = Path(args.train_log_r).read_text(encoding="utf-8", errors="replace")
            log(f"  H9r 학습 로그 {args.train_log_r}: Stage 1b 건너뜀 {'맞음' if '[deb-stage1]' not in tr and 'Stage 1b 없음' in tr else '틀림'}")
            for l in tr.splitlines():
                if re.search(r"시작 가중치:|Stage 1b 없음|Kaggle 커널 분할과 같은가|Stage 1 fold 0 BA|fold \d: DeBERTa BA|DeBERTa OOF BA|deb_skip_full|== DEB RUN DONE", l):
                    log("    " + l.strip()[:260])

    # ------------------------------------------------------------ 판정 입력
    c1 = NUM[("H9", "V11", "SK")]
    c2 = NUM[("H9", "C0h5", "SK")]
    c3 = NUM[("H9r", "V11", "SK")]
    red = {(a, b): PS[("gate", a, b)]["H9"][0] < PS[("gate", a, b)]["V11"][0] for a, b in TARGET3}
    n6 = sum(red.values())
    g13 = MREC[("건드리지 않은 13개 라벨", "M2")]
    c7 = g13["H9"] - g13["V11"]
    c1ok = c1["v"] >= 0.0040 - 1e-12 and c1["p"] >= 0.90 and c1["npos"] >= 4
    log(f"\n== 판정 입력 (design 6장, 실행 전 고정. 판정은 S2){' — selftest' if args.selftest else ''} {el()}")
    log(f"  C1 Δ_SK(H9 − V11) {c1['v']:+.4f} ({c1['v']:+.6f}) (기준 ≥ +0.0040) -> {tf(c1['v'] >= 0.0040 - 1e-12)} | "
        f"P(Δ>0) {c1['p']:.3f} (기준 ≥ 0.90) -> {tf(c1['p'] >= 0.90)} | Δ>0 fold {c1['npos']}/5 (기준 ≥ 4) -> {tf(c1['npos'] >= 4)} "
        f"| 95% 구간 [{c1['lo']:+.4f}, {c1['hi']:+.4f}] | C1 -> {tf(c1ok)}")
    log(f"  C2 Δ_SK(H9 − C0h5) {c2['v']:+.4f} ({c2['v']:+.6f}) (기준 ≥ +0.0040) -> {tf(c2['v'] >= 0.0040 - 1e-12)} | P(Δ>0) {c2['p']:.3f}, "
        f"Δ>0 fold {c2['npos']}/5, 95% 구간 [{c2['lo']:+.4f}, {c2['hi']:+.4f}]")
    log(f"  C3 Δ_SK(H9r − V11) {c3['v']:+.4f} ({c3['v']:+.6f}) (기준 > 0) -> {tf(c3['v'] > 0)} | P(Δ>0) {c3['p']:.3f}, Δ>0 fold {c3['npos']}/5"
        + ("" if args.selftest or Path(args.h9r).exists() else " (H9r 없음: C3 볼 수 없음 -> 최대 보류)"))
    log("  C4·C5: sim_h9.log '판정 입력' 줄")
    log(f"  C6 목표 3쌍 중 게이트 뒤 상호 오답이 V11보다 줄어든 쌍 {n6}/3 (기준 ≥ 2) -> {tf(n6 >= 2)} | "
        + ", ".join(f"{a}·{b} {PS[('gate', a, b)]['V11'][0]} → {PS[('gate', a, b)]['H9'][0]}" for a, b in TARGET3))
    log(f"  C7 건드리지 않은 13개 라벨 게이트 뒤 recall 평균 변화(H9 − V11) {c7:+.4f} ({c7:+.6f}) (기준 ≥ −0.005) -> {tf(c7 >= -0.005 - 1e-12)}")
    log(f"  (기각 규칙) Δ_SK(H9 − V11) ≤ 0 -> {tf(c1['v'] <= 0)} | Δ_SK(H9 − C0h5) ≤ 0 -> {tf(c2['v'] <= 0)} | (C4의 Δ̄ < −0.0020은 sim_h9.log)")
    log(f"  재현 점검: R1 {'맞음' if r1 else '틀림'}, R2 {'맞음' if r2c else '틀림'}, R3 {'맞음' if r3['gate'] else '틀림'} "
        f"(test 경로 표 {'같음' if r3['test'] else '다름'}, 기록만) | D4 {'-' if d4 is None else '맞음' if d4 else '틀림'}")
    if args.selftest:
        zero_keys = [k for k in NUM if k[:2] in (("H9", "V11"), ("H9r", "V11"), ("H9", "H9r"))]
        zero = all(abs(NUM[k]["v"]) == 0 and all(x == 0 for x in NUM[k]["fd"]) for k in zero_keys) \
            and all(PS[(kind, a, b)]["H9"] == PS[(kind, a, b)]["V11"] == PS[(kind, a, b)]["H9r"] for kind in ("gate", "test") for a, b in PAIRS) \
            and c7 == 0
        log(f"  selftest: Δ(H9 − V11)·Δ(H9r − V11)·Δ(H9 − H9r)(점 추정·fold별), 8쌍 표, C7이 정확히 0 / 같음 -> {'맞음' if zero else '틀림'}")
        if not (zero and r1 and r2c and r3["gate"]):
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
