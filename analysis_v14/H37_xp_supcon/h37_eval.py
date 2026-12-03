"""실험 14-H37 본 단계 OOF 평가 (design.md 6장 6.1 지표·6.2 R1'·R5'·R6', 7장 C1·C5·C6). CPU만, 재학습 없음.
analysis_v12/H5_pair_rank/h5_eval.py를 복사해 군·비교·판정 입력만 바꿨습니다(1~4장 지표·bootstrap, 5장 8쌍 표, 6장 R2(V11 8쌍 줄)는 그대로).

군: V11(DeBERTa = out/v11/H4/ntl_deb_v11h4_oof.npz), C0_42·H37_42·C0_1042·H37_1042 (out/v14/H37/ntl_deb_v14h37_<군>_oof.npz; fold 0 = P0 로짓).
  n-gram·LoRA는 v10 OOF 그대로. 블렌드·게이트·Sinkhorn은 analysis_v12/H1_blend_w/h1lib.py import(고치지 않음).
  M0 DeBERTa 단독, M1 블렌드(lora 0.6 / deb 0.2 / ng 0.2), M2 게이트 뒤, SK 게이트 뒤 + Sinkhorn(rho 0.35, OOF 2,699행 전체, 주 지표), M3 게이트 + 중심화 0.5.
bootstrap: h4_eval.py BOOT와 같은 표본(프롬프트 150개 단위 1,000회, rng seed 0). fold 부호 = Δ > 0인 fold 수.
C2·C3·C4(G2 test 경로)는 sim_h37.py가 냅니다.
함께 보고: 8쌍 표(게이트 뒤·test 경로 m18, SK), 라벨별 SK recall, 고침/망침, 목표 4쌍 쌍 안 정확도(v14-H14 정의), 표현 진단(fold마다, s2_ref.diag),
  C0_s − V11.
R1' V11 M0 / M1 / M2 / SK = 0.5972 / 0.6342 / 0.6420 / 0.6446 (±0.0005). R5' 각 군 OOF fold 0 = P0 로짓 (최대 절대 차이 ≤ 1e-6).
R6' --selftest: 모든 군 = V11 -> 모든 Δ 정확히 0.

사용: .venv/bin/python -I -W ignore analysis_v14/H37_xp_supcon/h37_eval.py [--selftest] [--oof-dir out/v14/H37] [--p0-dir out/v14/H37/p0] [--main-dir out/v14/H37/main]
끝 표시 "### H37 평가 끝", 실패 "### H37 평가 실패".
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
sys.path.insert(0, str(HERE.parents[1] / "analysis_v12/H1_blend_w"))
sys.path.insert(0, str(HERE))
from h1lib import DEB_PATHS, LABELS, ROOT, W_BASE, Blend, bas, fmt, load_base, load_deb, lsm, sinkhorn_balance  # noqa: E402
from s2_ref import diag  # noqa: E402

DONE, FAIL = "### H37 평가 끝", "### H37 평가 실패"
T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--oof-dir", default=str(ROOT / "out/v14/H37"))
ap.add_argument("--p0-dir", default=str(ROOT / "out/v14/H37/p0"))
ap.add_argument("--main-dir", default=str(ROOT / "out/v14/H37/main"))
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
TOL = 0.0005
K = len(LABELS)
L2I = {l: i for i, l in enumerate(LABELS)}
PAIRS = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
         ("claude-fable-5", "glm-5.3"), ("gpt-5.6-luna", "gpt-5.6-sol"), ("gemini-3.6-flash", "gemini-3.7-flash"),
         ("gpt-5.6-sol", "gpt-5.6-terra"), ("gpt-5.5", "kimi-k3")]  # pair_v10_v11.py
MAIN4 = PAIRS[:4]
V11_REF = dict(M0=0.5972, M1=0.6342, M2=0.6420, SK=0.6446)  # h4_eval.log H4 줄
NEW = ["C0_42", "H37_42", "C0_1042", "H37_1042"]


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
    r5 = None
    if args.selftest:
        log("== selftest (R6'): 모든 군 = V11 OOF (모든 Δ가 정확히 0이어야 함)")
        for a in NEW:
            DEB[a] = DEB["V11"].copy()
    else:
        p0 = np.load(Path(args.p0_dir) / "h37_fold0.npz")
        f0 = np.where(fold == 0)[0]
        r5 = {}
        for a in NEW:
            path = Path(args.oof_dir) / f"ntl_deb_v14h37_{a}_oof.npz"
            DEB[a] = load_deb(path, D)
            r5[a] = float(np.abs(DEB[a][f0] - p0[f"logits_{a}"]).max())
            log(f"{a} DeBERTa OOF: {path} | 모양 {DEB[a].shape} | 수정 시각 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(path.stat().st_mtime))} | "
                f"fold 0 − P0 로짓 최대 절대 차이 {r5[a]:.3g}")
        ok5 = all(v <= 1e-6 for v in r5.values())
        log(f"R5' 각 군 OOF의 fold 0 = P0 로짓 (≤ 1e-6) -> {'맞음' if ok5 else '틀림'}")
        if not ok5:
            log(f"{FAIL}: R5' 어긋남")
            sys.exit(2)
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

    log(f"\n== 2. 재현 점검 R1' (V11, h4_eval.log H4 줄, 허용 ±{TOL})")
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
    COMPS = [("H37_42", "C0_42"), ("H37_1042", "C0_1042"), ("H37_42", "V11"), ("H37_1042", "V11"), ("C0_42", "V11"), ("C0_1042", "V11")]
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

    LP.update({(a, "sk"): sinkhorn_balance(LP[(a, "gate")]) for a in ARMS})
    PS = {}
    chain = " → ".join(ARMS)
    for kind, lab in (("gate", "게이트 뒤"), ("sk", "SK (게이트 뒤 + Sinkhorn)"), ("test", "test 경로 m18 (pair_v10_v11.py 'v11 test 경로' 정의)")):
        log(f"\n== 5. 8쌍 표, {lab}: {chain} {el()}")
        log("| 쌍 | 상호 오답 | A→B / B→A | recall A | recall B | 쌍 AUC |")
        log("|---|---|---|---|---|---|")
        for a, b in PAIRS:
            s = {arm: pair_stats(LP[(arm, kind)].argmax(1), LP[(arm, kind)], a, b) for arm in ARMS}
            PS[(kind, a, b)] = s
            j = lambda t, f: " → ".join(f(s[arm][t]) for arm in ARMS)
            log(f"| {a} · {b} | {j(0, str)} ({s['H37_42'][0] - s['V11'][0]:+d}) | " + " → ".join(f"{s[arm][1]}/{s[arm][2]}" for arm in ARMS)
                + f" | {j(3, lambda v: f'{v:.3f}')} | {j(4, lambda v: f'{v:.3f}')} | {j(5, lambda v: f'{v:.3f}')} ({s['H37_42'][5] - s['V11'][5]:+.3f}) |")
        tot = {arm: sum(PS[(kind, a, b)][arm][0] for a, b in PAIRS) for arm in ARMS}
        wrong = {arm: int((LP[(arm, kind)].argmax(1) != y).sum()) for arm in ARMS}
        log(f"쌍 8개 상호 오답 합 " + " → ".join(str(tot[a]) for a in ARMS) + " | 전체 오답 " + " → ".join(str(wrong[a]) for a in ARMS)
            + " | 전체 BA " + " → ".join(f"{ba(LP[(a, kind)].argmax(1)):.4f}" for a in ARMS))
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

    # ------------------------------------------------------------ 7. 라벨별 SK recall, 고침/망침
    log(f"\n== 7. 라벨별 SK recall ({' / '.join(ARMS)}) {el()}")
    for k, lname in enumerate(LABELS):
        m = y == k
        rc = lambda pr: (pr[m] == k).mean()
        log(f"  {lname:<24} " + " / ".join(f"{rc(R[a]['SK']):.3f}" for a in ARMS)
            + f" (H37_42 − C0_42 {rc(R['H37_42']['SK']) - rc(R['C0_42']['SK']):+.3f}, H37_42 − V11 {rc(R['H37_42']['SK']) - rc(R['V11']['SK']):+.3f})")
    for bn, an in COMPS:
        A, B = R[an]["SK"], R[bn]["SK"]
        log(f"  SK {bn} vs {an}: 예측이 바뀐 지문 {(A != B).sum()}개 | 고침 {((A != y) & (B == y)).sum()}개, 망침 {((A == y) & (B != y)).sum()}개")

    # ------------------------------------------------------------ 8. 목표 4쌍 쌍 안 정확도 (v14-H14 정의, DeBERTa 단독 OOF)
    log(f"\n== 8. 목표 4쌍 쌍 안 정확도 / 쌍 AUC (DeBERTa 단독 로짓 z[A] − z[B], 2,699행) {el()}")
    T4 = [("claude-fable-5", "glm-5.3"), ("claude-fable-5", "glm-5.3-flash"), ("glm-5.3", "glm-5.3-flash"), ("gemini-3.7-flash", "gemini-3.8-flash")]
    for arm in ARMS:
        z = DEB[arm].astype(np.float64)
        cells, hit, n = [], 0.0, 0
        for a, b in T4:
            ia, ib = L2I[a], L2I[b]
            r = np.isin(y, [ia, ib])
            dd = z[r, ia] - z[r, ib]
            acc = np.mean((dd > 0) == (y[r] == ia))
            cells.append(f"{a}·{b} {acc:.3f} / {roc_auc_score(y[r] == ia, dd):.3f}")
            hit += acc * r.sum()
            n += r.sum()
        log(f"  [{arm}] 4쌍 합침 {hit / n:.4f} | " + " | ".join(cells))

    # ------------------------------------------------------------ 9. 표현 진단 (fold마다)
    log(f"\n== 9. 표현 진단 (s2_ref.diag, fold마다 원 특징 z: D1 / D2 / gap / NN) {el()}")
    if args.selftest:
        log("  selftest: 건너뜀")
    else:
        for arm in NEW + ["stage1b"]:
            cells = []
            for k in range(5):
                f = (Path(args.p0_dir) / "h37_fold0.npz") if k == 0 else (Path(args.main_dir) / (f"h37_{arm}_f{k}.npz" if arm != "stage1b" else f"h37_stage1b_f{k}.npz"))
                if not f.exists():
                    cells.append(f"fold {k} 없음")
                    continue
                zz = np.load(f)
                Zk = zz[f"z_{arm}"] if k == 0 else zz["z"]
                bk = np.where(fold == k)[0]
                d1, d2, gap, nn = diag(Zk.astype(np.float32), pid[bk], y[bk])
                cells.append(f"fold {k} {d1:.3f} / {d2:.3f} / {gap:+.3f} / {nn:.3f}")
            log(f"  [{arm}] " + " | ".join(cells))

    # ------------------------------------------------------------ 10. 학습 (본 단계 json)
    if not args.selftest:
        log(f"\n== 10. 학습 (out/v14/H37/main/h37_<군>_f<k>.json) {el()}")
        import json
        for arm in NEW:
            cells = []
            for k in range(1, 5):
                f = Path(args.main_dir) / f"h37_{arm}_f{k}.json"
                if f.exists():
                    i = json.loads(f.read_text())
                    cells.append(f"fold {k} {i.get('train_secs', float('nan')) / 60:.1f}분, GPU {i.get('gpu_peak_gib', float('nan')):.2f}GiB, 스텝 {i.get('n_steps')}, "
                                 f"건너뜀 {i.get('skipped')}, overflow {i.get('overflow')}, 같은 프롬프트 쌍 {i.get('same_prompt_pairs_total')}, 단독 BA {i.get('ba', float('nan')):.4f}")
            log(f"  [{arm}] " + " | ".join(cells))

    # ------------------------------------------------------------ 판정 입력
    c1 = NUM[("H37_42", "C0_42", "SK")]
    c5 = NUM[("H37_1042", "C0_1042", "SK")]
    c6 = NUM[("H37_42", "V11", "SK")]
    log(f"\n== 판정 입력 (design 7장, 실행 전 고정. 판정은 S2){' — selftest' if args.selftest else ''} {el()}")
    log(f"  C1 Δ_SK(H37_42 − C0_42) {c1['v']:+.4f} ({c1['v']:+.6f}) (기준 ≥ +0.0040) -> {tf(c1['v'] >= 0.0040 - 1e-12)} | "
        f"P(Δ>0) {c1['p']:.3f} (기준 ≥ 0.90) -> {tf(c1['p'] >= 0.90)} | Δ>0 fold {c1['npos']}/5 (기준 ≥ 4) -> {tf(c1['npos'] >= 4)} "
        f"| 95% 구간 [{c1['lo']:+.4f}, {c1['hi']:+.4f}] | fold별 " + " / ".join(f"{x:+.4f}" for x in c1["fd"])
        + f" | C1 -> {tf(c1['v'] >= 0.0040 - 1e-12 and c1['p'] >= 0.90 and c1['npos'] >= 4)}")
    log(f"  C5 Δ_SK(H37_1042 − C0_1042) {c5['v']:+.4f} ({c5['v']:+.6f}) (기준 > 0) -> {tf(c5['v'] > 0)} | P(Δ>0) {c5['p']:.3f}, Δ>0 fold {c5['npos']}/5")
    log(f"  C6 Δ_SK(H37_42 − V11) {c6['v']:+.4f} ({c6['v']:+.6f}) (기준 > 0) -> {tf(c6['v'] > 0)} | P(Δ>0) {c6['p']:.3f}, Δ>0 fold {c6['npos']}/5, "
        f"95% [{c6['lo']:+.4f}, {c6['hi']:+.4f}]")
    log("  C2·C3·C4: sim_h37.log '판정 입력' 줄")
    log(f"  (기각 규칙) Δ_SK(H37_42 − C0_42) ≤ 0 -> {tf(c1['v'] <= 0)} | (C2의 Δ̄ < −0.0020은 sim_h37.log)")
    log(f"  재현 점검: R1' {'맞음' if r1 else '틀림'}, R2(V11 8쌍 줄) {'맞음' if r2['gate'] else '틀림'} (test 경로 표 {'같음' if r2['test'] else '다름'}, 기록만)"
        + ("" if r5 is None else f", R5' {'맞음' if all(v <= 1e-6 for v in r5.values()) else '틀림'}"))
    if args.selftest:
        zero = all(abs(NUM[k]["v"]) == 0 and all(x == 0 for x in NUM[k]["fd"]) for k in NUM) \
            and all(len(set(PS[(kind, a, b)][arm] for arm in ARMS)) == 1 for kind in ("gate", "sk", "test") for a, b in PAIRS)
        log(f"  selftest (R6'): 모든 Δ(점 추정·fold별)와 8쌍 표가 정확히 0 / 같음 -> {'맞음' if zero else '틀림'}")
        if not (zero and r1):
            log(f"{FAIL}: selftest 어긋남")
            sys.exit(2)
    elif not r1:
        log(f"{FAIL}: R1' 어긋남")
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
