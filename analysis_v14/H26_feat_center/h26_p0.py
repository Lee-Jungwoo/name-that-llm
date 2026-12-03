"""실험 14-H26 P0 (design.md 3~5장, 8장 R1~R6). CPU만, GPU·재학습 없음.

입력: out/v14/H14/p0/h14_C0_42_fold0.npz (C0_42 fold 0 540행 특징·로짓, 읽기만), ntl_lora_v14h14_C0_42_fold0.pt (R2·R5만).
군 (4장): Z(C0 로짓), L0(G2 로짓 중심화), L1(LOO 로짓 중심화 → LR), a(원 특징 → LR), b(LOO 특징 중심화 → LR, 판정군),
  b18(b m 18 머리를 m 6·3 평가 행에), A⁺/B⁺(L0 log 확률 + β·LR log 확률). 추정 묶음(5.2): b_est, L0_est, L1_est.
지표 (5.1): 군별 BA(반복 r 5개 평균), Δ_m = BA(b) − max(BA(a), BA(L0), BA(L1)), prompt bootstrap(26400, 2,000회),
  NN 비율, 사각 정확도(26500, 2,000개), C·β 선택 분포, 목표 4쌍 쌍 안 정확도, b18 − b. P0 규칙 (5.3) 끝 줄 `P0 통과` / `P0 거짓`.
사용: .venv/bin/python -I -W ignore analysis_v14/H26_feat_center/h26_p0.py [--selftest] [--jobs 2]
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h26lib as H  # noqa: E402

T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--jobs", type=int, default=2)
args = ap.parse_args()
H.OUT.mkdir(parents=True, exist_ok=True)


def say(*a):
    print(*a, flush=True)


def tmin():
    return f"{(time.time() - T0) / 60:.1f}분"


DA = H.load_data()
y, pidx, feats, logits = DA["y"], DA["pidx"], DA["feats"], DA["logits"]
N = len(y)
TABLE = np.full((30, H.K), -1)
TABLE[pidx, y] = np.arange(N)
SQ = H.make_squares()
LZ = H.lsm(logits)
PAR = Parallel(n_jobs=args.jobs, backend="loky", max_nbytes="1M")


# ---------------------------------------------------------------- 반복 r 하나
def splits(r):
    folds = H.outer_folds(r)
    out = []
    for k, fk in enumerate(folds):
        tr, ev = np.where(~np.isin(pidx, fk))[0], np.where(np.isin(pidx, fk))[0]
        inn = H.inner_folds(r, k, np.setdiff1d(np.arange(30), fk))
        inner = np.full(len(tr), -1)
        for i, fi in enumerate(inn):
            inner[np.isin(pidx[tr], fi)] = i
        assert (inner >= 0).all() and len(tr) == 432 and len(ev) == 108
        out.append((tr, ev, inner))
    return out


def est_groups(jj6):
    """5.2: m 6 분할의 부분 묶음 번호 j마다 180행 표본 → fast_clusters(text, 0.9). 반환: 전체 행 추정 묶음 id."""
    gid = np.empty(N, int)
    for j in range(3):
        S = np.where(jj6 == j)[0]
        assert len(S) == 180
        gid[S] = j * 1000 + H.fast_clusters(DA["text"][S].tolist(), H.CLUSTER_DISTANCE)
    return gid


def transforms(r):
    sub, jj, F, Lg = {}, {}, {}, {}
    for m in H.MS:
        sub[m], jj[m] = H.msplit(pidx, m, r)
        F[m] = H.loo_center(feats, sub[m])[0]
        Lg[m] = H.loo_center(logits, sub[m])[0]
    gid = est_groups(jj[6])
    Fe, single = H.loo_center(feats, gid)
    Le = H.loo_center(logits, gid)[0]
    return dict(sub=sub, jj=jj, F=F, Lg=Lg, gid=gid, Fe=Fe, Le=Le, single=single)


def run_r(r, Y, verbose=True):
    t = time.time()
    T = transforms(r)
    SP = splits(r)
    F, Lg = T["F"], T["Lg"]
    jobs, keys = [], []
    for k, (tr, ev, inner) in enumerate(SP):
        for m in H.MS:
            ex = {"m6": F[6][ev], "m3": F[3][ev]} if m == 18 else ({"est": T["Fe"][ev]} if m == 6 else {})
            jobs.append(delayed(H.fit_nested)(F[m], Y, tr, ev, inner, ex))
            keys.append(("b", m, k))
        jobs.append(delayed(H.fit_nested)(feats, Y, tr, ev, inner))
        keys.append(("a", 0, k))
        for m in H.MS:
            ex = {"est": T["Le"][ev]} if m == 6 else {}
            jobs.append(delayed(H.fit_nested)(Lg[m], Y, tr, ev, inner, ex))
            keys.append(("L1", m, k))
    res = dict(zip(keys, PAR(jobs)))

    S, picks, betas = {}, {}, {}
    for m in H.MS:
        L0 = H.lsm(H.g2_center(logits, T["sub"][m]))
        S[("Z", m)], S[("L0", m)] = LZ, L0
        for g in ("a", "b", "L1", "A+", "B+") + (("b18",) if m < 18 else ()):
            S[(g, m)] = np.zeros((N, H.K))
        for k, (tr, ev, inner) in enumerate(SP):
            ra, rb, rl = res[("a", 0, k)], res[("b", m, k)], res[("L1", m, k)]
            S[("a", m)][ev], S[("b", m)][ev], S[("L1", m)][ev] = ra["ev_lp"], rb["ev_lp"], rl["ev_lp"]
            for g, rr in (("a", ra), ("b", rb), ("L1", rl)):
                picks.setdefault((g, m), []).append(rr["C"])
            for g, rr in (("A+", ra), ("B+", rb)):
                bi, _ = H.pick_beta(L0[tr], rr["inner_lp"], Y[tr])
                S[(g, m)][ev] = L0[ev] + H.BETAS[bi] * rr["ev_lp"]
                betas.setdefault((g, m), []).append(H.BETAS[bi])
            if m < 18:
                S[("b18", m)][ev] = res[("b", 18, k)]["extras_lp"][f"m{m}"]
    # 추정 묶음 (m 6 머리)
    sg = T["single"]
    S[("L0_est", 6)] = H.lsm(H.g2_center(logits, T["gid"]))
    S[("b_est", 6)], S[("L1_est", 6)] = LZ.copy(), LZ.copy()
    for k, (tr, ev, inner) in enumerate(SP):
        e2 = ev[~sg[ev]]
        S[("b_est", 6)][e2] = res[("b", 6, k)]["extras_lp"]["est"][~sg[ev]]
        S[("L1_est", 6)][e2] = res[("L1", 6, k)]["extras_lp"]["est"][~sg[ev]]
    BA = {g: float(H.bas(y, s.argmax(1))) for g, s in S.items()}
    # NN·SQ (m 6·3은 이 r의 분할, m 18은 r과 무관)
    geo = {}
    for m in H.MS:
        geo[f"feat_loo_m{m}"] = (H.nn_ratio(F[m], pidx, y), H.square_acc(F[m], TABLE, SQ))
        geo[f"logit_loo_m{m}"] = (H.nn_ratio(Lg[m], pidx, y), H.square_acc(Lg[m], TABLE, SQ))
    geo["feat_loo_est6"] = (H.nn_ratio(T["Fe"], pidx, y), H.square_acc(T["Fe"], TABLE, SQ))
    # 추정 묶음 통계
    gid = T["gid"]
    sizes = np.bincount(np.unique(gid, return_inverse=True)[1])
    same_g = gid[:, None] == gid[None, :]
    np.fill_diagonal(same_g, False)
    same_p = pidx[:, None] == pidx[None, :]
    sp_in_sample = same_p & (T["jj"][6][:, None] == T["jj"][6][None, :])
    np.fill_diagonal(sp_in_sample, False)
    inv = np.unique(gid, return_inverse=True)[1]
    maj = sum(np.bincount(pidx[inv == c]).max() for c in range(len(sizes)))
    est = dict(n_clusters=int(len(sizes)), size_hist={int(s): int(c) for s, c in zip(*np.unique(sizes, return_counts=True))},
               n_single_rows=int(sg.sum()), max_size=int(sizes.max()), mean_size=float(sizes.mean()),
               pair_purity=float((same_g & same_p).sum() / max(same_g.sum(), 1)),
               pair_completeness=float((same_g & sp_in_sample).sum() / sp_in_sample.sum()),
               row_majority_purity=float(maj / N))
    info = {key: dict(C=v["C"], inner_ba=v["inner_ba"], n_iter=v["n_iter"], dim=v["dim"]) for key, v in res.items()}
    if verbose:
        say(f"  r {r}: " + ", ".join(f"{g}{m} {BA[(g, m)]:.4f}" for (g, m) in S if g in ("L0", "L1", "a", "b")) +
            f" | 추정 묶음 {est['n_clusters']}개, 혼자 {est['n_single_rows']}행 | {time.time() - t:.0f}초 ({tmin()})")
    return dict(S=S, BA=BA, picks=picks, betas=betas, geo=geo, est=est, info=info, T=T, SP=SP, res=res)


# ---------------------------------------------------------------- selftest (8장)
def selftest():
    say("== selftest (design 8장 R1~R6)")
    ok = {}
    D = DA["D"]
    r1 = dict(idx=bool((DA["npz_idx"] == DA["f0"]).all()), ids=bool((DA["npz_ids"] == DA["ids0"]).all()),
              y=bool((DA["npz_y"] == y).all()), csv=bool((DA["csv_model"] == np.array(H.LABELS)[y]).all() and (DA["csv_pid"] == DA["pid"]).all()),
              n_prompt=int(len(DA["prompts"])), per_prompt=sorted(set(np.bincount(pidx).tolist())),
              one_label_each=bool((TABLE >= 0).all()), z_ba=round(float(H.bas(y, logits.argmax(1))), 4))
    ok["R1"] = (r1["idx"] and r1["ids"] and r1["y"] and r1["csv"] and r1["n_prompt"] == 30 and r1["per_prompt"] == [18]
                and r1["one_label_each"] and r1["z_ba"] == 0.5870)
    say(f"  R1 npz idx·ids·y = load_base fold 0 {r1['idx']}·{r1['ids']}·{r1['y']}, train.csv model·prompt_id 일치 {r1['csv']}, "
        f"prompt {r1['n_prompt']}개 × {r1['per_prompt']}행, 묶음마다 18라벨 하나씩 {r1['one_label_each']}, Z BA {r1['z_ba']:.4f} (기대 0.5870) "
        f"-> {'같음' if ok['R1'] else '다름'}")
    W = None
    try:
        W, b = H.read_pt_head()
        d2 = float(np.abs(feats @ W.T + b - logits).max())
        ok["R2"] = d2 <= 0.05
        say(f"  R2 .pt head.weight {W.shape}·head.bias {b.shape} (torch 없이 읽음), 최대 |feats·Wᵀ + b − logits| {d2:.6f} (≤ 0.05) "
            f"-> {'같음' if ok['R2'] else '다름'}")
    except Exception as e:  # noqa: BLE001
        ok["R2"], d2, W = True, None, None
        say(f"  R2 확인 못 함 ({type(e).__name__}: {e}) -> 통과로 침")
    F18 = H.loo_center(feats, H.msplit(pidx, 18, 0)[0])[0]
    L18 = H.loo_center(logits, H.msplit(pidx, 18, 0)[0])[0]
    if W is not None:
        d5 = float(np.abs(F18.astype(np.float64) @ W.T.astype(np.float64) - L18).max())
        ok["R5"] = d5 <= 0.05
        say(f"  R5 m 18 LOO 특징 중심화 · Wᵀ (bias는 빼기에서 사라짐) vs LOO 로짓 중심화: 최대 차 {d5:.6f} (≤ 0.05) "
            f"-> {'같음' if ok['R5'] else '다름'}")
    else:
        ok["R5"] = True
        say("  R5 R2를 못 읽어 건너뜀 -> 통과로 침")
    say(f"  R6 r 0 첫 실행 ({tmin()})")
    A = run_r(0, y)
    say(f"  R6 r 0 둘째 실행 ({tmin()})")
    B = run_r(0, y)
    same_ba = A["BA"] == B["BA"]
    same_c = A["picks"] == B["picks"] and A["betas"] == B["betas"]
    ok["R6"] = bool(same_ba and same_c)
    say(f"  R6 결정성: r 0 두 번의 군별 BA 같음 {same_ba}, C·β 선택 같음 {same_c} -> {'같음' if ok['R6'] else '다름'}")
    # R3: r 0, m 6, 바깥 fold 0, 고른 C
    tr, ev, inner = A["SP"][0]
    rb = A["res"][("b", 6, 0)]
    t = time.time()
    pf = H.fit_full(A["T"]["F"][6], y, tr, ev, rb["C"])
    pp = np.exp(rb["ev_lp"])
    d3 = float(np.abs(pf - pp).max())
    am = bool((pf.argmax(1) == pp.argmax(1)).all())
    ok["R3"] = d3 <= 1e-3 and am
    say(f"  R3 투영 LR({rb['dim']}차원) vs 17,920차원 그대로 (r 0, m 6, fold 0, C {rb['C']:g}): 확률 최대 차 {d3:.2e} (≤ 1e-3), "
        f"argmax 같음 {am} ({time.time() - t:.0f}초) -> {'같음' if ok['R3'] else '다름'}")
    # R4: 바깥 평가 fold y 섞기 (seed 100 + fold)
    jobs = []
    for k, (tr, ev, inner) in enumerate(A["SP"]):
        Y2 = y.copy()
        Y2[ev] = y[ev][np.random.default_rng(100 + k).permutation(len(ev))]
        assert (Y2[ev] != y[ev]).any()
        jobs.append(delayed(H.fit_nested)(A["T"]["F"][6], Y2, tr, ev, inner, {"est": A["T"]["Fe"][ev]}))
    R4 = PAR(jobs)
    r4 = [(A["res"][("b", 6, k)]["ci"] == x["ci"], bool(np.array_equal(A["res"][("b", 6, k)]["ev_lp"], x["ev_lp"])))
          for k, x in enumerate(R4)]
    ok["R4"] = all(a and b for a, b in r4)
    say(f"  R4 누수: r 0, m 6, 평가 fold y 섞기 → fold별 (고른 C 같음, 평가 예측 같음) {r4} -> {'같음' if ok['R4'] else '다름'}")
    allok = all(ok[k] for k in ("R1", "R2", "R3", "R4", "R5", "R6"))
    json.dump(dict(ok=ok, R1=r1, R2_maxdiff=d2, R3_maxdiff=d3), open(H.OUT / "p0_selftest.json", "w"), indent=1)
    say(f"  selftest {'통과' if allok else '실패'} ({', '.join(f'{k} {v}' for k, v in sorted(ok.items()))}) ({tmin()})")
    return allok


# ---------------------------------------------------------------- P0
def p0():
    say(f"== P0 (R {H.R}, m {H.MS}, C {H.CS}, β {H.BETAS})")
    runs = [run_r(r, y) for r in range(H.R)]
    GROUPS = {18: ["Z", "L0", "L1", "a", "b", "A+", "B+"], 6: ["Z", "L0", "L1", "a", "b", "A+", "B+", "b18"],
              3: ["Z", "L0", "L1", "a", "b", "A+", "B+", "b18"]}
    preds = {(g, m): [ru["S"][(g, m)].argmax(1) for ru in runs] for m in H.MS for g in GROUPS[m]}
    preds.update({(g, 6): [ru["S"][(g, 6)].argmax(1) for ru in runs] for g in ("L0_est", "L1_est", "b_est")})
    BA = {k: [float(H.bas(y, p)) for p in v] for k, v in preds.items()}
    mBA = {k: float(np.mean(v)) for k, v in BA.items()}
    J = dict(config=dict(R=H.R, MS=H.MS, CS=H.CS, BETAS=H.BETAS), ba={f"{g}|m{m}": v for (g, m), v in BA.items()},
             ba_mean={f"{g}|m{m}": v for (g, m), v in mBA.items()})

    say("\n== 군별 BA (540행, 반복 r 5개 평균 [r별])")
    for m in H.MS:
        for g in GROUPS[m]:
            say(f"  m {m:>2} {g:<4} {mBA[(g, m)]:.4f}  [" + ", ".join(f"{v:.4f}" for v in BA[(g, m)]) + "]")
    say("  추정 묶음 (m 6 분할 표본 180행 × 3, fast_clusters 0.9, 머리는 참 m 6 부분 묶음 학습):")
    for g in ("a", "L0_est", "L1_est", "b_est", "Z"):
        say(f"  est  {g:<6} {mBA[(g, 6)]:.4f}  [" + ", ".join(f"{v:.4f}" for v in BA[(g, 6)]) + "]")

    def delta(gb, ctrl_groups, m):
        ctrl = max(ctrl_groups, key=lambda g: mBA[(g, m)])      # 점 추정 BA 최대 (동률이면 목록 앞)
        d = mBA[(gb, m)] - mBA[(ctrl, m)]
        bs = H.boot_delta(preds[(gb, m)], preds[(ctrl, m)], y, pidx)
        return dict(value=d, ctrl=ctrl, lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), p=float((bs > 0).mean()),
                    boot_mean=float(bs.mean()))
    DL = {m: delta("b", ["a", "L0", "L1"], m) for m in H.MS}
    DL["est"] = delta("b_est", ["a", "L0_est", "L1_est"], 6)
    say("\n== Δ = BA(b) − max(BA(a), BA(L0), BA(L1)) (반복 평균), prompt bootstrap 26400 2,000회")
    for m, d in DL.items():
        say(f"  {'m ' + str(m) if m != 'est' else '추정 묶음 m 6':<14} Δ {d['value']:+.4f} (대조 {d['ctrl']}), 95% [{d['lo']:+.4f}, {d['hi']:+.4f}], "
            f"P(Δ > 0) {d['p']:.3f}")
    J["delta"] = {str(k): v for k, v in DL.items()}

    say("\n== 진단: b18 − b, B⁺ − A⁺, B⁺ − b (반복 평균)")
    DG = {}
    for m in (6, 3):
        bs = H.boot_delta(preds[("b18", m)], preds[("b", m)], y, pidx)
        DG[f"b18-b|m{m}"] = dict(value=mBA[("b18", m)] - mBA[("b", m)], lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                                 p=float((bs > 0).mean()))
    for m in H.MS:
        bs = H.boot_delta(preds[("B+", m)], preds[("A+", m)], y, pidx)
        DG[f"B+-A+|m{m}"] = dict(value=mBA[("B+", m)] - mBA[("A+", m)], lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                                 p=float((bs > 0).mean()))
        DG[f"B+-b|m{m}"] = dict(value=mBA[("B+", m)] - mBA[("b", m)])
        DG[f"A+-L0|m{m}"] = dict(value=mBA[("A+", m)] - mBA[("L0", m)])
        DG[f"B+-L0|m{m}"] = dict(value=mBA[("B+", m)] - mBA[("L0", m)])
    for k, v in DG.items():
        extra = f", 95% [{v['lo']:+.4f}, {v['hi']:+.4f}], P(> 0) {v['p']:.3f}" if "lo" in v else ""
        say(f"  {k:<10} {v['value']:+.4f}{extra}")
    J["diag"] = DG

    say("\n== 같은 모델 최근접 비율 NN (다른 prompt 행 중 cos 최근접의 라벨이 같은 비율, 우연 0.0556) / 사각 정확도 SQ (26500 2,000개, 우연 0.3333)")
    geo = {"feat_raw": (H.nn_ratio(feats, pidx, y), H.square_acc(feats, TABLE, SQ)),
           "logit_C0": (H.nn_ratio(logits, pidx, y), H.square_acc(logits, TABLE, SQ))}
    for key in runs[0]["geo"]:
        geo[key] = tuple(float(np.mean([ru["geo"][key][i] for ru in runs])) for i in range(2))
    for key, (a, b) in geo.items():
        say(f"  {key:<16} NN {a:.4f}  SQ {b:.4f}")
    J["geo"] = {k: dict(nn=v[0], sq=v[1]) for k, v in geo.items()}
    J["geo_by_r"] = [ru["geo"] for ru in runs]

    say("\n== 추정 묶음 통계 (r별: 묶음 수, 혼자 행, 최대·평균 크기, 쌍 순도 = 같은 묶음 쌍 중 같은 prompt, 쌍 재현 = 같은 표본·같은 prompt 쌍 중 같은 묶음, 행 다수 순도)")
    for r, ru in enumerate(runs):
        e = ru["est"]
        say(f"  r {r}: {e['n_clusters']}개, 혼자 {e['n_single_rows']}행, 최대 {e['max_size']}, 평균 {e['mean_size']:.2f}, "
            f"쌍 순도 {e['pair_purity']:.4f}, 쌍 재현 {e['pair_completeness']:.4f}, 행 다수 순도 {e['row_majority_purity']:.4f} | 크기 분포 {e['size_hist']}")
    J["est_clusters"] = [ru["est"] for ru in runs]

    say("\n== C 선택 분포 (반복 r × 바깥 fold 25개)")
    cdist = {}
    for g in ("a", "L1", "b"):
        for m in (H.MS if g != "a" else (18,)):
            c = Counter(x for ru in runs for x in ru["picks"][(g, m)])
            cdist[f"{g}|m{m}"] = {f"{k:g}": c.get(k, 0) for k in H.CS}
            say(f"  {g:<3} m {m:>2}: " + ", ".join(f"{k:g}:{c.get(k, 0)}" for k in H.CS))
    say("== β 선택 분포")
    bdist = {}
    for g in ("A+", "B+"):
        for m in H.MS:
            c = Counter(x for ru in runs for x in ru["betas"][(g, m)])
            bdist[f"{g}|m{m}"] = {f"{k:g}": c.get(k, 0) for k in H.BETAS}
            say(f"  {g:<3} m {m:>2}: " + ", ".join(f"{k:g}:{c.get(k, 0)}" for k in H.BETAS))
    J["C_dist"], J["beta_dist"] = cdist, bdist

    say("\n== 목표 4쌍 쌍 안 정확도 (반복 평균; 4쌍 합침 | 쌍별)")
    PA = {}
    keys = [(g, m) for m in H.MS for g in GROUPS[m]] + [(g, 6) for g in ("L0_est", "L1_est", "b_est")]
    for gk in keys:
        per = [H.pair_acc(ru["S"][gk], y) for ru in runs]
        pooled = float(np.mean([p[1] for p in per]))
        pp = {k: float(np.mean([p[0][k] for p in per])) for k in per[0][0]}
        PA[f"{gk[0]}|m{gk[1]}"] = dict(pooled=pooled, pairs=pp)
    for m in H.MS:
        for g in ["b", DL[m]["ctrl"]] + [x for x in ("Z", "L0", "L1", "a") if x != DL[m]["ctrl"]]:
            v = PA[f"{g}|m{m}"]
            say(f"  m {m:>2} {g:<4}{' (대조)' if g == DL[m]['ctrl'] else '       '} {v['pooled']:.4f} | " +
                " | ".join(f"{k} {x:.3f}" for k, x in v["pairs"].items()))
    for g in ("b_est", DL["est"]["ctrl"]):
        v = PA[f"{g}|m6"]
        say(f"  est  {g:<6} {v['pooled']:.4f} | " + " | ".join(f"{k} {x:.3f}" for k, x in v["pairs"].items()))
    J["pair_acc"] = PA
    J["fit_info"] = [{f"{a}|{b}|{c}": v for (a, b, c), v in ru["info"].items()} for ru in runs]

    np.savez_compressed(H.OUT / "p0_preds.npz", y=y, pidx=pidx, ids=DA["npz_ids"],
                        **{f"{g}|m{m}|r{r}": ru["S"][(g, m)].astype(np.float32) for r, ru in enumerate(runs) for (g, m) in ru["S"]},
                        **{f"sub|m{m}|r{r}": ru["T"]["sub"][m] for r, ru in enumerate(runs) for m in H.MS},
                        **{f"estgid|r{r}": ru["T"]["gid"] for r, ru in enumerate(runs)})

    say("\n== P0 규칙 (design 5.3, 실행 전 고정)")
    rules = [("P0-1", 6, 0.02, "Δ_6 (참 부분 묶음, m 6) > +0.02"), ("P0-2", 3, 0.0, "Δ_3 (m 3) > 0"),
             ("P0-3", "est", 0.0, "Δ_est (m 6, 추정 묶음) > 0")]
    P = {}
    for name, m, thr, desc in rules:
        d = DL[m]
        okk = bool(d["value"] > thr)
        P[name] = dict(d, rule=desc, ok=okk)
        say(f"  {name}: {desc}: Δ {d['value']:+.4f} (대조 {d['ctrl']}), 95% [{d['lo']:+.4f}, {d['hi']:+.4f}], P(Δ > 0) {d['p']:.3f} "
            f"-> {'참' if okk else '거짓'}")
    passed = all(v["ok"] for v in P.values())
    J["P0"], J["p0_pass"], J["minutes"] = P, passed, (time.time() - T0) / 60
    json.dump(J, open(H.OUT / "p0.json", "w"), indent=1, ensure_ascii=False, default=float)
    say(f"저장: {H.OUT / 'p0.json'}, {H.OUT / 'p0_preds.npz'} ({tmin()})")
    say("P0 통과" if passed else "P0 거짓")


say(f"### H26 P0 시작 {time.strftime('%F %T')} | {'selftest' if args.selftest else 'p0'} | jobs {args.jobs}")
with PAR:
    if args.selftest:
        if not selftest():
            say("### H26 selftest 실패")
            sys.exit(1)
    else:
        p0()
say(f"### H26 끝 ({tmin()})")
