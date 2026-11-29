"""실험 11-H7 평가 (design.md 3~5장). CPU만 씁니다.

LoRA 분기 안에서 v9 LoRA(풀 전체)와 v4 LoRA(표본 풀)를 섞습니다.
  M_w = (1 − w) · lsm(S9, T9) + w · lsm(S4, T4),  T9 = best_t(S9), T4 = best_t(S4)
M_w를 v10의 lora_logits 자리에 넣고, 그 뒤는 v10과 같습니다
(LoRA 온도를 M_w에서 다시 고름, 블렌드 lora 0.6 / deb 0.2 / ng 0.2, 회사 게이트 LR 입력 ng·lora·deb, fold 밖 학습).

- v10 블렌드·게이트(gated), best_t, lsm, boot는 analysis_hard_pairs/ngram_source_balance_eval.py와 같은 코드(옮겨 씀).
- 후처리(topic_clusters, center_by_cluster, sinkhorn_balance, base_lp)와 fast_clusters는 H1 common.py를 import해서 씁니다.
- m 시나리오 규칙은 H1 sim.py와 같은 코드(옮겨 씀), 난수 default_rng([crc32(이름), seed]).
- γ(n_c) G2는 H6 gamma_cell.py를 그대로 읽어 씁니다.

사용: .venv/bin/python -I -W ignore analysis_v11/H7_lora_mix/h7_eval.py
      옵션(점검용): --checks-only (재현 점검 1~5만), --R 20, --scen m6,m3
"""
import argparse
import sys
import time
import traceback
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax, logsumexp
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "H1_assign"))
from common import (CLUSTER_DISTANCE, IX, K, LABELS, ROOT, SINKHORN, SINKHORN_MIN_ROWS, bas, base_lp,  # noqa: E402
                    fast_clusters, same_partition, sinkhorn_balance, topic_clusters)

T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--checks-only", action="store_true")
ap.add_argument("--R", type=int, default=20)
ap.add_argument("--scen", default="")
ap.add_argument("--out", default=str(ROOT / "out/v11/H7"))
args = ap.parse_args()

FAIL = "### H7 평가 실패"
DONE = "### H7 평가 끝"
H1_LOG = ROOT / "analysis_v11/H1_assign/logs/sim.log"

FAMILIES = {p: [i for i, l in enumerate(LABELS) if l.startswith(p)] for p in ("gpt", "gemini", "claude", "glm")}
GATE_ALPHA = dict(gpt=0.75, gemini=0.25, claude=0.5, glm=1.0)
FIXED = dict(lora=0.6, deb=0.2, ng=0.2)
GRID = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3)
W_N1 = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


# ---------------------------------------------------------------- 입력
z10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
z8 = np.load(ROOT / "analysis_v8/oof_v8.npz", allow_pickle=True)
z4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
y, fold, prompt = z4["y"], z4["fold"], z4["prompt_id"]
N = len(y)
folds = [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(5)]
S9 = z10["lora_logits"]   # v9 LoRA
S4 = z8["lora_logits"]    # v4 LoRA
NG, DEB = z10["ng_logits"], z10["deb_logits"]


# ---------------------------------------------------------------- ngram_source_balance_eval.py와 같은 함수
def lsm(x, t):
    x = x / t
    return x - logsumexp(x, axis=1, keepdims=True)


def best_t(s):
    return GRID[int(np.argmin([-lsm(s, t)[np.arange(len(y)), y].mean() for t in GRID]))]


def mix_lora(S9, S4, w, T9, T4):
    """LoRA 분기 안 섞기 (design 3.1절 1~2번). T9·T4는 OOF에서 고른 온도(test에도 같은 값).
    단계 B 노트북 셀에 같은 코드를 씁니다."""
    return (1 - w) * lsm(S9, T9) + w * lsm(S4, T4)


def gated(L, gate_keys=("ng", "lora", "deb")):
    """v10 블렌드 + 회사 게이트 (ngram_source_balance_eval.py의 gated()와 같은 계산).
    L: 온도 보정한 분기 log 확률 dict. 게이트 LR 입력은 gate_keys의 분기 (기본 v10: ng, lora, deb).
    반환: blend, out(게이트 뒤), spec_acc(회사별 특화 LR의 회사 안 정확도)."""
    blend = sum(FIXED[k] * L[k] for k in FIXED)
    out = blend.copy()
    spec_acc = {}
    for name, cols in FAMILIES.items():
        feat = np.hstack([L[k][:, cols] for k in gate_keys])
        spec = np.zeros((len(y), len(cols)))
        for a, b in folds:
            r = a[np.isin(y[a], cols)]
            spec[b] = LogisticRegression(C=1.0, max_iter=3000).fit(
                feat[r], np.searchsorted(cols, y[r])).predict_log_proba(feat[b])
        inC = np.isin(y, cols)
        spec_acc[name] = float((spec[inC].argmax(1) == np.searchsorted(cols, y[inC])).mean())
        sub = out[:, cols]
        mass = logsumexp(sub, axis=1, keepdims=True)
        new = log_softmax((1 - GATE_ALPHA[name]) * (sub - mass) + GATE_ALPHA[name] * spec, axis=1) + mass
        out[:, cols] = np.where(np.isin(out.argmax(1), cols)[:, None], new, sub)
    return blend, out, spec_acc


L_FIXED = {"ng": lsm(NG, best_t(NG)), "deb": lsm(DEB, best_t(DEB))}
T9, T4 = best_t(S9), best_t(S4)
L9, L4 = lsm(S9, T9), lsm(S4, T4)


def run_arm(M, gate_extra=None):
    """M: LoRA 로짓 자리에 넣을 행렬. LoRA 온도를 M에서 다시 고르고 v10 블렌드 + 게이트."""
    T = best_t(M)
    L = dict(L_FIXED, lora=lsm(M, T))
    keys = ("ng", "lora", "deb")
    if gate_extra is not None:
        L.update(gate_extra)
        keys = ("ng", "v9", "v4", "deb")
    blend, out, spec_acc = gated(L, keys)
    return dict(T=T, L_lora=L["lora"], blend=blend, G=out, spec_acc=spec_acc)


# ---------------------------------------------------------------- 텍스트(군집)
csv = next(p for p in (ROOT / "data/train.csv", ROOT / "data/name-that-llm/train.csv") if p.exists())
train = pd.read_csv(csv).set_index("id").loc[z10["ids"]].reset_index()
assert (train.model.map(IX).values == y).all()
TEXT = train.text.values
PROMPT = train.prompt_id.values
ALL = np.arange(N)


def main():
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"== 0. 입력 {el()}")
    log(f"  OOF {N}행, 라벨 {K}개, 프롬프트 {len(np.unique(prompt))}개, fold {np.bincount(fold).tolist()}")
    log(f"  분기 온도 (전체 OOF NLL 최소, GRID {GRID}): T9 (v9 LoRA) {T9}, T4 (v4 LoRA) {T4}, "
        f"n-gram {best_t(NG)}, DeBERTa {best_t(DEB)}")
    top_diff = float((S9.argmax(1) != S4.argmax(1)).mean())
    log(f"  1순위가 갈리는 지문 비율 (v9 vs v4 argmax): {top_diff:.3f}")

    # ------------------------------------------------------------ 재현 점검 1~5 (design 3.5절)
    log(f"\n== 1. 재현 점검 (design 3.5절) {el()}")
    d1 = float(np.abs(z4["lora_oof"] - z8["lora_logits"]).max())
    same_y = bool((z10["y"] == y).all() and (z8["y"] == y).all())
    same_ids = bool((z8["ids"] == z10["ids"]).all())
    ok1 = d1 == 0.0 and same_y and same_ids
    log(f"  점검 1: oof_v4 lora_oof − oof_v8 lora_logits 최대 절대 차이 {d1:.3g} (기대 0), "
        f"y가 oof_v10·oof_v8·oof_v4에서 같음 {same_y}, ids가 oof_v8·oof_v10에서 같음 {same_ids} "
        f"(fold는 oof_v4 순서 그대로) -> {'통과' if ok1 else '실패'}")
    ba9, ba4 = bas(y, S9.argmax(1)), bas(y, S4.argmax(1))
    ok2 = f"{ba9:.4f}" == "0.6072" and f"{ba4:.4f}" == "0.5631"
    log(f"  점검 2: LoRA 단독 argmax OOF BA v9 {ba9:.4f} (기대 0.6072), v4 {ba4:.4f} (기대 0.5631) -> "
        f"{'통과' if ok2 else '실패'}")

    # BASE = v10 경로 그대로 (lora 자리에 S9)
    _, G_base_direct, _ = gated(dict(L_FIXED, lora=L9))
    base = run_arm(S9)
    assert base["T"] == T9
    assert np.array_equal(base["G"], G_base_direct)
    log(f"  게이트 OOF 계산 시간 확인 {el()}")
    cl_slow = topic_clusters(TEXT.tolist(), CLUSTER_DISTANCE)
    cl_fast = fast_clusters(TEXT.tolist(), CLUSTER_DISTANCE)
    part_ok = same_partition(cl_slow, cl_fast)
    m2_base = bas(y, base["G"].argmax(1))
    m3_base = bas(y, base_lp(base["G"], cl_slow).argmax(1))
    ok3 = f"{m2_base:.4f}" == "0.6387" and f"{m3_base:.4f}" == "0.6586"
    log(f"  점검 3: BASE M2 (게이트 뒤 argmax OOF BA) {m2_base:.4f} (기대 0.6387), BASE M3 (test 경로 OOF BA: "
        f"topic_clusters 거리 0.9 묶음 {len(np.unique(cl_slow))}개, 중심화 0.5 → Sinkhorn) {m3_base:.4f} (기대 0.6586) "
        f"-> {'통과' if ok3 else '실패'} | fast_clusters와 topic_clusters 분할 같음 {part_ok}")

    w0 = run_arm(mix_lora(S9, S4, 0.0, T9, T4))
    d4 = float(np.abs(w0["G"] - base["G"]).max())
    d4_l = float(np.abs(w0["L_lora"] - L9).max())
    n4 = int((w0["G"].argmax(1) != base["G"].argmax(1)).sum())
    w0_m3 = base_lp(w0["G"], cl_slow).argmax(1)
    b_m3 = base_lp(base["G"], cl_slow).argmax(1)
    n4_m3 = int((w0_m3 != b_m3).sum())
    # 설계 기준(점수 최대 절대 차이 ≤ 1e-9)은 float32 로짓의 재정규화 오차(lsm(M_0, 1) − L9 ≈ 5e-7)를 게이트 LR(lbfgs, tol 1e-4)이
    # 키워서 지킬 수 없습니다. S2에 물었으나 답이 없어 S3이 선택지 A로 정함: T_lora = 1이고 게이트 뒤 argmax가 다른 지문 0개.
    ok4 = w0["T"] == 1 and n4 == 0
    log(f"  점검 4: w = 0에서 다시 고른 T_lora {w0['T']} (기대 1), 게이트 뒤 argmax가 BASE와 다른 지문 {n4}개 (기준 0) "
        f"-> {'통과' if ok4 else '실패'}")
    log(f"          참고(설계 기준 ≤ 1e-9는 지킬 수 없음): 게이트 뒤 점수 − BASE 최대 절대 차이 {d4:.3g}, "
        f"재보정한 L_lora − L9 최대 절대 차이 {d4_l:.3g} (float32), M3 예측이 다른 지문 {n4_m3}개, "
        f"M3 BA w0 {bas(y, w0_m3):.4f} / BASE {bas(y, b_m3):.4f}. 원인: float32 재정규화 오차를 게이트 LR(lbfgs) 최적화가 키움. "
        f"군 비교에 섞이는 LR 최적화 잡음의 크기로 봅니다 (추정)")

    M_raw = 0.8 * log_softmax(S9, axis=1) + 0.2 * log_softmax(S4, axis=1)
    m1_raw = bas(y, M_raw.argmax(1))
    ok5 = f"{m1_raw:.4f}" == "0.6135"
    log(f"  점검 5: D-raw (0.8·log_softmax(S9) + 0.2·log_softmax(S4), 온도 없음) LoRA 단독 argmax OOF BA {m1_raw:.4f} "
        f"(S1 예비값 0.6135) -> {'같음' if ok5 else '다름 (멈추지 않음, 보고에 적음)'}")
    if not (ok1 and ok2 and ok3 and ok4 and part_ok):
        log(f"{FAIL}: 재현 점검")
        sys.exit(2)
    if args.checks_only:
        log(f"  --checks-only: 점검 1~5만 돌렸습니다. {el()}")
        return

    # ------------------------------------------------------------ 군 계산
    log(f"\n== 2. 군 계산 {el()}")
    ARMS = {"BASE": base}
    ARMS["C1"] = run_arm(mix_lora(S9, S4, 0.2, T9, T4))
    log(f"  C1 끝 {el()}")
    # N1: fold k 밖 4개 fold에서 LoRA 단독 argmax BA가 가장 높은 w (같으면 작은 w)
    MW = {w: mix_lora(S9, S4, w, T9, T4) for w in W_N1}
    M_n1 = np.zeros_like(S9)
    w_k, sel_tab = [], []
    for k, (a, b) in enumerate(folds):
        scores = {w: bas(y[a], MW[w][a].argmax(1)) for w in W_N1}
        best = W_N1[0]
        for w in W_N1[1:]:
            if scores[w] > scores[best]:
                best = w
        w_k.append(best)
        sel_tab.append(scores)
        M_n1[b] = MW[best][b]
    ARMS["N1"] = run_arm(M_n1)
    log(f"  N1 끝 {el()}")
    log("  N1 fold k 밖 행의 LoRA 단독 argmax BA (w = " + " / ".join(f"{w}" for w in W_N1) + ") → 고른 w_k:")
    for k in range(5):
        log(f"    fold {k}: " + " / ".join(f"{sel_tab[k][w]:.4f}" for w in W_N1) + f" → w_{k} = {w_k[k]}")
    log(f"  N1 고른 w_k (fold 0~4): {w_k}")
    ARMS["D-w0"] = w0  # S2 지시: w = 0 군(run_arm(mix_lora(w=0))). 게이트 LR 최적화 잡음의 크기, 판정에 안 씀
    for w in (0.1, 0.3, 0.5, 1.0):
        ARMS[f"D-w{w}"] = run_arm(mix_lora(S9, S4, w, T9, T4))
    ARMS["D-raw"] = run_arm(M_raw)
    c1 = ARMS["C1"]
    blend_c1 = dict(L_FIXED, lora=c1["L_lora"])
    _, G_g2, spec_g2 = gated(dict(blend_c1, v9=L9, v4=L4), ("ng", "v9", "v4", "deb"))
    ARMS["D-gate2"] = dict(T=c1["T"], L_lora=c1["L_lora"], blend=c1["blend"], G=G_g2, spec_acc=spec_g2)
    log(f"  진단 군 끝 {el()}")
    NAMES = list(ARMS)

    for nm, A in ARMS.items():
        A["p1"] = A["L_lora"].argmax(1)
        A["pb"] = A["blend"].argmax(1)
        A["p2"] = A["G"].argmax(1)
        A["M3lp"] = base_lp(A["G"], cl_slow)
        A["p3"] = A["M3lp"].argmax(1)
        for m in ("1", "b", "2", "3"):
            A[f"M{m}"] = bas(y, A[f"p{m}"])
    log(f"  M3 후처리 끝 {el()}")

    # ------------------------------------------------------------ m 시나리오 (design 3.4절, H1 sim.py와 같은 규칙)
    SIM_ARMS = ["BASE", "C1", "N1"]
    G_ALL = {a: ARMS[a]["G"] for a in SIM_ARMS}
    _ns = dict(np=np)
    exec(compile((ROOT / "analysis_v11/H6_gamma_nc/gamma_cell.py").read_text(encoding="utf-8"), "gamma_cell.py", "exec"), _ns)
    G2_FN, center_gamma = _ns["GAMMA_FNS"]["G2"], _ns["center_by_cluster_gamma"]

    def post_g2(S, cl):
        lp = center_gamma(S, cl, G2_FN)
        if len(S) >= SINKHORN_MIN_ROWS:
            lp = sinkhorn_balance(lp, SINKHORN["rho"], SINKHORN["n_iter"], SINKHORN["damping"])
        return lp

    POSTS = {"T-v10": base_lp, "T-G2": post_g2}

    SCEN = {}

    def scen(name, group, R1=False):
        def deco(f):
            SCEN[name] = (group, f, R1)
            return f
        return deco

    PROMPTS = np.unique(PROMPT)
    P_ROWS = {p: np.where(PROMPT == p)[0] for p in PROMPTS}

    def sub_m(rng, m):
        keep = []
        for p in PROMPTS:
            mm = m(rng) if callable(m) else m
            r = P_ROWS[p]
            keep.append(rng.choice(r, min(mm, len(r)), replace=False))
        return np.sort(np.concatenate(keep))

    def plain(rows):
        return dict(rows=rows, yy=y[rows])

    for m in (12, 9, 6, 3):
        scen(f"m{m}", "P")(lambda rng, m=m: plain(sub_m(rng, m)))
    scen("m18", "P", R1=True)(lambda rng: plain(ALL.copy()))
    scen("mvar", "P")(lambda rng: plain(sub_m(rng, lambda r: int(r.integers(2, 19)))))

    @scen("imb", "P")
    def _imb(rng):
        q = rng.uniform(0.4, 1.0, K)
        return plain(np.where(rng.random(N) < q[y])[0])

    scen("m2", "H")(lambda rng: plain(sub_m(rng, 2)))

    ORDER = ["m18", "m12", "m9", "m6", "m3", "mvar", "imb", "m2"]
    assert set(ORDER) == set(SCEN)
    if args.scen:
        want = args.scen.split(",")
        assert all(s in SCEN for s in want), f"모르는 시나리오: {want}"
        ORDER = [s for s in ORDER if s in want]
    FULL = len(ORDER) == len(SCEN) and args.R == 20

    def make(name, seed):
        rng = np.random.default_rng([zlib.crc32(name.encode()), seed])
        return SCEN[name][1](rng)

    log(f"\n== 3. m 시나리오 (거리 {CLUSTER_DISTANCE}, R = {args.R}, m18은 R = 1; 군 {SIM_ARMS} × 후처리 {list(POSTS)}) {el()}")
    recs = []
    for name in ORDER:
        group, _, r1 = SCEN[name]
        for seed in range(1 if r1 else args.R):
            d = make(name, seed)
            rows, yy = d["rows"], d["yy"]
            cl = fast_clusters(TEXT[rows].tolist(), CLUSTER_DISTANCE)
            rec = dict(scen=name, group=group, seed=seed, n=len(rows), n_clusters=len(np.unique(cl)))
            preds = {}
            for pn, fn in POSTS.items():
                for a in SIM_ARMS:
                    preds[(pn, a)] = fn(G_ALL[a][rows], cl).argmax(1)
                    rec[f"ba_{pn}_{a}"] = bas(yy, preds[(pn, a)])
                for a in SIM_ARMS[1:]:
                    rec[f"d_{pn}_{a}"] = rec[f"ba_{pn}_{a}"] - rec[f"ba_{pn}_BASE"]
                    ch = preds[(pn, a)] != preds[(pn, "BASE")]
                    rec[f"chg_{pn}_{a}"] = int(ch.sum())
                    rec[f"fix_{pn}_{a}"] = int((ch & (preds[(pn, a)] == yy)).sum())
                    rec[f"brk_{pn}_{a}"] = int((ch & (preds[(pn, "BASE")] == yy)).sum())
            for a in SIM_ARMS:  # 참고: G2 후처리 − v10 후처리 (같은 군)
                rec[f"d_G2vsV10_{a}"] = rec[f"ba_T-G2_{a}"] - rec["ba_T-v10_BASE"]
            recs.append(rec)
        log(f"  {name:6s} 끝 {el()}")
    df = pd.DataFrame(recs)
    csv_path = out_dir / "sim_runs.csv"
    df.to_csv(csv_path, index=False)
    log(f"  반복별 값: {csv_path} ({len(df)}행)")
    agg = df.groupby("scen", sort=False)

    # 재현 점검 6
    log(f"\n== 4. 재현 점검 6: BASE (T-v10) 평균 BA vs H1 sim.log 1-2절 BASE 열 {el()}")
    lines = H1_LOG.read_text(encoding="utf-8").splitlines()
    i0 = next(i for i, s in enumerate(lines) if s.startswith("-- 1-2."))
    i1 = next(i for i, s in enumerate(lines) if s.startswith("-- 1-3."))
    ref = {}
    for s in lines[i0 + 1:i1]:
        t = s.split()
        if len(t) >= 3 and t[1] in ("[P]", "[H]", "[S]"):
            ref[t[0]] = t[2]
    ok6 = True
    for name in ORDER:
        mine = f"{agg.get_group(name)['ba_T-v10_BASE'].mean():.4f}"
        if SCEN[name][2] or args.R == 20:
            same = mine == ref.get(name)
            ok6 &= same
            log(f"  {name:6s} BASE 평균 BA {mine} | sim.log {ref.get(name)} | {'같음' if same else '다름'}")
        else:
            log(f"  {name:6s} BASE 평균 BA {mine} | sim.log {ref.get(name)} | R = {args.R}라 비교 안 함")
    log(f"  점검 6 -> {'통과' if ok6 else '실패'}")
    if not ok6:
        log(f"{FAIL}: 재현 점검")
        sys.exit(2)

    # ------------------------------------------------------------ 저장
    np.savez_compressed(out_dir / "scores.npz", y=y, ids=z10["ids"], fold=fold, arms=np.array(NAMES),
                        N1_w_k=np.array(w_k), T9=T9, T4=T4,
                        **{f"G_{a}": ARMS[a]["G"] for a in NAMES}, **{f"M3lp_{a}": ARMS[a]["M3lp"] for a in NAMES},
                        **{f"T_lora_{a}": ARMS[a]["T"] for a in NAMES})
    log(f"  군별 게이트 뒤 점수 G_<군>, M3 점수 M3lp_<군>: {out_dir / 'scores.npz'}")

    # ------------------------------------------------------------ 결과: OOF 지표
    log(f"\n== 5. 군별 OOF 지표 (M1 LoRA 분기 단독 argmax BA, Mb 블렌드 argmax BA, M2 게이트 뒤 argmax BA, "
        f"M3 test 경로 OOF BA) {el()}")
    log(f"  {'군':8s} {'T_lora':>6s} {'M1':>7s} {'Mb':>7s} {'M2':>7s} {'M3':>7s}")
    for a in NAMES:
        A = ARMS[a]
        log(f"  {a:8s} {A['T']:6g} {A['M1']:7.4f} {A['Mb']:7.4f} {A['M2']:7.4f} {A['M3']:7.4f}")

    # bootstrap (boot()와 같은 표본: seed 0, 프롬프트 150개 복원 추출 1,000회)
    rng = np.random.default_rng(0)
    ups = np.unique(prompt)
    rows_u = {u: np.where(prompt == u)[0] for u in ups}
    BOOT = [np.concatenate([rows_u[u] for u in rng.choice(ups, len(ups))]) for _ in range(1000)]

    def boot_d(pa, pb):
        d = np.array([bas(y[i], pb[i]) - bas(y[i], pa[i]) for i in BOOT])
        return bas(y, pb) - bas(y, pa), np.percentile(d, 2.5), np.percentile(d, 97.5), float(np.mean(d > 0))

    log("\n-- 5-1. Δ = 군 − BASE: 점 추정 [프롬프트 150개 단위 paired bootstrap 1,000회 seed 0 95% 구간] P(Δ>0)")
    log(f"  {'군':8s} | {'M1':^36s} | {'Mb':^36s} | {'M2':^36s} | {'M3':^36s}")
    RES = {}
    for a in NAMES[1:]:
        cells = []
        for m in ("1", "b", "2", "3"):
            r = boot_d(ARMS["BASE"][f"p{m}"], ARMS[a][f"p{m}"])
            RES[(a, m)] = r
            cells.append(f"{r[0]:+.4f} [{r[1]:+.4f}, {r[2]:+.4f}] P {r[3]:.3f}")
        log(f"  {a:8s} | " + " | ".join(f"{c:36s}" for c in cells))

    log("\n-- 5-2. fold별 M2 Δ (fold 행의 게이트 뒤 argmax BA 차이), 양수 fold 수 (Δ = 0은 양수 아님)")
    POS = {}
    for a in NAMES[1:]:
        dk = [bas(y[b], ARMS[a]["p2"][b]) - bas(y[b], ARMS["BASE"]["p2"][b]) for _, b in folds]
        POS[a] = int(sum(d > 0 for d in dk))
        log(f"  {a:8s} " + " ".join(f"{d:+.4f}" for d in dk) + f" | 양수 {POS[a]}/5")

    log("\n-- 5-3. 게이트 뒤 예측이 BASE와 달라진 지문 수 (고침 = 군이 맞음 / 망침 = BASE가 맞음)")
    pB = ARMS["BASE"]["p2"]
    for a in NAMES[1:]:
        p = ARMS[a]["p2"]
        ch = p != pB
        log(f"  {a:8s} 달라짐 {int(ch.sum()):4d} | 고침 {int((ch & (p == y)).sum()):3d}, 망침 {int((ch & (pB == y)).sum()):3d}")

    log("\n-- 5-4. 라벨별 recall 변화 (게이트 뒤, 군 − BASE, |변화| ≥ 0.01)")
    for a in NAMES[1:]:
        p = ARMS[a]["p2"]
        items = []
        for i in range(K):
            d = (p[y == i] == i).mean() - (pB[y == i] == i).mean()
            if abs(d) >= 0.01:
                items.append(f"{LABELS[i]} {d:+.3f}")
        log(f"  {a:8s} " + (", ".join(items) if items else "(없음)"))

    log("\n-- 5-5. 회사 안 정확도 (정답이 그 회사인 지문에서 회사 열 argmax가 맞는 비율): 게이트 뒤 | 특화 LR")
    log(f"  {'군':8s} " + " | ".join(f"{f:^15s}" for f in FAMILIES))
    for a in NAMES:
        cells = []
        for f, cols in FAMILIES.items():
            inC = np.isin(y, cols)
            acc = (ARMS[a]["G"][inC][:, cols].argmax(1) == np.searchsorted(cols, y[inC])).mean()
            cells.append(f"{acc:.3f} | {ARMS[a]['spec_acc'][f]:.3f}")
        log(f"  {a:8s} " + " | ".join(f"{c:^15s}" for c in cells))

    # ------------------------------------------------------------ 결과: m 시나리오
    log(f"\n== 6. m 시나리오 결과{'' if FULL else ' — 일부 시나리오 또는 R ≠ 20이라 참고용'}")
    P6 = [s for s in ("m18", "m12", "m9", "m6", "m3", "mvar") if s in ORDER]
    SIMD = {}
    for pn in POSTS:
        log(f"\n-- 6-{list(POSTS).index(pn) + 1}. 후처리 {pn}"
            + (" (중심화 γ 0.5 고정 → Sinkhorn(지문 200개 이상) → argmax, 후보 조건에 씀)" if pn == "T-v10"
               else " (H6 γ(n_c) = 0.5 + 0.5·(n_c − 2)/16 → Sinkhorn → argmax, 참고)"))
        log(f"  평균 BA (반복 평균): {'시나리오':8s} " + " ".join(f"{a:>8s}" for a in SIM_ARMS))
        for name in ORDER:
            g = agg.get_group(name)
            log(f"    {name:6s} [{SCEN[name][0]}] " + " ".join(f"{g[f'ba_{pn}_{a}'].mean():8.4f}" for a in SIM_ARMS))
        log(f"  평균 Δ = 군 − BASE (같은 표본·같은 후처리): 평균 Δ [반복 최소, 최대] Δ>0 반복 비율 | 달라짐 (고침/망침) 반복 평균")
        for name in ORDER:
            g = agg.get_group(name)
            cells = []
            for a in SIM_ARMS[1:]:
                dv = g[f"d_{pn}_{a}"]
                SIMD[(pn, name, a)] = float(dv.mean())
                cells.append(f"{a} {dv.mean():+.4f} [{dv.min():+.4f},{dv.max():+.4f}] {np.mean(dv > 0):.2f} | "
                             f"{g[f'chg_{pn}_{a}'].mean():6.1f} ({g[f'fix_{pn}_{a}'].mean():5.1f}/{g[f'brk_{pn}_{a}'].mean():5.1f})")
            log(f"    {name:6s} [{SCEN[name][0]}] " + "  ||  ".join(cells))
        for a in SIM_ARMS[1:]:
            dbar = float(np.mean([SIMD[(pn, s, a)] for s in P6])) if P6 else np.nan
            SIMD[(pn, "Pbar", a)] = dbar
            log(f"    {a} P 평균 Δ̄ (P 6개 시나리오 평균 Δ의 같은 가중 평균) {dbar:+.4f}")
    log("\n-- 6-3. 참고: T-G2 후처리 군 − T-v10 후처리 BASE (H6 G2와 함께 쓸 때의 합친 효과), 평균 Δ")
    for name in ORDER:
        g = agg.get_group(name)
        log(f"    {name:6s} " + " | ".join(f"{a}+G2 {g[f'd_G2vsV10_{a}'].mean():+.4f}" for a in SIM_ARMS))
    for a in SIM_ARMS:
        log(f"    {a}+G2 P 평균 Δ̄ {np.mean([agg.get_group(s)[f'd_G2vsV10_{a}'].mean() for s in P6]):+.4f}")

    # ------------------------------------------------------------ 판정 조건 (design 4·5장)
    log(f"\n== 7. 판정 조건 (design 4장, 실행 전 고정){'' if FULL else ' — 참고용 실행'} {el()}")
    d2, lo2, hi2, p2 = RES[("C1", "2")]
    dn1 = RES[("N1", "2")][0]
    c = [d2 >= 0.003, p2 >= 0.90, POS["C1"] >= 4, dn1 > 0]
    log(f"  (a) C1 M2 Δ (게이트 뒤 OOF BA, C1 − BASE) {d2:+.4f} ≥ +0.0030 -> {tf(c[0])}")
    log(f"  (b) C1 M2 bootstrap P(Δ>0) {p2:.3f} ≥ 0.90 -> {tf(c[1])}  (95% 구간 [{lo2:+.4f}, {hi2:+.4f}])")
    log(f"  (c) C1 fold별 M2 Δ > 0인 fold 수 {POS['C1']}/5 ≥ 4 -> {tf(c[2])}")
    log(f"  (d) N1 M2 Δ (점 추정) {dn1:+.4f} > 0 -> {tf(c[3])}  (N1 w_k {w_k})")
    rej = [d2 <= 0, p2 < 0.70]
    log(f"  기각 조건: C1 M2 Δ ≤ 0 {tf(rej[0])}, P < 0.70 {tf(rej[1])}")
    if all(c):
        concl = "채택 ((a)~(d) 모두 참)"
    elif any(rej):
        concl = "기각 (" + ", ".join(n for n, v in zip(["Δ ≤ 0", "P < 0.70"], rej) if v) + ")"
    else:
        concl = "보류 (채택 조건 가운데 거짓: " + ", ".join(n for n, v in zip("abcd", c) if not v) + ")"

    log(f"\n== 8. v11 후보 조건 (design 5장, 채택일 때만 씀)")
    dm3 = RES[("C1", "3")][0]
    pbar = SIMD.get(("T-v10", "Pbar", "C1"), np.nan)
    dimb = SIMD.get(("T-v10", "imb", "C1"), np.nan)
    k5 = [dm3 >= 0, pbar >= 0, dimb >= -0.003]
    log(f"  (1) C1 M3 Δ (test 경로 OOF BA) {dm3:+.4f} ≥ 0 -> {tf(k5[0])}")
    log(f"  (2) T-v10 C1 P 평균 Δ̄ {pbar:+.4f} ≥ 0 -> {tf(k5[1])}")
    log(f"  (3) T-v10 C1 imb 평균 Δ {dimb:+.4f} ≥ −0.0030 -> {tf(k5[2])}")
    if all(c):
        concl += ", 후보 조건 " + ("모두 참 → 후보 만듦" if all(k5) else "거짓 있음 → 채택(후보 없음)")
    log(f"\n  결론 후보 (design 4장 규칙, 판정은 S2): {concl}{'' if FULL else ' — 참고용 실행'}")
    if not ok5:
        log(f"  주의: 재현 점검 5 다름 (D-raw LoRA 단독 BA {m1_raw:.4f}, S1 예비값 0.6135)")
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
