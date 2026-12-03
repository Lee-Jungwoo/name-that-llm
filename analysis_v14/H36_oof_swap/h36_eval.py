"""실험 14-H36 평가: 기존 5 fold OOF로 블렌드 한 자리 교체를 nested로 고름 (design.md 3·4장). CPU만, 학습은 게이트 LR뿐.

구성 a = BASE(v11 그대로) 또는 (자리 s, 후보 c): 자리 s의 로짓만 후보로 바꿉니다. 블렌드 가중치는 자리에 붙음(lora 0.6 / deb 0.2 / ng 0.2),
회사 게이트 α·C, Sinkhorn(ρ 0.35, 10회, damping 0.5), G2 γ(n_c)는 v11 그대로입니다. 후보 집합 M·R은 h36_cands.py가 쓴
out/v14/H36/cands.json에서 읽습니다.

바깥 fold k마다 (design 3.1):
  1. 온도: 세 자리 모두 fold ≠ k 행의 OOF NLL로 best_t (h1lib, 같은 그리드).
  2. 회사별 특화 LR: fold k 행은 fold ≠ k 행으로, 안쪽 fold j ≠ k 행은 fold ∉ {j, k} 행으로 학습 (엄격한 nested).
  3. 블렌드 → 게이트 = G^(k)_a (2,699 × 18).
  안쪽 점수 (fold ≠ k 행만):
  - G2 안쪽 Δ̄ (주): P 6개 시나리오(m18, m12, m9, m6, m3, mvar; sim_h25.py 시나리오 코드, 행 집합만 안쪽, 같은 난수 규칙, R 20, m18은 R 1)
    → G^(k)_a[src] → 군집 중심화 G2 γ(n_c) → 200행 이상이면 Sinkhorn → argmax. 시나리오 평균 BA의 a − BASE 차이를 P 6개로 평균.
  - SK 안쪽 Δ (NEST_SK 고르기용): Sinkhorn(G^(k)_a[안쪽]) argmax BA − BASE.
  고르기: a*_k = argmax Δ̄_in. 가장 큰 값 ≤ 0이면 BASE, 동률(차이 < 1e-9)이면 BASE, 그다음 표 순서(LoRA → DeBERTa → n-gram).
이어 붙이기 (3.2): S_NEST의 fold k 행 = G^(k)_{a*_k}[fold k 행]. BASE_N도 같게(a = BASE). SK = Sinkhorn(전체) argmax BA.
G2 test 경로 = sim_h25.py 시나리오 17개를 전체 행에서 그대로 돌리고 점수만 S_NEST·S_BASE_N·V11로 넣음.
참고 (3.3): NEST_SK(SK 안쪽으로 고름), NEST_R(집합 R), 자리별 NEST 3개, 고정 교체 표(FX_a: nested 온도, 전체 행),
  전체 OOF 고르기(FT_a: v11처럼 전체 OOF 온도·5 fold 특화 LR = 커널 배포 방식, G2 Δ̄(FT_a − V11)로 고른 a_full), 선택 안정성.

계산 경로 두 가지 (각 원본과 같게):
  - SK 계열(SK 지표, SK 안쪽 Δ, R1·R2·R5): h1lib.lsm 로그 소프트맥스 + h1lib.sinkhorn_balance (h25_eval.py와 같음).
  - G2 계열(G2 안쪽 Δ̄, G2 test 경로, R3): common._lsm(logsumexp) + common.sinkhorn_balance (sim_h25.py와 같음).
  같은 구성·fold에서 두 경로는 로짓 계산 식만 다르고(1e-6 정도), 고르기는 G2 계열 값으로만 합니다.

재현 점검 (4.1): R1 V11 M0/M1/M2/SK, R2 고정 교체 L_8B·L_V4·L_S43·L_S44의 전체 OOF 온도 SK Δ − V11, R3 V11 test 경로 = v12-H3 sim_runs ba_BASE,
  R4 후보 M0 = 기록(cands.json), R5 BASE_N SK − V11 SK, R6 selftest(후보 = 그 자리 v11 사본), R7 plant(정답 누수 후보),
  R8 엄격 nested(fold k 라벨을 0으로 바꿔 안쪽 점수를 다시 계산해도 a*_k·Δ̄_in·SK 안쪽 Δ가 같음).
h1lib.py·common.py는 import만, gamma_cell.py는 읽어서 exec만 합니다. 다른 가설 파일은 고치지 않습니다.

사용: .venv/bin/python -I -W ignore analysis_v14/H36_oof_swap/h36_eval.py [--selftest | --plant]
      --selftest: R6 (모든 후보 = 그 자리 v11 로짓 사본, 집합 R 전체). R1·R2(실제 파일)·R3·R5도 함.
      --plant   : R7 (집합 M + LoRA 자리 정답 누수 후보 PLANT) + R8. 바깥 G2 경로는 돌리지 않음.
      본 평가   : 집합 R 전체 (판정은 M), R1 ~ R5, R8, 바깥 G2 경로.
      --nboot, --R, --limit 는 점검용 (본 실행은 기본값).
"""
import argparse
import json
import sys
import time
import traceback
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis_v12" / "H1_blend_w"))
sys.path.insert(0, str(ROOT / "analysis_v11" / "H1_assign"))
import common as CM  # noqa: E402  (analysis_v11/H1_assign/common.py, import만)
from h1lib import (DEB_PATHS, FAMILIES, GATE_C, LABELS, W_BASE, Blend, best_t, load_base, load_deb,  # noqa: E402
                   lsm, sinkhorn_balance)

DONE, FAIL = "### H36 평가 끝", "### H36 평가 실패"
T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--plant", action="store_true")
ap.add_argument("--nboot", type=int, default=1000)
ap.add_argument("--R", type=int, default=20)
ap.add_argument("--limit", type=int, default=0, help="점검용: 후보를 앞에서 n개만")
args = ap.parse_args()
MODE = "selftest" if args.selftest else ("plant" if args.plant else "main")
SUFFIX = {"selftest": "_selftest", "plant": "_plant", "main": ""}[MODE]
OUT = ROOT / "out/v14/H36"
K = len(LABELS)
L2I = {l: i for i, l in enumerate(LABELS)}
SLOTS = ("ng", "lora", "deb")
SLOT_ORDER = ("lora", "deb", "ng")
FULLRUN = args.nboot == 1000 and args.R == 20 and args.limit == 0
V11_REF = dict(M0=0.6072, M1=0.6342, M2=0.6420, SK=0.6446)  # R1
R1_TOL = 0.0005
R2_REF = dict(L_8B=-0.0022, L_V4=-0.0096, L_S43=-0.0015, L_S44=-0.0044)  # R2
R2_TOL = 0.0002
R5_TOL = 0.0020
R4_TOL = 0.0005
H3_CSV = ROOT / "out/v12/H3/sim_runs.csv"
P6 = ["m18", "m12", "m9", "m6", "m3", "mvar"]
P7 = P6 + ["imb"]
ORDER17 = ["m18", "m12", "m9", "m6", "m3", "mvar", "imb", "m2", "merge_m18_f0.3", "merge_m9_f0.1", "dup_f0.25",
           "m1", "merge_m9_f0.3", "merge_m9_f0.5", "dup_f1.0", "dup_m6_f0.5", "iid"]
GROUP = {**{s: "P" for s in P7}, **{s: "H" for s in ("m2", "merge_m18_f0.3", "merge_m9_f0.1", "dup_f0.25")},
         **{s: "S" for s in ("m1", "merge_m9_f0.3", "merge_m9_f0.5", "dup_f1.0", "dup_m6_f0.5", "iid")}}
R1SC = {"m18", "merge_m18_f0.3"}
FAB, G37, GLM, FLASH, KIMI = "claude-fable-5", "gemini-3.7-flash", "glm-5.3", "glm-5.3-flash", "kimi-k3"
PAIRS4 = [(G37, "gemini-3.8-flash"), (GLM, FLASH), (FAB, GLM), (FAB, FLASH)]
V12_PAIRS = [(G37, "gemini-3.8-flash"), (GLM, FLASH), (FAB, FLASH), (FAB, GLM), ("gpt-5.6-luna", "gpt-5.6-sol"),
             ("gemini-3.6-flash", G37), ("gpt-5.6-sol", "gpt-5.6-terra"), ("gpt-5.5", KIMI)]
C1_SK, C1_P, C1_FOLD, C3_MIN = 0.004, 0.90, 4, -0.0030

_ns = dict(np=np)
exec(compile((ROOT / "analysis_v11/H6_gamma_nc/gamma_cell.py").read_text(encoding="utf-8"), "gamma_cell.py", "exec"), _ns)
G2FN, center_by_cluster_gamma = _ns["GAMMA_FNS"]["G2"], _ns["center_by_cluster_gamma"]
FNS = {"h1": lsm, "sim": CM._lsm}


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def ok_s(v):
    return "맞음" if v else "틀림"


def arm_lp(S, cl):
    """sim_h25.py arm_lp와 같음: γ(n_c) G2 중심화 -> 지문 200개 이상이면 Sinkhorn (common.sinkhorn_balance)."""
    lp = center_by_cluster_gamma(S, cl, G2FN)
    if len(S) >= CM.SINKHORN_MIN_ROWS:
        lp = CM.sinkhorn_balance(lp, CM.SINKHORN["rho"], CM.SINKHORN["n_iter"], CM.SINKHORN["damping"])
    return lp


def main():
    # ------------------------------------------------------------ 0. 입력
    D = load_base()
    y, fold, pid, folds = D["y"], D["fold"], D["pid"], D["folds"]
    N = len(y)
    FOLD_ROWS = [np.where(fold == k)[0] for k in range(5)]
    G_v10, y2, train = CM.load_oof()
    assert (y2 == y).all() and (D["ids"] == train.id.values).all() and (train.prompt_id.values == pid).all()
    TEXT = train.text.values
    deb = load_deb(DEB_PATHS["H4"], D)
    BASEX = dict(ng=D["ng"], lora=D["lora"], deb=deb)
    CJ = json.loads((OUT / "cands.json").read_text())
    CINFO = {c["name"]: c for c in CJ["cands"]}
    M_SET, R_SET = list(CJ["M"]), list(CJ["R"])
    if args.limit:
        R_SET = R_SET[:args.limit]
        M_SET = [m for m in M_SET if m in R_SET]
    log(f"== 0. 입력 — {MODE} (nboot {args.nboot}, R {args.R}{', limit ' + str(args.limit) if args.limit else ''}) {el()}")
    log(f"  y·fold·prompt_id = analysis_v4/oof_v4.npz, 기준 자리: ng·lora = analysis_v10/oof_v10.npz, deb = {DEB_PATHS['H4'].relative_to(ROOT)}")
    log(f"  후보 표: out/v14/H36/cands.json | M {len(M_SET)}개 {M_SET}")
    log(f"  R {len(R_SET)}개 (M 밖: {[r for r in R_SET if r not in M_SET]})")

    REAL = {}
    for nm in R_SET:
        c = CINFO[nm]
        z = np.load(ROOT / c["path"], allow_pickle=True)
        X = z[c["key"]]
        assert X.shape == (N, K) and np.isfinite(X).all(), nm
        if "y" in z.files:
            assert (z["y"] == y).all(), nm
        if "fold" in z.files:
            assert (z["fold"] == fold).all(), nm
        if "ids" in z.files:
            assert (z["ids"].astype(str) == D["ids"].astype(str)).all(), nm
        REAL[nm] = (c["slot"], X)
    # R4 (M0 = 기록, 실제 파일)
    r4_rows, r4 = [], True
    for nm in R_SET:
        v = CM.bas(y, REAL[nm][1].argmax(1))
        rec = CINFO[nm]["rec_m0"]
        okk = rec is None or abs(v - rec) <= R4_TOL
        r4 &= okk
        r4_rows.append((nm, v, rec, okk))
    log(f"  R4 M0 (실제 파일) = 기록 ±{R4_TOL}: " + ", ".join(f"{n} {v:.4f}" + ("" if r is None else f"/{r:.4f}") for n, v, r, _ in r4_rows)
        + f" -> {ok_s(r4)}")

    # 구성
    CONF = {"BASE": dict(BASEX)}
    if MODE == "selftest":
        cand_names = list(R_SET)
        for nm in cand_names:
            s = REAL[nm][0]
            CONF[nm] = {**BASEX, s: BASEX[s].copy()}
        log("  selftest: 모든 후보 = 그 자리 v11 로짓 사본 (R6: a*_k 모두 BASE, 모든 Δ 정확히 0)")
    elif MODE == "plant":
        cand_names = [m for m in M_SET if REAL[m][0] == "lora"] + ["PLANT"] + [m for m in M_SET if REAL[m][0] != "lora"]
        for nm in M_SET:
            s, X = REAL[nm]
            CONF[nm] = {**BASEX, s: X}
        CONF["PLANT"] = {**BASEX, "lora": (BASEX["lora"].astype(np.float64) + 3.0 * np.eye(K)[y]).astype(BASEX["lora"].dtype)}
        REAL["PLANT"] = ("lora", CONF["PLANT"]["lora"])
        CINFO["PLANT"] = dict(slot="lora")
        log("  plant: 집합 M + LoRA 자리 PLANT = v11 lora_logits + 3·onehot(y) (R7: 5 fold 모두 PLANT, NEST SK Δ > +0.05)")
    else:
        cand_names = list(R_SET)
        for nm in cand_names:
            s, X = REAL[nm]
            CONF[nm] = {**BASEX, s: X}
    # 표 순서: LoRA → DeBERTa → n-gram, 각 자리 안에서는 cands.json 순서
    order = {n: i for i, n in enumerate(CJ["order"])}
    if MODE == "plant":
        order["PLANT"] = max([order[m] for m in M_SET if REAL[m][0] == "lora"] or [-1]) + 0.5
    cand_names = sorted(cand_names, key=lambda n: (SLOT_ORDER.index(REAL[n][0]), order[n]))
    SET_M = [n for n in cand_names if n in M_SET or n == "PLANT"]
    SET_R = list(cand_names)
    CFGS = ["BASE"] + cand_names
    log(f"  구성 {len(CFGS)}개 (BASE + 후보 {len(cand_names)}개), 고르기 순서: {cand_names}")

    # ------------------------------------------------------------ 1. 구성별 nested G^(k)_a (두 계산 경로)
    def fit_all(L, yl, tr):
        lps = [L["ng"], L["lora"], L["deb"]]
        out = {}
        for name, cols in FAMILIES.items():
            feat = np.hstack([lp[:, cols] for lp in lps])
            rows = tr[np.isin(yl[tr], cols)]
            m = LogisticRegression(C=GATE_C, max_iter=3000).fit(feat[rows], np.searchsorted(cols, yl[rows]))
            out[name] = m.predict_log_proba(feat)
        return out

    def gate_from(L, spec):
        b = Blend.__new__(Blend)
        b.L, b.spec = L, spec
        return b.gate(b.blend(W_BASE))

    NFIT = [0]

    def nested_G(X, yl, k, fnn, cache, inner_only=False):
        fn = FNS[fnn]
        tr = np.where(fold != k)[0]
        T = {s: best_t(X[s][tr], yl[tr], lsm_fn=fn) for s in SLOTS}
        L = {s: fn(X[s], T[s]) for s in SLOTS}
        tkey = (T["ng"], T["lora"], T["deb"])
        spec = {name: np.zeros((N, len(cols))) for name, cols in FAMILIES.items()}
        for j in range(5):
            if inner_only and j == k:
                continue
            excl = frozenset([k]) if j == k else frozenset([j, k])
            key = tkey + (excl,)
            if key not in cache:
                trr = np.where(~np.isin(fold, sorted(excl)))[0]
                cache[key] = fit_all(L, yl, trr)
                NFIT[0] += 1
            for name in FAMILIES:
                spec[name][FOLD_ROWS[j]] = cache[key][name][FOLD_ROWS[j]]
        return gate_from(L, spec), T

    log(f"\n== 1. 구성별 nested G^(k)_a (5 fold × 경로 2개) {el()}")
    GN = {f: {} for f in FNS}
    TN = {f: {} for f in FNS}
    for fnn in FNS:
        for a in CFGS:
            cache = {}
            GN[fnn][a], TN[fnn][a] = [], []
            for k in range(5):
                G, T = nested_G(CONF[a], y, k, fnn, cache)
                GN[fnn][a].append(G)
                TN[fnn][a].append(T)
        log(f"  경로 {fnn}: 구성 {len(CFGS)}개 끝 (누적 특화 LR 묶음 {NFIT[0]}) {el()}")
    log("  BASE nested 온도 (경로 h1) fold별: " + " | ".join(f"k{k} " + "/".join(f"{s} {TN['h1']['BASE'][k][s]}" for s in SLOTS) for k in range(5)))
    if TN["h1"]["BASE"] != TN["sim"]["BASE"]:
        log("  (참고) BASE nested 온도가 경로 h1·sim에서 다름: " + str(TN["sim"]["BASE"]))

    # 전체 OOF 온도 (v11 방식) FT_a = Blend(…)
    log(f"\n== 1b. 전체 OOF 온도 구성 (v11 방식, h1lib Blend) {el()}")
    GF = {f: {} for f in FNS}
    TF = {}
    BLF = {}
    for fnn in FNS:
        for a in CFGS:
            X = CONF[a]
            b = Blend(X["ng"], X["lora"], X["deb"], y, folds, lsm_fn=FNS[fnn]) if fnn == "sim" else Blend(X["ng"], X["lora"], X["deb"], y, folds)
            GF[fnn][a] = b.gate(b.blend(W_BASE))
            if fnn == "h1":
                TF[a] = b.T
                BLF[a] = b
    log(f"  끝 {el()}")

    # ------------------------------------------------------------ 2. 안쪽 점수와 고르기
    SC = {}
    PROMPT = pid

    def build_scen(universe, yl):
        """sim_h25.py 시나리오 코드 그대로 (행 집합 universe 안에서). universe = 전체 행이면 sim_h25.py와 같은 표본."""
        PROMPTS = np.unique(PROMPT[universe])
        P_ROWS = {p: universe[PROMPT[universe] == p] for p in PROMPTS}
        L_ROWS = {kk: universe[yl[universe] == kk] for kk in range(K)}
        ALL = universe.copy()
        Nn = len(universe)
        S = {}

        def sub_m(rng, m):
            keep = []
            for p in PROMPTS:
                mm = m(rng) if callable(m) else m
                r = P_ROWS[p]
                keep.append(rng.choice(r, min(mm, len(r)), replace=False))
            return np.sort(np.concatenate(keep))

        def plain(rows):
            return dict(rows=rows, src=rows.copy(), yy=yl[rows], merge=None)

        def with_merge(d, rng, f):
            pr = np.unique(PROMPT[d["rows"]])
            n_pairs = int(f * len(pr) / 2 + 0.5)
            ch = rng.choice(pr, 2 * n_pairs, replace=False)
            d["merge"] = list(zip(ch[0::2], ch[1::2]))
            return d

        def with_dup(d, rng, f):
            rows, src, yy = d["rows"], d["src"].copy(), d["yy"].copy()
            pr = np.unique(PROMPT[rows])
            ch = rng.choice(pr, int(f * len(pr) + 0.5), replace=False)
            for p in ch:
                loc = np.where(PROMPT[rows] == p)[0]
                if len(loc) < 2:
                    continue
                r = rng.choice(loc)
                others = np.unique(yy[loc][yy[loc] != yy[r]])
                if not len(others):
                    continue
                a = rng.choice(others)
                cand = L_ROWS[a][PROMPT[L_ROWS[a]] != p]
                donor = rng.choice(cand)
                src[r], yy[r] = donor, a
            d.update(src=src, yy=yy)
            return d

        for m in (12, 9, 6, 3):
            S[f"m{m}"] = lambda rng, m=m: plain(sub_m(rng, m))
        S["m18"] = lambda rng: plain(ALL.copy())
        S["mvar"] = lambda rng: plain(sub_m(rng, lambda r: int(r.integers(2, 19))))

        def _imb(rng):
            q = rng.uniform(0.4, 1.0, K)
            return plain(universe[np.where(rng.random(Nn) < q[yl[universe]])[0]])
        S["imb"] = _imb
        S["m2"] = lambda rng: plain(sub_m(rng, 2))
        S["merge_m18_f0.3"] = lambda rng: with_merge(plain(ALL.copy()), rng, 0.3)
        S["merge_m9_f0.1"] = lambda rng: with_merge(plain(sub_m(rng, 9)), rng, 0.1)
        S["dup_f0.25"] = lambda rng: with_dup(plain(ALL.copy()), rng, 0.25)
        S["m1"] = lambda rng: plain(sub_m(rng, 1))
        S["merge_m9_f0.3"] = lambda rng: with_merge(plain(sub_m(rng, 9)), rng, 0.3)
        S["merge_m9_f0.5"] = lambda rng: with_merge(plain(sub_m(rng, 9)), rng, 0.5)
        S["dup_f1.0"] = lambda rng: with_dup(plain(ALL.copy()), rng, 1.0)
        S["dup_m6_f0.5"] = lambda rng: with_dup(plain(sub_m(rng, 6)), rng, 0.5)

        def _iid(rng):
            src, yy = ALL.copy(), yl[universe].copy()
            for p in PROMPTS:
                r = P_ROWS[p]
                used = set()
                for slot in r:
                    kk = int(rng.integers(K))
                    own = [i for i in r if yl[i] == kk and i not in used]
                    if own:
                        s = own[0]
                        used.add(s)
                    else:
                        cand = L_ROWS[kk][PROMPT[L_ROWS[kk]] != p]
                        s = rng.choice(cand)
                    src[slot], yy[slot] = s, kk
            return dict(rows=ALL.copy(), src=src, yy=yy, merge=None)
        S["iid"] = _iid
        return S

    CL_CACHE = {}

    def clusters_for(rows):
        key = (zlib.crc32(rows.astype(np.int64).tobytes()), len(rows))
        if key not in CL_CACHE:
            CL_CACHE[key] = CM.fast_clusters(TEXT[rows].tolist(), CM.CLUSTER_DISTANCE)
        return CL_CACHE[key]

    def apply_merge(cl, rows, merge):
        cl = cl.copy()
        if merge:
            pr = PROMPT[rows]
            for p1, p2 in merge:
                c1 = pd.Series(cl[pr == p1]).mode().iloc[0]
                cl[pr == p2] = c1
        return cl

    def make(S, name, seed):
        rng = np.random.default_rng([zlib.crc32(name.encode()), seed])
        return S[name](rng)

    INNER_SAMPLES = {}

    def inner_samples(k, yl):
        """fold ≠ k 행에서 P 6개 시나리오 표본 (시나리오 표본은 라벨을 쓰지 않음, yy만 라벨)."""
        uni = np.where(fold != k)[0]
        S = build_scen(uni, yl)
        out = []
        for name in P6:
            for seed in range(1 if name in R1SC else args.R):
                d = make(S, name, seed)
                cl = apply_merge(clusters_for(d["rows"]), d["rows"], d["merge"])
                out.append((name, seed, d["src"], d["yy"], cl))
        return out

    def inner_scores(Gsim, Gh1, k, yl, names):
        """구성 names의 G2 안쪽 Δ̄와 SK 안쪽 Δ (fold ≠ k 행만). Gsim[a], Gh1[a] = G^(k)_a."""
        smp = inner_samples(k, yl)
        ba = {a: {} for a in names}
        for name, seed, src, yy, cl in smp:
            for a in names:
                ba[a][(name, seed)] = CM.bas(yy, arm_lp(Gsim[a][src], cl).argmax(1))
        dbar = {}
        for a in names:
            per = [np.mean([ba[a][(nm, sd)] - ba["BASE"][(nm, sd)] for (nm, sd) in ba[a] if nm == s]) for s in P6]
            dbar[a] = float(np.mean(per))
        inn = np.where(fold != k)[0]
        skb = {a: CM.bas(yl[inn], sinkhorn_balance(Gh1[a][inn]).argmax(1)) for a in names}
        skd = {a: float(skb[a] - skb["BASE"]) for a in names}
        return dbar, skd, len(smp)

    def pick(scores, cands):
        best, bv = "BASE", 0.0
        for a in cands:
            if scores[a] > bv + 1e-9:
                best, bv = a, scores[a]
        return best

    VARIANTS = {"NEST": (SET_M, "g2"), "NEST_SK": (SET_M, "sk"), "NEST_R": (SET_R, "g2")}
    for s in SLOT_ORDER:
        VARIANTS[f"NEST_{s}"] = ([n for n in SET_M if REAL[n][0] == s], "g2")
    if MODE == "plant":
        VARIANTS = {"NEST": VARIANTS["NEST"], "NEST_SK": VARIANTS["NEST_SK"]}

    log(f"\n== 2. 안쪽 점수 (fold ≠ k 행만; G2 안쪽 Δ̄ = P 6개 시나리오, R {args.R}, m18 R 1) {el()}")
    DIN, SKIN, PICK = [], [], {v: [] for v in VARIANTS}
    for k in range(5):
        dbar, skd, ns = inner_scores({a: GN["sim"][a][k] for a in CFGS}, {a: GN["h1"][a][k] for a in CFGS}, k, y, CFGS)
        DIN.append(dbar)
        SKIN.append(skd)
        for v, (cs, by) in VARIANTS.items():
            PICK[v].append(pick(dbar if by == "g2" else skd, cs))
        top = sorted(((dbar[a], a) for a in cand_names), reverse=True)[:5]
        log(f"  바깥 fold {k}: 안쪽 표본 {ns}개, 안쪽 행 {int((fold != k).sum())} | a*_k(NEST) = {PICK['NEST'][-1]} | 안쪽 Δ̄ 상위 5: "
            + ", ".join(f"{a} {v:+.4f}" for v, a in top) + f" {el()}")
        log("     " + " | ".join(f"{v} {PICK[v][-1]}" for v in VARIANTS if v != "NEST")
            + f" | SK 안쪽 Δ 상위 3: " + ", ".join(f"{a} {v:+.4f}" for v, a in sorted(((skd[a], a) for a in SET_M), reverse=True)[:3]))
    log("\n| 바깥 fold | " + " | ".join(VARIANTS) + " |")
    log("|---|" + "---|" * len(VARIANTS))
    for k in range(5):
        log(f"| {k} | " + " | ".join(PICK[v][k] for v in VARIANTS) + " |")
    log("\n안쪽 Δ̄ (G2, 구성 a − BASE) 전체 표 (fold 0 ~ 4):")
    log("| 구성 | 자리 | 집합 | Δ̄_in fold 0 / 1 / 2 / 3 / 4 | SK 안쪽 Δ fold 0 / 1 / 2 / 3 / 4 |")
    log("|---|---|---|---|---|")
    for a in cand_names:
        log(f"| {a} | {REAL[a][0]} | {'M' if a in SET_M else 'R'} | " + " / ".join(f"{DIN[k][a]:+.4f}" for k in range(5))
            + " | " + " / ".join(f"{SKIN[k][a]:+.4f}" for k in range(5)) + " |")

    # ------------------------------------------------------------ R8: 엄격 nested (plant·main)
    r8 = None
    if MODE in ("plant", "main"):
        log(f"\n== 2b. R8 엄격 nested: 바깥 fold k의 라벨을 0으로 바꾼 y로 안쪽 점수를 처음부터 다시 계산 (온도·특화 LR·시나리오) {el()}")
        r8 = True
        for k in range(5):
            ym = y.copy()
            ym[fold == k] = 0
            Gs, Gh = {}, {}
            for fnn, Gd in (("sim", Gs), ("h1", Gh)):
                for a in CFGS:
                    Gd[a], _ = nested_G(CONF[a], ym, k, fnn, {}, inner_only=True)
            dbar_m, skd_m, _ = inner_scores(Gs, Gh, k, ym, CFGS)
            same_d = all(dbar_m[a] == DIN[k][a] for a in CFGS)
            same_s = all(skd_m[a] == SKIN[k][a] for a in CFGS)
            picks_m = {v: pick(dbar_m if by == "g2" else skd_m, cs) for v, (cs, by) in VARIANTS.items()}
            same_p = all(picks_m[v] == PICK[v][k] for v in VARIANTS)
            mx = max(abs(dbar_m[a] - DIN[k][a]) for a in CFGS)
            r8 &= same_d and same_s and same_p
            log(f"  fold {k}: Δ̄_in 같음 {same_d} (최대 차이 {mx:.3g}), SK 안쪽 Δ 같음 {same_s}, a*_k 같음 {same_p} ({picks_m['NEST']}) {el()}")
        log(f"  R8 -> {ok_s(r8)}")

    # ------------------------------------------------------------ 3. 이어 붙이기와 SK
    def assemble(fnn, picks):
        S = np.zeros((N, K))
        for k in range(5):
            S[FOLD_ROWS[k]] = GN[fnn][picks[k]][k][FOLD_ROWS[k]]
        return S

    ARMS_SK = {"V11": GF["h1"]["BASE"], "BASE_N": assemble("h1", ["BASE"] * 5)}
    ARMS_G2 = {"V11": GF["sim"]["BASE"], "BASE_N": assemble("sim", ["BASE"] * 5)}
    for v in VARIANTS:
        ARMS_SK[v] = assemble("h1", PICK[v])
        ARMS_G2[v] = assemble("sim", PICK[v])
    for a in cand_names:
        ARMS_SK[f"FX_{a}"] = assemble("h1", [a] * 5)
        ARMS_G2[f"FX_{a}"] = assemble("sim", [a] * 5)
        ARMS_SK[f"FT_{a}"] = GF["h1"][a]
        ARMS_G2[f"FT_{a}"] = GF["sim"][a]
    SKLP = {a: sinkhorn_balance(G) for a, G in ARMS_SK.items()}
    PRED = {a: lp.argmax(1) for a, lp in SKLP.items()}

    def fba(yy, pp):
        n = np.bincount(yy, minlength=K).astype(float)
        hit = np.bincount(yy[pp == yy], minlength=K).astype(float)
        m = n > 0
        return float((hit[m] / n[m]).mean())

    prompts = np.unique(pid)
    rows_of = {p: np.where(pid == p)[0] for p in prompts}
    rng = np.random.default_rng(0)
    BOOT = [np.concatenate([rows_of[p] for p in rng.choice(prompts, len(prompts))]) for _ in range(1000)][:args.nboot]
    PT = {a: fba(y, PRED[a]) for a in PRED}
    FD = {a: np.array([fba(y[b], PRED[a][b]) for b in FOLD_ROWS]) for a in PRED}
    BOOT_ARMS = ["V11", "BASE_N", *VARIANTS]
    BB = {a: np.array([fba(y[i], PRED[a][i]) for i in BOOT]) for a in BOOT_ARMS}

    def dstat(bn, an):
        dfold = FD[bn] - FD[an]
        q = dict(v=float(PT[bn] - PT[an]), fd=list(map(float, dfold)), npos=int(sum(x > 0 for x in dfold)))
        if bn in BB and an in BB:
            db = BB[bn] - BB[an]
            q.update(lo=float(np.percentile(db, 2.5)), hi=float(np.percentile(db, 97.5)), p=float(np.mean(db > 0)))
        return q

    def fmt_d(q):
        s = f"{q['v']:+.4f} ({q['v']:+.6f})"
        if "lo" in q:
            s += f" [{q['lo']:+.4f}, {q['hi']:+.4f}] P(Δ>0) {q['p']:.3f}"
        return s + " | fold별 " + " / ".join(f"{x:+.4f}" for x in q["fd"]) + f" | Δ>0 fold {q['npos']}/5"

    log(f"\n== 3. SK (게이트 + Sinkhorn, 이어 붙인 2,699행) {el()}")
    log(f"  V11 {PT['V11']:.4f} | BASE_N {PT['BASE_N']:.4f} | " + " | ".join(f"{v} {PT[v]:.4f}" for v in VARIANTS))
    CMP = [("NEST", "BASE_N"), ("NEST", "V11"), ("BASE_N", "V11")] + [(v, "BASE_N") for v in VARIANTS if v != "NEST"]
    NUM = {}
    for bn, an in CMP:
        NUM[(bn, an)] = dstat(bn, an)
        log(f"  Δ_SK({bn} − {an}): {fmt_d(NUM[(bn, an)])}")

    # R1, R2, R5
    log(f"\n== 3b. 재현 점검 R1 (V11, ±{R1_TOL}) / R2 (전체 OOF 온도 고정 교체 SK Δ − V11, ±{R2_TOL}) / R5 (|BASE_N − V11| SK ≤ {R5_TOL})")
    bV = BLF["BASE"]
    m_v11 = dict(M0=fba(y, BASEX["lora"].argmax(1)), M1=fba(y, bV.blend(W_BASE).argmax(1)), M2=fba(y, GF["h1"]["BASE"].argmax(1)), SK=PT["V11"])
    r1 = all(abs(m_v11[kk] - V11_REF[kk]) <= R1_TOL for kk in V11_REF)
    log("  R1 V11 " + " / ".join(f"{kk} {m_v11[kk]:.4f} (기대 {V11_REF[kk]})" for kk in V11_REF) + f" -> {ok_s(r1)}")
    r2, r2v = True, {}
    for nm, ref in R2_REF.items():
        if nm not in REAL:
            log(f"  R2 {nm}: 후보 집합에 없음 -> 틀림")
            r2 = False
            continue
        s, X = REAL[nm]
        Xc = {**BASEX, s: X}
        b = Blend(Xc["ng"], Xc["lora"], Xc["deb"], y, folds)
        v = fba(y, sinkhorn_balance(b.gate(b.blend(W_BASE))).argmax(1)) - PT["V11"]
        r2v[nm] = v
        okk = abs(v - ref) <= R2_TOL
        r2 &= okk
        log(f"  R2 SK Δ({nm} 전체 OOF 온도 − V11) {v:+.4f} (기대 {ref:+.4f}){' — 실제 파일' if MODE == 'selftest' else ''} -> {ok_s(okk)}")
    d5 = PT["BASE_N"] - PT["V11"]
    r5 = abs(d5) <= R5_TOL
    log(f"  R5 BASE_N SK − V11 SK {d5:+.4f} (H25 기록: LoRA 온도만 nested일 때 +0.0000) -> {ok_s(r5)}")
    log(f"  R4 (위 0) -> {ok_s(r4)}")

    if not (r1 and r2 and r5 and r4) and MODE != "plant":
        log(f"{FAIL}: 재현 점검 어긋남 (R1 {r1}, R2 {r2}, R4 {r4}, R5 {r5}) — 바깥 G2 경로 전에 멈춤")
        sys.exit(2)

    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(mode=MODE, nboot=len(BOOT), R=args.R, M=SET_M, R_set=SET_R, picks=PICK, din=DIN, skin=SKIN,
               T_nested_base={f: TN[f]["BASE"] for f in FNS}, T_full={a: TF[a] for a in CFGS},
               PT_sk={a: PT[a] for a in PT}, FD_sk={a: list(map(float, FD[a])) for a in FD},
               d_sk={f"{b}-{a}": NUM[(b, a)] for b, a in CMP}, r1=r1, r1_vals=m_v11, r2=r2, r2_vals=r2v, r4=r4, r5=r5, r5_val=d5, r8=r8)

    # ------------------------------------------------------------ plant: R7
    if MODE == "plant":
        q = NUM[("NEST", "BASE_N")]
        r7 = all(p == "PLANT" for p in PICK["NEST"]) and q["v"] > 0.05
        log(f"\n== R7 plant: a*_k(NEST) = {PICK['NEST']} (모두 PLANT {all(p == 'PLANT' for p in PICK['NEST'])}), "
            f"NEST SK Δ − BASE_N {q['v']:+.4f} (> +0.05 {q['v'] > 0.05}) -> {ok_s(r7)}")
        log(f"   (참고) NEST_SK a*_k = {PICK['NEST_SK']}")
        res["r7"] = r7
        ok = r7 and r8 and r1 and r5 and r4
        log(f"  재현 점검 (plant): R7 {ok_s(r7)}, R8 {ok_s(r8)}, R1 {ok_s(r1)}, R4 {ok_s(r4)}, R5 {ok_s(r5)} | R2 {ok_s(r2)} (참고, plant 집합)")
        (OUT / f"h36_eval{SUFFIX}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))
        log(f"  저장: out/v14/H36/h36_eval{SUFFIX}.json | 특화 LR 묶음 {NFIT[0]}")
        if not ok:
            log(f"{FAIL}: plant 점검 어긋남")
            sys.exit(2)
        log(f"\n{DONE} (plant) {el()}")
        return

    # ------------------------------------------------------------ 4. G2 test 경로 (전체 행, 시나리오 17개)
    ALLR = np.arange(N)
    SF = build_scen(ALLR, y)
    G2ARMS = list(ARMS_G2)
    STORE_ARMS = ["V11", "BASE_N", *VARIANTS]
    log(f"\n== 4. G2 test 경로 (전체 행, 시나리오 17개, R {args.R}, m18·merge_m18_f0.3 R 1, 점수 {len(G2ARMS)}개) {el()}")
    recs, STORE, MUT = [], {}, {}
    for name in ORDER17:
        for seed in range(1 if name in R1SC else args.R):
            d = make(SF, name, seed)
            rows, src, yy = d["rows"], d["src"], d["yy"]
            cl = apply_merge(clusters_for(rows), rows, d["merge"])
            rec = dict(scen=name, group=GROUP[name], seed=seed, n=len(rows))
            preds = {}
            for a in G2ARMS:
                p = arm_lp(ARMS_G2[a][src], cl).argmax(1)
                rec[f"ba_{a}"] = CM.bas(yy, p)
                if a in STORE_ARMS:
                    preds[a] = p
            for a in VARIANTS:
                ch = preds[a] != preds["BASE_N"]
                rec[f"chg_{a}"] = int(ch.sum())
                rec[f"fix_{a}"] = int((ch & (preds[a] == yy)).sum())
                rec[f"brk_{a}"] = int((ch & (preds["BASE_N"] == yy)).sum())
            recs.append(rec)
            if GROUP[name] == "P":
                STORE[(name, seed)] = (yy, PROMPT[rows], {a: preds[a].astype(np.int8) for a in STORE_ARMS})
            if name == "m18":
                for pa, pb in PAIRS4:
                    ia, ib = L2I[pa], L2I[pb]
                    MUT[(pa, pb)] = {a: (int(((yy == ia) & (preds[a] == ib)).sum()), int(((yy == ib) & (preds[a] == ia)).sum()),
                                         float((preds[a][yy == ia] == ia).mean()), float((preds[a][yy == ib] == ib).mean())) for a in STORE_ARMS}
        log(f"  {name:15s} 끝 {el()}")
    df = pd.DataFrame(recs)
    csv = OUT / f"sim_runs{SUFFIX}.csv"
    df.to_csv(csv, index=False)
    log(f"  반복별 값: {csv.relative_to(ROOT)} ({len(df)}행)")

    # R3
    h3 = pd.read_csv(H3_CSV)[["scen", "seed", "ba_BASE"]].rename(columns={"ba_BASE": "h3"})
    m3 = df[["scen", "seed", "ba_V11"]].merge(h3, on=["scen", "seed"], how="left")
    miss3 = int(m3.h3.isna().sum())
    d3 = float((m3.ba_V11 - m3.h3).abs().max())
    r3 = miss3 == 0 and d3 <= 1e-9 and (not FULLRUN or len(m3) == 302)
    log(f"\n== 4b. 재현 점검 R3: V11 (시나리오, seed)별 BA vs {H3_CSV.relative_to(ROOT)} ba_BASE: {len(m3)}개, 최대 절대 차이 {d3:.3g}, "
        f"없는 표본 {miss3} -> {ok_s(r3)}")
    if not r3:
        log(f"{FAIL}: 재현 점검 R3 어긋남")
        sys.exit(2)
    agg = df.groupby("scen", sort=False)

    # Δ̄ bootstrap (sim_h25.py와 같은 프롬프트 가중치, 1,000회, seed 0)
    PROMPTS = np.unique(PROMPT)
    pidx = {p: i for i, p in enumerate(PROMPTS)}
    rngb = np.random.default_rng(0)
    CHOICE = np.stack([rngb.choice(len(PROMPTS), len(PROMPTS)) for _ in range(1000)])
    W = np.stack([np.bincount(c, minlength=len(PROMPTS)) for c in CHOICE]).astype(float)

    def tabs(yy, pr, pred):
        pi = np.array([pidx[p] for p in pr])
        sup = np.zeros((len(PROMPTS), K))
        hit = np.zeros((len(PROMPTS), K))
        np.add.at(sup, (pi, yy), 1.0)
        np.add.at(hit, (pi[pred == yy], yy[pred == yy]), 1.0)
        return hit, sup

    def wba(hit, sup):
        h, s = W @ hit, W @ sup
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.where(s > 0, h / s, np.nan)
        return np.nanmean(r, axis=1)

    WB = {}
    for key, (yy, pr, preds) in STORE.items():
        if key[0] in P6:
            for a in STORE_ARMS:
                WB[(key, a)] = wba(*tabs(yy, pr, preds[a].astype(np.int64)))

    def g2stat(bn, an, boot=True):
        means = {s: float((agg.get_group(s)[f"ba_{bn}"] - agg.get_group(s)[f"ba_{an}"]).mean()) for s in P7}
        dbar = float(np.mean([means[s] for s in P6]))
        q = dict(dbar=dbar, p7=means, p7min=float(min(means.values())),
                 hs={s: float((agg.get_group(s)[f"ba_{bn}"] - agg.get_group(s)[f"ba_{an}"]).mean()) for s in ORDER17 if s not in P7})
        if boot and bn in STORE_ARMS and an in STORE_ARMS:
            per = []
            for s in P6:
                seeds = sorted(kk[1] for kk in STORE if kk[0] == s)
                per.append(np.mean([WB[((s, sd), bn)] - WB[((s, sd), an)] for sd in seeds], axis=0))
            bd = np.mean(per, axis=0)
            q.update(bd_lo=float(np.percentile(bd, 2.5)), bd_hi=float(np.percentile(bd, 97.5)), bd_p=float(np.mean(bd > 0)))
        return q

    def fmt_g(q):
        s = f"Δ̄ {q['dbar']:+.4f} ({q['dbar']:+.6f}) | P7: " + ", ".join(f"{s_} {v:+.4f}" for s_, v in q["p7"].items()) + f" | 최솟값 {q['p7min']:+.4f}"
        if "bd_lo" in q:
            s += f" | Δ̄ bootstrap 2.5 / 97.5 {q['bd_lo']:+.4f} / {q['bd_hi']:+.4f}, P(Δ̄>0) {q['bd_p']:.3f}"
        return s

    log(f"\n== 5. G2 test 경로 비교 (Δ̄ = P 6개 시나리오 평균 Δ의 평균, P7 = P 6개 + imb) {el()}")
    G2R = {}
    for bn, an in CMP:
        G2R[(bn, an)] = g2stat(bn, an)
        log(f"  [{bn} − {an}] {fmt_g(G2R[(bn, an)])}")
        log("       H·S (참고): " + ", ".join(f"{s} {v:+.4f}" for s, v in G2R[(bn, an)]["hs"].items()))
    log("\n  평균 BA (시나리오별): " + " | ".join(f"{s} V11 {agg.get_group(s).ba_V11.mean():.4f} BASE_N {agg.get_group(s).ba_BASE_N.mean():.4f} "
                                            f"NEST {agg.get_group(s).ba_NEST.mean():.4f}" for s in P7))
    log("  바뀐 지문 BASE_N → NEST (P 시나리오 평균, 고침/망침): " + ", ".join(
        f"{s} {agg.get_group(s).chg_NEST.mean():.1f} ({agg.get_group(s).fix_NEST.mean():.1f}/{agg.get_group(s).brk_NEST.mean():.1f})" for s in P7))

    # 고정 교체 표 (참고) + 전체 OOF 고르기
    log(f"\n== 6. 고정 교체 표 (참고, 결과 뒤 고른 값이라 판정 안 함) {el()}")
    log("| 구성 | 자리 | 집합 | T (전체 OOF, ng/lora/deb) | FX SK Δ − BASE_N (nested 온도) | FX G2 Δ̄ − BASE_N | FX P7 최솟값 | FT SK Δ − V11 (전체 OOF 온도) | FT G2 Δ̄ − V11 | FT P7 최솟값 | a*_k로 고른 fold 수 |")
    log("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    FXT = {}
    for a in cand_names:
        qx, qf = dstat(f"FX_{a}", "BASE_N"), dstat(f"FT_{a}", "V11")
        gx, gf = g2stat(f"FX_{a}", "BASE_N", boot=False), g2stat(f"FT_{a}", "V11", boot=False)
        FXT[a] = dict(fx_sk=qx, ft_sk=qf, fx_g2=dict(dbar=gx["dbar"], p7min=gx["p7min"], p7=gx["p7"]),
                      ft_g2=dict(dbar=gf["dbar"], p7min=gf["p7min"], p7=gf["p7"]), npick=sum(p == a for p in PICK["NEST"]))
        t = TF[a]
        log(f"| {a} | {REAL[a][0]} | {'M' if a in SET_M else 'R'} | {t['ng']}/{t['lora']}/{t['deb']} | {qx['v']:+.4f} | {gx['dbar']:+.4f} | "
            f"{gx['p7min']:+.4f} | {qf['v']:+.4f} | {gf['dbar']:+.4f} | {gf['p7min']:+.4f} | {FXT[a]['npick']} |")
    a_full, bv = "BASE", 0.0
    for a in SET_M:
        if FXT[a]["ft_g2"]["dbar"] > bv + 1e-9:
            a_full, bv = a, FXT[a]["ft_g2"]["dbar"]
    nsame = sum(p == a_full for p in PICK["NEST"])
    log(f"\n  전체 OOF 고르기 (집합 M, 고르기 = G2 Δ̄(FT_a − V11), 전체 OOF 온도 = 커널 배포 방식, 값은 낙관적): a_full = {a_full}"
        + (f" (G2 Δ̄ {FXT[a_full]['ft_g2']['dbar']:+.4f}, P7 최솟값 {FXT[a_full]['ft_g2']['p7min']:+.4f}, SK Δ − V11 {FXT[a_full]['ft_sk']['v']:+.4f})" if a_full != "BASE" else "")
        + f" | 바깥 fold에서 a*_k = a_full인 수 {nsame}/5 | a*_k = {PICK['NEST']}")

    # ------------------------------------------------------------ 7. 고침/망침, 4쌍
    log(f"\n== 7. 고침/망침 (SK 최종 예측, 앞 → 뒤): 바뀐 지문 / 고침 / 망침 / 순 {el()}")
    FB = {}
    for bn, an in (("NEST", "BASE_N"), ("NEST", "V11"), ("BASE_N", "V11")):
        pa, pb = PRED[an], PRED[bn]
        ch = pa != pb
        FB[f"{bn}-{an}"] = q = dict(chg=int(ch.sum()), fix=int((ch & (pb == y)).sum()), brk=int((ch & (pa == y)).sum()))
        log(f"  {an} → {bn}: 바뀐 {q['chg']} | 고침 {q['fix']} | 망침 {q['brk']} | 순 {q['fix'] - q['brk']:+d}")

    def pair_stats(p, lp, a, b):
        ia, ib = L2I[a], L2I[b]
        ab, ba_ = int(((y == ia) & (p == ib)).sum()), int(((y == ib) & (p == ia)).sum())
        ra, rb = (p[y == ia] == ia).mean(), (p[y == ib] == ib).mean()
        m = np.isin(y, [ia, ib])
        auc = roc_auc_score(y[m] == ia, lp[m, ia] - lp[m, ib])
        return ab + ba_, ab, ba_, float(ra), float(rb), float(auc)

    PA = ["V11", "BASE_N", "NEST"]
    PS = {}
    for pairs, pname in ((PAIRS4, "4쌍"), (V12_PAIRS, "v12 pair_table 8쌍")):
        log(f"\n  {pname}, SK 경로: {' → '.join(PA)}")
        log("| 쌍 | 상호 오답 | A→B / B→A | recall A | recall B | 쌍 AUC |")
        log("|---|---|---|---|---|---|")
        for a, b in pairs:
            s = {arm: pair_stats(PRED[arm], SKLP[arm], a, b) for arm in PA}
            PS[(pname, a, b)] = s
            j = lambda t, f: " → ".join(f.format(s[arm][t]) for arm in PA)  # noqa: E731
            log(f"| {a} · {b} | {j(0, '{}')} | " + " → ".join(f"{s[arm][1]}/{s[arm][2]}" for arm in PA)
                + f" | {j(3, '{:.3f}')} | {j(4, '{:.3f}')} | {j(5, '{:.3f}')} |")
        tot = {arm: sum(PS[(pname, a, b)][arm][0] for a, b in pairs) for arm in PA}
        PS[(pname, "tot")] = tot
        log(f"  {len(pairs)}쌍 상호 오답 합 " + " → ".join(str(tot[a]) for a in PA)
            + " | 전체 오답 " + " → ".join(str(int((PRED[a] != y).sum())) for a in PA))
    log(f"\n  G2 m18 (V11 / BASE_N / NEST) 상호 오답 (A→B + B→A), recall A / B:")
    for (pa, pb), mm in MUT.items():
        log(f"  {pa} · {pb} | " + " / ".join(f"{mm[a][0] + mm[a][1]} ({mm[a][0]}+{mm[a][1]})" for a in PA)
            + " | recall A " + " / ".join(f"{mm[a][2]:.3f}" for a in PA) + " | recall B " + " / ".join(f"{mm[a][3]:.3f}" for a in PA))

    # ------------------------------------------------------------ R6 (selftest)
    r6 = None
    if MODE == "selftest":
        z_in = all(DIN[k][a] == 0.0 and SKIN[k][a] == 0.0 for k in range(5) for a in CFGS)
        z_pick = all(p == "BASE" for v in PICK for p in PICK[v])
        z_sk = all(np.array_equal(ARMS_SK[v], ARMS_SK["BASE_N"]) and np.array_equal(ARMS_G2[v], ARMS_G2["BASE_N"]) for v in VARIANTS) \
            and all(np.array_equal(ARMS_SK[f"FX_{a}"], ARMS_SK["BASE_N"]) and np.array_equal(ARMS_SK[f"FT_{a}"], ARMS_SK["V11"])
                    and np.array_equal(ARMS_G2[f"FX_{a}"], ARMS_G2["BASE_N"]) and np.array_equal(ARMS_G2[f"FT_{a}"], ARMS_G2["V11"]) for a in cand_names)
        z_d = all(q["v"] == 0 and all(x == 0 for x in q["fd"]) and q.get("lo", 0) == 0 == q.get("hi", 0) for (b, a), q in NUM.items() if a == "BASE_N")
        z_g = all(float((df[f"ba_{v}"] - df["ba_BASE_N"]).abs().max()) == 0.0 for v in VARIANTS) \
            and all(float((df[f"ba_FX_{a}"] - df["ba_BASE_N"]).abs().max()) == 0.0 and float((df[f"ba_FT_{a}"] - df["ba_V11"]).abs().max()) == 0.0
                    for a in cand_names) and all(G2R[(b, a)]["bd_lo"] == 0 == G2R[(b, a)]["bd_hi"] for b, a in CMP if a == "BASE_N")
        z_fb = FB["NEST-BASE_N"]["chg"] == 0 and a_full == "BASE"
        r6 = z_in and z_pick and z_sk and z_d and z_g and z_fb
        log(f"\n== R6 selftest: 안쪽 Δ̄·SK Δ 모두 0 {z_in}, a*_k 모두 BASE {z_pick}, 이어 붙인 점수 = BASE_N·V11 {z_sk}, SK Δ·fold·구간 0 {z_d}, "
            f"G2 (시나리오, seed)별 Δ·bootstrap 0 {z_g}, 바뀐 지문 0·a_full BASE {z_fb} -> {ok_s(r6)}")

    # ------------------------------------------------------------ P0 판정 입력
    q1, g1 = NUM[("NEST", "BASE_N")], G2R[("NEST", "BASE_N")]
    qv, gv = NUM[("NEST", "V11")], G2R[("NEST", "V11")]
    c1 = dict(sk=q1["v"] >= C1_SK - 1e-12, p=q1["p"] >= C1_P, fold=q1["npos"] >= C1_FOLD)
    c1all = all(c1.values())
    c2 = g1["dbar"] > 0
    c3 = g1["p7min"] >= C3_MIN - 1e-12
    c4 = a_full in SET_M and a_full != "BASE"
    c5 = a_full != "BASE" and nsame >= 3
    rej = (q1["v"] <= 0 + 1e-12) or (g1["dbar"] <= 0 + 1e-12)
    adopt = c1all and c2 and c3 and c4 and c5
    res.update(g2={f"{b}-{a}": {kk: vv for kk, vv in G2R[(b, a)].items()} for b, a in CMP}, fixed=FXT, a_full=a_full, a_full_nsame=nsame,
               fixbreak=FB, pairs4={f"{a}|{b}": PS[("4쌍", a, b)] for a, b in PAIRS4},
               v12_tot=PS[("v12 pair_table 8쌍", "tot")], m18_pairs={f"{a}|{b}": v for (a, b), v in MUT.items()},
               r3=r3, r6=r6, c=dict(c1=c1, c1all=c1all, c2=c2, c3=c3, c4=c4, c5=c5, reject=rej, adopt=adopt))
    (OUT / f"h36_eval{SUFFIX}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))
    tag = {"selftest": " — selftest", "main": ""}[MODE] + ("" if FULLRUN else " — 점검용 실행(nboot·R·limit 바뀜)")
    log(f"\n== P0 판정 입력 (design 5장, 실행 전 고정. 판정은 S2){tag} {el()}")
    log("  주 비교 NEST − BASE_N, 집합 M, 고르기 = G2 안쪽 Δ̄")
    log(f"  a*_k (NEST) = {PICK['NEST']} | a_full = {a_full} (바깥 fold {nsame}/5에서 a*_k)")
    log("| 비교 | Δ_SK | 95% 구간 | P(Δ>0) | Δ>0 fold | fold별 Δ_SK | G2 Δ̄ (P 6개) | G2 P7 최솟값 | G2 Δ̄ bootstrap 2.5 / 97.5 | P(Δ̄>0) |")
    log("|---|---:|---|---:|---:|---|---:|---:|---|---:|")
    for (bn, an) in CMP:
        q, g = NUM[(bn, an)], G2R[(bn, an)]
        log(f"| {bn} − {an} | {q['v']:+.4f} | [{q['lo']:+.4f}, {q['hi']:+.4f}] | {q['p']:.3f} | {q['npos']}/5 | " + " / ".join(f"{x:+.4f}" for x in q["fd"])
            + f" | {g['dbar']:+.4f} | {g['p7min']:+.4f} | {g['bd_lo']:+.4f} / {g['bd_hi']:+.4f} | {g['bd_p']:.3f} |")
    log(f"  C1 (주) nested SK Δ(NEST − BASE_N) {q1['v']:+.4f} ({q1['v']:+.6f}) ≥ +0.004 -> {tf(c1['sk'])} | P(Δ>0) {q1['p']:.3f} ≥ 0.90 -> {tf(c1['p'])} | "
        f"Δ>0 fold {q1['npos']}/5 ≥ 4/5 -> {tf(c1['fold'])} | C1 -> {tf(c1all)}")
    log(f"  C2 G2 test 경로 Δ̄(NEST − BASE_N) {g1['dbar']:+.4f} ({g1['dbar']:+.6f}) > 0 -> {tf(c2)}")
    log(f"  C3 G2 P7 최솟값 {g1['p7min']:+.4f} ({g1['p7min']:+.6f}) ≥ −0.0030 -> {tf(c3)}")
    log(f"  C4 a_full = {a_full}, 집합 M이고 BASE가 아님 -> {tf(c4)}")
    log(f"  C5 a_full이 바깥 fold ≥ 3/5에서 a*_k ({nsame}/5) -> {tf(c5)}")
    log(f"  기각 규칙 항: nested SK Δ ≤ 0 -> {tf(q1['v'] <= 1e-12)} | G2 Δ̄ ≤ 0 -> {tf(g1['dbar'] <= 1e-12)} | 둘 중 하나 -> {tf(rej)}")
    log(f"  채택 규칙 항: C1 ~ C5 모두 참 -> {tf(adopt)}")
    log(f"  (함께 적음) NEST − V11: SK {qv['v']:+.4f} [{qv['lo']:+.4f}, {qv['hi']:+.4f}] P {qv['p']:.3f} fold {qv['npos']}/5 | G2 Δ̄ {gv['dbar']:+.4f}, "
        f"P7 최솟값 {gv['p7min']:+.4f}")
    log(f"  재현 점검: R1 {ok_s(r1)}, R2 {ok_s(r2)}, R3 {ok_s(r3)}, R4 {ok_s(r4)}, R5 {ok_s(r5)} ({d5:+.4f})"
        + (f", R6 {ok_s(r6)}" if r6 is not None else "") + (f", R8 {ok_s(r8)}" if r8 is not None else "") + " (R7은 plant 로그)")
    log(f"  저장: out/v14/H36/h36_eval{SUFFIX}.json | 특화 LR 묶음 {NFIT[0]}")
    ok = r1 and r2 and r3 and r4 and r5 and (r6 is not False) and (r8 is not False)
    if not ok:
        log(f"{FAIL}: 재현 점검 어긋남")
        sys.exit(2)
    log(f"\n{DONE} ({MODE}) {el()}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
