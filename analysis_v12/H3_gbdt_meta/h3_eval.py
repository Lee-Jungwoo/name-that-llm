"""실험 12-H3 OOF 평가 (design.md 3장, 4장, 5.1, 5.3 R1~R4·R7). CPU만, 분기 재학습 없음.

메타 분류기: v11 세 분기(n-gram, LoRA, DeBERTa)의 온도 뒤 log 확률 54개 + 문체 통계량 27개 위의
HistGradientBoostingClassifier(하이퍼파라미터 고정, 반복 수만 fold 안 nested). 메타 OOF log 확률 M을
MIX = 0.8 · BLEND(v11 0.6/0.2/0.2) + 0.2 · M 으로 섞은 뒤 v11 회사 게이트.
블렌드·게이트·Sinkhorn은 analysis_v12/H1_blend_w/h1lib.py를 import해서 씁니다(고치지 않음).
bootstrap(BOOT 생성 순서)은 h1_eval.py에서 옮겨 썼습니다.

사용: .venv/bin/python -I -W ignore analysis_v12/H3_gbdt_meta/h3_eval.py [--nboot 1000] [--out out/v12/H3/meta_oof.npz]
      --quick: 점검용(max_iter 50, 반복 수 후보 25·50, 바깥 fold 0만, bootstrap 100회). 숫자는 참고용이고 R1·R2만 실제 값.
"""
import argparse
import ast
import importlib.util
import json
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "H1_blend_w"))
from h1lib import (DEB_PATHS, LABELS, ROOT, W_BASE, Blend, bas, best_t, fmt, load_base, load_deb, lsm,  # noqa: E402
                   sinkhorn_balance)

DONE, FAIL = "### H3 평가 끝", "### H3 평가 실패"
T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--nboot", type=int, default=None)
ap.add_argument("--quick", action="store_true")
ap.add_argument("--out", default=None)
args = ap.parse_args()
QUICK = args.quick
NBOOT = args.nboot if args.nboot is not None else (100 if QUICK else 1000)
OUT = Path(args.out) if args.out else ROOT / ("out/v12/H3/quick/meta_oof.npz" if QUICK else "out/v12/H3/meta_oof.npz")
TOL = 0.0005
K = len(LABELS)
EPS = 1e-15
W_MIX = 0.2
W_TABLE = (0.1, 0.2, 0.3, 0.5)

# 설계 3.2 고정값
HP = dict(learning_rate=0.05, max_iter=400, max_leaf_nodes=15, max_depth=4, min_samples_leaf=20, l2_regularization=1.0,
          max_bins=255, early_stopping=False, class_weight=None, random_state=0)
STAGES = list(range(25, 401, 25))
FIX = 200
OUTER = list(range(5))
if QUICK:
    HP["max_iter"] = 50
    STAGES = [25, 50]
    FIX = 50
    OUTER = [0]


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


# ---------------------------------------------------------------- 문체 통계량
def load_features_module():
    spec = importlib.util.spec_from_file_location("intra_org_features", ROOT / "analysis_intra_org/features.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def stylo_from_features(texts, F):
    raw = np.array([[F.feats(t)[k] for k in F.FEATURES] for t in texts], dtype=np.float64)
    return np.log1p(np.clip(raw, 0, None)).astype(np.float32)


def notebook_stylo_raw():
    """name_that_llm_v11.ipynb 셀 16에서 stylo_feats·stylo_raw와 그 정규식·STYLO_FUNC 정의만 뽑아 exec."""
    nb = json.loads((ROOT / "name_that_llm_v11.ipynb").read_text(encoding="utf-8"))
    src = "".join(nb["cells"][16]["source"])
    tree = ast.parse(src)
    names = {"STYLO_FUNC", "SENT_RE", "WORD_RE", "CONTR_RE", "NOT_BUT_RE", "LY_RE"}
    keep = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("stylo_feats", "stylo_raw"):
            keep.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in node.targets):
            keep.append(node)
    got = {n.name if isinstance(n, ast.FunctionDef) else n.targets[0].id for n in keep}
    assert got == names | {"stylo_feats", "stylo_raw"}, f"셀 16에서 찾은 정의: {sorted(got)}"
    ns = dict(np=np, re=re)
    exec(compile(ast.Module(body=keep, type_ignores=[]), "v11_cell16", "exec"), ns)
    return ns["stylo_raw"]


# ---------------------------------------------------------------- 메타 분류기 (설계 3.2)
def staged(model, X):
    """staged_predict_proba에서 STAGES 시점의 확률만 모음."""
    want, out = set(STAGES), {}
    for i, p in enumerate(model.staged_predict_proba(X), 1):
        if i in want:
            out[i] = p
    assert len(out) == len(STAGES)
    return out


def fit(X, y):
    m = HistGradientBoostingClassifier(**HP).fit(X, y)
    assert list(m.classes_) == list(range(K)), "학습 행에 없는 클래스가 있습니다."
    return m


FIT_T = []


def run_meta(X, y, fold, pid, tag, r7):
    """바깥 fold k마다: 안쪽 4번(나머지 fold 하나씩 빼기)으로 반복 수 n_k를 고르고, 나머지 4개 fold 전체로 학습해
    fold k에 n_k번째 확률을 씀. 반환: P(n_k), P_fix(FIX번째, 바깥 학습 그대로), fold별 정보."""
    N = len(y)
    P = np.full((N, K), np.nan)
    P_fix = np.full((N, K), np.nan)
    info = []
    for k in OUTER:
        a_k, b_k = np.where(fold != k)[0], np.where(fold == k)[0]
        loss = np.zeros(len(STAGES))
        n_in = 0
        for j in range(5):
            if j == k:
                continue
            tr, va = np.where((fold != k) & (fold != j))[0], np.where(fold == j)[0]
            r7.append((tag, f"바깥 {k} 안쪽 {j}", len(set(pid[tr]) & set(pid[va]))))
            t = time.time()
            sp = staged(fit(X[tr], y[tr]), X[va])
            FIT_T.append(time.time() - t)
            for i, s in enumerate(STAGES):
                loss[i] += -np.log(np.clip(sp[s][np.arange(len(va)), y[va]], EPS, None)).sum()
            n_in += len(va)
        loss /= n_in
        n_k = STAGES[int(np.argmin(loss))]   # 같으면 작은 쪽 (argmin은 첫 최소)
        r7.append((tag, f"바깥 {k}", len(set(pid[a_k]) & set(pid[b_k]))))
        t = time.time()
        sp = staged(fit(X[a_k], y[a_k]), X[b_k])
        FIT_T.append(time.time() - t)
        P[b_k] = sp[n_k]
        P_fix[b_k] = sp[FIX]
        info.append(dict(k=k, n_k=n_k, inner_loss=float(loss.min()), loss=loss))
        log(f"    [{tag}] 바깥 fold {k}: 안쪽 log loss 최소 {loss.min():.4f} at n_k {n_k} "
            f"(25 / 100 / 200 / 400: " + " / ".join(f"{loss[STAGES.index(s)]:.4f}" for s in (25, 100, 200, 400) if s in STAGES)
            + f") {el()}")
    return P, P_fix, info


def to_M(P, y, rows):
    """log(1e-15로 자른 확률)에 메타 온도 T_meta(같은 그리드, 메타 OOF NLL 최소)를 건 log 확률."""
    lp = np.log(np.clip(P, EPS, None))
    T = best_t(lp[rows], y[rows])
    M = np.full_like(lp, np.log(1.0 / K))
    M[rows] = lsm(lp[rows], T)
    return M, T


def main():
    D = load_base()
    y, pid, folds, fold = D["y"], D["pid"], D["folds"], D["fold"]
    N = len(y)
    ba = lambda pred, idx=slice(None): bas(y[idx], pred[idx])  # noqa: E731
    per_fold = lambda pred: [ba(pred, b) for _, b in folds]  # noqa: E731
    pf_str = lambda v: " / ".join(f"{x:.4f}" for x in v)  # noqa: E731

    # BOOT: h4_eval.py와 같은 생성 순서 (프롬프트 150개 복원 추출, rng seed 0, 1,000회)
    prompts = np.unique(pid)
    rows_of = {p: np.where(pid == p)[0] for p in prompts}
    rng = np.random.default_rng(0)
    BOOT = [np.concatenate([rows_of[p] for p in rng.choice(prompts, len(prompts))]) for _ in range(1000)][:NBOOT]

    def paired_num(pred_b, pred_a):
        d = np.array([bas(y[i], pred_b[i]) - bas(y[i], pred_a[i]) for i in BOOT])
        return ba(pred_b) - ba(pred_a), np.percentile(d, 2.5), np.percentile(d, 97.5), float(np.mean(d > 0))

    def ci(pred):
        d = np.array([bas(y[i], pred[i]) for i in BOOT])
        return f"{ba(pred):.4f} [{np.percentile(d, 2.5):.4f}, {np.percentile(d, 97.5):.4f}]"

    log(f"== 0. 입력 {el()}{' — QUICK 점검 실행 (숫자는 참고용)' if QUICK else ''}")
    DEB = {"H4": load_deb(DEB_PATHS["H4"], D), "C0": load_deb(DEB_PATHS["C0"], D), "v10": D["deb_v10"]}
    log(f"  H4: {DEB_PATHS['H4']} | C0: {DEB_PATHS['C0']} | v10: analysis_v10/oof_v10.npz deb_logits")
    log(f"  n-gram·LoRA: analysis_v10/oof_v10.npz | fold: analysis_v4/oof_v4.npz | 지문 {N}개, 프롬프트 {len(prompts)}개 | "
        f"bootstrap {len(BOOT)}회 (seed 0){'' if len(BOOT) == 1000 else ' — 점검용'}")
    import sklearn
    log(f"  scikit-learn {sklearn.__version__} HistGradientBoostingClassifier {HP}")
    log(f"  반복 수 후보 {STAGES[0]}..{STAGES[-1]} ({len(STAGES)}개), 바깥 fold {OUTER}, 섞기 w {W_MIX}, 블렌드 {fmt(W_BASE)}")

    # ------------------------------------------------------------ 1. 문체 통계량과 R3
    log(f"\n== 1. 문체 통계량 27개와 R3 {el()}")
    csv = next(p for p in (ROOT / "data/train.csv", ROOT / "data/name-that-llm/train.csv") if p.exists())
    train = pd.read_csv(csv).set_index("id").loc[D["ids"]].reset_index()
    assert (train.model.map(LABELS.index).values == y).all() and (train.prompt_id.values == pid).all()
    F = load_features_module()
    S = stylo_from_features(train.text.tolist(), F)
    S_nb = notebook_stylo_raw()(train.text.tolist())
    r3 = float(np.abs(S.astype(np.float64) - S_nb.astype(np.float64)).max())
    ok3 = S.shape == (N, 27) and S_nb.shape == (N, 27) and r3 <= 1e-6
    log(f"  text: {csv.relative_to(ROOT)} (v10 OOF ids 순서, {N}행) | 특성 {list(F.FEATURES)}")
    log(f"  R3 features.feats 27열(log1p) vs v11 노트북 셀 16 stylo_raw: 모양 {S.shape} / {S_nb.shape}, "
        f"최대 절대 차이 {r3:.3g} (기준 ≤ 1e-6) -> {'맞음' if ok3 else '틀림'}")

    # ------------------------------------------------------------ 2. 블렌드와 R1·R2 (BASE)
    log(f"\n== 2. BASE와 재현 점검 R1·R2 (허용 ±{TOL}) {el()}")
    BL = {dn: Blend(D["ng"], D["lora"], DEB[dn], y, folds) for dn in ("H4", "C0", "v10")}
    ok12 = True

    def chk(lab, v, ref):
        nonlocal ok12
        ok = abs(v - ref) <= TOL + 1e-12
        ok12 &= ok
        log(f"  {lab}: {v:.4f} (기대 {ref:.4f}) {'맞음' if ok else '틀림'}")

    def arm(bl, lp):
        g = bl.gate(lp)
        return dict(M1=lp.argmax(1), M2=g.argmax(1), SK=sinkhorn_balance(g).argmax(1))

    R = {dn: {"BASE": arm(BL[dn], BL[dn].blend(W_BASE))} for dn in BL}
    for rid, dn, refs in (("R1", "v10", (0.6320, 0.6383, 0.6390)), ("R2", "H4", (0.6342, 0.6420, 0.6446))):
        a = R[dn]["BASE"]
        for lab, key, ref in zip(("M1 블렌드", "게이트 뒤", "게이트 + Sinkhorn"), ("M1", "M2", "SK"), refs):
            chk(f"{rid} {dn} BASE {lab}", ba(a[key]), ref)
    for dn in BL:
        log(f"  온도 {dn}: {BL[dn].T}")
    if not (ok12 and ok3):
        log(f"  R1~R3: 틀림 있음\n{FAIL}: 재현 점검 어긋남 (R1·R2 {tf(ok12)}, R3 {tf(ok3)})")
        sys.exit(2)

    # ------------------------------------------------------------ 3. 메타 학습
    log(f"\n== 3. 메타 분류기 학습 (바깥 5-fold × (안쪽 4번 + 바깥 1번)) {el()}")
    r7 = []
    META, X = {}, {}
    rows = np.concatenate([folds[k][1] for k in OUTER])
    jobs = [("H4", "H4", 81), ("H4_nost", "H4", 54), ("C0", "C0", 81), ("v10", "v10", 81)]
    for tag, dn, nf in jobs:
        bl = BL[dn]
        Xd = np.hstack([bl.L["ng"], bl.L["lora"], bl.L["deb"], S]).astype(np.float64)[:, :nf]
        X[tag] = Xd
        log(f"  [{tag}] DeBERTa {dn}, 입력 {Xd.shape[1]}개 (ng·lora·deb log 확률 54{' + 문체 27' if nf == 81 else ''})")
        P, P_fix, info = run_meta(Xd, y, fold, pid, tag, r7)
        M, T = to_M(P, y, rows)
        M_fix, T_fix = to_M(P_fix, y, rows)
        META[tag] = dict(M=M, T=T, info=info, P=P, M_fix=M_fix, T_fix=T_fix)
        nll_raw = -np.log(np.clip(P[rows, y[rows]], EPS, None)).mean()
        log(f"  [{tag}] T_meta {T} | 메타 OOF NLL 온도 전 {nll_raw:.4f}, 뒤 {-M[rows, y[rows]].mean():.4f} | "
            f"n_k {[i['n_k'] for i in info]} | 메타 단독 argmax BA {ba(M.argmax(1), rows):.4f} {el()}")
    log(f"  학습 {len(FIT_T)}번, 한 번 평균 {np.mean(FIT_T):.1f}초 (최대 {np.max(FIT_T):.1f}초)")

    # ------------------------------------------------------------ 4. R4·R7
    log(f"\n== 4. 재현 점검 R4·R7 {el()}")
    k0 = OUTER[0]
    a0, b0 = np.where(fold != k0)[0], np.where(fold == k0)[0]
    sp1 = staged(fit(X["H4"][a0], y[a0]), X["H4"][b0])
    sp2 = staged(fit(X["H4"][a0], y[a0]), X["H4"][b0])
    r4 = max(float(np.abs(sp1[s] - sp2[s]).max()) for s in STAGES)
    n0 = META["H4"]["info"][0]["n_k"]
    r4b = float(np.abs(sp1[n0] - META["H4"]["P"][b0]).max())
    ok4 = r4 == 0 and r4b == 0
    log(f"  R4 H4 fold {k0} 바깥 학습 두 번: 반복 수 후보 {len(STAGES)}개 확률의 최대 절대 차이 {r4:.3g}, "
        f"3절 학습의 n_k {n0} 확률과 {r4b:.3g} (기준 0) -> {'맞음' if ok4 else '틀림'}")
    bad7 = [r for r in r7 if r[2] != 0]
    ok7 = not bad7
    log(f"  R7 메타 학습 행과 예측 행의 prompt_id 교집합: 학습 {len(r7)}번 모두 점검 (바깥 {sum('안쪽' not in r[1] for r in r7)}번, "
        f"안쪽 {sum('안쪽' in r[1] for r in r7)}번), 교집합 최대 {max(r[2] for r in r7)}개 (기준 0) -> {'맞음' if ok7 else '틀림'}"
        + (f" | 어긋남 {bad7[:5]}" if bad7 else ""))
    log(f"  R1~R4·R7: {'모두 맞음' if (ok4 and ok7) else '틀림 있음'}")
    if not (ok4 and ok7):
        log(f"{FAIL}: 재현 점검 어긋남 (R4 {tf(ok4)}, R7 {tf(ok7)})")
        sys.exit(2)

    # ------------------------------------------------------------ 5. 군
    log(f"\n== 5. 군별 OOF BA {el()}")
    MIX = lambda dn, M, w=W_MIX: (1 - w) * BL[dn].blend(W_BASE) + w * M  # noqa: E731
    for dn in ("H4", "C0", "v10"):
        R[dn]["META"] = arm(BL[dn], MIX(dn, META[dn]["M"]))
    bh = BL["H4"]
    M4 = META["H4"]["M"]
    R["H4"]["M-only"] = arm(bh, M4)
    R["H4"]["META-nost"] = arm(bh, MIX("H4", META["H4_nost"]["M"]))
    R["H4"]["META-fix200"] = arm(bh, MIX("H4", META["H4"]["M_fix"]))
    WT = {w: arm(bh, MIX("H4", M4, w)) for w in W_TABLE}
    # nested w: fold k를 뺀 4개 fold의 게이트 전 MIX BA로 W_TABLE에서 고름(같으면 작은 w), 이어 붙인 뒤 게이트
    pre = {w: MIX("H4", M4, w) for w in W_TABLE}
    w_picks, nlp = [], np.zeros((N, K))
    for a, b in folds:
        i = int(np.argmax([ba(pre[w].argmax(1), a) for w in W_TABLE]))
        w_picks.append(W_TABLE[i])
        nlp[b] = pre[W_TABLE[i]][b]
    R["H4"]["META-nested-w"] = arm(bh, nlp)

    ARMS = {"H4": ["BASE", "META", "M-only", "META-nost", "META-fix200", "META-nested-w"], "C0": ["BASE", "META"],
            "v10": ["BASE", "META"]}
    log(f"  M-only = 메타 단독 M (M1 칸 = argmax, 게이트 칸 = M → 게이트) | META-nost = 54개 입력 | META-fix200 = 반복 수 {FIX} 고정"
        f"(바깥 학습의 {FIX}번째 확률 = max_iter {FIX} 학습과 같음, 안쪽 CV 없음, T_meta {META['H4']['T_fix']}) | "
        f"META-nested-w = fold 밖 게이트 전 BA로 w 선택 (fold별 {w_picks})")
    log(f"  {'DeBERTa':8s} {'군':14s} {'M1 블렌드':>9s} {'게이트 뒤':>9s} {'+Sinkhorn':>9s} | 게이트 뒤 fold별")
    for dn in ("H4", "C0", "v10"):
        for an in ARMS[dn]:
            a = R[dn][an]
            log(f"  {dn:8s} {an:14s} {ba(a['M1']):9.4f} {ba(a['M2']):9.4f} {ba(a['SK']):9.4f} | {pf_str(per_fold(a['M2']))}")
    log("  군별 95% 구간 (게이트 뒤, bootstrap):")
    for dn in ("H4", "C0", "v10"):
        for an in ARMS[dn]:
            log(f"    {dn} {an}: 게이트 뒤 {ci(R[dn][an]['M2'])}")
    log("  참고 H4 w 표 (MIX = (1 − w)·BLEND + w·M): w, 블렌드 BA, 게이트 뒤 BA, 게이트 + Sinkhorn BA")
    log(f"    w 0.0 (BASE): {ba(R['H4']['BASE']['M1']):.4f}, {ba(R['H4']['BASE']['M2']):.4f}, {ba(R['H4']['BASE']['SK']):.4f}")
    for w in W_TABLE:
        log(f"    w {w:.1f}: {ba(WT[w]['M1']):.4f}, {ba(WT[w]['M2']):.4f}, {ba(WT[w]['SK']):.4f} | 게이트 뒤 fold별 "
            f"{pf_str(per_fold(WT[w]['M2']))}")

    # ------------------------------------------------------------ 6. Δ
    log(f"\n== 6. 차이 Δ = BA(군) − BA(BASE), 같은 DeBERTa 안에서 짝지음: 점 추정 [95% 구간] P(Δ>0) "
        f"(프롬프트 150개 paired bootstrap {len(BOOT)}회, seed 0) {el()}")
    NUM, FD = {}, {}
    for dn in ("H4", "C0", "v10"):
        base = R[dn]["BASE"]
        for an in ARMS[dn][1:]:
            a = R[dn][an]
            log(f"  [{dn}: {an} − BASE]")
            for key, lab in (("M1", "M1 블렌드"), ("M2", "게이트 뒤"), ("SK", "게이트 + Sinkhorn")):
                v, lo, hi, p = NUM[(dn, an, key)] = paired_num(a[key], base[key])
                fd = FD[(dn, an, key)] = np.array(per_fold(a[key])) - np.array(per_fold(base[key]))
                log(f"    {lab:14s}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f} | fold별 Δ "
                    + " / ".join(f"{x:+.4f}" for x in fd) + f" | Δ>0 fold {int((fd > 0).sum())}/5")

    # ------------------------------------------------------------ 7. 지문 단위 표 (H4)
    log(f"\n== 7. 지문 단위 표 (H4, 게이트 뒤 argmax) {el()}")
    okb = R["H4"]["BASE"]["M2"] == y
    okm = R["H4"]["M-only"]["M1"] == y
    okM = R["H4"]["META"]["M2"] == y
    ch = R["H4"]["META"]["M2"] != R["H4"]["BASE"]["M2"]
    log(f"  BASE 정답 {int(okb.sum())}개 | M-only(argmax) 정답 {int(okm.sum())}개 | META 정답 {int(okM.sum())}개 (지문 {N}개)")
    log(f"  BASE 오답 ∧ M-only 정답 {int((~okb & okm).sum())}개 | BASE 정답 ∧ M-only 오답 {int((okb & ~okm).sum())}개 | "
        f"둘 다 정답 {int((okb & okm).sum())}개 | 둘 다 오답 {int((~okb & ~okm).sum())}개")
    log(f"  META가 BASE에서 바꾼 지문 {int(ch.sum())}개: 고침(BASE 오답 → META 정답) {int((ch & ~okb & okM).sum())}개, "
        f"망침(BASE 정답 → META 오답) {int((ch & okb & ~okM).sum())}개, 둘 다 오답 {int((ch & ~okb & ~okM).sum())}개")
    for dn in ("v10", "H4"):
        bl = BL[dn]
        anyc = np.zeros(N, bool)
        for k in ("ng", "lora", "deb"):
            anyc |= bl.L[k].argmax(1) == y
        ob = R[dn]["BASE"]["M2"] == y
        om = R[dn]["META"]["M2"] == y
        log(f"  [{dn}] 세 분기 중 하나라도 1순위 정답 {int(anyc.sum())}개 ({anyc.mean():.1%}, docs/08 v10 77.7% 참고) | "
            f"그중 BASE 정답 {ob[anyc].mean():.1%}, META 정답 {om[anyc].mean():.1%} | 셋 다 오답인 지문 중 BASE 정답 "
            f"{ob[~anyc].mean():.1%}, META 정답 {om[~anyc].mean():.1%} | 전체 정확도 BASE {ob.mean():.1%}, META {om.mean():.1%}")

    # ------------------------------------------------------------ 8. 메타 정보
    log(f"\n== 8. 메타 정보 (fold별 n_k, T_meta, 메타 OOF NLL) {el()}")
    for tag in META:
        m = META[tag]
        nll_f = [float(-m["M"][b, y[b]].mean()) for _, b in (folds[k] for k in OUTER)]
        log(f"  [{tag}] T_meta {m['T']} | n_k " + " / ".join(f"fold {i['k']} {i['n_k']}" for i in m["info"])
            + " | 안쪽 최소 log loss " + " / ".join(f"{i['inner_loss']:.4f}" for i in m["info"])
            + " | 메타 OOF NLL(T 뒤) fold별 " + " / ".join(f"{v:.4f}" for v in nll_f)
            + f" | 전체 {-m['M'][rows, y[rows]].mean():.4f}")
    log(f"  [H4 fix{FIX}] T_meta {META['H4']['T_fix']} | 메타 OOF NLL(T 뒤) {-META['H4']['M_fix'][rows, y[rows]].mean():.4f}")

    # ------------------------------------------------------------ 9. 저장
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sv = dict(ids=D["ids"], y=y, fold=fold, stylo=S, stages=np.array(STAGES), quick=np.array(QUICK), w_mix=np.array(W_MIX))
    for tag, name in (("H4", "H4"), ("C0", "C0"), ("v10", "v10"), ("H4_nost", "H4_nost")):
        sv[f"M_{name}"] = META[tag]["M"].astype(np.float64)
        sv[f"T_meta_{name}"] = np.array(META[tag]["T"])
        sv[f"n_k_{name}"] = np.array([i["n_k"] for i in META[tag]["info"]])
        sv[f"inner_loss_{name}"] = np.stack([i["loss"] for i in META[tag]["info"]])
        sv[f"p_meta_{name}"] = META[tag]["P"]
    sv["M_H4_fix200"] = META["H4"]["M_fix"].astype(np.float64)
    sv["T_meta_H4_fix200"] = np.array(META["H4"]["T_fix"])
    np.savez_compressed(OUT, **sv)
    log(f"\n== 9. 저장: {OUT} (키 {sorted(sv)}) {el()}")

    # ------------------------------------------------------------ 판정 입력
    log(f"\n== 판정 입력 (design 6장, 실행 전 고정. 판정은 S2){' — QUICK 점검, 참고용' if QUICK else ''} {el()}")
    v1, lo1, hi1, p1 = NUM[("H4", "META", "M2")]
    f1 = int((FD[("H4", "META", "M2")] > 0).sum())
    c1 = v1 >= 0.0030 and p1 >= 0.90 and f1 >= 4
    g1 = NUM[("C0", "META", "M2")][0]
    g2 = NUM[("v10", "META", "M2")][0]
    log(f"  C1 H4 META 게이트 뒤 Δ {v1:+.4f} ({v1:+.6f}) [{lo1:+.4f}, {hi1:+.4f}] (≥ +0.0030), P(Δ>0) {p1:.3f} (≥ 0.90), "
        f"Δ>0 fold {f1}/5 (≥ 4/5) -> {tf(c1)}")
    log(f"  G1 C0 DeBERTa(메타 다시 학습) META − BASE 게이트 뒤 Δ {g1:+.4f} ({g1:+.6f}) (≥ 0) -> {tf(g1 >= 0)}")
    log(f"  G2 v10 DeBERTa(메타 다시 학습) META − BASE 게이트 뒤 Δ {g2:+.4f} ({g2:+.6f}) (≥ −0.0020) -> {tf(g2 >= -0.0020)}")
    log(f"  (기각 규칙 확인용) C1의 Δ ≤ 0 -> {tf(v1 <= 0)}. C2·C3은 sim_h3.log")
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
