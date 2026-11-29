"""실험 11-H8 fit (design.md 3.1~3.3절): 확신 높은 fold 검증 행을 가짜 라벨로 n-gram 학습에 더해 OOF를 냅니다. CPU만.

analysis_pool/pool_oof.py를 고치지 않고 import해서 씁니다(캐시 out/pool/cache_n5000/은 읽기만, 결과는 out/v11/H8/).
새 fit은 pool_oof.fit의 n5000_bal 경로를 그대로 옮기고 두 가지만 다릅니다.
  - stack_blocks parts에 가짜 행 블록 (csr_parts(Xt), stylo_block(St[S_k], stats), S_k)를 셋째로 더함
  - 라벨·가중치 배열 끝에 ŷ[S_k](D3은 y[S_k])와 w_pl을 붙임
문체 표준화 통계 stats는 St[a]로만 구합니다(가짜 행 제외). fold 순서와 notebook_defs() 호출 순서를 지켜
LinearSVC(liblinear)가 쓰는 전역 난수 상태를 n5000_bal과 맞춥니다(가짜 라벨 계산은 notebook_defs() 전에 끝냄).

가짜 라벨(design 3.1절 1~2번, pl_precheck.py와 같은 코드): G0 = gated(oof_v10 ng_logits)의 게이트 뒤 점수,
conf = max softmax(G0), ŷ = argmax G0. fold k 검증 행 b 중 conf ≥ τ, 예측 라벨마다 floor(cap × len(b) / 18)개까지
(conf 높은 순, np.argsort(-conf, kind="stable")).

하위 명령 (저장소 루트에서):
  selftest      작은 행렬(풀 400행, train 300행 + 가짜 50행)로 3블록 조립이 sparse.vstack(with_stylo ...)과 비트 단위로
                같은지, 빈 가짜 블록을 더해도 2블록 결과와 같은지 확인 (가벼움)
  select        fit 없이 가짜 라벨만 골라 군별 행 수·정확도·fold별 행 수를 찍음 (P1 기대 805, 0.925, [167, 170, 162, 156, 150])
  repro         재현 점검 1: 가짜 행 0개로 fold 0만 fit, n5000_bal fold 0 행과 비교 (최대 절대 차이 ≤ 1e-6, argmax 다른 행 0개)
  fit <군>      P1 | D1 | D2 | D3. out/v11/H8/ngram_oof_<군>.npz
"""
import gc, sys, time
from pathlib import Path

import numpy as np
import scipy.sparse as sparse
from scipy.special import log_softmax, logsumexp, softmax
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "analysis_pool"))
import pool_oof  # noqa: E402  (analysis_pool/pool_oof.py, 고치지 않음)
from pool_oof import PeakMemory, csr_parts, load_cache, notebook_defs, require_memory, stack_blocks  # noqa: E402

OUT = ROOT / "out" / "v11" / "H8"
CACHE = "5000"
BASE_OOF = ROOT / "out" / "pool" / "ngram_oof_n5000_bal.npz"
FAIL = "### H8 실패"
ARMS = {  # design 3.2절 (바꾸지 않음)
    "P1": dict(tau=0.7, cap=0.5, w_pl=4.0, label="pred"),
    "D1": dict(tau=0.9, cap=0.5, w_pl=4.0, label="pred"),
    "D2": dict(tau=0.7, cap=0.5, w_pl=12.0, label="pred"),
    "D3": dict(tau=0.7, cap=0.5, w_pl=4.0, label="true"),
}

LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
assert LABELS == pool_oof.LABELS
FAMILIES = {p: [i for i, l in enumerate(LABELS) if l.startswith(p)] for p in ("gpt", "gemini", "claude", "glm")}
GATE_ALPHA = dict(gpt=0.75, gemini=0.25, claude=0.5, glm=1.0)
FIXED = dict(lora=0.6, deb=0.2, ng=0.2)
GRID = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3)

v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
y, fold, prompt = v4["y"], v4["fold"], v4["prompt_id"]
folds = [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(5)]
z = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
assert (z["y"] == y).all()


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- ngram_source_balance_eval.py와 같은 코드 (옮겨 씀)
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


# ---------------------------------------------------------------- pl_precheck.py와 같은 코드 (옮겨 씀)
def select(conf, pred, idx, tau, cap_frac):
    """idx 행 중 conf >= tau, 예측 라벨마다 최대 floor(cap_frac * len(idx) / 18)개(conf 높은 순)."""
    cand = idx[conf[idx] >= tau]
    if cap_frac is None:
        return cand
    cap = int(np.floor(cap_frac * len(idx) / 18))
    keep = []
    for c in range(18):
        r = cand[pred[cand] == c]
        keep.append(r[np.argsort(-conf[r], kind="stable")][:cap])
    return np.sort(np.concatenate(keep))


def pseudo_labels():
    """G0 = v10 게이트 뒤 점수. 반환 conf, ŷ (pl_precheck.py와 같음)."""
    _, G0 = gated(z["ng_logits"])
    return softmax(G0, axis=1).max(1), G0.argmax(1)


def arm_selection(arm, conf, pred):
    cfg = ARMS[arm]
    sel = [select(conf, pred, b, cfg["tau"], cfg["cap"]) for _, b in folds]
    lab = pred if cfg["label"] == "pred" else y
    return sel, lab


def cmd_select():
    conf, pred = pseudo_labels()
    for arm in ARMS:
        sel, lab = arm_selection(arm, conf, pred)
        allsel = np.concatenate(sel)
        fa = [round(float((lab[s] == y[s]).mean()), 3) for s in sel]
        log(f"{arm}: 가짜 행 {len(allsel)}개, 가짜 라벨 정확도 {(lab[allsel] == y[allsel]).mean():.3f}, "
            f"fold별 행 수 {[len(s) for s in sel]}, fold별 정확도 {fa}, 덮인 라벨 {(np.bincount(lab[allsel], minlength=18) > 0).sum()}")
    sel, _ = arm_selection("P1", conf, pred)
    ok = (sum(map(len, sel)) == 805 and f"{(pred[np.concatenate(sel)] == y[np.concatenate(sel)]).mean():.3f}" == "0.925"
          and [len(s) for s in sel] == [167, 170, 162, 156, 150])
    log(f"P1 가짜 라벨이 pl_precheck.log와 같은가 (805, 0.925, [167, 170, 162, 156, 150]): {ok}")
    return ok


def cmd_selftest():
    G = notebook_defs()
    meta, Xp, Xt, St, Sp, yp = load_cache(CACHE)
    m = 400
    Xp_small = sparse.csr_matrix((np.array(Xp[0][:Xp[2][m]]), np.array(Xp[1][:Xp[2][m]]), Xp[2][:m + 1]),
                                 shape=(m, meta["n_features"]))
    a = np.arange(0, 300)
    S_k = np.sort(np.random.default_rng(0).choice(np.arange(300, len(St)), 50, replace=False))
    stats = (St[a].mean(0), St[a].std(0) + 1e-6)
    ws, sb = G["with_stylo"], G["stylo_block"]
    ref = sparse.vstack([ws(Xt[a], St[a], stats), ws(Xp_small, Sp[:m], stats), ws(Xt[S_k], St[S_k], stats)]
                        ).tocsr().astype(np.float64)
    got = stack_blocks([(csr_parts(Xt[a]), sb(St[a], stats)), (csr_parts(Xp_small), sb(Sp[:m], stats)),
                        (csr_parts(Xt), sb(St[S_k], stats), S_k)], meta["n_features"])

    def same(p, q):
        return (p.shape == q.shape and np.array_equal(p.indptr, q.indptr) and np.array_equal(p.indices, q.indices)
                and np.array_equal(p.data, q.data))

    two = stack_blocks([(csr_parts(Xt[a]), sb(St[a], stats)), (csr_parts(Xp_small), sb(Sp[:m], stats))], meta["n_features"])
    empty = np.array([], dtype=np.int64)
    two_e = stack_blocks([(csr_parts(Xt[a]), sb(St[a], stats)), (csr_parts(Xp_small), sb(Sp[:m], stats)),
                          (csr_parts(Xt), sb(St[empty], stats), empty)], meta["n_features"])
    ok1, ok2 = same(ref, got), same(two, two_e)
    log(f"selftest: 3블록 조립(가짜 행 50개)이 sparse.vstack(with_stylo ...)과 비트 단위로 같은가: {ok1} "
        f"(행 {got.shape[0]}, nnz {got.nnz:,}) | 빈 가짜 블록을 더한 결과가 2블록과 같은가: {ok2}")
    return ok1 and ok2


def fit_folds(arm, only_fold0=False):
    """pool_oof.fit의 n5000_bal 경로 + 가짜 행 블록. arm=None이면 가짜 행 0개."""
    meta_path = ROOT / "out" / "pool" / f"cache_n{CACHE}" / "meta.json"
    import json
    meta = json.loads(meta_path.read_text())
    nnz_fit = meta["nnz_pool"] + meta["nnz_train"] * 0.8 + (meta["rows"] + 2160) * 27
    need = 1.5 + 28 * nnz_fit / 2**30
    # 가짜 라벨은 notebook_defs() 전에 계산 (전역 난수 상태를 n5000_bal과 같게)
    if arm is None:
        sel, lab, w_pl = [np.array([], dtype=np.int64) for _ in folds], y, 0.0
    else:
        conf, pred = pseudo_labels()
        sel, lab = arm_selection(arm, conf, pred)
        w_pl = ARMS[arm]["w_pl"]
    avail = require_memory(need, f"H8 fit {arm}", wait_min=30)
    log(f"fit {arm or 'repro'}: 설정 {ARMS.get(arm)}, 예상 최대 메모리 {need:.1f}GB, 남은 메모리 {avail:.1f}GB")
    peak, t0 = PeakMemory(), time.time()
    G = notebook_defs()
    assert (G["y"] == y).all()
    K = len(LABELS)
    _, Xp, Xt, St, Sp, yp = load_cache(CACHE)
    counts = np.bincount(yp, minlength=K)
    w_pool = (len(yp) / K / counts)[yp]  # _bal
    train_weight = 12.0
    BA = G["balanced_accuracy_score"]
    oof, n_iter, fold_min, keep = np.zeros((len(y), K)), [], [], np.arange(len(yp))
    for k, (a, b) in enumerate(G["cv_folds"]):
        assert np.array_equal(a, folds[k][0]) and np.array_equal(b, folds[k][1])
        if only_fold0 and k > 0:
            break
        require_memory(need, f"H8 fit {arm}의 fold {k}", wait_min=30)
        t1 = time.time()
        S_k = sel[k]
        assert np.isin(S_k, b).all()
        stats = (St[a].mean(0), St[a].std(0) + 1e-6)  # 가짜 행 제외
        X_fit = stack_blocks([(csr_parts(Xt[a]), G["stylo_block"](St[a], stats)),
                              (Xp, G["stylo_block"](Sp[keep], stats), keep),
                              (csr_parts(Xt), G["stylo_block"](St[S_k], stats), S_k)], meta["n_features"])
        model = G["LinearSVC"](C=G["CFG"]["svc_c"])
        model.fit(X_fit, np.concatenate([y[a], yp[keep], lab[S_k]]),
                  sample_weight=np.concatenate([np.full(len(a), train_weight), w_pool[keep], np.full(len(S_k), w_pl)]))
        del X_fit; gc.collect()
        oof[b] = model.decision_function(G["with_stylo"](Xt[b], St[b], stats))
        n_iter.append(int(np.max(model.n_iter_))); fold_min.append((time.time() - t1) / 60)
        del model
        acc = float((lab[S_k] == y[S_k]).mean()) if len(S_k) else float("nan")
        log(f"  fold {k}: 가짜 행 {len(S_k)}개 (가짜 라벨 정확도 {acc:.3f}), n-gram fold BA {BA(y[b], oof[b].argmax(1)):.4f}, "
            f"liblinear 반복 수 {n_iter[-1]}, fit {fold_min[-1]:.1f}분, 지금까지 최대 메모리 {peak.anon:.1f}GB")
    return dict(oof=oof, sel=sel, lab=lab, w_pl=w_pl, n_iter=n_iter, fold_min=fold_min, peak=peak.anon,
                total_min=(time.time() - t0) / 60, BA=BA)


def cmd_repro():
    r = fit_folds(None, only_fold0=True)
    b = folds[0][1]
    ref = np.load(BASE_OOF)["oof_ng"]
    d = float(np.abs(r["oof"][b] - ref[b]).max())
    n = int((r["oof"][b].argmax(1) != ref[b].argmax(1)).sum())
    ok = d <= 1e-6 and n == 0
    log(f"재현 점검 1: 가짜 행 0개 fold 0 점수 − n5000_bal fold 0 점수 최대 절대 차이 {d:.3g} (기준 ≤ 1e-6), "
        f"argmax 다른 행 {n}개 (기준 0) -> {'통과' if ok else '실패'} | fit {r['fold_min'][0]:.1f}분, "
        f"liblinear 반복 수 {r['n_iter'][0]}, 최대 메모리 {r['peak']:.1f}GB")
    if not ok:
        log(f"{FAIL}: 재현 점검 1")
        sys.exit(2)


def cmd_fit(arm):
    assert arm in ARMS, arm
    OUT.mkdir(parents=True, exist_ok=True)
    r = fit_folds(arm)
    oof, sel, lab, BA = r["oof"], r["sel"], r["lab"], r["BA"]
    fold_of = np.concatenate([np.full(len(s), k) for k, s in enumerate(sel)])
    allsel = np.concatenate(sel)
    np.savez_compressed(OUT / f"ngram_oof_{arm}.npz", oof_ng=oof, sel=allsel, sel_fold=fold_of, pl_label=lab[allsel],
                        n_sel=np.array([len(s) for s in sel]), tau=ARMS[arm]["tau"], cap=ARMS[arm]["cap"],
                        w_pl=ARMS[arm]["w_pl"], label=ARMS[arm]["label"], fold_min=np.array(r["fold_min"]),
                        fit_min=sum(r["fold_min"]), n_iter=np.array(r["n_iter"]), peak_anon_gb=r["peak"])
    folds_ba = [round(float(BA(y[b], oof[b].argmax(1))), 3) for _, b in folds]
    log(f"{arm}: n-gram OOF BA {BA(y, oof.argmax(1)):.4f} (fold별 {folds_ba}) | 가짜 행 {len(allsel)}개 "
        f"(fold별 {[len(s) for s in sel]}), 가짜 라벨 정확도 {(lab[allsel] == y[allsel]).mean():.3f} | "
        f"liblinear 반복 수 {r['n_iter']} | fit {sum(r['fold_min']):.1f}분 (fold당 {np.mean(r['fold_min']):.1f}분), "
        f"전체 {r['total_min']:.1f}분, 최대 메모리 {r['peak']:.1f}GB | 저장 {OUT / f'ngram_oof_{arm}.npz'}")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "selftest":
        sys.exit(0 if cmd_selftest() else 1)
    elif cmd == "select":
        sys.exit(0 if cmd_select() else 1)
    elif cmd == "repro":
        cmd_repro()
    elif cmd == "fit":
        cmd_fit(args[0])
    else:
        raise SystemExit(f"알 수 없는 명령 {cmd}")
