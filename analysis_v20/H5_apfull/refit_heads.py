"""v20-H5 (나): A의 V1 머리 둘(PB-115 LR+LGB, 54특징 LR)을 train 2,699행에서 다시 맞추고 정직한 OOF를 냄. CPU만.

design.md 4절 그대로. 기준(base) = 공개 특징 `lumibee/ntl-prefixb-full-115`, 후보(cand) = 우리 `--pack` 특징((가) 출력으로 지은 폴더).
머리 식은 A 셀 29(`v1_stage_a.py`, 바이트 사본)의 하이퍼파라미터 그대로이고, V1 블렌드 식(compute_hybrid_delta·marginal_logodds·
conditional_glm_vote·build_54_matrix)은 그 파일에서 import. 블렌드 사전 분포·BA·bootstrap은 tools/eval/ntl_eval.py(Base, wba, lsm,
sinkhorn_balance, FIXED, SK)를 그대로 씀.

  # 기준: 점검 0(코드 동등) + 54특징 레시피 + 기준 재현(GroupKFold, 0.7694 ± 0.005) + 공식 fold OOF 저장
  .venv/bin/python -I analysis_v20/H5_apfull/refit_heads.py base --feat-dir out/v20/H5/pb115_public \
      --out out/v20/H5/refit/base_oof.npz
  # 후보: 같은 OOF + 기준과 비교(주 Δ·구간, R54 가드, A′ 흉내) → "판정 입력" 줄
  ... refit_heads.py cand --feat-dir out/v20/H5/pbpack_ds --base-npz out/v20/H5/refit/base_oof.npz --base-feat-dir out/v20/H5/pb115_public \
      --out out/v20/H5/refit/cand_oof.npz
  # 54특징 머리 내보내기(특징 폴더 전체 2,699행에 맞춤, payload ll_model.json에서 mean·scale·coef·intercept만 바꿈)
  ... refit_heads.py export --feat-dir DIR --ll-model-in <payload ll_model.json> --ll-model-out DIR/ll_model.json
  --quick: smoke(LGB seed 1개·트리 20, bootstrap 50회, n_jobs 1). 판정에 쓰지 않음.
"""
import argparse
import hashlib
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools/eval"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "out/v20/H5/pylib"))   # lightgbm 4.7.0 (공용 .venv에 없음, --target으로 따로 깜)
import ntl_eval as ne  # noqa: E402
import v1_stage_a as st  # noqa: E402  (A 셀 29 바이트 사본)

LABELS = ne.LABELS
G53, GF = LABELS.index("glm-5.3"), LABELS.index("glm-5.3-flash")
TRAIN_CSV = ROOT / "data/name-that-llm/train.csv"
PUB_BIN_BA, PUB_3W_BA, REPRO_TOL = 0.7694, 0.6974, 0.005
COVERS = (0.25, 0.40)                       # 주 = 0.25 (A 실제 V1 덮개 약 24.7%), 보조 = 0.40 (A의 --max-cover)
GUARD = dict(m=0.03, gap_lo=0.85, gap_hi=1.18, cls=0.02)   # R54 (v20-H4와 같은 문턱)
T0 = time.time()
Q = dict(quick=False, n_jobs=4)


def log(*a):
    print(*a, flush=True)


def sha16(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


# ---------------------------------------------------------------- 특징
def load_feats(d, ids):
    d = Path(d)
    spec = json.loads((d / "spec.json").read_text())
    assert spec["format"] == "ntl-prefixb-115-v1"
    tf = {t: pd.read_csv(d / f"{t}_features.csv", dtype={"id": str}).set_index("id").loc[ids] for t in ("flash", "glm53")}
    X54 = st.build_54_matrix(tf, ids, spec["features_54"], spec["diff_features"])
    p61 = pd.read_parquet(d / "paired_token_features.parquet")
    X61 = p61.loc[ids][spec["features_61"]].to_numpy(np.float64)
    X = np.hstack([X54, X61])
    assert np.isfinite(X).all() and X.shape == (len(ids), 115)
    return X54, X, spec, tf, p61


# ---------------------------------------------------------------- 머리 (셀 29와 같은 하이퍼파라미터)
def pb115_fit_predict(Xtr, ytr, Xte):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    import lightgbm as lgb
    sc = StandardScaler().fit(Xtr)
    a, b = sc.transform(Xtr), sc.transform(Xte)
    p_lr = LogisticRegression(C=0.025, max_iter=1000).fit(a, ytr).predict_proba(b)
    seeds, n_est = ((42,), 20) if Q["quick"] else ((42, 1042, 2042), 220)
    pl = []
    for sd in seeds:
        clf = lgb.LGBMClassifier(objective="multiclass", num_class=len(LABELS), n_estimators=n_est, learning_rate=0.03,
                                 num_leaves=15, min_child_samples=25, subsample=0.8, colsample_bytree=0.7,
                                 reg_alpha=1.0, reg_lambda=5.0, random_state=sd, verbose=-1, n_jobs=Q["n_jobs"]).fit(a, ytr)
        pl.append(clf.predict_proba(b))
    return np.clip(0.55 * p_lr + 0.45 * np.mean(pl, axis=0), 1e-8, 1.0)


def m54_fit(Xtr, ytr):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr)
    return sc, LogisticRegression(C=0.05, max_iter=1000).fit(sc.transform(Xtr), ytr)


def oof(X54, X115, y, folds, X54_val=None, X115_val=None):
    """fold마다 train 행으로 맞추고 val 행을 예측. *_val을 주면 val 행 특징만 그것으로(A′ 흉내)."""
    X54_val = X54 if X54_val is None else X54_val
    X115_val = X115 if X115_val is None else X115_val
    p18, l54 = np.zeros((len(y), len(LABELS))), np.zeros((len(y), len(LABELS)))
    for k, (tr, va) in enumerate(folds):
        p18[va] = pb115_fit_predict(X115[tr], y[tr], X115_val[va])
        sc, m = m54_fit(X54[tr], y[tr])
        l54[va] = m.predict_log_proba(sc.transform(X54_val[va]))
        log(f"    fold {k}: train {len(tr)} / val {len(va)} [{time.time() - T0:.0f}초]")
    return p18, l54


# ---------------------------------------------------------------- 지표
def head_metrics(y, p18):
    glm = np.isin(y, [G53, GF])
    pg = p18[:, G53] + p18[:, GF]
    y3 = np.where(y == G53, 1, np.where(y == GF, 2, 0))
    p3 = np.column_stack([1 - pg, p18[:, G53], p18[:, GF]])
    from sklearn.metrics import balanced_accuracy_score as bas
    pair = p18[glm][:, [G53, GF]].argmax(1) == (y[glm] == GF).astype(int)
    return dict(ba18=ne.wba(y, p18.argmax(1)), bin_ba=float(bas(glm, pg > 0.5)), ba3=float(bas(y3, p3.argmax(1))),
                glm_pair_acc=float(pair.mean()), nll=float(-np.log(p18[np.arange(len(y)), y]).mean()))


def dist_stats(p):
    s = np.sort(p, 1)
    gap = s[:, -1] - s[:, -2]
    return dict(m=float(s[:, -1].mean()), g=np.percentile(gap, [25, 50, 75]).tolist(), c=p.mean(0).tolist())


def guard(pc, pb):
    a, b = dist_stats(pc), dist_stats(pb)
    dm = abs(a["m"] - b["m"])
    ratio = [x / y for x, y in zip(a["g"], b["g"])]
    dc = float(np.max(np.abs(np.array(a["c"]) - np.array(b["c"]))))
    ok = dm <= GUARD["m"] and all(GUARD["gap_lo"] <= r <= GUARD["gap_hi"] for r in ratio) and dc <= GUARD["cls"]
    return ok, dict(dm=dm, gap_ratio=ratio, dcls=dc, m_cand=a["m"], m_base=b["m"])


def fit_temp(pc, m_target):
    lo, hi = 0.5, 2.0
    m = lambda t: dist_stats(np.exp(log_softmax(np.log(pc) / t, 1)))["m"]
    if not (m(hi) <= m_target <= m(lo)):
        return None
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if m(mid) > m_target else (lo, mid)
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------- V1 대리 (A 셀 29·31 식)
def prior(B):
    T = {k: B.best_t(v) for k, v in B.raw.items()}
    L = {k: ne.lsm(v, T[k]) for k, v in B.raw.items()}
    r0 = B.run(L, ne.FIXED)
    sk_ba = ne.wba(B.y, r0["sk"])
    zl = log_softmax(ne.sinkhorn_balance(r0["gate_lp"], **ne.SK), 1)
    assert (zl.argmax(1) == r0["sk"]).all()
    return zl, sk_ba


def v1_proxy(zl, ll18, l54, cover, model):
    n = len(zl)
    mass = np.exp(zl[:, [G53, GF]]).sum(1)
    order = np.argsort(-mass, kind="stable")
    sel = order[:int(cover * n)]
    m3 = st.marginal_logodds(ll18[sel], LABELS)
    delta, cal = st.compute_hybrid_delta(zl, ll18[sel], LABELS, model["W"], model["entropy_ref"], hybrid_alpha=0.50,
                                         marg_w=1.2, marg_href=0.90, ll_m3_override=m3)
    pos = np.empty(n, dtype=int)
    pos[order] = np.arange(n)
    ramp = np.clip((pos[sel] / n - .30) / .10, 0., 1.)
    if np.any(ramp):
        delta += .10 * ramp[:, None] * (cal["w3"] * m3 - cal["w18"] * ll18[sel])
    post = zl.copy()
    post[sel] = zl[sel] + delta
    post[sel] = st.conditional_glm_vote(zl[sel], post[sel], l54[sel], LABELS)
    return post.argmax(1), dict(changed=float((post.argmax(1) != zl.argmax(1)).mean()), n_sel=len(sel), tp18=cal["tp18"], w18=cal["w18"])


def proxy_all(B, zl, p18, l54, model, tag):
    out = {}
    for cv in COVERS:
        pred, info = v1_proxy(zl, np.log(p18), l54, cv, model)
        out[cv] = pred
        log(f"  [{tag}] V1 대리 덮개 {cv:.2f}: BA {ne.wba(B.y, pred):.4f} (사전 SK {ne.wba(B.y, zl.argmax(1)):.4f}) | "
            f"고른 행 {info['n_sel']}, 바뀐 몫 {info['changed']:.4f}, tp18 {info['tp18']:.3f}, w18 {info['w18']:.3f}")
    return out


# ---------------------------------------------------------------- 점검 0: 셀 29 fit_and_predict_pb115와 같은가
def check0(feat_dir, tr, model):
    ids = tr.id.tolist()
    y = np.array([LABELS.index(m) for m in tr.model])
    X54, X115, spec, tf, p61 = load_feats(feat_dir, ids)
    te = ids[::9][:300]
    fake = types.ModuleType("v1_token_features")
    fake.extract_paired_score_features = lambda a, b: p61
    sys.modules["v1_token_features"] = fake
    feats_te = {t: tf[t].loc[te] for t in tf}
    ll_ref, _ = st.fit_and_predict_pb115(str(feat_dir), str(TRAIN_CSV), feats_te, te, "x", "y", LABELS)
    pos = {i: j for j, i in enumerate(ids)}
    mine = pb115_fit_predict(X115, y, X115[[pos[i] for i in te]])
    d = float(np.abs(np.exp(ll_ref) - mine).max())
    same = d < 1e-9 or Q["quick"]   # quick은 LGB 설정이 달라 비교 안 됨
    log(f"  점검 0 PB-115 (셀 29 fit_and_predict_pb115 vs 우리 함수, 300행): 최대 |Δp| {d:.2e} → {'같음' if d < 1e-9 else ('quick이라 판정 밖' if Q['quick'] else '다름')}")
    sc, m = m54_fit(X54, np.array([model["classes"].index(LABELS[k]) for k in y]))
    dm = float(np.abs(sc.mean_ - np.array(model["mean"])).max())
    ds = float(np.abs(sc.scale_ - np.array(model["scale"])).max() / np.abs(np.array(model["scale"])).max())
    dc = float(np.abs(m.coef_ - np.array(model["coef"])).max())
    log(f"  점검 0 54특징 레시피(공개 특징 전체 → payload ll_model.json): mean 최대 차 {dm:.2e}, scale 최대 상대 차 {ds:.2e}, "
        f"coef 최대 차 {dc:.3e} (coef 최대 |값| {np.abs(np.array(model['coef'])).max():.3f}) — 보고만")
    return same, dict(pb115_max_dp=d, m54_mean=dm, m54_scale_rel=ds, m54_coef=dc)


def setup(a):
    Q["quick"], Q["n_jobs"] = a.quick, (1 if a.quick else a.n_jobs)
    B = ne.Base()
    if a.quick:
        B.boot_counts = B.boot_counts[:50]
    tr = pd.read_csv(TRAIN_CSV, dtype={"id": str})
    trb = tr.set_index("id").loc[B.ids]
    y = np.array([LABELS.index(m) for m in trb.model])
    assert (y == B.y).all()
    return B, tr, y


def run_oof(a, B, y, feat_dir, tag):
    ids = list(B.ids)
    X54, X115, *_ = load_feats(feat_dir, ids)
    log(f"\n== {tag}: 공식 fold OOF ({feat_dir}) — 행 {len(ids)}, X54 {X54.shape}, X115 {X115.shape}")
    p18, l54 = oof(X54, X115, y, B.folds)
    hm = head_metrics(y, p18)
    log(f"  [{tag}] 머리 단독(공식 fold): 18클래스 BA {hm['ba18']:.4f}, GLM 이진 BA {hm['bin_ba']:.4f}, 3-way BA {hm['ba3']:.4f}, "
        f"GLM 쌍 정답률 {hm['glm_pair_acc']:.4f}, NLL {hm['nll']:.4f} | 54특징 단독 BA {ne.wba(y, l54.argmax(1)):.4f}")
    return X54, X115, p18, l54, hm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("base", "cand", "export"))
    ap.add_argument("--feat-dir", required=True)
    ap.add_argument("--out")
    ap.add_argument("--base-npz")
    ap.add_argument("--base-feat-dir")
    ap.add_argument("--ll-model-in", default=str(ROOT / "out/v20/H5/payload/ll_model.json"))
    ap.add_argument("--ll-model-out")
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    feat = Path(a.feat_dir)
    log(f"v20-H5 refit_heads {a.mode} | 특징 {feat} (sha16 flash {sha16(feat / 'flash_features.csv')}, glm53 {sha16(feat / 'glm53_features.csv')}, "
        f"paired {sha16(feat / 'paired_token_features.parquet')}, spec {sha16(feat / 'spec.json')}) | quick {a.quick}")
    model = json.loads(Path(a.ll_model_in).read_text())
    assert model["format"] == "ntl-v1-ll-model-1"

    if a.mode == "export":
        tr = pd.read_csv(TRAIN_CSV, dtype={"id": str})
        X54, *_ = load_feats(feat, tr.id.tolist())
        sc, m = m54_fit(X54, tr.model.map({c: i for i, c in enumerate(model["classes"])}).to_numpy())
        assert list(m.classes_) == list(range(len(model["classes"])))
        new = dict(model, mean=sc.mean_.tolist(), scale=sc.scale_.tolist(), coef=m.coef_.tolist(), intercept=m.intercept_.tolist(),
                   source=model.get("source", "") + " | refit v20-H5 on " + feat.name + " (StandardScaler + LR C 0.05, 2,699 rows)")
        assert set(new) == set(model) and all(new[k] == model[k] for k in model if k not in ("mean", "scale", "coef", "intercept", "source"))
        Path(a.ll_model_out).write_text(json.dumps(new, indent=1) + "\n")
        log(f"  내보냄 {a.ll_model_out} (sha16 {sha16(a.ll_model_out)}); 바뀐 키: mean, scale, coef, intercept, source")
        log("== REFIT EXPORT DONE ==")
        return 0

    B, tr, y = setup(a)
    zl, sk_ba = prior(B)
    log(f"사전 분포: ntl_eval v11 구성 OOF SK BA {sk_ba:.4f} (기대 {ne.REF['sk']})")
    res = dict(mode=a.mode, quick=a.quick, feat_dir=str(feat), ids=np.asarray(B.ids), y=y)

    if a.mode == "base":
        log("\n== 점검 0: 코드 동등")
        ok0, info0 = check0(feat, tr, model)
        log("\n== 기준 재현: 공개 기록과 같은 나눔 GroupKFold(prompt_id, 5), PB-115 18클래스")
        from sklearn.model_selection import GroupKFold
        ids_tr = tr.id.tolist()
        X54t, X115t, *_ = load_feats(feat, ids_tr)
        yt = np.array([LABELS.index(m) for m in tr.model])
        gk = list(GroupKFold(n_splits=5).split(X115t, yt, tr.prompt_id.to_numpy()))
        p18g, _ = oof(X54t, X115t, yt, gk)
        hg = head_metrics(yt, p18g)
        repro = abs(hg["bin_ba"] - PUB_BIN_BA) <= REPRO_TOL
        log(f"  GroupKFold: GLM 이진 BA {hg['bin_ba']:.4f} (공개 {PUB_BIN_BA}, 차 {hg['bin_ba'] - PUB_BIN_BA:+.4f}) → "
            f"{'재현 PASS' if repro else '재현 FAIL'} (±{REPRO_TOL}) | 3-way BA {hg['ba3']:.4f} (공개 {PUB_3W_BA}, 차 {hg['ba3'] - PUB_3W_BA:+.4f}, 판정 밖) | "
            f"18클래스 BA {hg['ba18']:.4f}")
        X54, X115, p18, l54, hm = run_oof(a, B, y, feat, "기준")
        pr = proxy_all(B, zl, p18, l54, model, "기준")
        res.update(p18=p18, l54=l54, pred25=pr[0.25], pred40=pr[0.40], p18_gkf=p18g,
                   info=json.dumps(dict(check0=info0, head=hm, head_gkf=hg, repro=repro, sk_prior=sk_ba)))
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(a.out, **res)
            log(f"  저장 {a.out}")
        log(f"\n기준 재현 입력: GLM 이진 BA {hg['bin_ba']:.4f} vs {PUB_BIN_BA} (±{REPRO_TOL}) → {'PASS' if repro else 'FAIL'} | "
            f"점검 0 {'PASS' if ok0 else 'FAIL'} | 기준 V1 대리 BA(덮개 0.25) {ne.wba(y, pr[0.25]):.4f} [{time.time() - T0:.0f}초]")
        log("== REFIT BASE DONE ==" if (repro and ok0) else "== REFIT BASE FAIL ==")
        return 0 if (repro and ok0) else 2

    # ---- cand
    base = np.load(a.base_npz, allow_pickle=True)
    assert (base["ids"] == np.asarray(B.ids)).all() and bool(base["quick"]) == a.quick
    X54, X115, p18, l54, hm = run_oof(a, B, y, feat, "후보")
    ok_g, gi = guard(p18, base["p18"])
    t = None
    log(f"\n== R54 분포 가드(후보 vs 기준 OOF PB-115): 최대 확률 평균 차 {gi['dm']:.4f} (≤ {GUARD['m']}), 차 분위 비 "
        + "/".join(f"{r:.3f}" for r in gi["gap_ratio"]) + f" ([{GUARD['gap_lo']}, {GUARD['gap_hi']}]), 클래스 평균 최대 차 {gi['dcls']:.4f} (≤ {GUARD['cls']}) → "
        + ("PASS" if ok_g else "넘음"))
    p18_use = p18
    if not ok_g:
        t = fit_temp(p18, gi["m_base"])
        if t is not None:
            p18_use = np.exp(log_softmax(np.log(p18) / t, 1))
            ok_g, gi2 = guard(p18_use, base["p18"])
            log(f"  TEMP t = {t:.4f} → 다시 잼: 평균 차 {gi2['dm']:.4f}, 비 " + "/".join(f"{r:.3f}" for r in gi2["gap_ratio"])
                + f", 클래스 {gi2['dcls']:.4f} → {'PASS(TEMP)' if ok_g else 'FAIL'}")
        else:
            log("  TEMP: [0.5, 2.0]에서 맞출 수 없음 → FAIL")
    pr = proxy_all(B, zl, p18_use, l54, model, "후보")
    log("\n== 주 Δ: V1 대리 BA(후보 머리·후보 특징) − (기준 머리·기준 특징), 프롬프트 150개 paired bootstrap")
    out = {}
    for cv, key in ((0.25, "pred25"), (0.40, "pred40")):
        d, lo, hi, p = B.delta(pr[cv], base[key])
        fix = int(((pr[cv] == y) & (base[key] != y)).sum())
        brk = int(((pr[cv] != y) & (base[key] == y)).sum())
        out[cv] = (d, lo, hi, p)
        log(f"  덮개 {cv:.2f}{' (주)' if cv == 0.25 else ' (보조)'}: Δ {d:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f} | 고침 {fix} / 망침 {brk}")
    hb = json.loads(str(base["info"]))["head"]
    log("  머리 단독 Δ(후보 − 기준): " + ", ".join(f"{k} {hm[k] - hb[k]:+.4f}" for k in ("ba18", "bin_ba", "ba3", "glm_pair_acc", "nll")))
    if a.base_feat_dir:
        log("\n== A′ 흉내(보조): 기준 특징으로 맞춘 머리 + 후보 특징 검증행")
        X54b, X115b, *_ = load_feats(a.base_feat_dir, list(B.ids))
        p18m, l54m = oof(X54b, X115b, y, B.folds, X54_val=X54, X115_val=X115)
        prm = proxy_all(B, zl, p18m, l54m, model, "A′흉내")
        d, lo, hi, p = B.delta(prm[0.25], base["pred25"])
        log(f"  A′ 흉내 − 기준(덮개 0.25): Δ {d:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f}")
        res.update(p18_mimic=p18m, pred25_mimic=prm[0.25])
    d, lo, hi, p = out[0.25]
    cand_ok = d > 0 and lo > 0 and ok_g
    res.update(p18=p18, l54=l54, pred25=pr[0.25], pred40=pr[0.40], temp=np.nan if t is None else t,
               info=json.dumps(dict(head=hm, guard=gi, guard_ok=ok_g, delta25=out[0.25], delta40=out[0.40])))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.out, **res)
        log(f"  저장 {a.out}")
    log(f"\n판정 입력: V1 대리 BA Δ(덮개 0.25) {d:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f} | R54 {'PASS' if ok_g else 'FAIL'}"
        + (f"(TEMP t={t:.4f})" if t is not None and ok_g else "") + f" | 제안 {'제출 후보' if cand_ok else '내지 않음(카드 닫음)'} [{time.time() - T0:.0f}초]")
    log("== REFIT CAND DONE ==")
    return 0


if __name__ == "__main__":
    sys.exit(main())
