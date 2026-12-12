"""v21-H30 P0 judge (thresholds from design 179ddba, fixed before results).
Rows: texts whose three arms (a1 A's user turn, a2 reconstructed prompt + A's turn, a3 shuffled prompt + A's turn) were
all scored; < 150 texts -> 미결. Per arm, Flash 24 features only: StandardScaler + LR(C 0.05, class_weight balanced), GLM
binary (glm-5.3 u glm-5.3-flash vs rest), GroupKFold(prompt_id, 5) OOF, BA at 0.5.
D21 = BA2 - BA1, D23 = BA2 - BA3, prompt-level paired bootstrap 1,000 (seed 0).
PASS: D21 >= +0.010 and CI low(D21) > 0 and D23 > 0. REJECT: D21 <= 0 or D23 <= 0. Else bundle.
R43: dp = mean n_prefix(a2) - mean n_prefix(a1); cover = 0.243 * 159.7 / (159.7 + dp) (prompt in both models);
     PASS with cover < 0.20 -> "PASS(짧은 prompt 필요)".
Report only: 3-way BA, GLM pair accuracy, 18-way LR BA, zero-shot lp_mean AUC, 54-feature GLM binary BA with the v21-H2
iq33 GLM-5.3 features (A's call) shared by all arms.
Use: judge_h30.py --kout <kernel out dir with h30/> [--glm53 <H2 iq33 glm53_features.csv>] [--out json] | --selftest"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as bas, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/eval"))
import ntl_eval as ne  # noqa: E402  (labels only)
LABELS = ne.LABELS
G53, GF = LABELS.index("glm-5.3"), LABELS.index("glm-5.3-flash")
FEATS = ['n_tok', 'lp_mean', 'lp_std', 'lp_q05', 'lp_q10', 'lp_q25', 'lp_q50', 'lp_q75', 'lp_q90', 'lp_min', 'ent_mean', 'ent_std',
         'fdg', 'surprise_mean', 'z_mean', 'logrank_mean', 'top1', 'top5', 'top20', 'rank_ge100', 'lp_mean_first', 'lp_mean_second',
         'bpc', 'tok_per_char']
ARMS = ("a1", "a2", "a3")
PASS_D, MIN_TEXTS, COVER_A, R_TEXT, COVER_MIN = 0.010, 150, 0.243, 159.7, 0.20
PUB = ROOT / "out/v20/H5/pb115_public"


def oof(X, y, g, cw="balanced"):
    P = np.zeros((len(y), int(y.max()) + 1))
    for tr, va in GroupKFold(5).split(X, y, g):
        sc = StandardScaler().fit(X[tr]); m = LogisticRegression(C=0.05, max_iter=2000, class_weight=cw).fit(sc.transform(X[tr]), y[tr])
        P[np.ix_(va, m.classes_)] = m.predict_proba(sc.transform(X[va]))
    return P


def binary_pred(X, glm, grp):
    return oof(X, glm.astype(int), grp)[:, 1] > 0.5


def judge(F, y, grp, n_prefix=None, glm53=None, n_boot=1000, seed=0):
    """F: {arm: DataFrame indexed by text id (FEATS)}, y: 18-way labels (same order as F[arm].index), grp: prompt ids."""
    ids = F["a1"].index
    n = len(ids)
    if n < MIN_TEXTS:
        return dict(n=n, verdict=f"미결(완전한 세 팔 {n} < {MIN_TEXTS}글)")
    glm = np.isin(y, [G53, GF])
    pred = {a: binary_pred(F[a].loc[ids, FEATS].to_numpy(np.float64), glm, grp) for a in ARMS}
    ba = {a: float(bas(glm, pred[a])) for a in ARMS}
    d21, d23 = ba["a2"] - ba["a1"], ba["a2"] - ba["a3"]
    rng = np.random.default_rng(seed); prom = np.unique(grp); rows = {p: np.flatnonzero(grp == p) for p in prom}
    b21, b23 = [], []
    for _ in range(n_boot):
        idx = np.concatenate([rows[p] for p in rng.choice(prom, len(prom))])
        bb = {a: bas(glm[idx], pred[a][idx]) for a in ARMS}
        b21.append(bb["a2"] - bb["a1"]); b23.append(bb["a2"] - bb["a3"])
    ci21, ci23 = np.percentile(b21, [2.5, 97.5]), np.percentile(b23, [2.5, 97.5])
    c1, c2 = pred["a1"] == glm, pred["a2"] == glm
    r = dict(n=n, n_glm=int(glm.sum()), n_flash=int((y == GF).sum()), n_prompts=len(prom), ba_bin=ba, d21=d21, d23=d23,
             ci21=[float(x) for x in ci21], ci23=[float(x) for x in ci23], fixed=int((~c1 & c2).sum()), broken=int((c1 & ~c2).sum()))
    # report only
    y3 = np.where(y == G53, 1, np.where(y == GF, 2, 0)); rep = {}
    for a in ARMS:
        X = F[a].loc[ids, FEATS].to_numpy(np.float64)
        P3 = oof(X, y3, grp)
        pair = float((P3[glm][:, 1:].argmax(1) == (y[glm] == GF)).mean())
        y18 = np.unique(y, return_inverse=True)[1]; P18 = oof(X, y18, grp, cw=None)
        rep[a] = dict(ba3=float(bas(y3, P3.argmax(1))), pair=pair, ba18=float(bas(y18, P18.argmax(1))),
                      auc_lp_glm=float(roc_auc_score(glm, F[a].loc[ids, "lp_mean"])), auc_lp_flash=float(roc_auc_score(y == GF, F[a].loc[ids, "lp_mean"])))
    r["report"] = rep
    if glm53 is not None:
        spec = json.loads((PUB / "spec.json").read_text())
        keep = np.isin(ids, glm53.index); k_ids = ids[keep]; r["x54_n"] = int(keep.sum())
        if keep.sum() >= MIN_TEXTS:
            b54 = {}
            for a in ARMS:
                X = pd.concat([F[a].loc[k_ids].add_prefix("flash:"), glm53.loc[k_ids].add_prefix("glm53:")], axis=1)
                for c in spec["diff_features"]:
                    X[f"d:{c}"] = X[f"flash:{c}"] - X[f"glm53:{c}"]
                b54[a] = float(bas(glm[keep], binary_pred(X[spec["features_54"]].to_numpy(np.float64), glm[keep], grp[keep])))
            r["x54_ba_bin"] = b54
    if n_prefix is not None:
        dp = float(n_prefix["a2"] - n_prefix["a1"])
        cover = COVER_A * R_TEXT / (R_TEXT + dp)
        rf, rg = 0.01172, 0.019489   # V46 cell 28 V1_COST rows
        cover_f = COVER_A * (rf + rg) * R_TEXT / (rf * (R_TEXT + dp) + rg * R_TEXT)
        r["r43"] = dict(n_prefix=n_prefix, dp=dp, cover_both=cover, cover_flash_only=cover_f)
    ok = d21 >= PASS_D and ci21[0] > 0 and d23 > 0
    if ok:
        v = "PASS" if r.get("r43", {}).get("cover_both", 1) >= COVER_MIN else "PASS(짧은 prompt 필요: R43 덮개 < 0.20)"
    elif d21 <= 0 or d23 <= 0:
        v = "기각"
    else:
        v = "묶음"
    r["verdict"] = v
    return r


def show(r, tag):
    if "ba_bin" not in r:
        print(f"[{tag}] 판정 입력: {r['verdict']}", flush=True); return
    print(f"[{tag}] 글 {r['n']} (GLM 참 {r['n_glm']}, flash {r['n_flash']}, prompt {r['n_prompts']})")
    for a in ARMS:
        m = r["report"][a]
        print(f"  {a}: GLM 이진 BA {r['ba_bin'][a]:.4f} | 3-way BA {m['ba3']:.4f} | GLM 쌍 정답률 {m['pair']:.4f} | 18-way LR BA {m['ba18']:.4f}"
              f" | lp_mean AUC GLM {m['auc_lp_glm']:.4f} · flash {m['auc_lp_flash']:.4f}"
              + (f" | 54특징 GLM 이진 BA {r['x54_ba_bin'][a]:.4f}" if "x54_ba_bin" in r else ""))
    if "r43" in r:
        q = r["r43"]; print(f"  R43: n_prefix {json.dumps({k: round(v, 1) for k, v in q['n_prefix'].items()})}, Δp {q['dp']:.1f}행 → "
                            f"덮개(두 모델) {q['cover_both']:.3f} · (Flash만) {q['cover_flash_only']:.3f} (A 0.243)")
    print(f"판정 입력: GLM 이진 BA Δ21(되찾은 − A) {r['d21']:+.4f} [95% {r['ci21'][0]:+.4f}, {r['ci21'][1]:+.4f}], "
          f"Δ23(되찾은 − 섞은) {r['d23']:+.4f} [95% {r['ci23'][0]:+.4f}, {r['ci23'][1]:+.4f}], 고침 {r['fixed']} · 망침 {r['broken']}, "
          f"글 {r['n']} → {r['verdict']} (문턱 Δ21 ≥ +{PASS_D:.3f} ∧ 아래 끝 > 0 ∧ Δ23 > 0, design 179ddba)", flush=True)


def load(kout):
    f = pd.read_csv(Path(kout) / "h30/flash_features.csv", dtype={"id": str})
    f["tid"], f["arm"] = f.id.str.split("|").str[0], f.id.str.split("|").str[1]
    z = np.load(Path(kout) / "h30/flash_scores.npz", allow_pickle=True)
    npf = pd.Series(z["n_prefix"], index=z["ids"].astype(str))
    full = [t for t, c in f.groupby("tid", sort=False).arm.apply(set).items() if c == set(ARMS)]
    F = {a: f[f.arm == a].set_index("tid").loc[full] for a in ARMS}
    n_prefix = {a: float(npf.loc[[f"{t}|{a}" for t in full]].mean()) for a in ARMS}
    return F, full, n_prefix


def labels(ids):
    tr = pd.read_csv(ROOT / "data/name-that-llm/train.csv", dtype={"id": str}).set_index("id").loc[list(ids)]
    return np.array([LABELS.index(m) for m in tr.model]), tr.prompt_id.to_numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--kout"); ap.add_argument("--glm53"); ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
    g53 = pd.read_csv(a.glm53 or ROOT / "out/v21/H2/p0/kernel_out_iq33/h2/glm53_features.csv", dtype={"id": str}).set_index("id")
    if a.selftest:   # stand-in features: the H2 iq33 GLM-5.3 features of the first 300 rows
        ids = pd.Index(json.loads((ROOT / "analysis_v21/H2_glmhp/p0/rows_900.json").read_text())["ids"][:300])
        y, grp = labels(ids); base = g53.reindex(ids).dropna(); keep = ids.isin(base.index); ids, y, grp = ids[keep], y[keep], grp[keep]
        base = base.loc[ids]; rng = np.random.default_rng(1); glm = np.isin(y, [G53, GF])
        same = judge({x: base.copy() for x in ARMS}, y, grp, n_boot=200); show(same, "selftest 같은 특징")
        assert abs(same["d21"]) < 1e-12 and same["verdict"] == "기각"
        sig = base.copy(); sig.loc[glm, "lp_mean"] += 0.8 * base["lp_mean"].std()
        good = judge({"a1": base, "a2": sig, "a3": base}, y, grp, n_prefix={"a1": 30, "a2": 75, "a3": 75}, n_boot=200)
        show(good, "selftest ②에만 GLM 신호(올라야 함)"); assert good["d21"] > 0 and good["verdict"].startswith("PASS") and "필요" in good["verdict"]
        noisy = base + rng.normal(0, 1.0, base.shape) * base.std().to_numpy()
        bad = judge({"a1": base, "a2": noisy, "a3": base}, y, grp, n_boot=200); show(bad, "selftest ② 잡음(내려가야 함)")
        assert bad["d21"] < 0 and bad["verdict"] == "기각"
        few = judge({x: base.iloc[:120] for x in ARMS}, y[:120], grp[:120]); show(few, "selftest 120글"); assert few["verdict"].startswith("미결")
        print("== JUDGE H30 SELFTEST PASS ==")
        return
    F, full, n_prefix = load(a.kout)
    y, grp = labels(full)
    r = judge(F, y, grp, n_prefix=n_prefix, glm53=g53); show(r, "P0")
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
