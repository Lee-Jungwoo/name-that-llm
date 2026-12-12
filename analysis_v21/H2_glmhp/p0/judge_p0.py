"""v21-H2 P0 judge (thresholds from design 1d98fd7, fixed before results):
on the rows both arms scored (the 900 top-GLM-mass train rows, or the kept prefix after a shrink), a 54-feature LR head
(cell 29 form: StandardScaler + LR C 0.05, features_54 of the public PB-115 spec) with GroupKFold(prompt_id, 5);
GLM binary BA = balanced_accuracy(true in {glm-5.3, glm-5.3-flash}, p_glm53 + p_flash > 0.5).
Delta = iq4 - iq3, prompt-level paired bootstrap 1,000. PASS: Delta >= +0.010 and CI low > 0; REJECT: Delta <= 0; else bundle.
Flash features: the public PB-115 train table for both arms (the same in both).
Use: judge_p0.py --iq3 <glm53_features.csv> --iq4 <glm53_features.csv> | --selftest"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as bas
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PUB = ROOT / "out/v20/H5/pb115_public"
LAB = ["gpt-5.5"]  # placeholder, replaced below
sys.path.insert(0, str(ROOT / "tools/eval"))
import ntl_eval as ne  # noqa: E402  (labels only)
LABELS = ne.LABELS
G53, GF = LABELS.index("glm-5.3"), LABELS.index("glm-5.3-flash")
PASS_D = 0.010


def x54(glm, flash, ids, spec):
    F = pd.concat([flash.loc[ids].add_prefix("flash:"), glm.loc[ids].add_prefix("glm53:")], axis=1)
    for c in spec["diff_features"]:
        F[f"d:{c}"] = F[f"flash:{c}"] - F[f"glm53:{c}"]
    X = F[spec["features_54"]].to_numpy(np.float64); assert np.isfinite(X).all(); return X


def oof(X, y, g):
    P = np.zeros((len(y), len(LABELS)))
    for tr, va in GroupKFold(5).split(X, y, g):
        sc = StandardScaler().fit(X[tr]); m = LogisticRegression(C=0.05, max_iter=1000).fit(sc.transform(X[tr]), y[tr])
        P[np.ix_(va, m.classes_)] = m.predict_proba(sc.transform(X[va]))
    return P


def metrics(y, P, idx=None):
    idx = np.arange(len(y)) if idx is None else idx
    y, P = y[idx], P[idx]; glm = np.isin(y, [G53, GF]); pg = P[:, G53] + P[:, GF]
    y3 = np.where(y == G53, 1, np.where(y == GF, 2, 0)); p3 = np.column_stack([1 - pg, P[:, G53], P[:, GF]])
    pair = (P[glm][:, [G53, GF]].argmax(1) == (y[glm] == GF)).mean() if glm.any() else np.nan
    return dict(bin_ba=float(bas(glm, pg > 0.5)), ba3=float(bas(y3, p3.argmax(1))), pair=float(pair), ba18=float(bas(y, P.argmax(1))))


def judge(g3, g4, n_boot=1000, seed=0):
    spec = json.loads((PUB / "spec.json").read_text())
    flash = pd.read_csv(PUB / "flash_features.csv", dtype={"id": str}).set_index("id")
    order = json.loads((HERE / "rows_900.json").read_text())["ids"]
    ids = [i for i in order if i in set(g3.index) & set(g4.index)]
    tr = pd.read_csv(ROOT / "data/name-that-llm/train.csv", dtype={"id": str}).set_index("id").loc[ids]
    y = np.array([LABELS.index(m) for m in tr.model]); grp = tr.prompt_id.to_numpy()
    P3, P4 = oof(x54(g3, flash, ids, spec), y, grp), oof(x54(g4, flash, ids, spec), y, grp)
    m3, m4 = metrics(y, P3), metrics(y, P4)
    d = m4["bin_ba"] - m3["bin_ba"]
    rng = np.random.default_rng(seed); prom = np.unique(grp); rows = {p: np.flatnonzero(grp == p) for p in prom}
    bs = []
    for _ in range(n_boot):
        idx = np.concatenate([rows[p] for p in rng.choice(prom, len(prom))])
        bs.append(metrics(y, P4, idx)["bin_ba"] - metrics(y, P3, idx)["bin_ba"])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    glm = np.isin(y, [G53, GF]); c3 = (P3[:, G53] + P3[:, GF] > 0.5) == glm; c4 = (P4[:, G53] + P4[:, GF] > 0.5) == glm
    verdict = "PASS(본판으로)" if d >= PASS_D and lo > 0 else ("기각" if d <= 0 else "묶음")
    return dict(n=len(ids), n_glm=int(glm.sum()), n_prompts=len(prom), iq3=m3, iq4=m4, delta=d, ci=[float(lo), float(hi)],
                fixed=int((~c3 & c4).sum()), broken=int((c3 & ~c4).sum()), verdict=verdict)


def show(r, tag):
    print(f"[{tag}] 행 {r['n']} (GLM 참 {r['n_glm']}, 프롬프트 {r['n_prompts']})")
    for k in ("iq3", "iq4"):
        m = r[k]; print(f"  {k}: GLM 이진 BA {m['bin_ba']:.4f} | 3-way BA {m['ba3']:.4f} | GLM 쌍 정답률 {m['pair']:.4f} | 18클래스 BA {m['ba18']:.4f}")
    print(f"판정 입력: GLM 이진 BA Δ(iq4 − iq3) {r['delta']:+.4f} [95% {r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}], 고침 {r['fixed']} · 망침 {r['broken']}, "
          f"행 {r['n']} → {r['verdict']} (문턱 Δ ≥ +{PASS_D:.3f} · 아래 끝 > 0, design 1d98fd7)", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--iq3"); ap.add_argument("--iq4"); ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out"); a = ap.parse_args()
    if a.selftest:
        pub = pd.read_csv(PUB / "glm53_features.csv", dtype={"id": str}).set_index("id")
        ids = json.loads((HERE / "rows_900.json").read_text())["ids"]
        g3 = pub.loc[ids]; rng = np.random.default_rng(1)
        same = judge(g3, g3.copy(), n_boot=200); show(same, "selftest 같은 특징"); assert abs(same["delta"]) < 1e-12
        noisy = g3 + rng.normal(0, 1.0, g3.shape) * g3.std().to_numpy(); noisy["n_tok"] = g3["n_tok"]
        r = judge(g3, noisy, n_boot=200); show(r, "selftest 잡음 특징(나빠져야 함)"); assert r["delta"] < 0
        sub = judge(g3.iloc[:700], g3, n_boot=200); assert sub["n"] == 700
        print("== JUDGE SELFTEST PASS ==")
        return
    rd = lambda p: pd.read_csv(p, dtype={"id": str}).set_index("id")
    r = judge(rd(a.iq3), rd(a.iq4)); show(r, "P0")
    # report only: does our iq3 arm reproduce the public PB-115 GLM-5.3 train features (same quantization, same call)?
    pub = pd.read_csv(PUB / "glm53_features.csv", dtype={"id": str}).set_index("id"); g3 = rd(a.iq3); ids = g3.index
    r["repro_iq3_vs_public"] = {c: float(np.corrcoef(g3[c], pub.loc[ids, c])[0, 1]) for c in ("lp_mean", "ent_mean", "fdg", "n_tok")}
    print("보고만: iq3 팔 vs 공개 glm53 특징 상관", json.dumps(r["repro_iq3_vs_public"]))
    if a.out: Path(a.out).write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
