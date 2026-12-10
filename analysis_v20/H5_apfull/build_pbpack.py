"""v20-H5: build the dataset blkbeansoymilk/ntl-v20h5-pbpack from the two (가) kernel outputs. CPU, about a minute.

Files (names and forms of lumibee/ntl-prefixb-full-115, what A' cell 29 reads from PB115_DIR):
  flash_features.csv, glm53_features.csv  byte copies of the kernels' {tag}_features.csv (id + 24 features, train order)
  paired_token_features.parquet           v1_token_features.extract_paired_score_features(flash_scores.npz, glm53_scores.npz)
                                          (byte copy of the module A' cell 30 writes, the same call the stage makes on the test),
                                          rows in train order, index 'id', 61 columns, float64
  spec.json                               the public spec.json, byte for byte
  ll_model.json                           only with --ll-model: the 54-feature head refit (refit_heads.py export)
Checks: 2,699 rows, train order, columns = public, finite; paired columns = public columns; spec bytes equal.
Report: |pack - public| medians of lp_mean and fdg (as v19-H7 ll_compare), per model.
  .venv/bin/python -I analysis_v20/H5_apfull/build_pbpack.py --glm out/v20/H5/kernel_out_trpack_g/h5 --flash out/v20/H5/kernel_out_trpack_f/h5 \
      --out out/v20/H5/pbpack_ds [--ll-model out/v20/H5/pbpack_ds/ll_model.json --upload]
"""
import argparse, hashlib, json, shutil, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import v1_token_features as vtf  # noqa: E402  (A 셀 30 바이트 사본)

PUB = ROOT / "out/v20/H5/pb115_public"
SLUG = "blkbeansoymilk/ntl-v20h5-pbpack"
VTF_SHA16 = "6c82f4e6cf4b8b1e"
results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)


def sha16(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glm", required=True)
    ap.add_argument("--flash", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ll-model", default="")
    ap.add_argument("--upload", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(ROOT / "data/name-that-llm/train.csv", dtype={"id": str})
    ids = tr.id.tolist()
    check("v1_token_features.py = A cell 30 bytes", sha16(HERE / "v1_token_features.py") == VTF_SHA16)
    src = {"glm53": Path(a.glm), "flash": Path(a.flash)}
    for t, d in src.items():
        f = pd.read_csv(d / f"{t}_features.csv", dtype={"id": str})
        p = pd.read_csv(PUB / f"{t}_features.csv", dtype={"id": str})
        check(f"{t}: 2,699 rows, train order, public columns, finite", len(f) == 2699 and f.id.tolist() == ids
              and f.columns.tolist() == p.columns.tolist() and np.isfinite(f.drop(columns="id").to_numpy(np.float64)).all())
        z = np.load(d / f"{t}_scores.npz", allow_pickle=True)
        check(f"{t}: scores npz ids = train order, finite, n_tok matches features",
              z["ids"].astype(str).tolist() == ids and np.isfinite(z["scores"]).all() and (np.diff(z["offsets"]) == f.n_tok.to_numpy()).all())
        shutil.copyfile(d / f"{t}_features.csv", out / f"{t}_features.csv")
        p = p.set_index("id")
        f = f.set_index("id")
        print(f"  {t} vs public: " + ", ".join(f"|Δ{c}| median {np.median(np.abs(f[c] - p[c])):.3e} (public sd {p[c].std():.3f})"
                                           for c in ("lp_mean", "fdg", "ent_mean")) + f", n_tok equal {(f.n_tok == p.n_tok).mean():.4f}", flush=True)
    pdf = vtf.extract_paired_score_features(src["flash"] / "flash_scores.npz", src["glm53"] / "glm53_scores.npz").loc[ids]
    pp = pd.read_parquet(PUB / "paired_token_features.parquet")
    pdf.index.name = pp.index.name
    check("paired: 61 public columns in public order, finite, train order", pdf.columns.tolist() == pp.columns.tolist()
          and np.isfinite(pdf.to_numpy(np.float64)).all() and pdf.index.tolist() == ids, f"{pdf.shape}")
    pdf.astype(np.float64).to_parquet(out / "paired_token_features.parquet")
    pp = pp.loc[ids]
    print("  paired vs public (384-token public, 160-token ours): median |Δ| " + ", ".join(
        f"{c} {np.median(np.abs(pdf[c] - pp[c])):.3e}" for c in ("p:dlp_mean", "p:dz_mean", "flash:lp_head32")), flush=True)
    shutil.copyfile(PUB / "spec.json", out / "spec.json")
    check("spec.json bytes = public", sha16(out / "spec.json") == sha16(PUB / "spec.json"))
    files = ["flash_features.csv", "glm53_features.csv", "paired_token_features.parquet", "spec.json"]
    if a.ll_model:
        m = json.loads(Path(a.ll_model).read_text())
        check("ll_model.json format, 54 features, 18 classes", m["format"] == "ntl-v1-ll-model-1" and len(m["coef"]) == 18 and len(m["mean"]) == 54)
        if Path(a.ll_model).resolve() != (out / "ll_model.json").resolve():
            shutil.copyfile(a.ll_model, out / "ll_model.json")
        files.append("ll_model.json")
    meta = {"title": "ntl-v20h5-pbpack", "id": SLUG, "licenses": [{"name": "CC0-1.0"}],
            "description": "v20-H5: GLM-5.3 / GLM-5.3-Flash likelihood features of the 2,699 train texts computed with ntl-segrun --pack "
                           "(same call as the test), in the file layout of lumibee/ntl-prefixb-full-115 (spec.json copied), plus a refit 54-feature head."}
    (out / "dataset-metadata.json").write_text(json.dumps(meta, indent=1) + "\n")
    print("files", {f: sha16(out / f) for f in files}, flush=True)
    ok = all(results)
    if ok and a.upload:
        r = subprocess.run([str(ROOT / ".venv/bin/kaggle"), "datasets", "create", "-p", str(out)], capture_output=True, text=True)
        print(r.stdout[-800:], r.stderr[-800:], flush=True)
        check("upload (private by default)", r.returncode == 0)
        ok = all(results)
    print(f"== BUILD PBPACK {'PASS' if ok else 'FAIL'} ({sum(results)}/{len(results)}) ==", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
