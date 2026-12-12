"""v21-H11: private dataset blkbeansoymilk/ntl-v21-h11-trpre-ds from K1 output (manifest + prm npz only, no Ztr).
Run after K1 COMPLETE (and K2 PASS). Downloads only the 3 small files (~0.1 GB), checks sha256 against the manifest,
writes dataset-metadata.json. Creating the dataset (`kaggle datasets create -p out/v21/H11/ds`) is left to S1 / the push step.

    .venv/bin/python -I analysis_v21/H11_s10pre/make_ds.py [--from-dir out/v21/H11/kernel_out_k1]
"""
import argparse, hashlib, json, shutil, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SLUG, K1 = "blkbeansoymilk/ntl-v21-h11-trpre-ds", "blkbeansoymilk/ntl-v21-h11-trpre3"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--from-dir", default=""); a = ap.parse_args()
    out = ROOT / "out/v21/H11/ds"; out.mkdir(parents=True, exist_ok=True)
    if a.from_dir:
        src = Path(a.from_dir) / "trpre"
    else:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi(); api.authenticate(); src = ROOT / "out/v21/H11/k1_small"; src.mkdir(parents=True, exist_ok=True)
        for pat in ("trpre_manifest.json", "prm_q14v5.npz", "prm_q8v5.npz"):
            api.kernels_output(K1, str(src), file_pattern=pat, force=True, quiet=True); time.sleep(2.5)
        hits = list(src.rglob("trpre_manifest.json")); assert hits, "manifest not downloaded"; src = hits[0].parent
    man = json.loads((src / "trpre_manifest.json").read_text())
    assert sorted(man["readers"]) == ["q14v5", "q8v5"], man["readers"].keys()
    shutil.copy2(src / "trpre_manifest.json", out / "trpre_manifest.json")
    for n, e in man["readers"].items():
        shutil.copy2(src / e["prm"], out / e["prm"])
        assert sha(out / e["prm"]) == e["prm_sha256"], f"{n}: prm sha differs"
        print(n, e["prm"], e["prm_sha256"][:12], "train_featurize_s", e.get("train_featurize_s"), "fit_s", e.get("fit_s"))
    (out / "dataset-metadata.json").write_text(json.dumps({"title": SLUG.split("/")[1], "id": SLUG, "licenses": [{"name": "CC0-1.0"}],
                                                           "isPrivate": True}, indent=1) + "\n")
    print("ds ready:", sorted(p.name for p in out.iterdir()), sum(p.stat().st_size for p in out.iterdir()) / 1e6, "MB")


if __name__ == "__main__":
    sys.exit(main())
