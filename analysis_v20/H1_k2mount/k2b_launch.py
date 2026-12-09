"""v20-H1 (ours): run v20-T's t27b.py (byte for byte, imported) on the K2b rows.

Picks rows_k2b.parquet from the attached blkbeansoymilk/ntl-v20t-data (version with that file), keeps
min_order <= order < max_order, writes them as <work>/k2b_data/rows_v20t.parquet and points t27b.find_data there.
Everything else (loading, training, checkpoints, curve, fold-0 evaluation, export) is t27b's own code path.

    python k2b_launch.py --k2b-min-order 8000 [--k2b-max-order 20000] [--k2b-md5 <md5>] -- train --config t_config.json
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd


def md5_file(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pick_rows(input_root, out_dir, min_order, max_order, expect_md5=None):
    hits = sorted(Path(input_root).glob("**/rows_k2b.parquet"))
    assert hits, "rows_k2b.parquet is not attached (blkbeansoymilk/ntl-v20t-data, version with rows_k2b)"
    src = hits[0]
    got = md5_file(src)
    if expect_md5:
        assert got == expect_md5, f"rows_k2b.parquet md5 {got} != {expect_md5}"
    df = pd.read_parquet(src)
    df = df[(df.order >= min_order) & (df.order < max_order)].sort_values("order").reset_index(drop=True)
    assert len(df) > 0 and df.id.is_unique
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "rows_v20t.parquet", index=False)
    info = dict(src=str(src), src_md5=got, min_order=min_order, max_order=max_order, rows=len(df),
                ids_md5=hashlib.md5("\n".join(df.id.astype(str)).encode()).hexdigest(),
                by_part=df.part.value_counts().to_dict())
    print("K2B ROWS " + json.dumps(info), flush=True)
    return out_dir, info


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" in argv:
        i = argv.index("--")
        own, rest = argv[:i], argv[i + 1:]
    else:
        own, rest = argv, []
    ap = argparse.ArgumentParser()
    ap.add_argument("--k2b-min-order", type=int, default=8000)
    ap.add_argument("--k2b-max-order", type=int, default=10 ** 9)
    ap.add_argument("--k2b-md5", default=None)
    ap.add_argument("--input-root", default="/kaggle/input")
    ap.add_argument("--work", default="/kaggle/working")
    a = ap.parse_args(own)
    data_dir, info = pick_rows(a.input_root, Path(a.work) / "k2b_data", a.k2b_min_order, a.k2b_max_order, a.k2b_md5)
    import t27b                                         # v20-T's file, unchanged
    t27b.find_data = lambda input_root: data_dir         # the only change: which rows_v20t.parquet the pool stage reads
    t27b.REC["k2b_rows"] = info
    if "--input-root" not in rest:
        rest += ["--input-root", a.input_root]
    if "--work" not in rest:
        rest += ["--work", a.work]
    return t27b.main(rest)


if __name__ == "__main__":
    sys.exit(main())
