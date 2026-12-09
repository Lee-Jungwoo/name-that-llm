"""v20-H1 K2b: the new-pool row list grown from 8,000 to 20,000 (server CPU, fixed seed).

rows 0..7,999      = analysis_v20/T_train_path rows_v20t.parquet byte for byte in values and order (K2's list; asserted by md5)
rows 8,000..19,999 = 12,000 more rows chosen with rows_v20t.py's own filter (its clean() is imported, not copied) and its
                     selection rule scaled x2.5:
                     new 7,500: panels (prvsiyan extended) up to 140 per label in all, then GPT/Claude labels water-filled,
                                at most 1,500 new rows per label in all;
                     replay 4,500: Kaggle version 20 rows, 250 per label.
                     Totals: 12,500 new + 7,500 replay (62.5 : 37.5, as K2). match_weight-weighted sampling, seed 20000.

Usage: .venv/bin/python analysis_v20/H1_k2mount/rows_k2b.py <out_dir>
Writes rows_k2b.parquet (same columns as rows_v20t.parquet) and rows_k2b_summary.json.
"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
K2_ROWS = ROOT / "out/v20/T/data/rows_v20t.parquet"
K2_FILE_MD5, K2_IDS_MD5 = "51b4b2fa6e8e8499710553c4fd0713b7", "0dd32bbc08ad3677a4b9ede2b87c5861"
SCALE = 2.5
N_TOTAL, N_NEW_TOTAL, N_REPLAY_TOTAL = 20000, 12500, 7500
SEED = 20000


def load_rows_v20t():
    spec = importlib.util.spec_from_file_location("rows_v20t", ROOT / "analysis_v20/T_train_path/rows_v20t.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def md5(b):
    return hashlib.md5(b).hexdigest()


def main(out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rv = load_rows_v20t()
    assert md5(K2_ROWS.read_bytes()) == K2_FILE_MD5, "K2 row file changed"
    k2 = pd.read_parquet(K2_ROWS).sort_values("order").reset_index(drop=True)
    assert md5("\n".join(k2.id.astype(str)).encode()) == K2_IDS_MD5 and len(k2) == 8000
    assert (k2.order.to_numpy() == np.arange(8000)).all()

    panel_cap = int(round(rv.PANEL_PER_LABEL * SCALE))                 # 140
    cap = int(round(rv.CAP * SCALE))                                   # 1,500
    extra_new = N_NEW_TOTAL - int((k2.part == "new").sum())            # 7,500
    extra_rep = N_REPLAY_TOTAL - int((k2.part == "replay").sum())      # 4,500
    rng = np.random.default_rng(SEED)

    train_norm = set(pd.read_csv(ROOT / "data/name-that-llm/train.csv", usecols=["text"]).text.map(rv.norm))
    p22 = pd.read_parquet(rv.P22, columns=rv.COLS)
    ids20 = set(pd.read_parquet(rv.P20, columns=["id"]).id)
    assert len(p22) == 348023 and len(ids20) == 245586, (len(p22), len(ids20))
    new_all = rv.clean(p22[~p22.id.isin(ids20)], train_norm)
    old_all = rv.clean(p22[p22.id.isin(ids20)], train_norm)
    used = set(k2.id)
    assert used <= set(new_all.id) | set(old_all.id), "a K2 row no longer passes the filter"
    new_left, old_left = new_all[~new_all.id.isin(used)], old_all[~old_all.id.isin(used)]
    labels = sorted(p22.model.unique())

    k2new = k2[k2.part == "new"]
    count = k2new.model.value_counts().to_dict()                                   # new rows per label so far
    panel_now = k2new[k2new.source_dataset == rv.PANEL_SRC].model.value_counts().to_dict()
    picked = []
    panel = new_left[new_left.source_dataset == rv.PANEL_SRC]
    for lab in labels:
        k = max(0, panel_cap - panel_now.get(lab, 0))
        if k:
            picked.append(rv.wsample(panel[panel.model == lab], k, rng))
    sel = pd.concat(picked)
    for lab, c in sel.model.value_counts().items():
        count[lab] = count.get(lab, 0) + int(c)
    rest = new_left[~new_left.id.isin(set(sel.id)) & new_left.model.isin(rv.GPT_CLAUDE)]
    avail = rest.model.value_counts().to_dict()
    need = extra_new - len(sel)
    quota = {lab: 0 for lab in rv.GPT_CLAUDE}
    while need > 0:                                         # same water-filling as rows_v20t.py, over the cumulative counts
        open_ = [l for l in rv.GPT_CLAUDE if quota[l] < avail.get(l, 0) and count.get(l, 0) + quota[l] < cap]
        if not open_:
            break
        l = min(open_, key=lambda x: (count.get(x, 0) + quota[x], x))
        quota[l] += 1
        need -= 1
    assert need == 0, f"new rows short by {need}"
    more = [rv.wsample(rest[rest.model == l], q, rng) for l, q in quota.items() if q]
    new = pd.concat([sel, *more]).assign(part="new")
    per = [extra_rep // len(labels) + (1 if i < extra_rep % len(labels) else 0) for i in range(len(labels))]
    rep = pd.concat([rv.wsample(old_left[old_left.model == lab], k, rng) for lab, k in zip(labels, per)]).assign(part="replay")
    assert len(rep) == extra_rep, len(rep)
    extra = pd.concat([new, rep])
    extra = extra.iloc[rng.permutation(len(extra))].reset_index(drop=True)
    extra.insert(0, "order", np.arange(8000, 8000 + len(extra)))
    cols = ["order", "id", "text", "model", "part", "source_dataset", "source_license"]
    rows = pd.concat([k2[cols], extra[cols]], ignore_index=True)
    assert len(rows) == N_TOTAL and rows.id.is_unique and (rows.order.to_numpy() == np.arange(N_TOTAL)).all()
    assert rows.iloc[:8000].equals(k2[cols]), "first 8,000 rows differ from K2"
    dst = out_dir / "rows_k2b.parquet"
    rows.to_parquet(dst, index=False)
    back = pd.read_parquet(dst)
    assert back.iloc[:8000].reset_index(drop=True).equals(k2[cols])
    ext = rows.iloc[8000:]
    summ = dict(new_after_filter=len(new_all), old_after_filter=len(old_all), rows=len(rows),
                new=int((rows.part == "new").sum()), replay=int((rows.part == "replay").sum()),
                extra_rows=len(ext), extra_new=int((ext.part == "new").sum()), extra_replay=int((ext.part == "replay").sum()),
                panel_cap_per_label=panel_cap, new_cap_per_label=cap, seed=SEED,
                by_label_new_all=rows[rows.part == "new"].model.value_counts().sort_index().to_dict(),
                by_label_extra=ext.model.value_counts().sort_index().to_dict(),
                by_label_all=rows.model.value_counts().sort_index().to_dict(),
                by_source_extra=ext.source_dataset.value_counts().to_dict(),
                licenses_all=rows.source_license.value_counts().to_dict(),
                mean_chars_all=float(rows.text.str.len().mean()), mean_chars_extra=float(ext.text.str.len().mean()),
                first8000_equals_k2=True, k2_file_md5=K2_FILE_MD5, k2_ids_md5=K2_IDS_MD5,
                ids_md5=md5("\n".join(rows.id.astype(str)).encode()),
                extra_ids_md5=md5("\n".join(ext.id.astype(str)).encode()),
                file_md5=md5(dst.read_bytes()))
    (out_dir / "rows_k2b_summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False))
    print(json.dumps(summ, indent=1, ensure_ascii=False))
    print("== K2B ROWS DONE ==", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "out/v20/H1/rows")
