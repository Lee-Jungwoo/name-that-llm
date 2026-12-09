"""v20-T 7.2: the K2 new-pool stage rows (N = 5,000 new + 3,000 replay), server CPU, fixed seed.

new rows    = Open Pool Kaggle version 22 ids that are not in our Kaggle version 20 copy (245,586 rows).
              ~1,000 from the perfect panels (prvsiyan extended, up to 56 per label), then GPT/Claude labels water-filled
              to 5,000 in all, at most 600 per label.
replay rows = Kaggle version 20 rows, 167 per label (3,000 in all), so the 18-label prior does not drift.
filters     = not flag_kb_proxy_after_ruling, not flag_near_train_prompt, max_sim_train_prompt <= 0.35, max_cos_train <= 0.35,
              text not equal (normalised) to an official train passage, no duplicate texts;
              kimi-k3 only reasoning-on rows (gen_reasoning == "high", or the source adisak/kimi-k3-reasoning-passages).
Sampling inside a label is weighted by the pool's match_weight (length/typography matching), seed 0.

Usage: .venv/bin/python analysis_v20/T_train_path/rows_v20t.py <out_dir>
Writes rows_v20t.parquet (order, id, text, model, part, source_dataset, source_license) and rows_v20t_summary.json.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
P22 = ROOT / "out/v20/T/pool22/ntl_open_pool.parquet"
P20 = ROOT / "out/v20/T/pool20/ntl_open_pool.parquet"
N_NEW, N_REPLAY, CAP, PANEL_PER_LABEL = 5000, 3000, 600, 56
PANEL_SRC = "prvsiyan/prvsiyans-extended-name-that-llm-dataset"
KIMI_SRC = "adisak/kimi-k3-reasoning-passages"
GPT_CLAUDE = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
              "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"]
COLS = ["id", "text", "model", "source_dataset", "source_license", "match_weight", "gen_reasoning",
        "flag_kb_proxy_after_ruling", "flag_near_train_prompt", "max_sim_train_prompt", "max_cos_train"]


def norm(t):
    return re.sub(r"\s+", " ", str(t)).strip().lower()


def clean(df, train_norm):
    m = (~df.flag_kb_proxy_after_ruling.fillna(False).astype(bool) & ~df.flag_near_train_prompt.fillna(False).astype(bool)
         & (df.max_sim_train_prompt.fillna(0) <= 0.35) & (df.max_cos_train.fillna(0) <= 0.35))
    kimi = df.model == "kimi-k3"
    m &= ~kimi | (df.gen_reasoning == "high") | (df.source_dataset == KIMI_SRC)
    df = df[m].copy()
    df["_n"] = df.text.map(norm)
    df = df[~df._n.isin(train_norm)].drop_duplicates("_n")
    return df


def wsample(df, n, rng):
    """n rows without replacement, probability proportional to match_weight."""
    if n >= len(df):
        return df
    w = df.match_weight.clip(lower=1e-3).to_numpy(float)
    idx = rng.choice(len(df), size=n, replace=False, p=w / w.sum())
    return df.iloc[np.sort(idx)]


def main(out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    train_norm = set(pd.read_csv(ROOT / "data/name-that-llm/train.csv", usecols=["text"]).text.map(norm))
    p22 = pd.read_parquet(P22, columns=COLS)
    ids20 = set(pd.read_parquet(P20, columns=["id"]).id)
    assert len(p22) == 348023 and len(ids20) == 245586, (len(p22), len(ids20))
    new_all = clean(p22[~p22.id.isin(ids20)], train_norm)
    old_all = clean(p22[p22.id.isin(ids20)], train_norm)
    summ = dict(p22_rows=len(p22), v20_rows=len(ids20), new_after_filter=len(new_all), old_after_filter=len(old_all))

    # new: panels first, then GPT/Claude water-filled to N_NEW (<= CAP per label)
    labels = sorted(p22.model.unique())
    picked = []
    panel = new_all[new_all.source_dataset == PANEL_SRC]
    for lab in labels:
        picked.append(wsample(panel[panel.model == lab], PANEL_PER_LABEL, rng))
    sel = pd.concat(picked)
    count = sel.model.value_counts().to_dict()
    rest = new_all[~new_all.id.isin(set(sel.id)) & new_all.model.isin(GPT_CLAUDE)]
    avail = rest.model.value_counts().to_dict()
    need = N_NEW - len(sel)
    quota = {lab: 0 for lab in GPT_CLAUDE}
    while need > 0:                                         # water-filling one row at a time over the open labels
        open_ = [l for l in GPT_CLAUDE if quota[l] < avail.get(l, 0) and count.get(l, 0) + quota[l] < CAP]
        if not open_:
            break
        l = min(open_, key=lambda x: (count.get(x, 0) + quota[x], x))
        quota[l] += 1
        need -= 1
    more = [wsample(rest[rest.model == l], q, rng) for l, q in quota.items() if q]
    new = pd.concat([sel, *more]).assign(part="new")
    # replay: version-20 rows, balanced over the 18 labels
    per = [N_REPLAY // len(labels) + (1 if i < N_REPLAY % len(labels) else 0) for i in range(len(labels))]
    rep = pd.concat([wsample(old_all[old_all.model == lab], k, rng) for lab, k in zip(labels, per)]).assign(part="replay")
    rows = pd.concat([new, rep])
    rows = rows.iloc[rng.permutation(len(rows))].reset_index(drop=True)
    rows.insert(0, "order", np.arange(len(rows)))
    rows = rows[["order", "id", "text", "model", "part", "source_dataset", "source_license"]]
    assert rows.id.is_unique and set(rows.model) == set(labels)
    dst = out_dir / "rows_v20t.parquet"
    rows.to_parquet(dst, index=False)
    summ.update(rows=len(rows), new=int((rows.part == "new").sum()), replay=int((rows.part == "replay").sum()),
                by_label_new=rows[rows.part == "new"].model.value_counts().sort_index().to_dict(),
                by_label_all=rows.model.value_counts().sort_index().to_dict(),
                by_source=rows.source_dataset.value_counts().to_dict(),
                licenses=rows.source_license.value_counts().to_dict(),
                mean_chars=float(rows.text.str.len().mean()),
                ids_md5=hashlib.md5("\n".join(rows.id.astype(str)).encode()).hexdigest(),
                file_md5=hashlib.md5(dst.read_bytes()).hexdigest())
    (out_dir / "rows_v20t_summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False))
    print(json.dumps(summ, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "out/v20/T/data")
