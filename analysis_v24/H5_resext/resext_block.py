# ---- R101 v24-H5: pool v22 family rows for the Residual fit (runs in the commit run too) ----
def _resext_rows(pool_path, train_texts, query_texts, labels, per_class=8000, seed=166):
    import numpy as _np, pyarrow as _pa, pyarrow.parquet as _pq
    fam = [l for l in labels if l.split("-")[0] in ("claude", "gpt", "gemini", "glm")]
    names = set(_pq.ParquetFile(pool_path).schema_arrow.names)
    flags = [c for c in ("flag_near_train_prompt", "flag_train_prompt_regen", "flag_kb_proxy_after_ruling") if c in names]
    meta = _pq.read_table(pool_path, columns=["model", "w", "source_dataset"] + flags).to_pandas()
    model, w = meta.model.to_numpy(dtype=object), meta.w.to_numpy(dtype=float)
    keep = _np.isin(model, fam) & _np.isfinite(w) & (w > 0) & ~meta.source_dataset.fillna("").str.contains("ystsuji").to_numpy()
    stat = {"pool_rows": len(meta), "family_rows": int(_np.isin(model, fam).sum()), "w_ok_no_ystsuji": int(keep.sum())}
    for c in flags:
        bad = meta[c].fillna(False).to_numpy(dtype=bool) & keep
        stat["drop_" + c] = int(bad.sum()); keep &= ~bad
    norm = lambda t: " ".join(str(t).lower().split())
    seen, grams = set(), set()
    for t in list(train_texts) + list(query_texts):
        v = norm(t).split(); seen.add(" ".join(v)); grams.update(hash(" ".join(v[i:i + 8])) for i in range(len(v) - 7))
    key = _np.full(len(meta), -_np.inf)
    key[keep] = _np.log(_np.random.default_rng(seed).random(int(keep.sum()))) / w[keep]   # Efraimidis-Spirakis: P(chosen) grows with w
    text = _pq.read_table(pool_path, columns=["text"]).column(0)
    out_t, out_m, d_exact, d_gram = [], [], 0, 0
    for lab in fam:
        idx = _np.flatnonzero((model == lab) & keep)
        cand = idx[_np.argsort(-key[idx], kind="stable")][: int(per_class * 1.5) + 500]
        got = 0
        for t in text.take(_pa.array(cand)).to_pylist():
            v = norm(t).split()
            if " ".join(v) in seen:
                d_exact += 1; continue
            g = [hash(" ".join(v[i:i + 8])) for i in range(len(v) - 7)]
            if g and sum(x in grams for x in g) >= 0.5 * len(g):
                d_gram += 1; continue
            out_t.append(t); out_m.append(lab); got += 1
            if got == per_class:
                break
        stat["n_" + lab] = got
    stat.update(drop_exact=d_exact, drop_8gram=d_gram, added=len(out_t))
    return out_t, out_m, stat


_RX_POOL = [p for p in (Path("/kaggle/input") / r / "ntl_open_pool.parquet" for r in ("datasets/crtproduction/name-that-llm-open-pool", "name-that-llm-open-pool"))
            if p.is_file() and p.stat().st_size == 250200449]   # Kaggle version 24 (README "Open Pool v22")
assert len(_RX_POOL) == 1, _RX_POOL
_RX_TRAIN = pd.read_csv(os.path.join(DATA, "train.csv"))
_RX_T0 = time.monotonic()
RESEXT_TEXT, RESEXT_MODEL, _RX_STAT = _resext_rows(
    _RX_POOL[0], _RX_TRAIN.text.fillna("").astype(str), pd.read_csv(V1_TEST_CSV, dtype={"id": str}).text.fillna("").astype(str),
    sorted(_RX_TRAIN.model.unique()),
)
print("resext pool rows", _RX_POOL[0], _RX_STAT, f"{time.monotonic() - _RX_T0:.0f}s", flush=True)
del _RX_TRAIN
