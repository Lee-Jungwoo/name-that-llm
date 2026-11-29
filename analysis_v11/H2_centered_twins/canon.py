"""실험 11-H2 준비 (CPU, 가벼움): 풀 표본의 prompt_canon 복원, 점검, k 고르기, 중심화 행렬 만들기.

1. 노트북(v5) 데이터 셀에 prompt_canon 열만 더해 실행하고 sample_pool(5000)(seed 0)으로 다시 뽑은 표본이
   out/pool/cache_n5000/과 같은지: 행 수, y_pool 전부, 무작위 300행의 문체 피처(S_pool.npy와 비트 단위)
2. train 2,699개 전체에 topic_clusters(거리 0.9): 묶음 수, 순도(행 가중 최빈 프롬프트 비율)
3. 풀 묶음(prompt_canon, 표본 안): 크기 >= 6이고 서로 다른 라벨 >= 6인 묶음의 행만 남김
4. k 포착률(설계 3.2절): fold 0 train 묶음 120개의 TF-IDF 평균에서 상위 k개가 제곱 노름에서 차지하는 비율.
   중앙값 >= 0.80인 가장 작은 k (없으면 4000). 예상 fit 최대 메모리(1.5GB + 28B x nnz) > 7.0GB면 7.0GB 안의 가장 큰 k
5. 고른 k로 중심화 TF-IDF 행렬: 풀(남은 묶음, 묶음 순서), train(prompt_id 묶음 = 정답), train(군집 묶음)
6. 점검: 작은 부분에서 k = 무한대 결과 = 밀집 x − 평균, 고른 k 결과 = 밀집으로 자른 평균을 뺀 값

산출물: out/v11/H2/ (pool_cent_*.npy, pool_rows.npy, pool_gid.npy, train_cent_oracle.npz, train_cent_cluster.npz,
        clusters.npy, pool_canon.npy, canon_meta.json)
사용: .venv/bin/python -I -W ignore analysis_v11/H2_centered_twins/canon.py > analysis_v11/H2_centered_twins/logs/canon.log
"""
import gc, json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "analysis_pool"))
import numpy as np
import pandas as pd
import scipy.sparse as sparse

from pool_oof import PeakMemory, load_cache, nb_cell, require_memory, run_notebook  # noqa: E402
from h2common import (CAPTURE_MIN, K_GRID, MEM_CAP_GB, MIN_GROUP, OUT, added_curve, capture, center_matrix,  # noqa: E402
                    groups_of, purity, topic_clusters, top_k)

T0 = time.time()
KMAX = max(K_GRID)


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def dense_ref(Xcsr, rows, k):
    """밀집 계산: x − (자른) 평균."""
    D = Xcsr[rows].toarray().astype(np.float64)
    m = D.mean(0)
    nzc = np.where(m != 0)[0]
    keep = nzc[top_k(m[nzc], k)]
    mk = np.zeros_like(m); mk[keep] = m[keep]
    return D - mk


def main():
    require_memory(4.0, "canon", wait_min=60)
    peak = PeakMemory()
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"== 1. 풀 표본 복원 {el()}", flush=True)
    data_cell = nb_cell("COMP = locate_competition_dir()")
    old = 'columns=["text", "model", "match_weight"]'
    assert data_cell.count(old) == 1
    data_cell = data_cell.replace(old, 'columns=["text", "model", "match_weight", "prompt_canon"]')
    ngram = nb_cell("FUNCTION_WORDS")
    head = ngram[:ngram.index("class MultiViewVectorizer")]  # 정의만 (stylo_raw, sample_pool)
    G = run_notebook([nb_cell("import gc, glob"), data_cell, head], {"ngram_pool_per_label": 5000})
    ng = G["sample_pool"](5000)
    del G["pool"]; gc.collect()
    meta, Xp, Xt, St, Sp, yp = load_cache(5000)
    L2I, LABELS = G["L2I"], G["LABELS"]
    y_new = ng.model.map(L2I).values
    same_rows = len(ng) == meta["rows"] == len(yp)
    same_y = same_rows and bool((y_new == yp).all())
    idx = np.sort(np.random.default_rng(0).choice(len(ng), 300, replace=False))
    S_new = G["stylo_raw"](ng.text.values[idx])
    same_s = bool(np.array_equal(S_new, Sp[idx]))
    print(f"  행 수 {len(ng):,} (캐시 {meta['rows']:,}) 같음 {same_rows} | y_pool 전부 같음 {same_y} | "
          f"무작위 300행 문체 피처가 S_pool.npy와 비트 단위로 같음 {same_s}", flush=True)
    assert same_rows and same_y and same_s, "풀 표본이 캐시와 다릅니다"
    canon = ng.prompt_canon.fillna("").astype(str).str.strip().values
    np.save(OUT / "pool_canon.npy", canon.astype(object), allow_pickle=True)
    train = G["train"]
    prompt = train.prompt_id.values
    y = G["y"]
    del ng; gc.collect()

    print(f"\n== 2. train 군집 (topic_clusters, 거리 0.9) {el()}", flush=True)
    v4 = np.load(HERE.parent.parent / "analysis_v4" / "oof_v4.npz", allow_pickle=True)
    assert (v4["prompt_id"] == prompt).all() and (v4["y"] == y).all()
    fold = v4["fold"]
    cl = topic_clusters(train.text.tolist(), 0.9)
    np.save(OUT / "clusters.npy", cl)
    sz = pd.Series(cl).value_counts()
    n_c = sz.reindex(cl).values
    print(f"  묶음 {len(sz)}개, 순도 {purity(cl, prompt):.4f} | 크기 18: {(sz == 18).sum()}개, 18 초과: {(sz > 18).sum()}개, "
          f"6 미만: {(sz < 6).sum()}개 | 크기 >= 6 묶음에 든 지문 {(n_c >= MIN_GROUP).sum()} / {len(cl)} "
          f"(raw만 쓸 지문 {(n_c < MIN_GROUP).sum()})", flush=True)

    print(f"\n== 3. 풀 묶음 (prompt_canon, 표본 안) {el()}", flush=True)
    df = pd.DataFrame({"c": canon, "y": yp})
    nonempty = df.c != ""
    gsz = df[nonempty].groupby("c").size()
    glab = df[nonempty].groupby("c").y.nunique()
    ok = gsz.index[(gsz >= MIN_GROUP) & (glab >= MIN_GROUP)]
    keep_mask = nonempty.values & df.c.isin(set(ok)).values
    print(f"  묶음 {len(gsz):,}개, 빈 값 {(~nonempty).mean():.3f} | 조건(크기 >= 6, 라벨 >= 6) 묶음 {len(ok):,}개, "
          f"남은 풀 행 {keep_mask.sum():,} / {len(yp):,} ({keep_mask.mean():.3f})", flush=True)
    cnt_keep = np.bincount(yp[keep_mask], minlength=len(LABELS))
    print("  남은 풀 행 라벨별: " + ", ".join(f"{LABELS[i]} {cnt_keep[i]}" for i in range(len(LABELS))), flush=True)
    kept_sizes = gsz[ok]
    print(f"  남은 묶음 크기: 중앙값 {kept_sizes.median():.0f}, 최대 {kept_sizes.max()}", flush=True)
    pool_groups = groups_of(canon, np.where(keep_mask)[0])
    pool_rows = np.concatenate(pool_groups)
    pool_gid = np.repeat(np.arange(len(pool_groups)), [len(g) for g in pool_groups])
    assert (yp[pool_rows] >= 0).all()

    print(f"\n== 4. k 포착률과 메모리 {el()}", flush=True)
    Xt_parts = (Xt.data, Xt.indices, Xt.indptr)
    f0 = groups_of(prompt, np.where(fold != 0)[0])
    caps = np.array([capture(*Xt_parts, g, K_GRID) for g in f0])
    med = np.median(caps, axis=0)
    for j, k in enumerate(K_GRID):
        print(f"  k {k:5d}: 포착률 중앙값 {med[j]:.4f}, 최소 {caps[:, j].min():.4f}, 10% 분위 {np.percentile(caps[:, j], 10):.4f}"
              f" (fold 0 train 묶음 {len(f0)}개)", flush=True)
    ok_k = [k for j, k in enumerate(K_GRID) if med[j] >= CAPTURE_MIN]
    k_rule = ok_k[0] if ok_k else KMAX
    # 학습 행렬 nnz(k) = train 행(fold 밖) 원래 nnz + 더해지는 수 + 풀 남은 행 원래 nnz + 더해지는 수 + 문체 27 x 행 수
    tr_groups = groups_of(prompt)
    tr_add = {str(prompt[g[0]]): added_curve(*Xt_parts, g, KMAX) for g in tr_groups}
    pool_add = np.zeros(KMAX, np.int64)
    Xp_ip = np.asarray(Xp[2], dtype=np.int64)
    for g in pool_groups:
        pool_add += added_curve(*Xp, g, KMAX)
    pool_base = int((Xp_ip[pool_rows + 1] - Xp_ip[pool_rows]).sum())
    tr_len = np.diff(Xt.indptr)
    need = np.zeros(KMAX)
    fold_nnz = []
    for f in range(5):
        a = np.where(fold != f)[0]
        ps = np.unique(prompt[a])
        nnz = tr_len[a].sum() + sum(tr_add[str(p)] for p in ps) \
            + pool_base + pool_add + 27 * (len(a) + len(pool_rows))
        fold_nnz.append(nnz)
        need = np.maximum(need, 1.5 + 28 * nnz / 2**30)
    k = k_rule
    if need[k - 1] > MEM_CAP_GB:
        fits = np.where(need <= MEM_CAP_GB)[0]
        k = int(fits[-1] + 1) if len(fits) else 1
    for kk in K_GRID:
        print(f"  k {kk:5d}: fit 학습 행렬 nnz 최대 {max(n[kk - 1] for n in fold_nnz) / 1e6:.1f}M, 예상 최대 메모리 {need[kk - 1]:.2f}GB", flush=True)
    print(f"  풀 남은 행 원래 nnz {pool_base / 1e6:.1f}M (캐시 전체 {meta['nnz_pool'] / 1e6:.1f}M)", flush=True)
    print(f"  규칙으로 고른 k {k_rule} -> 메모리 규칙 뒤 k = {k} (예상 fit 최대 메모리 {need[k - 1]:.2f}GB, 상한 {MEM_CAP_GB}GB)", flush=True)
    j = K_GRID.index(k) if k in K_GRID else None
    k_capture = float(med[j]) if j is not None else float(np.median([capture(*Xt_parts, g, [k])[0] for g in f0]))
    print(f"  고른 k의 포착률 중앙값 {k_capture:.4f}", flush=True)

    print(f"\n== 5. 중심화 행렬 만들기 (k = {k}) {el()}", flush=True)
    pd_, pi_, pp_ = center_matrix(Xp, pool_groups, k, out_prefix=str(OUT / "pool_cent"), n_feat=meta["n_features"])
    np.save(OUT / "pool_rows.npy", pool_rows); np.save(OUT / "pool_gid.npy", pool_gid)
    print(f"  풀: {len(pool_rows):,}행, nnz {pp_[-1] / 1e6:.1f}M (예상 원래 {pool_base / 1e6:.1f}M + 더함 {pool_add[k - 1] / 1e6:.1f}M) {el()}", flush=True)
    assert pp_[-1] == pool_base + pool_add[k - 1]
    nf = meta["n_features"]
    for name, labs in (("oracle", prompt), ("cluster", cl)):
        gs = groups_of(labs)
        d, i, p = center_matrix(Xt_parts, gs, k)
        M = sparse.csr_matrix((d, i, p), shape=(len(y), nf))
        M = M[np.argsort(np.concatenate(gs))]  # 원래 행 순서로
        assert M.has_sorted_indices
        sparse.save_npz(OUT / f"train_cent_{name}.npz", M, compressed=False)
        print(f"  train ({name}): nnz {M.nnz / 1e6:.2f}M (원래 {Xt.nnz / 1e6:.2f}M)", flush=True)

    print(f"\n== 6. 조립 점검 {el()}", flush=True)
    Xp_small_rows = np.concatenate(pool_groups[:3])
    res = []
    for what, Xc, gs in (("train prompt_id", Xt, tr_groups[:3]), ("풀 prompt_canon", None, pool_groups[:3])):
        if Xc is None:  # 필요한 풀 행만 CSR로
            sub = [np.asarray(Xp[0][Xp_ip[r]:Xp_ip[r + 1]]) for r in Xp_small_rows]
            subi = [np.asarray(Xp[1][Xp_ip[r]:Xp_ip[r + 1]]) for r in Xp_small_rows]
            Xc = sparse.csr_matrix((np.concatenate(sub), np.concatenate(subi), np.concatenate([[0], np.cumsum([len(s) for s in sub])])),
                                   shape=(len(Xp_small_rows), nf))
            pos = {r: j for j, r in enumerate(Xp_small_rows)}
            gs = [np.array([pos[r] for r in g]) for g in gs]
        parts = (Xc.data, Xc.indices, Xc.indptr)
        for kk in (None, k):
            d, i, p = center_matrix(parts, gs, kk)
            got = sparse.csr_matrix((d, i, p), shape=(int(sum(len(g) for g in gs)), nf)).toarray()
            ref = np.vstack([dense_ref(Xc, g, kk) for g in gs])
            err = float(np.abs(got - ref).max())
            res.append(err < 1e-6)
            print(f"  {what} 묶음 3개 ({len(got)}행), k = {'무한대' if kk is None else kk}: 밀집 계산과 최대 차이 {err:.2e}", flush=True)
    # 저장한 풀 행렬의 앞 묶음이 다시 계산한 것과 같은지
    n0 = int(sum(len(g) for g in pool_groups[:3]))
    d, i, p = center_matrix(Xp, pool_groups[:3], k)
    same_saved = np.array_equal(pp_[:n0 + 1], p) and np.array_equal(np.asarray(pi_[:p[-1]]), i) \
        and np.array_equal(np.asarray(pd_[:p[-1]]), d.astype(np.float32))
    res.append(same_saved)
    print(f"  저장한 풀 중심화 행렬의 앞 3묶음 = 다시 계산한 것: {same_saved}", flush=True)
    assert all(res), "조립 점검 실패"

    meta_out = dict(k=k, k_rule=k_rule, capture_median={str(kk): float(med[j]) for j, kk in enumerate(K_GRID)},
                    capture_k=k_capture, need_gb=float(need[k - 1]), need_gb_grid={str(kk): float(need[kk - 1]) for kk in K_GRID},
                    nnz_fit_max=float(max(n[k - 1] for n in fold_nnz)), pool_kept=int(len(pool_rows)),
                    pool_groups=int(len(pool_groups)), pool_kept_by_label=cnt_keep.tolist(), pool_nnz=int(pp_[-1]),
                    n_features=nf, n_clusters=int(len(sz)), cluster_purity=float(purity(cl, prompt)),
                    val_raw_only=int((n_c < MIN_GROUP).sum()), canon_peak_anon_gb=peak.anon)
    (OUT / "canon_meta.json").write_text(json.dumps(meta_out, indent=1))
    print(f"\ncanon 끝: k = {k}, 남은 풀 행 {len(pool_rows):,}, 최대 메모리 {peak.anon:.1f}GB {el()}", flush=True)
    print("CANON_DONE", flush=True)


if __name__ == "__main__":
    main()
