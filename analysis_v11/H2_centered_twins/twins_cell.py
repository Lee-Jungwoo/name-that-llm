# v11-H2: 프롬프트 중심화 피처 n-gram (Centered Twins). analysis_v11/H2_centered_twins/design.md, 실험 11-H2와 같은 계산
# - cent 모델: train은 prompt_id 묶음, 풀은 표본 안 prompt_canon 묶음(크기 >= 6, 서로 다른 라벨 >= 6인 것만)의 평균을 뺀
#   피처로 학습. TF-IDF 평균은 절댓값 상위 k개로 자르고, 문체 블록은 fold 통계로 만든 뒤 묶음 평균을 다 뺌
# - 검증(OOF)은 train 2,699개 전체의 topic_clusters, test는 test 텍스트의 topic_clusters로 중심화. 묶음 크기 < 6이면 raw만
# - L_tw = (1 - beta) * log_softmax(raw / T_raw) + beta * log_softmax(cent / T_cent)를 블렌드의 n-gram 자리에 넣음
# 아래 두 함수는 5장 블렌드 셀과 같은 정의입니다(이 셀에서 먼저 씀).
def log_softmax_np(x, temperature=1.0):
    x = x / temperature
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def best_temperature(scores, labels, grid=(0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3)):
    nll = [-log_softmax_np(scores, t)[np.arange(len(labels)), labels].mean() for t in grid]
    return grid[int(np.argmin(nll))]


def topic_clusters(texts, distance):
    if len(texts) < 2:
        return np.zeros(len(texts), dtype=int)
    X = TfidfVectorizer(stop_words="english", sublinear_tf=True, dtype=np.float32).fit_transform(texts).toarray()
    return AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                   distance_threshold=distance).fit_predict(X)


def twins_groups(labels, rows=None):
    """같은 값끼리 묶은 행 번호 목록(값 순서). rows를 주면 그 행들만."""
    rows = np.arange(len(labels)) if rows is None else np.asarray(rows)
    lab = np.asarray(labels)[rows]
    order = np.argsort(lab, kind="stable")
    _, starts = np.unique(lab[order], return_index=True)
    return [rows[s] for s in np.split(order, starts[1:])]


def twins_center_block(X, rows, k):
    """한 묶음(rows)의 TF-IDF 행에서 묶음 평균(자기 포함, 절댓값 상위 k개만)을 뺍니다. 행 안은 열 번호 순."""
    xp = X.indptr.astype(np.int64)
    st, en = xp[rows], xp[rows + 1]
    src = np.concatenate([np.arange(a, b) for a, b in zip(st, en)])
    cols, vals = X.indices[src], X.data[src].astype(np.float64)
    rid = np.repeat(np.arange(len(rows)), en - st)
    u, inv = np.unique(cols, return_inverse=True)
    m = np.bincount(inv, weights=vals, minlength=len(u)) / len(rows)
    sel = np.arange(len(m)) if k >= len(m) else np.sort(np.argsort(-np.abs(m), kind="stable")[:k])
    n = len(rows)
    step = max(1, int(2e7 // max(len(u), 1)))  # 큰 묶음은 행을 나눠 (밀집 부분 행렬 <= 2e7칸)
    ds, cs, ls = [], [], []
    for r0 in range(0, n, step):
        r1 = min(n, r0 + step)
        e = (rid >= r0) & (rid < r1)
        D = np.zeros((r1 - r0, len(u)))
        D[rid[e] - r0, inv[e]] = vals[e]
        D[:, sel] -= m[sel]
        mask = np.zeros((r1 - r0, len(u)), bool)
        mask[rid[e] - r0, inv[e]] = True
        mask[:, sel] = True
        r, c = np.nonzero(mask)
        ds.append(D[r, c]); cs.append(u[c].astype(np.int32)); ls.append(np.bincount(r, minlength=r1 - r0))
    return np.concatenate(ds), np.concatenate(cs), np.concatenate(ls)


def twins_center(X, groups, k, original_order=True):
    """groups 순서로 중심화 행을 이어 붙인 float32 CSR. original_order면 X의 행 순서로 되돌림."""
    ds, cs, ls = [], [], []
    for g in groups:
        d, c, l = twins_center_block(X, g, k)
        ds.append(d.astype(np.float32)); cs.append(c); ls.append(l)
    indptr = np.concatenate([[0], np.cumsum(np.concatenate(ls))]).astype(np.int64)
    M = sparse.csr_matrix((np.concatenate(ds), np.concatenate(cs), indptr),
                          shape=(int(sum(len(g) for g in groups)), X.shape[1]))
    return M[np.argsort(np.concatenate(groups))] if original_order else M


def twins_dense_center(Z, labels):
    """밀집 행렬 Z의 행에서 같은 묶음 평균(자기 포함)을 뺍니다."""
    Z = np.asarray(Z, dtype=np.float64)
    _, inv = np.unique(np.asarray(labels), return_inverse=True)
    s = np.zeros((inv.max() + 1, Z.shape[1]))
    np.add.at(s, inv, Z)
    return Z - (s / np.bincount(inv)[:, None])[inv]


def twins_stack(parts, n_tfidf):
    """vstack([hstack([X, Z]) for X, Z, rows in parts])를 float64 CSR로 직접 만듭니다(중간 복사본 없음).
    X는 (data, indices, indptr), Z는 문체 블록 CSR(rows 행들에 대한 것). analysis_pool/pool_oof.py의 stack_blocks와 같음."""
    parts = [(p[0], p[1], p[2] if len(p) > 2 else np.arange(p[1].shape[0])) for p in parts]
    lens = [np.asarray(xp, dtype=np.int64)[rows + 1] - np.asarray(xp, dtype=np.int64)[rows] for (_, _, xp), _, rows in parts]
    nnz = int(sum(lx.sum() + z.nnz for lx, (_, z, _) in zip(lens, parts)))
    n_rows = sum(z.shape[0] for _, z, _ in parts)
    assert nnz < 2**31
    data, indices = np.empty(nnz, np.float64), np.empty(nnz, np.int32)
    indptr = np.zeros(n_rows + 1, np.int32)
    off, r0 = 0, 0
    for ((xd, xi, xp), z, rows), lx in zip(parts, lens):
        n = z.shape[0]
        assert len(rows) == n
        xp = np.asarray(xp, dtype=np.int64); zp = z.indptr.astype(np.int64)
        lz = np.diff(zp)
        starts = off + np.concatenate([[0], np.cumsum(lx + lz)])
        indptr[r0 + 1:r0 + n + 1] = starts[1:]
        for c0 in range(0, n, 2000):
            c1 = min(c0 + 2000, n)
            l = lx[c0:c1]
            within = np.arange(l.sum()) - np.repeat(np.cumsum(l) - l, l)
            src = np.repeat(xp[rows[c0:c1]], l) + within
            dest = np.repeat(starts[c0:c1], l) + within
            if len(src) and src[-1] - src[0] + 1 == len(src):
                data[dest] = xd[src[0]:src[-1] + 1]; indices[dest] = xi[src[0]:src[-1] + 1]
            else:
                data[dest] = xd[src]; indices[dest] = xi[src]
            rz = np.repeat(np.arange(c0, c1), lz[c0:c1])
            dest = starts[rz] + lx[rz] + (np.arange(zp[c0], zp[c1]) - zp[rz])
            data[dest] = z.data[zp[c0]:zp[c1]]; indices[dest] = z.indices[zp[c0]:zp[c1]] + n_tfidf
        off, r0 = int(starts[-1]), r0 + n
    return sparse.csr_matrix((data, indices, indptr), shape=(n_rows, n_tfidf + parts[0][1].shape[1]), copy=False)


def twins_fit(train_idx, train_weight):
    """cent 모델 하나: train(train_idx, prompt_id 중심화) + 남은 풀 행(prompt_canon 중심화). 반환 (모델, 모든 train 행의 문체 블록)."""
    St = S_train[train_idx]
    stats = (St.mean(0), St.std(0) + 1e-6)  # 문체 표준화 통계는 이 fold의 train 지문으로만
    Zt = stylo_block(S_train, stats).toarray()
    Zo = twins_dense_center(Zt, groups).astype(np.float32)
    Zp = twins_dense_center(stylo_block(TW_S_pool, stats).toarray(), TW_pool_gid).astype(np.float32)
    X_fit = twins_stack([((TW_TO.data, TW_TO.indices, TW_TO.indptr), sparse.csr_matrix(Zo[train_idx]), train_idx),
                         ((TW_PC.data, TW_PC.indices, TW_PC.indptr), sparse.csr_matrix(Zp))], X_train.shape[1])
    model = LinearSVC(C=CFG["svc_c"])
    model.fit(X_fit, np.concatenate([y[train_idx], TW_y_pool]),
              sample_weight=np.concatenate([np.full(len(train_idx), train_weight), TW_w_pool]))
    del X_fit
    model.stylo_stats = stats
    return model, Zt


def twins_scores(model, X, S, clusters):
    """X(TF-IDF), S(문체 원값)를 clusters 묶음으로 중심화해 cent 점수를 냅니다. 반환 (점수, 지문마다 묶음 크기)."""
    C = twins_center(X, twins_groups(clusters), CFG["twins_k"])
    Zc = twins_dense_center(stylo_block(S, model.stylo_stats).toarray(), clusters).astype(np.float32)
    _, inv, cnt = np.unique(clusters, return_inverse=True, return_counts=True)
    return model.decision_function(sparse.hstack([C, sparse.csr_matrix(Zc)]).tocsr()), cnt[inv]


ng_twins = bool(CFG["ngram_twins"]) and X_pool is not None and use_stylo and "prompt_canon" in ng_pool.columns
if CFG["ngram_twins"] and not ng_twins:
    print("Centered Twins를 건너뜁니다 (풀이 없거나, 문체 블록이 꺼졌거나, 풀에 prompt_canon 열이 없음). v10과 같은 n-gram을 씁니다.")
oof_ng_raw, ng_test_raw = oof_ng, ng_test
if ng_twins:
    t_tw = time.time()
    RNG_AFTER_RAW = np.random.get_state()
    np.random.set_state(NG_RNG_STATE)  # LinearSVC의 시드가 실험 11-H2(raw fold 0과 같은 난수 상태에서 시작)와 같도록
    tw_k, tw_min, tw_beta = CFG["twins_k"], CFG["twins_min_group"], CFG["twins_beta"]
    canon = ng_pool.prompt_canon.fillna("").astype(str).str.strip().values
    df_c = pd.DataFrame({"c": canon, "y": y_pool})
    nonempty = df_c.c != ""
    g_size = df_c[nonempty].groupby("c").size()
    g_lab = df_c[nonempty].groupby("c").y.nunique()
    ok_groups = set(g_size.index[(g_size >= tw_min) & (g_lab >= tw_min)])
    keep = np.where(nonempty.values & df_c.c.isin(ok_groups).values)[0]
    pool_groups = twins_groups(canon, keep)
    TW_pool_rows = np.concatenate(pool_groups)
    TW_pool_gid = np.repeat(np.arange(len(pool_groups)), [len(g) for g in pool_groups])
    TW_PC = twins_center(X_pool, pool_groups, tw_k, original_order=False)  # 풀은 묶음 순서 그대로
    TW_S_pool, TW_y_pool = S_pool[TW_pool_rows], y_pool[TW_pool_rows]
    tw_counts = np.bincount(TW_y_pool, minlength=K)
    TW_w_pool = (len(TW_y_pool) / (tw_counts > 0).sum() / np.maximum(tw_counts, 1))[TW_y_pool]
    X_pool = None; gc.collect()  # raw 모델은 이미 끝났으므로 풀 원래 행렬을 놓아 줍니다
    TW_TO = twins_center(X_train, twins_groups(groups), tw_k)
    tw_clusters = topic_clusters(train.text.tolist(), CFG["cluster_distance"])
    TW_TC = twins_center(X_train, twins_groups(tw_clusters), tw_k)
    print(f"Centered Twins: 풀 묶음 {g_size.size:,}개 중 조건(크기 >= {tw_min}, 라벨 >= {tw_min}) {len(ok_groups):,}개, "
          f"남은 풀 행 {len(TW_pool_rows):,} / {len(y_pool):,} | k = {tw_k} | 중심화 풀 행렬 nnz {TW_PC.nnz / 1e6:.1f}M | "
          f"train 군집 {len(np.unique(tw_clusters))}개 | {elapsed()}")
    oof_cent = np.zeros((len(train), K))
    for f, (a, b) in enumerate(cv_folds):
        model, Zt = twins_fit(a, ngram_w)
        Zc = twins_dense_center(Zt, tw_clusters).astype(np.float32)
        oof_cent[b] = model.decision_function(sparse.hstack([TW_TC[b], sparse.csr_matrix(Zc[b])]).tocsr())
        del model; gc.collect()
        print(f"  cent fold {f}: n-gram 단독 BA (cent 점수) {balanced_accuracy_score(y[b], oof_cent[b].argmax(1)):.4f} | {elapsed()}")
    model, _ = twins_fit(np.arange(len(train)), ngram_w)
    test_clusters = topic_clusters(test.text.tolist(), CFG["cluster_distance"])
    ng_test_cent, test_nc = twins_scores(model, X_test, S_test, test_clusters)
    del model, TW_PC, TW_TO, TW_TC; gc.collect()
    _, inv_c, cnt_c = np.unique(tw_clusters, return_inverse=True, return_counts=True)
    oof_mask, test_mask = cnt_c[inv_c] >= tw_min, test_nc >= tw_min
    T_RAW = best_temperature(oof_ng_raw, y)
    T_CENT = best_temperature(oof_cent[oof_mask], y[oof_mask])
    mix = lambda raw, cent, m: np.where(m[:, None], (1 - tw_beta) * log_softmax_np(raw, T_RAW) + tw_beta * log_softmax_np(cent, T_CENT),
                                        log_softmax_np(raw, T_RAW))
    oof_ng, ng_test = mix(oof_ng_raw, oof_cent, oof_mask), mix(ng_test_raw, ng_test_cent, test_mask)
    np.savez(WORK_DIR / "ngram_twins_v11_h2.npz", oof_raw=oof_ng_raw, oof_cent=oof_cent, oof_tw=oof_ng, test_raw=ng_test_raw,
             test_cent=ng_test_cent, test_tw=ng_test, oof_mask=oof_mask, test_mask=test_mask, train_clusters=tw_clusters,
             test_clusters=test_clusters, T=np.array([T_RAW, T_CENT]))
    print(f"Centered Twins (beta {tw_beta}): 온도 raw {T_RAW} / cent {T_CENT} | OOF n-gram 단독 BA raw "
          f"{balanced_accuracy_score(y, oof_ng_raw.argmax(1)):.4f}, cent(묶음 크기 >= {tw_min}인 {oof_mask.sum()}행) "
          f"{balanced_accuracy_score(y[oof_mask], oof_cent[oof_mask].argmax(1)):.4f}, Twins {balanced_accuracy_score(y, oof_ng.argmax(1)):.4f} | "
          f"test 묶음 {len(np.unique(test_clusters))}개, cent를 쓴 지문 {test_mask.sum()} / {len(test)} | {(time.time() - t_tw) / 60:.1f}분")
    np.random.set_state(RNG_AFTER_RAW)  # 뒤 셀의 난수 상태는 v10과 같게

del X_pool, ng_pool, S_pool, w_pool  # Qwen과 DeBERTa를 올리기 전에 풀 행렬을 지웁니다.
gc.collect()
if peak_rss_gb() is not None:
    print(f"n-gram 구간까지 프로세스 최대 메모리(RSS): {peak_rss_gb():.1f}GB | {elapsed()}")
