"""실험 14-H5: 문장 창 단위 4뷰 n-gram LinearSVC 다중 사례(MIL) 분기 (design.md 3장). CPU만 씁니다.

analysis_pool/pool_oof.py(run_notebook·nb_cell·stack_blocks·csr_parts·require_memory·PeakMemory)와
analysis_v14/H3_kimi_pool/h3k_pool.py(setup_input·표본 다시 뽑기·fit 흐름)를 복사·import해 만들었습니다.
pool_oof.py, analysis_v11/H3_pool1125/h3_pool.py(check_aligned), analysis_corpus/common.py, seg.py(S2 분할 규칙),
analysis_v12/H1_blend_w/h1lib.py(lsm·best_t)는 import만 하고 고치지 않습니다.

하위 명령 (저장소 루트에서, 하위 명령마다 따로 프로세스):
  prepare <seed>         노트북 설정·데이터 셀 + n-gram 셀의 표본 뽑기(sample_pool(5000, seed=<seed>))까지 실행 → R2(시드 0) →
                         seg.split_windows로 풀·train·test 창 → 노트북 MultiViewVectorizer(VIEWS 4뷰)를 풀 창으로 맞춤 →
                         out/v14/H5/cache_s<seed>/ (창 행렬, 창→글 색인, 창 가중치, meta.json). R5(분할)·R6(가중치 합) 점검.
  fit <seed> <k|full>    fold k 하나(0~4) 또는 train 전체(full, test용)로 LinearSVC(C=0.1) fit. 창 가중치 = 글 가중치 / 창 수.
                         fold k: train 창 decision을 out/v14/H5/win_dec_s<seed>.npz에 채우고 fit_s<seed>.json에 완료 fold를 적음.
                         이미 완료 fold면 건너뜀(이어 하기). R6 누수 점검.
  agg                    설계 3.3·3.4: τ = best_t(창 OOF), ℓ = lsm(d / τ), z = ½ mean ℓ + ½ max ℓ, H5mean·H5max·H5lr,
                         out/v14/H5/ntl_mil_v14h5_oof.npz. fold가 다 없으면(P0) 있는 fold 행으로만 τ·T를 맞추고 _p0 사본도 씀.
  selftest               풀 라벨당 200행·fold 0·1 작은 경로(out/v14/H5/selftest/): R5 분할, R6, R7 결정성(fold 0 두 번), agg.
옵션 --out <폴더> (기본 out/v14/H5), --n <라벨당 표본> (기본 5000).
끝 표시 "### H5 <단계> 끝", 실패 표시 "### H5 실패". 대회 지문 원문은 출력하지 않습니다.
"""
import argparse, gc, hashlib, json, os, sys, time, traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "analysis_pool"))
sys.path.insert(0, str(ROOT / "analysis_corpus"))
sys.path.insert(0, str(ROOT / "analysis_v11" / "H3_pool1125"))
sys.path.insert(0, str(ROOT / "analysis_v12" / "H1_blend_w"))
sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd
import scipy.sparse as sparse

import pool_oof  # noqa: E402  (고치지 않음)
import h3_pool  # noqa: E402  (check_aligned만, 고치지 않음)
from common import LABELS, L2I  # noqa: E402  (analysis_corpus/common.py)
from seg import split_windows  # noqa: E402  (S2 분할 규칙, import만)
import seg  # noqa: E402

OUT_DEFAULT = ROOT / "out" / "v14" / "H5"
K = len(LABELS)
N_DEFAULT = 5000
TRAIN_W = 12.0
SVC_C = 0.1
FIT_SEED = 42  # 노트북 CFG seed. fit 직전 np.random.seed(42) (LinearSVC random_state 기본값 None = 전역 난수로 liblinear 시드를 뽑음)
POOL_SRC = ROOT / "data" / "open-pool" / "ntl_open_pool.parquet"
POOL_MD5 = "10d1c13b5a9f9a8c3c2cf64a1d4508b8"  # 11/18 판 (v8·h3k와 같은 파일)
C0_CACHE = ROOT / "out" / "pool" / "cache_n5000"  # v8 시드 0 표본 캐시 (R2, 읽기만)
OLD_PICK = 'ng_pool = sample_pool(CFG["ngram_pool_per_label"])'
R5_TRAIN = (4435, [0, 1319, 1060, 285, 34, 1])
R5_POOL0 = 156_982  # 캐시 문장 수로 셈한 근사 (±1%)
R0_ROWS = 88_107
DONE_FMT, FAIL = "### H5 {} 끝", "### H5 실패"
START_WAIT_MIN = 120
PREP_NEED_GB = 7.0  # prepare 예상 최대 (설계 3.6: 약 6GB) + 여유


def say(*a):
    print(*a, flush=True)


def rel(p):
    p = Path(p)
    return p.relative_to(ROOT) if p.is_relative_to(ROOT) else p


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def setup_input(out):
    """h3k_pool.setup_input 복사: <out>/input_1118/ (대회 데이터·11/18 판 풀 심볼릭 링크)을 만들고 NTL_INPUT을 그 폴더로 둡니다.
    data/ 아래에는 풀 파일이 둘(data/aug_pairs/open_pool_20261130/ 포함)이라 노트북 find_optional이 다른 판을 집지 않게 합니다."""
    import glob
    inp = out / "input_1118"
    (inp / "open-pool").mkdir(parents=True, exist_ok=True)
    for link, target in ((inp / "name-that-llm", ROOT / "data" / "name-that-llm"), (inp / "open-pool" / "ntl_open_pool.parquet", POOL_SRC)):
        if link.is_symlink():
            assert Path(os.readlink(link)) == target, f"{link}가 {os.readlink(link)}를 가리킴 (기대 {target})"
        else:
            assert not link.exists(), f"{link}가 링크가 아닌 파일로 있음"
            link.symlink_to(target)
    hits = sorted(glob.glob(str(inp / "**/ntl_open_pool.parquet"), recursive=True))
    assert len(hits) == 1, f"{inp} 아래 풀 파일이 하나가 아님: {hits}"
    got = md5(hits[0])
    assert got == POOL_MD5, f"{hits[0]} md5 {got} (기대 {POOL_MD5})"
    os.environ["NTL_INPUT"] = str(inp)
    say(f"입력 폴더 {rel(inp)}: 풀 파일 1개 -> {rel(Path(hits[0]).resolve())}, md5 {got} 일치")


def sample_cell(seed):
    """n-gram 셀의 표본 뽑기까지(벡터화 앞에서 자름). 시드만 바꿈. VIEWS·MultiViewVectorizer·sample_pool 정의가 들어 있음."""
    src = pool_oof.nb_cell("FUNCTION_WORDS").split("weight_grid = ")[0]
    assert src.count(OLD_PICK) == 1
    src = src.replace(OLD_PICK, 'ng_pool = sample_pool(CFG["ngram_pool_per_label"], seed=%d)' % int(seed))
    return src[:src.index("vectorizer = MultiViewVectorizer()")]


def flat_windows(texts):
    W = [split_windows(t) for t in texts]
    m = np.array([len(w) for w in W], dtype=np.int64)
    flat = [x for w in W for x in w]
    doc = np.repeat(np.arange(len(W)), m)
    return flat, doc, m


def empty_block(n):
    return sparse.csr_matrix((n, 0), dtype=np.float32)


# ------------------------------------------------------------------ prepare
def cmd_prepare(seed, out, n=N_DEFAULT):
    cache = out / f"cache_s{seed}"
    if (cache / "meta.json").exists():
        say(f"prepare s{seed}: 이미 있음 ({rel(cache)})")
        say(DONE_FMT.format(f"prepare s{seed}"))
        return
    setup_input(out)
    avail = pool_oof.require_memory(PREP_NEED_GB if n == N_DEFAULT else 1.5, f"prepare s{seed}", wait_min=START_WAIT_MIN)
    say(f"prepare s{seed}: 라벨당 {n}행 표본, 예상 최대 메모리 {PREP_NEED_GB if n == N_DEFAULT else 1.5:.1f}GB, 남은 메모리 {avail:.1f}GB")
    peak, t0 = pool_oof.PeakMemory(), time.time()
    tm = {}
    G = pool_oof.run_notebook([pool_oof.nb_cell("import gc, glob"), pool_oof.nb_cell("COMP = locate_competition_dir()"), sample_cell(seed)],
                              {"ngram_pool_per_label": n})
    ng, train, test = G["ng_pool"], G["train"], G["test"]
    assert G["LABELS"] == LABELS and len(G["VIEWS"]) == 4
    tm["sample_min"] = (time.time() - t0) / 60
    yp_doc = ng.model.map(L2I).values.astype(np.int64)
    y_train = np.asarray(G["y"], dtype=np.int64)
    counts = np.bincount(yp_doc, minlength=K)
    say(f"  표본 {len(ng):,}행, 라벨별 {counts.tolist()} | train {len(train):,}행, test {len(test):,}행 | {tm['sample_min']:.1f}분")
    checks = {}
    if seed == 0 and n == N_DEFAULT:
        checks["R2"] = bool(len(ng) == R0_ROWS) and h3_pool.check_aligned(ng, C0_CACHE, f"R2: 시드 0 표본 대 {rel(C0_CACHE)}")
        say(f"  R2 시드 0 표본 = v8 표본 ({R0_ROWS:,}행, 라벨 전부 + 문체 40행): {'맞음' if checks['R2'] else '틀림'}")
    if seed != 0 and n == N_DEFAULT:
        s0 = G["sample_pool"](n, seed=0)
        ov = len(set(s0.text) & set(ng.text))
        checks["seed0_overlap"] = dict(overlap=ov, rows=int(len(ng)), ratio=ov / len(ng))
        say(f"  H5s 표본 (시드 {seed}): {len(ng):,}행, 시드 0 표본과 겹치는 지문 {ov:,}개 (비율 {ov / len(ng):.4f}), "
            f"라벨별 행 수 시드 0과 같음 {bool((np.bincount(s0.model.map(L2I), minlength=K) == counts).all())}")
    del G["pool"]
    gc.collect()

    t1 = time.time()
    pw, doc_pool, m_pool = flat_windows(ng.text.tolist())
    tw, doc_train, m_train = flat_windows(train.text.tolist())
    sw, doc_test, m_test = flat_windows(test.text.tolist())
    tm["split_min"] = (time.time() - t1) / 60
    dist_tr = np.bincount(m_train).tolist()
    r5_train = int(m_train.sum()) == R5_TRAIN[0] and dist_tr == R5_TRAIN[1]
    checks["R5_train"] = bool(r5_train)
    say(f"  분할 (seg.py: 창당 {seg.SENT_PER_WIN}문장, 최대 {seg.MAX_WIN}창, 창 최소 {seg.MIN_WORDS}단어): train 창 {int(m_train.sum()):,}개, "
        f"창 수 분포 {dist_tr} (기대 {R5_TRAIN[0]:,}, {R5_TRAIN[1]}) -> R5 train {'맞음' if r5_train else '틀림'} | 창 1개 지문 {np.mean(m_train == 1):.3f}")
    say(f"    풀 창 {int(m_pool.sum()):,}개 (글의 {m_pool.sum() / len(m_pool):.3f}배), 창 수 분포 {np.bincount(m_pool).tolist()}, 창 1개 {np.mean(m_pool == 1):.3f} "
        f"| test 창 {int(m_test.sum())}개 (분포 {np.bincount(m_test).tolist()}) | {tm['split_min']:.1f}분")
    wwords = np.array([len(x.split()) for x in pw])
    say(f"    풀 창 단어 수 분위 5/50/95 {np.percentile(wwords, [5, 50, 95]).round(1).tolist()}, 12단어 미만 창 {int((wwords < seg.MIN_WORDS).sum()):,}개 "
        f"(창 1개 지문의 짧은 글)")
    if seed == 0 and n == N_DEFAULT:
        rd = abs(m_pool.sum() - R5_POOL0) / R5_POOL0
        checks["R5_pool"] = bool(rd <= 0.01)
        say(f"    R5 풀 시드 0 창 합 {int(m_pool.sum()):,} vs 캐시 근사 {R5_POOL0:,} (상대 차이 {rd:.4f}, 기준 ≤ 0.01) -> {'맞음' if rd <= 0.01 else '틀림'}")

    t2 = time.time()
    vec = G["MultiViewVectorizer"]()
    Xp = vec.fit_transform(pw)
    del pw
    gc.collect()
    tm["fit_vec_min"] = (time.time() - t2) / 60
    say(f"  4뷰 맞춤 (풀 창 {Xp.shape[0]:,}개): 특성 {Xp.shape[1]:,}개, nnz {Xp.nnz:,} | {tm['fit_vec_min']:.1f}분, 지금 최대 메모리 {peak.anon:.1f}GB")
    t3 = time.time()
    Xt = vec.transform(tw)
    Xs = vec.transform(sw)
    tm["transform_min"] = (time.time() - t3) / 60
    vocab = [len(v.vocabulary_) for v, _, _ in vec.parts]
    assert Xp.dtype == np.float32 and Xp.indices.dtype == np.int32
    Xp.sort_indices(); Xt.sort_indices(); Xs.sort_indices()

    # 가중치 (설계 3.2): 창 가중치 = 글 가중치 / 글의 창 수. 풀 글 가중치 = v8 라벨 균형 len / 18 / counts (글 단위)
    w_doc_pool = (len(yp_doc) / K / counts)[yp_doc]
    w_pool = (w_doc_pool / m_pool)[doc_pool]
    y_pool = yp_doc[doc_pool]
    w_train = (TRAIN_W / m_train)[doc_train]
    rel_err = lambda a, b: float(abs(a - b) / max(abs(b), 1e-12))
    e = [rel_err(w_pool.sum(), w_doc_pool.sum()), rel_err(w_train.sum(), TRAIN_W * len(m_train))]
    e += [rel_err(np.bincount(y_pool, w_pool, K)[k], np.bincount(yp_doc, w_doc_pool, K)[k]) for k in range(K)]
    e += [rel_err(np.bincount(y_train[doc_train], w_train, K)[k], TRAIN_W * np.bincount(y_train, minlength=K)[k]) for k in range(K)]
    doc_sum = np.bincount(doc_pool, w_pool, len(m_pool))
    e.append(float(np.max(np.abs(doc_sum - w_doc_pool) / w_doc_pool)))
    checks["R6_weights"] = bool(max(e) <= 1e-6)
    say(f"  R6 가중치 합: 창 합 = 글 합 (풀 전체 {w_pool.sum():.3f} / {w_doc_pool.sum():.3f}, train 전체 {w_train.sum():.3f} / {TRAIN_W * len(m_train):.3f}, "
        f"라벨별 풀·train 36개, 글마다) 최대 상대 차이 {max(e):.2e} (기준 ≤ 1e-6) -> {'맞음' if checks['R6_weights'] else '틀림'}")

    cache.mkdir(parents=True, exist_ok=True)
    np.save(cache / "Xp_data.npy", Xp.data); np.save(cache / "Xp_indices.npy", Xp.indices); np.save(cache / "Xp_indptr.npy", Xp.indptr)
    sparse.save_npz(cache / "X_train.npz", Xt, compressed=False)
    sparse.save_npz(cache / "X_test.npz", Xs, compressed=False)
    np.savez(cache / "index.npz", y_pool=y_pool, w_pool=w_pool, doc_pool=doc_pool, m_pool=m_pool, yp_doc=yp_doc, w_doc_pool=w_doc_pool,
             y_train=y_train, doc_train=doc_train, m_train=m_train, w_train=w_train, doc_test=doc_test, m_test=m_test,
             ids=np.array(train.id.astype(str).tolist(), dtype=str), pid=np.array(train.prompt_id.astype(str).tolist(), dtype=str),
             test_ids=np.array(test.id.astype(str).tolist(), dtype=str))
    meta = dict(seed=seed, n=n, rows=int(len(ng)), counts=counts.tolist(), n_win_pool=int(m_pool.sum()), n_win_train=int(m_train.sum()),
                n_win_test=int(m_test.sum()), dist_pool=np.bincount(m_pool).tolist(), dist_train=dist_tr, n_features=int(Xp.shape[1]),
                vocab=vocab, nnz_pool=int(Xp.nnz), nnz_train=int(Xt.nnz), nnz_test=int(Xs.nnz), checks=checks, time_min=tm,
                prepare_min=(time.time() - t0) / 60, prepare_peak_anon_gb=peak.anon, prepare_peak_rss_gb=peak.rss,
                seg=dict(SENT_PER_WIN=seg.SENT_PER_WIN, MAX_WIN=seg.MAX_WIN, MIN_WORDS=seg.MIN_WORDS))
    (cache / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=float))
    sz = sum(f.stat().st_size for f in cache.iterdir()) / 2**30
    say(f"prepare s{seed}: 풀 창 {meta['n_win_pool']:,}개 (글 {meta['rows']:,}), train 창 {meta['n_win_train']:,}, 특성 {meta['n_features']:,} (뷰별 {vocab}), "
        f"nnz 풀 {meta['nnz_pool']:,} / train {meta['nnz_train']:,} | 시간 {meta['prepare_min']:.1f}분 ({ {k: round(v, 1) for k, v in tm.items()} }), "
        f"최대 메모리 RssAnon {peak.anon:.1f}GB / VmRSS {peak.rss:.1f}GB | 캐시 {rel(cache)} {sz:.2f}GB")
    bad = [k for k, v in checks.items() if isinstance(v, bool) and not v]
    if bad:
        say(f"{FAIL}: prepare 점검 어긋남 {bad}")
        sys.exit(2)
    say(DONE_FMT.format(f"prepare s{seed}"))


# ------------------------------------------------------------------ fit
def load_cache(cache):
    meta = json.loads((cache / "meta.json").read_text())
    Xp = (np.load(cache / "Xp_data.npy", mmap_mode="r"), np.load(cache / "Xp_indices.npy", mmap_mode="r"), np.load(cache / "Xp_indptr.npy"))
    idx = dict(np.load(cache / "index.npz", allow_pickle=False))
    return meta, Xp, sparse.load_npz(cache / "X_train.npz").tocsr(), sparse.load_npz(cache / "X_test.npz").tocsr(), idx


def fold_of_docs(idx):
    v4 = np.load(ROOT / "analysis_v4" / "oof_v4.npz", allow_pickle=True)
    assert (v4["y"] == idx["y_train"]).all() and (v4["prompt_id"].astype(str) == idx["pid"]).all(), "train 행 순서가 oof_v4와 다릅니다"
    return v4["fold"].astype(np.int64)


def fit_core(meta, Xp, Xt, idx, a_win):
    """fold 밖 train 창(a_win) + 풀 창 전부로 LinearSVC(C=0.1) fit. 학습 행렬은 stack_blocks로 float64 CSR을 바로 조립합니다."""
    from sklearn.svm import LinearSVC
    n_pool = len(idx["y_pool"])
    X_fit = pool_oof.stack_blocks([(pool_oof.csr_parts(Xt), empty_block(len(a_win)), a_win), (Xp, empty_block(n_pool))], meta["n_features"])
    y_fit = np.concatenate([idx["y_train"][idx["doc_train"][a_win]], idx["y_pool"]])
    w_fit = np.concatenate([idx["w_train"][a_win], idx["w_pool"]])
    nnz = int(X_fit.nnz)
    np.random.seed(FIT_SEED)
    model = LinearSVC(C=SVC_C)
    model.fit(X_fit, y_fit, sample_weight=w_fit)
    del X_fit
    gc.collect()
    assert list(model.classes_) == list(range(K))
    return model, dict(nnz_fit=nnz, rows_fit=int(len(y_fit)), n_iter=int(np.max(model.n_iter_)), w_sum=float(w_fit.sum()))


def atomic_savez(path, **kw):
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **kw)
    os.replace(tmp, path)


def atomic_json(path, obj):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=float))
    os.replace(tmp, path)


def cmd_fit(seed, which, out):
    cache = out / f"cache_s{seed}"
    tag = f"fit s{seed} {which}"
    if not (cache / "meta.json").exists():
        say(f"{FAIL}: {tag} (prepare s{seed} 결과 없음)"); sys.exit(2)
    jpath = out / f"fit_s{seed}.json"
    info = json.loads(jpath.read_text()) if jpath.exists() else dict(done=[], folds={})
    if str(which) in [str(d) for d in info["done"]]:
        say(f"{tag}: 이미 끝남 ({rel(jpath)}의 완료 목록 {info['done']}) -> 건너뜀")
        say(DONE_FMT.format(tag))
        return
    meta = json.loads((cache / "meta.json").read_text())
    nnz_est = meta["nnz_pool"] + meta["nnz_train"]
    need = 1.5 + 28 * nnz_est / 2**30
    avail = pool_oof.require_memory(need, tag, wait_min=START_WAIT_MIN)
    say(f"{tag}: 풀 창 {meta['n_win_pool']:,}개, train 창 {meta['n_win_train']:,}개 | 예상 최대 메모리 {need:.1f}GB (1.5 + 28B × nnz), 남은 메모리 {avail:.1f}GB")
    peak, t0 = pool_oof.PeakMemory(), time.time()
    meta, Xp, Xt, Xs, idx = load_cache(cache)
    fold_doc = fold_of_docs(idx)
    fold_win = fold_doc[idx["doc_train"]]
    pid = idx["pid"]
    if which == "full":
        a_win, b_win = np.arange(len(fold_win)), np.array([], dtype=np.int64)
        leak = dict(docs=0, pid=0)
    else:
        k = int(which)
        a_win, b_win = np.where(fold_win != k)[0], np.where(fold_win == k)[0]
        a_docs, b_docs = np.unique(idx["doc_train"][a_win]), np.where(fold_doc == k)[0]
        leak = dict(docs=int(np.isin(a_docs, b_docs).sum()) + int((fold_doc[a_docs] == k).sum()),
                    pid=len(set(pid[a_docs]) & set(pid[b_docs])),
                    b_cover=bool(np.array_equal(np.unique(idx["doc_train"][b_win]), b_docs)))
    ok6 = leak["docs"] == 0 and leak["pid"] == 0 and leak.get("b_cover", True)
    say(f"  R6 누수: 학습 train 창 {len(a_win):,}개의 글 중 fold {which} 글 {leak['docs']}개, prompt_id 교집합 {leak['pid']}개 "
        f"(기대 0 / 0) -> {'맞음' if ok6 else '틀림'} | 검증 창 {len(b_win):,}개")
    if not ok6:
        say(f"{FAIL}: {tag} R6 누수 점검"); sys.exit(2)
    model, fi = fit_core(meta, Xp, Xt, idx, a_win)
    fit_min = (time.time() - t0) / 60
    rec = dict(fold=str(which), fit_min=fit_min, n_iter=fi["n_iter"], nnz_fit=fi["nnz_fit"], rows_fit=fi["rows_fit"], w_sum=fi["w_sum"],
               n_train_win=int(len(a_win)), n_val_win=int(len(b_win)), peak_anon_gb=peak.anon, peak_rss_gb=peak.rss,
               start=time.strftime("%F %T", time.localtime(t0)), end=time.strftime("%F %T"), leak=leak)
    if which == "full":
        dec_test = model.decision_function(Xs)
        dec_tr = model.decision_function(Xt)
        np.savez(out / f"full_s{seed}.npz", coef=model.coef_.astype(np.float32), intercept=model.intercept_, dec_test=dec_test,
                 doc_test=idx["doc_test"], test_ids=idx["test_ids"], dec_train_insample=dec_tr.astype(np.float32))
        say(f"  full: test 창 {len(dec_test)}개 decision, 모델 계수 -> {rel(out / f'full_s{seed}.npz')}")
    else:
        dec = model.decision_function(Xt[b_win])
        wpath = out / f"win_dec_s{seed}.npz"
        if wpath.exists():
            W = dict(np.load(wpath))
            assert (W["doc"] == idx["doc_train"]).all()
            done_w = [int(x) for x in W["done"]]
        else:
            W = dict(dec=np.full((len(fold_win), K), np.nan), doc=idx["doc_train"], fold=fold_win, y=idx["y_train"][idx["doc_train"]],
                     m=idx["m_train"])
            done_w = []
        W["dec"][b_win] = dec
        W["done"] = np.array(sorted(set(done_w) | {int(which)}), dtype=np.int64)
        atomic_savez(wpath, **W)
        from sklearn.metrics import balanced_accuracy_score as bas
        yv = W["y"][b_win]
        rec["win_ba"] = float(bas(yv, dec.argmax(1)))
        say(f"  fold {which}: 창 decision {dec.shape} -> {rel(wpath)} (완료 fold {W['done'].tolist()}) | 검증 창 단독 BA {rec['win_ba']:.4f}")
    info["folds"][str(which)] = rec
    info["done"] = sorted(set(str(d) for d in info["done"]) | {str(which)})
    atomic_json(jpath, info)
    say(f"{tag}: fit {fit_min:.1f}분, liblinear 반복 {fi['n_iter']}, 학습 행 {fi['rows_fit']:,}, 학습 nnz {fi['nnz_fit']:,}, 가중치 합 {fi['w_sum']:.1f} | "
        f"최대 메모리 RssAnon {peak.anon:.1f}GB / VmRSS {peak.rss:.1f}GB | 완료 목록 {info['done']}")
    say(DONE_FMT.format(tag))


# ------------------------------------------------------------------ agg (설계 3.3·3.4)
def doc_pool_lp(ell, m):
    """창 로그 확률(글 순서대로 이어 붙음) → 글마다 mean, max."""
    starts = np.concatenate([[0], np.cumsum(m)[:-1]])
    mean = np.add.reduceat(ell, starts, axis=0) / m[:, None]
    mx = np.maximum.reduceat(ell, starts, axis=0)
    return mean, mx


def agg_seed(W):
    from h1lib import best_t, lsm
    from sklearn.metrics import balanced_accuracy_score as bas
    done = [int(x) for x in W["done"]]
    fold_doc_rows = np.isin(W["fold"], done)  # 창 단위
    dec = W["dec"]
    assert np.isfinite(dec[fold_doc_rows]).all() and not np.isfinite(dec[~fold_doc_rows]).any()
    yw = W["y"]
    tau = best_t(dec[fold_doc_rows], yw[fold_doc_rows])
    ell = np.zeros_like(dec)
    ell[fold_doc_rows] = lsm(dec[fold_doc_rows], tau)
    mean, mx = doc_pool_lp(ell, W["m"])
    z = 0.5 * mean + 0.5 * mx
    win_ba = float(bas(yw[fold_doc_rows], dec[fold_doc_rows].argmax(1)))
    return dict(tau=tau, z=z, mean=mean, max=mx, done=done, win_ba=win_ba, ell=ell)


def h5lr(mean, mx, y, fold):
    """설계 3.4 H5lr: [mean, max] 36개 → fold 밖 train 행으로 StandardScaler + LR(C 1.0, lbfgs, max_iter 3000) (H15 3.4 방식)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    X = np.hstack([mean, mx])
    oof, its = np.zeros((len(y), K)), []
    for k in range(5):
        tr_, te = np.where(fold != k)[0], np.where(fold == k)[0]
        sc = StandardScaler().fit(X[tr_])
        m = LogisticRegression(C=1.0, solver="lbfgs", max_iter=3000).fit(sc.transform(X[tr_]), y[tr_])
        assert list(m.classes_) == list(range(K))
        oof[te] = m.predict_log_proba(sc.transform(X[te]))
        its.append(int(m.n_iter_[0]))
    return oof, its


def cmd_agg(out):
    from h1lib import best_t
    from sklearn.metrics import balanced_accuracy_score as bas
    t0 = time.time()
    v4 = np.load(ROOT / "analysis_v4" / "oof_v4.npz", allow_pickle=True)
    v10 = np.load(ROOT / "analysis_v10" / "oof_v10.npz", allow_pickle=True)
    y, fold = v4["y"].astype(np.int64), v4["fold"].astype(np.int64)
    ids = v10["ids"]
    assert (v10["y"] == y).all()
    res, save = {}, {}
    for seed in (0, 1):
        wpath = out / f"win_dec_s{seed}.npz"
        if not wpath.exists():
            continue
        W = dict(np.load(wpath))
        idx = np.load(out / f"cache_s{seed}" / "index.npz")
        assert (idx["y_train"] == y).all() and (idx["ids"] == ids.astype(str)).all(), "train 행 순서가 기준 OOF와 다릅니다"
        assert (W["m"] == idx["m_train"]).all()
        r = agg_seed(W)
        rows = np.isin(fold, r["done"])
        r["rows"] = rows
        r["T"] = best_t(r["z"][rows], y[rows])
        r["single"] = float(bas(y[rows], r["z"][rows].argmax(1)))
        res[seed] = r
        say(f"  시드 {seed}: 완료 fold {r['done']} (글 {int(rows.sum()):,}행, 창 {int(np.isin(W['fold'], r['done']).sum()):,}개) | τ (창 OOF best_t) {r['tau']} | "
            f"창 단독 BA {r['win_ba']:.4f} | 글 z 단독 BA {r['single']:.4f} | T_H5 (best_t(z), 완료 fold 행) {r['T']} | "
            f"mean 단독 {bas(y[rows], r['mean'][rows].argmax(1)):.4f}, max 단독 {bas(y[rows], r['max'][rows].argmax(1)):.4f}")
    if 0 not in res:
        say(f"{FAIL}: agg (win_dec_s0.npz 없음)"); sys.exit(2)
    r0 = res[0]
    full = sorted(r0["done"]) == [0, 1, 2, 3, 4]
    save = dict(oof=r0["z"], oof_mean=r0["mean"], oof_max=r0["max"], tau=r0["tau"], T=r0["T"], win_ba=r0["win_ba"], ids=ids, y=y, fold=fold,
                m=np.load(out / "cache_s0" / "index.npz")["m_train"], done=np.array(r0["done"]), rows=r0["rows"])
    if full:
        lr, its = h5lr(r0["mean"], r0["max"], y, fold)
        save["oof_lr"] = lr
        say(f"  H5lr: fold별 LR 반복 {its} | 단독 BA {bas(y, lr.argmax(1)):.4f}")
    else:
        say("  H5lr: fold가 다 없어 만들지 않음 (main에서)")
    if 1 in res:
        r1 = res[1]
        save.update(oof_s=r1["z"], oof_s_mean=r1["mean"], oof_s_max=r1["max"], tau_s=r1["tau"], T_s=r1["T"], win_ba_s=r1["win_ba"],
                    done_s=np.array(r1["done"]))
    dest = out / "ntl_mil_v14h5_oof.npz"
    np.savez(dest, **save)
    say(f"  저장: {rel(dest)} 키 {sorted(save)}")
    if not full:
        np.savez(out / "ntl_mil_v14h5_oof_p0.npz", **save)
        say(f"  P0 사본: {rel(out / 'ntl_mil_v14h5_oof_p0.npz')}")
    say(f"agg: {(time.time() - t0) / 60:.1f}분")
    say(DONE_FMT.format("agg"))


# ------------------------------------------------------------------ selftest
def cmd_selftest(out):
    """설계 5.1 selftest의 fit 쪽: 풀 라벨당 200행, fold 0·1. R5(train 분할), R6(가중치·누수), R7(fold 0 두 번 같은 decision), agg 경로."""
    t0 = time.time()
    st = out / "selftest"
    st.mkdir(parents=True, exist_ok=True)
    cache = st / "cache_s0"
    if (cache / "meta.json").exists():
        say(f"selftest: 이전 작은 캐시 {rel(cache)}를 그대로 씀")
    cmd_prepare(0, st, n=200)
    meta, Xp, Xt, Xs, idx = load_cache(cache)
    fold_doc = fold_of_docs(idx)
    fold_win = fold_doc[idx["doc_train"]]
    a0, b0 = np.where(fold_win != 0)[0], np.where(fold_win == 0)[0]
    decs, fis = [], []
    for rep in range(2):
        model, fi = fit_core(meta, Xp, Xt, idx, a0)
        decs.append(model.decision_function(Xt[b0]))
        fis.append(fi)
    d7 = float(np.abs(decs[0] - decs[1]).max())
    ok7 = d7 <= 1e-9
    say(f"  R7 결정성: 작은 표본(풀 창 {meta['n_win_pool']:,}개) fold 0 fit 두 번 decision 최대 절대 차이 {d7:.3g} (기준 ≤ 1e-9) -> "
        f"{'맞음' if ok7 else '틀림'} | liblinear 반복 {[f['n_iter'] for f in fis]}, 학습 nnz {fis[0]['nnz_fit']:,}")
    # 조립 확인: stack_blocks(빈 문체 블록) = scipy vstack(float64)
    ref = sparse.vstack([Xt[a0[:50]], sparse.csr_matrix((np.array(Xp[0][:Xp[2][30]]), np.array(Xp[1][:Xp[2][30]]), Xp[2][:31]),
                                                         shape=(30, meta["n_features"]))]).tocsr().astype(np.float64)
    got = pool_oof.stack_blocks([(pool_oof.csr_parts(Xt), empty_block(50), a0[:50]),
                                 ((Xp[0][:Xp[2][30]], Xp[1][:Xp[2][30]], Xp[2][:31]), empty_block(30))], meta["n_features"])
    ref.sort_indices()
    same = ref.shape == got.shape and np.array_equal(ref.indptr, got.indptr) and np.array_equal(ref.indices, got.indices) and np.array_equal(ref.data, got.data)
    say(f"  조립 확인: stack_blocks(빈 문체 블록) = scipy vstack float64 (비트 단위): {same}")
    for k in (0, 1):
        cmd_fit(0, str(k), st)
    W = dict(np.load(st / "win_dec_s0.npz"))
    d_saved = float(np.abs(W["dec"][b0] - decs[0]).max())
    say(f"  R7 (따로 부른 fit 0의 저장 decision vs 위 fit): 최대 절대 차이 {d_saved:.3g}")
    ok7 &= d_saved <= 1e-9
    # 이어 하기 확인: 같은 fold를 다시 부르면 건너뜀
    cmd_fit(0, "0", st)
    cmd_agg(st)
    z = np.load(st / "ntl_mil_v14h5_oof.npz")
    rows = z["rows"]
    # z 식 직접 확인 (글 하나 = 창 하나면 z = ℓ)
    from h1lib import lsm
    tau = float(z["tau"])
    one = np.where((idx["m_train"] == 1) & rows)[0][:5]
    wi = np.concatenate([[0], np.cumsum(idx["m_train"])[:-1]])[one]
    dz1 = float(np.abs(z["oof"][one] - lsm(W["dec"][wi], tau)).max())
    many = np.where((idx["m_train"] >= 3) & rows)[0][0]
    s = int(np.cumsum(idx["m_train"])[many - 1]) if many > 0 else 0
    ell = lsm(W["dec"][s:s + idx["m_train"][many]], tau)
    dzm = float(np.abs(z["oof"][many] - (0.5 * ell.mean(0) + 0.5 * ell.max(0))).max())
    okz = dz1 <= 1e-12 and dzm <= 1e-12
    say(f"  집계 식 확인: 창 1개 글 z = ℓ 최대 차이 {dz1:.2g}, 창 {idx['m_train'][many]}개 글 z = ½ mean + ½ max 최대 차이 {dzm:.2g} -> {'맞음' if okz else '틀림'}")
    ok = ok7 and same and okz and meta["checks"]["R5_train"] and meta["checks"]["R6_weights"]
    say(f"== selftest 판정: R5 train 분할 {meta['checks']['R5_train']}, R6 가중치 {meta['checks']['R6_weights']}, R6 누수 (fit 로그 '맞음'), "
        f"R7 {ok7}, 조립 {same}, 집계 식 {okz} -> {'통과' if ok else '실패'} | {(time.time() - t0) / 60:.1f}분")
    if not ok:
        say(f"{FAIL}: selftest"); sys.exit(2)
    say(DONE_FMT.format("selftest"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "fit", "agg", "selftest"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--n", type=int, default=N_DEFAULT)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    say(f"### H5 {a.cmd} {' '.join(a.args)} 시작 {time.strftime('%F %T')} (pid {os.getpid()}, out {rel(out)})")
    try:
        if a.cmd == "prepare":
            cmd_prepare(int(a.args[0]), out, a.n)
        elif a.cmd == "fit":
            assert a.args[1] in ("0", "1", "2", "3", "4", "full")
            cmd_fit(int(a.args[0]), a.args[1], out)
        elif a.cmd == "agg":
            cmd_agg(out)
        elif a.cmd == "selftest":
            cmd_selftest(out)
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
