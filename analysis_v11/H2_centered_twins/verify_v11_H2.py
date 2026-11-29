"""name_that_llm_v11_H2.ipynb를 커널에 올리기 전에 로컬 CPU에서 점검합니다 (GPU·제출 없음). analysis_v8/verify_v8.py 방식.

  unit   (가벼움) 노트북 3-1 셀의 함수가 실험 코드(h2common.center_matrix, dense_center, pool_oof.stack_blocks)와
         비트 단위로 같은 행렬을 내는지 train 행렬로 확인
  full   (무거움) 노트북의 설정·데이터·문장부호 그림·검증·n-gram·3-1 셀을 그대로 실행(LoRA·DeBERTa 끔)하고
           1. raw OOF = out/pool/ngram_oof_n5000_bal.npz: 최대 차이, argmax가 다른 행
           2. cent OOF = out/v11/H2/oof_cent.npz의 oof_cluster: 최대 차이, argmax가 다른 행
           3. Twins L_tw = 실험 계산(centered_eval.py와 같은 온도·섞기): 최대 차이, argmax가 다른 행
           4. 가짜 test: fold 0 검증 지문 540개(프롬프트 30개)를 test처럼 넣어, 노트북 test 경로(twins_scores, 그 540개로
              다시 만든 군집)와 실험 코드로 같은 계산을 한 값을 비교. 군집이 실험(2,699개 전체 군집)과 같은 지문은
              실험 oof_cluster와도 비교
           5. 저장된 LoRA·DeBERTa OOF(analysis_v10/oof_v10.npz)를 넣고 5장 이후 셀(블렌드, 게이트, 중심화, Sinkhorn, 제출)을
              실제 test.csv 3행으로 실행. 게이트 뒤 BA(기대 0.6401), test 파이프라인 M3(게이트 + 중심화 0.5, train 군집,
              Sinkhorn 없이; 기대 0.6620)
fold는 로컬 scikit-learn의 분할이 커널과 달라서 analysis_v4/oof_v4.npz의 fold(= Kaggle 커널의 분할)로 바꿉니다.
메모리(full): raw n-gram이 노트북 방식이라 약 9GB(첫 실행 실측 최대 RSS 8.7GB). full은 3-1 셀 직후 fit 결과를 out/v11/H2/local/에
저장하므로, 그 뒤가 실패하면 post로 fit 없이 점검만 다시 합니다.

사용: .venv/bin/python -I -W ignore analysis_v11/H2_centered_twins/verify_v11_H2.py unit
      .venv/bin/python -I -W ignore analysis_v11/H2_centered_twins/verify_v11_H2.py full > analysis_v11/H2_centered_twins/logs/verify_full.log 2>&1
      .venv/bin/python -I -W ignore analysis_v11/H2_centered_twins/verify_v11_H2.py post   # full이 저장한 fit 결과로 점검만 (fit 없음)
"""
import gc, json, os, sys, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "analysis_pool"))
NB = ROOT / "name_that_llm_v11_H2.ipynb"
WORK = ROOT / "out" / "v11" / "H2" / "local"
EST_GB, MARGIN_GB, ABORT_GB = 9.0, 2.0, 1.5
TW_PREFIX = "# v11-H2: 프롬프트 중심화 피처 n-gram"


def code_cells(path=NB):
    nb = json.load(open(path, encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def find(cells, prefix):
    return next(s for s in cells if s.startswith(prefix))


def mem_available_gb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 2**20
    return float("inf")


class MemoryWatch(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.anon, self.min_avail = 0.0, float("inf")
        self.start()

    def run(self):
        while True:
            for line in open("/proc/self/status"):
                if line.startswith("RssAnon"):
                    self.anon = max(self.anon, int(line.split()[1]) / 2**20)
            avail = mem_available_gb()
            self.min_avail = min(self.min_avail, avail)
            if avail < ABORT_GB:
                print(f"중단: MemAvailable {avail:.1f}GB < {ABORT_GB}GB (이 프로세스 RssAnon {self.anon:.1f}GB)", flush=True)
                os._exit(4)
            time.sleep(1)


def diff(a, b):
    import numpy as np
    return f"최대 차이 {np.abs(a - b).max():.2e}, argmax가 다른 행 {int((a.argmax(1) != b.argmax(1)).sum())} / {len(a)}"


def unit():
    import numpy as np
    import scipy.sparse as sparse
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.feature_extraction.text import TfidfVectorizer
    import h2common as H
    from pool_oof import stack_blocks
    tw = find(code_cells(), TW_PREFIX).split("ng_twins = bool(")[0]
    G = dict(np=np, sparse=sparse, pd=None, TfidfVectorizer=TfidfVectorizer, AgglomerativeClustering=AgglomerativeClustering)
    exec(tw, G)
    X = sparse.load_npz(ROOT / "out/pool/cache_n5000/X_train.npz").tocsr()
    pid = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)["prompt_id"]
    gs = H.groups_of(pid)
    assert all(np.array_equal(a, b) for a, b in zip(gs, G["twins_groups"](pid)))
    d, i, p = H.center_matrix((X.data, X.indices, X.indptr), gs, 2000)
    ref = sparse.csr_matrix((d, i, p), shape=X.shape)[np.argsort(np.concatenate(gs))]
    got = G["twins_center"](X, G["twins_groups"](pid), 2000)
    same = np.array_equal(ref.indptr, got.indptr) and np.array_equal(ref.indices, got.indices) and np.array_equal(ref.data, got.data)
    print(f"unit: train prompt_id 중심화(k 2000) 노트북 함수 = 실험 함수 (비트 단위): {same}, nnz {got.nnz:,}")
    Xs = X.copy(); Xs.indices = Xs.indices.copy()
    perm_ok = True  # 행 안 원소 순서가 달라도(노트북의 풀 행렬은 정렬 안 됨) 결과가 같은지
    rng = np.random.default_rng(0)
    for r in range(Xs.shape[0]):
        s, e = Xs.indptr[r], Xs.indptr[r + 1]
        o = rng.permutation(e - s) + s
        Xs.indices[s:e], Xs.data[s:e] = X.indices[o], X.data[o]
    got2 = G["twins_center"](Xs, G["twins_groups"](pid)[:20], 2000, original_order=False)
    d, i, p = H.center_matrix((X.data, X.indices, X.indptr), gs[:20], 2000)
    perm_ok = np.array_equal(got2.data, d.astype(np.float32)) and np.array_equal(got2.indices, i) and np.array_equal(got2.indptr, p)
    print(f"unit: 행 안 순서를 섞은 입력에서도 같은가: {perm_ok}")
    Z = rng.normal(size=(X.shape[0], 27)).astype(np.float32)
    dz = np.array_equal(G["twins_dense_center"](Z, pid), H.dense_center(Z, pid))
    Zc = sparse.csr_matrix(Z[:500])
    a = np.arange(500)
    st = np.array_equal(G["twins_stack"]([((got.data, got.indices, got.indptr), Zc, a)], X.shape[1]).toarray()[:, -27:],
                        stack_blocks([((got.data, got.indices, got.indptr), Zc, a)], X.shape[1]).toarray()[:, -27:])
    A = G["twins_stack"]([((got.data, got.indices, got.indptr), Zc, a)], X.shape[1])
    B = stack_blocks([((got.data, got.indices, got.indptr), Zc, a)], X.shape[1])
    st = np.array_equal(A.indptr, B.indptr) and np.array_equal(A.indices, B.indices) and np.array_equal(A.data, B.data)
    print(f"unit: dense_center 같음 {dz}, 행렬 조립(twins_stack = stack_blocks) 같음 {st}")
    assert same and perm_ok and dz and st
    print("UNIT_OK")


def setup(cells):
    import matplotlib
    matplotlib.use("Agg")
    import numpy as np
    os.environ.setdefault("NTL_INPUT", str(ROOT / "data"))
    WORK.mkdir(parents=True, exist_ok=True)
    os.environ["NTL_WORK"] = str(WORK)
    os.environ["NTL_CFG"] = json.dumps({"use_lora": False, "use_deberta": False})
    G = {"__name__": "ntl"}
    for prefix in ("import gc, glob", "COMP = locate_competition_dir()", "plt.rcParams.update", "cv_folds = "):
        exec(find(cells, prefix), G)
    cfg = G["CFG"]
    print("CFG:", {k: cfg[k] for k in ("ngram_pool_per_label", "ngram_pool_balance", "ngram_train_weights", "stylo_alpha", "svc_c",
                                       "ngram_twins", "twins_beta", "twins_k", "twins_min_group", "blend3", "center_strength")})
    print(f"Open Pool 열: {list(G['pool'].columns)}")
    v4 = np.load(ROOT / "analysis_v4" / "oof_v4.npz", allow_pickle=True)
    assert (v4["y"] == G["y"]).all() and (v4["prompt_id"] == G["train"].prompt_id.values).all()
    same = all((v4["fold"][b] == k).all() for k, (_, b) in enumerate(G["cv_folds"]))
    G["cv_folds"] = [(np.where(v4["fold"] != k)[0], np.where(v4["fold"] == k)[0]) for k in range(cfg["n_folds"])]
    print(f"fold: 커널 분할(oof_v4.npz)로 바꿈. 로컬 StratifiedGroupKFold 분할과 같은가: {same}", flush=True)
    return G, v4


CKPT = WORK / "verify_ckpt.npz"
MODEL0 = WORK / "verify_model0.pkl"
CK_KEYS = ("oof_ng_raw", "ng_test_raw", "oof_cent", "ng_test_cent", "oof_ng", "ng_test", "oof_mask", "test_mask",
           "tw_clusters", "test_clusters", "T_RAW", "T_CENT", "ngram_w")


def full():
    """노트북 셀을 실행(raw·cent fit 약 50분)하고, 결과를 out/v11/H2/local/에 저장한 뒤 점검."""
    import pickle
    import numpy as np
    avail = mem_available_gb()
    if avail < EST_GB + MARGIN_GB:
        print(f"시작하지 않음: 예상 최대 메모리 {EST_GB}GB + 여유 {MARGIN_GB}GB > MemAvailable {avail:.1f}GB")
        sys.exit(3)
    print(f"예상 최대 메모리 {EST_GB}GB, MemAvailable {avail:.1f}GB", flush=True)
    watch, t0 = MemoryWatch(), time.time()
    cells = code_cells()
    G, v4 = setup(cells)
    exec(find(cells, "FUNCTION_WORDS"), G)  # raw n-gram: 5-fold OOF + train 전체 fit
    t_raw = time.time()
    print(f"-- raw n-gram 셀 {(t_raw - t0) / 60:.1f}분, 최대 메모리 {watch.anon:.1f}GB", flush=True)
    tw = find(cells, TW_PREFIX)
    defs, rest = tw.split("ng_twins = bool(")
    exec(defs, G)
    inner, kept = G["twins_fit"], []

    def wrapped(idx, w):
        m, Zt = inner(idx, w)
        if not kept:
            kept.append(m)  # fold 0 모델만 붙잡아 둠 (가짜 test 점검용)
        return m, Zt

    G["twins_fit"] = wrapped
    exec("ng_twins = bool(" + rest, G)  # 3-1 셀 (노트북 그대로)
    t_cent = time.time()
    assert G["ng_twins"]
    np.savez(CKPT, **{k: G[k] for k in CK_KEYS})
    pickle.dump(kept[0], open(MODEL0, "wb"))
    print(f"-- 3-1 셀 {(t_cent - t_raw) / 60:.1f}분, 최대 메모리 {watch.anon:.1f}GB | fit 결과 저장: {CKPT.relative_to(ROOT)}, "
          f"{MODEL0.relative_to(ROOT)} (뒷부분만 다시 돌릴 때: verify_v11_H2.py post)", flush=True)
    model0 = kept.pop()
    checks(G, cells, model0, watch, t0, f"raw n-gram {(t_raw - t0) / 60:.1f}분, 3-1 셀 {(t_cent - t_raw) / 60:.1f}분")


def post():
    """full이 저장한 fit 결과로 점검만 다시 합니다(벡터화 약 6분, fit 없음)."""
    import pickle
    import numpy as np
    watch, t0 = MemoryWatch(), time.time()
    cells = code_cells()
    G, v4 = setup(cells)
    part1 = find(cells, "FUNCTION_WORDS").split("NG_RNG_STATE = ")[0]
    exec(part1, G)  # 표본 추출, 벡터화, 문체 피처, 함수 정의 (fit 전까지)
    ck = np.load(CKPT)
    for k in CK_KEYS:
        G[k] = ck[k].item() if ck[k].ndim == 0 else ck[k]
    exec(find(cells, TW_PREFIX).split("ng_twins = bool(")[0], G)
    G["ng_twins"] = True
    print(f"-- post: {CKPT.relative_to(ROOT)}의 fit 결과를 씀 (저장 시각 {time.ctime(CKPT.stat().st_mtime)}) | {(time.time() - t0) / 60:.1f}분", flush=True)
    checks(G, cells, pickle.load(open(MODEL0, "rb")), watch, t0, "fit 없음 (post)")


def checks(G, cells, model0, watch, t0, timing):
    import numpy as np
    import scipy.sparse as sparse
    from sklearn.metrics import balanced_accuracy_score as bas
    import h2common as H
    y = G["y"]
    base = np.load(ROOT / "out/pool/ngram_oof_n5000_bal.npz")["oof_ng"]
    print(f"\n== 1. raw OOF 대 실험 n5000_bal: {diff(G['oof_ng_raw'], base)} | BA {bas(y, G['oof_ng_raw'].argmax(1)):.4f} "
          f"(실험 {bas(y, base.argmax(1)):.4f})", flush=True)
    cz = np.load(ROOT / "out/v11/H2/oof_cent.npz")
    oc = cz["oof_cluster"]
    m = G["oof_mask"]
    print(f"== 2. cent OOF 대 실험 oof_cluster: 전체 {diff(G['oof_cent'], oc)} | 묶음 크기 >= 6인 {m.sum()}행: {diff(G['oof_cent'][m], oc[m])}", flush=True)
    cl_exp = np.load(ROOT / "out/v11/H2/clusters.npy")
    print(f"   train 군집이 실험(out/v11/H2/clusters.npy)과 같은가: {np.array_equal(G['tw_clusters'], cl_exp)}")
    E = H.Eval()
    L_raw = E.lsm(base, E.best_t(base))
    L_c = E.lsm(oc, E.best_t(oc, np.where(m)[0]))
    L_exp = np.where(m[:, None], 0.5 * L_raw + 0.5 * L_c, L_raw)
    print(f"== 3. Twins L_tw 대 실험 계산: {diff(G['oof_ng'], L_exp)} | n-gram 단독 BA {bas(y, G['oof_ng'].argmax(1)):.4f} "
          f"(실험 0.5438) | 온도 {G['T_RAW']} / {G['T_CENT']}", flush=True)

    # 4. 가짜 test
    b0 = G["cv_folds"][0][1]
    texts = G["train"].text.values[b0].tolist()
    cl_f = G["topic_clusters"](texts, G["CFG"]["cluster_distance"])
    Xb, Sb = G["X_train"][b0], G["S_train"][b0]
    nb_s, nc = G["twins_scores"](model0, Xb, Sb, cl_f)
    gs = H.groups_of(cl_f)
    d, i, p = H.center_matrix((Xb.data, Xb.indices, Xb.indptr), gs, 2000)
    C = sparse.csr_matrix((d, i, p), shape=Xb.shape)[np.argsort(np.concatenate(gs))]
    Zc = H.dense_center(G["stylo_block"](Sb, model0.stylo_stats).toarray(), cl_f).astype(np.float32)
    ex_s = model0.decision_function(sparse.hstack([C, sparse.csr_matrix(Zc)]).tocsr())
    mem_f = {c: frozenset(b0[cl_f == c]) for c in np.unique(cl_f)}
    mem_e = {c: frozenset(np.where(cl_exp == c)[0]) for c in np.unique(cl_exp)}
    same_rows = np.array([mem_f[cl_f[j]] == mem_e[cl_exp[r]] for j, r in enumerate(b0)])
    print(f"== 4. 가짜 test (fold 0 검증 {len(b0)}개, 프롬프트 {len(np.unique(G['train'].prompt_id.values[b0]))}개): 그 540개로 만든 군집 "
          f"{len(np.unique(cl_f))}개, cent를 쓸 지문(묶음 크기 >= 6) {(nc >= 6).sum()}")
    print(f"   노트북 test 경로 대 실험 코드(같은 군집·같은 모델): {diff(nb_s, ex_s)}")
    print(f"   군집 구성원이 실험(2,699개 군집)과 같은 지문 {same_rows.sum()}개: 실험 oof_cluster와 {diff(nb_s[same_rows], oc[b0][same_rows])}", flush=True)
    del model0; gc.collect()

    # 5. 5장 이후 (실제 test.csv 3행)
    z = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
    assert (z["ids"] == G["train"].id.astype(str).values).all()
    G["lora_oof"], G["deb_oof"] = z["lora_logits"], z["deb_logits"]
    G["lora_test"], G["deb_test"] = G["lora_oof"][:3], G["deb_oof"][:3]  # 자리 채움 (GPU 없음). test 쪽 출력은 의미 없음
    G["holdout_idx"] = G["cv_folds"][0][1]
    print("\n== 5. 5장 이후: 실제 test.csv 3행 (LoRA·DeBERTa 테스트 로짓은 자리 채움)", flush=True)
    for prefix in ("import itertools", "from scipy.special import log_softmax"):
        exec(find(cells, prefix), G)
    gate_ba = bas(y, G["eval_lp"].argmax(1))
    for prefix in ("pred_eval = ", "def topic_clusters", "def sinkhorn_balance", "submission = pd.DataFrame"):
        exec(find(cells, prefix), G)
    m3 = bas(y, G["center_by_cluster"](G["eval_lp"], G["tw_clusters"], G["CFG"]["center_strength"]).argmax(1))
    print(f"\n   게이트 뒤 OOF BA {gate_ba:.4f} (실험 Twins β 0.5 M2 0.6401) | test 파이프라인 M3(게이트 + 중심화 0.5, train 군집, Sinkhorn 없음) "
          f"{m3:.4f} (실험 0.6620)")
    print(f"   submission {G['submission'].shape}, 3행 test의 cent를 쓴 지문 {int(G['test_mask'].sum())} / 3 | 저장: "
          f"{sorted(p.name for p in WORK.iterdir())}")
    print(f"\n총 {(time.time() - t0) / 60:.1f}분 ({timing}), 최대 메모리(RssAnon) {watch.anon:.1f}GB, MemAvailable 최소 {watch.min_avail:.1f}GB")
    print("VERIFY_H2_DONE", flush=True)


if __name__ == "__main__":
    {"unit": unit, "full": full, "post": post}[sys.argv[1]]()
