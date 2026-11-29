"""실험 11-H2 시뮬레이션용 재fit (design.md 8.1): centered_fit.py와 같은 계산에 fold별 가중치 W_f, 절편 b_f를 저장합니다.
산출물: out/v11/H2/sim/coef_fold<f>.npz (coef, intercept), out/v11/H2/sim/oof_cent_refit.npz. 원래 oof_cent.npz와 같은지 끝에 확인합니다.

(아래는 centered_fit.py의 설명)
실험 11-H2: 중심화(cent) n-gram 모델의 5-fold fit (CPU, 무거움). canon.py를 먼저 돌려야 합니다.

학습: train(fold 밖, prompt_id로 중심화) + 풀 중 남은 묶음의 행(prompt_canon으로 중심화). 피처는 기준선 n5000_bal과
같은 어휘(out/pool/cache_n5000/)의 [TF-IDF | 문체 27개]. TF-IDF 묶음 평균은 상위 k개로 자르고(canon.py가 고른 k),
문체 블록은 fold의 train 지문 통계로 만든 뒤 묶음 평균을 다 뺍니다. LinearSVC(C 0.1), train 가중치 12, 풀 행은
남은 풀 행으로 다시 계산한 라벨 균형 가중치. fold는 notebook_defs()의 cv_folds(기준선과 같음).
검증: 같은 모델로 검증 지문을 두 방식으로 중심화해 점수를 냅니다.
  oracle  prompt_id 묶음
  cluster train 2,699개 전체의 topic_clusters(거리 0.9) 묶음 (크기 < 6인 묶음의 지문은 평가에서 raw 점수를 씀)
행렬은 stack_blocks로 float64 CSR을 직접 채웁니다(중간 복사본 없음). 최대 메모리 약 1.5GB + 28B x 학습 행렬 nnz.

산출물: out/v11/H2/oof_cent.npz (oof_cluster, oof_oracle, fold_min, n_iter, nnz_fit, peak_anon_gb, k, ...)
사용: .venv/bin/python -I -W ignore analysis_v11/H2_centered_twins/centered_fit.py > analysis_v11/H2_centered_twins/logs/centered_fit.log
"""
import gc, json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "analysis_pool"))
import numpy as np
import scipy.sparse as sparse

from pool_oof import PeakMemory, csr_parts, load_cache, notebook_defs, require_memory, stack_blocks  # noqa: E402
from h2common import MIN_GROUP, OUT, dense_center, load_centered  # noqa: E402

TRAIN_WEIGHT = 12.0
SIM = HERE.parent.parent / "out" / "v11" / "H2" / "sim"
SMOKE = "--smoke" in sys.argv  # 코드 점검용: 풀 남은 행 앞 3,000개, fold 0만, 결과는 oof_cent_smoke.npz


def main():
    cm = json.loads((OUT / "canon_meta.json").read_text())
    need = 1.5 + 28 * cm["nnz_fit_max"] / 2**30 if not SMOKE else 2.0
    avail = require_memory(need, "H2 cent fit", wait_min=60)
    print(f"H2 cent fit: k = {cm['k']}, 남은 풀 행 {cm['pool_kept']:,}, 학습 행렬 nnz 최대 {cm['nnz_fit_max'] / 1e6:.1f}M | "
          f"예상 최대 메모리 {need:.2f}GB, 남은 메모리 {avail:.1f}GB", flush=True)
    peak, t0 = PeakMemory(), time.time()
    G = notebook_defs()
    y, K = G["y"], 18
    prompt = G["train"].prompt_id.values
    v4 = np.load(HERE.parent.parent / "analysis_v4" / "oof_v4.npz", allow_pickle=True)
    same_fold = all(np.array_equal(b, np.where(v4["fold"] == f)[0]) for f, (_, b) in enumerate(G["cv_folds"]))
    print(f"fold: notebook_defs()의 cv_folds (기준선 n5000_bal과 같은 함수) = analysis_v4 fold: {same_fold}, "
          f"검증 행 수 {[len(b) for _, b in G['cv_folds']]}", flush=True)
    assert same_fold
    meta, _, _, St, Sp, yp = load_cache(5000)
    nf = meta["n_features"]
    cl = np.load(OUT / "clusters.npy")
    TO = sparse.load_npz(OUT / "train_cent_oracle.npz").tocsr()
    TC = sparse.load_npz(OUT / "train_cent_cluster.npz").tocsr()
    PC = load_centered(str(OUT / "pool_cent"))
    pool_rows, pool_gid = np.load(OUT / "pool_rows.npy"), np.load(OUT / "pool_gid.npy")
    folds = G["cv_folds"]
    if SMOKE:
        s = 3000
        PC = (PC[0][:PC[2][s]], PC[1][:PC[2][s]], PC[2][:s + 1])
        pool_rows, pool_gid, folds = pool_rows[:s], pool_gid[:s], folds[:1]
        print(f"SMOKE: 풀 남은 행 앞 {s}개, fold 0만", flush=True)
    yk = yp[pool_rows]
    counts = np.bincount(yk, minlength=K)
    w_pool = (len(yk) / K / counts)[yk]
    _, cinv, csz = np.unique(cl, return_inverse=True, return_counts=True)
    n_c = csz[cinv]
    BA = G["balanced_accuracy_score"]
    oof_or, oof_cl = np.zeros((len(y), K)), np.zeros((len(y), K))
    fold_min, n_iter, nnz_fit = [], [], []
    for f, (a, b) in enumerate(folds):
        require_memory(need, f"H2 cent fit fold {f}", wait_min=30)
        t1 = time.time()
        stats = (St[a].mean(0), St[a].std(0) + 1e-6)  # 문체 표준화 통계는 fold의 train 지문으로만
        Zt = G["stylo_block"](St, stats).toarray()
        Zo = dense_center(Zt, prompt).astype(np.float32)
        Zc = dense_center(Zt, cl).astype(np.float32)
        Zp = dense_center(G["stylo_block"](Sp[pool_rows], stats).toarray(), pool_gid).astype(np.float32)
        X_fit = stack_blocks([(csr_parts(TO), sparse.csr_matrix(Zo[a]), a), (PC, sparse.csr_matrix(Zp))], nf)
        nnz_fit.append(int(X_fit.nnz))
        model = G["LinearSVC"](C=G["CFG"]["svc_c"])
        model.fit(X_fit, np.concatenate([y[a], yk]), sample_weight=np.concatenate([np.full(len(a), TRAIN_WEIGHT), w_pool]))
        del X_fit; gc.collect()
        SIM.mkdir(parents=True, exist_ok=True)
        np.savez(SIM / f"coef_fold{f}{'_smoke' if SMOKE else ''}.npz", coef=model.coef_, intercept=model.intercept_)
        oof_or[b] = model.decision_function(sparse.hstack([TO[b], sparse.csr_matrix(Zo[b])]).tocsr())
        oof_cl[b] = model.decision_function(sparse.hstack([TC[b], sparse.csr_matrix(Zc[b])]).tocsr())
        n_iter.append(int(np.max(model.n_iter_))); fold_min.append((time.time() - t1) / 60)
        m = n_c[b] >= MIN_GROUP
        print(f"  fold {f}: 학습 행 {len(a) + len(yk):,}, nnz {nnz_fit[-1] / 1e6:.1f}M | n-gram 단독 BA (cent 점수 argmax) "
              f"정답 묶음 {BA(y[b], oof_or[b].argmax(1)):.4f}, 군집 묶음(n_c >= 6인 {m.sum()}행) "
              f"{BA(y[b][m], oof_cl[b][m].argmax(1)):.4f} | 반복 {n_iter[-1]} | {fold_min[-1]:.1f}분, 지금까지 최대 메모리 {peak.anon:.1f}GB",
              flush=True)
        del model
    np.savez_compressed(SIM / ("oof_cent_refit_smoke.npz" if SMOKE else "oof_cent_refit.npz"), oof_oracle=oof_or, oof_cluster=oof_cl, k=cm["k"], pool_kept=len(yk),
                        fold_min=np.array(fold_min), n_iter=np.array(n_iter), nnz_fit=np.array(nnz_fit),
                        peak_anon_gb=peak.anon, need_gb=need, train_weight=TRAIN_WEIGHT)
    print(f"cent fit 끝: n-gram 단독 OOF BA (cent 점수 argmax, 모든 지문) 정답 {BA(y, oof_or.argmax(1)):.4f}, "
          f"군집 {BA(y, oof_cl.argmax(1)):.4f} | fit {sum(fold_min):.1f}분, 전체 {(time.time() - t0) / 60:.1f}분, "
          f"최대 메모리(RssAnon) {peak.anon:.2f}GB (예상 {need:.2f}GB)", flush=True)
    ref = np.load(OUT / ("oof_cent_smoke.npz" if SMOKE else "oof_cent.npz"))
    rows = np.concatenate([b for _, b in folds])
    for key, mine in (("oof_cluster", oof_cl), ("oof_oracle", oof_or)):
        dmax = float(np.abs(mine[rows] - ref[key][rows]).max())
        nd = int((mine[rows].argmax(1) != ref[key][rows].argmax(1)).sum())
        print(f"재현: {key} 원래 fit과 최대 차이 {dmax:.2e}, argmax가 다른 행 {nd}", flush=True)
    print("SIM_REFIT_DONE", flush=True)


if __name__ == "__main__":
    main()
