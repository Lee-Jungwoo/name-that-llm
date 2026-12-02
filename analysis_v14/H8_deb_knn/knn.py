"""실험 14-H8 kNN 분기 (design.md 1.2절 정의 그대로, CPU). 학습 없음, 결정적 계산.

입력 (out/v14/H8/emb/, Colab 임베딩 노트북 산출): pool_emb.npy (fp16 [Np x H]), pool_meta.npz (y), train_emb.npy, train_logits.npy, train_ids.npy,
      emb_times.json(있으면).
정의 (실행 전 고정):
  ẑ = (z − μ) / ‖z − μ‖, μ = 색인 풀 평균(쿼리도 같은 μ). 코사인 = ẑ 내적, 정확 검색(행렬곱).
  상위 k = 50, w_j = exp((s_j − s_max) / τ), τ = 0.05. q_c = Σ_{j ∈ 상위 k, y_j = c} w_j · (N / 18) / n_c (n_c = 색인의 라벨 c 행 수, N = 색인 행 수).
  p_c = 0.99 · q_c / Σq + 0.01 / 18, 분기 로짓 = log p_c. 색인은 풀만(train 넣지 않음).
출력 (out/v14/H8/knn/):
  ntl_knn_v14h8_oof.npz   oof [n x 18] = log p (주 분기), y, fold, ids
  ntl_s1h_v14h8_oof.npz   oof = Stage 1b 머리 로짓 (train_logits), y, fold, ids
  knn_nbrs.npz            idx [n x 200] (풀 행 번호, 유사도 내림차순), sim [n x 200], mu [H], pool_y, n_c
  knn_variants.npz        k·τ 격자 "k{k}_t{τ}" (τ "u" = 균등), KNN+T "knnT_k50_t0.05" (색인 = 풀 + 같은 fold 밖 train), R6용 "k1_t1e-06"
점검: R6 (k = 1, τ → 0이면 1순위 = 1위 이웃 라벨), E7 (GPU train 로짓 앞 32행 vs smoke CPU fp32 값, 최대 절대 차이 < 0.05).
메모리: 정규화한 풀 fp32 (230,950 x 1,024 약 0.95GB) + 쿼리 256행 묶음 유사도 (약 0.24GB) -> 3GB 안.

사용: .venv/bin/python -I -W ignore analysis_v14/H8_deb_knn/knn.py [--emb-dir out/v14/H8/emb] [--out-dir out/v14/H8/knn]
      [--e7 out/v14/H8/smoke/train32_cpu_logits.npy]
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "analysis_v12/H1_blend_w"))
from h1lib import LABELS, ROOT, bas, load_base  # noqa: E402

DONE, FAIL = "### H8 kNN 끝", "### H8 kNN 실패"
T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--emb-dir", default=str(ROOT / "out/v14/H8/emb"))
ap.add_argument("--out-dir", default=str(ROOT / "out/v14/H8/knn"))
ap.add_argument("--e7", default=str(ROOT / "out/v14/H8/smoke/train32_cpu_logits.npy"))
ap.add_argument("--qbatch", type=int, default=256)
args = ap.parse_args()
EMB, OUT = Path(args.emb_dir), Path(args.out_dir)
K = len(LABELS)
TOPN = 200
K_MAIN, TAU_MAIN = 50, 0.05  # 설계 1.2절 (실행 전 고정)
K_GRID, TAU_GRID = [10, 25, 50, 100, 200], [0.02, 0.05, 0.1, None]  # 7장 참고 (None = 균등)
E7_TOL = 0.05


def log(*a):
    print(*a, flush=True)


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def tkey(tau):
    return "u" if tau is None else f"{tau:g}"


def knn_logp(sim, lab, k, tau, n_c, N):
    """sim·lab: [n x m] 유사도 내림차순 이웃의 유사도와 라벨. 설계 1.2절 식."""
    s, l = sim[:, :k].astype(np.float64), lab[:, :k]
    w = np.ones_like(s) if tau is None else np.exp((s - s[:, :1]) / tau)
    w = w * (N / K) / n_c[l]
    q = np.zeros((len(s), K))
    np.add.at(q, (np.repeat(np.arange(len(s)), k), l.ravel()), w.ravel())
    p = 0.99 * q / q.sum(1, keepdims=True) + 0.01 / K
    return np.log(p)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log(f"== 0. 입력 {el()}")
    for f in ("pool_emb.npy", "pool_meta.npz", "train_emb.npy", "train_logits.npy", "train_ids.npy"):
        p = EMB / f
        log(f"  {p} | {p.stat().st_size:,}바이트 | 수정 시각 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(p.stat().st_mtime))}")
    tj = EMB / "emb_times.json"
    if tj.exists():
        T = json.load(open(tj))
        log(f"  emb_times.json 점검: " + json.dumps(T.get("checks", {}), ensure_ascii=False, default=float))
    pool_y = np.load(EMB / "pool_meta.npz")["y"].astype(np.int64)
    P = np.load(EMB / "pool_emb.npy")
    Q = np.load(EMB / "train_emb.npy").astype(np.float32)
    S1H = np.load(EMB / "train_logits.npy").astype(np.float32)
    tids = np.load(EMB / "train_ids.npy").astype(str)
    Np, H = P.shape
    n = len(Q)
    assert len(pool_y) == Np and Q.shape[1] == H and S1H.shape == (n, K) and len(tids) == n
    assert np.isfinite(P).all() and np.isfinite(Q).all() and np.isfinite(S1H).all(), "NaN/inf"
    D = load_base()
    pos = {i: j for j, i in enumerate(D["ids"].astype(str))}
    ix = np.array([pos[i] for i in tids])
    y, fold = D["y"][ix], D["fold"][ix]
    full = n == len(D["y"]) and (ix == np.arange(n)).all()
    log(f"  색인 풀 {Np:,}행 x {H}, 라벨 {len(np.unique(pool_y))}개 | train 쿼리 {n:,}행 (oof_v10 ids 순서와 같음 {full}) {el()}")

    # ------------------------------------------------------------ 정규화
    mu = np.zeros(H, np.float64)
    for i in range(0, Np, 20000):
        mu += P[i:i + 20000].astype(np.float64).sum(0)
    mu = (mu / Np).astype(np.float32)
    Pn = np.empty((Np, H), np.float32)
    for i in range(0, Np, 20000):
        x = P[i:i + 20000].astype(np.float32) - mu
        Pn[i:i + 20000] = x / np.linalg.norm(x, axis=1, keepdims=True)
    del P
    Qn = Q - mu
    Qn /= np.linalg.norm(Qn, axis=1, keepdims=True)
    log(f"  μ 노름 {np.linalg.norm(mu):.3f}, 풀 ‖z − μ‖ 정규화 끝 {el()}")

    # ------------------------------------------------------------ 정확 검색 (상위 200)
    top = min(TOPN, Np)
    IDX = np.zeros((n, top), np.int32)
    SIM = np.zeros((n, top), np.float32)
    for i in range(0, n, args.qbatch):
        s = Qn[i:i + args.qbatch] @ Pn.T
        part = np.argpartition(-s, top - 1, axis=1)[:, :top]
        ps = np.take_along_axis(s, part, 1)
        order = np.lexsort((part, -ps), axis=1)  # 유사도 내림차순, 같으면 행 번호 오름차순
        IDX[i:i + args.qbatch] = np.take_along_axis(part, order, 1)
        SIM[i:i + args.qbatch] = np.take_along_axis(ps, order, 1)
    log(f"  정확 검색 끝 (쿼리 {args.qbatch}행 묶음, 상위 {top}) {el()}")
    LAB = pool_y[IDX]
    n_c = np.bincount(pool_y, minlength=K).astype(np.float64)
    assert (n_c > 0).all(), "색인에 없는 라벨이 있습니다"

    # ------------------------------------------------------------ 주 분기
    oof = knn_logp(SIM, LAB, K_MAIN, TAU_MAIN, n_c, Np)
    log(f"\n== 1. kNN 주 분기 (k {K_MAIN}, τ {TAU_MAIN}, 라벨 균형, 풀만 색인)")
    log(f"  kNN 단독 BA {bas(y, oof.argmax(1)):.4f} | fold별 " + " / ".join(f"{bas(y[fold == k], oof[fold == k].argmax(1)):.4f}" for k in range(5) if (fold == k).any()))
    log(f"  S1H(Stage 1b 머리) 단독 BA {bas(y, S1H.argmax(1)):.4f} (E3 기대 0.5706) | 1위 이웃 라벨 정답률 {np.mean(LAB[:, 0] == y):.4f}")
    np.savez(OUT / "ntl_knn_v14h8_oof.npz", oof=oof.astype(np.float32), y=y, fold=fold, ids=tids.astype("U"))
    np.savez(OUT / "ntl_s1h_v14h8_oof.npz", oof=S1H, y=y, fold=fold, ids=tids.astype("U"))
    np.savez(OUT / "knn_nbrs.npz", idx=IDX, sim=SIM, mu=mu, pool_y=pool_y.astype(np.int16), n_c=n_c)

    # ------------------------------------------------------------ R6
    r6p = knn_logp(SIM, LAB, 1, 1e-6, n_c, Np).argmax(1)
    r6 = int((r6p != LAB[:, 0]).sum())
    r6b = int((knn_logp(SIM, LAB, min(50, top), 1e-6, n_c, Np).argmax(1) != LAB[:, 0]).sum())
    ties = int((SIM[:, 0] == SIM[:, 1]).sum()) if top > 1 else 0
    log(f"\n== 2. R6 kNN 계산 점검: k = 1, τ = 1e-6에서 1순위 ≠ 1위 이웃 라벨인 행 {r6}개 (기대 0) -> {'맞음' if r6 == 0 else '틀림'} "
        f"| 참고 k = 50, τ = 1e-6: {r6b}개 (1위 유사도 동점 행 {ties}개)")

    # ------------------------------------------------------------ 격자, KNN+T
    V = {"k1_t1e-06": knn_logp(SIM, LAB, 1, 1e-6, n_c, Np)}
    log(f"\n== 3. 참고 격자 (판정 안 함): kNN 단독 BA, 풀만 색인 {el()}")
    log("  k \\ τ   " + "  ".join(f"{tkey(t):>7s}" for t in TAU_GRID))
    for k in K_GRID:
        kk = min(k, top)
        row = []
        for t in TAU_GRID:
            v = V[f"k{k}_t{tkey(t)}"] = knn_logp(SIM, LAB, kk, t, n_c, Np)
            row.append(f"{bas(y, v.argmax(1)):7.4f}")
        log(f"  {k:5d}   " + "  ".join(row))
    # KNN+T: 색인 = 풀 + 쿼리와 다른 fold의 train 행 (같은 Stage 1b 임베딩, 같은 μ)
    St = Qn @ Qn.T
    kT = np.zeros((n, K))
    for f in np.unique(fold):
        qi = np.where(fold == f)[0]
        ti = np.where(fold != f)[0]
        nc_f = n_c + np.bincount(y[ti], minlength=K)
        sim_c = np.concatenate([SIM[qi], St[np.ix_(qi, ti)].astype(np.float32)], 1)
        lab_c = np.concatenate([LAB[qi], np.broadcast_to(y[ti], (len(qi), len(ti)))], 1)
        o = np.argsort(-sim_c, axis=1, kind="stable")[:, :top]
        kT[qi] = knn_logp(np.take_along_axis(sim_c, o, 1), np.take_along_axis(lab_c, o, 1), min(K_MAIN, top), TAU_MAIN, nc_f, Np + len(ti))
    V["knnT_k50_t0.05"] = kT
    log(f"  KNN+T (색인 = 풀 + 같은 fold 밖 train, k {K_MAIN}, τ {TAU_MAIN}) 단독 BA {bas(y, kT.argmax(1)):.4f}")
    np.savez(OUT / "knn_variants.npz", **{k: v.astype(np.float32) for k, v in V.items()}, y=y, fold=fold, ids=tids.astype("U"))
    assert np.allclose(V[f"k{K_MAIN}_t{tkey(TAU_MAIN)}"], oof)

    # ------------------------------------------------------------ E7
    e7_ok = None
    p7 = Path(args.e7)
    if p7.exists():
        c = np.load(p7)
        cid = np.load(p7.parent / "train32_cpu_ids.npy").astype(str)
        assert (cid == tids[:len(cid)]).all(), "E7: train 앞 32행 ids가 다릅니다"
        d = float(np.abs(S1H[:len(c)] - c).max())
        e7_ok = d < E7_TOL
        dz = ""
        pz = p7.parent / "train32_cpu_emb.npy"
        if pz.exists():
            dz = f", z 최대 절대 차이 {float(np.abs(Q[:len(c)] - np.load(pz)).max()):.5f}"
        log(f"\n== 4. E7 CPU 교차 점검: GPU train 머리 로짓 앞 {len(c)}행 vs CPU fp32 ({p7}) 최대 절대 차이 {d:.5f} (허용 < {E7_TOL}){dz} "
            f"| 1순위 같음 {int((S1H[:len(c)].argmax(1) == c.argmax(1)).sum())}/{len(c)} -> {'맞음' if e7_ok else '틀림'}")
    else:
        log(f"\n== 4. E7: {p7} 없음 (smoke (나)를 먼저 돌려야 함)")
    log(f"\n== 점검 요약: R6 {'맞음' if r6 == 0 else '틀림'}, E7 {'없음' if e7_ok is None else '맞음' if e7_ok else '틀림'} | 출력 {OUT}")
    if r6 != 0:
        log(f"{FAIL}: R6 어긋남")
        sys.exit(2)
    log(f"{DONE} {el()}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
