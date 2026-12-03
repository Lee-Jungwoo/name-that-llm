"""실험 14-H37 S2 기준 계산 (CPU, 수 초). 설계 design.md 1.2절·3.2절 숫자의 출처입니다.

1) Stage 1b DeBERTa 특징(v14-H8 산출 out/v14/H8/emb/train_emb.npy, H4 Stage 1b 가중치의 풀링 벡터 z)의 fold 0 표현 진단:
   D1 = 평균 cos(같은 라벨·다른 프롬프트), D2 = 평균 cos(다른 라벨·같은 프롬프트), gap = D2 − D1 (v14-H14 h14_cos_gap 식),
   NN = 다른 프롬프트 행 중 cos 최근접 행의 라벨이 같은 비율 (v14-H26 정의, 우연 29/522 = 0.0556).
   원 특징(L2 정규화)과 fold 0 평균을 뺀 특징 둘 다.
2) 설계 3.2절 PK 샘플러(P 4 라벨 × K 4 프롬프트, 한 배치 안 프롬프트 모두 다름)를 fold 0 학습 행(2,159)에 돌려
   epoch마다 배치 수·크기 분포·같은 프롬프트 쌍 수(0이어야 함)를 냅니다. 시드 42·1042(+epoch 0, 1).
사용: .venv/bin/python -I analysis_v14/H37_xp_supcon/s2_ref.py
"""
import hashlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EMB = ROOT / "out/v14/H8/emb/train_emb.npy"
EMB_IDS = ROOT / "out/v14/H8/emb/train_ids.npy"
OOF4 = ROOT / "analysis_v4/oof_v4.npz"
DEB = ROOT / "out/v11/H4/ntl_deb_v11h4_oof.npz"


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def diag(F, prompt, label):
    u = F.astype(np.float64)
    u = u / np.clip(np.linalg.norm(u, axis=1, keepdims=True), 1e-12, None)
    c = u @ u.T
    sp, sl = prompt[:, None] == prompt[None, :], label[:, None] == label[None, :]
    d2, d1 = float(c[sp & ~sl].mean()), float(c[sl & ~sp].mean())
    cc = c.copy()
    cc[sp] = -np.inf  # 같은 프롬프트(자기 자신 포함) 제외
    nn = float((label[cc.argmax(1)] == label).mean())
    return d1, d2, d2 - d1, nn


def pk_batches(rows, label, prompt, seed, P=4, K=4):
    """설계 3.2절 샘플러 (S3가 그대로 옮김)."""
    rng = np.random.default_rng([37, seed])
    chunks = []
    for k in range(18):
        r = rng.permutation(rows[label[rows] == k])
        chunks += [r[i:i + K] for i in range(0, len(r), K)]
    pool = [chunks[i] for i in rng.permutation(len(chunks))]
    batches = []
    while pool:
        b = [pool.pop(0)]
        labs, prs = {int(label[b[0][0]])}, set(prompt[b[0]].tolist())
        j = 0
        while len(b) < P and j < len(pool):
            c = pool[j]
            if int(label[c[0]]) not in labs and not (set(prompt[c].tolist()) & prs):
                b.append(pool.pop(j))
                labs.add(int(label[c[0]]))
                prs |= set(prompt[c].tolist())
            else:
                j += 1
        batches.append(np.concatenate(b))
    return batches


def main():
    v = np.load(OOF4, allow_pickle=True)
    d = np.load(DEB, allow_pickle=True)
    y, fold, prompt = v["y"], v["fold"], np.asarray(v["prompt_id"])
    ids = np.load(EMB_IDS, allow_pickle=True)
    assert (ids == d["ids"]).all() and (d["y"] == y).all() and (d["fold"] == fold).all()
    print(f"md5 train_emb {md5(EMB)} | oof_v4 {md5(OOF4)} | deb_v11h4_oof {md5(DEB)}")
    print(f"fold 행 수 {np.bincount(fold).tolist()} | 프롬프트 {len(set(prompt))}개")

    print("\n== 1. Stage 1b 특징 fold 0 표현 진단 (540행) ==")
    E = np.load(EMB)
    b = fold == 0
    for name, F in (("원 특징", E[b]), ("fold 0 평균 뺌", E[b] - E[b].mean(0))):
        d1, d2, gap, nn = diag(F, prompt[b], y[b])
        print(f"  {name}: D1 같은 모델·다른 프롬프트 cos {d1:.4f} | D2 다른 모델·같은 프롬프트 cos {d2:.4f} | "
              f"gap(D2 − D1) {gap:+.4f} | NN 같은 모델 최근접 {nn:.4f} (우연 {29 / 522:.4f})")
    for f in range(1, 5):
        bf = fold == f
        d1, d2, gap, nn = diag(E[bf], prompt[bf], y[bf])
        print(f"  (참고) fold {f} 원 특징: D1 {d1:.4f} | D2 {d2:.4f} | gap {gap:+.4f} | NN {nn:.4f}")

    print("\n== 2. PK 샘플러 (fold 0 학습 행) ==")
    rows = np.where(fold != 0)[0]
    print(f"  학습 행 {len(rows)} | 라벨별 {np.bincount(y[rows], minlength=18).tolist()}")
    for seed in (42, 43, 1042, 1043):
        bs = pk_batches(rows, y, prompt, seed)
        sizes = np.array([len(x) for x in bs])
        allr = np.concatenate(bs)
        same_p = sum(int((prompt[x][:, None] == prompt[x][None, :]).sum() - len(x)) for x in bs)
        n_lab = np.array([len(set(y[x].tolist())) for x in bs])
        print(f"  seed {seed}: 배치 {len(bs)}개 | 크기 16: {(sizes == 16).sum()}, 그 밖 {sorted(sizes[sizes != 16].tolist())} | "
              f"행 {len(allr)} (중복 {len(allr) - len(set(allr.tolist()))}) | 같은 프롬프트 쌍 {same_p} | "
              f"라벨 수 4인 배치 {(n_lab == 4).sum()}")
    print("\n### S2 기준 계산 끝")


if __name__ == "__main__":
    main()
