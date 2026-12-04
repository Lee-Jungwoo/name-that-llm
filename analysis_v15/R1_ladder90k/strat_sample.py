"""재는 일 v15-R1 (가): Stage 1 표본 규칙 "strat" (라벨 층화 무작위 n행). 커널 실행 사본에 이 파일의 strat_counts·strat_sample을 그대로 넣습니다.

규칙 (design.md 2.2절, 실행 전 고정):
- 대상: 예산 B(v9)와 같은 230,950행. Open Pool 고정판(md5 10d1c13b5a9f9a8c3c2cf64a1d4508b8)에서 train과 같은 지문을 빼고(노트북 셀 10),
  출처의 프롬프트 id가 train prompt_id와 같은 86행을 뺀 것(lora_drop_train_prompt_ids).
- 라벨 k의 몫 n_k = n × N_k / N 을 내림하고, 남는 행은 소수 부분이 큰 라벨부터 하나씩 더합니다(동률이면 LABELS 순서). 합은 정확히 n.
- 라벨 안에서는 균등 무작위 비복원 추출. 난수는 np.random.default_rng(seed) 하나를 LABELS 순서로 씁니다.
- 뽑은 행은 풀에서의 원래 순서(행 번호 오름차순)로 둡니다.
직접 실행하면 로컬 고정판으로 표본을 만들어 라벨별 수와 행 지문 md5의 요약을 출력합니다(커널 로그의 같은 줄과 비교).

사용: .venv/bin/python -I analysis_v15/R1_ladder90k/strat_sample.py [--n 90000] [--seed 42]
"""
import numpy as np


def strat_counts(counts, n):
    """라벨별 풀 행 수 counts(길이 K)를 비율대로 n행에 나눕니다(최대 잔여법). 합은 n."""
    counts = np.asarray(counts, dtype=np.int64)
    assert 0 < n <= counts.sum(), (n, int(counts.sum()))
    exact = n * counts / counts.sum()
    base = np.floor(exact).astype(np.int64)
    rest = int(n - base.sum())
    order = np.argsort(-(exact - base), kind="stable")  # 소수 부분이 큰 순, 동률이면 라벨 번호 순
    base[order[:rest]] += 1
    assert base.sum() == n and (base <= counts).all()
    return base


def strat_sample(labels, n, seed, n_labels):
    """labels: 풀 행의 라벨 번호 배열. 돌려주는 값: 뽑은 행 번호(오름차순), 라벨별 뽑은 수."""
    labels = np.asarray(labels)
    counts = np.bincount(labels, minlength=n_labels)
    take = strat_counts(counts, n)
    rng = np.random.default_rng(seed)
    picks = []
    for k in range(n_labels):
        rows = np.where(labels == k)[0]
        picks.append(rows[rng.choice(len(rows), int(take[k]), replace=False)])
    return np.sort(np.concatenate(picks)), take


if __name__ == "__main__":
    import argparse, hashlib, re
    from pathlib import Path
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=90000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    ROOT = Path(__file__).resolve().parents[2]
    LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
              "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
              "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
              "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
    L2I = {l: i for i, l in enumerate(LABELS)}
    pp = ROOT / "data/open-pool/ntl_open_pool.parquet"
    print("풀:", pp, "md5", hashlib.md5(pp.read_bytes()).hexdigest())
    train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
    train["text"] = train["text"].astype(str)
    pool = pd.read_parquet(pp, columns=["text", "model", "match_weight", "prompt_group"])
    pool = pool[pool.model.isin(LABELS)].reset_index(drop=True)
    norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()  # 노트북 셀 10과 같음
    pool = pool[~pool.text.map(norm).isin(set(train.text.map(norm)))].reset_index(drop=True)
    tail = pool.prompt_group.fillna("").astype(str).str.split(":").str[-1]
    drop = tail.isin(set(train.prompt_id.astype(str)))
    lp = pool[~drop.values].reset_index(drop=True)
    print(f"풀 {len(pool):,}행 → 프롬프트 id 겹침 {int(drop.sum())}행 뺌 → {len(lp):,}행")
    yl = lp.model.map(L2I).values
    idx, take = strat_sample(yl, a.n, a.seed, len(LABELS))
    s = lp.iloc[idx]
    ys = yl[idx]
    c = np.bincount(ys, minlength=len(LABELS))
    w = (len(ys) / (c > 0).sum() / np.maximum(c, 1))[ys]
    full_c = np.bincount(yl, minlength=len(LABELS))
    print(f"표본 {len(s):,}행 (seed {a.seed}) | 라벨별: " + ", ".join(f"{LABELS[k]} {c[k]:,}/{full_c[k]:,}" for k in range(len(LABELS))))
    print(f"라벨 균형 가중치: 최소 {w.min():.3f} / 최대 {w.max():.3f} / 평균 {w.mean():.3f}")
    h = hashlib.md5("".join(hashlib.md5(t.encode()).hexdigest() for t in s.text).encode()).hexdigest()
    print(f"행 번호 합 {int(idx.sum())} | 첫 5개 {idx[:5].tolist()} | 지문 md5의 md5 {h}")
    mw = lp.match_weight.fillna(0).values
    print(f"참고: 표본의 match_weight 평균 {mw[idx].mean():.4f} (풀 전체 {mw.mean():.4f})")
