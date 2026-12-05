"""v15-H10 평가 도구 점검용 가짜 커널 출력(무작위 토큰 값, 행 순서·크기는 진짜와 같음). 사용: fake_kout.py <폴더>"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
D = Path(sys.argv[1])
D.mkdir(parents=True, exist_ok=True)
ids = np.r_[np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)["ids"].astype(str),
            np.load(ROOT / "out/v15/H3n/proxy_ds/h3k_proxy_saved.npz")["ids"].astype(str)]
rng = np.random.default_rng(0)
rep = dict(models={}, rows=dict(n_oof=2699, total=len(ids)))
for n in ("qwen3_8b", "glm4_9b", "gptoss_20b"):
    nt = rng.integers(40, 257, len(ids))
    off = np.r_[0, np.cumsum(nt)]
    T = off[-1]
    np.savez_compressed(D / f"famlm_{n}.npz", ids=ids, offsets=off, done=np.ones(len(ids), bool), lp=-rng.exponential(2.5, T).astype(np.float32),
                        H=rng.exponential(2, T).astype(np.float32), V=rng.exponential(3, T).astype(np.float32) + 0.01, r=rng.integers(1, 500, T).astype(np.int32),
                        m=rng.random(T).astype(np.float32), ws=rng.random(T) < 0.7, n_tok=nt)
    rep["models"][n] = dict(rows=len(ids), rows_done=len(ids), dtype="fake", r2_max=0.0, prefix_str="fake", s_per_row=0.0, sha="smoke")
json.dump(rep, open(D / "h10_report.json", "w"))
print("가짜 커널 출력", D, len(ids))
