"""v16-H2 측정 행 고르기 (design.md 4장): fold 0 540행 + fold 1~4에서 seed 0으로 1,000행. 생성기와 CPU smoke가 같이 씁니다."""
import hashlib

import numpy as np
import pandas as pd

TRAIN_MD5 = "61f581c1bdd4664d588a7c23c413ba0a"  # data/name-that-llm/train.csv (대회 train.csv)


def pick_rows(train_csv, oof_v4):
    assert hashlib.md5(open(train_csv, "rb").read()).hexdigest() == TRAIN_MD5, "train.csv md5가 다릅니다"
    tr = pd.read_csv(train_csv)
    v4 = np.load(oof_v4, allow_pickle=True)
    assert (v4["prompt_id"].astype(str) == tr.prompt_id.astype(str).values).all(), "oof_v4 순서가 train.csv와 다릅니다"
    fold = v4["fold"].astype(int)
    ids = tr.id.astype(str).values
    f0 = np.where(fold == 0)[0]
    other = np.where(fold != 0)[0]
    pick = np.sort(np.random.default_rng(0).choice(other, 1000, replace=False))
    assert len(f0) == 540 and len(set(ids[f0]) | set(ids[pick])) == 1540
    return [str(i) for i in ids[f0]], [str(i) for i in ids[pick]]
