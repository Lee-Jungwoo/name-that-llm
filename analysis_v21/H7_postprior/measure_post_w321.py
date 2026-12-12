"""같은 측정, A 무게(q14v5 3 · q8v5 2 · ll8v5 1) 근사 OOF로(v21-H4 0.6428 판). 판정은 measure_post.py(동일 무게)가 주 입력, 이것은 견고성 참고."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_post as M
from judge_h20 import ROOT, LABELS, lsm

W = {'q8v5': 2.0, 'll8v5': 1.0, 'q14v5': 3.0}

def load_w():
    tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv'); Ls = []
    for n, w in W.items():
        d = np.load(ROOT / f'out/v20/H7/kaushik_ref/judge_{n}/{n}_oof_B0.npz', allow_pickle=True)
        assert [str(x) for x in d['labels']] == LABELS and (d['ids'].astype(str) == tr.id.astype(str).values).all()
        Ls.append(w * lsm(d['logits'].astype(np.float64))); y = d['y'].astype(int); fold = d['fold'].astype(int)
    return tr, lsm(sum(Ls) / sum(W.values())), y, fold

M.load_base = load_w
M.main(sys.argv[1])
