# S2 기준 계산 2 (고르기 규칙 후보 비교, 결과 지표 없음): 규칙 B = 섞은(β 0.5) 쌍 안 정확도 > V11, 규칙 C = 정확도 조건 없음.
# 모두 fold 밖 4개 fold로 고르고 T도 fold 밖에서 정합니다. 재분배 뒤 SK·G2는 계산하지 않습니다. 실행: .venv/bin/python -W ignore analysis_v14/H19_pair_wide/s2_ref_alt.py
import itertools, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis_v12/H1_blend_w")); sys.path.insert(0, str(ROOT / "analysis_v14/H10_pair_ngram"))
from h1lib import LABELS, Blend, W_BASE, DEB_PATHS, load_base, load_deb, sinkhorn_balance  # noqa
from h10lib import pair_T  # noqa  (s2_p0_ref.py와 같은 식)
N_MUT = 8
D = load_base(); y, fold = D["y"], D["fold"]
b = Blend(D["ng"], D["lora"], load_deb(DEB_PATHS["H4"], D), y, D["folds"])
G = b.gate(b.blend(W_BASE)); pk = sinkhorn_balance(G).argmax(1)
v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)["lora_oof"]
t2 = np.sort(np.argsort(-G, 1)[:, :2], 1)
def sel(out, rule):
    s = []
    for a, bb in itertools.combinations(range(18), 2):
        mut = int(((((y == a) & (pk == bb)) | ((y == bb) & (pk == a))) & out).sum())
        if mut < N_MUT: continue
        S = (t2 == [a, bb]).all(1) & np.isin(y, [a, bb]) & out
        if S.sum() == 0: continue
        if rule == "C": s.append((a, bb)); continue
        ya = y == a; z = v4[:, a] - v4[:, bb]; d = G[:, a] - G[:, bb]
        T = pair_T(z, np.isin(y, [a, bb]) & out, ya)
        accG = ((d[S] > 0) == ya[S]).mean(); accM = (((0.5 * d + 0.5 * z / T)[S] > 0) == ya[S]).mean()
        if accM > accG: s.append((a, bb))
    return s
for rule in ("B", "C"):
    print(f"== 규칙 {rule}")
    print(f"전체 OOF: {len(sel(np.ones(len(y), bool), rule))}쌍 | " + ", ".join(f"{LABELS[a]}·{LABELS[c]}" for a, c in sel(np.ones(len(y), bool), rule)))
    cover = 0
    for k in range(5):
        s = sel(fold != k, rule)
        cover += int(sum(((t2 == [a, c]).all(1) & (fold == k)).sum() for a, c in s))
        print(f"  fold {k}: {len(s)}쌍")
    print(f"  nested 적용 행 {cover} / {len(y)}")
