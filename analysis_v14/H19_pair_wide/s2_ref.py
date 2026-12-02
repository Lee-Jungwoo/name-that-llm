# S2 기준 계산 (design.md 2장): 쌍 고르기 규칙(실험 전 고정)이 fold마다 어떤 쌍을 고르는지만 셉니다.
# 결과 지표(재분배 뒤 SK·G2)는 계산하지 않습니다(S3 P0의 몫). h1lib는 import만 합니다.
# 규칙: 153개 라벨 쌍 {a, b} 중, 평가 fold k 밖 4개 fold에서
#   (1) V11 SK 상호 오답 수(정답 a → SK b, 정답 b → SK a) ≥ N_MUT(8)
#   (2) S_out(게이트 뒤 G 1·2순위 = {a, b}이고 정답이 쌍 안) 에서 v4 4B 쌍 안 정확도 > V11 쌍 안 정확도 (엄격히 큼)
# 를 모두 만족하는 쌍. "전체"(5 fold 모두)는 커널(test)용 쌍 목록입니다.
import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis_v12/H1_blend_w"))
from h1lib import LABELS, Blend, W_BASE, DEB_PATHS, load_base, load_deb, sinkhorn_balance, bas  # noqa: E402

N_MUT = 8
D = load_base(); y, fold = D["y"], D["fold"]
deb = load_deb(DEB_PATHS["H4"], D)
b = Blend(D["ng"], D["lora"], deb, y, D["folds"])
G = b.gate(b.blend(W_BASE))
SK = sinkhorn_balance(G)
pk = SK.argmax(1)
print("V11 게이트 뒤 BA", round(bas(y, G.argmax(1)), 4), "SK BA", round(bas(y, pk), 4))
v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)["lora_oof"]
t2 = np.sort(np.argsort(-G, 1)[:, :2], 1)
K = len(LABELS)
rows = []
for a, bb in itertools.combinations(range(K), 2):
    A = (t2 == [a, bb]).all(1)
    S = A & np.isin(y, [a, bb])
    mut = ((y == a) & (pk == bb)) | ((y == bb) & (pk == a))
    ya = y == a
    okG = ((G[:, a] - G[:, bb]) > 0) == ya
    ok4 = ((v4[:, a] - v4[:, bb]) > 0) == ya
    rows.append((a, bb, A, S, mut, okG, ok4))


def select(out_mask):
    sel = []
    for a, bb, A, S, mut, okG, ok4 in rows:
        m = int((mut & out_mask).sum())
        s = S & out_mask
        if m >= N_MUT and s.sum() > 0 and ok4[s].mean() > okG[s].mean():
            sel.append((a, bb))
    return sel


full = np.ones(len(y), bool)
print(f"\n== 전체 OOF(5 fold)에서 상호 오답 ≥ {N_MUT}인 쌍 (커널용 목록 후보, 참고)")
print("쌍 | SK 상호 오답 | A | S | V11 쌍 안 정확도(S) | v4 쌍 안 정확도(S) | 규칙 통과")
sel_full = set(select(full))
for a, bb, A, S, mut, okG, ok4 in sorted(rows, key=lambda r: -int(r[4].sum())):
    if mut.sum() < N_MUT:
        continue
    print(f"{LABELS[a]} · {LABELS[bb]} | {int(mut.sum())} | {int(A.sum())} | {int(S.sum())} | "
          f"{okG[S].mean():.4f} | {ok4[S].mean():.4f} | {'예' if (a, bb) in sel_full else '아니오'}")
print(f"전체 규칙 통과 {len(sel_full)}쌍")

print("\n== nested: 평가 fold k마다 fold 밖 4개 fold로 고른 쌍")
TGT4 = {tuple(sorted((LABELS.index(p), LABELS.index(q)))) for p, q in
        [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"),
         ("claude-fable-5", "glm-5.3"), ("claude-fable-5", "glm-5.3-flash")]}
cover = np.zeros(len(y), bool)
for k in range(5):
    sel = select(fold != k)
    inK = fold == k
    for a, bb in sel:
        A = (t2 == [a, bb]).all(1)
        cover |= A & inK
    print(f"fold {k}: {len(sel)}쌍 (목표 4쌍 중 {len(TGT4 & set(sel))}) | " + ", ".join(f"{LABELS[a]}·{LABELS[bb]}" for a, bb in sel))
print(f"nested 적용 행(fold k 행 중 G 1·2순위가 그 fold에서 고른 쌍) {int(cover.sum())} / {len(y)}")
cnt = {}
for k in range(5):
    for p in select(fold != k):
        cnt[p] = cnt.get(p, 0) + 1
print("fold 5개 중 몇 번 골렸나: " + ", ".join(f"{LABELS[a]}·{LABELS[bb]} {c}" for (a, bb), c in sorted(cnt.items(), key=lambda x: -x[1])))
print("### H19 s2_ref 끝")
