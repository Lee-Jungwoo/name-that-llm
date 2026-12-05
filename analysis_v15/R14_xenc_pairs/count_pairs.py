"""재는 일 v15-R14 1단계 (CPU, 모델 없음): 교차 인코더를 넓힐 다음 혼동 쌍 고르기와 크기 세기.

1. V11 OOF 게이트 뒤 G(analysis_v14/H22_pair_xenc/s2_ref.py 0장과 같은 G) argmax로 라벨 쌍별 혼동 수(양방향 합)를 세고,
   H22 네 쌍(gem, glm, fg53, fgfl) 밖 상위 3쌍을 고릅니다.
2. 고른 쌍마다 H22 설계 2.2절 규칙(s2_ref.py 1장 원문과 같은 식)으로 OOF m18의 A·S·X·X ∩ S 행 수.
   같은 식으로 H22 네 쌍도 다시 세어 X 합이 H22 설계(393; 과제 카드 392)와 맞는지 봅니다.
3. 풀(data/open-pool/ntl_open_pool.parquet, prompt_canon)에서 학습 짝 수: s2_ref.py 4장 규칙(같은 프롬프트 키 안에 a 텍스트 1개·b 텍스트 1개면 짝 하나),
   빼는 것: glm-5.3 low(짝 파일·풀 gen_reasoning == "low"), train 정규화 본문과 같음, **대리 6,295행(H41 2,700 + R7 새 행 3,595)의 정규화 본문 sha1과 같은 텍스트,
   대리 행의 prompt_key(·prompt_key_orig)와 같은 프롬프트 키**(과제 카드). 검증 짝(crc32 % 20 == 0) 뺀 수도 찍음.
   참고: 한 키에 a·b가 여러 개면 모든 조합(규칙 밖 상한), 기존 짝 파일(matched_v14)에 그 쌍 파일이 있으면 그 짝 수.
4. GPU 조건: 고른 3쌍 X 합 ≥ 네 쌍 X 합(392)의 30%(≥ 118) 이고 학습 짝 합 ≥ 5,000.
사용: nice -n 10 .venv/bin/python -I -W ignore analysis_v15/R14_xenc_pairs/count_pairs.py
"""
import hashlib
import sys
import time
import zlib
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis_v12/H1_blend_w"))
sys.path.insert(0, str(ROOT / "analysis_v11/H1_assign"))
from common import CLUSTER_DISTANCE, K, bas, fast_clusters, load_oof  # noqa: E402
from h1lib import DEB_PATHS, W_BASE, Blend, load_base, load_deb, sinkhorn_balance  # noqa: E402
sys.path.insert(0, str(ROOT / "analysis_v14/H10_pair_ngram"))
from h10lib import LABELS, PAIRS, L, top2  # noqa: E402

T0 = time.time()
X4_CARD = 392            # 과제 카드의 네 쌍 X 합 (H22 설계 2.2절 표는 393)
X_THR = 118              # 392 × 0.30 = 117.6 → 118 (과제 카드)
PAIR_THR = 5000
R8_CLEAN = 22445


def log(*a):
    print(*a, flush=True)


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


nrm1 = lambda s: " ".join(str(s).lower().split())
sha = lambda s: hashlib.sha1(nrm1(s).encode("utf-8")).hexdigest()   # R7 make_proxy.py norm_sha1과 같은 식

# ---------------------------------------------------------------- 0. V11 G (s2_ref.py 0장과 같음)
G_v10, y, train = load_oof()
TEXT = train.text.values
D = load_base()
fold = D["fold"]
N = len(y)
assert (D["y"] == y).all() and (D["ids"] == train.id.values).all()
deb = load_deb(DEB_PATHS["H4"], D)
b = Blend(D["ng"], D["lora"], deb, y, D["folds"])
G = b.gate(b.blend(W_BASE))
SK = sinkhorn_balance(G)
pred = G.argmax(1)
log(f"V11 게이트 뒤 BA {bas(y, pred):.4f} | SK BA {bas(y, SK.argmax(1)):.4f} {el()}")

# ---------------------------------------------------------------- 1. 혼동 쌍
log("\n== 1. V11 게이트 뒤 argmax 혼동 수 (라벨 쌍별 양방향 합, 2,699행)")
C = np.zeros((K, K), int)
np.add.at(C, (y, pred), 1)
OLD = {tuple(sorted((L[a], L[bb]))) for a, bb in PAIRS.values()}
rows = []
for i, j in combinations(range(K), 2):
    rows.append((LABELS[i], LABELS[j], C[i, j], C[j, i], C[i, j] + C[j, i], (i, j) in OLD))
cf = pd.DataFrame(rows, columns=["a", "b", "a→b", "b→a", "합", "H22 네 쌍"]).sort_values("합", ascending=False).reset_index(drop=True)
log(cf.head(15).to_string())
log(f"  전체 오답 {int((pred != y).sum())}행, H22 네 쌍 혼동 합 {int(cf.loc[cf['H22 네 쌍'], '합'].sum())}")
new = cf[~cf["H22 네 쌍"]].head(3)
NEW = {f"n{k + 1}": (r.a, r.b) for k, r in enumerate(new.itertuples())}
log("  고른 3쌍 (네 쌍 밖 상위 3): " + ", ".join(f"{k} = {a} · {bb} ({int(new.iloc[i]['합'])})" for i, (k, (a, bb)) in enumerate(NEW.items())))

# ---------------------------------------------------------------- 2. A·S·X
cl = fast_clusters(TEXT.tolist(), CLUSTER_DISTANCE)
log(f"\n== 2. OOF m18 A·S·X (fast_clusters {CLUSTER_DISTANCE}: {len(np.unique(cl))}묶음) {el()}")


def partners(rows_cl, inA):  # s2_ref.py 원문
    out = {}
    idx = np.where(inA)[0]
    by = pd.Series(idx).groupby(rows_cl[idx]).apply(list).to_dict()
    for c, members in by.items():
        for i in members:
            out[i] = [j for j in members if j != i]
    return out


t2 = top2(G)
XROW = {}


def count_axs(name, a, bb):
    ia, ib = L[a], L[bb]
    A = (t2 == np.sort([ia, ib])).all(1)
    S = A & np.isin(y, [ia, ib])
    P = partners(cl, A)
    X = np.zeros(N, bool)
    X[[i for i, js in P.items() if js]] = True
    XS = X & S
    ya = y == ia
    d = G[:, ia] - G[:, ib]
    acc = float(((d[XS] > 0) == ya[XS]).mean()) if XS.sum() else float("nan")
    # 그 쌍 안 오답(정답이 쌍 안이고 argmax가 쌍의 다른 쪽)
    wrong_in = int((np.isin(y, [ia, ib]) & np.isin(pred, [ia, ib]) & (pred != y)).sum())
    wrong_X = int((XS & (pred != y) & np.isin(pred, [ia, ib])).sum())
    XROW[name] = X
    log(f"  {name} ({a} · {bb}): A {A.sum()} | S {S.sum()} | X {X.sum()} | X ∩ S {XS.sum()} | X ∩ S V11 쌍 안 정확도 {acc:.4f} "
        f"| 쌍 안 오답 {wrong_in}, 그중 X ∩ S {wrong_X} | fold별 X " + "/".join(str(int((X & (fold == k)).sum())) for k in range(5)))
    return int(X.sum())


x4 = sum(count_axs(n, *PAIRS[n]) for n in PAIRS)
log(f"  H22 네 쌍 X 합 {x4} (H22 설계 2.2절 393, 과제 카드 392)")
xn = {n: count_axs(n, *NEW[n]) for n in NEW}
union_new = np.any([XROW[n] for n in NEW], 0)
union_all = np.any([XROW[n] for n in list(PAIRS) + list(NEW)], 0)
log(f"  새 3쌍 X 합 {sum(xn.values())} (겹침 없는 행 수 {int(union_new.sum())}; 네 쌍과 겹친 행 {int((union_new & np.any([XROW[n] for n in PAIRS], 0)).sum())}) "
    f"| 일곱 쌍 X 합집합 {int(union_all.sum())}행")

# ---------------------------------------------------------------- 3. 풀 짝
log(f"\n== 3. 풀 학습 짝 (s2_ref.py 4장 규칙 + 대리 6,295행 sha1·prompt_key 빼기) {el()}")
MD = ROOT / "data/aug_pairs/matched_v14"
FILES = {"gem": "pair_gemini37_38_matched_clean", "glm": "pair_glm53_flash_matched_clean",
         "fg53": "pair_fable_glm53_matched_clean", "fgfl": "pair_fable_glm53flash_matched_clean"}
low_txt = set()
for n in ("glm", "fg53"):
    p = pd.read_parquet(MD / f"{FILES[n]}.parquet", columns=["model", "gen_reasoning", "text"])
    low_txt |= set(p.loc[(p.model == "glm-5.3") & (p.gen_reasoning == "low"), "text"])
labs = sorted({l for ab in NEW.values() for l in ab})
pool = pd.read_parquet(ROOT / "data/open-pool/ntl_open_pool.parquet", columns=["text", "model", "gen_reasoning", "prompt_canon"])
low_txt |= set(pool.loc[(pool.model == "glm-5.3") & (pool.gen_reasoning == "low"), "text"])
pool = pool[pool.model.isin(labs)].reset_index(drop=True)
log(f"  풀 {len(pool):,}행 (고른 쌍 라벨 {labs}), prompt_canon 있음 {int(pool.prompt_canon.notna().sum()):,}")
train_norm = set(pd.Series(TEXT).map(nrm1))
h41 = pd.read_parquet(ROOT / "out/v14/H41/proxy/h41_proxy.parquet")
r7 = pd.read_parquet(ROOT / "out/v15/R7/proxy/r7_proxy.parquet")
px_sha = set(h41.text.map(sha)) | set(r7.text.map(sha))
px_key = set(h41.prompt_key) | set(r7.prompt_key) | set(r7.prompt_key_orig)
assert len(h41) + len(r7) == 6295 and len(px_sha) == 6295, (len(h41), len(r7), len(px_sha))
log(f"  대리 6,295행: sha1 {len(px_sha):,}개, prompt_key {len(px_key):,}개 | 풀 prompt_canon과 겹친 키 {len(px_key & set(pool.prompt_canon.dropna())):,}")
pool = pool[pool.prompt_canon.notna()]
pool["sha"] = pool.text.map(sha)
pool["nt"] = pool.text.map(nrm1)

tot_final, tot_tr, tot_combo = 0, 0, 0
log("\n| 쌍 | a 행 / b 행 (키 있음) | 두 라벨 다 있는 키 | 규칙 짝(1·1) | 모든 조합(상한) | glm-5.3 low 제외 | train 누수 제외 | 대리 본문 제외 | 대리 키 제외 | **최종** | 검증(crc32 % 20) | 학습 |")
log("|---|---|---|---|---|---|---|---|---|---|---|---|")
for n, (a, bb) in NEW.items():
    sub = pool[pool.model.isin([a, bb])]
    na, nb = int((sub.model == a).sum()), int((sub.model == bb).sum())
    rr, both, combo = [], 0, 0
    for k, g in sub.groupby("prompt_canon"):
        ga, gb = g[g.model == a], g[g.model == bb]
        if len(ga) and len(gb):
            both += 1
            combo += len(ga) * len(gb)
        if len(ga) == 1 and len(gb) == 1:
            rr.append((k, ga.text.iloc[0], gb.text.iloc[0], ga.nt.iloc[0], gb.nt.iloc[0], ga.sha.iloc[0], gb.sha.iloc[0]))
    t = pd.DataFrame(rr, columns=["k", "ta", "tb", "na", "nb", "sa", "sb"])
    glm53 = "ta" if a == "glm-5.3" else ("tb" if bb == "glm-5.3" else None)
    lowm = t[glm53].isin(low_txt) if glm53 else pd.Series(False, index=t.index)
    leak = t.na.isin(train_norm) | t.nb.isin(train_norm)
    pxs = t.sa.isin(px_sha) | t.sb.isin(px_sha)
    pxk = t.k.isin(px_key)
    m1 = ~lowm
    m2 = m1 & ~leak
    m3 = m2 & ~pxs
    m4 = m3 & ~pxk
    fin = t[m4]
    val = fin.k.map(lambda s: zlib.crc32(str(s).encode()) % 20 == 0)
    tot_final += len(fin)
    tot_tr += int((~val).sum())
    tot_combo += combo
    log(f"| {n} {a} · {bb} | {na:,} / {nb:,} | {both:,} | {len(t):,} | {combo:,} | {int((~m1).sum())} | {int((m1 & leak).sum())} "
        f"| {int((m2 & pxs).sum())} | {int((m3 & pxk).sum())} | **{len(fin):,}** | {int(val.sum())} | {int((~val).sum()):,} |")
log(f"| 합 | | | | {tot_combo:,} | | | | | **{tot_final:,}** | | {tot_tr:,} |")
# 참고: 기존 짝 파일에 그 쌍이 있는지
for f in sorted(MD.glob("*.parquet")):
    if f.stem in FILES.values() or f.stem.startswith("triples"):
        continue
    p = pd.read_parquet(f, columns=["model", "prompt_canon"])
    ms = set(p.model.unique())
    for n, (a, bb) in NEW.items():
        if {a, bb} <= ms:
            s = p[p.model.isin([a, bb])].groupby("prompt_canon").model.agg(lambda m: int((m == a).sum() == 1 and (m == bb).sum() == 1))
            log(f"  참고 기존 짝 파일 {f.name}: {n} 규칙 짝(1·1, 정제 전) {int(s.sum()):,}개, 풀 키와 겹친 키 {len(set(s[s == 1].index) & set(pool.prompt_canon)):,}")

# ---------------------------------------------------------------- 4. 조건
xs = sum(xn.values())
c1, c2 = xs >= X_THR, tot_final >= PAIR_THR
log(f"\n== 4. GPU 조건 {el()}")
log(f"  X 합 {xs} ≥ {X_THR} (네 쌍 {X4_CARD}의 30%): {c1} | 학습 짝 합 {tot_final:,} ≥ {PAIR_THR:,}: {c2} (검증 뺀 학습 짝 {tot_tr:,}; R8 clean 짝 {R8_CLEAN:,} 대비 {tot_final / R8_CLEAN:.1%})")
log(f"  판단: {'GPU로 감' if c1 and c2 else 'R14 GPU 안 감'}")
log("### R14 count 끝")
