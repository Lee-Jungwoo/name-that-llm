"""실험 14-H22 S2 기준 계산 (design.md 2장). 학습한 모델 없이 정할 수 있는 숫자만 계산합니다. CPU만.

1. 목표 4쌍(D4P 4쌍)마다 V11 게이트 뒤 G 1·2순위 = 쌍인 지문(A), 그중 정답이 쌍 안(S),
   그리고 **같은 묶음(fast_clusters 0.9) 안에 짝 상대가 있는 지문(X = 적용 가능 행)**.
   X ∩ S에서 V11 쌍 안 정확도, D4P(v4 4B, β 0.5, T 전체·nested) 섞은 정확도, 진짜 짝(같은 프롬프트의 a·b 지문) 수.
2. 짝 단위 정확도(같은 프롬프트 a·b 두 지문의 순서 맞히기): V11 sign(d_i − d_j), 150개 프롬프트 전부와 X 안 짝.
3. G2 test 경로 시나리오(sim_h10.py와 같은 표본 생성 코드·난수)에서 적용 가능 행 수(m18·m6·m3 등)와
   추론이 필요한 순서쌍(src_i, src_j, 쌍) 집합 -> out/v14/H22/s2/needed_pairs.parquet.
4. 학습 데이터 짝 수(matched_v14 짝 파일 + 3자 짝, glm-5.3 low 제외), 풀 묶음 비교.

h1lib·common·h10lib는 import만 합니다. sim 표본 생성 코드는 analysis_v14/H10_pair_ngram/sim_h10.py에서 복사했습니다.
사용: nice -n 10 .venv/bin/python -I -W ignore analysis_v14/H22_pair_xenc/s2_ref.py
"""
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis_v12/H1_blend_w"))
sys.path.insert(0, str(ROOT / "analysis_v11/H1_assign"))
from common import CLUSTER_DISTANCE, K, _lsm, bas, fast_clusters, load_oof  # noqa: E402
from h1lib import DEB_PATHS, W_BASE, Blend, load_base, load_deb, sinkhorn_balance  # noqa: E402
sys.path.insert(0, str(ROOT / "analysis_v14/H10_pair_ngram"))
from h10lib import PAIRS, L, pair_T, redistribute, top2  # noqa: E402

T0 = time.time()
OUT = ROOT / "out/v14/H22/s2"
OUT.mkdir(parents=True, exist_ok=True)
NAMES = list(PAIRS)


def log(*a):
    print(*a, flush=True)


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


# ---------------------------------------------------------------- 0. 입력
G_v10, y, train = load_oof()
TEXT = train.text.values
PROMPT = train.prompt_id.values
D = load_base()
fold = D["fold"]
N = len(y)
assert (D["y"] == y).all() and (D["ids"] == train.id.values).all()
deb = load_deb(DEB_PATHS["H4"], D)
b = Blend(D["ng"], D["lora"], deb, y, D["folds"])
G = b.gate(b.blend(W_BASE))                      # s2_p0_ref.py와 같은 G (OOF 판정용)
SK = sinkhorn_balance(G)
log(f"V11 게이트 뒤 BA {bas(y, G.argmax(1)):.4f} | SK BA {bas(y, SK.argmax(1)):.4f} {el()}")
bh = Blend(D["ng"], D["lora"], deb, y, D["folds"], lsm_fn=_lsm)
GH = bh.gate(bh.blend(W_BASE))                   # sim_h10.py와 같은 G (시나리오용)
log(f"시나리오용 G(_lsm) 게이트 뒤 BA {bas(y, GH.argmax(1)):.4f}, 1·2순위가 OOF G와 다른 행 "
    f"{int((top2(GH) != top2(G)).any(1).sum())}")
v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
Z4 = v4["lora_oof"]

cl = fast_clusters(TEXT.tolist(), CLUSTER_DISTANCE)
log(f"train 묶음(fast_clusters {CLUSTER_DISTANCE}) {len(np.unique(cl))}개, 프롬프트 {len(np.unique(PROMPT))}개 {el()}")


def partners(rows_cl, inA):
    """inA 행마다 같은 묶음 안의 다른 inA 행 목록."""
    out = {}
    idx = np.where(inA)[0]
    by = pd.Series(idx).groupby(rows_cl[idx]).apply(list).to_dict()
    for c, members in by.items():
        for i in members:
            out[i] = [j for j in members if j != i]
    return out


# ---------------------------------------------------------------- 1. OOF(m18) 적용 가능 행
log("\n== 1. OOF(m18, 2,699행, train 197묶음): 적용 집합 A, 정답 쌍 안 S, 짝 상대가 있는 X")
t2 = top2(G)
SUMX = dict(A=0, X=0, XS=0, v11=0, d4p=0, d4pn=0, z4=0)
for n in NAMES:
    a, bb = L[PAIRS[n][0]], L[PAIRS[n][1]]
    A = (t2 == np.sort([a, bb])).all(1)
    inpair = np.isin(y, [a, bb])
    ya = y == a
    S = A & inpair
    P = partners(cl, A)
    X = np.zeros(N, bool)
    X[[i for i, js in P.items() if js]] = True
    XS = X & S
    npart = np.array([len(P[i]) for i in np.where(X)[0]])
    # 진짜 짝: 같은 프롬프트의 a 지문과 b 지문이 둘 다 A이고 같은 묶음
    true_pairs = 0
    for p in np.unique(PROMPT):
        ia = np.where((PROMPT == p) & (y == a))[0]
        ib = np.where((PROMPT == p) & (y == bb))[0]
        if len(ia) and len(ib) and A[ia[0]] and A[ib[0]] and cl[ia[0]] == cl[ib[0]]:
            true_pairs += 1
    d = G[:, a] - G[:, bb]
    z4 = Z4[:, a] - Z4[:, bb]
    T4 = pair_T(z4, inpair, ya)
    dm = 0.5 * d + 0.5 * z4 / T4
    # nested T (fold 밖 정답 쌍 안 행)
    dmn = np.zeros(N)
    for k in range(5):
        tk = pair_T(z4, inpair & (fold != k), ya)
        dmn[fold == k] = (0.5 * d + 0.5 * z4 / tk)[fold == k]
    acc = lambda v, m: float(((v[m] > 0) == ya[m]).mean()) if m.sum() else float("nan")
    log(f"  {n}: A {A.sum()} | S {S.sum()} | X(짝 상대 있음) {X.sum()} (A의 {X.sum() / A.sum():.3f}) | X ∩ S {XS.sum()} "
        f"| X 행 짝 상대 수 평균 {npart.mean():.2f} 최대 {npart.max()} | 진짜 짝(같은 프롬프트 a·b 둘 다 A, 같은 묶음) {true_pairs}개 "
        f"| fold별 X ∩ S " + "/".join(str(int((XS & (fold == k)).sum())) for k in range(5)))
    log(f"     X ∩ S 정확도: V11 sign(d) {acc(d, XS):.4f} | v4 z 단독 {acc(z4, XS):.4f} | D4P 섞음(T {T4}) {acc(dm, XS):.4f} "
        f"| D4P 섞음(nested T) {acc(dmn, XS):.4f} || S 전체: V11 {acc(d, S):.4f}, D4P 섞음 {acc(dm, S):.4f} "
        f"| fold 0 X ∩ S {int((XS & (fold == 0)).sum())}행 V11 {acc(d, XS & (fold == 0)):.4f}")
    SUMX["A"] += A.sum(); SUMX["X"] += X.sum(); SUMX["XS"] += XS.sum()
    SUMX["v11"] += int(((d[XS] > 0) == ya[XS]).sum()); SUMX["d4p"] += int(((dm[XS] > 0) == ya[XS]).sum())
    SUMX["d4pn"] += int(((dmn[XS] > 0) == ya[XS]).sum()); SUMX["z4"] += int(((z4[XS] > 0) == ya[XS]).sum())
log(f"  4쌍 합: A {SUMX['A']} | X {SUMX['X']} | X ∩ S {SUMX['XS']} | X ∩ S 정확도 V11 {SUMX['v11'] / SUMX['XS']:.4f} "
    f"({SUMX['v11']}행), v4 z 단독 {SUMX['z4'] / SUMX['XS']:.4f}, D4P 섞음 T전체 {SUMX['d4p'] / SUMX['XS']:.4f} ({SUMX['d4p']}행), "
    f"nested {SUMX['d4pn'] / SUMX['XS']:.4f} ({SUMX['d4pn']}행) | V11 + 0.03 = {SUMX['v11'] / SUMX['XS'] + 0.03:.4f}")

# ---------------------------------------------------------------- 2. 짝 단위 정확도
log("\n== 2. 짝 단위 정확도 (같은 프롬프트의 a 지문 i, b 지문 j: sign(d_i − d_j) > 0이면 맞음)")
for n in NAMES:
    a, bb = L[PAIRS[n][0]], L[PAIRS[n][1]]
    d = G[:, a] - G[:, bb]
    z4 = Z4[:, a] - Z4[:, bb]
    A = (t2 == np.sort([a, bb])).all(1)
    rs = []
    for p in np.unique(PROMPT):
        ia = np.where((PROMPT == p) & (y == a))[0]
        ib = np.where((PROMPT == p) & (y == bb))[0]
        if len(ia) and len(ib):
            i, j = ia[0], ib[0]
            rs.append((d[i] - d[j] > 0, z4[i] - z4[j] > 0, A[i] and A[j] and cl[i] == cl[j], fold[i]))
    r = np.array(rs, dtype=float)
    m = r[:, 2] > 0
    log(f"  {n}: 프롬프트 {len(r)}개 짝 정확도 V11 {r[:, 0].mean():.4f}, v4 {r[:, 1].mean():.4f} | "
        f"둘 다 A·같은 묶음 짝 {int(m.sum())}개: V11 {r[m, 0].mean():.4f}, v4 {r[m, 1].mean():.4f}")

# ---------------------------------------------------------------- 3. 시나리오별 적용 가능 행, 필요한 순서쌍
log(f"\n== 3. G2 test 경로 시나리오 (sim_h10.py 표본 생성 그대로, R 20, m18·merge_m18_f0.3은 R 1) {el()}")
SCEN = {}


def scen(name, group, R1=False):
    def deco(f):
        SCEN[name] = (group, f, R1)
        return f
    return deco


PROMPTS = np.unique(PROMPT)
P_ROWS = {p: np.where(PROMPT == p)[0] for p in PROMPTS}
L_ROWS = {k: np.where(y == k)[0] for k in range(K)}
ALL = np.arange(N)


def sub_m(rng, m):
    keep = []
    for p in PROMPTS:
        mm = m(rng) if callable(m) else m
        r = P_ROWS[p]
        keep.append(rng.choice(r, min(mm, len(r)), replace=False))
    return np.sort(np.concatenate(keep))


def plain(rows):
    return dict(rows=rows, src=rows.copy(), yy=y[rows], merge=None)


def with_merge(d, rng, f):
    pr = np.unique(PROMPT[d["rows"]])
    n_pairs = int(f * len(pr) / 2 + 0.5)
    ch = rng.choice(pr, 2 * n_pairs, replace=False)
    d["merge"] = list(zip(ch[0::2], ch[1::2]))
    return d


def with_dup(d, rng, f):
    rows, src, yy = d["rows"], d["src"].copy(), d["yy"].copy()
    pr = np.unique(PROMPT[rows])
    ch = rng.choice(pr, int(f * len(pr) + 0.5), replace=False)
    for p in ch:
        loc = np.where(PROMPT[rows] == p)[0]
        if len(loc) < 2:
            continue
        r = rng.choice(loc)
        others = np.unique(yy[loc][yy[loc] != yy[r]])
        if not len(others):
            continue
        a = rng.choice(others)
        cand = L_ROWS[a][PROMPT[L_ROWS[a]] != p]
        donor = rng.choice(cand)
        src[r], yy[r] = donor, a
    d.update(src=src, yy=yy)
    return d


for m in (12, 9, 6, 3):
    scen(f"m{m}", "P")(lambda rng, m=m: plain(sub_m(rng, m)))
scen("m18", "P", R1=True)(lambda rng: plain(ALL.copy()))
scen("mvar", "P")(lambda rng: plain(sub_m(rng, lambda r: int(r.integers(2, 19)))))


@scen("imb", "P")
def _imb(rng):
    q = rng.uniform(0.4, 1.0, K)
    return plain(np.where(rng.random(N) < q[y])[0])


scen("m2", "H")(lambda rng: plain(sub_m(rng, 2)))
scen("merge_m18_f0.3", "H", R1=True)(lambda rng: with_merge(plain(ALL.copy()), rng, 0.3))
scen("merge_m9_f0.1", "H")(lambda rng: with_merge(plain(sub_m(rng, 9)), rng, 0.1))
scen("dup_f0.25", "H")(lambda rng: with_dup(plain(ALL.copy()), rng, 0.25))
scen("m1", "S")(lambda rng: plain(sub_m(rng, 1)))
scen("merge_m9_f0.3", "S")(lambda rng: with_merge(plain(sub_m(rng, 9)), rng, 0.3))
scen("merge_m9_f0.5", "S")(lambda rng: with_merge(plain(sub_m(rng, 9)), rng, 0.5))
scen("dup_f1.0", "S")(lambda rng: with_dup(plain(ALL.copy()), rng, 1.0))
scen("dup_m6_f0.5", "S")(lambda rng: with_dup(plain(sub_m(rng, 6)), rng, 0.5))


@scen("iid", "S")
def _iid(rng):
    src, yy = ALL.copy(), y.copy()
    for p in PROMPTS:
        r = P_ROWS[p]
        used = set()
        for slot in r:
            k = int(rng.integers(K))
            own = [i for i in r if y[i] == k and i not in used]
            if own:
                s = own[0]
                used.add(s)
            else:
                cand = L_ROWS[k][PROMPT[L_ROWS[k]] != p]
                s = rng.choice(cand)
            src[slot], yy[slot] = s, k
    return dict(rows=ALL.copy(), src=src, yy=yy, merge=None)


ORDER = ["m18", "m12", "m9", "m6", "m3", "mvar", "imb", "m2", "merge_m18_f0.3", "merge_m9_f0.1", "dup_f0.25",
         "m1", "merge_m9_f0.3", "merge_m9_f0.5", "dup_f1.0", "dup_m6_f0.5", "iid"]
_CACHE = {}


def clusters_for(rows):
    key = (zlib.crc32(rows.astype(np.int64).tobytes()), len(rows))
    if key not in _CACHE:
        _CACHE[key] = fast_clusters(TEXT[rows].tolist(), CLUSTER_DISTANCE)
    return _CACHE[key]


def apply_merge(c, rows, merge):
    c = c.copy()
    if merge:
        pr = PROMPT[rows]
        for p1, p2 in merge:
            c1 = pd.Series(c[pr == p1]).mode().iloc[0]
            c[pr == p2] = c1
    return c


T2H = top2(GH)
AH = {n: (T2H == np.sort([L[PAIRS[n][0]], L[PAIRS[n][1]]])).all(1) for n in NAMES}
NEED = set()
recs = []
for name in ORDER:
    group, f, r1 = SCEN[name]
    for seed in range(1 if r1 else 20):
        rng = np.random.default_rng([zlib.crc32(name.encode()), seed])
        d = f(rng)
        rows, src, yy = d["rows"], d["src"], d["yy"]
        c = apply_merge(clusters_for(rows), rows, d["merge"])
        rec = dict(scen=name, group=group, seed=seed, n=len(rows), f0=int((fold[rows] == 0).sum()))
        for n in NAMES:
            a, bb = L[PAIRS[n][0]], L[PAIRS[n][1]]
            inA = AH[n][src]
            P = partners(c, inA)
            app = np.array([i for i, js in P.items() if js], dtype=int)
            rec[f"A_{n}"] = int(inA.sum())
            rec[f"X_{n}"] = len(app)
            rec[f"XS_{n}"] = int(np.isin(yy[app], [a, bb]).sum()) if len(app) else 0
            rec[f"X0_{n}"] = int((fold[src[app]] == 0).sum()) if len(app) else 0
            for i, js in P.items():
                for j in js:
                    if src[i] != src[j]:
                        NEED.add((int(src[i]), int(src[j]), n))
        recs.append(rec)
    log(f"  {name:15s} 끝, 필요한 순서쌍 누적 {len(NEED)} {el()}")
df = pd.DataFrame(recs)
df.to_csv(OUT / "s2_scen_counts.csv", index=False)
log("\n  시나리오별 평균 (지문 수 | 4쌍마다 A / 짝 상대 있는 X / X 중 정답 쌍 안 | X 합의 지문 비율)")
for name in ORDER:
    g = df[df.scen == name]
    xs = sum(g[f"X_{n}"].mean() for n in NAMES)
    log(f"  {name:15s} [{SCEN[name][0]}] n {g.n.mean():7.1f} | " + " | ".join(
        f"{n} {g[f'A_{n}'].mean():5.1f}/{g[f'X_{n}'].mean():5.1f}/{g[f'XS_{n}'].mean():5.1f}" for n in NAMES)
        + f" | X 합 {xs:6.1f} ({xs / g.n.mean():.3f}) | fold 0 X 합 {sum(g[f'X0_{n}'].mean() for n in NAMES):5.1f}")
nd = pd.DataFrame(sorted(NEED), columns=["i", "j", "pair"])
# OOF(m18) 묶음 쌍도 포함되었는지 확인
need_oof = set()
for n in NAMES:
    P = partners(cl, (top2(G) == np.sort([L[PAIRS[n][0]], L[PAIRS[n][1]]])).all(1))
    for i, js in P.items():
        for j in js:
            need_oof.add((int(i), int(j), n))
miss = need_oof - NEED
for t in miss:
    NEED.add(t)
nd = pd.DataFrame(sorted(NEED), columns=["i", "j", "pair"])
nd["id_i"] = train.id.values[nd.i]
nd["id_j"] = train.id.values[nd.j]
nd.to_parquet(OUT / "needed_pairs.parquet", index=False)
log(f"\n  필요한 순서쌍(src_i ≠ src_j) {len(nd)}개 (OOF G로만 생기는 쌍 {len(miss)}개 더함) | 쌍별 "
    + ", ".join(f"{n} {int((nd.pair == n).sum())}" for n in NAMES)
    + f" | P 그룹만이면 아래 | 저장 {OUT / 'needed_pairs.parquet'}")
log(f"  참고: A 안 모든 순서쌍이면 " + ", ".join(f"{n} {int(AH[n].sum()) * (int(AH[n].sum()) - 1)}" for n in NAMES))

# ---------------------------------------------------------------- 4. 학습 데이터 짝 수
log(f"\n== 4. 학습 데이터 짝 (design 3.3절 규칙) {el()}")
MD = ROOT / "data/aug_pairs/matched_v14"
FILES = {"gem": "pair_gemini37_38_matched_clean", "glm": "pair_glm53_flash_matched_clean",
         "fg53": "pair_fable_glm53_matched_clean", "fgfl": "pair_fable_glm53flash_matched_clean"}
low_txt = set()
for n in ("glm", "fg53"):
    p = pd.read_parquet(MD / f"{FILES[n]}.parquet")
    low_txt |= set(p.loc[(p.model == "glm-5.3") & (p.gen_reasoning == "low"), "text"])
pool_gr = pd.read_parquet(ROOT / "data/open-pool/ntl_open_pool.parquet", columns=["text", "model", "gen_reasoning"])
low_txt |= set(pool_gr.loc[(pool_gr.model == "glm-5.3") & (pool_gr.gen_reasoning == "low"), "text"])
tri = pd.read_parquet(MD / "triples_fable_glm53_flash_v14.parquet")
train_norm = set(pd.Series(TEXT).str.lower().str.split().str.join(" "))
for n in NAMES:
    a, bb = PAIRS[n]
    p = pd.read_parquet(MD / f"{FILES[n]}.parquet")
    pc = p.groupby("prompt_canon")
    rows = []
    for k, g in pc:
        ta = g.loc[g.model == a, "text"].tolist()
        tb = g.loc[g.model == bb, "text"].tolist()
        if len(ta) == 1 and len(tb) == 1:
            rows.append((k, ta[0], tb[0], "pair_file"))
    have = {r[0] for r in rows}
    if n != "gem":
        for k, g in tri[tri.model.isin([a, bb])].groupby("prompt_canon"):
            if k in have:
                continue
            ta = g.loc[g.model == a, "text"].tolist()
            tb = g.loc[g.model == bb, "text"].tolist()
            if len(ta) == 1 and len(tb) == 1:
                rows.append((k, ta[0], tb[0], "triples"))
    t = pd.DataFrame(rows, columns=["prompt_canon", "ta", "tb", "from"])
    n0 = len(t)
    npf0 = int((t["from"] == "pair_file").sum())
    glm53 = "ta" if a == "glm-5.3" else ("tb" if bb == "glm-5.3" else None)
    lowm = t[glm53].isin(low_txt) if glm53 else pd.Series(False, index=t.index)
    nrm = lambda s: s.str.lower().str.split().str.join(" ")
    leak = nrm(t.ta).isin(train_norm) | nrm(t.tb).isin(train_norm)
    t = t[~lowm & ~leak]
    log(f"  {n}: 짝 파일 {npf0}개 중 남음 "
        f"{int((t['from'] == 'pair_file').sum())} | 3자 짝에서 더함 {int((t['from'] == 'triples').sum())} | glm-5.3 low 제외 {int(lowm.sum())} "
        f"| train 누수 제외 {int(leak.sum())} | 최종 {len(t)}짝 (처음 {n0})")
pool = pd.read_parquet(ROOT / "data/open-pool/ntl_open_pool.parquet", columns=["model", "prompt_canon"])
pool = pool[pool.prompt_canon.notna()]
for n in NAMES:
    a, bb = PAIRS[n]
    s = pool[pool.model.isin([a, bb])].groupby("prompt_canon").model.nunique()
    log(f"  참고 풀 묶음(prompt_canon)에 두 라벨이 모두 있는 묶음 {n}: {int((s == 2).sum())}개")
log(f"\n== S2 기준 계산 끝 {el()}")
