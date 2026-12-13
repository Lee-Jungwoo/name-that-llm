"""v21-H60 묶음 구조 대리 틀(design 9822c39 2장). 다음 카드가 import해 씀: `make_frame(name, r, ctx)`.

ctx = load_ctx()  # train 글 · prompt · 라벨 · fold (+ D13이면 Open Pool 채우개)
fr = make_frame('K2', r, ctx)  -> dict(src, scored, G, nb, texts)
  src    : 판 행마다 수치를 빌릴 train 행 번호(채우개는 같은 라벨 train 행)
  scored : 채점할 행(train 행만 True)
  G      : 되찾은 묶음 번호(A infer.py TF-IDF capped_agglo thr 0.15, cap 18; SINGLE은 모두 크기 1, Q04는 참 묶음)
  nb     : 같은 묶음 안 다른 행 중 판 TF-IDF 코사인 ≥ 0.12인 수(R1d-02 n_i)
틀 이름: FULL · UNEVEN · P19 · SINGLE · K2 · K13 · D13 · F1 · Q04
"""
import sys, zlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / 'analysis_v21/H9_ideas2', ROOT / 'analysis_v21/H50_noinj', ROOT / 'tools/eval', ROOT / 'analysis_v21/H11_s10pre/src'):
    sys.path.insert(0, str(p))
from e2_real import capped_agglo  # noqa: E402  (A infer.py 그대로)
from ntl_eval import LABELS  # noqa: E402

N_TE = 4053          # test 행 수(v21-H56 design)
NB_THR = 0.12        # kiyotomokuroda 강한 이웃 문턱
REPS = dict(FULL=1, SINGLE=1, UNEVEN=5, P19=20, K2=20, K13=20, D13=5, F1=5, Q04=5)


def tfidf_sim(texts):
    v = TfidfVectorizer(sublinear_tf=True, stop_words='english', min_df=2, max_df=0.05)
    X = v.fit_transform(texts); return (X @ X.T).toarray()


def neighbours(sim, G):
    same = G[:, None] == G[None, :]; np.fill_diagonal(same, False)
    return ((sim >= NB_THR) & same).sum(1)


def load_ctx(with_pool=False):
    tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv')
    y = np.array([LABELS.index(m) for m in tr.model.values]); pid = np.unique(tr.prompt_id.astype(str).values, return_inverse=True)[1]
    P = np.array(sorted(tr.prompt_id.unique())); np.random.RandomState(0).shuffle(P)
    fold = tr.prompt_id.map({p: i % 5 for i, p in enumerate(P)}).values.astype(int)   # B0 분할(judge_h20.load_base와 같음)
    ctx = dict(tr=tr, y=y, pid=pid, fold=fold, texts=tr.text.fillna('').astype(str).values)
    if with_pool:
        d = pd.read_parquet(ROOT / 'data/open-pool/ntl_open_pool.parquet', columns=['text', 'model', 'prompt_group'])
        d = d[d.model.isin(LABELS)].reset_index(drop=True)
        g = d.prompt_group.astype('category').cat.codes.values
        order = np.argsort(g, kind='stable'); gs = g[order]; cut = np.flatnonzero(np.diff(gs)) + 1
        ctx['pool_text'] = d.text.fillna('').astype(str).values; ctx['pool_y'] = np.array([LABELS.index(m) for m in d.model.values])
        ctx['pool_groups'] = np.split(order, cut)
        ctx['by_label'] = [np.flatnonzero(y == c) for c in range(len(LABELS))]
    return ctx


def _agglo_frame(ctx, src, texts, scored=None):
    sim = tfidf_sim(texts); G = capped_agglo(sim, 18, 0.15); G = np.unique(G, return_inverse=True)[1]
    return dict(src=np.asarray(src), scored=np.ones(len(src), bool) if scored is None else scored, G=G, nb=neighbours(sim, G), texts=texts)


def make_frame(name, r, ctx):
    rs = np.random.RandomState(600 + r + zlib.crc32(name.encode()) % 1000)
    y, pid, T = ctx['y'], ctx['pid'], ctx['texts']; N = len(y); up = np.unique(pid)
    if name == 'SINGLE':
        return dict(src=np.arange(N), scored=np.ones(N, bool), G=np.arange(N), nb=np.zeros(N, int), texts=T)
    if name == 'FULL':
        return _agglo_frame(ctx, np.arange(N), T)
    if name == 'UNEVEN':
        keep = rs.permutation(np.linspace(0.28, 1, len(LABELS))); src = np.flatnonzero(rs.rand(N) < keep[y]); return _agglo_frame(ctx, src, T[src])
    if name == 'P19':
        src = np.flatnonzero(rs.rand(N) < 0.19); return _agglo_frame(ctx, src, T[src])
    if name in ('K2', 'K13', 'D13'):
        src = np.concatenate([rs.choice(np.flatnonzero(pid == p), 2 if name == 'K2' else rs.randint(1, 4), replace=False) for p in up])
        if name != 'D13':
            return _agglo_frame(ctx, src, T[src])
        need = N_TE - len(src); ptxt, prow = [], []
        for gi in rs.permutation(len(ctx['pool_groups'])):
            rows = ctx['pool_groups'][gi]; py = ctx['pool_y'][rows]
            first = rows[np.unique(py, return_index=True)[1]]           # 모델마다 한 글
            take = rs.permutation(first)[:min(rs.randint(1, 4), need - len(prow))]
            prow += list(take)
            if len(prow) >= need: break
        prow = np.array(prow); donor = np.array([rs.choice(ctx['by_label'][c]) for c in ctx['pool_y'][prow]])
        src2 = np.r_[src, donor]; scored = np.r_[np.ones(len(src), bool), np.zeros(len(donor), bool)]
        fr = _agglo_frame(ctx, src2, np.r_[T[src], ctx['pool_text'][prow]], scored); fr['pool_rows'] = prow; return fr
    if name in ('F1', 'Q04'):
        import repro_h50 as RH   # H50 재현기 sample() 그대로(씨앗 200 + r)
        acc = dict(merged_rows=0)
        ix, G, _ = RH.sample(RH.FRAMES[name], np.random.RandomState(200 + r), pid, ctx['fold'], y, T, acc)
        G = np.unique(G, return_inverse=True)[1]; sim = tfidf_sim(T[ix])
        return dict(src=ix, scored=np.ones(len(ix), bool), G=G, nb=neighbours(sim, G), texts=T[ix])
    raise KeyError(name)


if __name__ == '__main__':   # 틀 모양만(값 없음): 크기 분포 · 라벨 겹침
    ctx = load_ctx(with_pool='D13' in sys.argv[1:])
    for nm in sys.argv[1:]:
        fr = make_frame(nm, 0, ctx); sz = np.bincount(fr['G']); yy = ctx['y'][fr['src']]
        dup = sum(len(np.unique(yy[fr['G'] == g])) < sz[g] for g in np.flatnonzero(sz >= 2))
        print(nm, 'rows', len(fr['src']), 'scored', int(fr['scored'].sum()), 'groups>=2', int((sz >= 2).sum()), 'dup', int(dup),
              'size hist', np.bincount(sz)[1:].tolist()[:18], 'nb mean', round(float(fr['nb'].mean()), 2))
