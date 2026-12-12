"""v21-H46 대리(design.md): H19 셀(K1 꼴, W 0.25, rt head + n-gram head, Gemini n-gram 끔)에서 Claude n-gram head 자료만 바꿈.
    a  = adisak(H19 배포 판, head_D0)            ← 지금 자료
    b  = adisak + H46 생성 글(본 판정, R74: b vs a)
    c  = adisak + kaanef new_prompt(H26 D5, 참고)
    d  = adisak + kaanef + H46(참고: kaanef 위에 더 보태는지)
    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I analysis_v21/H46_claudegen/measure_h46.py <gen_tag ...> > logs/measure.log
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v21/H17_resid')); sys.path.insert(0, str(ROOT / 'analysis_v20/H2_cellretrain'))
import measure_h17 as M  # noqa: E402
from pool_overlap import key  # noqa: E402
from scipy.sparse import hstack  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import SGDClassifier  # noqa: E402

H26 = ROOT / 'out/v21/H26'; GEN = ROOT / 'out/v21/H46'; OUT = GEN / 'measure'; OUT.mkdir(parents=True, exist_ok=True)
W = 0.25; log = M.log
CL = M.FAMS['claude']; NAMES = [M.LABELS[c] for c in CL]


def claude_head(D, texts):
    """measure_h26.fit_heads의 Claude 무리 부분 그대로(TF-IDF char_wb 3–5 + word 1–2, SGD log_loss)."""
    d = D[D.model.isin(NAMES)]; yy = d.model.map({n: i for i, n in enumerate(NAMES)}).values
    vc = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True, max_features=200000, min_df=3, dtype=np.float32)
    vw = TfidfVectorizer(analyzer='word', ngram_range=(1, 2), sublinear_tf=True, max_features=200000, min_df=2, lowercase=False, dtype=np.float32)
    Xa = hstack([vc.fit_transform(d.text.values), vw.fit_transform(d.text.values)]).tocsr()
    Xt = hstack([vc.transform(texts), vw.transform(texts)]).tocsr()
    sgd = SGDClassifier(loss='log_loss', alpha=2e-6, class_weight='balanced', max_iter=15, tol=None, random_state=0).fit(Xa, yy)
    log(f'  claude head rows {len(d)} counts {np.bincount(yy, minlength=5).tolist()}')
    return sgd.predict_proba(Xt)


def run(logA, y, fold, pid, X, heads, off={'gemini'}):
    predA = logA.argmax(1); pred = predA.copy()
    for fam, cols in M.FAMS.items():
        isf = np.isin(y, cols); routed = np.isin(predA, cols)
        for k in range(5):
            app = np.flatnonzero((fold == k) & routed); m = (fold != k) & isf
            hp, _ = M.fit_head(X[m], np.array([cols.index(v) for v in y[m]]), pid[m])
            s = logA[app][:, cols] + W * np.log(hp(X[app]) + 1e-9)
            if fam not in off: s = s + W * np.log(heads[fam][app] + 1e-9)
            new = np.asarray(cols)[s.argmax(1)]
            if (new != predA[app]).sum() / len(app) <= M.MAXCH: pred[app] = new
    return pred


def main(tags):
    tr, logA, y, fold = M.load_base(); pid = tr.prompt_id.values; predA = logA.argmax(1); texts = tr.text.fillna('').astype(str).values
    te = pd.read_csv(ROOT / 'data/name-that-llm/test.csv')
    ad = pd.read_parquet(ROOT / 'out/v20/H18/ds/rows_h18_adisak.parquet', columns=['text', 'model', 'key'])
    bad = set(map(key, list(texts) + list(te.text.fillna('').astype(str)))) | set(ad.key)
    k = pd.read_parquet(H26 / 'ext_kaanef/claude_generations.parquet', columns=['text', 'model', 'prompt_type'])
    k = k[(k.prompt_type == 'new_prompt') & k.model.isin(M.LABELS)].copy(); k['key'] = [key(t) for t in k.text.fillna('')]
    k = k[~k.key.isin(bad)].drop_duplicates('key')
    G = pd.concat([pd.read_parquet(GEN / f'gen_{t}.parquet') for t in tags], ignore_index=True)
    n0 = len(G); G = G[G.keep].copy(); G['key'] = [key(t) for t in G.text]
    G = G[~G.key.isin(bad | set(k.key))].drop_duplicates('key')
    log(f'H46 생성 {n0} → keep · 키 뺀 뒤 {len(G)} {G.model.value_counts().to_dict()}; kaanef new_prompt {len(k)}')
    h0 = dict(np.load(H26 / 'head_D0.npz')); h5 = dict(np.load(H26 / 'head_D5.npz'))
    cols = ['text', 'model']
    pa = claude_head(ad[cols], texts)
    sc = float(np.abs(pa - h0['claude']).max()); log(f'자기 대조: adisak Claude head 다시 맞춤 vs head_D0 max|Δ| {sc:.2e}')
    assert sc < 1e-4, '코드 일치 실패'
    pb = claude_head(pd.concat([ad[cols], G[cols]]), texts)
    pd_ = claude_head(pd.concat([ad[cols], k[cols], G[cols]]), texts)
    variants = dict(a=h0['claude'], b=pb, c=h5['claude'], d=pd_)
    np.savez_compressed(OUT / 'claude_heads.npz', **variants)
    yc = np.isin(y, CL); ycl = np.array([CL.index(v) if v in CL else -1 for v in y])
    ha = {v: round(float(np.mean([(p[yc].argmax(1)[ycl[yc] == i] == i).mean() for i in range(5)])), 4) for v, p in variants.items()}
    log('Claude head 단독 무리 안 BA(정답 Claude 행)', ha)
    S = np.load(ROOT / 'out/v21/H17/sty_feats.npz')['S']; T = np.load(ROOT / 'out/v12/H10/tok_feats.npz', allow_pickle=True)['X'].astype(np.float64)
    rs = np.random.RandomState(3); g = np.empty(len(y), dtype=object)
    for p in np.unique(pid):
        rows = rs.permutation(np.flatnonzero(pid == p))
        for s in range(0, len(rows), 3): g[rows[s:s + 3]] = f'{p}_{s}'
    res = dict(n_gen=int(len(G)), gen_counts=G.model.value_counts().to_dict(), n_kaanef=int(len(k)), head_alone=ha, selfcheck=sc)
    for tag, grp in (('full', pid), ('m3', g.astype(str))):
        X = np.c_[S, M.rel(S, grp), T]; P = {}
        for v, pc in variants.items():
            hz = dict(h0); hz['claude'] = pc; P[v] = run(logA, y, fold, pid, X, hz)
            r = M.paired(y, predA, P[v], pid, np.random.RandomState(0)); r['fam'] = M.fam_breakdown(y, predA, P[v]); res[f'{tag}_{v}_vsA'] = r
            log(f'[{tag}] K1_{v} vs A: Δ {r["delta"]:+.4f} {r["ci95"]} 2SD {r["two_sd"]} 고침 {r["fix"]} / 망침 {r["brk"]} 무리 {r["fam"]}')
            np.save(OUT / f'pred_{tag}_{v}.npy', P[v])
        for a, b, card in (('a', 'b', 'R74'), ('a', 'c', 'ref_kaanef'), ('c', 'd', 'ref_H46_over_kaanef')):
            rd = M.paired(y, P[a], P[b], pid, np.random.RandomState(0)); rd['fam'] = M.fam_breakdown(y, P[a], P[b])
            ok = rd['delta'] >= rd['two_sd'] and rd['ci95'][0] > 0
            v = 'PASS' if ok else ('묶음' if rd['delta'] > 0 else '이득 없음'); res[f'{tag}_{card}'] = dict(rd, verdict=v)
            pre = '판정 입력' if (tag == 'full' and card == 'R74') else '참고(판정 아님)'
            log(f'{pre} [{tag}] {card} K1_{b} vs K1_{a}: {v} — Δ {rd["delta"]:+.4f} [{rd["ci95"][0]:+.4f}, {rd["ci95"][1]:+.4f}] (2 SD {rd["two_sd"]:.4f}), '
                f'고침 {rd["fix"]} / 망침 {rd["brk"]}; Claude {rd["fam"]["claude"]}')
    (OUT / 'res_h46.json').write_text(json.dumps(res, indent=1, default=str, ensure_ascii=False))
    log('== H46 MEASURE DONE')


if __name__ == '__main__':
    main(sys.argv[1:])
