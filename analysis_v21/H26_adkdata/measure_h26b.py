"""v21-H26 덧붙임 7장: D5 kaanef(Claude만) · D6 ocorp · D7 roww. measure_h26의 head · 판정 그대로.
    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I analysis_v21/H26_adkdata/measure_h26b.py D5 D6 D7
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_h26 as H  # noqa: E402
from measure_h26 import M, OUT, ROOT, ADK, key, log, TfidfVectorizer, LogisticRegression, hstack, SGDClassifier  # noqa: E402


def fit_heads_w(D, texts, fams, wts=None, seed_shuffle=7):
    P, Ps, counts = {}, {}, {}
    for fam in fams:
        cols = M.FAMS[fam]; names = [M.LABELS[c] for c in cols]; msk = D.model.isin(names).values; d = D[msk]
        sw = None if wts is None else wts[msk]
        yy = d.model.map({n: i for i, n in enumerate(names)}).values; counts[fam] = np.bincount(yy, minlength=len(cols)).tolist()
        vc = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True, max_features=200000, min_df=3, dtype=np.float32)
        vw = TfidfVectorizer(analyzer='word', ngram_range=(1, 2), sublinear_tf=True, max_features=200000, min_df=2, lowercase=False, dtype=np.float32)
        Xa = hstack([vc.fit_transform(d.text.values), vw.fit_transform(d.text.values)]).tocsr(); Xt = hstack([vc.transform(texts), vw.transform(texts)]).tocsr()
        sgd = lambda: SGDClassifier(loss='log_loss', alpha=2e-6, class_weight='balanced', max_iter=15, tol=None, random_state=0)
        P[fam] = sgd().fit(Xa, yy, sample_weight=sw).predict_proba(Xt)
        Ps[fam] = sgd().fit(Xa, np.random.RandomState(seed_shuffle).permutation(yy), sample_weight=sw).predict_proba(Xt)
        log(f'  head {fam} rows {len(d)} counts {counts[fam]}')
    return P, Ps, counts


def main(names):
    tr, logA, y, fold = M.load_base(); pid = tr.prompt_id.values; texts = tr.text.fillna('').astype(str).values; predA = logA.argmax(1)
    te = pd.read_csv(ROOT / 'data/name-that-llm/test.csv')
    bad = set(map(key, list(texts) + list(te.text.fillna('').astype(str))))
    ad = pd.read_parquet(ROOT / 'out/v20/H18/ds/rows_h18_adisak.parquet', columns=['text', 'model', 'key']); ad['src'] = ADK; bad |= set(ad.key)
    z0 = np.load(OUT / 'head_D0.npz'); P0 = {f: z0[f] for f in M.FAMS}
    for nm in names:
        wts = None
        if nm == 'D5':
            k = pd.read_parquet(ROOT / 'out/v21/H26/ext_kaanef/claude_generations.parquet', columns=['text', 'model', 'prompt_type'])
            n0 = len(k); k = k[(k.prompt_type == 'new_prompt') & k.model.isin(M.LABELS)].copy(); k['key'] = [key(t) for t in k.text.fillna('')]
            k = k[~k.key.isin(bad)].drop_duplicates('key'); k['src'] = 'kaanefekeles'; log(f'kaanef {n0} → new_prompt · 키 뺀 뒤 {len(k)} {k.model.value_counts().to_dict()}')
            D = pd.concat([ad, k[['text', 'model', 'src', 'key']]]); fams = ['claude']
        elif nm == 'D6':
            w = pd.read_parquet(ROOT / 'data/response-corpus/external_short_wide.parquet')
            o = w.melt(id_vars=['id', 'prompt'], var_name='model', value_name='text').dropna(subset=['text'])
            n0 = len(o); o['key'] = [key(t) for t in o.text]; o = o[~o.key.isin(bad)].drop_duplicates('key'); o['src'] = 'olegzholobov'
            log(f'ocorp {n0} → 키 뺀 뒤 {len(o)} {o.model.value_counts().to_dict()}')
            D = H.cap(pd.concat([ad, o[['text', 'model', 'src', 'key']]])); fams = list(M.FAMS)
        elif nm == 'D7':
            parts = H.load_sources(texts, te.text.fillna('').astype(str).values); D = H.build('D3', parts, texts)[0].reset_index(drop=True)
            s = D.sample(n=20000, random_state=0).text.values
            V = TfidfVectorizer(ngram_range=(1, 2), max_features=50000, sublinear_tf=True).fit(np.r_[texts, s])
            lr = LogisticRegression(C=1.0, max_iter=300, class_weight='balanced').fit(V.transform(np.r_[texts, s]), np.r_[np.ones(len(texts)), np.zeros(len(s))])
            p = lr.predict_proba(V.transform(D.text.values))[:, 1]; wts = np.clip(p / (1 - p + 1e-9), 0.2, 5.0); wts = wts / wts.mean()
            log(f'roww: 무게 분위 {np.percentile(wts, [5, 25, 50, 75, 95]).round(3).tolist()}, 출처별 평균 {pd.Series(wts).groupby(D.src.values).mean().sort_values().round(3).head(8).to_dict()}')
            fams = list(M.FAMS)
        P, Ps, counts = fit_heads_w(D, texts, fams, wts)
        Pf = {f: P.get(f, P0[f]) for f in M.FAMS}; Psf = {f: Ps.get(f, P0[f]) for f in M.FAMS}
        fn = lambda fam, rows, P=Pf: P[fam][rows]; fns = lambda fam, rows, Ps=Psf: Ps[fam][rows]
        r, pr = M.judge(nm, logA, y, fold, pid, head_fn=fn); rsh, _ = M.judge(nm + 's', logA, y, fold, pid, head_fn=fns)
        refs = {w_: M.judge(nm, logA, y, fold, pid, head_fn=fn, w=w_)[0]['delta'] for w_ in (0.25, 1.0)}
        v = M.verdict(r, rsh); skipped = {f: sum(not i['applied'] for i in v_) for f, v_ in r['info'].items()}
        ha = {}
        for fam, cols in M.FAMS.items():
            m = np.flatnonzero(np.isin(y, cols)); hp = Pf[fam][m].argmax(1); yy = np.array([cols.index(t) for t in y[m]])
            ha[fam] = round(float(np.mean([(hp[yy == i] == i).mean() for i in range(len(cols))])), 4)
        res = dict(name=nm, rows=len(D), counts=counts, main=r, shuf=dict(delta=rsh['delta'], fix=rsh['fix'], brk=rsh['brk']), ref_w=refs, head_alone_within=ha, skipped=skipped, verdict=v)
        np.save(OUT / f'pred_{nm}.npy', pr); np.savez_compressed(OUT / f'head_{nm}.npz', **Pf)
        refs_cmp = [('D0', 'vs_D0')] + ([('D3', 'vs_D3')] if nm == 'D7' and (OUT / 'pred_D3.npy').exists() else [])
        for b, tag in refs_cmp:
            rd = M.paired(y, np.load(OUT / f'pred_{b}.npy'), pr, pid, np.random.RandomState(0)); res[tag] = rd
            g = 'PASS(자료 이득)' if (rd['delta'] >= rd['two_sd'] and rd['ci95'][0] > 0) else ('묶음' if rd['delta'] > 0 else '이득 없음')
            log(f'판정 입력 {nm} {tag}: {g} — Δ {rd["delta"]:+.4f} [{rd["ci95"][0]:+.4f}, {rd["ci95"][1]:+.4f}] (2 SD {rd["two_sd"]:.4f}), 고침 {rd["fix"]} / 망침 {rd["brk"]}')
            if tag == 'vs_D0': res['data_verdict'] = g
        res['gemini_open'] = bool(skipped['gemini'] <= 1 and r['fam']['gemini']['fix'] > r['fam']['gemini']['brk'])
        line = (f"판정 입력 {nm}: {v} — Δ {r['delta']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] (2 SD {r['two_sd']:.4f}, f {r['f']:.4f}), 고침 {r['fix']} / 망침 {r['brk']}; "
                f"뒤섞음 Δ {rsh['delta']:+.4f}; W 0.25 {refs[0.25]:+.4f} · 1.0 {refs[1.0]:+.4f}; 건너뜀 {skipped}; Gemini 열림 {res['gemini_open']}; 무리별 {r['fam']}; head 단독 {ha}")
        res['line'] = line; log(line); (OUT / f'res_{nm}.json').write_text(json.dumps(res, indent=1, default=str, ensure_ascii=False))
    log('done')


if __name__ == '__main__':
    main(sys.argv[1:])
