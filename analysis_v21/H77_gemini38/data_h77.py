"""v21-H77 data: Gemini 3.7 vs 3.8 labelled texts with a checked served model (design.md 1, rules fixed before any training).

Sources
  P  Open Pool v22 (crtproduction/name-that-llm-open-pool, 12-08; local copy out/v20/T/pool22/ntl_open_pool.parquet)
     keep: model in {gemini-3.7-flash, gemini-3.8-flash} and gen_served_model names the same version (API response model field),
           not flag_kb_proxy, not flag_kb_proxy_after_ruling, gen_route without kaggle|benchmark|proxy (host ruling #752084),
           not flag_train_prompt_regen, not flag_near_train_prompt.
  V  colajia/ntllm-vertex-gemini-aug synth_gemini_aug_v2.parquet (CC0-1.0, 12-02; NOT in the Open Pool): Vertex AI publisher
     endpoints per README (no per-row model field -> evidence 'README'), 3.7 / 3.8 on the same prompts.
  Not used: kirderf/ntl-proxy-gens · ntl-stage1-proxy (Kaggle Benchmarks model proxy -> banned, memory kaggle-benchmarks-proxy-banned).
Common rules: 30 <= words <= 300; normalised-text dedup across sources (a text seen with both labels is dropped);
  overlap with the competition: exact normalised text and first-25-word key vs train.csv + test.csv -> drop;
  word TF-IDF (1-2 gram, fit on train + candidates) max cosine to any train text >= 0.30 -> drop (v20-H17 rule).
Split: prompt groups (pool prompt_group / colajia prompt_id), 5 % of groups -> dev (curve only).
Balance: per class n = min(#3.7, #3.8) after the rules; 3.8 keeps same-prompt matched sources first, the rest by seed 77.
Reference panel (judge only, never trained): scuthyx/ntl-eval-and-clean-pool eval_panels_2170 Gemini 3.7/3.8 rows minus exact training texts.

  .venv/bin/python -I -W ignore analysis_v21/H77_gemini38/data_h77.py <colajia v2 parquet> <scuthyx eval_panels parquet>
  -> out/v21/H77/data/{h77_train.parquet, h77_panel.parquet, data_meta.json}, analysis_v21/H77_gemini38/logs/data.log
"""
import hashlib, json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
OUT = ROOT / 'out/v21/H77/data'
POOL = ROOT / 'out/v20/T/pool22/ntl_open_pool.parquet'
LAB = {'gemini-3.7-flash': 0, 'gemini-3.8-flash': 1}
MATCHED = ('c0nn1e/', 'colajia/', 'alperen5252525/', 'lxdlxdlxd/')
COS_MAX = 0.30


def norm(t):
    return re.sub(r'\s+', ' ', str(t)).strip().lower()


def key25(t):
    return ' '.join(norm(t).split()[:25])


def main():
    vpath, ppath = Path(sys.argv[1]), Path(sys.argv[2])
    OUT.mkdir(parents=True, exist_ok=True); log = []
    pr = lambda *a: (print(*a), log.append(' '.join(str(x) for x in a)))
    pr('sha256 pool22', hashlib.sha256(POOL.read_bytes()).hexdigest()[:16], 'colajia v2', hashlib.sha256(vpath.read_bytes()).hexdigest()[:16],
       'panel', hashlib.sha256(ppath.read_bytes()).hexdigest()[:16])
    d = pd.read_parquet(POOL)
    g = d[d.model.isin(list(LAB))].copy()
    ver = np.where(g.model == 'gemini-3.8-flash', '3.8', '3.7')
    sm = g.gen_served_model.fillna('').str.lower(); rt = g.gen_route.fillna('').str.lower()
    g['served_ok'] = [v in s for v, s in zip(ver, sm)]
    g['kb'] = (g.flag_kb_proxy.fillna(False).astype(bool) | g.flag_kb_proxy_after_ruling.fillna(False).astype(bool)
               | rt.str.contains('kaggle|benchmark|proxy'))
    g['trp'] = g.flag_train_prompt_regen.fillna(False).astype(bool) | g.flag_near_train_prompt.fillna(False).astype(bool)
    pr('pool22 gemini 3.7/3.8 rows', dict(g.model.value_counts()))
    pr('  served-model field names the label', dict(g[g.served_ok].model.value_counts()))
    pr('  ... and not KB proxy', dict(g[g.served_ok & ~g.kb].model.value_counts()))
    P = g[g.served_ok & ~g.kb & ~g.trp]
    pr('  ... and not train-prompt regen/near', dict(P.model.value_counts()))
    P = pd.DataFrame(dict(text=P.text.values, y=P.model.map(LAB).values, source=P.source_dataset.values, license=P.source_license.values,
                          group='P:' + P.prompt_group.astype(str).values, evidence='served_model:' + P.gen_served_model.astype(str).values,
                          route=P.gen_route.astype(str).values))
    V = pd.read_parquet(vpath); V = V[V.model.isin(list(LAB))]
    V = pd.DataFrame(dict(text=V.text.values, y=V.model.map(LAB).values, source='colajia/ntllm-vertex-gemini-aug', license='CC0-1.0',
                          group='V:' + V.prompt_id.astype(str).values, evidence='README: Vertex AI publisher endpoint', route='vertex-ai(global)'))
    pr('colajia v2 rows', dict(V.y.value_counts()))
    A = pd.concat([P, V], ignore_index=True)
    A['nw'] = A.text.str.split().str.len(); n0 = len(A)
    A = A[(A.nw >= 30) & (A.nw <= 300)]; pr('words 30..300 drop', n0 - len(A))
    A['nt'] = A.text.map(norm)
    both = A.groupby('nt').y.nunique(); bad = set(both[both > 1].index)
    n0 = len(A); A = A[~A.nt.isin(bad)].drop_duplicates('nt'); pr('dedup / both-label drop', n0 - len(A), 'both-label texts', len(bad))
    tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv'); te = pd.read_csv(ROOT / 'data/name-that-llm/test.csv')
    comp = pd.concat([tr.text, te.text]); cn = set(comp.map(norm)); ck = set(comp.map(key25))
    ex = A.nt.isin(cn); pk = A.text.map(key25).isin(ck)
    pr('overlap exact text with train+test', int(ex.sum()), '| first-25-word key', int(pk.sum()))
    A = A[~ex & ~pk]
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2).fit(pd.concat([tr.text, A.text]))
    Xt = vec.transform(tr.text); Xa = vec.transform(A.text)
    mx = np.zeros(len(A))
    for i in range(0, len(A), 2000):
        mx[i:i + 2000] = (Xa[i:i + 2000] @ Xt.T).max(1).toarray().ravel()
    A['max_cos_train'] = mx
    pr('max cos to train: q50 %.3f q99 %.3f max %.3f; >=0.30 %d, >=0.50 %d, >=0.80 %d' % (np.median(mx), np.quantile(mx, .99), mx.max(),
       (mx >= .3).sum(), (mx >= .5).sum(), (mx >= .8).sum()))
    A = A[A.max_cos_train < COS_MAX]
    pr('after overlap rules', dict(A.y.value_counts()))
    rng = np.random.RandomState(77)
    gr = np.array(sorted(A.group.unique())); dev_g = set(rng.choice(gr, int(round(0.05 * len(gr))), replace=False))
    A['split'] = np.where(A.group.isin(dev_g), 'dev', 'train')
    A['matched'] = A.source.str.startswith(MATCHED)
    T = A[A.split == 'train']; n = int(T.y.value_counts().min())
    keep = []
    for c in (0, 1):
        t = T[T.y == c]; t = t.iloc[rng.permutation(len(t))]
        t = pd.concat([t[t.matched], t[~t.matched]]).iloc[:n]; keep.append(t)
    T = pd.concat(keep); D = A[A.split == 'dev']
    D = pd.concat([D[D.y == c].sample(min((D.y == c).sum(), int(D.y.value_counts().min())), random_state=77) for c in (0, 1)])
    F = pd.concat([T, D]).reset_index(drop=True)
    F['id'] = ['h77_%06d' % i for i in range(len(F))]
    pr('final train per class', n, '| dev', dict(D.y.value_counts()))
    tab = (F.groupby(['source', 'license', 'route', 'split', 'y']).size().unstack(['split', 'y'], fill_value=0))
    pr('table source x (split, y):\n' + tab.to_string())
    ev = F.assign(ev=F.evidence.str.replace(r':.*', '', regex=True)).groupby(['ev', 'y']).size().unstack(fill_value=0)
    pr('evidence kind x y:\n' + ev.to_string())
    F[['id', 'text', 'y', 'source', 'license', 'group', 'evidence', 'route', 'split', 'matched', 'max_cos_train']].to_parquet(OUT / 'h77_train.parquet', index=False)
    # reference panel (judge only)
    Q = pd.read_parquet(ppath); Q = Q[Q.model.isin(list(LAB))].copy()
    Q['nt'] = Q.text.map(norm); fn = set(F.text.map(norm)); n0 = len(Q)
    Q = Q[~Q.nt.isin(fn) & ~Q.nt.isin(cn)]
    pr('panel gemini 3.7/3.8', n0, '-> minus exact training/competition texts', len(Q), dict(Q.model.value_counts()))
    Q = pd.DataFrame(dict(id='pan_' + Q.split_id.astype(str).values, text=Q.text.values, y=Q.model.map(LAB).values, source=Q.source.values, split=Q.split.values))
    Q.to_parquet(OUT / 'h77_panel.parquet', index=False)
    meta = dict(n_train_per_class=n, n_dev=int(len(D)), n_panel=int(len(Q)), cos_max=COS_MAX,
                sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (OUT / 'h77_train.parquet', OUT / 'h77_panel.parquet')})
    (OUT / 'data_meta.json').write_text(json.dumps(meta, indent=1)); pr(json.dumps(meta))
    (HERE / 'logs').mkdir(exist_ok=True); (HERE / 'logs/data.log').write_text('\n'.join(log) + '\n')


if __name__ == '__main__':
    main()
