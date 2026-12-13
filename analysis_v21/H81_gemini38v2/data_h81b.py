"""v21-H81 v2-B data (design.md 4 + addendum A1, rules fixed before any v2-A / v2-B result).

Sources (raw files in out/v21/H81/raw/, downloaded 12-13 20:4x; versions in logs/data_b.log):
  (1) Platinum 3.7, dated before 3.8 existed (09-02): mild-rgb/eli5-human-vs-ai (CC-BY-4.0, HF sha ce97b32a, 08-23),
      mild-rgb/aita-human-vs-ai (Apache-2.0, 621a05db, 08-25), Zenodo 22168870 (CC-BY-4.0, 08-29) -> no gate; unmatched (no 3.8 twin).
  (2) Gold 3.7 (Zenodo 22307425 / 22662006 / 22695702): not parsed — (1) alone fills the 2,000-row unmatched cap (design 4).
  (3) matched 3.7 + 3.8, gate required: VoightKampffLabs/slop-detect-dataset-v6 kind 1 = 'mirror' (CC-BY-4.0, 2cacb746, upload 11-17;
      group = doc_id), Zenodo 23541076 eHomeSeniors 'reason' field (CC-BY-4.0, 10-21; group = window).
  (4) coltondowning/ntl-panel-completion 3.7 (CC0, served google/gemini-3.7-flash, 11-23) + pool v22 3.8 of the same prompt_canon
      (H77 pool rule 1: served model names 3.8, not KB proxy, not train-prompt regen) -> gate on prompt_canon pairs.
  (5) pool v22 davidpiln/ntl-vertex-gemini-gen 3.7 / 3.8 (served field empty, 10-27) -> gate on prompt_canon pairs.
  (6) 3.8 filler for the unmatched (1) rows: evaleval/EEE_datastore euaio_elephant google/gemini-3.8-flash (MIT, 844d9ced, 10-10).
  Not used: lechmazur (no LICENSE -> judge panel only), KB proxies, R3E-07 is (3).
Text rule (A1, competition texts are one plain prose paragraph, no markdown): split on blank lines; keep paragraphs without markdown
  (#, *, -, |, numbered list, '**', '$', '```', '---' lines); join consecutive kept paragraphs into chunks closed at >= 110 words;
  a chunk is kept when 30..300 words; newlines -> spaces.
Overlap: exact normalised text / first-25-word key vs train+test, H77 train+dev, lechmazur panel -> drop; word TF-IDF max cos to
  train >= 0.30 -> drop (H77 rule); normalised dedup, text with both labels dropped.
Gate (A1): per source, char_wb 3-5 TF-IDF + LR (C 1) on groups that hold both labels, GroupKFold 5, OOF AUC 3.7 vs 3.8
  (max 3,000 groups per source, seed 81). AUC_ref = same on lechmazur writing (date-pure). PASS: AUC >= max(0.60, 0.5 + 0.5 (AUC_ref - 0.5)).
  H77 sources are measured too (3.7 rows of the source vs 3.8 rows of the same prompt_canon in pool v22); a failing H77 source is
  'suspect' and its rows are not used as v2-B filler.
Balance (seed 81): 3.7 = unmatched (1) up to 2,000 + matched gated groups (random group order) until 6,805 3.7 rows, then H77 3.7 train
  filler; 3.8 = 3.8 rows of the chosen matched groups + EEE (same count as the unmatched 3.7) + H77 3.8 filler, trimmed to 6,805.
  dev = H77 dev rows unchanged (curve comparability).
  .venv/bin/python -I -W ignore analysis_v21/H81_gemini38v2/data_h81b.py  -> out/v21/H81/data/h81b_train.parquet, logs/data_b.log
"""
import glob, hashlib, json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; RAW = ROOT / 'out/v21/H81/raw'; OUT = ROOT / 'out/v21/H81/data'
POOL = ROOT / 'out/v20/T/pool22/ntl_open_pool.parquet'
G37, G38 = 'gemini-3.7-flash', 'gemini-3.8-flash'; N_CLASS = 6805; CAP_U = 2000; COS_MAX = 0.30
LOG = []


def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)


def norm(t):
    return re.sub(r'\s+', ' ', str(t)).strip().lower()


def key25(t):
    return ' '.join(norm(t).split()[:25])


MD = re.compile(r'^\s*(#|\*|-|\||\d+[.)]\s|```|---|>)|\*\*|\$')


def chunks(text):
    paras = [p.strip() for p in re.split(r'\n\s*\n', str(text)) if p.strip()]
    out, cur = [], []
    for p in paras:
        if any(MD.search(l) for l in p.split('\n')):
            if cur: out.append(' '.join(cur)); cur = []
            continue
        cur.append(re.sub(r'\s+', ' ', p))
        if len(' '.join(cur).split()) >= 110: out.append(' '.join(cur)); cur = []
    if cur: out.append(' '.join(cur))
    return [c for c in out if 30 <= len(c.split()) <= 300]


def rows(df, text, y, source, license_, group, evidence, date, matched, tier):
    R = []
    for t, yy, g in zip(df[text].values, df[y].values if isinstance(y, str) else [y] * len(df), df[group].values):
        for c in chunks(t):
            R.append(dict(text=c, y=int(yy), source=source, license=license_, group=f'{source}:{g}', evidence=evidence, date=date,
                          matched=matched, tier=tier))
    return pd.DataFrame(R)


def load_sources():
    S = []
    e = pd.read_json(RAW / 'eli5/dataset.jsonl', lines=True); e = e[e.model == 'google/gemini-3.7-flash']
    S.append(rows(e, 'text', 0, 'mild-rgb/eli5-human-vs-ai', 'CC-BY-4.0', 'question_id', 'model field google/gemini-3.7-flash (OpenRouter)', '<=2026-08-23', False, '1'))
    a = pd.read_json(RAW / 'aita/dataset.jsonl', lines=True); a = a[a.generator == 'google/gemini-3.7-flash']
    S.append(rows(a, 'text', 0, 'mild-rgb/aita-human-vs-ai', 'Apache-2.0', 'q_id', 'generator field google/gemini-3.7-flash', '<=2026-08-25', False, '1'))
    fs = sorted(glob.glob(str(RAW / 'z22168870/data/ai/C*/*-gemini.txt')))
    z = pd.DataFrame(dict(text=[open(f, encoding='utf-8').read() for f in fs], g=[Path(f).parent.name + Path(f).name[:3] for f in fs]))
    S.append(rows(z, 'text', 0, 'zenodo/22168870', 'CC-BY-4.0', 'g', 'ai-manifest model_id gemini-3.7-flash, thinkingBudget 0', '<=2026-08-29', False, '1'))
    sl = pd.concat([pd.read_parquet(RAW / f'slop/{s}.parquet', columns=['doc_id', 'kind', 'model', 'text']) for s in ('train', 'validation', 'test')])
    sl = sl[(sl.kind == 1) & sl.model.isin([G37, G38])].assign(y=lambda d: (d.model == G38).astype(int))
    S.append(rows(sl, 'text', 'y', 'VoightKampffLabs/slop-detect-dataset-v6', 'CC-BY-4.0', 'doc_id', 'model field (mirror)', 'upload 2026-11-17', True, '3'))
    eh = []
    for f in glob.glob(str(RAW / 'z23541076/thermal-fall-llm-data/answers/*.jsonl')):
        eh += [json.loads(l) for l in open(f, encoding='utf-8')]
    eh = pd.DataFrame(eh); eh = eh[eh.model.isin([G37, G38]) & eh.reason.notna()].assign(y=lambda d: (d.model == G38).astype(int))
    S.append(rows(eh, 'reason', 'y', 'zenodo/23541076', 'CC-BY-4.0', 'window', 'model field + latency split', '2026-10-08..10-21', True, '3'))
    P = pd.read_parquet(POOL); P = P[P.model.isin([G37, G38])]
    ver = np.where(P.model == G38, '3.8', '3.7'); sm = P.gen_served_model.fillna('').str.lower(); rt = P.gen_route.fillna('').str.lower()
    kb = P.flag_kb_proxy.fillna(False).astype(bool) | P.flag_kb_proxy_after_ruling.fillna(False).astype(bool) | rt.str.contains('kaggle|benchmark|proxy')
    trp = P.flag_train_prompt_regen.fillna(False).astype(bool) | P.flag_near_train_prompt.fillna(False).astype(bool)
    ok38 = P[(P.model == G38) & np.array([v in s for v, s in zip(ver, sm)]) & ~kb & ~trp]
    ct = pd.read_csv(RAW / 'ct/ntl_panel_completion.csv'); ct = ct[(ct.model == G37) & (ct.gen_served_model == 'google/gemini-3.7-flash')]
    ctp = ok38[ok38.prompt_canon.isin(set(ct.prompt_canon))]
    c4 = pd.concat([ct[['text', 'prompt_canon']].assign(y=0), ctp[['text', 'prompt_canon']].assign(y=1)])
    S.append(rows(c4, 'text', 'y', 'coltondowning/ntl-panel-completion', 'CC0-1.0 (3.8 twin: pool v22 source licence)', 'prompt_canon',
                  'served google/gemini-3.7-flash (3.8 twin: pool served field)', '2026-11-23', True, '4'))
    dp = P[P.source_dataset == 'davidpiln/ntl-vertex-gemini-gen'].assign(y=lambda d: (d.model == G38).astype(int))
    S.append(rows(dp, 'text', 'y', 'davidpiln/ntl-vertex-gemini-gen', str(dp.source_license.iloc[0]), 'prompt_canon', 'name/README Vertex (served field empty)', '2026-10-27', True, '5'))
    ee = pd.read_json(RAW / 'eee/elephant_samples.jsonl', lines=True)
    ee = pd.DataFrame(dict(text=[o['raw'][0] if o and o.get('raw') else '' for o in ee.output], g=ee.sample_id.values))
    S.append(rows(ee, 'text', 1, 'evaleval/EEE_datastore euaio_elephant', 'MIT', 'g', 'model_info google/gemini-3.8-flash, platform google', '2026-10-10', False, '6'))
    A = pd.concat(S, ignore_index=True)
    return A, P


def auc_gate(D, max_groups=3000, seed=81):
    both = D.groupby('group').y.nunique(); gs = np.array(sorted(both[both == 2].index))
    if len(gs) < 50: return None, len(gs)
    gs = np.random.RandomState(seed).permutation(gs)[:max_groups]; D = D[D.group.isin(set(gs))].reset_index(drop=True)
    X = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True, min_df=2, max_features=200000).fit_transform(D.text)
    oof = np.zeros(len(D))
    for tr, te in GroupKFold(5).split(X, D.y, D.group):
        oof[te] = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], D.y.values[tr]).predict_proba(X[te])[:, 1]
    return round(float(roc_auc_score(D.y, oof)), 4), len(gs)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in ('eli5/dataset.jsonl', 'aita/dataset.jsonl', 'slop/train.parquet', 'slop/validation.parquet', 'slop/test.parquet',
              'eee/elephant_samples.jsonl', 'ct/ntl_panel_completion.csv', 'z22168870/d.zip', 'z23541076/d.zip'):
        pr('sha256', f, hashlib.sha256((RAW / f).read_bytes()).hexdigest()[:16])
    A, P = load_sources()
    pr('chunked rows by source x y (before overlap):\n' + A.groupby(['tier', 'source', 'y']).size().unstack(fill_value=0).to_string())
    H = pd.read_parquet(ROOT / 'out/v21/H77/data/h77_train.parquet'); L = pd.read_parquet(ROOT / 'out/v21/H81/data/h81_lm.parquet')
    tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv'); te = pd.read_csv(ROOT / 'data/name-that-llm/test.csv')
    A['nt'] = A.text.map(norm)
    bothlab = A.groupby('nt').y.nunique(); n0 = len(A); A = A[~A.nt.isin(set(bothlab[bothlab > 1].index))].drop_duplicates('nt')
    pr('dedup / both-label drop', n0 - len(A))
    comp = pd.concat([tr.text, te.text]); ex = A.nt.isin(set(comp.map(norm))); kk = A.text.map(key25).isin(set(comp.map(key25)))
    pr('overlap with train+test: exact', int(ex.sum()), 'key25', int(kk.sum()))
    own = pd.concat([H.text, L.text]); eo = A.nt.isin(set(own.map(norm))) | A.text.map(key25).isin(set(own.map(key25)))
    pr('overlap with H77 train/dev + lechmazur panel (exact or key25)', int(eo.sum()), dict(A[eo].source.value_counts()))
    A = A[~ex & ~kk & ~eo]
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2).fit(pd.concat([tr.text, A.text]))
    Xt = vec.transform(tr.text); Xa = vec.transform(A.text); mx = np.zeros(len(A))
    for i in range(0, len(A), 2000):
        mx[i:i + 2000] = (Xa[i:i + 2000] @ Xt.T).max(1).toarray().ravel()
    A['max_cos_train'] = mx
    pr('max cos to train: q50 %.3f q99 %.3f max %.3f; >=0.30 %d' % (np.median(mx), np.quantile(mx, .99), mx.max(), (mx >= COS_MAX).sum()))
    A = A[A.max_cos_train < COS_MAX]
    pr('after overlap rules:\n' + A.groupby(['tier', 'source', 'y']).size().unstack(fill_value=0).to_string())
    # gate
    lm = pd.read_parquet(ROOT / 'out/v21/H81/raw/lm_gemini.parquet'); lm = lm[lm.src == 'lm_writing']
    ref, ng = auc_gate(pd.DataFrame(dict(text=lm.text.values, y=(lm.label == G38).astype(int).values, group=lm.group.values)))
    thr = max(0.60, 0.5 + 0.5 * (ref - 0.5)); pr(f'gate AUC_ref lechmazur writing {ref} ({ng} prompts) -> PASS threshold {thr:.4f}')
    gate = {}
    for s in sorted(A[A.matched].source.unique()):
        auc, ng = auc_gate(A[A.source == s]); ok = auc is not None and auc >= thr; gate[s] = dict(auc=auc, groups=ng, passed=ok)
        pr(f'gate {s}: AUC {auc} on {ng} two-label groups -> {"PASS" if ok else "FAIL"}')
    # H77 sources: 3.7 rows of the source vs pool v22 3.8 rows of the same prompt_canon
    pc = dict(zip(P.text.map(norm), P.prompt_canon)); H['pc'] = H.text.map(norm).map(pc)
    p38 = P[P.model == G38]
    for s in sorted(H[H.y == 0].source.unique()):
        h = H[(H.y == 0) & (H.source == s) & H.pc.notna()]; t8 = p38[p38.prompt_canon.isin(set(h.pc))]
        D = pd.concat([pd.DataFrame(dict(text=h.text.values, y=0, group=h.pc.values)), pd.DataFrame(dict(text=t8.text.values, y=1, group=t8.prompt_canon.values))])
        auc, ng = auc_gate(D); ok = None if auc is None else auc >= thr
        gate['H77:' + s] = dict(auc=auc, groups=ng, passed=ok)
        pr(f'gate H77 source {s} (3.7 vs pool 3.8 same prompt_canon): AUC {auc} on {ng} groups -> {"n/a (<50 groups)" if ok is None else ("PASS" if ok else "SUSPECT")}')
    suspect = [k[4:] for k, v in gate.items() if k.startswith('H77:') and v['passed'] is False]
    # balance
    rng = np.random.RandomState(81)
    U = A[(A.tier == '1')]; U = U.iloc[rng.permutation(len(U))[:CAP_U]]
    M = A[A.matched & A.source.isin([s for s, v in gate.items() if v['passed']])]
    mg = M.groupby('group').y.agg(['nunique']); mg = np.array(sorted(mg[mg['nunique'] == 2].index)); mg = mg[rng.permutation(len(mg))]
    q37 = N_CLASS - len(U); cnt = M[M.y == 0].groupby('group').size().reindex(mg).fillna(0).values
    take = set(mg[:int(np.searchsorted(np.cumsum(cnt), q37, side='left')) + 1]) if len(mg) else set()
    Mx = M[M.group.isin(take)]; m37 = Mx[Mx.y == 0].iloc[:q37]; m38 = Mx[Mx.y == 1]
    E = A[A.tier == '6']; E = E.iloc[rng.permutation(len(E))[:len(U)]]
    new37 = pd.concat([U, m37]); new38 = pd.concat([m38, E])
    if len(new38) > N_CLASS: new38 = new38.iloc[rng.permutation(len(new38))[:N_CLASS]]
    Ht = H[(H.split == 'train') & ~H.source.isin(suspect)]
    # A1 fallback (fixed before any v2-A/v2-B result): when gated + non-suspect rows cannot fill 6,805 / class, n = the smaller class
    # total; the step count stays 3,402 (rows are cycled), so the comparison with v2-A keeps the same budget.
    n = min(N_CLASS, len(new37) + int((Ht.y == 0).sum()), len(new38) + int((Ht.y == 1).sum()))
    if len(new37) > n: new37 = new37.iloc[:n]
    if len(new38) > n: new38 = new38.iloc[rng.permutation(len(new38))[:n]]
    f37 = Ht[Ht.y == 0].sample(n - len(new37), random_state=81); f38 = Ht[Ht.y == 1].sample(n - len(new38), random_state=81)
    pr('class size n', n, '(6,805 if fillable; A1 fallback otherwise) — 3,402 steps x 4 =', 3402 * 4, 'row visits ->', round(3402 * 4 / (2 * n), 2), 'epochs')
    cols = ['text', 'y', 'source', 'license', 'group', 'evidence']
    T = pd.concat([new37[cols].assign(origin='new'), f37[cols].assign(origin='h77'), new38[cols].assign(origin='new'), f38[cols].assign(origin='h77')])
    T = T.assign(split='train'); Dv = H[H.split == 'dev'][cols].assign(origin='h77', split='dev')
    F = pd.concat([T, Dv]).reset_index(drop=True); F['id'] = ['h81b_%06d' % i for i in range(len(F))]
    assert (F[F.split == 'train'].y.value_counts() == n).all(), F[F.split == 'train'].y.value_counts()
    assert F.text.map(norm).nunique() == len(F)
    pr(f'final v2-B train ({n} / class) by origin x source x y:\n' + F[F.split == 'train'].groupby(['origin', 'source', 'y']).size().unstack(fill_value=0).to_string())
    pr('new rows: 3.7', len(new37), '(unmatched date-pure', len(U), ') 3.8', len(new38), '| suspect H77 sources', suspect)
    pr('available date-pure (1) 3.7 rows after rules', int((A.tier == '1').sum()), '(FAIL-branch condition >= 1,000)')
    F[['id', 'text', 'y', 'source', 'license', 'group', 'evidence', 'origin', 'split']].to_parquet(OUT / 'h81b_train.parquet', index=False)
    sha = hashlib.sha256((OUT / 'h81b_train.parquet').read_bytes()).hexdigest()
    meta = dict(n_class=n, new37=len(new37), new38=len(new38), unmatched_date_pure=len(U), date_pure_available=int((A.tier == '1').sum()),
                gate_ref=ref, gate_thr=round(thr, 4), gate=gate, suspect_h77=suspect, sha256=sha)
    (OUT / 'data_b_meta.json').write_text(json.dumps(meta, indent=1)); pr(json.dumps(meta))
    (HERE / 'logs/data_b.log').write_text('\n'.join(LOG) + '\n')


if __name__ == '__main__':
    main()
