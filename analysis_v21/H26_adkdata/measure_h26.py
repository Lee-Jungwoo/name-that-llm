"""v21-H26 CPU 대리(design.md 274166c): H17 M3 무리 안 n-gram head의 학습 자료만 바꿈 D0 ~ D4.

    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I analysis_v21/H26_adkdata/measure_h26.py D0 D1 D2 > logs/m_a.log
    ... measure_h26.py D3 D4 > logs/m_b.log  ;  measure_h26.py K1 <Dx> (자료 이득 판 하나)
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v21/H17_resid')); sys.path.insert(0, str(ROOT / 'analysis_v20/H2_cellretrain'))
import measure_h17 as M  # noqa: E402  (load_base, fit_head, paired, FAMS, LABELS, judge, verdict)
from pool_overlap import key  # noqa: E402
from scipy.sparse import hstack  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import SGDClassifier, LogisticRegression  # noqa: E402
from sklearn.model_selection import cross_val_score, StratifiedKFold  # noqa: E402

OUT = ROOT / 'out/v21/H26'; OUT.mkdir(parents=True, exist_ok=True)
CAP = 12000
ADK = 'adisak/name-that-llm-generated-passages-18-models'
log = M.log


# ---------- 자료 ----------
def served_mismatch(model, sm):
    sm = '' if sm is None else str(sm)
    if not sm or sm.lower() == 'nan': return False
    return model not in sm


def load_sources(tr_texts, te_texts):
    ad = pd.read_parquet(ROOT / 'out/v20/H18/ds/rows_h18_adisak.parquet', columns=['text', 'model', 'key']); ad['src'] = ADK
    st = pd.read_parquet(ROOT / 'out/v20/H17/strict_new_rows.parquet', columns=['key', 'model', 'origin', 'text'])
    st = st[st.origin != ADK].rename(columns={'origin': 'src'})
    log(f'adisak {len(ad)} | strict 나머지 {len(st)} {st.src.value_counts().to_dict()}')
    P = pd.read_parquet(ROOT / 'out/v20/T/pool22/ntl_open_pool.parquet',
                        columns=['text', 'model', 'source_dataset', 'source_file', 'gen_route', 'gen_served_model', 'max_cos_train',
                                 'flag_kb_proxy_after_ruling', 'flag_train_prompt_regen'])
    n0 = len(P)
    ys = P.source_dataset.astype(str).str.contains('ystsuji', case=False) | P.source_file.astype(str).str.contains('ystsuji', case=False)
    P['ys'] = ys & ((P.gen_route.astype(str) == 'openai_codex') | P.gen_route.astype(str).str.startswith('claude_code'))
    mm = np.array([served_mismatch(m, s) for m, s in zip(P.model, P.gen_served_model)])
    d1 = P.flag_kb_proxy_after_ruling.fillna(False).astype(bool).values | P.flag_train_prompt_regen.fillna(False).astype(bool).values | mm
    dA = ((P.model == 'claude-fable-5') & (P.source_dataset == 'abdullah1afify/ntl-generations')).values
    dB = (P.max_cos_train.fillna(0) >= 0.3).values
    P = P[~(d1 | dA | dB) & P.model.isin(M.LABELS).values & (P.text.fillna('').str.strip().str.len() > 0).values].copy()
    P['key'] = [key(s) for s in P.text]
    bad = set(map(key, list(tr_texts) + list(te_texts))) | set(ad.key) | set(st.key)
    n1 = len(P); P = P[~P.key.isin(bad)].drop_duplicates('key')
    P['src'] = np.where(P.ys, 'ystsuji(codex+claude_code)', P.source_dataset.astype(str))
    log(f'판 22 {n0} → 깃발 · A · cos≥0.3 · 18클래스 · 빈 글 뒤 {n1} → train/test/adisak/strict 키 · 중복 뺀 뒤 {len(P)} (ystsuji {int(P.ys.sum())})')
    cols = ['text', 'model', 'src', 'key']
    return ad[cols], st[cols], P.loc[~P.ys, cols], P.loc[P.ys, cols]


def cap(df, seed=0):
    out = []
    for m, g in df.groupby('model', sort=False):
        a = g[g.src == ADK]; o = g[g.src != ADK]
        k = max(0, CAP - len(a)); out += [a.iloc[:CAP], o.sample(n=min(k, len(o)), random_state=seed)]
    return pd.concat(out, ignore_index=True)


def auc_filter(U, tr_texts):
    srcs = U.src.value_counts(); res = {}
    for s, n in srcs.items():
        if n < 400: continue
        g = U[U.src == s].sample(n=min(2000, n), random_state=0).text.values
        X = np.r_[np.asarray(tr_texts, dtype=object), g]; yy = np.r_[np.zeros(len(tr_texts)), np.ones(len(g))]
        V = TfidfVectorizer(ngram_range=(1, 2), max_features=50000, sublinear_tf=True).fit_transform(X)
        a = cross_val_score(LogisticRegression(C=1.0, max_iter=300), V, yy, cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring='roc_auc').mean()
        res[s] = dict(n=int(n), auc=round(float(a), 4))
    a = np.array([v['auc'] for v in res.values()]); w = np.array([v['n'] for v in res.values()], float)
    o = np.argsort(a); cw = np.cumsum(w[o]) / w.sum(); med = float(a[o][np.searchsorted(cw, 0.5)])
    keep = [s for s, v in res.items() if v['auc'] <= med]
    log(f'AUC 행 가중 중앙값 {med:.4f}; 남김 {keep}'); log('출처 AUC', res)
    return U[U.src.isin(keep)], dict(auc=res, median=med, keep=keep)


def build(name, parts, tr_texts):
    ad, st, p22, ys = parts
    if name == 'D0': return ad, None
    if name == 'D1': return cap(pd.concat([ad, st])), None
    if name == 'D2': return cap(pd.concat([ad, st, p22])), None
    if name == 'D3': return cap(pd.concat([ad, st, p22, ys])), None
    if name == 'D4':
        F, meta = auc_filter(pd.concat([ad, st, p22, ys]), tr_texts); return cap(F), meta
    raise ValueError(name)


# ---------- head ----------
def fit_heads(D, texts, seed_shuffle=7):
    """무리마다 TF-IDF 한 번, SGD 두 번(진짜 라벨 · 뒤섞은 라벨). train 2,699행 확률 반환."""
    P, Ps, counts = {}, {}, {}
    for fam, cols in M.FAMS.items():
        names = [M.LABELS[c] for c in cols]; d = D[D.model.isin(names)]
        yy = d.model.map({n: i for i, n in enumerate(names)}).values; counts[fam] = np.bincount(yy, minlength=len(cols)).tolist()
        vc = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True, max_features=200000, min_df=3, dtype=np.float32)
        vw = TfidfVectorizer(analyzer='word', ngram_range=(1, 2), sublinear_tf=True, max_features=200000, min_df=2, lowercase=False, dtype=np.float32)
        Xa = hstack([vc.fit_transform(d.text.values), vw.fit_transform(d.text.values)]).tocsr()
        Xt = hstack([vc.transform(texts), vw.transform(texts)]).tocsr()
        sgd = lambda: SGDClassifier(loss='log_loss', alpha=2e-6, class_weight='balanced', max_iter=15, tol=None, random_state=0)
        P[fam] = sgd().fit(Xa, yy).predict_proba(Xt)
        Ps[fam] = sgd().fit(Xa, np.random.RandomState(seed_shuffle).permutation(yy)).predict_proba(Xt)
        log(f'  head {fam} rows {len(d)} counts {counts[fam]}')
    return P, Ps, counts


def main(names):
    tr, logA, y, fold = M.load_base(); pid = tr.prompt_id.values; texts = tr.text.fillna('').astype(str).values; predA = logA.argmax(1)
    te = pd.read_csv(ROOT / 'data/name-that-llm/test.csv')
    r0, _ = M.judge('w0', logA, y, fold, pid, X=np.random.RandomState(1).randn(len(y), 5), w=0.0)
    assert r0['delta'] == 0 and r0['fix'] == 0 and r0['brk'] == 0, r0; log('selfcheck W=0 Δ 0 OK')
    parts = load_sources(texts, te.text.fillna('').astype(str).values)
    for nm in names:
        D, meta = build(nm, parts, texts)
        log(f'== {nm}: 행 {len(D)}, 출처 {D.src.nunique()}, 클래스 {D.model.value_counts().to_dict()}')
        P, Ps, counts = fit_heads(D, texts)
        fn = lambda fam, rows, P=P: P[fam][rows]; fns = lambda fam, rows, Ps=Ps: Ps[fam][rows]
        r, p = M.judge(nm, logA, y, fold, pid, head_fn=fn); rsh, _ = M.judge(nm + 's', logA, y, fold, pid, head_fn=fns)
        refs = {w: M.judge(nm, logA, y, fold, pid, head_fn=fn, w=w)[0]['delta'] for w in (0.25, 1.0)}
        v = M.verdict(r, rsh)
        ha = {}
        for fam, cols in M.FAMS.items():
            m = np.flatnonzero(np.isin(y, cols)); hp = P[fam][m].argmax(1); yy = np.array([cols.index(t) for t in y[m]])
            ha[fam] = round(float(np.mean([(hp[yy == i] == i).mean() for i in range(len(cols))])), 4)
        skipped = {f: sum(not i['applied'] for i in v_) for f, v_ in r['info'].items()}
        res = dict(name=nm, rows=len(D), counts=counts, src=D.src.value_counts().to_dict(), main=r, shuf=dict(delta=rsh['delta'], fix=rsh['fix'], brk=rsh['brk']),
                   ref_w=refs, head_alone_within=ha, skipped=skipped, verdict=v, auc=meta)
        np.save(OUT / f'pred_{nm}.npy', p); np.savez_compressed(OUT / f'head_{nm}.npz', **{f: P[f] for f in P})
        if nm != 'D0' and (OUT / 'pred_D0.npy').exists():
            p0 = np.load(OUT / 'pred_D0.npy'); rd = M.paired(y, p0, p, pid, np.random.RandomState(0))
            res['vs_D0'] = rd; g = 'PASS(자료 이득)' if (rd['delta'] >= rd['two_sd'] and rd['ci95'][0] > 0) else ('묶음' if rd['delta'] > 0 else '이득 없음')
            res['data_verdict'] = g; log(f'판정 입력 {nm} vs D0: {g} — Δ {rd["delta"]:+.4f} [{rd["ci95"][0]:+.4f}, {rd["ci95"][1]:+.4f}] (2 SD {rd["two_sd"]:.4f}), 고침 {rd["fix"]} / 망침 {rd["brk"]}')
        if nm == 'D4' and (OUT / 'pred_D3.npy').exists():
            rd = M.paired(y, np.load(OUT / 'pred_D3.npy'), p, pid, np.random.RandomState(0)); res['vs_D3'] = rd
            log(f'D4 vs D3(거르기): Δ {rd["delta"]:+.4f} [{rd["ci95"][0]:+.4f}, {rd["ci95"][1]:+.4f}] (2 SD {rd["two_sd"]:.4f}), 고침 {rd["fix"]} / 망침 {rd["brk"]}')
        gem_open = skipped['gemini'] <= 1 and r['fam']['gemini']['fix'] > r['fam']['gemini']['brk']; res['gemini_open'] = bool(gem_open)
        line = (f"판정 입력 {nm}: {v} — Δ {r['delta']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] (2 SD {r['two_sd']:.4f}, f {r['f']:.4f}), "
                f"고침 {r['fix']} / 망침 {r['brk']}; 뒤섞음 Δ {rsh['delta']:+.4f}; W 0.25 {refs[0.25]:+.4f} · 1.0 {refs[1.0]:+.4f}; "
                f"건너뜀 {skipped}; Gemini 열림 {gem_open}; 무리별 {r['fam']}; head 단독 {ha}")
        res['line'] = line; log(line)
        (OUT / f'res_{nm}.json').write_text(json.dumps(res, indent=1, default=str, ensure_ascii=False))
    log('done')


# ---------- K1 꼴 (design 3장 끝: 자료 이득 판 하나) ----------
def k1(nm, w=0.25):
    tr, logA, y, fold = M.load_base(); pid = tr.prompt_id.values; predA = logA.argmax(1)
    S = np.load(ROOT / 'out/v21/H17/sty_feats.npz')['S']; T = np.load(ROOT / 'out/v12/H10/tok_feats.npz', allow_pickle=True)['X'].astype(np.float64)
    X = np.c_[S, M.rel(S, pid), T]
    out = {}
    for tag, hz, off in (('K1_adisak', np.load(OUT / 'head_D0.npz'), {'gemini'}), (f'K1_{nm}', np.load(OUT / f'head_{nm}.npz'),
                         set() if json.loads((OUT / f'res_{nm}.json').read_text())['gemini_open'] else {'gemini'})):
        pred = predA.copy()
        for fam, cols in M.FAMS.items():
            isf = np.isin(y, cols); routed = np.isin(predA, cols)
            for k in range(5):
                app = np.flatnonzero((fold == k) & routed); m = (fold != k) & isf
                hp, _ = M.fit_head(X[m], np.array([cols.index(v) for v in y[m]]), pid[m])
                s = logA[app][:, cols] + w * np.log(hp(X[app]) + 1e-9)
                if fam not in off: s = s + w * np.log(hz[fam][app] + 1e-9)
                new = np.asarray(cols)[s.argmax(1)]
                if (new != predA[app]).sum() / len(app) <= M.MAXCH: pred[app] = new
        out[tag] = pred; r = M.paired(y, predA, pred, pid, np.random.RandomState(0)); log(f'{tag} W {w} vs A: Δ {r["delta"]:+.4f} {r["ci95"]} 2SD {r["two_sd"]} 고침 {r["fix"]} / 망침 {r["brk"]} 무리 {M.fam_breakdown(y, predA, pred)}')
    rd = M.paired(y, out['K1_adisak'], out[f'K1_{nm}'], pid, np.random.RandomState(0))
    g = '바꿔 끼우기 카드' if (rd['delta'] >= rd['two_sd'] and rd['ci95'][0] > 0) else 'K1 그대로'
    log(f'판정 입력 K1_{nm} vs K1_adisak: {g} — Δ {rd["delta"]:+.4f} [{rd["ci95"][0]:+.4f}, {rd["ci95"][1]:+.4f}] (2 SD {rd["two_sd"]:.4f}), 고침 {rd["fix"]} / 망침 {rd["brk"]}')
    (OUT / f'res_K1_{nm}.json').write_text(json.dumps(dict(vs_K1=rd, verdict=g), indent=1, default=str, ensure_ascii=False))


if __name__ == '__main__':
    a = sys.argv[1:]
    k1(a[1]) if a[0] == 'K1' else main(a)
