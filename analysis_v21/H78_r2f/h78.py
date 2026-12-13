"""v21-H78 (design fcedcf2, 결과 전): R2f-01 · 03 · 05 · 08 + R1f-01 · 03 — 바탕 Bn, R79 세 틀.

    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 nice -n 10 .venv/bin/python -W ignore analysis_v21/H78_r2f/h78.py terms   [--smoke]
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 nice -n 10 .venv/bin/python -W ignore analysis_v21/H78_r2f/h78.py frames  [--smoke]

terms : 카드 항 · 관문 · 전체 train paired(Bn) · fold w → out/v21/H78/terms.npz, logs/terms_h78.json
frames: F1 · Q04 · D13(× 5) (+ FULL 1, 참고) — H71 기준 쌓기 S0 = Bn + twin + gauss, 결정 = Av734tp 셀 24 decide_scores → logs/frames_h78.json, '판정 입력' 줄
"""
import json, re, sys, time
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
OUT = ROOT / 'out/v21/H78'; OUT.mkdir(parents=True, exist_ok=True); LOGS = HERE / 'logs'
for p in ('analysis_v21/H71_notwin', 'analysis_v21/H60_grpframe', 'analysis_v21/H25_all', 'analysis_v21/H54_cqerr', 'analysis_v21/H11_s10pre/src',
          'tools/eval', 'analysis_v21/H38_v1cap'):
    sys.path.insert(0, str(ROOT / p))
from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
import cq_base as CQ  # noqa: E402
T0 = time.time(); SMOKE = '--smoke' in sys.argv


def log(*a):
    print(f'[{time.time() - T0:7.1f}s]', *a, flush=True)


def lsm(x):
    x = x - x.max(1, keepdims=True); return x - np.log(np.exp(x).sum(1, keepdims=True))


b = CQ.load(); y, fold, J, wba, Bn, Cq = (b[k] for k in ('y', 'fold', 'J', 'wba', 'Bn', 'Cq')); L = list(b['LABELS']); N = len(y)
tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv'); ids = tr.id.astype(str).values; PID = tr.prompt_id.values
TEXT = tr.text.fillna('').astype(str).values
assert (np.array(L)[y] == tr.model.values).all()
assert abs(wba(y, Bn.argmax(1)) - 0.7109) <= 0.0005, 'K0 Bn'
FAM = {f: [i for i, l in enumerate(L) if l.startswith(f)] for f in ('gpt', 'gemini', 'claude', 'glm')}
GLM = [L.index('glm-5.3'), L.index('glm-5.3-flash')]
GRID = np.round(np.arange(0, 3.0001, 0.05), 2)
paired = lambda old, new, idx=slice(None): J.paired(y[idx], old[idx], new[idx], PID[idx], np.random.RandomState(0))


def nested(base, add, sel):
    """H62 nested 그대로(격자 0 ~ 3 / 0.05, fold 밖 argmax wBA, 동률이면 작은 w)."""
    out = base.copy(); ws = []; A = add * sel[:, None]
    for k in range(5):
        a = fold != k; bm = fold == k
        w = max(GRID, key=lambda w: (wba(y[a], (base[a] + w * A[a]).argmax(1)), -w)); ws.append(float(w)); out[bm] = base[bm] + w * A[bm]
    return out, ws


def cover_v1(Z, frac=0.247):
    order = np.argsort(-np.exp(Z)[:, GLM].sum(1), kind='stable'); m = np.zeros(len(Z), bool); m[order[:int(round(frac * len(Z)))]] = True; return m


def low_conf(Z, q=0.25):
    s = np.sort(Z, 1); mg = s[:, -1] - s[:, -2]; return mg <= np.quantile(mg, q)


def lr(C=0.5):
    return LogisticRegression(C=C, max_iter=3000)


def head(X, classes, rows_ok=None):
    """fold k 밖 classes 행으로 표준화 + LR, fold k 행 전부에 그 열 log-prob(다른 열 0)."""
    T = np.zeros((N, 18)); cl = np.array(classes)
    for k in range(5):
        m = (fold != k) & np.isin(y, cl)
        if rows_ok is not None: m &= rows_ok
        sc = StandardScaler().fit(X[m]); c = lr().fit(sc.transform(X[m]), y[m]); assert list(c.classes_) == sorted(classes)
        T[np.ix_(fold == k, c.classes_)] = c.predict_log_proba(sc.transform(X[fold == k]))
    return T


# ---------------- A 글꼴 거부 규칙(셀 34) ----------------
SPACED_OK = {'claude-opus-4-6', 'claude-opus-5', 'glm-5.3', 'glm-5.3-flash'}
R_SP = np.array([l not in SPACED_OK for l in L]); R_CU = np.array([l.startswith('claude-') or l.startswith('glm-') for l in L]); R_GE = np.array([l.startswith('gemini-') for l in L])


def veto_rules(texts):
    sp = np.array([' — ' in t for t in texts]); cu = np.array([any(c in t for c in '’‘“”') for t in texts]); em = np.array(['—' in t for t in texts])
    return sp, cu, em


VR = veto_rules(TEXT)


def veto_fix(P, d, rows):
    """셀 34 그대로: 예측 d가 규칙을 어기는 행만, 걸린 규칙 열을 모두 가린 P argmax(전부 0이면 첫 위반 규칙 하나만)."""
    sp, cu, em = (v[rows] for v in VR); d = d.copy()
    for i in range(len(d)):
        lab = d[i]; viol = (sp[i] and R_SP[lab]) or (cu[i] and R_CU[lab]) or (em[i] and R_GE[lab])
        if not viol: continue
        m = P[i].copy()
        if sp[i]: m[R_SP] = 0
        if cu[i]: m[R_CU] = 0
        if em[i]: m[R_GE] = 0
        if m.sum() > 0: d[i] = m.argmax(); continue
        m = P[i].copy()
        if sp[i] and R_SP[lab]: m[R_SP] = 0
        elif cu[i] and R_CU[lab]: m[R_CU] = 0
        elif em[i] and R_GE[lab]: m[R_GE] = 0
        if m.sum() > 0: d[i] = m.argmax()
    return d


def am_veto(Z, rows=None):
    rows = np.arange(len(Z)) if rows is None else rows
    return veto_fix(np.exp(lsm(Z)), Z.argmax(1), rows)


# ================= terms =================
def feat_typo(texts):
    f = lambda pat: np.array([bool(re.search(pat, t)) for t in texts])
    return np.c_[f("'"), f('[’‘]'), f('"'), f('[“”]'), f(' — '), np.array([('—' in t) and bool(re.search(r'\S—|—\S', t)) for t in texts]), f('–'), f(':')].astype(float)


def nb_term(X, rows_fit_mask=None):
    """fold k 밖 행으로 클래스별 Laplace Bernoulli 표 → 로그우도 합(클래스 평균 뺌)."""
    T = np.zeros((N, 18))
    for k in range(5):
        m = fold != k
        cnt = np.array([X[m & (y == c)].sum(0) for c in range(18)]); n = np.array([(m & (y == c)).sum() for c in range(18)])
        p = (cnt + 1) / (n[:, None] + 2)
        ll = X[fold == k] @ np.log(p).T + (1 - X[fold == k]) @ np.log(1 - p).T
        T[fold == k] = ll - ll.mean(1, keepdims=True)
    return T, p


MONTHS = r'\b(January|February|March|April|May|June|July|August|September|October|November|December|Jan\.|Feb\.|Mar\.|Apr\.|Aug\.|Sept?\.|Oct\.|Nov\.|Dec\.)'
UNITS = r'(%|\$|€|£|°|\b(km|kg|mg|ml|cm|mm|GB|MB|TB|mph|kWh|Hz|GHz|USD|EUR)\b)'


def pool_freq():
    d = pd.DataFrame(dict(text=TEXT)) if SMOKE else pd.read_parquet(ROOT / 'data/open-pool/ntl_open_pool.parquet', columns=['text'])
    c = Counter(); wr = re.compile(r"[a-z]+")
    for t in d.text.fillna('').astype(str).values:
        c.update(wr.findall(t.lower()))
    tot = sum(c.values()); log('pool words', tot, 'types', len(c), 'rows', len(d)); return c, tot


def feat_know(texts, c, tot):
    out = []; wr = re.compile(r"[A-Za-z][A-Za-z'\-]*")
    for t in texts:
        words = wr.findall(t); nw = max(len(words), 1)
        init = set(); [init.add(m.start()) for m in re.finditer(r"(^|[.!?:]\s+|\n\s*|[\"“(]\s*)([A-Za-z])", t)]
        caps = []
        for m in wr.finditer(t):
            w = m.group(0)
            if w[0].isupper() and not (len(w) >= 2 and w.isupper()) and w != 'I':
                pre = t[max(0, m.start() - 3):m.start()]
                if m.start() == 0 or re.search(r'([.!?:]\s+|\n\s*|["“(]\s*)$', pre) or re.search(r'(^|\n)\s*[-*•\d.)]*\s*$', t[max(0, m.start() - 8):m.start()]):
                    continue
                caps.append(w)
        low = [w.lower() for w in words if w.isalpha()]; fr = np.array([c.get(w, 0) / tot * 1e6 for w in low]) if low else np.zeros(1)
        cont = [w for w in low if len(w) >= 4]; fc = np.array([np.log10(c.get(w, 0) / tot * 1e6 + 1e-3) for w in cont]) if cont else np.zeros(1)
        w100 = [w.lower() for w in words[:100]]
        out.append([len(caps) / nw * 100, len(set(caps)) / nw * 100, len(re.findall(r'\b[A-Z]{2,}\b', t)) / nw * 100,
                    len(re.findall(r'\b\d[\d,.]*\b', t)) / nw * 100, len(re.findall(r'\b(1[5-9]\d\d|20\d\d)\b', t)) / nw * 100,
                    len(re.findall(MONTHS, t)) / nw * 100, len(re.findall(UNITS, t)) / nw * 100,
                    float(((fr > 0) & (fr < 1)).mean()), float((fr == 0).mean()), float(fc.mean()),
                    len(set(w100)) / max(len(w100), 1), float(np.mean([len(w) for w in words])) if words else 0.0])
    return np.array(out)


def qwen_first(cap=160):
    z = np.load(ROOT / 'out/v21/H53/renyi_qwen3_8b_train.npz', allow_pickle=True); assert (z['ids'].astype(str) == ids).all()
    ci = list(z['cols']).index('lp'); o = z['offsets']; tok = z['tok'][:, ci].astype(np.float64)
    return [tok[a:min(a + cap, bb)] for a, bb in zip(o, o[1:])]


def pn(F, name, R):
    Fs = StandardScaler().fit_transform(F.astype(np.float64)); up, inv = np.unique(PID, return_inverse=True)
    S = np.zeros((len(up), Fs.shape[1])); np.add.at(S, inv, Fs); cnt = np.bincount(inv)
    Tg = (S[inv] - Fs) / (cnt[inv] - 1)[:, None]
    gh = np.zeros_like(Fs)
    for k in range(5):
        m = fold != k; gh[fold == k] = Ridge(alpha=10.0).fit(Fs[m], Tg[m]).predict(Fs[fold == k])
    r2 = 1 - ((Tg - gh) ** 2).sum() / ((Tg - Tg.mean(0)) ** 2).sum()
    res = Fs - gh
    Tpn = sum(head(res, FAM[f]) for f in FAM); Traw = sum(head(Fs, FAM[f]) for f in FAM)
    R[f'R2f01_{name}_r2'] = round(float(r2), 4); log('PN', name, 'R2', round(float(r2), 4)); return Tpn, Traw, r2


def terms():
    R = dict(design='fcedcf2', K0=dict(Bn=round(wba(y, Bn.argmax(1)), 4), Cq=round(wba(y, Cq.argmax(1)), 4)), cards={})
    TM, SEL, WS = {}, {}, {}
    allr = np.ones(N, bool)

    def judge_add(name, term, sel, base=Bn, veto=False, extra=None):
        new, ws = nested(base, term, sel)
        if veto:
            # nested 목표도 거부 뒤 결정으로: w를 다시 고름(같은 격자)
            out = base.copy(); ws = []; A = term * sel[:, None]
            for k in range(5):
                a = np.flatnonzero(fold != k); bm = fold == k
                w = max(GRID, key=lambda w: (wba(y[a], am_veto((base + w * A)[a], a)), -w)); ws.append(float(w)); out[bm] = base[bm] + w * A[bm]
            new = out; d0, d1 = am_veto(base), am_veto(new)
        else:
            d0, d1 = base.argmax(1), new.argmax(1)
        pr = paired(d0, d1); pr['changed'] = int((d0 != d1).sum()); pr['w'] = ws
        pr['Cq_ref'] = None
        if extra: pr.update(extra)
        TM[name], SEL[name], WS[name] = term, sel, np.array(ws); R['cards'][name] = pr
        log(name, json.dumps({k: pr[k] for k in ('delta', 'ci95', 'two_sd', 'fix', 'brk', 'changed', 'w')})); return new

    # ---- R1f-01 글꼴 ----
    X8 = feat_typo(TEXT); T8, p8 = nb_term(X8); T4, _ = nb_term(X8[:, [0, 2, 6, 7]])
    rate = {L[c]: [int(X8[y == c, j].sum()) for j in range(8)] for c in range(18)}
    pv = am_veto(Bn); r75 = (X8[:, 0] > 0) & np.isin(pv, [L.index('gpt-5.6-luna'), L.index('gpt-5.6-sol')])
    R['R1f01_counts_per_class_8cols'] = rate
    R['R1f01_R75'] = dict(rows=int(r75.sum()), true=dict(Counter(np.array(L)[y[r75]].tolist())), bn_veto_ba=round(wba(y, pv), 4), veto_changed=int((pv != Bn.argmax(1)).sum()))
    log('R1f01 R75', json.dumps(R['R1f01_R75']))
    judge_add('R1f01', T8, allr, veto=True)
    Tin = T8.copy()
    for f, cols in FAM.items(): Tin[:, cols] -= Tin[:, cols].mean(1, keepdims=True)
    outside = np.ones(18, bool); [outside.__setitem__(cols, False) for cols in FAM.values()]; Tin[:, outside] = 0
    judge_add('R1f01_ref_infam', Tin, allr, veto=True); judge_add('R1f01_ref_out4', T4, allr, veto=True)

    # ---- R2f-05 아는 것 밀도 ----
    c, tot = pool_freq(); XK = feat_know(TEXT, c, tot); del c
    np.save(OUT / 'feat_know.npy', XK)
    g3 = [L.index(l) for l in ('gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra')]; c2 = [L.index('claude-opus-5'), L.index('claude-sonnet-5')]
    pg = np.full(N, -1); pc = np.full(N, np.nan)
    for k in range(5):
        m = (fold != k); te = fold == k
        mg = m & np.isin(y, g3); sc = StandardScaler().fit(XK[mg]); cl = lr().fit(sc.transform(XK[mg]), y[mg]); tg = te & np.isin(y, g3); pg[tg] = cl.predict(sc.transform(XK[tg]))
        mc = m & np.isin(y, c2); sc = StandardScaler().fit(XK[mc]); cl = lr().fit(sc.transform(XK[mc]), y[mc]); tc = te & np.isin(y, c2)
        pc[tc] = cl.predict_proba(sc.transform(XK[tc]))[:, list(cl.classes_).index(c2[0])]
    mg = np.isin(y, g3); mc = np.isin(y, c2)
    ba3 = float(np.mean([(pg[mg & (y == c)] == c).mean() for c in g3])); auc2 = float(roc_auc_score(y[mc] == c2[0], pc[mc]))
    R['R2f05_gate'] = dict(sol_terra_luna_BA=round(ba3, 4), opus5_sonnet5_AUC=round(auc2, 4), pass_=bool(ba3 > 0.40 and auc2 > 0.58)); log('R2f05 gate', R['R2f05_gate'])
    judge_add('R2f05', head(XK, g3) + head(XK, c2), allr, extra=dict(gate=R['R2f05_gate']))

    # ---- R2f-01 learned PN ----
    se = np.load(ROOT / 'out/v14/H1/se_emb.npz', allow_pickle=True); assert (se['train_ids'].astype(str) == ids).all()
    Tpn, Traw, _ = pn(se['X_train'], 'style', R)
    judge_add('R2f01', Tpn, allr); judge_add('R2f01_ref_raw_style', Traw, allr)
    mini = np.load(ROOT / 'out/v14/H23/topic/train_emb_minilm.npy'); tt = pd.read_csv(ROOT / 'out/v14/H23/topic/train_topic.csv', dtype={'id': str})
    assert (tt.id.values == ids).all()
    Tpm, Trm, _ = pn(mini, 'minilm', R); judge_add('R2f01_ref_minilm', Tpm, allr); judge_add('R2f01_ref_raw_minilm', Trm, allr)

    # ---- R2f-08 GLM / Qwen3-8B 비 ----
    import p0a
    fl, gl = p0a.traces(160, ids); qw = qwen_first(160); cov = cover_v1(Bn)
    mean = lambda a: float(np.mean(a)) if len(a) else 0.0; q25 = lambda a: float(np.quantile(a, 0.25)) if len(a) else 0.0
    X8b = np.array([[mean(g) - mean(q), mean(f) - mean(q), q25(g) - q25(q), q25(f) - q25(q)] for f, g, q in zip(fl, gl, qw)])
    ll = np.load(ROOT / 'analysis_v21/H38_v1cap/logs/ll_lum160.npy'); fab = L.index('claude-fable-5')
    sv1 = ll[:, fab] - np.logaddexp(ll[:, GLM[0]], ll[:, GLM[1]])
    trio = [fab] + GLM; gr = cov & np.isin(y, trio); lab = (y == fab)
    pz = np.full(N, np.nan)
    for k in range(5):
        m = gr & (fold != k); te = gr & (fold == k); Z = np.c_[sv1, X8b]; sc = StandardScaler().fit(Z[m])
        pz[te] = lr().fit(sc.transform(Z[m]), lab[m]).predict_proba(sc.transform(Z[te]))[:, 1]
    a0 = float(roc_auc_score(lab[gr], sv1[gr])); a1 = float(roc_auc_score(lab[gr], pz[gr]))
    R['R2f08_gate'] = dict(rows=int(gr.sum()), fable=int((gr & lab).sum()), auc_v1=round(a0, 4), auc_v1_plus=round(a1, 4), pass_=bool(a1 >= a0 + 0.03)); log('R2f08 gate', R['R2f08_gate'])
    judge_add('R2f08', head(X8b, trio), cov, extra=dict(gate=R['R2f08_gate']))

    # ---- R2f-03 덮개 칸별 (T, w) ----
    import v1_stage as vs
    D = vs.compute_hybrid_delta(Bn, ll, L, p0a.W, p0a.HREF, hybrid_alpha=0.55, marg_w=1.2, marg_href=0.90)[0]
    rows = np.flatnonzero(cov); Dsub = vs.compute_hybrid_delta(Bn, ll[rows], L, p0a.W, p0a.HREF, hybrid_alpha=0.55, marg_w=1.2, marg_href=0.90)[0]
    assert np.allclose(D[rows], Dsub), 'd_lum 행 독립 아님'
    blend, decide = __import__('proxy_h71').load_funcs(y)
    dec = lambda Z: decide(np.exp(lsm(Z))).argmax(1)
    cell = cov.astype(int) * 2 + low_conf(Bn).astype(int)
    R['R2f03_cells'] = {str(c): int((cell == c).sum()) for c in range(4)}
    TG, WG = (0.6, 0.8, 1.0, 1.25, 1.6), (0.0, 0.5, 1.0, 1.5, 2.0)

    def apply(Z, cl, D_, Tc, Wc):
        o = Z.copy()
        for c in range(4):
            m = cl == c; o[m] = Z[m] / Tc[c] + ((Wc[c] - 1) * D_[m] if c >= 2 else 0)
        return o
    Tk, Wk = {}, {}; Z3 = Bn.copy()
    for k in range(5):
        a = np.flatnonzero(fold != k); Tc, Wc = [1.0] * 4, [1.0] * 4
        for _ in range(2):
            for c in range(4):
                best = None
                for t in TG:
                    for w in (WG if c >= 2 else (1.0,)):
                        T_, W_ = list(Tc), list(Wc); T_[c], W_[c] = t, w
                        s = wba(y[a], dec(apply(Bn[a], cell[a], D[a], T_, W_)))
                        key = (s, -abs(np.log(t)) - abs(w - 1))
                        if best is None or key > best[0]: best = (key, t, w)
                Tc[c], Wc[c] = best[1], best[2]
        Tk[k], Wk[k] = Tc, Wc; bm = fold == k; Z3[bm] = apply(Bn[bm], cell[bm], D[bm], Tc, Wc)
        log('R2f03 fold', k, 'T', Tc, 'w', Wc)
    d0, d1 = dec(Bn), dec(Z3); pr = paired(d0, d1); pr['changed'] = int((d0 != d1).sum())
    pr['fold_delta'] = [round(wba(y[fold == k], d1[fold == k]) - wba(y[fold == k], d0[fold == k]), 4) for k in range(5)]
    pr['T'] = Tk; pr['w'] = Wk; pr['argmax_ref'] = paired(Bn.argmax(1), Z3.argmax(1)); pr['argmax_ref']['changed'] = int((Bn.argmax(1) != Z3.argmax(1)).sum())
    R['cards']['R2f03'] = pr; log('R2f03', json.dumps({k: pr[k] for k in ('delta', 'ci95', 'two_sd', 'fix', 'brk', 'changed', 'fold_delta')}))

    np.savez_compressed(OUT / 'terms.npz', **{f'T_{k}': v.astype(np.float32) for k, v in TM.items()}, **{f'S_{k}': v for k, v in SEL.items()},
                        **{f'W_{k}': v for k, v in WS.items()}, D=D.astype(np.float32), cell=cell,
                        R2f03_T=np.array([Tk[k] for k in range(5)]), R2f03_W=np.array([Wk[k] for k in range(5)]))
    R['seconds'] = round(time.time() - T0, 1)
    (LOGS / ('terms_h78_smoke.json' if SMOKE else 'terms_h78.json')).write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float))
    log('== H78 TERMS DONE')


# ================= frames =================
def frames():
    import proxy_h71 as P71, grpframe as GF, gauss as ga, proxy_all as PA
    z = np.load(OUT / 'terms.npz'); D, cell_full = z['D'].astype(np.float64), z['cell']
    R3T, R3W = z['R2f03_T'], z['R2f03_W']
    cards = sorted({k[2:] for k in z.files if k.startswith('T_')})
    TM = {k: z[f'T_{k}'].astype(np.float64) for k in cards}; WS = {k: z[f'W_{k}'] for k in cards}
    COVSEL = {'R2f08'}   # 틀 안 덮개로 다시 고름
    frames_ = ['F1', 'Q04'] if SMOKE else ['F1', 'Q04', 'D13', 'FULL']
    ctx = GF.load_ctx(with_pool='D13' in frames_); assert (ctx['y'] == y).all() and (ctx['fold'] == fold).all()
    pid = ctx['pid']
    Lr = {}
    for n in ('q14v5', 'q8v5', 'll8v5'):
        d = np.load(ROOT / f'out/v20/H7/kaushik_ref/judge_{n}/{n}_oof_B0.npz', allow_pickle=True)
        assert [str(x) for x in d['labels']] == L and (d['ids'].astype(str) == ids).all(); Lr[n] = lsm(d['logits'].astype(np.float64))
    Lr['LA'] = PA.load_base()[1]
    prm = {}
    for k in range(5):
        I = np.flatnonzero(fold != k)
        for n in P71.W_G:
            p = ga.fit(Lr[n][I], y[I], pid[I], P71.CFG); p['T1'] = p['Tg'] = 3.0; prm[(n, k)] = p
    blend, decide = P71.load_funcs(y)
    dec = lambda S: decide(np.exp(lsm(S))).argmax(1)

    def gauss_terms(src, G):
        sz = np.bincount(G); res = np.zeros((len(src), 18))
        for g in np.flatnonzero((sz >= 2) & (sz <= 18)):
            rr = np.flatnonzero(G == g); kk = np.bincount(fold[src[rr]]).argmax()
            for n, w in P71.W_G.items():
                p = prm[(n, kk)]; res[rr] += w * ga.group_logpost(ga.transform(Lr[n][src[rr]], p), p, cfg={})
        return res / P71.NT

    KS = (2, 3, 4, 6)
    R = dict(design='fcedcf2', frames={}); ALL = {}
    for fname in frames_:
        reps = 1 if fname == 'FULL' else (2 if SMOKE else 5)
        A = {c: [] for c in cards + ['R2f03'] + [f'tw{k}' for k in KS]}; A.update(base=[], base_veto=[], y=[], cl=[], fo=[])
        for r in range(reps):
            fr = GF.make_frame(fname, r, ctx); src, sc, G = fr['src'], fr['scored'], fr['G']; sz = np.bincount(G)
            Gt = gauss_terms(src, G); Bs = Bn[src]
            TW = {k: P71.TWIN * sum(w * P71.centre(Lr[n][src], G, sz[G] >= k) for n, w in P71.W_TW.items()) / P71.NT for k in KS}
            S0 = Bs + TW[2] + Gt; d0 = dec(S0); scr = np.flatnonzero(sc)
            A['base'].append(d0[sc]); A['base_veto'].append(veto_fix(np.exp(lsm(S0))[sc], d0[sc], src[sc]))
            wf = lambda c: WS[c][fold[src]][:, None]
            covf = cover_v1(Bs)
            for c in cards:
                term = TM[c][src] * (covf[:, None] if c in COVSEL else 1.0)
                S = S0 + wf(c) * term; d1 = dec(S)
                A[c].append(veto_fix(np.exp(lsm(S))[sc], d1[sc], src[sc]) if c.startswith('R1f01') else d1[sc])
            cellf = covf.astype(int) * 2 + low_conf(Bs).astype(int); S3 = S0.copy(); fk = fold[src]
            for i in range(len(src)):
                cc = cellf[i]; S3[i] = S0[i] / R3T[fk[i]][cc] + ((R3W[fk[i]][cc] - 1) * D[src[i]] if cc >= 2 else 0)
            A['R2f03'].append(dec(S3)[sc])
            for k in KS: A[f'tw{k}'].append(dec(Bs + TW[k] + Gt)[sc])
            A['y'].append(y[src][sc]); A['cl'].append(np.array([f'{fname}|{r}|{p}' for p in pid[src][sc]])); A['fo'].append(fold[src][sc])
            log(fname, 'rep', r, 'rows', len(src), 'scored', int(sc.sum()), 'groups>=2', int((sz >= 2).sum()))
        V = {k: np.concatenate(v) for k, v in A.items()}; ALL[fname] = V
        fres = dict(reps=reps, scored=int(len(V['y'])), ba_base=round(wba(V['y'], V['base']), 4), cmp={})
        for c in cards + ['R2f03']:
            ref = V['base_veto'] if c.startswith('R1f01') else V['base']
            cm = PA.paired2(V['y'], ref, V[c], V['cl']); cm['changed'] = int((ref != V[c]).sum()); fres['cmp'][c] = cm
        # R1f-03: fold별 k nested(이 틀 반복 합친 채점 행 중 fold ≠ f에서 고름)
        kk = []; dk = V['base'].copy()
        for f in range(5):
            o = V['fo'] != f; best = max(KS[1:], key=lambda k: (wba(V['y'][o], V[f'tw{k}'][o]), -k)); kk.append(best); dk[V['fo'] == f] = V[f'tw{best}'][V['fo'] == f]
        V['R1f03'] = dk; cm = PA.paired2(V['y'], V['base'], dk, V['cl']); cm['changed'] = int((V['base'] != dk).sum()); cm['k'] = kk; fres['cmp']['R1f03'] = cm
        for k in KS[1:]:
            cm = PA.paired2(V['y'], V['base'], V[f'tw{k}'], V['cl']); cm['changed'] = int((V['base'] != V[f'tw{k}']).sum()); fres['cmp'][f'R1f03_ref_k{k}'] = cm
        R['frames'][fname] = fres
        log('==', fname, json.dumps({c: (v['delta'], v['ci95'], v['two_sd'], v['fix'], v['brk'], v['changed']) for c, v in fres['cmp'].items()}))
        (LOGS / ('frames_h78_smoke.json' if SMOKE else 'frames_h78.json')).write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float))
    # R1f-03 세 틀 이은 판
    J3 = [f for f in ('F1', 'Q04', 'D13') if f in ALL]
    cat = lambda k: np.concatenate([ALL[f][k] for f in J3])
    cm = PA.paired2(cat('y'), cat('base'), cat('R1f03'), cat('cl')); cm['changed'] = int((cat('base') != cat('R1f03')).sum()); R['R1f03_pooled'] = cm
    log('R1f03 pooled', json.dumps(cm))
    R['seconds'] = round(time.time() - T0, 1)
    (LOGS / ('frames_h78_smoke.json' if SMOKE else 'frames_h78.json')).write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float))
    log('== H78 FRAMES DONE')


if __name__ == '__main__':
    {'terms': terms, 'frames': frames}[sys.argv[1]]()
