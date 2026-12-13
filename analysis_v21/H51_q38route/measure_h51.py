"""v21-H51 (design 8b0be56, thresholds fixed before results): R2c-03 Dawid-Skene / IBCC reader confusion matrices over B / Bq,
and R2c-04 learned q38r deferral rule vs the H37 margin rule, both in the H34 frame (B0 5 folds, judge_h20.paired).

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H51_q38route/measure_h51.py > analysis_v21/H51_q38route/logs/measure_h51.log
"""
import contextlib, io, json, os, runpy, sys, time
os.environ.setdefault('OMP_NUM_THREADS', '2')
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(str(ROOT / 'analysis_v21/H34_r3readers/measure_h34.py'))
np, J, wba, LABELS = ns['np'], ns['J'], ns['wba'], ns['LABELS']
y, fold, G, B, M, R, nq8, PBmt, nested, tr = ns['y'], ns['fold'], ns['G'], ns['B'], ns['M'], ns['R'], ns['nq8'], ns['PBmt'], ns['nested'], ns['tr']
N = len(y); allr = np.ones(N, bool); Q = M['q38r4_oof']; t0 = time.time()
Bq, wq = nested(B, Q, allr)
print('B BA', round(wba(y, B.argmax(1)), 4), '| Bq BA', round(wba(y, Bq.argmax(1)), 4), wq)
assert abs(wba(y, B.argmax(1)) - 0.7109) <= 0.001 and abs(wba(y, Bq.argmax(1)) - 0.7309) <= 0.001, 'H34 frame reproduction: stop'
RS = lambda s=0: np.random.RandomState(s)
res = dict(base=dict(B=round(wba(y, B.argmax(1)), 4), Bq=round(wba(y, Bq.argmax(1)), 4), Bq_w=wq))

# ---------------- R2c-03 Dawid-Skene ----------------
READ = {'q14v5': R['q14v5'], 'q8v5': R['q8v5'], 'll8v5': R['ll8v5'], 'nq8': nq8, 'PBmt': PBmt, 'q38r4': Q}
RN = list(READ); LP = np.stack([READ[k] for k in RN])                      # (6, N, 18) log probs
ANN = LP.argmax(2)                                                           # (6, N)
RANK = np.argsort(-LP, 2)[:, :, :3]                                          # (6, N, 3)
K = 18


def lse(a, ax):
    m = a.max(ax, keepdims=True); return (m + np.log(np.exp(a - m).sum(ax, keepdims=True))).squeeze(ax)


def logpi(ann, rows, lab, nout, alpha, soft=None):
    """ann (n_rows_all,) outputs; counts over rows with labels lab (hard) and optional soft (n_soft rows, K) posteriors."""
    C = np.zeros((K, nout)); np.add.at(C, (lab, ann[rows]), 1.0)
    if soft is not None:
        srows, T = soft; np.add.at(C.T, ann[srows], T)                      # C[:, out] += T row
    C += alpha; return np.log(C / C.sum(1, keepdims=True))


def post(var, trn, tst, lab):
    """log posterior (len(tst), 18) for variant var; pi fitted on rows trn with labels lab."""
    if var in ('D1', 'K'):
        return J.lsm(sum(logpi(ANN[r], trn, lab, K, 0.5)[:, ANN[r][tst]].T for r in range(len(RN))))
    if var == 'D2':
        return J.lsm(sum(logpi(RANK[r, :, k], trn, lab, K, 0.5)[:, RANK[r, tst, k]].T for r in range(len(RN)) for k in range(3)))
    if var == 'D5':
        return J.lsm(sum(lse(logpi(ANN[r], trn, lab, K, 0.5)[None, :, :] + LP[r][tst][:, None, :], 2) for r in range(len(RN))))
    if var == 'D4':
        agree = [[(ANN[a][trn] == ANN[b][trn]).mean() if a < b else -1 for b in range(len(RN))] for a in range(len(RN))]
        a, b = np.unravel_index(int(np.argmax(agree)), (len(RN), len(RN))); joint = ANN[a] * K + ANN[b]
        s = logpi(joint, trn, lab, K * K, 0.05)[:, joint[tst]].T
        s += sum(logpi(ANN[r], trn, lab, K, 0.5)[:, ANN[r][tst]].T for r in range(len(RN)) if r not in (a, b))
        post.pair = (RN[a], RN[b]); return J.lsm(s)
    if var == 'D3':
        Ls = [logpi(ANN[r], trn, lab, K, 0.5) for r in range(len(RN))]
        for _ in range(20):
            T = np.exp(J.lsm(sum(Ls[r][:, ANN[r][tst]].T for r in range(len(RN)))))
            Ls = [logpi(ANN[r], trn, lab, K, 0.5, soft=(tst, T)) for r in range(len(RN))]
        return J.lsm(sum(Ls[r][:, ANN[r][tst]].T for r in range(len(RN))))
    raise ValueError(var)


GW = np.round(np.arange(0, 2.001, 0.1), 2)


def ds_nested(base, var):
    out = base.copy(); ws = []; rs = RS(51)
    lab_of = (lambda rows: rs.permutation(y[rows])) if var == 'K' else (lambda rows: y[rows])
    for k in range(5):
        trk = np.flatnonzero(fold != k); tek = np.flatnonzero(fold == k)
        inner = np.zeros((N, K))
        for j in range(5):
            if j == k: continue
            a = np.flatnonzero((fold != k) & (fold != j)); b = np.flatnonzero(fold == j)
            inner[b] = post(var, a, b, lab_of(a))
        w = max(GW, key=lambda w: (wba(y[trk], (base[trk] + w * inner[trk]).argmax(1)), -w)); ws.append(float(w))
        out[tek] = base[tek] + w * post(var, trk, tek, lab_of(trk))
    return out, ws


def judge03(r):
    return bool(r['delta'] >= r['two_sd'] and r['ci95'][0] > 0 and r['fix'] > 1.3 * r['brk'])


print('\n== R2c-03 Dawid-Skene (annotators', RN, ') ==')
for bn, base in (('Bq', Bq), ('B', B)):
    for var in ('D1', 'K', 'D2', 'D3', 'D4', 'D5'):
        o, ws = ds_nested(base, var); r = J.paired(y, base.argmax(1), o.argmax(1), G, RS(0))
        r.update(w=ws, pass_rule=judge03(r))
        if var == 'D4': r['pair'] = list(post.pair)
        res[f'R03_{bn}_{var}'] = r; print(bn, var, json.dumps(r), f'{time.time() - t0:.0f}s', flush=True)
# single-reader DS posterior alone (info)
o = np.zeros((N, K))
for k in range(5):
    a = np.flatnonzero(fold != k); b = np.flatnonzero(fold == k); o[b] = post('D1', a, b, y[a])
res['R03_D1_alone_ba'] = round(wba(y, o.argmax(1)), 4); print('D1 posterior alone BA', res['R03_D1_alone_ba'])
d1, kk = res['R03_Bq_D1'], res['R03_Bq_K']
res['verdict_R2c03'] = dict(pass_=bool(d1['pass_rule'] and kk['delta'] <= 0), D1_Bq=d1['delta'], two_sd=d1['two_sd'], ci=d1['ci95'],
                            fix_brk=[d1['fix'], d1['brk']], K_delta=kk['delta'],
                            other_pass_ref=[v for v in ('D2', 'D3', 'D4', 'D5') if res[f'R03_Bq_{v}']['pass_rule']])
print('verdict R2c-03', json.dumps(res['verdict_R2c03']), flush=True)

# ---------------- R2c-04 learned deferral ----------------
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
W0 = 1.4
srt = np.sort(B, 1); margin = srt[:, -1] - srt[:, -2]; pB = B.argmax(1)
P = np.exp(B); ent = -(P * B).sum(1)
others = np.stack([R['q14v5'].argmax(1), R['q8v5'].argmax(1), R['ll8v5'].argmax(1), nq8.argmax(1), PBmt.argmax(1)])
ndis = (others != pB[None]).sum(0); ndist = np.array([len(set(others[:, i]) | {pB[i]}) for i in range(N)])
FAM = ['gpt', 'gemini', 'claude', 'qwen', 'glm', 'kimi']; famof = np.array([FAM.index(next(f for f in FAM if l.startswith(f))) for l in LABELS])
fam1h = np.eye(len(FAM))[famof[pB]]
loglen = np.log1p(tr.text.fillna('').str.len().values.astype(float))
Xall = np.column_stack([margin, srt[:, -1], ent, ndis, ndist, loglen, fam1h]); XnoF = Xall[:, :6]
tgt = (((B + W0 * Q).argmax(1) == y).astype(int) - (pB == y).astype(int))
cw = 1.0 / np.bincount(y, minlength=K)[y]
print('\n== R2c-04 deferral: target counts (-1/0/+1)', np.bincount(tgt + 1).tolist(), '| ndis mean', round(ndis.mean(), 3))


def lr_scores(X):
    s = np.zeros(N)
    for k in range(5):
        a = fold != k; sc = StandardScaler().fit(X[a])
        lr = LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(X[a]), tgt[a], sample_weight=cw[a])
        p = lr.predict_proba(sc.transform(X[fold == k])); cl = list(lr.classes_)
        s[fold == k] = p[:, cl.index(1)] - p[:, cl.index(-1)]
    return s


def select(score, share):
    """per outer fold, the ceil(share * n_k) rows with the highest score (stable)."""
    sel = np.zeros(N, bool)
    for k in range(5):
        ix = np.flatnonzero(fold == k); n = int(np.ceil(share * len(ix))); sel[ix[np.argsort(-score[ix], kind='stable')[:n]]] = True
    return sel


SC = {'margin': -margin, 'L1': lr_scores(Xall), 'L2_agree': ndis * 1000.0 - margin, 'L3_nofam': lr_scores(XnoF)}
for share in (0.25, 0.15, 0.35):
    outs = {}
    for name, s in SC.items():
        sel = select(s, share); o, ws = nested(B, Q * sel[:, None], allr); outs[name] = (o, ws, sel)
        rb = J.paired(y, pB, o.argmax(1), G, RS(0)); res[f'R04_{share}_{name}_vsB'] = dict(rows=int(sel.sum()), w=ws, **rb)
        print(f'share {share} {name}: vs B', json.dumps(res[f'R04_{share}_{name}_vsB']), flush=True)
    om = outs['margin'][0].argmax(1); fm = res[f'R04_{share}_margin_vsB']['fix']
    for name in ('L1', 'L2_agree', 'L3_nofam'):
        r = J.paired(y, om, outs[name][0].argmax(1), G, RS(0)); fl = res[f'R04_{share}_{name}_vsB']['fix']
        r.update(fix_vsB=fl, fix_margin_vsB=fm, fix_ratio=round(fl / max(1, fm), 3), overlap_rows=int((outs[name][2] & outs['margin'][2]).sum()))
        r['pass_rule'] = bool(r['delta'] >= r['two_sd'] and r['ci95'][0] > 0 and fl >= 1.15 * fm)
        res[f'R04_{share}_{name}_vsMargin'] = r; print(f'share {share} {name} vs margin', json.dumps(r), flush=True)
m = res['R04_0.25_L1_vsMargin']
res['verdict_R2c04'] = dict(pass_=m['pass_rule'], delta=m['delta'], ci=m['ci95'], two_sd=m['two_sd'], fix_ratio=m['fix_ratio'],
                            ref_pass=[k for k in res if k.startswith('R04_') and k.endswith('vsMargin') and res[k]['pass_rule']])
print('verdict R2c-04', json.dumps(res['verdict_R2c04']))
res['cpu_s'] = round(time.time() - t0, 1)
(HERE / 'measure_h51.json').write_text(json.dumps(res, indent=1, default=str)); print('wrote measure_h51.json', res['cpu_s'], 's')
