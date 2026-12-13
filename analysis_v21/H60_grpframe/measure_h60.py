"""v21-H60 대리(design 9822c39, 결과 전). 틀마다 H14 E2 · H50 V1/V2 · H19 rcc · H25(rcc→E2) · R1d-02 DG를 Bn 바탕(R78)에서 잼.

    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 nice -n 10 .venv/bin/python analysis_v21/H60_grpframe/measure_h60.py OUTDIR [--frames K2,P19] [--reps N]
"""
import json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in (HERE, ROOT / 'analysis_v21/H25_all', ROOT / 'analysis_v21/H24_colab', ROOT / 'analysis_v21/H11_s10pre/src'):
    sys.path.insert(0, str(p))
import grpframe as GF  # noqa: E402
import gauss as ga  # noqa: E402  (Av734tp 셀 13 그대로)
import proxy_all as PA  # noqa: E402  (H25: e2_assign 배포 본문, paired2, h19core · rt head)
import atlas_base as AB  # noqa: E402
from ntl_eval import LABELS, wba  # noqa: E402

CFG = dict(red='wpca', d=128, se_shrink='lw', sp_shrink='lw', lam_floor=1e-4, n_exact=5, inj=True, iters=5, repel=True, sp_scale=1.0)  # 셀 24 _gcfg
W = dict(q14v5=0.70 / 3.0 / 3, q8v5=0.44 / 2.0 / 3)
VAR = dict(base={}, V1=dict(inj=False), V2=dict(inj=False, repel=False))
ORDER = ['K2', 'K13', 'P19', 'SINGLE', 'FULL', 'UNEVEN', 'F1', 'Q04', 'D13']
T0 = time.time()


def log(*a):
    print(f'[{time.time() - T0:7.1f}s]', *a, flush=True)


def lsm(x):
    x = x - x.max(1, keepdims=True); return x - np.log(np.exp(x).sum(1, keepdims=True))


def main(out, frames, reps_override=None):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    ctx = GF.load_ctx(with_pool='D13' in frames); y, pid, fold = ctx['y'], ctx['pid'], ctx['fold']
    b = AB.base(); assert (b['y'] == y).all() and (b['fold'] == fold).all()
    Bn = lsm(b['B'] / 3.0); LA = PA.load_base()[1]
    log('Bn wBA', round(wba(y, Bn.argmax(1)), 4), 'LA wBA', round(wba(y, LA.argmax(1)), 4))
    Lr = {}
    for n in W:
        d = np.load(ROOT / f'out/v20/H7/kaushik_ref/judge_{n}/{n}_oof_B0.npz', allow_pickle=True)
        assert [str(x) for x in d['labels']] == LABELS and (d['ids'].astype(str) == ctx['tr'].id.astype(str).values).all()
        Lr[n] = lsm(d['logits'].astype(np.float64))
    prm = {}
    for k in range(5):
        I = np.flatnonzero(fold != k)
        for n in Lr:
            p = ga.fit(Lr[n][I], y[I], pid[I], CFG); p['T1'] = p['Tg'] = 3.0; prm[(n, k)] = p
    log('gauss fit done', json.dumps(prm[('q8v5', 0)]['info']))
    # rcc(H19 배포 decide) — H25 proxy_all과 같은 rt head
    import h19core as C
    from build_assets import fit_rt, m3_groups, FAMCLS
    ref = np.load(PA.DS / 'h19_ref.npz'); assert (ref['ids'].astype(str) == ctx['tr'].id.astype(str).values).all()
    S_, T_ = ref['S'], ref['T']; ADK = {f: ref[f'adk_{f}'] for f in C.ADK_FAMS}; _, _, meta = C.load_heads(str(PA.DS))
    spid = np.asarray(ctx['tr'].prompt_id.astype(str).tolist()); gtr = m3_groups(spid); Xtr = np.c_[S_, C.rel(S_, gtr), T_]; RT = {}
    for k in range(5):
        RT[k] = {}
        for f in C.FAMS:
            m = (fold != k) & np.isin(y, [LABELS.index(c) for c in FAMCLS[f]])
            RT[k][f] = fit_rt(Xtr[m], np.array([FAMCLS[f].index(LABELS[v]) for v in y[m]]), spid[m])[0]
    log('rt heads done')
    lab = np.array(LABELS, dtype=object); fam_idx = np.array([C.fam_of(l) for l in LABELS], dtype=object)

    def rcc(Sx, cur, src, G):
        curs = lab[cur]; new = curs.copy(); fk = fold[src]
        for k in np.unique(fk):
            nk, _ = C.decide(Sx, LABELS, curs, S_[src], T_[src], G, {f: ADK[f][src] for f in C.ADK_FAMS}, RT[k], meta, maxch=1.0)
            r = fk == k; new[r] = nk[r]
        for f in C.FAMS:
            rows = fam_idx[cur] == f
            if (new[rows] != curs[rows]).sum() / max(1, rows.sum()) > C.MAXCH: new[rows] = curs[rows]
        return np.array([LABELS.index(c) for c in new])

    def gauss_all(src, G):
        """판마다 reader별 {base,V1,V2} 묶음 점수와 singleton 사후."""
        res = {v: np.zeros((len(src), 18)) for v in VAR}; sing = np.zeros((len(src), 18))
        for g in np.unique(G):
            rr = np.flatnonzero(G == g); kk = np.bincount(fold[src[rr]]).argmax()
            for n in Lr:
                p = prm[(n, kk)]; U = ga.transform(Lr[n][src[rr]], p)
                s1 = ga.log_softmax(ga.singleton_ll(U, p['m'], p['lam']) / p['T1']); sing[rr] += W[n] * s1
                for v, vc in VAR.items():
                    res[v][rr] += W[n] * (s1 if len(rr) == 1 else ga.group_logpost(U, p, cfg=vc))
        return res, sing

    R = dict(design='9822c39', base='Bn = log_softmax(B/3) (R78)', W=W, frames={})
    for fname in frames:
        reps = reps_override or GF.REPS[fname]
        A = {k: [] for k in ('y', 'cl', 'base', 'E2', 'V1', 'V2', 'rcc', 'H25', 'DG', 'LA_base', 'LA_E2', 'LA_V1', 'LA_DG')}
        stat = dict(rows=0, scored=0, groups2=0, dup_groups=0, scored_in_group2=0, size_hist={}, nb_mean=[], w_mean=[], e2_changed=0)
        for r in range(reps):
            fr = GF.make_frame(fname, r, ctx); src, sc, G = fr['src'], fr['scored'], fr['G']
            sz = np.bincount(G); yy = y[src]
            stat['rows'] += len(src); stat['scored'] += int(sc.sum()); stat['groups2'] += int((sz >= 2).sum())
            stat['dup_groups'] += int(sum(len(np.unique(yy[G == g])) < sz[g] for g in np.flatnonzero(sz >= 2)))
            stat['scored_in_group2'] += int((sc & (sz[G] >= 2)).sum())
            for s_ in sz[sz > 0]: stat['size_hist'][int(s_)] = stat['size_hist'].get(int(s_), 0) + 1
            gs, sing = gauss_all(src, G)
            w = np.sqrt(np.minimum(1.0, fr['nb'] / 3.0))[:, None]; stat['nb_mean'].append(float(fr['nb'][sc].mean())); stat['w_mean'].append(float(w[sc].mean()))
            dg = np.where(sz[G][:, None] >= 2, w * gs['base'] + (1 - w) * sing, gs['base'])
            for bname, Bx in (('', Bn), ('LA_', LA)):
                S0 = Bx[src] + gs['base']; p0 = S0.argmax(1); pe2, info = PA.e2_assign(p0, lsm(S0), G)
                A[bname + 'base'].append(p0[sc]); A[bname + 'E2'].append(pe2[sc])
                A[bname + 'V1'].append((Bx[src] + gs['V1']).argmax(1)[sc]); A[bname + 'DG'].append((Bx[src] + dg).argmax(1)[sc])
                if not bname:
                    stat['e2_changed'] += int(info['changed'])
                    A['V2'].append((Bx[src] + gs['V2']).argmax(1)[sc])
                    pr = rcc(S0, p0, src, G); A['rcc'].append(pr[sc]); A['H25'].append(PA.e2_assign(pr, lsm(S0), G)[0][sc])
            A['y'].append(yy[sc]); A['cl'].append(pid[src][sc])
            log(fname, 'rep', r, 'rows', len(src), 'scored', int(sc.sum()), 'groups>=2', int((sz >= 2).sum()))
        V = {k: np.concatenate(v) for k, v in A.items()}
        stat['nb_mean'] = round(float(np.mean(stat['nb_mean'])), 3); stat['w_mean'] = round(float(np.mean(stat['w_mean'])), 3)
        stat['size_hist'] = dict(sorted(stat['size_hist'].items())); fres = dict(reps=reps, **stat, cmp={})
        for nm, (o, n) in dict(E2=('base', 'E2'), V1=('base', 'V1'), V2=('base', 'V2'), rcc=('base', 'rcc'), H25=('base', 'H25'), DG=('base', 'DG'),
                               LA_E2=('LA_base', 'LA_E2'), LA_V1=('LA_base', 'LA_V1'), LA_DG=('LA_base', 'LA_DG')).items():
            fres['cmp'][nm] = PA.paired2(V['y'], V[o], V[n], V['cl']); fres['cmp'][nm]['changed'] = int((V[o] != V[n]).sum())
        fres['ba_base'] = round(wba(V['y'], V['base']), 4)
        R['frames'][fname] = fres
        log('==', fname, json.dumps({k: (v['delta'], v['two_sd'], v['fix'], v['brk']) for k, v in fres['cmp'].items()}), 'dup', stat['dup_groups'], '/', stat['groups2'])
        (out / 'h60.json').write_text(json.dumps(R, indent=1, default=float))
    judge(R); (out / 'h60.json').write_text(json.dumps(R, indent=1, default=float))


def judge(R):
    F = R['frames']; j = {}
    if 'K2' in F and 'D13' in F:   # design 4장 1
        k2, d13 = F['K2']['cmp']['E2'], F['D13']['cmp']['E2']
        j['gate'] = 'K2' if k2['delta'] < 0 else ('D13' if d13['delta'] < 0 else 'NONE')
        j['gate_K2_E2'] = k2['delta']; j['gate_D13_E2'] = d13['delta']
        if j['gate'] != 'NONE':
            j['remeasure'] = {c: dict(delta=F[j['gate']]['cmp'][c]['delta'], two_sd=F[j['gate']]['cmp'][c]['two_sd'], ci95=F[j['gate']]['cmp'][c]['ci95'],
                                      fix=F[j['gate']]['cmp'][c]['fix'], brk=F[j['gate']]['cmp'][c]['brk']) for c in ('E2', 'V1', 'V2', 'rcc', 'H25')}
    if all(f in F for f in ('P19', 'FULL', 'F1', 'Q04', 'SINGLE')):   # design 4장 3
        p = F['P19']['cmp']['DG']; fu = F['FULL']['cmp']['DG']
        assert F['SINGLE']['cmp']['DG']['changed'] == 0, 'SINGLE DG가 바뀜(버그)'
        lever = p['changed'] >= 20; reg = j.get('gate', 'NONE')
        ok = (p['delta'] >= p['two_sd'] and fu['delta'] >= -fu['two_sd'] / 2 and F['F1']['cmp']['DG']['delta'] > 0 and F['Q04']['cmp']['DG']['delta'] > 0
              and (reg == 'NONE' or F[reg]['cmp']['DG']['delta'] > 0))
        j['DG'] = 'NO_LEVER' if not lever else ('PASS' if ok else ('CLOSE' if p['delta'] < p['two_sd'] / 2 else 'BUNDLE'))
        j['DG_vals'] = {f: F[f]['cmp']['DG']['delta'] for f in F}; j['DG_P19_changed'] = p['changed']
    R['judge'] = j; log('판정 입력:', json.dumps(j))


if __name__ == '__main__':
    a = sys.argv[1:]; fr = a[a.index('--frames') + 1].split(',') if '--frames' in a else ORDER
    rp = int(a[a.index('--reps') + 1]) if '--reps' in a else None
    main(a[0], fr, rp); log('== H60 DONE')
