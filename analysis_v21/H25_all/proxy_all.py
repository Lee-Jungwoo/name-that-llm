"""v21-H25 합친 대리(design c5a59eb, 결과 전). B0 A 근사 OOF 위에 무리 안 head(H19 rcc, 배포 decide) → E2(H14 배포 e2_assign)를 A 순서로.
gauss(H18) 단계는 q8v5 fold 특징이 있을 때만(--gauss SCORES.npz, 같은 표본의 기준 · 후보 gauss 점수). 없으면 design 3·4장 경계 규칙.

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python analysis_v21/H25_all/proxy_all.py OUTDIR [--gauss SCORES.npz]
"""
import json, sys, time
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; DS = ROOT / 'out/v21/H19/ds'
for p in (DS, ROOT / 'analysis_v21/H19_resid_cell', ROOT / 'analysis_v20/H20_sibclm', ROOT / 'analysis_v21/H9_ideas2', ROOT / 'tools/eval'):
    sys.path.insert(0, str(p))
import h19core as C  # noqa: E402  (배포 사본)
from build_assets import fit_rt, m3_groups, FAMCLS  # noqa: E402
from judge_h20 import load_base, lsm  # noqa: E402
from e2_real import capped_agglo  # noqa: E402  (A infer.py 그대로)
from ntl_eval import LABELS, wba  # noqa: E402

REPS, M, SEED0, NBOOT = 20, 3, 500, 2000
W_G = 0.073
SINGLE = dict(gauss=0.0032, rcc=0.0115, e2=0.0050)   # 원 측정(design 4장)
GAUSS_UP = 0.0060
T0 = time.time()


def log(*a):
    print(f'[{time.time() - T0:7.1f}s]', *a, flush=True)


def e2_assign(pred, S, G):   # H14 커널 셀 24 · 35 바이트 그대로(함수 본문)
    from scipy.optimize import linear_sum_assignment
    pred = np.asarray(pred).astype(int).copy(); S = np.asarray(S, dtype=np.float64); G = np.asarray(G)
    assert S.ndim == 2 and S.shape[0] == len(pred) == len(G)
    info = dict(groups=0, rows=0, changed=0)
    for g in np.unique(G):
        rows = np.flatnonzero(G == g)
        if len(rows) < 2 or len(rows) > S.shape[1] or len(np.unique(pred[rows])) == len(rows):
            continue
        T = np.where(np.isfinite(S[rows]), S[rows], -1e9)
        T[np.arange(len(rows)), pred[rows]] = T.max(1) + 1e-6
        ri, ci = linear_sum_assignment(-T)
        new = pred[rows].copy(); new[ri] = ci
        info['groups'] += 1; info['rows'] += len(rows); info['changed'] += int((new != pred[rows]).sum())
        pred[rows] = new
    return pred, info


def paired2(y, old, new, groups, seed=0):
    rs = np.random.RandomState(seed)
    d = wba(y, new) - wba(y, old); fix = int(((new == y) & (old != y)).sum()); brk = int(((new != y) & (old == y)).sum())
    ug = np.unique(groups); gi = {g: np.flatnonzero(groups == g) for g in ug}; bs = []
    for _ in range(NBOOT):
        ix = np.concatenate([gi[g] for g in rs.choice(ug, len(ug))]); bs.append(wba(y[ix], new[ix]) - wba(y[ix], old[ix]))
    n = len(y); f = (fix + brk) / n; sd = float(np.sqrt(f / n)); bsd = float(np.std(bs))
    return dict(n=n, ba_old=round(wba(y, old), 4), ba_new=round(wba(y, new), 4), delta=round(d, 4),
                ci95=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)], fix=fix, brk=brk, f=round(f, 4),
                two_sd_paired=round(2 * sd, 4), two_sd_boot=round(2 * bsd, 4), two_sd=round(max(2 * sd, 2 * bsd), 4))


def main(out, gauss_npz=None):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    tr, L, y, fold = load_base(); pid = np.asarray(tr.prompt_id.astype(str).tolist()); texts = np.asarray(tr.text.fillna('').astype(str).tolist(), dtype=object)
    ref = np.load(DS / 'h19_ref.npz'); assert (ref['ids'].astype(str) == tr.id.astype(str).values).all()
    S, T = ref['S'], ref['T']; ADK = {f: ref[f'adk_{f}'] for f in C.ADK_FAMS}
    _, _, meta = C.load_heads(str(DS))
    log('base', len(y), 'prompts', len(np.unique(pid)), 'wBA A근사', round(wba(y, L.argmax(1)), 4))
    # rt head: 행의 B0 fold 밖으로 맞춤 (check_h19 P1 꼴)
    gtr = m3_groups(pid); Xtr = np.c_[S, C.rel(S, gtr), T]; RT = {}
    for k in range(5):
        RT[k] = {}
        for f in C.FAMS:
            m = (fold != k) & np.isin(y, [LABELS.index(c) for c in FAMCLS[f]])
            RT[k][f] = fit_rt(Xtr[m], np.array([FAMCLS[f].index(LABELS[v]) for v in y[m]]), pid[m])[0]
        log('rt fold', k)
    lab = np.array(LABELS, dtype=object); fam_idx = np.array([C.fam_of(l) for l in LABELS], dtype=object)

    def rcc(Lx, cur, ix, G):
        """배포 decide(maxch 1)를 fold마다 판 전체에 걸고 그 fold 행만 받음 → 무리 바뀜 비율 > MAXCH면 판 전체에서 그 무리 되돌림."""
        curs = lab[cur]; new = curs.copy()
        for k in np.unique(fold[ix]):
            nk, _ = C.decide(Lx, LABELS, curs, S[ix], T[ix], G, {f: ADK[f][ix] for f in C.ADK_FAMS}, RT[k], meta, maxch=1.0)
            r = fold[ix] == k; new[r] = nk[r]
        info = {}
        for f in C.FAMS:
            rows = fam_idx[cur] == f; ch = int((new[rows] != curs[rows]).sum()); sh = ch / max(1, rows.sum())
            if sh > C.MAXCH: new[rows] = curs[rows]
            info[f] = dict(rows=int(rows.sum()), changed=ch, share=round(sh, 4), applied=bool(sh <= C.MAXCH))
        return np.array([LABELS.index(c) for c in new]), info

    gz = np.load(gauss_npz) if gauss_npz else None
    V = {k: [] for k in ('y', 'pid', 'rep', 'base', 'rcc', 'e2', 'rcc_e2', 'rcc_e2_truegrp', 'g_base', 'g_cand', 'all')}
    fam_ch = {f: [0, 0] for f in C.FAMS}; skip = {f: 0 for f in C.FAMS}; e2i = []; rec = []
    up = np.unique(pid)
    for r in range(REPS):
        rs = np.random.RandomState(SEED0 + r)
        ix = np.concatenate([rs.choice(np.flatnonzero(pid == p), M, replace=False) for p in up])
        v = TfidfVectorizer(sublinear_tf=True, stop_words='english', min_df=2, max_df=0.05)
        Xc = v.fit_transform(texts[ix]); G = capped_agglo((Xc @ Xc.T).toarray(), 18, 0.15)
        sg = G[:, None] == G[None, :]; sp = pid[ix][:, None] == pid[ix][None, :]; np.fill_diagonal(sg, False); np.fill_diagonal(sp, False)
        rec.append(float((sg & sp).sum() / max(1, sp.sum())))
        Lx = L[ix]; base = Lx.argmax(1)
        p_rcc, info = rcc(Lx, base, ix, G)
        for f in C.FAMS:
            fam_ch[f][0] += info[f]['changed'] if info[f]['applied'] else 0; fam_ch[f][1] += info[f]['rows']; skip[f] += not info[f]['applied']
        p_e2, i1 = e2_assign(base, lsm(Lx), G); p_re, i2 = e2_assign(p_rcc, lsm(Lx), G); e2i.append((i1['changed'], i2['changed']))
        Gt = np.unique(pid[ix], return_inverse=True)[1]
        p_rt, _ = rcc(Lx, base, ix, Gt); p_ret, _ = e2_assign(p_rt, lsm(Lx), Gt)
        for k_, a in (('y', y[ix]), ('pid', pid[ix]), ('rep', np.full(len(ix), r)), ('base', base), ('rcc', p_rcc), ('e2', p_e2), ('rcc_e2', p_re), ('rcc_e2_truegrp', p_ret)):
            V[k_].append(a)
        if gz is not None:   # 같은 표본의 gauss 점수(ix 순서), 기준 = in-sample fit, 후보 = OOF fit
            assert (gz[f'ix_{r}'] == ix).all()
            Pb, Pc = Lx + W_G * gz[f'sb_{r}'], Lx + W_G * gz[f'sc_{r}']
            gb, gc = Pb.argmax(1), Pc.argmax(1)
            pa, _ = rcc(Pc, gc, ix, G); pa, _ = e2_assign(pa, lsm(Pc), G)
            V['g_base'].append(gb); V['g_cand'].append(gc); V['all'].append(pa)
        log('rep', r, 'recall', round(rec[-1], 3), 'e2 changed', e2i[-1], {f: info[f]['share'] for f in C.FAMS})
    Vc = {k: np.concatenate(a) for k, a in V.items() if a}
    yy, cl = Vc['y'], Vc['pid']
    res = dict(design='c5a59eb', reps=REPS, m=M, rows=int(len(yy)), group_recall=round(float(np.mean(rec)), 3),
               fam_change_share={f: round(a / max(1, b), 4) for f, (a, b) in fam_ch.items()}, fam_skipped_sets=skip,
               e2_changed_mean=[round(float(np.mean([e[0] for e in e2i])), 2), round(float(np.mean([e[1] for e in e2i])), 2)], cmp={})
    for nm, (o, n) in dict(rcc=('base', 'rcc'), e2=('base', 'e2'), rcc_e2=('base', 'rcc_e2'), rcc_e2_truegrp=('base', 'rcc_e2_truegrp'),
                           e2_after_rcc=('rcc', 'rcc_e2')).items():
        res['cmp'][nm] = paired2(yy, Vc[o], Vc[n], cl)
        res['cmp'][nm]['reps_ge0'] = round(float(np.mean([wba(yy[Vc['rep'] == r], Vc[n][Vc['rep'] == r]) - wba(yy[Vc['rep'] == r], Vc[o][Vc['rep'] == r]) >= 0
                                                          for r in range(REPS)])), 2)
        log(nm, res['cmp'][nm])
    if 'all' in Vc:
        res['cmp']['gauss'] = paired2(yy, Vc['g_base'], Vc['g_cand'], cl); res['cmp']['all'] = paired2(yy, Vc['g_base'], Vc['all'], cl)
        log('gauss', res['cmp']['gauss']); log('all', res['cmp']['all'])
    # 판정(design 4장)
    mx = max(SINGLE['rcc'], SINGLE['e2'], SINGLE['gauss'], res['cmp']['rcc']['delta'], res['cmp']['e2']['delta'])
    if 'all' in Vc:
        mx = max(mx, res['cmp']['gauss']['delta']); a = res['cmp']['all']; Tt = mx + a['two_sd']
        verdict = 'PASS' if (a['delta'] >= Tt and a['ci95'][0] > 0) else 'FAIL'
        res['judge'] = dict(max_single=round(mx, 4), T=round(Tt, 4), delta_all=a['delta'], ci95=a['ci95'], verdict=verdict)
    else:
        d2 = res['cmp']['rcc_e2']; Tt = mx + d2['two_sd']
        verdict = 'FAIL_BOUND' if d2['delta'] + GAUSS_UP < Tt else 'NEED_GAUSS'
        res['judge'] = dict(max_single=round(mx, 4), T=round(Tt, 4), delta2=d2['delta'], bound=round(d2['delta'] + GAUSS_UP, 4), ci95=d2['ci95'], verdict=verdict)
    (out / 'proxy_all.json').write_text(json.dumps(res, indent=1, default=float))
    log('== H25 PROXY', verdict, json.dumps(res['judge']))


if __name__ == '__main__':
    a = sys.argv[1:]; g = a[a.index('--gauss') + 1] if '--gauss' in a else None
    main(a[0], g)
