"""v21-H71 대리(design ebb1177 2장, 결과 전 고정): A twin(같은 prompt 중심화 0.35) 끄기 — Bn 바탕(R78), F1 · Q04 · D13 판정 틀 + K2 · FULL 참고.

    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 nice -n 10 .venv/bin/python analysis_v21/H71_notwin/proxy_h71.py OUTDIR [--frames F1,Q04] [--reps N]

쌓기(A 눈금 = 합 / 항 16): S0 = Bn + T + G,  T = 0.35 Σ w_r centre_G(L_r) / 16 (q14v5 3 · q8v5 2 · ll8v5 1 · L_A 3.5),  G = (0.70 G14 + 0.44 G8) / 16.
판: base(S0) · N2 = Bn + G(twin 0, 항 16) · N1 = (Bn + G) × 16/11(twin 0, 항 11) · Nh = Bn + T/2 + G.  결정 = Av734tp 셀 24 decide_scores 원문(Sinkhorn 0.30 · ρ 0.35).
"""
import ast, json, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in (ROOT / 'analysis_v21/H60_grpframe', ROOT / 'analysis_v21/H25_all', ROOT / 'analysis_v21/H54_cqerr', ROOT / 'analysis_v21/H11_s10pre/src', ROOT / 'tools/eval'):
    sys.path.insert(0, str(p))
import grpframe as GF  # noqa: E402
import gauss as ga  # noqa: E402  (Av734tp 셀 13 그대로)
import proxy_all as PA  # noqa: E402
import cq_base as CQ  # noqa: E402
from ntl_eval import LABELS, wba  # noqa: E402

NB = ROOT / 'analysis_v21/H15_av734tp/kernel_Av734tp/ntl-v21-h11-av734tp.ipynb'
CFG = dict(red='wpca', d=128, se_shrink='lw', sp_shrink='lw', lam_floor=1e-4, n_exact=5, inj=True, iters=5, repel=True, sp_scale=1.0)  # 셀 24 _gcfg
TWIN, NT, NT_OFF = 0.35, 16, 11
W_TW = dict(q14v5=3.0, q8v5=2.0, ll8v5=1.0, LA=2.5 + 1.0)
W_G = dict(q14v5=0.70, q8v5=0.44)
ORDER = ['F1', 'Q04', 'D13', 'K2', 'FULL']
REPS = dict(F1=5, Q04=5, D13=5, K2=10, FULL=1)
JUDGE = ('F1', 'Q04', 'D13')
T0 = time.time()


def log(*a):
    print(f'[{time.time() - T0:7.1f}s]', *a, flush=True)


def lsm(x):
    x = x - x.max(1, keepdims=True); return x - np.log(np.exp(x).sum(1, keepdims=True))


def load_funcs(y):
    """Av734tp 셀 24(infer.py)에서 blend · decide_scores 정의만 떼어 실행."""
    nb = json.loads(NB.read_text(encoding='utf-8')); src = ''.join(nb['cells'][24]['source']).split('\n', 1)[1]
    body = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in ('blend', 'decide_scores')]
    assert len(body) == 2
    ns = dict(np=np, a=SimpleNamespace(sk_div=1, sinkhorn=0.30, sinkhorn_target_mix=0.35, comp_w=0.0), COMP_P=None, y=y)
    exec(compile(ast.Module(body=body, type_ignores=[]), 'infer.py', 'exec'), ns)
    return ns['blend'], ns['decide_scores']


def centre(L, G, grp):
    """되찾은 묶음(크기 ≥ 2) 안 평균 빼고 log_softmax, 단독 행 0 (A infer.py 491줄 rows = 크기 ≥ 2)."""
    m = np.zeros((G.max() + 1, L.shape[1])); np.add.at(m, G, L); m /= np.bincount(G)[:, None]
    return np.where(grp[:, None], lsm(L - m[G]), 0.0)


def main(out, frames, reps_override=None):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    ctx = GF.load_ctx(with_pool='D13' in frames); y, pid, fold = ctx['y'], ctx['pid'], ctx['fold']
    c = CQ.load(); assert (c['y'] == y).all() and (c['fold'] == fold).all()
    BASES = dict(Bn=c['Bn'], Cq=c['Cq'])
    LA = PA.load_base()[1]
    Lr = {}
    for n in ('q14v5', 'q8v5', 'll8v5'):
        d = np.load(ROOT / f'out/v20/H7/kaushik_ref/judge_{n}/{n}_oof_B0.npz', allow_pickle=True)
        assert [str(x) for x in d['labels']] == LABELS and (d['ids'].astype(str) == ctx['tr'].id.astype(str).values).all()
        Lr[n] = lsm(d['logits'].astype(np.float64))
    Lr['LA'] = LA
    log('Bn wBA', round(wba(y, BASES['Bn'].argmax(1)), 4), 'Cq wBA', round(wba(y, BASES['Cq'].argmax(1)), 4))
    prm = {}
    for k in range(5):
        I = np.flatnonzero(fold != k)
        for n in W_G:
            p = ga.fit(Lr[n][I], y[I], pid[I], CFG); p['T1'] = p['Tg'] = 3.0; prm[(n, k)] = p
    log('gauss fit done')
    blend, decide_scores = load_funcs(y)
    # selftest: blend 원문 항 수 — twin 1e-9는 항 16 유지, 0은 11
    rs0 = np.random.RandomState(0); fake = {f'p{i}': lsm(rs0.randn(4, 18)) for i in range(9)}
    fake.update({f'g{i}': np.where(np.array([1, 1, 0, 0], bool)[:, None], lsm(rs0.randn(4, 18)), 0.0) for i in range(2)})
    tw = {f't{i}': np.where(np.array([1, 1, 0, 0], bool)[:, None], lsm(rs0.randn(4, 18)), 0.0) for i in range(5)}
    Pb = blend({**fake, **{k: v * 0.35 for k, v in tw.items()}}); P2 = blend({**fake, **{k: v * 1e-9 for k, v in tw.items()}}); P1 = blend({**fake, **{k: v * 0.0 for k, v in tw.items()}})
    tot = sum(fake.values())
    st = dict(N2_eq_sum_over_16=bool(np.allclose(P2, np.exp(lsm(tot / 16)), atol=1e-6)), N1_eq_sum_over_11=bool(np.allclose(P1, np.exp(lsm(tot / 11)), atol=1e-9)),
              base_differs=bool(not np.allclose(Pb, P2)))
    log('blend selftest', json.dumps(st)); assert all(st.values())

    def gauss_terms(src, G):
        sz = np.bincount(G); res = np.zeros((len(src), 18))
        for g in np.flatnonzero((sz >= 2) & (sz <= 18)):
            rr = np.flatnonzero(G == g); kk = np.bincount(fold[src[rr]]).argmax()
            for n, w in W_G.items():
                p = prm[(n, kk)]; res[rr] += w * ga.group_logpost(ga.transform(Lr[n][src[rr]], p), p, cfg={})
        return res / NT

    R = dict(design='ebb1177', selftest=st, frames={})
    VARS = ('base', 'N2', 'N1', 'Nh')
    for fname in frames:
        reps = reps_override or REPS[fname]
        A = {f'{b}_{v}{s}': [] for b in BASES for v in VARS for s in ('', '_am')}; A.update(y=[], cl=[])
        stat = dict(rows=0, scored=0, grouped_rows=0, scored_grouped=0, groups2=0, dup_groups=0)
        for r in range(reps):
            fr = GF.make_frame(fname, r, ctx); src, sc, G = fr['src'], fr['scored'], fr['G']
            sz = np.bincount(G); grp = sz[G] >= 2; yy = y[src]
            stat['rows'] += len(src); stat['scored'] += int(sc.sum()); stat['grouped_rows'] += int(grp.sum()); stat['scored_grouped'] += int((grp & sc).sum())
            stat['groups2'] += int((sz >= 2).sum()); stat['dup_groups'] += int(sum(len(np.unique(yy[G == g])) < sz[g] for g in np.flatnonzero(sz >= 2)))
            T = TWIN * sum(w * centre(Lr[n][src], G, grp) for n, w in W_TW.items()) / NT
            Gt = gauss_terms(src, G)
            for bname, Bx in BASES.items():
                S = dict(base=Bx[src] + T + Gt, N2=Bx[src] + Gt, N1=(Bx[src] + Gt) * NT / NT_OFF, Nh=Bx[src] + T / 2 + Gt)
                for v, Sv in S.items():
                    A[f'{bname}_{v}'].append(decide_scores(np.exp(lsm(Sv))).argmax(1)[sc]); A[f'{bname}_{v}_am'].append(Sv.argmax(1)[sc])
            A['y'].append(yy[sc]); A['cl'].append(pid[src][sc])
            log(fname, 'rep', r, 'rows', len(src), 'scored', int(sc.sum()), 'grouped', int(grp.sum()), 'groups>=2', int((sz >= 2).sum()))
        V = {k: np.concatenate(v) for k, v in A.items()}
        fres = dict(reps=reps, **stat, cmp={})
        for bname in BASES:
            fres[f'ba_{bname}_base'] = round(wba(V['y'], V[f'{bname}_base']), 4)
            for v in VARS[1:]:
                cm = PA.paired2(V['y'], V[f'{bname}_base'], V[f'{bname}_{v}'], V['cl']); cm['changed'] = int((V[f'{bname}_base'] != V[f'{bname}_{v}']).sum())
                cm['changed_argmax_only'] = int((V[f'{bname}_base_am'] != V[f'{bname}_{v}_am']).sum())
                fres['cmp'][f'{bname}_{v}'] = cm
        R['frames'][fname] = fres
        log('==', fname, json.dumps({k: (v['delta'], v['ci95'], v['two_sd'], v['fix'], v['brk'], v['changed']) for k, v in fres['cmp'].items()}),
            'dup', stat['dup_groups'], '/', stat['groups2'])
        (out / 'proxy_h71.json').write_text(json.dumps(R, indent=1, default=float))
    F = R['frames']
    if all(f in F for f in JUDGE):
        n2 = {f: F[f]['cmp']['Bn_N2'] for f in JUDGE}
        r75 = {f: n2[f]['changed'] for f in JUDGE}; r75_pass = max(r75.values()) >= 20
        nonneg = sum(n2[f]['delta'] >= 0 for f in JUDGE); gate = bool(nonneg >= 2 and r75_pass)
        R['judge'] = dict(r75_changed_N2=r75, r75_pass=bool(r75_pass), N2_delta={f: n2[f]['delta'] for f in JUDGE}, N2_nonneg_frames=int(nonneg), card_gate=gate,
                          R79_F1_Q04_both_pos=bool(n2['F1']['delta'] > 0 and n2['Q04']['delta'] > 0),
                          N1_delta={f: F[f]['cmp']['Bn_N1']['delta'] for f in JUDGE}, N1_changed={f: F[f]['cmp']['Bn_N1']['changed'] for f in JUDGE})
        log('판정 입력:', json.dumps(R['judge'], ensure_ascii=False))
    R['seconds'] = round(time.time() - T0, 1)
    (out / 'proxy_h71.json').write_text(json.dumps(R, indent=1, default=float))
    log('== H71 PROXY DONE')


if __name__ == '__main__':
    args = sys.argv[1:]; frames = ORDER; reps = None
    if '--frames' in args: frames = args[args.index('--frames') + 1].split(',')
    if '--reps' in args: reps = int(args[args.index('--reps') + 1])
    main(args[0], frames, reps)
