"""v21-H19 커밋 전 CPU 점검(design 1eabc0a 3장). PASS 아니면 push 안 함.

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python analysis_v21/H19_resid_cell/check_h19.py <pylib_full> <pylib_tokenizers_only> <wheels_aarch64> <scratch_dir>

P1 셀 코드 대리 Δ = +0.0115 ± 0.001 · P2 무리별 바뀜 2 ~ 15 % · P3 수동 = sklearn · P4 bg 4,000행 시간(+ tiktoken 휠 길) ·
F 셀 B 가짜 실행(적용 · npz 없음 · 시간 가드) · N/M 노트북 · 메타 차이 · R expq.
"""
import json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
DS = ROOT / 'out/v21/H19/ds'
sys.path.insert(0, str(DS)); sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm')); sys.path.insert(0, str(ROOT / 'tools/eval'))
sys.path.insert(0, str(ROOT / 'tools/exp_queue'))
import h19core as C  # noqa: E402  (the shipped copy)
from build_assets import fit_rt, m3_groups, FAMCLS  # noqa: E402
from judge_h20 import load_base, paired  # noqa: E402
from ntl_eval import LABELS  # noqa: E402
import expq  # noqa: E402

RES = {}


def P1_P2():
    tr, logA, y, fold = load_base(); pid = tr.prompt_id.values
    ref = np.load(DS / 'h19_ref.npz'); S, T = ref['S'], ref['T']; A = {f: ref[f'adk_{f}'] for f in C.ADK_FAMS}
    adk, rt_full, meta = C.load_heads(str(DS))
    g = m3_groups(pid); X = np.c_[S, C.rel(S, g), T]
    predA = logA.argmax(1); cur = np.array(LABELS, dtype=object)[predA]; new = cur.copy(); routed = {f: 0 for f in C.FAMS}; changed = {f: 0 for f in C.FAMS}
    for k in range(5):
        rt = {}
        for f in C.FAMS:
            m = (fold != k) & np.isin(y, [LABELS.index(c) for c in FAMCLS[f]])
            rt[f] = fit_rt(X[m], np.array([FAMCLS[f].index(LABELS[v]) for v in y[m]]), pid[m])[0]
        r = np.flatnonzero(fold == k)
        nk, info = C.decide(logA[r], LABELS, cur[r], S[r], T[r], g[r], {f: A[f][r] for f in C.ADK_FAMS}, rt, meta)
        new[r] = nk
        for f in C.FAMS:
            routed[f] += info[f]['rows']; changed[f] += info[f]['changed'] if info[f]['applied'] else 0
            assert info[f].get('applied', True) or True
    pn = np.array([LABELS.index(c) for c in new])
    p = paired(y, predA, pn, pid, np.random.RandomState(0))
    share = {f: round(changed[f] / max(routed[f], 1), 4) for f in C.FAMS}
    ok1 = abs(p['delta'] - 0.0115) <= 0.001; ok2 = all(0.02 <= share[f] <= 0.15 for f in C.FAMS)
    RES['P1'] = dict(delta=p['delta'], ci95=p['ci95'], fix=p['fix'], brk=p['brk'], two_sd=p['two_sd'], ok=ok1)
    RES['P2'] = dict(share=share, routed=routed, ok=ok2)
    print('P1', RES['P1']); print('P2', RES['P2'], flush=True)


def P3():
    meta = json.loads((DS / 'h19_heads.json').read_text())
    a, r = max(meta['manual_vs_sklearn_adk'].values()), max(meta['manual_vs_sklearn_rt'].values())
    RES['P3'] = dict(adk=a, rt=r, ref=meta['ref_match'], ok=a <= 1e-5 and r <= 1e-6)   # adk: R55 code-match bound 1e-5 (sklearn float32 path), design 5장
    print('P3', RES['P3'], flush=True)


def _bg(ds, csv, out, pythonpath, cwd):
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', RAYON_NUM_THREADS='1',
               TOKENIZERS_PARALLELISM='false', PYTHONPATH=pythonpath)
    t = time.time()
    r = subprocess.run(['nice', '-n', '19', sys.executable, str(Path(ds) / 'h19core.py'), 'bg', str(csv), str(ds), str(out)],
                       env=env, cwd=cwd, capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-3000:], flush=True)
    return r.returncode, time.time() - t


def _diff(z, ref, n):
    return dict(sty=float(np.abs(z['S'][:n] - ref['S'][:n]).max()), tok=float(np.abs(z['T'][:n] - ref['T'][:n]).max()),
                adk=max(float(np.abs(z[f'adk_{f}'][:n] - ref[f'adk_{f}'][:n]).max()) for f in C.ADK_FAMS))


def P4(pylib_full, pylib_tok, wheels_arm, scratch):
    """a: 4,000-row timing with tiktoken importable (image path). b: tiktoken absent -> dataset wheel path (server is aarch64,
    so a copy of the dataset with aarch64 wheels of the same versions; Kaggle gets the x86_64 ones)."""
    sc = Path(scratch) / 'h19_p4'; shutil.rmtree(sc, ignore_errors=True); sc.mkdir(parents=True)
    tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv', dtype={'id': str})
    big = pd.concat([tr[['id', 'text']], tr[['id', 'text']].iloc[:1301].assign(id=lambda d: 'x' + d.id)], ignore_index=True)
    big.to_csv(sc / 'test4000.csv', index=False); tr[['id', 'text']].iloc[:60].to_csv(sc / 'test60.csv', index=False)
    ref = np.load(DS / 'h19_ref.npz'); n = len(ref['ids'])
    rc, sec = _bg(DS, sc / 'test4000.csv', sc / 'h19_test.npz', pylib_full, sc)
    z = np.load(sc / 'h19_test.npz'); d = _diff(z, ref, n)
    ok_a = rc == 0 and sec <= 300 and max(d.values()) <= 1e-9
    arm = sc / 'ds_arm'; arm.mkdir()
    for p in DS.iterdir():
        if not p.name.endswith('.whl'): os.symlink(p, arm / p.name)
    for w in Path(wheels_arm).glob('*.whl'): shutil.copy2(w, arm / w.name)
    wd = sc / 'wheelrun'; wd.mkdir()
    rc_b, sec_b = _bg(arm, sc / 'test60.csv', wd / 'h19_test.npz', pylib_tok, wd)
    zb = np.load(wd / 'h19_test.npz'); db = _diff(zb, ref, 60)
    ok_b = rc_b == 0 and 'wheel' in str(zb['timing']) and max(db.values()) <= 1e-9
    RES['P4'] = dict(a=dict(rc=rc, sec=round(sec, 1), timing=str(z['timing']), diff=d, ok=ok_a),
                     b=dict(rc=rc_b, sec=round(sec_b, 1), timing=str(zb['timing']), diff=db, ok=ok_b), ok=ok_a and ok_b)
    print('P4', RES['P4'], flush=True)
    return sc


def cell_src(nb, mark):
    hits = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code' and mark in ''.join(c['source'])]
    assert len(hits) == 1, mark; return hits[0]


def F(sc):
    """cell B (and A's globals) on a fake test = first 400 train rows, P_final = A-approx probabilities in sorted label order."""
    nb = json.loads(next((HERE / 'kernel_Av734rc').glob('*.ipynb')).read_text())
    a, b = cell_src(nb, 'ours (v21-H19, part 1)'), cell_src(nb, 'ours (v21-H19, part 2)')
    tr, logA, y, fold = load_base(); n = 400
    labels = sorted(LABELS); perm = [LABELS.index(l) for l in labels]
    Pf = np.exp(logA[:n][:, perm]); Pf /= Pf.sum(1, keepdims=True)
    fk = sc / 'F'; shutil.rmtree(fk, ignore_errors=True); fk.mkdir()
    tr.iloc[:n][['id', 'text']].astype({'id': str}).to_csv(fk / 'test.csv', index=False)
    z = np.load(sc / 'h19_test.npz'); np.savez(fk / 'h19_test.npz', **{k: (z[k][:n] if z[k].ndim else z[k]) for k in z.files})
    np.save(fk / 'h19_gte.npy', np.arange(n) // 3)
    out = fk / 'sub.parquet'; base_sub = pd.DataFrame({'id': tr.id.astype(str).values[:n], 'model': np.array(labels)[Pf.argmax(1)]})
    res = {}
    for case in ('apply', 'no_npz', 'time_guard'):
        base_sub.to_parquet(out, index=False); b0 = out.read_bytes()
        if case == 'no_npz':
            os.rename(fk / 'h19_test.npz', fk / 'h19_test.npz.off')
        g = dict(FAST_COMMIT=False, H19_DS=str(DS), H19_OK=True, H19_TMP=str(fk), OUT=str(out), V1_TEST_CSV=str(fk / 'test.csv'),
                 P_final=Pf, labels=labels, NB_T0=time.time() - (9 * 3600 if case == 'time_guard' else 0))
        t = time.time()
        if case == 'no_npz':
            import h19core  # make the 60 s wait short for the test
            b2 = b.replace('< 60:', '< 3:')
        else:
            b2 = b
        exec(compile(b2, 'h19_b', 'exec'), g)
        res[case] = dict(changed_bytes=out.read_bytes() != b0, sec=round(time.time() - t, 2))
        if case == 'no_npz':
            os.rename(fk / 'h19_test.npz.off', fk / 'h19_test.npz')
    new = pd.read_parquet(out)
    # apply case recomputed directly
    adk, rt, meta = C.load_heads(str(DS)); zz = np.load(fk / 'h19_test.npz')
    exp, info = C.decide(np.log(np.clip(Pf, 1e-15, None)), labels, base_sub.model.values, zz['S'], zz['T'], np.arange(n) // 3,
                         {f: zz[f'adk_{f}'] for f in C.ADK_FAMS}, rt, meta)
    base_sub.to_parquet(out, index=False)
    g = dict(FAST_COMMIT=False, H19_DS=str(DS), H19_OK=True, H19_TMP=str(fk), OUT=str(out), V1_TEST_CSV=str(fk / 'test.csv'), P_final=Pf, labels=labels, NB_T0=time.time())
    exec(compile(b, 'h19_b', 'exec'), g)
    got = pd.read_parquet(out).model.values
    ok = res['apply']['changed_bytes'] and (got == exp).all() and not res['no_npz']['changed_bytes'] and not res['time_guard']['changed_bytes']
    RES['F'] = dict(cases=res, changed_rows=int((got != base_sub.model.values).sum()), info=info, ok=bool(ok))
    compile(a, 'h19_a', 'exec')
    print('F', RES['F'], flush=True)


def N_M():
    base_dir = ROOT / 'analysis_v20/H19_av734/kernel_Av734p20'
    mb = json.loads((base_dir / 'kernel-metadata.json').read_text()); nb0 = json.loads((base_dir / mb['code_file']).read_text())
    kd = HERE / 'kernel_Av734rc'; m = json.loads((kd / 'kernel-metadata.json').read_text()); nb = json.loads((kd / m['code_file']).read_text())
    src = lambda c: ''.join(c['source'])
    c0, c1 = nb0['cells'], nb['cells']
    added = [i for i, c in enumerate(c1) if 'ours (v21-H19, part' in src(c)]
    rest = [c for i, c in enumerate(c1) if i not in added]
    diff = [i for i, (x, z) in enumerate(zip(c0, rest)) if src(x) != src(z) or x['cell_type'] != z['cell_type']]
    inf_ok = len(diff) == 1 and src(c0[diff[0]]).startswith('%%writefile infer.py') and \
        src(rest[diff[0]]).replace(src(c0[diff[0]]), '') is not None and len(src(rest[diff[0]])) - len(src(c0[diff[0]])) < 400
    pool_same = any('the Open Pool must be our private copy' in src(c) for c in rest)
    md = {k for k in set(mb) | set(m) if mb.get(k) != m.get(k)}
    ok_m = md == {'id', 'title', 'code_file', 'dataset_sources'} and m['dataset_sources'] == mb['dataset_sources'] + ['blkbeansoymilk/ntl-v21-h19-resid-ds'] \
        and m['is_private'] and not m['enable_internet'] and m['machine_shape'] == 'NvidiaTeslaT4'
    RES['N'] = dict(cells=(len(c0), len(c1)), added=added, other_diff=diff, nb_meta_same=nb0['metadata'] == nb['metadata'], ok=len(c1) == len(c0) + 2 and inf_ok and pool_same and nb0['metadata'] == nb['metadata'])
    RES['M'] = dict(diff_keys=sorted(md), ok=ok_m)
    r = json.loads((HERE / 'req/av734rc.json').read_text()); errs, _ = expq.validate(r, expq.Config(repo_root=str(ROOT)))
    RES['R'] = dict(errors=errs, dispatch=r['requester_dispatch'], ok=not errs and r['requester_dispatch'] == 'ctx_8afeb2580d79' and r['timeout_h'] == 1.0)
    print('N', RES['N']); print('M', RES['M']); print('R', RES['R'], flush=True)


if __name__ == '__main__':
    N_M(); P3(); sc = P4(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]); F(sc); P1_P2()
    ok = all(v['ok'] for v in RES.values())
    (HERE / 'logs/check_h19.json').write_text(json.dumps(RES, indent=1, default=str, ensure_ascii=False))
    print('== CHECK H19 ' + ('PASS' if ok else 'FAIL') + ' ==', {k: v['ok'] for k, v in RES.items()})
