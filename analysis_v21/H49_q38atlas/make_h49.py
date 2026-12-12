"""v21-H49 build (design f922541 2 · 5장): ATLAS 8B late cell (siddhantrajhans atl8_stage1 on Qwen3-8B-Base fp16, original
atlas_member2.py) on the GPT top-2 / Claude top-3 rows, least confident first, before V1.
  A  kernel_Av734q38at = H37 Av734q38 (+ q38r cell) + ATLAS cell after the q38r cell; q38r-ds -> h49 ds (49 inputs)
  B  kernel_Av734tpat  = H15 Av734tp + ATLAS cell after the OUT check cell 28;         trpre-ds -> h49 ds (49 inputs)
Checks (all PASS before push): base sha, changed cells, metadata.kaggle 5-key block, pool v20 assert cell untouched, cells compile,
fake test (4,000) + fake FINAL_LOGITS + fake atlas_member2 (same CLI, same npy files) through 8 paths, fusion maths = sklearn.

    .venv/bin/python -I -W ignore analysis_v21/H49_q38atlas/make_h49.py | tee analysis_v21/H49_q38atlas/logs/make_h49.log
"""
import hashlib, io, contextlib, json, os, sys, tempfile, textwrap, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]; HERE = ROOT / 'analysis_v21/H49_q38atlas'
DS = 'ntl-v21-h49-atlas-ds'; DSDIR = ROOT / 'out/v21/H49/ds'
FUS = json.loads((HERE / 'atl8_fusion_h49.json').read_text())
PUBLIC_LABELS = ['claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5', 'gemini-3.1-pro-preview', 'gemini-3.6-flash',
                 'gemini-3.7-flash', 'gemini-3.8-flash', 'glm-5.3', 'glm-5.3-flash', 'gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra',
                 'kimi-k3', 'qwen3.8-max']   # siddhantrajhans run_cell.py LABELS = source order of atl8_stage1
KAGGLE_META = {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": False, "language": "python", "sourceType": "notebook", "isGpuEnabled": True}
ATL_V1_START_H, ATL_S_PASS, ATL_LOAD_S = 6.975, 0.20, 300.0      # design 3장 · ledger_h49 마감 규칙
PLANS = {
    'A': dict(base_dir=ROOT / 'analysis_v21/H37_q38r/kernel_Av734q38', nb='ntl-v21-h37-av734q38.ipynb',
              sha='ceb96ea80f8dfe8202793522cfe3fc66cb5417ad51e88b936cd11f73428bbe8b', old_ds='ntl-v21-h37-q38r-ds', at=30,
              slug='ntl-v21-h49-av734q38at', dir='kernel_Av734q38at', req='av734q38at', prev_check='    # ours v21-H15: print-only.'),
    'B': dict(base_dir=ROOT / 'analysis_v21/H15_av734tp/kernel_Av734tp', nb='ntl-v21-h11-av734tp.ipynb',
              sha='1a7a4139b77e1410403968881096fcc057431ac95196bfa086b3c2f514a4a9c3', old_ds='ntl-v21-h11-trpre-ds', at=29,
              slug='ntl-v21-h49-av734tpat', dir='kernel_Av734tpat', req='av734tpat', prev_check='    # ours v21-H15: print-only.'),
}
ok = True


def check(name, cond, info=''):
    global ok; ok &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name + (f'  [{info}]' if info else ''), flush=True)


CELL = '''if not FAST_COMMIT:
    # ---- ours v21-H49: ATLAS 8B (siddhantrajhans atl8_stage1 + Qwen3-8B-Base fp16, original atlas_member2.py, Apache-2.0) on the
    # rows whose top-2 holds a GPT label / top-3 a Claude label, least confident first, GPT and Claude chunks alternating, before V1
    # (design f922541). A failed 16-row reference check, any failure or lack of time leaves FINAL_LOGITS and OUT exactly as they were.
    import glob as _ag, json as _aj, subprocess as _as, sys as _asys, time as _at
    ATL_PLAN, ATL_V1_START_H, ATL_S_PASS, ATL_LOAD_S, ATL_CHUNK = __PLAN__, __DL__, __SPASS__, __LOAD__, 64
    _a_t0 = _at.time()
    try:
        _afj = sorted(_ag.glob('/kaggle/input/**/atl8_fusion_h49.json', recursive=True))[0]
        _adir = os.path.dirname(_afj); _aJ = _aj.load(open(_afj)); _aref = np.load(os.path.join(_adir, 'atl_ref16_t4.npz'))
        _az = np.load(FINAL_LOGITS, allow_pickle=False)
        _aids, _alab, _aL = _az['ids'].astype(str), _az['labels'].astype(str).tolist(), _az['logits'].astype(np.float64)
        assert _aL.shape == (len(_aids), 18) and np.isfinite(_aL).all() and sorted(_alab) == _aJ['labels18']
        _aplan = 'plan_A' if (ATL_PLAN == 'A' and globals().get('_qsub') is not None) else 'plan_B'   # q38r used -> A table
        _aW = dict(_aJ[_aplan]['w']); _actab = np.array(_aJ[_aplan]['c_proxy'], dtype=np.float64)
        _arank = np.argsort(-_aL, 1); _asrt = np.sort(_aL, 1); _amg = _asrt[:, -1] - _asrt[:, -2]
        _afam = {}
        for _f in ('gpt', 'claude'):
            _fj = _aJ['families'][_f]; _cols = [_alab.index(_l) for _l in _fj['labels']]
            _r = np.flatnonzero(np.isin(_arank[:, :_fj['topk']], _cols).any(1))
            _afam[_f] = dict(rows=_r[np.argsort(_amg[_r], kind='stable')], cols=_cols, src=_fj['sources'], fj=_fj)
        _ang, _anc = len(_afam['gpt']['rows']), len(_afam['claude']['rows']); _atot = 5 * (_ang + _anc)
        _ael = (_at.time() - NB_T0) / 3600; _adead = ATL_V1_START_H - 120 / 3600
        _aneed = 1.1 * (ATL_LOAD_S + (160 + 2 * ATL_CHUNK * 5) * ATL_S_PASS) / 3600
        print(f'ATLAS plan ({_aplan}): GPT {_ang} + Claude {_anc} rows ({_atot} passes), elapsed {_ael:.3f} h, minimum {_aneed:.3f} h, '
              f'V1 must start by {ATL_V1_START_H} h, weights {_aW}', flush=True)
        if _ael + _aneed > _adead:
            raise RuntimeError(f'not enough time ({_ael:.3f} + {_aneed:.3f} > {_adead:.3f} h)')
        _awd = '/kaggle/temp/atl49'; os.makedirs(_awd, exist_ok=True)
        for _p in _ag.glob(_awd + '/*'):
            os.remove(_p)
        _atr = pd.read_csv(os.path.join(DATA, 'train.csv'), dtype={'id': str}).set_index('id')
        _ate = pd.read_csv(os.path.join(DATA, 'test.csv'), dtype={'id': str}).set_index('id')
        _auni = np.unique(np.concatenate([_afam['gpt']['rows'], _afam['claude']['rows']]))
        _apos = np.full(len(_aids), -1); _apos[_auni] = 16 + np.arange(len(_auni))
        _acsv = _awd + '/rows.csv'
        pd.concat([_atr.loc[_aref['ids'].astype(str), ['text']], _ate.loc[_aids[_auni], ['text']]]).to_csv(_acsv, index=False)
        _ajobs = [('ref_gpt', np.arange(16), 'gpt', None), ('ref_claude', np.arange(16), 'claude', None)]
        _anch = {f: -(-len(_afam[f]['rows']) // ATL_CHUNK) for f in _afam}
        for _i in range(max(_anch.values())):
            for _f in ('gpt', 'claude'):
                if _i < _anch[_f]:
                    _rr = _afam[_f]['rows'][_i * ATL_CHUNK:(_i + 1) * ATL_CHUNK]
                    _ajobs.append((f'{_f}_{_i:03d}', _apos[_rr], _f, _rr))
        _aargs = []
        for _nm, _pp, _f, _rr in _ajobs:
            np.save(f'{_awd}/rows_{_nm}.npy', np.asarray(_pp, dtype=np.int64))
            _aargs += ['--job', f"{_awd}/rows_{_nm}.npy:{','.join(map(str, _afam[_f]['src']))}:{_awd}/out_{_nm}.npy"]
        _aend = NB_T0 + _adead * 3600
        _abud = _aend - _at.time() - 1.5 * ATL_CHUNK * 5 * ATL_S_PASS
        _acmd = [_asys.executable, '-u', os.path.join(_adir, 'atlas_member2.py'), _acsv, B8, os.path.join(_adir, 'atl8_stage1.safetensors'),
                 '--budget', f'{_abud:.0f}', '--emb_cpu', '--bs', '8', '--lchunk', '16', '--chunk', str(ATL_CHUNK), '--dtype', 'fp16'] + _aargs
        _alog = '/kaggle/working/atlas_h49.log'
        try:
            with open(_alog, 'w') as _afh:
                _arc = _as.run(_acmd, stdout=_afh, stderr=_as.STDOUT, timeout=max(60.0, _aend - _at.time()), env=dict(os.environ, TOKENIZERS_PARALLELISM='false')).returncode
        except _as.TimeoutExpired:
            _arc = 'timeout'
        _atail = [l.rstrip() for l in open(_alog, errors='replace') if any(k in l for k in ('load took', 'rows |', 'budget', 'peak', 'DONE', 'Error', 'error'))]
        print('ATLAS member exit', _arc, '|', ' || '.join(_atail[:2] + _atail[-3:])[:900], flush=True)
        def _aload(_nm, _n):
            try:
                _v = np.load(f'{_awd}/out_{_nm}.npy').astype(np.float64); assert _v.shape == (_n, 5); return _v
            except Exception:
                return np.full((_n, 5), np.nan)
        _agate = {}
        for _f in ('gpt', 'claude'):
            _v, _r0 = _aload(f'ref_{_f}', 16), _aref[_f].astype(np.float64)
            _agate[_f] = float(np.abs((_v - _v.mean(1, keepdims=True)) - (_r0 - _r0.mean(1, keepdims=True))).max()) if np.isfinite(_v).all() else float('nan')
        print('ATLAS reference check (row-centred max |d|, pass < 0.01):', _agate, flush=True)
        assert all(np.isfinite(_d) and _d < 0.01 for _d in _agate.values()), 'reference check failed'
        _aX = {f: np.full((len(_aids), 5), np.nan) for f in _afam}
        for _nm, _pp, _f, _rr in _ajobs[2:]:
            _aX[_f][_rr] = _aload(_nm, len(_rr))
        def _aadd(_fj, _X):
            _Xc = _X - _X.mean(1, keepdims=True); _Z = (_Xc - np.array(_fj['scaler_mean'])) / np.array(_fj['scaler_scale'])
            _g = _Z @ np.array(_fj['coef']).T + np.array(_fj['intercept']); _g = _g - _g.max(1, keepdims=True)
            _lp = np.log(np.clip(np.exp(_g) / np.exp(_g).sum(1, keepdims=True), 1e-9, 1)); return _lp - _lp.mean(1, keepdims=True)
        _aok = {f: np.isfinite(_aX[f]).all(1) for f in _afam}
        _aadds = {f: (_aok[f], _aadd(_afam[f]['fj'], _aX[f][_aok[f]])) for f in _afam}
        _ascored = np.flatnonzero(_aok['gpt'] | _aok['claude'])
        assert len(_ascored) > 0, 'no rows scored'
        _acov = (5 * int(_aok['gpt'].sum() + _aok['claude'].sum())) / _atot
        _ac_px = float(np.interp(_acov, _actab[:, 0], _actab[:, 1])); _acmax = max(1.5 * _ac_px, _ac_px + 0.05)
        _aold = _aL.argmax(1)
        def _amix(_s):
            _n = _aL.copy()
            for _f in ('gpt', 'claude'):                                   # GPT first, then Claude (proxy order)
                _m, _ad = _aadds[_f]; _n[np.ix_(np.flatnonzero(_m), _afam[_f]['cols'])] += _s * _aW[_f] * _ad
            return _n
        _as_ = 1.0; _aN = _amix(_as_); _ac = float((_aN[_ascored].argmax(1) != _aold[_ascored]).mean())
        if _ac > _acmax:                                                   # R54: one temperature step only
            print(f'ATLAS R54 guard: changed share {_ac:.3f} > {_acmax:.3f} (c_proxy {_ac_px:.3f} at cover {_acov:.3f}), weights halved', flush=True)
            _as_ = 0.5; _aN = _amix(_as_); _ac = float((_aN[_ascored].argmax(1) != _aold[_ascored]).mean())
        assert np.isfinite(_aN).all()
        np.savez(FINAL_LOGITS, ids=_az['ids'], labels=_az['labels'], logits=_aN)
        _asub = pd.DataFrame({'id': _aids, 'model': [_alab[i] for i in _aN.argmax(1)]})
        assert _asub.id.is_unique and len(_asub) == len(_ate)
        _asub.to_parquet(OUT, index=False)
        print(f'ATLAS used: GPT {int(_aok["gpt"].sum())}/{_ang}, Claude {int(_aok["claude"].sum())}/{_anc} rows scored (cover {_acov:.3f}), '
              f'weights x{_as_} {_aW}, changed {int((_aN.argmax(1) != _aold).sum())} (share of scored {_ac:.3f}, cap {_acmax:.3f}), '
              f'{(_at.time() - _a_t0) / 60:.1f} min, V1 starts at {(_at.time() - NB_T0) / 3600:.3f} h', flush=True)
    except Exception as _ax:
        print('ATLAS SKIPPED:', repr(_ax)[:300], f'({(_at.time() - _a_t0) / 60:.1f} min)', flush=True)
'''

COMMIT_CHECK = '''    # ours v21-H49: the ATLAS inputs the scoring rerun needs (no torch here)
    try:
        import hashlib as _ah, json as _ajc
        _afjc = sorted(glob.glob('/kaggle/input/**/atl8_fusion_h49.json', recursive=True))[0]; _adc = os.path.dirname(_afjc); _aJc = _ajc.load(open(_afjc))
        _ashc = {_n: _ah.sha256(open(os.path.join(_adc, _n), 'rb').read()).hexdigest() for _n in ('atl8_stage1.safetensors', 'atlas_member2.py')}
        _aokc = (_ashc['atl8_stage1.safetensors'] == _aJc['atl8_sha256'] and _ashc['atlas_member2.py'] == _aJc['script_sha256']
                 and os.path.exists(os.path.join(_adc, 'atl_ref16_t4.npz')) and set(_aJc['families']) == {'gpt', 'claude'})
        print('ATLAS commit check:', _adc, '| sha ok', _aokc, flush=True)
        assert _aokc
    except Exception as _ax:
        print('ATLAS commit check FAIL', repr(_ax)[:300], flush=True)
        raise
'''


def src(c):
    return ''.join(c['source'])


def build(plan):
    P = PLANS[plan]; base = P['base_dir'] / P['nb']
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    check(f'{plan} base sha', sha(base) == P['sha'], sha(base)[:12])
    nb = json.loads(base.read_text(encoding='utf-8')); out = json.loads(json.dumps(nb))
    c3 = src(nb['cells'][3]); assert c3.count(f'"{P["old_ds"]}", ') == 1 and c3.count(P['prev_check']) == 1
    n3 = c3.replace(f'"{P["old_ds"]}", ', f'"{DS}", ').replace(P['prev_check'], COMMIT_CHECK + P['prev_check'])
    out['cells'][3]['source'] = n3.splitlines(keepends=True)
    anchor6, anchor7 = '     "glm53-flash-iq3xxs-segs-mirror2",\n', '_SLUGS = ["glm53-flash-iq3xxs-segs-mirror2", '
    c6, c7 = src(nb['cells'][6]), src(nb['cells'][7])
    if plan == 'A':
        assert c6.count(f'     "{P["old_ds"]}",\n') == 1 and c7.count(f'"{P["old_ds"]}", ') == 1
        n6 = c6.replace(f'     "{P["old_ds"]}",\n', f'     "{DS}",\n'); n7 = c7.replace(f'"{P["old_ds"]}", ', f'"{DS}", ')
    else:
        assert c6.count(anchor6) == 1 and c7.count(anchor7) == 1 and P['old_ds'] not in c6 + c7
        n6 = c6.replace(anchor6, anchor6 + f'     "{DS}",\n'); n7 = c7.replace(anchor7, anchor7 + f'"{DS}", ')
    out['cells'][6]['source'] = n6.splitlines(keepends=True); out['cells'][7]['source'] = n7.splitlines(keepends=True)
    cell = (CELL.replace('__PLAN__', repr(plan)).replace('__DL__', repr(ATL_V1_START_H)).replace('__SPASS__', repr(ATL_S_PASS))
            .replace('__LOAD__', repr(ATL_LOAD_S)))
    out['cells'].insert(P['at'], {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': cell.splitlines(keepends=True)})
    out['metadata']['kaggle'] = dict(KAGGLE_META)
    at = P['at']
    diff = [i for i in range(len(nb['cells'])) if nb['cells'][i] != out['cells'][i if i < at else i + 1]]
    check(f'{plan} changed cells = 3 · 6 · 7 (+ inserted {at})', diff == [3, 6, 7] and len(out['cells']) == len(nb['cells']) + 1, diff)
    prev, nxt = src(out['cells'][at - 1]), src(out['cells'][at + 1])
    check(f'{plan} ATLAS cell after {"q38r cell" if plan == "A" else "OUT check cell 28"}, right before V1 setup',
          ('ours v21-H37: q38r' in prev if plan == 'A' else prev.startswith("if not FAST_COMMIT:\n    submission = pd.read_parquet(OUT)"))
          and '# ---- ours, V1: likelihood under GLM-5.3-Flash' in nxt)
    check(f'{plan} pool v20 assert cell untouched (245586)', src(out['cells'][8]) == src(nb['cells'][8]) and 'assert _h3_rows == [245586]' in src(out['cells'][8]))
    check(f'{plan} scoring cell 27 untouched', src(out['cells'][27]) == src(nb['cells'][27]) and "'--gauss_pre', TRPRE" in src(out['cells'][27]))
    check(f'{plan} ipynb metadata.kaggle = 5-key block (no dockerImageVersionId / dataSources)', out['metadata']['kaggle'] == KAGGLE_META,
          dict(dropped=sorted(set(nb['metadata'].get('kaggle', {})) - set(KAGGLE_META))))
    for i in (3, 6, 7, at):
        compile(src(out['cells'][i]), f'cell{i}', 'exec')
    check(f'{plan} cells 3 · 6 · 7 · {at} compile', True)
    check(f'{plan} B8 (Qwen3-8B-Base) defined in setup cell 9', "B8 = model_dir('/qwen-3/', '/8b-base/')" in src(out['cells'][9]))
    dst = HERE / P['dir']; dst.mkdir(exist_ok=True)
    meta = json.loads((P['base_dir'] / 'kernel-metadata.json').read_text())
    ds = meta['dataset_sources']; assert f'blkbeansoymilk/{P["old_ds"]}' in ds
    meta['dataset_sources'] = [s for s in ds if s != f'blkbeansoymilk/{P["old_ds"]}'] + [f'blkbeansoymilk/{DS}']
    meta.update(id=f'blkbeansoymilk/{P["slug"]}', title=P['slug'], code_file=f'{P["slug"]}.ipynb')
    assert 'docker_image' not in meta and meta['machine_shape'] == 'NvidiaTeslaT4' and meta['enable_gpu'] and meta['is_private']
    check(f'{plan} Qwen3-8B-Base attached (model_sources)', 'qwen-lm/qwen-3/Transformers/8b-base/1' in meta['model_sources'])
    n_in = sum(len(meta[k]) for k in ('dataset_sources', 'kernel_sources', 'model_sources', 'competition_sources'))
    check(f'{plan} inputs = 49', n_in == 49, n_in)
    for f in dst.glob('*.ipynb'):
        f.unlink()
    (dst / f'{P["slug"]}.ipynb').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    (dst / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(plan, 'wrote', dst.relative_to(ROOT), 'sha', sha(dst / f'{P["slug"]}.ipynb')[:12])
    return cell, dict(base=str(base.relative_to(ROOT)), base_sha=P['sha'], ipynb_sha256=sha(dst / f'{P["slug"]}.ipynb'), inputs=n_in, slug=P['slug'], cell_at=at)


FAKE_MEMBER = textwrap.dedent('''
    # fake atlas_member2.py: same CLI, same per-job npy (NaN first, rows filled per chunk), budget stop like the original
    import argparse, os, time, numpy as np, pandas as pd
    ap = argparse.ArgumentParser(); ap.add_argument('csv'); ap.add_argument('base'); ap.add_argument('state'); ap.add_argument('--job', action='append')
    ap.add_argument('--budget', type=float, default=0); [ap.add_argument(x) for x in ('--bs', '--lchunk', '--chunk', '--dtype')]; ap.add_argument('--emb_cpu', action='store_true')
    a = ap.parse_args(); t0 = time.time(); mode = os.environ.get('FAKE_MODE', 'ok')
    if mode == 'crash': raise SystemExit(3)
    ref = np.load(os.environ['FAKE_REF']); texts = pd.read_csv(a.csv)['text'].astype(str).tolist()
    print('state loaded: 288 LoRA tensors, 18 sources (fp16); load took 1 s', flush=True)
    nj = 0
    for j in a.job:
        rp, ss, op = j.split(':'); rows = np.load(rp); srcs = [int(s) for s in ss.split(',')]
        if a.budget and time.time() - t0 > a.budget:
            print('budget reached', flush=True); break
        if mode == 'stop' and nj >= int(os.environ.get('FAKE_JOBS', '6')):
            print('budget reached (fake)', flush=True); break
        out = np.full((len(rows), len(srcs)), np.nan, np.float32); np.save(op, out)
        if 'ref_' in op:
            v = ref['gpt' if 'gpt' in op else 'claude'].copy()
            if mode == 'gatefail': v[:, 0] += 0.05
            out[:] = v
        else:
            rng = np.random.default_rng(abs(hash(texts[rows[0]])) % 2**32)
            out[:] = -2.5 + rng.normal(0, 0.03 * float(os.environ.get('FAKE_SCALE', '1')), out.shape)
        np.save(op, out); nj += 1
        print(f"{op.split('/')[-1]}: {len(rows)}/{len(rows)} rows | 1 passes, 0.200 s a pass | 0.1 min", flush=True)
    print('ATLAS_MEMBER_DONE', flush=True)
''')


def cell_tests(cell, plan):
    labels = sorted(PUBLIC_LABELS); rng = np.random.default_rng(0); n = 4000
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); inp = td / 'input/ds'; inp.mkdir(parents=True); (td / 'data').mkdir(); (td / 'temp').mkdir()
        (inp / 'atlas_member2.py').write_text(FAKE_MEMBER); (inp / 'atl8_fusion_h49.json').write_text(json.dumps(FUS))
        ref = np.load(DSDIR / 'atl_ref16_t4.npz'); np.savez(inp / 'atl_ref16_t4.npz', **{k: ref[k] for k in ref.files})
        ids = np.array([f'{i:012x}' for i in range(n)]); L = rng.normal(0, 2, (n, 18)); L -= np.log(np.exp(L).sum(1, keepdims=True))
        txt = [f'text {i} "quoted", with\nnewline' for i in range(n)]
        pd.DataFrame({'id': ids, 'text': txt}).to_csv(td / 'data/test.csv', index=False)
        tr = pd.DataFrame({'id': list(ref['ids'].astype(str)) + [f'tr{i}' for i in range(50)], 'text': [f'train {i}' for i in range(66)]})
        tr.to_csv(td / 'data/train.csv', index=False)
        def run(mode, elapsed_h, qsub=True, scale='1', jobs='6'):
            fl = td / 'final-logits.npz'; outp = td / 'sub.parquet'
            np.savez(fl, ids=ids.astype('U'), labels=np.array(labels), logits=L)
            pd.DataFrame({'id': ids, 'model': [labels[i] for i in L.argmax(1)]}).to_parquet(outp, index=False)
            code = (cell.replace("'/kaggle/input/**/atl8_fusion_h49.json'", repr(str(td / 'input') + '/**/atl8_fusion_h49.json'))
                    .replace("'/kaggle/temp/atl49'", repr(str(td / 'temp/atl49'))).replace("'/kaggle/working/atlas_h49.log'", repr(str(td / 'atlas_h49.log'))))
            g = dict(FAST_COMMIT=False, np=np, pd=pd, os=os, FINAL_LOGITS=str(fl), OUT=str(outp), DATA=str(td / 'data'), B8='/fake/qwen3-8b-base',
                     NB_T0=time.time() - elapsed_h * 3600)
            if qsub: g['_qsub'] = object()
            os.environ.update(FAKE_MODE=mode, FAKE_REF=str(inp / 'atl_ref16_t4.npz'), FAKE_SCALE=scale, FAKE_JOBS=jobs)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(compile(code, 'atlas_cell', 'exec'), g)
            z = np.load(fl); sub = pd.read_parquet(outp)
            return buf.getvalue(), z['logits'], sub, g
        fam_cols = {f: [labels.index(l) for l in FUS['families'][f]['labels']] for f in ('gpt', 'claude')}
        rank = np.argsort(-L, 1)
        sel = {f: np.flatnonzero(np.isin(rank[:, :FUS['families'][f]['topk']], fam_cols[f]).any(1)) for f in fam_cols}
        log_, L2, sub, g = run('ok', 1.0)
        d = np.abs(L2 - L) > 0; rows_ch = np.flatnonzero(d.any(1)); cols_ch = sorted(set(np.flatnonzero(d.any(0)).tolist()))
        check(f'{plan} (a) ok: only selected rows change, only GPT · Claude columns, OUT = argmax, A table when q38r used',
              set(rows_ch) <= set(sel['gpt']) | set(sel['claude']) and len(rows_ch) == len(set(sel['gpt']) | set(sel['claude']))
              and set(cols_ch) <= set(fam_cols['gpt'] + fam_cols['claude']) and (sub.model.values == np.array(labels)[L2.argmax(1)]).all()
              and 'ATLAS used' in log_ and ('plan_A' in log_) == (plan == 'A'), [l for l in log_.splitlines() if 'ATLAS used' in l][:1])
        # order + text round trip: the csv rows the fake member saw are the selected test rows
        csv = pd.read_csv(td / 'temp/atl49/rows.csv')['text'].astype(str).tolist()
        uni = np.unique(np.concatenate([sel['gpt'], sel['claude']]))
        jr = np.load(td / 'temp/atl49/rows_gpt_000.npy')
        mg = np.sort(L, 1); mg = mg[:, -1] - mg[:, -2]; exp_first = sel['gpt'][np.argsort(mg[sel['gpt']], kind='stable')][:64]
        check(f'{plan} rows.csv = 16 reference train texts + selected test texts (byte round trip); first GPT chunk = 64 least confident',
              csv[:16] == tr.set_index('id').loc[ref['ids'].astype(str), 'text'].tolist() and csv[16:] == [txt[i] for i in uni]
              and [csv[p] for p in jr] == [txt[i] for i in exp_first])
        # fusion maths = sklearn on the same features
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        fj = FUS['families']['gpt']; X = rng.normal(-2.5, 0.05, (40, 5))
        sc = StandardScaler(); sc.mean_, sc.scale_, sc.var_, sc.n_features_in_ = np.array(fj['scaler_mean']), np.array(fj['scaler_scale']), np.array(fj['scaler_scale']) ** 2, 5
        lr = LogisticRegression(); lr.coef_, lr.intercept_, lr.classes_ = np.array(fj['coef']), np.array(fj['intercept']), np.arange(5)
        Xc = X - X.mean(1, keepdims=True); ref_lp = np.log(np.clip(lr.predict_proba(sc.transform(Xc)), 1e-9, 1)); ref_lp -= ref_lp.mean(1, keepdims=True)
        mine = g['_aadd'](fj, X)
        check(f'{plan} (g) fusion maths = sklearn predict_proba path', np.abs(mine - ref_lp).max() < 1e-9, f'{np.abs(mine - ref_lp).max():.1e}')
        log_, L2, sub, g = run('ok', 6.9)
        check(f'{plan} (b) time guard: skipped, FINAL_LOGITS unchanged', 'ATLAS SKIPPED' in log_ and 'not enough time' in log_ and np.array_equal(L2, L))
        log_, L2, sub, g = run('gatefail', 1.0)
        check(f'{plan} (c) reference check FAIL: skipped, unchanged', 'reference check failed' in log_ and np.array_equal(L2, L)
              and (sub.model.values == np.array(labels)[L.argmax(1)]).all())
        log_, L2, sub, g = run('crash', 1.0)
        check(f'{plan} (d) member crash: skipped, unchanged', 'ATLAS SKIPPED' in log_ and np.array_equal(L2, L))
        log_, L2, sub, g = run('stop', 1.0, jobs='6')    # ref ×2 + 4 chunks (G0, C0, G1, C1)
        ch = set(np.flatnonzero(np.abs(L2 - L).max(1) > 0).tolist())
        exp = set()
        for f in ('gpt', 'claude'):
            r = sel[f][np.argsort(mg[sel[f]], kind='stable')]; exp |= set(r[:128].tolist())
        check(f'{plan} (e) budget stop mid-way: only the scored chunks (G0 C0 G1 C1) change', ch == exp and 'ATLAS used' in log_, (len(ch), len(exp)))
        log_, L2, sub, g = run('ok', 1.0, scale='60')
        check(f'{plan} (f) R54: weights halved once on large scores', 'R54 guard' in log_ and 'ATLAS used' in log_ and 'x0.5' in log_)
        log_, L2, sub, g = run('ok', 1.0, qsub=False)
        check(f'{plan} (h) q38r not used -> plan_B table', 'plan_B' in log_ and 'ATLAS used' in log_)


def main():
    check('fusion json labels = public source order (run_cell LABELS) = sorted', FUS['labels18'] == PUBLIC_LABELS == sorted(PUBLIC_LABELS))
    check('fusion sources = label positions (GPT 11..15, Claude 0..4)', FUS['families']['gpt']['sources'] == [11, 12, 13, 14, 15] and FUS['families']['claude']['sources'] == [0, 1, 2, 3, 4]
          and all(PUBLIC_LABELS[s] == l for f in ('gpt', 'claude') for s, l in zip(FUS['families'][f]['sources'], FUS['families'][f]['labels'])))
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    check('ds atl8_stage1 / atlas_member2.py sha = fusion json', sha(DSDIR / 'atl8_stage1.safetensors') == FUS['atl8_sha256'] and sha(DSDIR / 'atlas_member2.py') == FUS['script_sha256'])
    check('ds fusion json = analysis copy', (DSDIR / 'atl8_fusion_h49.json').read_bytes() == (HERE / 'atl8_fusion_h49.json').read_bytes())
    check('ds q38r files = H37 ds bytes (hardlinks)', all((DSDIR / f.name).stat().st_ino == f.stat().st_ino for f in (ROOT / 'out/v21/H37/ds').iterdir()
                                                          if f.name not in ('dataset-metadata.json', 'SOURCES.md')))
    builds = {}
    for plan in ('A', 'B'):
        cell, info = build(plan); cell_tests(cell, plan); builds[plan] = info
    reqs = {}
    for plan in ('A', 'B'):
        P = PLANS[plan]; base_name = 'Av734q38 (H37, q38r 25 %)' if plan == 'A' else 'Av734tp (H15)'
        req = dict(requester_name='T1 v21-H49', requester_dispatch='ctx_376c19ce5351', kind='kaggle_kernel', job_id=f'v21_h49_{P["req"]}',
                   title=f'v21-H49 {P["dir"][7:]} FAST_COMMIT (T4x2, S1이 자리 날 때): {base_name} + ATLAS 8B 늦은 칸(GPT top-2 · Claude top-3, 낮은 확신 먼저, 관문 16행 · 시간 가드 V1 시작 {ATL_V1_START_H}h · R54). 입력 49',
                   kernel_dir=f'analysis_v21/H49_q38atlas/{P["dir"]}', download_dir=f'out/v21/H49/kernel_out_{P["req"]}',
                   outputs=[f'out/v21/H49/kernel_out_{P["req"]}/submission.parquet', f'out/v21/H49/kernel_out_{P["req"]}/variant-proof.json'],
                   done_marker='rows: [245586] (v20 = 245,586)', fail_marker='ATLAS commit check FAIL', timeout_h=1.0)
        sub = dict(title=f'v21-H49 {P["dir"][7:]} 제출 (S1 결정 때만). LB 문턱(결과 전): ≥0.736 채택 · >0.734 v22 · 0.733~0.734 묶음 · ≤0.732 닫음',
                   requester_name='S1', requester_dispatch='ctx_e33261833b1a', kind='kaggle_submit', job_id=f'v21_h49_{P["req"]}_submit', s1_decision=True,
                   competition='name-that-llm', kernel=f'blkbeansoymilk/{P["slug"]}', kernel_version=1, file='submission.parquet',
                   message=f'v21-H49 {P["dir"][7:]}: Av734p20 (public 0.734 copy) + precomputed gauss train pass' + (' + q38r 27B late reader (25%)' if plan == 'A' else '')
                   + ' + siddhantrajhans ATLAS 8B GPT/Claude family fusion before V1')
        (HERE / 'req').mkdir(exist_ok=True)
        (HERE / f'req/{P["req"]}.json').write_text(json.dumps(req, ensure_ascii=False, indent=2) + '\n')
        (HERE / f'req/submit_{P["req"]}.json').write_text(json.dumps(sub, ensure_ascii=False, indent=2) + '\n'); reqs[plan] = [f'req/{P["req"]}.json', f'req/submit_{P["req"]}.json']
    sys.path.insert(0, str(ROOT / 'tools/exp_queue')); import expq
    cfg = expq.Config(repo_root=str(ROOT))
    errs = [e for p in reqs.values() for f in p for e in expq.validate(json.loads((HERE / f).read_text()), cfg)[0]]
    check('expq.validate 0 errors (4 requests)', not errs, errs)
    json.dump(dict(builds=builds, ds=f'blkbeansoymilk/{DS}', atl_v1_start_h=ATL_V1_START_H, s_pass=ATL_S_PASS, load_s=ATL_LOAD_S, w=FUS['plan_A']['w'], requests=reqs),
              open(HERE / 'build_h49.json', 'w'), indent=1)
    print('== MAKE H49', 'PASS' if ok else 'FAIL', '==')


if __name__ == '__main__':
    main()
