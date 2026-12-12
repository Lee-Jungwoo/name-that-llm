"""v21-H37 build (design b9721e0 5장): kernel_Av734q38 = H15 Av734tp + q38r late reader on the 25 % least-confident rows of the
S10 log-probs (new cell between cells 28 and 29, i.e. before V1), inputs trpre-ds -> ntl-v21-h37-q38r-ds (same TRPRE files + bundle_config.json); the 27B base is A's attached lightningv08
qwen38-27b-nf4 (덧붙임 4, 49 inputs). eos from the PC gate run (out/v21/H37/pc/p0_pc.json); s/row from t41 (one T4) or K2 0.86; load 600 s.
Checks (all PASS before push): base sha, changed cells = 3 · 6 · 7 + one inserted, scoring path of other cells untouched,
new cell compiles and runs on a fake FINAL_LOGITS with a fake reader (25 % rows only, guard path, R54 path, failure = A unchanged),
metadata 50 inputs, expq.validate.

    .venv/bin/python -I analysis_v21/H37_q38r/make_h37.py --s-row <t41 s1 or 0.86> --s-row-src <t41|K2> | tee analysis_v21/H37_q38r/logs/make_h37.log
"""
import argparse, hashlib, json, math, os, subprocess, sys, tempfile, textwrap
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]; HERE = ROOT / 'analysis_v21/H37_q38r'
BASE_DIR = ROOT / 'analysis_v21/H15_av734tp/kernel_Av734tp'; BASE_NB = BASE_DIR / 'ntl-v21-h11-av734tp.ipynb'
SHA_BASE = '1a7a4139b77e1410403968881096fcc057431ac95196bfa086b3c2f514a4a9c3'
SLUG = 'ntl-v21-h37-av734q38'; DS = 'ntl-v21-h37-q38r-ds'
W = json.loads((HERE / 'weight_h37.json').read_text())
ok = True


def check(name, cond, info=''):
    global ok; ok &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name + (f'  [{info}]' if info else ''), flush=True)


CELL = '''if not FAST_COMMIT:
    # ---- ours v21-H37: q38r (siddhantrajhans Qwen3.8-27B late reader, Apache-2.0) on the 25 % least-confident rows of the S10
    # log-probs, added before V1 (design b9721e0). Any failure or lack of time leaves FINAL_LOGITS and OUT exactly as they were.
    import glob as _qg, json as _qj, math as _qm, subprocess as _qs, sys as _qsys, time as _qt
    Q38R_SHARE, Q38R_W, Q38R_CPROXY = __SHARE__, __W__, __CPROXY__
    Q38R_CMAX = max(1.5 * Q38R_CPROXY, Q38R_CPROXY + 0.05)
    Q38R_EOS, Q38R_S_ROW, Q38R_LOAD_S = __EOS__, __S_ROW__, __LOAD_S__     # P0 (ntl-v21-h37-q38r-p0)
    Q38R_V1_END_H, Q38R_W20_H = 8.8, 1.825                              # V1 deadline; V1 window for 20 % cover (v21-H11)
    _q_t0 = _qt.time()
    try:
        _qz = np.load(FINAL_LOGITS, allow_pickle=False)
        _qids, _qlab, _qL = _qz['ids'].astype(str), _qz['labels'].astype(str).tolist(), _qz['logits'].astype(np.float64)
        assert _qL.shape == (len(_qids), 18) and np.isfinite(_qL).all() and sorted(_qlab) == sorted(set(_qlab))
        _qsrt = np.sort(_qL, 1); _qsel = np.argsort(_qsrt[:, -1] - _qsrt[:, -2], kind='stable')[:int(_qm.ceil(Q38R_SHARE * len(_qids)))]
        _qel = (_qt.time() - NB_T0) / 3600
        _qest = 1.1 * (Q38R_LOAD_S + len(_qsel) * Q38R_S_ROW) / 3600
        _qstop = Q38R_V1_END_H - Q38R_W20_H
        print(f'Q38R plan: {len(_qsel)}/{len(_qids)} rows, elapsed {_qel:.2f} h, estimate {_qest:.2f} h, V1 must start by {_qstop:.3f} h', flush=True)
        if _qel + _qest > _qstop:
            raise RuntimeError(f'not enough time ({_qel:.2f} + {_qest:.2f} > {_qstop:.3f} h)')
        _qtest = pd.read_csv(os.path.join(DATA, 'test.csv'), dtype={'id': str}).set_index('id')
        _qrows = '/kaggle/temp/q38r_rows.csv'
        pd.DataFrame({'id': _qids[_qsel], 'text': _qtest.loc[_qids[_qsel], 'text'].fillna('').values}).to_csv(_qrows, index=False)
        _qreader = Q38R_READER if 'Q38R_READER' in globals() else sorted(_qg.glob('/kaggle/input/**/q38r_reader.py', recursive=True))[0]
        _qout = '/kaggle/temp/q38r_lp.npz'
        if os.path.exists(_qout):
            os.remove(_qout)
        _qdead = NB_T0 + _qstop * 3600 - 120
        _qcmd = [_qsys.executable, '-u', _qreader, '--rows', _qrows, '--out', _qout, '--deadline-epoch', repr(_qdead), '--eos', str(Q38R_EOS)]
        _qrc = _qs.run(_qcmd, timeout=max(60.0, _qdead - _qt.time() + 600)).returncode
        assert _qrc == 0 and os.path.exists(_qout), f'reader exit {_qrc}'
        _qr = np.load(_qout, allow_pickle=False)
        assert _qr['ids'].astype(str).tolist() == _qids[_qsel].tolist()
        _qrl = _qr['labels'].astype(str).tolist(); _qlp = _qr['lp'][:, [_qrl.index(l) for l in _qlab]].astype(np.float64)
        _qsc = _qr['scored'].astype(bool) & np.isfinite(_qlp).all(1)
        _quse = _qsel[_qsc]
        assert len(_quse) > 0, 'no rows scored'
        _qold = _qL.argmax(1)
        def _qmix(w):
            _n = _qL.copy(); _n[_quse] = _n[_quse] + w * _qlp[_qsc]; return _n
        _qw = Q38R_W; _qN = _qmix(_qw); _qc = float((_qN[_quse].argmax(1) != _qold[_quse]).mean())
        if _qc > Q38R_CMAX:                                       # R54: one temperature step only
            print(f'Q38R R54 guard: changed share {_qc:.3f} > {Q38R_CMAX:.3f}, weight {_qw} -> {_qw / 2}', flush=True)
            _qw = _qw / 2; _qN = _qmix(_qw); _qc = float((_qN[_quse].argmax(1) != _qold[_quse]).mean())
        _qagree = float((_qlp[_qsc].argmax(1) == _qold[_quse]).mean())
        np.savez(FINAL_LOGITS, ids=_qz['ids'], labels=_qz['labels'], logits=_qN)
        _qsub = pd.DataFrame({'id': _qids, 'model': [_qlab[i] for i in _qN.argmax(1)]})
        assert _qsub.id.is_unique and len(_qsub) == len(_qtest)
        _qsub.to_parquet(OUT, index=False)
        print(f'Q38R used: rows {len(_quse)}/{len(_qsel)} scored, weight {_qw}, changed {int((_qN.argmax(1) != _qold).sum())} '
              f'(share of scored {_qc:.3f}), q38r agrees with S10 on {_qagree:.3f}, {(_qt.time() - _q_t0) / 60:.1f} min', flush=True)
    except Exception as _qx:
        print('Q38R SKIPPED:', repr(_qx)[:300], f'({(_qt.time() - _q_t0) / 60:.1f} min)', flush=True)
'''

COMMIT_CHECK = '''    # ours v21-H37: the q38r inputs the scoring rerun needs (no torch here)
    try:
        import hashlib as _qh, importlib.util as _qiu
        _qrp = sorted(glob.glob('/kaggle/input/**/q38r_reader.py', recursive=True))[0]
        _qspec = _qiu.spec_from_file_location('q38r_reader', _qrp); _qmod = _qiu.module_from_spec(_qspec); _qspec.loader.exec_module(_qmod)
        _qloc = _qmod.locate('/kaggle/input')
        _qsha = _qh.sha256(open(_qloc['full'], 'rb').read()).hexdigest()
        print('Q38R commit check:', _qrp, '| full sha ok', _qsha == _qmod.FULL_SHA, '| shards', [p.stat().st_size for p in _qloc['shards']], flush=True)
        assert _qsha == _qmod.FULL_SHA
    except Exception as _qx:
        print('Q38R commit check FAIL', repr(_qx)[:300], flush=True)
        raise
'''


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--pc', default=str(ROOT / 'out/v21/H37/pc/p0_pc.json'))
    ap.add_argument('--s-row', type=float, required=True); ap.add_argument('--s-row-src', required=True, choices=['t41', 'K2'])
    ap.add_argument('--load-s', type=float, default=600.0)
    a = ap.parse_args()
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    check('Av734tp (H15) sha', sha(BASE_NB) == SHA_BASE, sha(BASE_NB)[:12])
    pc = json.loads(Path(a.pc).read_text())
    check('PC gates R · C · P PASS (덧붙임 4 input)', pc.get('RCP_PASS') is True and pc['R']['eos_id'] == 248046, dict(R=pc['R']['chosen'], P=pc['P']['acc'], C=pc['C']['verdict']))
    eos, s_row, load_s = int(pc['R']['eos_id']), a.s_row, a.load_s
    print('numbers', dict(eos=eos, s_row=s_row, s_row_src=a.s_row_src, load_s=load_s), 'w_A', W['w_A'], 'c_proxy', W['c_proxy'])
    cell = (CELL.replace('__SHARE__', '0.25').replace('__W__', repr(W['w_A'])).replace('__CPROXY__', repr(W['c_proxy']))
            .replace('__EOS__', str(eos)).replace('__S_ROW__', repr(round(s_row, 4))).replace('__LOAD_S__', repr(round(load_s, 1))))
    nb = json.loads(BASE_NB.read_text(encoding='utf-8')); out = json.loads(json.dumps(nb)); src = lambda c: ''.join(c['source'])
    c3 = src(nb['cells'][3]); assert c3.count('"ntl-v21-h11-trpre-ds", ') == 1
    n3 = c3.replace('"ntl-v21-h11-trpre-ds", ', f'"{DS}", ')
    marker = "    # ours v21-H15: print-only."
    assert n3.count(marker) == 1; n3 = n3.replace(marker, COMMIT_CHECK + marker)
    out['cells'][3]['source'] = n3.splitlines(keepends=True)
    c6 = src(nb['cells'][6]); assert c6.count('     "glm53-flash-iq3xxs-segs-mirror2",\n') == 1
    out['cells'][6]['source'] = c6.replace('     "glm53-flash-iq3xxs-segs-mirror2",\n', f'     "glm53-flash-iq3xxs-segs-mirror2",\n     "{DS}",\n').splitlines(keepends=True)
    c7 = src(nb['cells'][7]); assert c7.count('_SLUGS = ["glm53-flash-iq3xxs-segs-mirror2", ') == 1
    out['cells'][7]['source'] = c7.replace('_SLUGS = ["glm53-flash-iq3xxs-segs-mirror2", ', f'_SLUGS = ["glm53-flash-iq3xxs-segs-mirror2", "{DS}", ').splitlines(keepends=True)
    newcell = {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': cell.splitlines(keepends=True)}
    out['cells'].insert(29, newcell)
    # checks
    diff = [i for i in range(len(nb['cells'])) if nb['cells'][i] != out['cells'][i if i < 29 else i + 1]]
    check('changed cells vs Av734tp = 3 · 6 · 7 (+ inserted 29)', diff == [3, 6, 7] and len(out['cells']) == len(nb['cells']) + 1, diff)
    check('cell 28 (OUT check) right before, V1 setup right after', src(out['cells'][28]).startswith("if not FAST_COMMIT:\n    submission = pd.read_parquet(OUT)")
          and '# ---- ours, V1: likelihood under GLM-5.3-Flash' in src(out['cells'][30]))
    check('cell 27 scoring path untouched (TRPRE + gsq)', src(out['cells'][27]) == src(nb['cells'][27]))
    check('metadata of the base notebook kept', out['metadata'] == nb['metadata'])
    for i in (3, 29):
        compile(src(out['cells'][i]), f'cell{i}', 'exec')
    check('cells 3 · 29 compile', True)
    cell_tests(cell)
    # kernel dir + metadata
    dst = HERE / 'kernel_Av734q38'; dst.mkdir(exist_ok=True)
    meta = json.loads((BASE_DIR / 'kernel-metadata.json').read_text())
    ds = meta['dataset_sources']; assert 'blkbeansoymilk/ntl-v21-h11-trpre-ds' in ds
    meta['dataset_sources'] = [s for s in ds if s != 'blkbeansoymilk/ntl-v21-h11-trpre-ds'] + [f'blkbeansoymilk/{DS}']
    check('lightningv08 base pack attached (qwen38-27b-nf4)', 'lightningv08/ntl-olmo2-native24-final-inference-assets' in meta['dataset_sources'])
    meta.update(id=f'blkbeansoymilk/{SLUG}', title=SLUG, code_file=f'{SLUG}.ipynb')
    n_in = len(meta['dataset_sources']) + len(meta['kernel_sources']) + len(meta['model_sources']) + len(meta['competition_sources'])
    check('inputs = 49 (Av734tp 49 - trpre-ds + q38r-ds)', n_in == 49, n_in)
    for f in dst.glob('*.ipynb'):
        f.unlink()
    (dst / f'{SLUG}.ipynb').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    (dst / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print('wrote', dst, 'sha', sha(dst / f'{SLUG}.ipynb')[:12])
    req = dict(requester_name='T1 v21-H37', requester_dispatch='ctx_30e41815baee', kind='kaggle_kernel', job_id='v21_h37_av734q38',
               title=f'v21-H37 Av734q38 FAST_COMMIT (T4x2, S1이 자리 날 때 넣음): Av734tp + q38r 늦은 칸(낮은 확신 25 %, w {W["w_A"]}, R54 · 시간 가드, V1 전; 베이스 lightningv08 qwen38-27b-nf4, s/행 {s_row} ({a.s_row_src}), 올리기 {load_s:.0f} s). 입력 49',
               kernel_dir='analysis_v21/H37_q38r/kernel_Av734q38', download_dir='out/v21/H37/kernel_out_Av734q38',
               outputs=['out/v21/H37/kernel_out_Av734q38/submission.parquet', 'out/v21/H37/kernel_out_Av734q38/variant-proof.json'],
               done_marker='rows: [245586] (v20 = 245,586)', fail_marker='Q38R commit check FAIL', timeout_h=1.0)
    sub = dict(title='v21-H37 Av734q38 제출 (S1 결정 때만): Av734tp + q38r 늦은 칸(낮은 확신 25 %). LB 문턱(결과 전): ≥0.736 채택 · >0.734 v22 · 0.733~0.734 묶음 · ≤0.732 닫음',
               requester_name='S1', requester_dispatch='ctx_e33261833b1a', kind='kaggle_submit', job_id='v21_h37_av734q38_submit', s1_decision=True,
               competition='name-that-llm', kernel=f'blkbeansoymilk/{SLUG}', kernel_version=1, file='submission.parquet',
               message='v21-H37 Av734q38: Av734p20 (public 0.734 copy) + precomputed gauss train pass + siddhantrajhans q38r 27B late reader on the 25% least-confident rows')
    (HERE / 'req/av734q38.json').write_text(json.dumps(req, ensure_ascii=False, indent=2) + '\n'); (HERE / 'req/submit_av734q38.json').write_text(json.dumps(sub, ensure_ascii=False, indent=2) + '\n')
    sys.path.insert(0, str(ROOT / 'tools/exp_queue')); import expq
    cfg = expq.Config(repo_root=str(ROOT))
    errs = [e for f in ('av734q38.json', 'submit_av734q38.json') for e in expq.validate(json.loads((HERE / 'req' / f).read_text()), cfg)[0]]
    check('expq.validate 0 errors (both)', not errs, errs)
    json.dump(dict(base=str(BASE_NB.relative_to(ROOT)), base_sha=SHA_BASE, ipynb_sha256=sha(dst / f'{SLUG}.ipynb'), eos=eos, s_row=s_row, s_row_src=a.s_row_src,
                   load_s=load_s, w_A=W['w_A'], c_proxy=W['c_proxy'], inputs=n_in), open(HERE / 'build_h37.json', 'w'), indent=1)
    print('== MAKE H37', 'PASS' if ok else 'FAIL', '==')


def cell_tests(cell):
    """Run the new cell on CPU: fake FINAL_LOGITS (4,000 x 18), fake reader (writes lp), four paths."""
    labels = sorted(['claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5', 'gemini-3.1-pro-preview',
                     'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash', 'glm-5.3', 'glm-5.3-flash', 'gpt-5.5', 'gpt-5.6-luna',
                     'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra', 'kimi-k3', 'qwen3.8-max'])
    fake_reader = textwrap.dedent('''
        import argparse, numpy as np, pandas as pd, os
        ap = argparse.ArgumentParser(); [ap.add_argument(x) for x in ('--rows', '--out', '--deadline-epoch', '--eos')]; a = ap.parse_args()
        mode = os.environ.get('FAKE_MODE', 'ok')
        if mode == 'crash': raise SystemExit(3)
        r = pd.read_csv(a.rows, dtype={'id': str}); rng = np.random.default_rng(1)
        lab = %r[::-1]                                   # reversed order: the cell must map by name
        lp = rng.normal(0, 1, (len(r), 18)); lp -= np.log(np.exp(lp).sum(1, keepdims=True))
        if mode == 'strong': lp = lp * 40
        sc = np.ones(len(r), bool); sc[-5:] = False
        np.savez(a.out, ids=r.id.values.astype('U'), labels=np.array(lab), lp=lp, scored=sc)
    ''' % (labels,))
    rng = np.random.default_rng(0); n = 4000
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); (td / 'fake_reader.py').write_text(fake_reader)
        ids = np.array([f'{i:012x}' for i in range(n)]); L = rng.normal(0, 2, (n, 18)); L -= np.log(np.exp(L).sum(1, keepdims=True))
        (td / 'data').mkdir(); pd.DataFrame({'id': ids, 'text': ['t'] * n}).to_csv(td / 'data/test.csv', index=False)
        def run(mode, elapsed_h):
            fl = td / 'final-logits.npz'; outp = td / 'sub.parquet'
            np.savez(fl, ids=ids.astype('U'), labels=np.array(labels), logits=L)
            pd.DataFrame({'id': ids, 'model': [labels[i] for i in L.argmax(1)]}).to_parquet(outp, index=False)
            code = cell.replace("'/kaggle/temp/", f"'{td}/")
            g = dict(FAST_COMMIT=False, np=np, pd=pd, os=os, FINAL_LOGITS=str(fl), OUT=str(outp), DATA=str(td / 'data'),
                     NB_T0=__import__('time').time() - elapsed_h * 3600, Q38R_READER=str(td / 'fake_reader.py'))
            os.environ['FAKE_MODE'] = mode
            import io, contextlib
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(compile(code, 'cell29', 'exec'), g)
            z = np.load(fl); sub = pd.read_parquet(outp)
            return buf.getvalue(), z['logits'], sub
        srt = np.sort(L, 1); m = srt[:, -1] - srt[:, -2]; sel = set(np.argsort(m, kind='stable')[:1000].tolist())
        log_, L2, sub = run('ok', 1.0)
        changed_rows = set(np.flatnonzero(np.abs(L2 - L).max(1) > 0).tolist())
        check('ok path: only the 25 % least-confident rows change (scored ones), OUT = argmax', changed_rows <= sel and len(changed_rows) == 995
              and (sub.model.values == np.array(labels)[L2.argmax(1)]).all() and 'Q38R used' in log_, log_.strip().splitlines()[-1][:200])
        log_, L2, sub = run('strong', 1.0)
        check('R54 path: weight halved once when changed share > cap', 'R54 guard' in log_ and 'Q38R used' in log_, [l for l in log_.splitlines() if 'R54' in l][:1])
        log_, L2, sub = run('ok', 6.9)
        check('time guard: skipped, FINAL_LOGITS unchanged', 'Q38R SKIPPED' in log_ and 'not enough time' in log_ and np.array_equal(L2, L))
        log_, L2, sub = run('crash', 1.0)
        check('reader crash: skipped, FINAL_LOGITS and OUT unchanged', 'Q38R SKIPPED' in log_ and np.array_equal(L2, L)
              and (sub.model.values == np.array(labels)[L.argmax(1)]).all())


if __name__ == '__main__':
    main()
