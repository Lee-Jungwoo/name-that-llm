"""v21-H83 build (design 3edca8a): kernel_rehearsal = Av734q38b (H76, sha 368917966b03) + R88 rehearsal switch.

  R0 (new, after cell 2)  : Q38R_REHEARSAL_N = 1000; on a commit run with N > 0, FAST_COMMIT = False (cells 5-9 take the scoring path)
  cell 9 (one line)       : V1_REHEARSAL_N = 0 -> globals().get('Q38R_REHEARSAL_N', 0)   (A's own V1 rehearsal: N train texts as test.csv)
  R1 (new, before cell 27): rehearsal -> FAST_COMMIT = True, so the S10 (cell 27) does not run
  R2 (new, after cell 27) : S10 stand-in (A's prefit core votes, CPU) -> FINAL_LOGITS + OUT; FAST_COMMIT = False; NB_T0 = now - 6.80 h
  cells 28 · 29           : byte for byte (cell 29 = q38r: 25 % rows, anytime guard, reader-env bitsandbytes, deadline, R54, Q38R_PROOF)
  R3 (new, after cell 29) : R88 record (/kaggle/working/q38r_rehearsal/report.json), then back to the commit's short path
Everything else byte for byte (49 inputs, metadata). N = 0 -> the new cells do nothing (the notebook is Av734q38b).

    .venv/bin/python -I analysis_v21/H83_q38brehearsal/make_h83.py | tee analysis_v21/H83_q38brehearsal/logs/make_h83.log
"""
import hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; HERE = ROOT / 'analysis_v21/H83_q38brehearsal'
BASE_DIR = ROOT / 'analysis_v21/H76_q38b/kernel_Av734q38b'; BASE_NB = BASE_DIR / 'ntl-v21-h76-av734q38b.ipynb'
SHA_BASE = '368917966b03c60007165b23ddd49c70d1c126875e819f579ee026eb0cc46ff0'
SLUG = 'ntl-v21-h83-q38brehearsal'; N_REH = 1000; ELAPSED_H = 6.80
ok = True


def check(name, cond, info=''):
    global ok; ok &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name + (f'  [{info}]' if info else ''), flush=True)


R0 = f'''# ours v21-H83 (R88 rehearsal; a commit run only, this version is never submitted): N train texts take the test's place, cells 5-9
# and 28-29 run on the scoring path, the S10 (cell 27) is replaced by a CPU stand-in (cell R2). N = 0: the notebook is Av734q38b.
import os as _ro, time as _rt
Q38R_REHEARSAL_N = {N_REH}
Q38R_REHEARSAL = Q38R_REHEARSAL_N > 0 and _ro.getenv('KAGGLE_IS_COMPETITION_RERUN') is None
Q38R_REH = dict(n=Q38R_REHEARSAL_N, elapsed_h={ELAPSED_H!r}, t_r0=_rt.time())
if Q38R_REHEARSAL:
    FAST_COMMIT = False
    print('Q38R REHEARSAL:', Q38R_REHEARSAL_N, 'train texts as the test; cells 5-9 and 28-29 on the scoring path, S10 stand-in', flush=True)
'''

R1 = '''if Q38R_REHEARSAL:
    # ours v21-H83: the S10 (cell 27, about 6.5 h on the hidden test) does not run in the rehearsal; cell R2 writes a stand-in
    Q38R_REH['t_r1'] = _rt.time()
    FAST_COMMIT = True
    print(f"Q38R REHEARSAL: cells 3-26 took {Q38R_REH['t_r1'] - Q38R_REH['t_r0']:.0f} s; S10 skipped", flush=True)
'''

R2 = '''if Q38R_REHEARSAL:
    # ours v21-H83: S10 stand-in = A's own prefit core votes (svc4 + tfidf + distort, CPU) on the rehearsal texts, saved the way the
    # S10 saves them (FINAL_LOGITS ids · labels · logits, OUT = argmax). Then the clock: cell 29 sees elapsed = Q38R_REH['elapsed_h'].
    FAST_COMMIT = False
    _rtest = pd.read_csv(os.path.join(DATA, 'test.csv'), dtype={'id': str})
    try:
        sys.path.insert(0, os.getcwd())
        from ntl660_readout import core_votes as _rcv, LABELS as _rlab
        _rv = _rcv(PREFIT, _rtest.text.fillna('').tolist())
        _rL = sum(np.asarray(_v, dtype=np.float64) for _v in _rv.values()); _rlab = [str(_l) for _l in _rlab]
        Q38R_REH['stand_in'] = 'prefit core votes'
    except Exception as _rx:
        _rlab = sorted(pd.read_csv(os.path.join(DATA, 'train.csv'), usecols=['model']).model.astype(str).unique().tolist())
        _rL = np.random.default_rng(0).normal(0, 2, (len(_rtest), len(_rlab)))
        Q38R_REH['stand_in'] = 'random: ' + repr(_rx)[:200]
    assert _rL.shape == (len(_rtest), 18) and np.isfinite(_rL).all() and len(set(_rlab)) == 18, _rL.shape
    np.savez(FINAL_LOGITS, ids=_rtest.id.values.astype('U'), labels=np.array(_rlab), logits=_rL)
    pd.DataFrame({'id': _rtest.id.values, 'model': [_rlab[_i] for _i in _rL.argmax(1)]}).to_parquet(OUT, index=False)
    Q38R_REH.update(t_r2=_rt.time(), nb_t0_real=NB_T0)
    NB_T0 = _rt.time() - Q38R_REH['elapsed_h'] * 3600
    print(f"Q38R REHEARSAL stand-in: {Q38R_REH['stand_in']} {_rL.shape}, {Q38R_REH['t_r2'] - Q38R_REH['t_r1']:.0f} s; "
          f"NB_T0 = now - {Q38R_REH['elapsed_h']} h", flush=True)
'''

R3 = '''if Q38R_REHEARSAL:
    # ours v21-H83: the R88 record, then back to the commit's short path (cells 30-40 as in any FAST_COMMIT save; cell 40 puts
    # Q38R_PROOF into variant-proof.json)
    import json as _rj, shutil as _rsh, subprocess as _rsp
    from pathlib import Path as _rP
    _rdir = _rP('/kaggle/working/q38r_rehearsal')
    try:
        _rdir.mkdir(parents=True, exist_ok=True)
        Q38R_REH['t_r3'] = _rt.time()
        _rp = dict(globals().get('Q38R_PROOF') or {})

        def _rimp(env):
            try:
                _p = _rsp.run([sys.executable, '-c', 'import bitsandbytes as b; print(b.__version__)'], capture_output=True, text=True, env=env, timeout=300)
                return dict(rc=_p.returncode, out=_p.stdout.strip()[-80:], err=_p.stderr.strip()[-300:])
            except Exception as _e:
                return dict(rc=None, err=repr(_e)[:300])
        _rb_main = _rimp(dict(os.environ))
        _rb_reader = _rimp(globals()['_qenv']) if isinstance(globals().get('_qenv'), dict) else dict(rc=None, err='no reader env (cell 29 stopped before its bitsandbytes lines)')
        _rtest = pd.read_csv(os.path.join(DATA, 'test.csv'), dtype={'id': str})
        _rsub = pd.read_parquet(OUT)
        _rrows = dict(rows_in=len(_rtest), rows_out=len(_rsub), same_ids=_rsub.id.astype(str).tolist() == _rtest.id.tolist(), unique=bool(_rsub.id.is_unique))
        _rtr = pd.read_csv(os.path.join(DATA, 'train.csv'), dtype={'id': str}).set_index('id')
        _ry = _rtr.loc[_rtest.id, 'model'].astype(str).values
        _rref = dict(acc_stand_in=round(float((np.array(_rlab)[_rL.argmax(1)] == _ry).mean()), 4))
        try:
            _rz = np.load(FINAL_LOGITS, allow_pickle=False)
            _rref['acc_after_cell29'] = round(float((np.asarray(_rz['labels']).astype(str)[_rz['logits'].argmax(1)] == _ry).mean()), 4)
            _rq = np.load('/kaggle/temp/q38r_lp.npz', allow_pickle=False)
            _rsc = _rq['scored'].astype(bool); _rqi = pd.Index(_rtest.id).get_indexer(_rq['ids'].astype(str))
            _rref['q38r_acc_scored_in_sample'] = round(float((_rq['labels'].astype(str)[_rq['lp'][_rsc].argmax(1)] == _ry[_rqi[_rsc]]).mean()), 4) if _rsc.any() else None
            _rref['stand_in_acc_on_selected'] = round(float((np.array(_rlab)[_rL[_rqi].argmax(1)] == _ry[_rqi]).mean()), 4)
            _rsh.copy('/kaggle/temp/q38r_lp.npz', _rdir / 'q38r_lp.npz')
        except Exception as _e:
            _rref['note'] = repr(_e)[:200]
        try:
            _rref['gpus'] = _rsp.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout.strip().splitlines()
        except Exception:
            _rref['gpus'] = None
        _rref['disk_free_gb'] = {_d: round(_rsh.disk_usage(_d).free / 2 ** 30, 1) for _d in ('/kaggle/tmp', '/kaggle/temp', '/tmp', '/kaggle/working') if os.path.isdir(_d)}
        _rn = int(Q38R_REH['n']); _rs = int(_rp.get('rows_scored') or 0)
        _rg = {'1_scored_gt_0': _rs > 0 and _rp.get('status') == 'used', '2_cover_ge_0.10': _rs / _rn >= 0.10,
               '3_bnb_import_reader_env': _rb_reader.get('rc') == 0,
               '4_rows_out_eq_in': _rrows['rows_in'] == _rrows['rows_out'] == _rn and _rrows['same_ids'] and _rrows['unique']}
        _rtimes = dict(cells_3_26_s=round(Q38R_REH['t_r1'] - Q38R_REH['t_r0'], 1), stand_in_s=round(Q38R_REH['t_r2'] - Q38R_REH['t_r1'], 1),
                       cells_28_29_s=round(Q38R_REH['t_r3'] - Q38R_REH['t_r2'], 1), q38r_minutes=_rp.get('minutes'),
                       reader_load_s=_rp.get('reader_load_s'), reader_score=_rp.get('reader_score'))
        _rrep = dict(card='v21-H83', design='3edca8a', n=_rn, elapsed_h=Q38R_REH['elapsed_h'], stand_in=Q38R_REH.get('stand_in'), q38r_proof=_rp,
                     bnb_import=dict(main_env=_rb_main, reader_env=_rb_reader), rows=_rrows, times=_rtimes, ref=_rref, gates=_rg,
                     verdict='PASS' if all(_rg.values()) else 'FAIL')
        (_rdir / 'report.json').write_text(_rj.dumps(_rrep, indent=1, default=str))
        print(_rj.dumps(_rrep, indent=1, default=str), flush=True)
        print(f"Q38R REHEARSAL: scored_rows={_rs} cover={_rs / _rn:.3f} bnb_reader_rc={_rb_reader.get('rc')} bnb_main_rc={_rb_main.get('rc')} "
              f"rows_out={_rrows['rows_out']}/{_rrows['rows_in']} verdict={_rrep['verdict']}", flush=True)
    except Exception as _rx:
        print('Q38R REHEARSAL record failed:', repr(_rx)[:300], flush=True)
    finally:
        DATA = next(_r for _r in ('/kaggle/input/competitions/name-that-llm', '/kaggle/input/name-that-llm') if (_rP(_r) / 'train.csv').is_file())
        os.environ.pop('NTL_REHEARSAL_DATA', None)
        V1_REHEARSAL = False
        NB_T0 = Q38R_REH.get('nb_t0_real', NB_T0)
        FAST_COMMIT = True
        pd.DataFrame({'id': pd.read_csv(V1_TEST_CSV).id, 'model': 'gpt-5.5'}).to_parquet(OUT, index=False)
        print('== H83 REHEARSAL REPORT ==', flush=True)
'''

C9_OLD = "    V1_REHEARSAL_N = 0\n"
C9_NEW = "    V1_REHEARSAL_N = globals().get('Q38R_REHEARSAL_N', 0)   # ours v21-H83: the R88 rehearsal switch (cell after cell 2)\n"


def new_cell(src):
    return dict(cell_type='code', execution_count=None, metadata={}, outputs=[], source=src.splitlines(keepends=True))


def build():
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    check('Av734q38b (H76) sha', sha(BASE_NB) == SHA_BASE, sha(BASE_NB)[:12])
    nb = json.loads(BASE_NB.read_text(encoding='utf-8')); src = lambda c: ''.join(c['source'])
    cells = [json.loads(json.dumps(c)) for c in nb['cells']]
    assert src(cells[2]).startswith('from pathlib import Path\nimport os\nimport pandas as pd\n\nDATA = next(')
    assert src(cells[27]).startswith("if not FAST_COMMIT:\n    TRPRE = next(") and src(cells[28]).startswith('if not FAST_COMMIT:\n    submission = pd.read_parquet(OUT)')
    assert src(cells[29]).startswith('if not FAST_COMMIT:\n    # ---- ours v21-H37: q38r')
    c9 = src(cells[9]); assert c9.count(C9_OLD) == 1; cells[9]['source'] = c9.replace(C9_OLD, C9_NEW).splitlines(keepends=True)
    out_cells = cells[:3] + [new_cell(R0)] + cells[3:27] + [new_cell(R1), cells[27], new_cell(R2), cells[28], cells[29], new_cell(R3)] + cells[30:]
    out = dict(nb); out['cells'] = out_cells
    # mapping: new index -> base index (None = new cell)
    m = list(range(3)) + [None] + list(range(3, 27)) + [None, 27, None, 28, 29, None] + list(range(30, len(cells)))
    assert len(m) == len(out_cells)
    same = [i for i, j in enumerate(m) if j is not None and out_cells[i] == nb['cells'][j]]
    changed = [j for i, j in enumerate(m) if j is not None and out_cells[i] != nb['cells'][j]]
    check('base cells changed = cell 9 only (one line), all others byte for byte', changed == [9] and len(same) == len(nb['cells']) - 1, changed)
    d9 = [l for l in src(out_cells[m.index(9)]).splitlines() if l not in src(nb['cells'][9]).splitlines()]
    check('cell 9 diff = the V1_REHEARSAL_N line', len(d9) == 1 and 'Q38R_REHEARSAL_N' in d9[0], d9)
    check('cells 28 · 29 (q38r) byte for byte', out_cells[m.index(28)] == nb['cells'][28] and out_cells[m.index(29)] == nb['cells'][29])
    check('new cells at 3 · 28 · 30 · 33 (R0 · R1 · R2 · R3)', [i for i, j in enumerate(m) if j is None] == [3, 28, 30, 33])
    check('notebook metadata kept', out['metadata'] == nb['metadata'])
    for i, c in enumerate(out_cells):
        s = src(c)
        if c['cell_type'] == 'code' and not s.startswith('%%'):
            compile(s, f'cell{i}', 'exec')
    check('all code cells compile', True)
    dst = HERE / 'kernel_rehearsal'; dst.mkdir(exist_ok=True)
    meta = json.loads((BASE_DIR / 'kernel-metadata.json').read_text()); meta.update(id=f'blkbeansoymilk/{SLUG}', title=SLUG, code_file=f'{SLUG}.ipynb')
    n_in = len(meta['dataset_sources']) + len(meta['kernel_sources']) + len(meta['model_sources']) + len(meta['competition_sources'])
    check('inputs = 49 (Av734q38b unchanged), private, T4 machine shape', n_in == 49 and meta['is_private'] is True and meta['machine_shape'] == 'NvidiaTeslaT4', n_in)
    for f in dst.glob('*.ipynb'):
        f.unlink()
    p = dst / f'{SLUG}.ipynb'; p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    (dst / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    nsha = sha(p); print('wrote', p.relative_to(ROOT), 'sha', nsha[:12])
    req = dict(requester_name='T1 v21-H83', requester_dispatch='ctx_d7dae7dfc1aa', kind='kaggle_kernel', job_id='v21_h83_rehearsal',
               title=(f'v21-H83 R88 리허설(T4x2, GPU ≤ 0.8h, 제출 없음): Av734q38b + 스위치 — train {N_REH}행이 test 자리, 셀 9 준비 · 셀 29 q38r 채점 길'
                      f'(경과 {ELAPSED_H}h, 바퀴 · 판독기 env · anytime 가드), S10 대역. 문턱 scored>0 · 덮개≥0.10 · bnb import · 출력 행=입력 행 (design 3edca8a)'),
               kernel_dir='analysis_v21/H83_q38brehearsal/kernel_rehearsal', download_dir='out/v21/H83/kernel_out',
               outputs=['out/v21/H83/kernel_out/q38r_rehearsal/report.json', 'out/v21/H83/kernel_out/variant-proof.json'],
               done_marker='== H83 REHEARSAL REPORT ==', timeout_h=1.0)
    (HERE / 'req').mkdir(exist_ok=True); (HERE / 'req/rehearsal.json').write_text(json.dumps(req, ensure_ascii=False, indent=2) + '\n')
    sys.path.insert(0, str(ROOT / 'tools/exp_queue')); import expq
    errs = expq.validate(req, expq.Config(repo_root=str(ROOT)))[0]
    check('expq.validate 0 errors', not errs, errs)
    json.dump(dict(base=str(BASE_NB.relative_to(ROOT)), base_sha=SHA_BASE, ipynb_sha256=nsha, slug=SLUG, n=N_REH, elapsed_h=ELAPSED_H,
                   new_cells=[3, 28, 30, 33], changed_base_cells=[9], inputs=n_in), open(HERE / 'build_h83.json', 'w'), indent=1)
    print('== MAKE H83', 'PASS' if ok else 'FAIL', '==')


if __name__ == '__main__':
    build()
