"""v22-H6 build (design 2dd013d): Avkirkimi69 = Avkir (kirilltym V27 bytes, sha af2b6d0aad7b) with one changed cell, the Kimi door
(cell 71: kimi_plan.PROBE_SECONDS 3,000 -> 2,180 s, so 2,180-4,000 s left runs Kimi to layer 69, probe only), and its R88 rehearsal
(Avkirkimi69 + the v21-H84 rehearsal cells, the Kimi cells R4'/R5' rewritten so Kimi runs for real at the H84 clock).

  Avkirkimi69 (kernel_Avkirkimi69): 91 Avkir cells byte for byte + cell 71 with lines added (no original line removed); inputs = Avkir 35
  rehearsal (kernel_rehearsal): the 92 Avkirkimi69 cells byte for byte + R0-R3 (v21-H84 bytes; R0 design tag + h6_ledger source),
    R4' (Kimi clock fixed at v21-H84 e_kimi 7.877 h, apply_vote recorder), R5' (Kimi record, scoring Kimi estimate, CLM gate 78 min),
    R6' (H84 R6 + ATLAS pools with / without Kimi, ATLAS gate 82 min), R7' (ATLAS record, ledger, gates 1-5, report, commit tail).
    H84_REHEARSAL_N = 0 -> Avkirkimi69.

    .venv/bin/python -I analysis_v22/H6_avkirkimi69/make_h6.py | tee analysis_v22/H6_avkirkimi69/logs/make_h6.log
"""
import hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; HERE = ROOT / 'analysis_v22/H6_avkirkimi69'
BASE_DIR = ROOT / 'analysis_v21/H41_kirilltym/kernel_Avkir'; BASE_NB = BASE_DIR / 'ntl-v21-h41-avkir.ipynb'
SHA_BASE = 'af2b6d0aad7b0f1550d10c098270b0db0ff7fee8c303f58d8f5d7522511992c4'
H84_NB = ROOT / 'analysis_v21/H84_avkirrehearsal/kernel_rehearsal/ntl-v21-h84-avkirrehearsal.ipynb'
SHA_H84 = 'c71d1e3ff0fb400370f6f9c02dc86cb19ec30dcd368eb1a217455786dcea2d08'
SLUG_SUB = 'ntl-v22-h6-avkirkimi69'
SLUG_REH = sys.argv[1] if len(sys.argv) > 1 else 'ntl-v22-h6-avkirkimi69rehearsal'
DESIGN = '2dd013d'
ok = True


def check(name, cond, info=''):
    global ok; ok &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name + (f'  [{info}]' if info else ''), flush=True)


ANCHOR71 = '        from kimi_apply import run as run_kimi\n'
DOOR = '''        # ours v22-H6 (one step, R94): Kimi's probe-only door from our measurement instead of the author's 3,000 s.
        # v22-H5 timed this Kimi-K3 INT3 read on T4x2 to layer 69: 2,033 s (+-30) for 137,828 positions, above this worker's
        # 104,000-position cap; 120 s more for the worker start -> 2,180 s. With 2,180-4,000 s left the worker stops after layer 69
        # (probe only). The 4,000 s full door, the 30-minute reserve and the worker deadline stay: late or failed, OUT is unchanged.
        import kimi_plan as _k69

        _k69.PROBE_SECONDS = KIMI_L69_DOOR_S = 2_180
'''

R4 = '''if H84_ACTIVE:
    # ours v22-H6: sibling cell done; Kimi at the scoring clock of the v21-H84 node (fixed: e_kimi 7.877 h, 2,242 s left) so the
    # layer-69 door of cell 71 (Avkirkimi69 bytes) opens and Kimi runs for real on the rehearsal queue. This node's own projection
    # is recorded. A recorder around kimi_apply.apply_vote keeps what the worker returned (rehearsal only; the original runs as is).
    import importlib as _h6il, shutil as _h6sh
    (_h4P.cwd() / 'h6_ledger.py').write_text(H6_LEDGER_SRC)
    import h6_ledger as H6L; _h6il.reload(H6L)
    H84['t_r4'] = _h4t.time(); H84['stages']['sibling_s'] = round(H84['t_r4'] - H84['t_r3'], 1)
    H84['e_kimi_node_s'] = H84['e_after_v1_s'] + H84['stages']['sibling_s']
    H84['kimi_gate_node'] = H6L.kimi_full(H84['e_kimi_node_s'], H6L.KIMI_POS_CAP)
    _e = H6L.H84_E_KIMI_S
    _left = 9 * 3600 - 1800 - _e
    _g = dict(seconds=round(_left), open=_left >= H6L.DOOR_L69, full_time=_left >= H6L.DOOR_FULL, need_probe=H6L.DOOR_L69,
              need_full=H6L.DOOR_FULL, clock='fixed: v21-H84 e_kimi (S10 6.70 h on the H84 node)')
    try:
        import kimi_plan as _h4kp
        _cur = np.array([labels.index(n) for n in pd.read_parquet(OUT).model])
        _sc, _lk = _h4kp.decision_scores(refined_lp, base_lp, labels, _post if _report.get("status") == "applied" else None)
        _fr = pd.read_csv(V1_TEST_CSV, dtype={"id": str}); _fr["text"] = _fr.text.fillna("").astype(str)
        _ref = _h4kp.load_reference(_h4P("/kaggle/temp/v1-work/kimi_reference.npz"), _fr)
        _q, _pair = _h4kp.candidates(_sc, labels, _cur, _lk, _ref)
        _g.update(queue_rows=int(len(_q)), queue_paired=int(np.asarray(_pair)[_q].sum()) if len(_q) else 0, locked=int(_lk.sum()),
                  queue_min=24)
    except Exception as _x:
        _g.update(queue_error=repr(_x)[:200])
    H84['guards']['kimi'] = dict(H84['guards'].get('kimi', {}), **_g)
    H84['kimi_saved_use'] = USE_KIMI
    _h6sh.copyfile(OUT, '/kaggle/temp/h6_before_kimi.parquet')
    import kimi_apply as _h6ka
    _h6_orig_vote = getattr(_h6ka, '_h6_orig_vote', _h6ka.apply_vote); _h6ka._h6_orig_vote = _h6_orig_vote

    def _h6_vote(path, frame, labels_, scores, locked, previous, reference):
        _rec = dict(called=True)
        try:
            with np.load(path, allow_pickle=False) as _z:
                _pr = _z['probe']
                _rec.update(rows=int(len(_z['rows'])), probe_finite=bool(np.isfinite(_pr).all()), contrast=int(np.asarray(_z['contrast']).sum()),
                            probe_abs_max=round(float(np.abs(_pr).max()), 3) if _pr.size else None)
            H84_DIR.mkdir(parents=True, exist_ok=True); _h6sh.copyfile(path, H84_DIR / 'kimi_result.npz')
        except Exception as _x:
            _rec['error'] = repr(_x)[:200]
        H84['kimi_worker'] = _rec
        try:
            _res = _h6_orig_vote(path, frame, labels_, scores, locked, previous, reference)
            _rec['vote'] = 'ok'
            return _res
        except Exception as _x:
            _rec['vote'] = repr(_x)[:200]
            raise
    _h6ka.apply_vote = _h6_vote
    print('H6 Kimi gate (fixed H84 clock):', json.dumps(_g), '| this node:', json.dumps(H84['kimi_gate_node']), flush=True)
    _h84_clock(_e, 'kimi')
    H84['e_kimi_s'] = _e
    H84['t_kimi0'] = _h4t.time()
    _h84_dump()
'''

R5 = '''if H84_ACTIVE:
    # ours v22-H6: Kimi cell done; record, the scoring Kimi estimate (T_reh + slope x positions), CLM gate at the scoring clock
    H84['t_r5'] = _h4t.time()
    _kr = dict(globals().get('kimi_report') or {})
    H84['stages']['kimi'] = dict(_kr, real_s=round(H84['t_r5'] - H84['t_kimi0'], 1),
                                 door_in_cell=getattr(sys.modules.get('kimi_plan'), 'PROBE_SECONDS', None))
    __import__('shutil').copyfile(OUT, '/kaggle/temp/h6_after_kimi.parquet')
    _kw = H84.get('kimi_worker') or {}
    _preh = None
    try:
        import kimi_plan as _h6kp, kimi_reader as _h6kr
        _roots = _h6kp.verify_inputs(_h4P('/kaggle/input'))[0]
        _tok = _h6kr.Tok(_roots[0] / 'tiktoken.model')
        with np.load(H84_DIR / 'kimi_result.npz', allow_pickle=False) as _z:
            _rr = _z['rows']
        _fr = pd.read_csv(V1_TEST_CSV, dtype={'id': str}); _fr['text'] = _fr.text.fillna('').astype(str)
        _preh = int(sum(len(_tok.encode(_fr.text.iloc[int(i)])[:512]) + 1 for i in _rr))
    except Exception as _x:
        H84['notes'].append('P_reh from the Kimi tokenizer failed: ' + repr(_x)[:150])
        if _kw.get('rows'):
            _preh = int(_kw['rows'] * H6L.TOK_PER_ROW)
    _treh = _kr.get('seconds') or (H84['t_r5'] - H84['t_kimi0'])
    H84['kimi_m'] = dict(seconds=round(float(_treh), 1), positions=_preh, rows=_kw.get('rows'), queue_rows=H84['guards']['kimi'].get('queue_rows'))
    _P = H6L.positions(H84['guards']['kimi'].get('queue_rows') or 50, H84_REHEARSAL_N, _preh)
    H84['kimi_full'] = {k: H6L.kimi_full(H84['e_kimi_s'], v, float(_treh) if _preh else None, _preh) for k, v in _P.items()}
    _ks = H84['kimi_full']['cap']['seconds'] if H84['guards']['kimi']['open'] else 0.0
    _e = H84['e_kimi_s'] + _ks
    H84['guards']['clm'] = dict(left_s=round(9 * 3600 - 300 - _e), need=1200, kimi_s_assumed=_ks)
    H84['clm_skipped_budget'] = (_h4t.time() - H84['t_r0']) > 78 * 60
    if H84['clm_skipped_budget']:
        FAST_COMMIT = True
        H84['notes'].append('CLM not run: rehearsal real time past 78 min')
    print('H6 Kimi rehearsal:', json.dumps(H84['stages']['kimi'], default=str), '| worker:', json.dumps(_kw), flush=True)
    print('H6 Kimi scoring estimate:', json.dumps(H84['kimi_full']), '| CLM gate:', json.dumps(H84['guards']['clm']), flush=True)
    _h84_clock(_e, 'clm')
    H84['e_clm_s'] = _e
    _h84_dump()
'''

R6_POOL = '''    try:
        # ours v22-H6: ATLAS queue sizes with Kimi (now) and without it (rows Kimi changed set back, keep_kimi False); same inputs as duel_apply
        import atlas_rules as _h6ar, kimi_plan as _h6kp2
        _fr = pd.read_csv(V1_TEST_CSV, dtype={'id': str}); _fr['text'] = _fr.text.fillna('').astype(str)
        _lg, _lk = _h6kp2.decision_scores(refined_lp, base_lp, labels, _post if _report.get('status') == 'applied' else None)
        _ix = lambda f: np.array([labels.index(n) for n in pd.read_parquet(f).model])
        _cb, _ca, _cn = _ix('/kaggle/temp/h6_before_kimi.parquet'), _ix('/kaggle/temp/h6_after_kimi.parquet'), _ix(OUT)
        _back = (_cb != _ca) & (_ca == _cn)
        _cno = _cn.copy(); _cno[_back] = _cb[_back]
        _kk = (globals().get('kimi_report') or {}).get('status') == 'applied'
        H84['atlas_pool'] = dict(n_noK=int(len(_h6ar.request(_fr, _lg, _cno, _lk, labels, False)[0])),
                                 n_K=int(len(_h6ar.request(_fr, _lg, _cn, _lk, labels, _kk)[0])), keep_kimi=_kk,
                                 kimi_changed=int((_cb != _ca).sum()), clm_changed=int((_ca != _cn).sum()))
    except Exception as _x:
        H84['atlas_pool'] = dict(error=repr(_x)[:200])
    print('H6 ATLAS pools:', json.dumps(H84['atlas_pool']), flush=True)
'''

R7_HEAD = '''if H84_ACTIVE:
    # ours v22-H6 (v21-H84 R7 form): ATLAS done; scoring ledger with our Kimi door; gates 1-5 (design 2dd013d 4); report; then back
    # to the commit's short path (3 public rows)
    FAST_COMMIT = False
    H84['t_r7'] = _h4t.time()
    _ar = dict(globals().get('atlas_report') or {})
    H84['stages']['atlas'] = dict(_ar, real_s=round(H84['t_r7'] - H84['t_r6'], 1))
    _load = None
    if _ar.get('status') == 'applied' and (_h4t.time() - H84['t_r0']) < 86 * 60:
        try:
            _p = subprocess.run([sys.executable, '-c', 'import sys,time; sys.path.insert(0, "."); from pathlib import Path; '
                                 'import duel_apply, atlas_duel; b, a = duel_apply.folders(Path("/kaggle/input")); t = time.monotonic(); '
                                 'atlas_duel.load(b, a, "cuda:0"); print("H84_ATLAS_LOAD", time.monotonic() - t)'],
                                capture_output=True, text=True, timeout=300, cwd=str(_h4P.cwd()))
            _hit = [l for l in _p.stdout.splitlines() if l.startswith('H84_ATLAS_LOAD')]
            _load = float(_hit[-1].split()[1]) if _hit else None
            H84['stages']['atlas']['load_probe'] = dict(rc=_p.returncode, load_s=_load, err=_p.stderr[-300:] if _p.returncode else '')
        except Exception as _x:
            H84['stages']['atlas']['load_probe'] = dict(error=repr(_x)[:200])
    _atlas_m = dict(read=_ar.get('read'), positions=_ar.get('positions'), seconds=_ar.get('seconds'), load_s=_load) if _ar.get('read') else {}
    H84['atlas_m'] = _atlas_m
    H84['atlas_full'] = H84L.atlas_full(H84['e_atlas_s'], _atlas_m, H84_REHEARSAL_N)
    H84['end_clock_h'] = round((H84['e_atlas_s'] + (H84['atlas_full'].get('seconds') or 0.0)) / 3600, 3)
    _km = H84.get('kimi_m') or {}
    _treh, _preh = (_km.get('seconds'), _km.get('positions')) if _km.get('positions') else (None, None)
    _P = H6L.positions(H84['guards']['kimi'].get('queue_rows') or 50, H84_REHEARSAL_N, _preh)
    _led = lambda s, v: H6L.ledger(s, H84['v1m'], H84['stages']['sibling_s'], H84['clm_m'], _atlas_m, H84_REHEARSAL_N, H84L, v, _treh, _preh)
    H84['ledger_s10_proj'] = {k: _led(H84['s10_proj_h'], v) for k, v in _P.items()}
    H84['ledger_sweep'] = [dict(scaled=_led(_s, _P['scaled']), cap=_led(_s, _P['cap'])) for _s in (5.5, 6.0, 6.25, 6.5, 6.6, 6.7, 6.72, 7.0)] \\
        if H84['v1m']['requested'] else []
    H84['s10_open_max_node'] = H6L.s10_open_max(H84['v1m'], H84['stages']['sibling_s'], H84L)
    _final = pd.read_parquet(OUT)
    _st = H84['stages']
    _kw = H84.get('kimi_worker') or {}
    _kr = _st['kimi']
    _pool = H84.get('atlas_pool') or {}
    _ks = H84['kimi_full']['scaled']
    H84['submit_line'] = dict(scaled_need_s=_ks.get('need_s'), left_s=_ks.get('left_s'),
                              ok=_ks.get('need_s') is not None and _ks['need_s'] + 60 <= _ks['left_s'],
                              cap_need_s=H84['kimi_full']['cap'].get('need_s'))
    _c = {'1_kimi_open_scored': bool(H84['guards']['kimi'].get('open')) and (_kw.get('rows') or 0) > 0 and bool(_kw.get('probe_finite'))
                                and (_kr.get('status') == 'applied' or 'Too many changes' in str(_kr.get('reason', ''))),
          '2_v1_rows_ge_h84': _st['v1']['status'] == 'applied' and (_st['v1']['int4_rows'] or 0) >= 240 and (_st['v1']['flash_rows'] or 0) >= 240,
          '3_atlas_pool_read': (_pool.get('n_noK') or 0) >= 59 and (
              (_ar.get('status') == 'applied' and _ar.get('read') == _pool.get('n_K'))
              or ((_pool.get('n_K') or 0) < 48 and 'Too few close pairs' in str(_ar.get('reason', '')))),
          '4_rows_out_eq_in': len(_final) == H84_REHEARSAL_N and _final.id.astype(str).tolist() == H84_STANDIN['ids'].tolist() and bool(_final.id.is_unique),
          '5_end_lt_8_9h': H84['end_clock_h'] < 8.9}
    H84['checks'] = _c
    H84['verdict'] = 'PASS' if all(_c.values()) else 'FAIL'
    H84['real_total_min'] = round((_h4t.time() - H84['t_r0']) / 60, 1)
    try:
        _tr = pd.read_csv(os.path.join(DATA, 'train.csv'), dtype={'id': str}).set_index('id')
        _y = _tr.loc[_final.id.astype(str), 'model'].astype(str).values
        _b4 = pd.read_parquet('/kaggle/temp/h6_before_kimi.parquet'); _af = pd.read_parquet('/kaggle/temp/h6_after_kimi.parquet')
        H84['ref_in_sample'] = dict(acc_before_kimi=round(float((_b4.model.values == _y).mean()), 4), acc_after_kimi=round(float((_af.model.values == _y).mean()), 4),
                                    acc_final=round(float((_final.model.values == _y).mean()), 4))
    except Exception as _x:
        H84['ref_in_sample'] = dict(error=repr(_x)[:200])
    try:
        _du = {d: round(__import__('shutil').disk_usage(d).free / 1e9, 1) for d in ('/kaggle/tmp', '/kaggle/temp', '/kaggle/working', '/tmp') if os.path.isdir(d)}
        _gpu = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], capture_output=True, text=True, timeout=60).stdout.strip().splitlines()
    except Exception as _x:
        _du, _gpu = {}, [repr(_x)[:100]]
    H84['env'] = dict(disk_free_gb=_du, gpu=_gpu)
    H84['line'] = (f"H6 REHEARSAL: kimi={_kr.get('status')} reason={str(_kr.get('reason', ''))[:80]!r} scored_rows={_kw.get('rows')} "
                   f"probe_finite={_kw.get('probe_finite')} T_reh={_km.get('seconds')} s P_reh={_km.get('positions')} | "
                   f"v1={_st['v1']['status']} int4_rows={_st['v1']['int4_rows']} flash_rows={_st['v1']['flash_rows']} | clm={_st['clm']['status']} | "
                   f"atlas={_ar.get('status')} read={_ar.get('read')} pool noK={_pool.get('n_noK')} K={_pool.get('n_K')} | rows_out={len(_final)}/{H84_REHEARSAL_N} | "
                   f"end_clock={H84['end_clock_h']} h | scoring Kimi scaled need {_ks.get('need_s')} / left {_ks.get('left_s')} s, cap need "
                   f"{H84['kimi_full']['cap'].get('need_s')} s | this node door S10 <= {H84['s10_open_max_node']} h | verdict={H84['verdict']}")
    _h84_dump(final=True)
    print(json.dumps({k: v for k, v in H84.items() if k not in ('ledger_sweep',)}, indent=1, default=str), flush=True)
    for _r in H84['ledger_sweep']:
        _a, _b = _r['scaled'], _r['cap']
        print('H6 ledger', json.dumps(dict(s10_h=_a['s10_h'], v1_end_h=_a['v1_end_h'], v1_rows=_a['v1'].get('flash_rows'), kimi_left=_a['kimi']['left_s'],
                                           kimi_scaled=_a['kimi']['status'], kimi_cap=_b['kimi']['status'], clm=_a['clm']['status'],
                                           atlas=_a['atlas']['status'], atlas_cover=_a['atlas'].get('cover'), end_h=[_a['end_h'], _b['end_h']])), flush=True)
    print(H84['line'], flush=True)
    print('== H6 REHEARSAL REPORT ==', flush=True)
'''


def cell(src):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': src.splitlines(keepends=True)}


def write(nb, meta, slug, out_dir):
    out_dir.mkdir(exist_ok=True)
    meta = dict(meta, id=f'blkbeansoymilk/{slug}', title=slug, code_file=f'{slug}.ipynb')
    (out_dir / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    body = json.dumps(nb, indent=1, ensure_ascii=False) + '\n'
    (out_dir / f'{slug}.ipynb').write_text(body)
    sha = hashlib.sha256(body.encode()).hexdigest()
    print('ipynb', out_dir / f'{slug}.ipynb', 'sha', sha[:12], 'cells', len(nb['cells']))
    return sha


# ---------------- Avkirkimi69 ----------------
raw = BASE_NB.read_bytes(); check('base sha', hashlib.sha256(raw).hexdigest() == SHA_BASE, hashlib.sha256(raw).hexdigest()[:12])
nb = json.loads(raw); base = nb['cells']; check('base 92 cells', len(base) == 92)
src = lambda i: ''.join(base[i]['source'])
s71 = src(71)
check('anchors', s71.count(ANCHOR71) == 1 and 'run_kimi(' in s71 and 'PROBE_SECONDS = 3_000' in src(48) and 'if seconds < plan.PROBE_SECONDS:' in src(70)
      and 'full = int(compare.sum()) >= 24 and seconds >= plan.FULL_SECONDS' in src(68) and 'layers=None if final else plan.PROBE_LAYER + 1' in src(68)
      and 'import kimi_plan as plan' in src(70) and 'compare_final_pairs' in src(86) and src(88).startswith('result = validate_submission(OUT)'))
n71 = s71.replace(ANCHOR71, ANCHOR71 + DOOR)
old_lines, new_lines = s71.splitlines(), n71.splitlines()
_k = old_lines.index(ANCHOR71.rstrip('\n')) + 1
check('cell 71: only lines added (the door block after the import), every original line kept in order',
      new_lines == old_lines[:_k] + DOOR.splitlines() + old_lines[_k:], f'+{len(new_lines) - len(old_lines)} lines')
try:
    compile(n71, 'cell71', 'exec'); check('cell 71 compiles', True)
except SyntaxError as e:
    check('cell 71 compiles', False, repr(e))
c71 = dict(base[71], source=n71.splitlines(keepends=True))
cells = [c71 if i == 71 else c for i, c in enumerate(base)]
check('91 base cells byte-identical, same order (all but 71)', all(json.dumps(cells[i], sort_keys=True) == json.dumps(base[i], sort_keys=True) for i in range(92) if i != 71)
      and json.dumps(cells[71], sort_keys=True) != json.dumps(base[71], sort_keys=True))
check('cell 71 keeps its metadata / type', {k: v for k, v in c71.items() if k != 'source'} == {k: v for k, v in base[71].items() if k != 'source'})
nbk = dict(nb, cells=cells)
check('ipynb metadata kept', nbk['metadata'] == json.loads(raw)['metadata'])
meta0 = json.loads((BASE_DIR / 'kernel-metadata.json').read_text())
check('inputs = Avkir 35, metadata same but id / title / code_file',
      sum(len(meta0[k]) for k in ('dataset_sources', 'kernel_sources', 'model_sources', 'competition_sources')) == 35)
sha_sub = write(nbk, meta0, SLUG_SUB, HERE / 'kernel_Avkirkimi69')
mk = json.loads((HERE / 'kernel_Avkirkimi69/kernel-metadata.json').read_text())
check('written metadata diff = id/title/code_file', {k: v for k, v in mk.items() if k not in ('id', 'title', 'code_file')}
      == {k: v for k, v in meta0.items() if k not in ('id', 'title', 'code_file')})
check('kimi model + probe dataset attached', any('kimi-k3-int3-t4' in m for m in meta0['model_sources'])
      and 'siddhantrajhans/name-that-llm-pipeline-weights' in meta0['dataset_sources'], meta0['model_sources'][:3])

# ---------------- rehearsal ----------------
rawh = H84_NB.read_bytes(); check('H84 rehearsal sha', hashlib.sha256(rawh).hexdigest() == SHA_H84, hashlib.sha256(rawh).hexdigest()[:12])
h84 = [''.join(c['source']) for c in json.loads(rawh)['cells']]
pat = dict(R0='H84_REHEARSAL_N = 600', R1='cell R2 writes a stand-in', R2='S10 stand-in = our proxy B', R3='V1 (cells 59-61, bytes as is)',
           R4='Kimi gate at the scoring clock. Closed', R5='Kimi cell done; CLM gate', R6='CLM done; its numbers', R7='ATLAS done; scoring ledger')
RH = {k: next(s for s in h84 if p in s) for k, p in pat.items()}
check('H84 R0-R7 found', len(RH) == 8)
R0 = RH['R0'].replace("design='67e0e8a'", f"design='{DESIGN} (v22-H6; R cells of v21-H84 67e0e8a)'")
H6_LEDGER_SRC = (HERE / 'h6_ledger.py').read_text()
R0 = R0.replace("H84_DIR = _h4P('/kaggle/working/h84_rehearsal')",
                "H84_DIR = _h4P('/kaggle/working/h84_rehearsal')\nH6_LEDGER_SRC = " + repr(H6_LEDGER_SRC))
check('R0 patched (design tag, ledger source)', R0.count('H6_LEDGER_SRC = ') == 1 and f"design='{DESIGN}" in R0)
R6o = RH['R6']
check('R6 anchors', R6o.count('66 * 60') == 1 and R6o.count('past 66 min') == 1 and R6o.count("    _h84_clock(_e, 'atlas')\n") == 1)
R6 = (R6o.replace('66 * 60', '82 * 60').replace('past 66 min', 'past 82 min')
      .replace("    _h84_clock(_e, 'atlas')\n", R6_POOL + "    _h84_clock(_e, 'atlas')\n")
      .replace('# ours v21-H84: CLM done;', '# ours v22-H6 (v21-H84 R6 + ATLAS pools, gate 82 min): CLM done;'))
TAIL = '    # back to the commit run' + RH['R7'].split('    # back to the commit run')[1]
check('R7 tail found', TAIL.count('FAST_COMMIT = True') == 1 and 'PUBLIC_RECORDS' in TAIL)
R7 = R7_HEAD + TAIL
q = nbk['cells']
BEFORE = {3: [R0], 33: [RH['R1']], 34: [RH['R2']], 62: [RH['R3']], 71: [R4], 74: [R5], 86: [R6], 87: [R7]}
rc = []
for i, c in enumerate(q):
    for s in BEFORE.get(i, []):
        rc.append(cell(s))
    rc.append(c)
newr = [c for c in rc if not any(c is x for x in q)]
check('8 R cells', len(newr) == 8, len(newr))
check('92 Avkirkimi69 cells byte-identical, same order', [json.dumps(c, sort_keys=True) for c in rc if any(c is x for x in q)]
      == [json.dumps(c, sort_keys=True) for c in q])
for k, c in enumerate(newr):
    try:
        compile(''.join(c['source']), f'R{k}', 'exec'); check(f'R cell {k} compiles', True)
    except SyntaxError as e:
        check(f'R cell {k} compiles', False, repr(e))
p = lambda c: next(j for j, x in enumerate(rc) if x is c)
order = [p(c) for c in newr]
exp = [p(q[3]) - 1, p(q[33]) - 1, p(q[34]) - 1, p(q[62]) - 1, p(q[71]) - 1, p(q[74]) - 1, p(q[86]) - 1, p(q[86]) + 1]
check('R positions (R0 after cell 2, R2 after 33, R3 after 61, R4 before 71, R5 before 74, R6 before 86, R7 after 86)', order == exp, (order, exp))
check('H84 R1-R3 bytes', [''.join(newr[i]['source']) for i in (1, 2, 3)] == [RH['R1'], RH['R2'], RH['R3']])
nbr = dict(nb, cells=rc)
sha_reh = write(nbr, meta0, SLUG_REH, HERE / ('kernel_rehearsal' if len(sys.argv) < 3 else sys.argv[2]))
build = dict(base=str(BASE_NB.relative_to(ROOT)), base_sha=SHA_BASE, design=DESIGN, avkirkimi69=dict(slug=SLUG_SUB, ipynb_sha256=sha_sub,
             changed_base_cells=[71], lines_added_71=len(DOOR.splitlines()), inputs=35, door_s=2180),
             rehearsal=dict(slug=SLUG_REH, ipynb_sha256=sha_reh, new_cells=order, n=600, s10_proj_h=6.70, kimi_clock_s=28357.9, from_h84=SHA_H84[:12]))
(HERE / 'build_h6.json').write_text(json.dumps(build, indent=1) + '\n')
print('== MAKE H6', 'PASS' if ok else 'FAIL', '==')
sys.exit(0 if ok else 1)
