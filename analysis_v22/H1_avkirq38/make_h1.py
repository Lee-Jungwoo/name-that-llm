"""v22-H1 build (design 2e8a2bd): Avkirq38 = Avkir (kirilltym V27 bytes, sha af2b6d0aad7b) + q38r as one step after ATLAS,
and its R88 rehearsal (Avkirq38 + the v21-H84 rehearsal cells, the ATLAS record split around the q38r cell).

  Avkirq38 (kernel_Avkirq38): 92 Avkir cells byte for byte + 3 new cells
    Q0 (after cell 2)  : commit only: q38r inputs (locate, full sha, 7 shards, >= 1 bitsandbytes wheel)
    Q1 (after cell 86) : q38r on the 25 % least-confident rows of Avkir's decision scores that no earlier pass corrected (R52)
    Q2 (after cell 88) : variant-proof.json with Q38R_PROOF
    inputs: Avkir 35 + blkbeansoymilk/ntl-v21-h37-q38r-ds
  rehearsal (kernel_rehearsal): the 95 Avkirq38 cells byte for byte + R0-R6 (v21-H84 bytes, design tag only) + R7a (ATLAS record,
    clock = scoring ATLAS end) + R7b (q38r record, gates, report, back to the commit short path). H84_REHEARSAL_N = 0 -> Avkirq38.

    .venv/bin/python -I analysis_v22/H1_avkirq38/make_h1.py | tee analysis_v22/H1_avkirq38/logs/make_h1.log
"""
import hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; HERE = ROOT / 'analysis_v22/H1_avkirq38'
sys.path.insert(0, str(ROOT / 'analysis_v21/H76_q38b'))
from q38b_common import BNB_SNIPPET_P75B  # noqa: E402

BASE_DIR = ROOT / 'analysis_v21/H41_kirilltym/kernel_Avkir'; BASE_NB = BASE_DIR / 'ntl-v21-h41-avkir.ipynb'
SHA_BASE = 'af2b6d0aad7b0f1550d10c098270b0db0ff7fee8c303f58d8f5d7522511992c4'
H84_NB = ROOT / 'analysis_v21/H84_avkirrehearsal/kernel_rehearsal/ntl-v21-h84-avkirrehearsal.ipynb'
SHA_H84 = 'c71d1e3ff0fb400370f6f9c02dc86cb19ec30dcd368eb1a217455786dcea2d08'
Q38R_DS = 'blkbeansoymilk/ntl-v21-h37-q38r-ds'
SLUG_SUB = 'ntl-v22-h1-avkirq38'
SLUG_REH = sys.argv[1] if len(sys.argv) > 1 else 'ntl-v22-h1-avkirq38rehearsal'
DESIGN = '2e8a2bd'
ok = True


def check(name, cond, info=''):
    global ok; ok &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name + (f'  [{info}]' if info else ''), flush=True)


Q0 = '''# ours v22-H1: the saved version takes Avkir's short path, so check here (commit only) that the q38r inputs the scoring rerun needs
# are attached: our q38r dataset (reader + adapter, sha), the lightningv08 NF4 base (7 shards) and a bitsandbytes wheel for the reader
if FAST_COMMIT:
    import glob as _q0g, hashlib as _q0h, importlib.util as _q0iu
    try:
        _q0rp = sorted(_q0g.glob('/kaggle/input/**/q38r_reader.py', recursive=True))[0]
        _q0spec = _q0iu.spec_from_file_location('q38r_reader', _q0rp); _q0mod = _q0iu.module_from_spec(_q0spec); _q0spec.loader.exec_module(_q0mod)
        _q0loc = _q0mod.locate('/kaggle/input')
        _q0sha = _q0h.sha256(open(_q0loc['full'], 'rb').read()).hexdigest()
        _q0whl = sorted(_q0g.glob('/kaggle/input/**/bitsandbytes-*.whl', recursive=True))
        print('Q38R commit check:', _q0rp, '| full sha ok', _q0sha == _q0mod.FULL_SHA, '| shards', [p.stat().st_size for p in _q0loc['shards']],
              '| bitsandbytes wheels', len(_q0whl), _q0whl[:1], flush=True)
        assert _q0sha == _q0mod.FULL_SHA and len(_q0loc['shards']) == 7 and _q0whl
    except Exception as _q0x:
        print('Q38R commit check FAIL', repr(_q0x)[:300], flush=True)
        raise
'''

Q1 = '''if not FAST_COMMIT:
    # ---- ours v22-H1: q38r (siddhantrajhans Qwen3.8-27B late reader, Apache-2.0; v21-H37/H76/H83) as one step after ATLAS, so every
    # earlier stage (S10, V1, sibling, Kimi, CLM, ATLAS) keeps its own time and rows. Rows: the 25 % least-confident of Avkir's decision
    # scores (kimi_plan.decision_scores, as Kimi and ATLAS read them) among rows no earlier pass corrected and not held by the GLM stage
    # (Kimi's queue rule). A row changes only to a non-GLM label its typography allows (kimi_plan.can_write). Anytime guard: runs if 200 rows
    # fit before 9 h - 600 s (ATLAS's end reserve); the reader stops 120 s before that. Any failure or lack of time leaves OUT as it was.
    import glob as _qg, json as _qj, math as _qm, subprocess as _qs, sys as _qsys, time as _qt
    Q38R_SHARE, Q38R_W, Q38R_CPROXY = 0.25, 1.2, 0.4119
    Q38R_CMAX = max(1.5 * Q38R_CPROXY, Q38R_CPROXY + 0.05)
    Q38R_EOS, Q38R_S_ROW, Q38R_LOAD_S = 248046, 0.7382, 204.5     # v21-H76: P75 (ntl-v21-h76-q38rp75, 2x T4 --rows path)
    Q38R_MIN_ROWS = 200                                          # v21-H76 anytime guard: run if this many rows fit
    Q38R_STOP_H = 9.0 - 600 / 3600                               # duel_apply.FINAL_RESERVE: the notebook's last 10 minutes
    Q38R_PROOF = dict(status='started', where='after ATLAS (v22-H1)')     # written into variant-proof.json (cell Q2)
    _q_t0 = _qt.time()
    _qtmp = Path(OUT).with_name('.q38r_candidate.parquet')
    try:
        import kimi_plan as _qkp
        _qlab = [str(c) for c in labels]
        _qframe = pd.read_csv(V1_TEST_CSV, dtype={'id': str}); _qframe['text'] = _qframe.text.fillna('').astype(str)
        _qprior = validate_submission(OUT)
        _qids = _qprior.id.astype(str).to_numpy()
        assert _qids.tolist() == _qframe.id.tolist()
        _qcur = np.array([_qlab.index(m) for m in _qprior.model])
        _qD, _qlock = _qkp.decision_scores(refined_lp, base_lp, _qlab, _post if _report.get('status') == 'applied' else None)
        _qD = np.asarray(_qD, dtype=np.float64); _qlock = np.asarray(_qlock, dtype=bool)
        assert _qD.shape == (len(_qids), 18) and np.isfinite(_qD).all() and _qlock.shape == (len(_qids),)
        _qfam = np.array([c.split('-')[0] for c in _qlab])
        _qa = _qD.argmax(1)
        _qelig = (~_qlock) & (_qcur == _qa) & (_qfam[_qa] != 'glm')
        _qsrt = np.sort(_qD, 1); _qgap = _qsrt[:, -1] - _qsrt[:, -2]
        _qe = np.flatnonzero(_qelig)
        _qsel = _qe[np.argsort(_qgap[_qe], kind='stable')[:int(_qm.ceil(Q38R_SHARE * len(_qids)))]]
        _qel = (_qt.time() - NB_T0) / 3600
        _qest = 1.1 * (Q38R_LOAD_S + min(len(_qsel), Q38R_MIN_ROWS) * Q38R_S_ROW) / 3600     # v21-H76: anytime
        _qest_all = 1.1 * (Q38R_LOAD_S + len(_qsel) * Q38R_S_ROW) / 3600
        Q38R_PROOF.update(rows_test=len(_qids), rows_eligible=int(_qelig.sum()), rows_locked=int(_qlock.sum()),
                          rows_corrected=int((_qcur != _qa).sum()), rows_selected=len(_qsel), elapsed_h=round(_qel, 4),
                          est_min_h=round(_qest, 4), est_all_h=round(_qest_all, 4), stop_h=round(Q38R_STOP_H, 4), s_row=Q38R_S_ROW, load_s=Q38R_LOAD_S)
        print(f'Q38R plan: {len(_qsel)}/{len(_qids)} rows ({int(_qelig.sum())} eligible), elapsed {_qel:.2f} h, estimate {Q38R_MIN_ROWS} rows '
              f'{_qest:.2f} h (all {_qest_all:.2f} h), stop {Q38R_STOP_H:.3f} h', flush=True)
        if _qel + _qest > Q38R_STOP_H:
            raise RuntimeError(f'not enough time ({_qel:.2f} + {_qest:.2f} > {Q38R_STOP_H:.3f} h)')
        assert len(_qsel) > 0, 'no eligible rows'
        _qrows = '/kaggle/temp/q38r_rows.csv'
        pd.DataFrame({'id': _qids[_qsel], 'text': _qframe.text.values[_qsel]}).to_csv(_qrows, index=False)
        _qreader = Q38R_READER if 'Q38R_READER' in globals() else sorted(_qg.glob('/kaggle/input/**/q38r_reader.py', recursive=True))[0]
        _qout = '/kaggle/temp/q38r_lp.npz'
        if os.path.exists(_qout):
            os.remove(_qout)
        _qdead = NB_T0 + Q38R_STOP_H * 3600 - 120
''' + BNB_SNIPPET_P75B + '''        _qcmd = [_qsys.executable, '-u', _qreader, '--rows', _qrows, '--out', _qout, '--deadline-epoch', repr(_qdead), '--eos', str(Q38R_EOS)]
        Q38R_PROOF['status'] = 'reader started'
        _qrc = _qs.run(_qcmd, timeout=max(30.0, NB_T0 + Q38R_STOP_H * 3600 - _qt.time()), env=_qenv).returncode
        Q38R_PROOF['reader_rc'] = _qrc
        assert _qrc == 0 and os.path.exists(_qout), f'reader exit {_qrc}'
        _qr = np.load(_qout, allow_pickle=False)
        assert _qr['ids'].astype(str).tolist() == _qids[_qsel].tolist()
        _qrl = _qr['labels'].astype(str).tolist(); _qlp = _qr['lp'][:, [_qrl.index(l) for l in _qlab]].astype(np.float64)
        _qsc = _qr['scored'].astype(bool) & np.isfinite(_qlp).all(1)
        _quse = _qsel[_qsc]
        Q38R_PROOF['rows_scored'] = int(_qsc.sum())
        try:
            _qrec = _qj.loads(str(_qr['rec'])); Q38R_PROOF.update(reader_load_s=_qrec.get('load_s'), reader_score=_qrec.get('score'))
        except Exception:
            pass
        assert len(_quse) > 0, 'no rows scored'

        def _qpick(w):
            _cand = (_qD[_quse] + w * _qlp[_qsc]).argmax(1)
            _okw = np.array([_qfam[c] != 'glm' and _qkp.can_write(_qlab[c], _qframe.text.iloc[i]) for c, i in zip(_cand, _quse)], dtype=bool)
            _p = _qcur.copy(); _p[_quse[_okw]] = _cand[_okw]
            return _p, int((~_okw & (_cand != _qcur[_quse])).sum())
        _qw = Q38R_W; _qP, _qblk = _qpick(_qw); _qc = float((_qP[_quse] != _qcur[_quse]).mean())
        if _qc > Q38R_CMAX:                                       # R54: one temperature step only
            print(f'Q38R R54 guard: changed share {_qc:.3f} > {Q38R_CMAX:.3f}, weight {_qw} -> {_qw / 2}', flush=True)
            _qw = _qw / 2; _qP, _qblk = _qpick(_qw); _qc = float((_qP[_quse] != _qcur[_quse]).mean())
        _qagree = float((_qlp[_qsc].argmax(1) == _qcur[_quse]).mean())
        _qsub = pd.DataFrame({'id': _qids, 'model': np.asarray(_qlab)[_qP]})
        _qsub.to_parquet(_qtmp, index=False)
        _qchk = validate_submission(_qtmp)
        assert _qchk.model.tolist() == _qsub.model.tolist() and int((_qchk.model.to_numpy() != _qprior.model.to_numpy()).sum()) == int((_qP != _qcur).sum())
        os.replace(_qtmp, OUT)
        Q38R_PROOF.update(status='used', weight=_qw, changed=int((_qP != _qcur).sum()), changed_share=round(_qc, 4), blocked=_qblk,
                          agree=round(_qagree, 4), minutes=round((_qt.time() - _q_t0) / 60, 2))
        print(f'Q38R used: rows {len(_quse)}/{len(_qsel)} scored, weight {_qw}, changed {int((_qP != _qcur).sum())} (share of scored {_qc:.3f}), '
              f'blocked {_qblk} (GLM / typography), q38r agrees with the current answer on {_qagree:.3f}, {(_qt.time() - _q_t0) / 60:.1f} min', flush=True)
    except Exception as _qx:
        Q38R_PROOF.update(status='skipped', reason=repr(_qx)[:300], minutes=round((_qt.time() - _q_t0) / 60, 2))
        print('Q38R SKIPPED:', repr(_qx)[:300], f'({(_qt.time() - _q_t0) / 60:.1f} min)', flush=True)
    finally:
        _qtmp.unlink(missing_ok=True)
'''

Q2 = '''# ours v22-H1: the q38r record next to the file Kaggle reads (a commit run says 'not run (FAST_COMMIT)')
import json as _q2j
Path('/kaggle/working/variant-proof.json').write_text(_q2j.dumps(dict(
    variant='avkir+q38r (v22-H1)', visible_preview=bool(FAST_COMMIT), rows=len(result), sha256=fingerprint,
    q38r=globals().get('Q38R_PROOF', 'not run (FAST_COMMIT)' if FAST_COMMIT else 'cell not reached')), default=str))
print('variant-proof q38r:', str(globals().get('Q38R_PROOF', 'not run (FAST_COMMIT)' if FAST_COMMIT else 'cell not reached'))[:300], flush=True)
'''

R7A = '''if H84_ACTIVE:
    # ours v22-H1 (v21-H84 R7, first half): ATLAS done; its numbers -> scoring ATLAS estimate -> clock = scoring ATLAS end, so the q38r
    # cell (bytes as in Avkirq38) sees the elapsed time the 4,053-row scoring run would have when it starts
    FAST_COMMIT = False
    H84['t_r7'] = _h4t.time()
    _ar = dict(globals().get('atlas_report') or {})
    H84['stages']['atlas'] = dict(_ar, real_s=round(H84['t_r7'] - H84['t_r6'], 1))
    _load = None
    if _ar.get('status') == 'applied' and (_h4t.time() - H84['t_r0']) < 64 * 60:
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
    (_h4P.cwd() / 'h1_ledger.py').write_text(H1_LEDGER_SRC)
    import h1_ledger as H1L; _h4il.reload(H1L)
    H84['e_q38r_s'] = H84['e_atlas_s'] + (H84['atlas_full'].get('seconds') or 0.0)
    H84['guards']['q38r'] = dict(start_h=round(H84['e_q38r_s'] / 3600, 4), stop_h=round(H1L.Q_STOP_H, 4),
                                 window_s=round(H1L.Q_STOP_H * 3600 - H84['e_q38r_s']))
    H84['q38r_skipped_budget'] = (_h4t.time() - H84['t_r0']) > 70 * 60
    if H84['q38r_skipped_budget']:
        FAST_COMMIT = True
        H84['notes'].append('q38r not run: rehearsal real time past 70 min')
    _shutil_h1 = __import__('shutil'); _shutil_h1.copyfile(OUT, '/kaggle/temp/h1_before_q38r.parquet')
    print('H1 ATLAS scoring estimate:', json.dumps(H84['atlas_full']), '| q38r window:', json.dumps(H84['guards']['q38r']), flush=True)
    _h84_clock(H84['e_q38r_s'], 'q38r')
    H84['t_q1'] = _h4t.time()
    _h84_dump()
'''

R7B = '''if H84_ACTIVE:
    # ours v22-H1 (v21-H84 R7, second half): q38r done; record, scoring q38r estimate, gates (design 2e8a2bd 4), report, then back
    # to the commit's short path (3 public rows)
    FAST_COMMIT = False
    H84['t_r7b'] = _h4t.time()
    _qp = dict(globals().get('Q38R_PROOF') or {})

    def _h1imp(env):
        try:
            _p = subprocess.run([sys.executable, '-c', 'import bitsandbytes as b; print(b.__version__)'], capture_output=True, text=True, env=env, timeout=300)
            return dict(rc=_p.returncode, out=_p.stdout.strip()[-80:], err=_p.stderr.strip()[-300:])
        except Exception as _e:
            return dict(rc=None, err=repr(_e)[:300])
    _bm = _h1imp(dict(os.environ))
    _br = _h1imp(globals()['_qenv']) if isinstance(globals().get('_qenv'), dict) else dict(rc=None, err='no reader env (Q1 stopped before its bitsandbytes lines)')
    _final = pd.read_parquet(OUT)
    _before = pd.read_parquet('/kaggle/temp/h1_before_q38r.parquet')
    _tr = pd.read_csv(os.path.join(DATA, 'train.csv'), dtype={'id': str}).set_index('id')
    _y = _tr.loc[_final.id.astype(str), 'model'].astype(str).values
    _ref = dict(acc_before_q38r=round(float((_before.model.values == _y).mean()), 4), acc_after_q38r=round(float((_final.model.values == _y).mean()), 4),
                changed_vs_before=int((_final.model.values != _before.model.values).sum()))
    try:
        _rq = np.load('/kaggle/temp/q38r_lp.npz', allow_pickle=False)
        _rsc = _rq['scored'].astype(bool); _rqi = pd.Index(_final.id.astype(str)).get_indexer(_rq['ids'].astype(str))
        _ref['q38r_acc_scored_in_sample'] = round(float((_rq['labels'].astype(str)[_rq['lp'][_rsc].argmax(1)] == _y[_rqi[_rsc]]).mean()), 4) if _rsc.any() else None
        _ref['before_acc_on_selected'] = round(float((_before.model.values[_rqi] == _y[_rqi]).mean()), 4)
        _h1_dir = H84_DIR / 'q38r_reader_out'; _h1_dir.mkdir(parents=True, exist_ok=True)
        __import__('shutil').copyfile('/kaggle/temp/q38r_lp.npz', _h1_dir / 'q38r_lp.npz')
    except Exception as _x:
        _ref['reader_npz'] = repr(_x)[:200]
    try:
        _du = {d: round(__import__('shutil').disk_usage(d).free / 1e9, 1) for d in ('/kaggle/tmp', '/kaggle/temp', '/kaggle/working', '/tmp') if os.path.isdir(d)}
        _gpu = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], capture_output=True, text=True, timeout=60).stdout.strip().splitlines()
    except Exception as _x:
        _du, _gpu = {}, [repr(_x)[:100]]
    _ls = _qp.get('reader_load_s'); _sr = (_qp.get('reader_score') or {}).get('s_per_row')
    _es = (_qp.get('rows_eligible') or 0) / max(1, _qp.get('rows_test') or 1)
    H84['stages']['q38r'] = dict(proof=_qp, real_s=round(H84['t_r7b'] - H84['t_q1'], 1), bnb_import=dict(main_env=_bm, reader_env=_br),
                                 eligible_share=round(_es, 4), ref=_ref, disk_free_gb=_du, gpu=_gpu)
    H84['q38r_full'] = {k: H1L.q38r_full(H84['e_q38r_s'], *v, eligible_share=_es) for k, v in
                        dict(measured=(_ls or 204.5, _sr or 0.7382), guard=H1L.SPEEDS['guard']).items()}
    H84['ledger_s10_proj'] = H1L.ledger(H84['s10_proj_h'], H84['v1m'], H84['stages']['sibling_s'], H84['clm_m'], _atlas_m, H84_REHEARSAL_N, H84L,
                                        (_ls or 204.5, _sr or 0.7382), _es)
    H84['ledger_sweep'] = [H1L.ledger(_s, H84['v1m'], H84['stages']['sibling_s'], H84['clm_m'], _atlas_m, H84_REHEARSAL_N, H84L,
                                      (_ls or 204.5, _sr or 0.7382), _es)
                           for _s in (5.5, 6.0, 6.16, 6.5, 6.7, 7.0, 7.5)] if H84['v1m']['requested'] else []
    _st = H84['stages']
    _c = {'1_q38r_used_scored_bnb': _qp.get('status') == 'used' and (_qp.get('rows_scored') or 0) > 0 and _br.get('rc') == 0,
          '2_v1_rows_ge_h84': _st['v1']['status'] == 'applied' and (_st['v1']['int4_rows'] or 0) >= 240 and (_st['v1']['flash_rows'] or 0) >= 240,
          '3_atlas_read_ge_h84': _ar.get('status') == 'applied' and (_ar.get('read') or 0) >= 59,
          '4_rows_out_eq_in': len(_final) == H84_REHEARSAL_N and _final.id.astype(str).tolist() == H84_STANDIN['ids'].tolist() and bool(_final.id.is_unique)}
    H84['checks'] = _c
    H84['verdict'] = 'PASS' if all(_c.values()) else 'FAIL'
    H84['real_total_min'] = round((_h4t.time() - H84['t_r0']) / 60, 1)
    _qf = H84['q38r_full']['measured']
    H84['line'] = (f"H1 REHEARSAL: q38r={_qp.get('status')} scored_rows={_qp.get('rows_scored')}/{_qp.get('rows_selected')} eligible={_qp.get('rows_eligible')} "
                   f"changed={_qp.get('changed')} blocked={_qp.get('blocked')} bnb_reader_rc={_br.get('rc')} bnb_main_rc={_bm.get('rc')} | "
                   f"v1={_st['v1']['status']} int4_rows={_st['v1']['int4_rows']} flash_rows={_st['v1']['flash_rows']} | kimi={_st['kimi'].get('status')} | "
                   f"clm={_st['clm']['status']} | atlas={_ar.get('status')} read={_ar.get('read')} | rows_out={len(_final)}/{H84_REHEARSAL_N} | "
                   f"scoring q38r @{H84['guards']['q38r']['start_h']} h: {_qf['status']} rows={_qf['rows']} cover={_qf['cover']} end={_qf['end_h']} h | "
                   f"verdict={H84['verdict']}")
    _h84_dump(final=True)
    print(json.dumps({k: v for k, v in H84.items() if k not in ('ledger_sweep',)}, indent=1, default=str), flush=True)
    for _r in H84['ledger_sweep']:
        print('H1 ledger', json.dumps(dict(s10_h=_r['s10_h'], v1_end_h=_r['v1_end_h'], v1_rows=_r['v1'].get('flash_rows'), kimi=_r['kimi']['open'],
                                           atlas=_r['atlas']['status'], atlas_cover=_r['atlas'].get('cover'), q38r_start_h=_r['end_h'],
                                           q38r=_r['q38r']['status'], q38r_rows=_r['q38r']['rows'], q38r_cover=_r['q38r']['cover'], end_h=_r['end_q_h'])), flush=True)
    print(H84['line'], flush=True)
    print('== H1 REHEARSAL REPORT ==', flush=True)
    # back to the commit run's own state: the real 3-row public test, short path, the same 3-row preview cell 2 writes
    DATA = H84['real']['DATA']; TEST_CSV = _h4P(H84['real']['TEST_CSV']); V1_TEST_CSV = H84['real']['V1_TEST_CSV']
    EXPECTED_IDS = pd.read_csv(TEST_CSV, usecols=["id"], dtype={"id": str}).id.tolist()
    FAST_COMMIT = True
    pd.DataFrame({"id": [r[0] for r in PUBLIC_RECORDS], "model": "claude-fable-5"}).to_parquet(OUT, index=False)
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


# ---------------- Avkirq38 ----------------
raw = BASE_NB.read_bytes(); check('base sha', hashlib.sha256(raw).hexdigest() == SHA_BASE, hashlib.sha256(raw).hexdigest()[:12])
nb = json.loads(raw); base = nb['cells']; check('base 92 cells', len(base) == 92)
src = lambda i: ''.join(base[i]['source'])
check('anchors', src(2).startswith('MIX_FROM = 10') and 'Checking sibling models' in src(64) and 'compare_final_pairs' in src(86)
      and src(88).startswith('result = validate_submission(OUT)') and 'def decision_scores(refined, base, labels, posterior=None)' in src(48)
      and 'def can_write(label, text)' in src(48) and 'FINAL_RESERVE = 600' in src(85))
check('Q1 carries the P75b bitsandbytes bytes', BNB_SNIPPET_P75B in Q1 and 'PYTORCH_CUDA_ALLOC_CONF' not in Q1)
AFTER = {2: Q0, 86: Q1, 88: Q2}
cells = []
for i, c in enumerate(base):
    cells.append(c)
    if i in AFTER:
        cells.append(cell(AFTER[i]))
newq = [c for c in cells if not any(c is b for b in base)]
check('3 new cells', len(newq) == 3)
check('92 base cells byte-identical, same order', [json.dumps(c, sort_keys=True) for c in cells if any(c is b for b in base)]
      == [json.dumps(c, sort_keys=True) for c in base])
for name, c in zip(('Q0', 'Q1', 'Q2'), newq):
    try:
        compile(''.join(c['source']), name, 'exec'); check(f'{name} compiles', True)
    except SyntaxError as e:
        check(f'{name} compiles', False, repr(e))
posq = [cells.index(c) for c in newq]
check('Q positions', posq == [3, 88, 91], posq)
nbq = dict(nb, cells=cells)
check('ipynb metadata kept', nbq['metadata'] == json.loads(raw)['metadata'])
meta0 = json.loads((BASE_DIR / 'kernel-metadata.json').read_text())
metaq = dict(meta0, dataset_sources=meta0['dataset_sources'] + [Q38R_DS])
check('inputs = Avkir 35 + q38r-ds', sum(len(metaq[k]) for k in ('dataset_sources', 'kernel_sources', 'model_sources', 'competition_sources')) == 36
      and all(metaq[k] == meta0[k] for k in ('kernel_sources', 'model_sources', 'competition_sources')) and metaq['dataset_sources'][:-1] == meta0['dataset_sources'])
check('no foreign keys changed', {k: v for k, v in metaq.items() if k != 'dataset_sources'} == {k: v for k, v in meta0.items() if k != 'dataset_sources'})
sha_sub = write(nbq, metaq, SLUG_SUB, HERE / 'kernel_Avkirq38')

# ---------------- rehearsal ----------------
rawh = H84_NB.read_bytes(); check('H84 rehearsal sha', hashlib.sha256(rawh).hexdigest() == SHA_H84, hashlib.sha256(rawh).hexdigest()[:12])
h84 = [''.join(c['source']) for c in json.loads(rawh)['cells']]
pat = dict(R0='H84_REHEARSAL_N = 600', R1='cell R2 writes a stand-in', R2='S10 stand-in = our proxy B', R3='V1 (cells 59-61, bytes as is)',
           R4='Kimi gate at the scoring clock. Closed', R5='Kimi cell done; CLM gate', R6='CLM done; its numbers', R7='ATLAS done; scoring ledger')
RH = {k: next(s for s in h84 if p in s) for k, p in pat.items()}
check('H84 R0-R7 found', len(RH) == 8)
R0 = RH['R0'].replace("design='67e0e8a'", f"design='{DESIGN} (v22-H1; R cells of v21-H84 67e0e8a)'")
H1_LEDGER_SRC = (HERE / 'h1_ledger.py').read_text()
R0 = R0.replace("H84_DIR = _h4P('/kaggle/working/h84_rehearsal')",
                "H84_DIR = _h4P('/kaggle/working/h84_rehearsal')\nH1_LEDGER_SRC = " + repr(H1_LEDGER_SRC))
check('R0 patched (design tag, ledger source)', R0.count('H1_LEDGER_SRC = ') == 1 and f"design='{DESIGN}" in R0)
check('R7a / R7b keep H84 R7 pieces', "atlas_duel.load(b, a, \"cuda:0\")" in RH['R7'] and 'H84L.atlas_full(H84[\'e_atlas_s\']' in RH['R7']
      and RH['R7'].split('# back to the commit run')[1] == R7B.split('# back to the commit run')[1])
q = nbq['cells']; qs = lambda i: ''.join(q[i]['source'])
qi = {k: next(i for i, c in enumerate(q) if c is base[b]) for k, b in dict(c2=2, c33=33, c61=61, c71=71, c74=74, c86=86).items()}
q1i = next(i for i, c in enumerate(q) if c is newq[1]); q0i = next(i for i, c in enumerate(q) if c is newq[0])
# before index k of the Avkirq38 list
BEFORE = {q0i + 1: [R0], qi['c33']: [RH['R1']], qi['c33'] + 1: [RH['R2']], qi['c61'] + 1: [RH['R3']], qi['c71']: [RH['R4']],
          qi['c74']: [RH['R5']], qi['c86']: [RH['R6']], q1i: [R7A], q1i + 1: [R7B]}
rc = []
for i, c in enumerate(q):
    for s in BEFORE.get(i, []):
        rc.append(cell(s))
    rc.append(c)
newr = [c for c in rc if not any(c is x for x in q)]
check('9 R cells', len(newr) == 9, len(newr))
check('95 Avkirq38 cells byte-identical, same order', [json.dumps(c, sort_keys=True) for c in rc if any(c is x for x in q)]
      == [json.dumps(c, sort_keys=True) for c in q])
for k, c in enumerate(newr):
    try:
        compile(''.join(c['source']), f'R{k}', 'exec'); check(f'R cell {k} compiles', True)
    except SyntaxError as e:
        check(f'R cell {k} compiles', False, repr(e))
p = lambda c: next(j for j, x in enumerate(rc) if x is c)
order = [p(c) for c in newr]
exp = [p(newq[0]) + 1, p(base[33]) - 1, p(base[33]) + 1, p(base[61]) + 1, p(base[71]) - 1, p(base[74]) - 1, p(base[86]) - 1, p(base[86]) + 1, p(newq[1]) + 1]
check('R positions (R0 after Q0, R7a between ATLAS and Q1, R7b after Q1)', order == exp, (order, exp))
nbr = dict(nb, cells=rc)
sha_reh = write(nbr, metaq, SLUG_REH, HERE / ('kernel_rehearsal' if len(sys.argv) < 3 else sys.argv[2]))
build = dict(base=str(BASE_NB.relative_to(ROOT)), base_sha=SHA_BASE, design=DESIGN, avkirq38=dict(slug=SLUG_SUB, ipynb_sha256=sha_sub, new_cells=posq,
             changed_base_cells=[], inputs=36), rehearsal=dict(slug=SLUG_REH, ipynb_sha256=sha_reh, new_cells=order, n=600, s10_proj_h=6.70,
             from_h84=SHA_H84[:12]), q38r_ds=Q38R_DS)
(HERE / 'build_h1.json').write_text(json.dumps(build, indent=1) + '\n')
print('== MAKE H1', 'PASS' if ok else 'FAIL', '==')
sys.exit(0 if ok else 1)
