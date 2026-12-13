"""v21-H84 build (design 67e0e8a): kernel_rehearsal = Avkir (kirilltym V27 bytes, sha af2b6d0aad7b) + R88 rehearsal switch.

  R0 (after cell 2)   : H84_REHEARSAL_N = 600 train texts (proxy-B rows, rng 0) take the test's place; FAST_COMMIT = False on a commit run
  R1 (before cell 33) : FAST_COMMIT = True -> the S10 (cell 33) does not run
  R2 (after cell 33)  : S10 stand-in = embedded proxy-B log-probs -> FINAL_LOGITS, OUT, base_predictions, base_class_order; clock NB_T0 = now - 6.70 h
  cells 35-61         : byte for byte (V1: INT4 stream + Flash)
  R3 (after cell 61)  : V1 numbers -> scoring V1 estimate (h84_ledger) -> clock = S10 + V1_full
  cells 63-64         : byte for byte (sibling residual, typography)
  R4 (before cell 71) : clock = S10 + V1_full + sibling; Kimi gate numbers + queue; open -> USE_KIMI = False for this run only (budget)
  R5 (before cell 74) : Kimi result -> clock; CLM gate numbers; real-time guard (skip CLM past 62 min)
  R6 (before cell 86) : CLM numbers -> scoring CLM estimate -> clock; ATLAS gate numbers; real-time guard (skip ATLAS past 66 min)
  R7 (after cell 86)  : ATLAS numbers (+ separate load timing) -> scoring ledger -> report.json + last line; back to the commit short path
Every one of the 92 base cells keeps its bytes; inputs and metadata are Avkir's. N = 0 -> the new cells do nothing.

    .venv/bin/python -I analysis_v21/H84_avkirrehearsal/make_h84.py | tee analysis_v21/H84_avkirrehearsal/logs/make_h84.log
"""
import base64, gzip, hashlib, io, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; HERE = ROOT / 'analysis_v21/H84_avkirrehearsal'
BASE_DIR = ROOT / 'analysis_v21/H41_kirilltym/kernel_Avkir'; BASE_NB = BASE_DIR / 'ntl-v21-h41-avkir.ipynb'
SHA_BASE = 'af2b6d0aad7b0f1550d10c098270b0db0ff7fee8c303f58d8f5d7522511992c4'
SLUG = sys.argv[1] if len(sys.argv) > 1 else 'ntl-v21-h84-avkirrehearsal'
N_REH, S10_PROJ_H, DESIGN = 600, 6.70, '67e0e8a'
STANDIN = ROOT / 'out/v21/H84/standin_B600.npz'
ok = True


def check(name, cond, info=''):
    global ok; ok &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name + (f'  [{info}]' if info else ''), flush=True)


z = np.load(STANDIN, allow_pickle=False)
buf = io.BytesIO(); np.savez(buf, ids=z['ids'].astype('U12'), labels=z['labels'].astype('U32'), logp=z['logp'].astype(np.float32))
B64 = base64.b64encode(gzip.compress(buf.getvalue(), 9)).decode()
LEDGER_SRC = (HERE / 'h84_ledger.py').read_text()

R0 = f'''# ours v21-H84 (R88 rehearsal of Avkir; a commit run only, this version is never submitted). N train texts take the test's place,
# the S10 (cell 33) is replaced by a stand-in (cell R2), and the guard clock is set so that every guard sees the elapsed time the
# 4,053-row scoring run would have (cells R2-R6, h84_ledger.py). Every base cell keeps its bytes. N = 0: the notebook is Avkir.
import os as _h4o, time as _h4t, json as _h4j, base64 as _h4b, gzip as _h4g, io as _h4io
from pathlib import Path as _h4P
H84_REHEARSAL_N = {N_REH}
H84_ACTIVE = bool(H84_REHEARSAL_N > 0 and FAST_COMMIT and _h4o.getenv('KAGGLE_IS_COMPETITION_RERUN') is None)
H84 = dict(design={DESIGN!r}, n=H84_REHEARSAL_N, s10_proj_h={S10_PROJ_H!r}, n_full=4053, t_r0=_h4t.time(), stages={{}}, guards={{}}, notes=[])
H84_DIR = _h4P('/kaggle/working/h84_rehearsal')
H84_LEDGER_SRC = {LEDGER_SRC!r}
H84_STANDIN_B64 = {B64!r}


def _h84_dump(final=False):
    H84_DIR.mkdir(parents=True, exist_ok=True)
    H84['final'] = bool(final)
    (H84_DIR / 'report.json').write_text(_h4j.dumps(H84, indent=1, default=str))


def _h84_clock(elapsed_s, tag):
    """Every guard after this reads time.time() - NB_T0 = the scoring run's elapsed time (estimate)."""
    global NB_T0
    NB_T0 = _h4t.time() - elapsed_s
    H84['guards'].setdefault(tag, {{}})['clock_h'] = round(elapsed_s / 3600, 4)
    print(f'H84 clock {{tag}}: guards now see {{elapsed_s / 3600:.3f}} h elapsed (scoring estimate); real elapsed '
          f'{{(_h4t.time() - H84["t_r0"]) / 60:.1f}} min', flush=True)


if H84_ACTIVE:
    import numpy as _h4np
    (_h4P.cwd() / 'h84_ledger.py').write_text(H84_LEDGER_SRC)
    with _h4np.load(_h4io.BytesIO(_h4g.decompress(_h4b.b64decode(H84_STANDIN_B64))), allow_pickle=False) as _z:
        H84_STANDIN = {{k: _z[k] for k in _z.files}}
    _tr = pd.read_csv(_h4P(DATA) / 'train.csv', dtype={{'id': str}})
    _pos = {{s: i for i, s in enumerate(_tr.id)}}
    _rows = _tr.iloc[[_pos[s] for s in H84_STANDIN['ids'].tolist()]]
    H84_DATA = _h4P('/kaggle/temp/h84_data'); H84_DATA.mkdir(parents=True, exist_ok=True)
    _rows[['id', 'text']].to_csv(H84_DATA / 'test.csv', index=False)
    for _f in _h4P(DATA).iterdir():
        if _f.name != 'test.csv' and not (H84_DATA / _f.name).exists():
            (H84_DATA / _f.name).symlink_to(_f)
    H84['real'] = dict(DATA=DATA, TEST_CSV=str(TEST_CSV), V1_TEST_CSV=V1_TEST_CSV)
    DATA = str(H84_DATA); TEST_CSV = H84_DATA / 'test.csv'; V1_TEST_CSV = str(TEST_CSV)
    EXPECTED_IDS = pd.read_csv(TEST_CSV, usecols=['id'], dtype={{'id': str}}).id.tolist()
    assert EXPECTED_IDS == H84_STANDIN['ids'].tolist() and len(EXPECTED_IDS) == H84_REHEARSAL_N, len(EXPECTED_IDS)
    FAST_COMMIT = False
    H84['stages']['rehearsal_rows'] = len(EXPECTED_IDS)
    _h84_dump()
    print('H84 REHEARSAL:', H84_REHEARSAL_N, 'train texts as the test; cells 13-15 and 35-86 on the scoring path, S10 stand-in', flush=True)
'''

R1 = '''if H84_ACTIVE:
    # ours v21-H84: the S10 (cell 33, about 6.7 h on the hidden test) does not run in the rehearsal; cell R2 writes a stand-in
    H84['t_r1'] = _h4t.time(); H84['stages']['setup_s'] = round(H84['t_r1'] - H84['t_r0'], 1)
    FAST_COMMIT = True
    print(f"H84 REHEARSAL: cells 3-32 took {H84['stages']['setup_s']:.0f} s; S10 skipped", flush=True)
'''

R2 = '''if H84_ACTIVE:
    # ours v21-H84: S10 stand-in = our proxy B (v21-H34, BA 0.7109) log-probs of these 600 texts, saved the way cell 33 saves them
    FAST_COMMIT = False
    _labs = [str(x) for x in H84_STANDIN['labels']]
    assert _labs == sorted(VALID_LABELS), _labs
    _L = H84_STANDIN['logp'].astype(np.float64)
    assert _L.shape == (H84_REHEARSAL_N, 18) and np.isfinite(_L).all()
    np.savez(FINAL_LOGITS, ids=H84_STANDIN['ids'].astype(str), labels=np.asarray(_labs), logits=_L)
    pd.DataFrame({'id': H84_STANDIN['ids'].astype(str), 'model': np.asarray(_labs)[_L.argmax(1)]}).to_parquet(OUT, index=False)
    base_predictions = validate_submission(OUT)
    with np.load(FINAL_LOGITS, allow_pickle=False) as f:
        base_class_order = f["labels"].astype(str)
    shutil.rmtree("/kaggle/working/deberta_v3_large", ignore_errors=True)
    _srt = np.sort(_L, 1)
    H84['stages']['standin'] = dict(kind='proxy B log-probs (v21-H34)', rows=len(_L), gap_lt_1_75=int((_srt[:, -1] - _srt[:, -2] < 1.75).sum()))
    H84['t_r2'] = _h4t.time()
    _h84_clock(H84['s10_proj_h'] * 3600, 'v1')
    _h84_dump()
'''

R3 = '''if H84_ACTIVE:
    # ours v21-H84: V1 (cells 59-61, bytes as is) is done; its numbers -> the scoring-run V1 estimate -> the clock for what follows
    import importlib as _h4il, sys as _h4sys
    _h4sys.path.insert(0, str(_h4P.cwd())); import h84_ledger as H84L; _h4il.reload(H84L)
    H84['t_r3'] = _h4t.time()
    _v1 = json.loads((V1_OUT / 'report.json').read_text()) if (V1_OUT / 'report.json').is_file() else {}
    _v1 = {k: v for k, v in _v1.items() if k not in ('labels', 'counts_s10', 'counts_v1')}
    _times = _v1.get('times') or {}
    H84['stages']['v1'] = dict(real_s=round(H84['t_r3'] - H84['t_r2'], 1), status=_v1.get('status'), reason=_v1.get('reason'),
                               streamed_reason=_v1.get('streamed_reason'), int4_rows=_v1.get('requested'), text_tokens=_v1.get('text_tokens'),
                               int4_s=_v1.get('int4_seconds', _times.get('int4')), flash_s=_times.get('flash'), fit_s=_times.get('fit'),
                               flash_rows=_v1.get('n_selected', _v1.get('n_blended')), coverage=_v1.get('actual_coverage'),
                               member_mode=_v1.get('member_mode'), report=_v1)
    _s = H84['stages']['v1']
    H84['v1m'] = dict(tokens=_s['text_tokens'] or 0, requested=_s['int4_rows'] or 0, int4_s=_s['int4_s'] or 0.0, flash_s=_s['flash_s'] or 0.0,
                      flash_rows=_s['flash_rows'] or 0, fit_s=_s['fit_s'] or 45.0)
    if H84['v1m']['requested'] and H84['v1m']['flash_s']:
        H84['v1_full'] = H84L.v1_full(H84['s10_proj_h'], H84['v1m'])
        _v1s = H84['v1_full']['seconds']
    else:
        H84['v1_full'] = dict(status='no streamed numbers', seconds=(8.8 - H84['s10_proj_h']) * 3600)
        _v1s = H84['v1_full']['seconds']
        H84['notes'].append('V1 streamed numbers missing: the scoring V1 is taken as running to its 8.8 h deadline')
    H84['guards']['v1'].update(left_s_at_start=round((8.8 - H84['s10_proj_h']) * 3600 - 180), int4_plan_needs=3450, share_kimi_needs=10600)
    print('H84 V1 rehearsal:', json.dumps({k: v for k, v in _s.items() if k != 'report'}, default=str), flush=True)
    print('H84 V1 scoring estimate:', json.dumps(H84['v1_full']), flush=True)
    H84['e_after_v1_s'] = H84['s10_proj_h'] * 3600 + _v1s
    _h84_dump()
'''

R4 = '''if H84_ACTIVE:
    # ours v21-H84: sibling cell done; Kimi gate at the scoring clock. Closed -> cell 71 (bytes as is) skips by itself.
    H84['t_r4'] = _h4t.time(); H84['stages']['sibling_s'] = round(H84['t_r4'] - H84['t_r3'], 1)
    _e = H84['e_after_v1_s'] + H84['stages']['sibling_s']
    _g = H84L.kimi_gate(_e)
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
    if _g['open']:
        USE_KIMI = False
        H84['notes'].append('Kimi gate OPEN at the scoring clock; not run in this rehearsal (budget), USE_KIMI restored in R6')
    print('H84 Kimi gate:', json.dumps(_g), flush=True)
    _h84_clock(_e, 'kimi')
    H84['e_kimi_s'] = _e
    _h84_dump()
'''

R5 = '''if H84_ACTIVE:
    # ours v21-H84: Kimi cell done; CLM gate at the scoring clock (+ a real-time guard for this rehearsal's budget)
    H84['t_r5'] = _h4t.time()
    H84['stages']['kimi'] = dict(kimi_report, real_s=round(H84['t_r5'] - H84['t_r4'], 1))
    _ks = 0.0
    if H84['guards']['kimi']['open']:
        _ks = 4000.0 if H84['guards']['kimi']['full_time'] else 3000.0
    _e = H84['e_kimi_s'] + _ks
    H84['guards']['clm'] = dict(left_s=round(9 * 3600 - 300 - _e), need=1200, kimi_s_assumed=_ks)
    H84['clm_skipped_budget'] = (_h4t.time() - H84['t_r0']) > 62 * 60
    if H84['clm_skipped_budget']:
        FAST_COMMIT = True
        H84['notes'].append('CLM not run: rehearsal real time past 62 min')
    print('H84 CLM gate:', json.dumps(H84['guards']['clm']), flush=True)
    _h84_clock(_e, 'clm')
    H84['e_clm_s'] = _e
    _h84_dump()
'''

R6 = '''if H84_ACTIVE:
    # ours v21-H84: CLM done; its numbers -> the scoring CLM estimate -> clock; ATLAS gate at the scoring clock
    FAST_COMMIT = False
    USE_KIMI = H84.get('kimi_saved_use', USE_KIMI)
    H84['t_r6'] = _h4t.time()
    _cr = dict(globals().get('_clm_report') or {})
    _rd = _cr.get('readers') or []
    H84['stages']['clm'] = dict(real_s=round(H84['t_r6'] - H84['t_r5'], 1), status=_cr.get('status'), reason=_cr.get('reason'),
                                routed=_cr.get('routed'), read=_cr.get('read'), changed=_cr.get('changed'), warm_s=_cr.get('warm_s'),
                                est_s=_cr.get('est_s'), left_s_at_start=_cr.get('left_s_at_start'), readers=_rd, seconds=_cr.get('seconds'))
    _clm_m = {}
    if _cr.get('routed'):
        _loads = [r.get('load_s') for r in _rd if isinstance(r.get('load_s'), (int, float))]
        _spt = [r.get('s_per_text_4tags') for r in _rd if isinstance(r.get('s_per_text_4tags'), (int, float))]
        _clm_m = dict(routed=_cr['routed'], warm_s=_cr.get('warm_s') or 0.0, load_s=max(_loads) if _loads else 180.0,
                      s_per_text=max(_spt) if _spt else 0.6, gpus=max(1, len(_rd)))
    H84['clm_m'] = _clm_m
    H84['clm_full'] = H84L.clm_full(H84['e_clm_s'], _clm_m, H84_REHEARSAL_N)
    _e = H84['e_clm_s'] + H84['clm_full']['seconds']
    H84['guards']['atlas'] = dict(seconds_left=round(9 * 3600 - 600 - _e), need=780, budget=round(min(1800, 9 * 3600 - 600 - _e)))
    H84['atlas_skipped_budget'] = (_h4t.time() - H84['t_r0']) > 66 * 60
    if H84['atlas_skipped_budget']:
        FAST_COMMIT = True
        H84['notes'].append('ATLAS not run: rehearsal real time past 66 min')
    print('H84 CLM scoring estimate:', json.dumps(H84['clm_full']), '| ATLAS gate:', json.dumps(H84['guards']['atlas']), flush=True)
    _h84_clock(_e, 'atlas')
    H84['e_atlas_s'] = _e
    _h84_dump()
'''

R7 = '''if H84_ACTIVE:
    # ours v21-H84: ATLAS done; scoring ledger; the record; then back to the commit's short path (3 public rows)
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
    H84['ledger_s10_proj'] = H84L.ledger(H84['s10_proj_h'], H84['v1m'], H84['stages']['sibling_s'], H84['clm_m'], _atlas_m, H84_REHEARSAL_N)
    H84['ledger_sweep'] = [H84L.ledger(_s, H84['v1m'], H84['stages']['sibling_s'], H84['clm_m'], _atlas_m, H84_REHEARSAL_N)
                           for _s in (5.5, 5.75, 6.0, 6.25, 6.5, 6.7, 7.0)] if H84['v1m']['requested'] else []
    _final = pd.read_parquet(OUT)
    _st = H84['stages']
    _c = dict(
        v1=_st['v1']['status'] == 'applied' and bool(_st['v1']['int4_rows']) and bool(_st['v1']['flash_rows']),
        kimi=bool(H84['guards']['kimi'].get('open')) or 'Insufficient time' in str(_st['kimi'].get('reason', '')),
        atlas=(_ar.get('status') == 'applied' and (_ar.get('read') or 0) > 0) or 'Too few close pairs' in str(_ar.get('reason', '')),
        out=len(_final) == H84_REHEARSAL_N and _final.id.tolist() == H84_STANDIN['ids'].tolist())
    H84['checks'] = _c
    H84['verdict'] = 'PASS' if all(_c.values()) else 'FAIL'
    H84['real_total_min'] = round((_h4t.time() - H84['t_r0']) / 60, 1)
    _led = H84['ledger_s10_proj']
    H84['line'] = (f"H84 REHEARSAL: v1={_st['v1']['status']} int4_rows={_st['v1']['int4_rows']} flash_rows={_st['v1']['flash_rows']} "
                   f"int4_s={_st['v1']['int4_s']} flash_s={_st['v1']['flash_s']} | kimi_gate(scoring {H84['s10_proj_h']} h)="
                   f"{'OPEN' if H84['guards']['kimi']['open'] else 'closed'} left={H84['guards']['kimi']['seconds']} s "
                   f"kimi_status={_st['kimi'].get('status')} | clm={_st['clm']['status']} | atlas={_ar.get('status')} read={_ar.get('read')} "
                   f"positions={_ar.get('positions')} atlas_s={_ar.get('seconds')} | scoring atlas={H84['atlas_full'].get('status')} "
                   f"cover={H84['atlas_full'].get('cover')} | verdict={H84['verdict']}")
    _h84_dump(final=True)
    print(json.dumps({k: v for k, v in H84.items() if k not in ('ledger_sweep',)}, indent=1, default=str), flush=True)
    for _r in H84['ledger_sweep']:
        print('H84 ledger', json.dumps(dict(s10_h=_r['s10_h'], v1_end_h=_r['v1_end_h'], v1_rows=_r['v1'].get('flash_rows'),
                                            kimi=_r['kimi']['open'], kimi_left=_r['kimi']['seconds'], clm=_r['clm']['status'],
                                            atlas=_r['atlas']['status'], atlas_cover=_r['atlas'].get('cover'), end_h=_r['end_h'])), flush=True)
    print(H84['line'], flush=True)
    print('== H84 REHEARSAL REPORT ==', flush=True)
    # back to the commit run's own state: the real 3-row public test, short path, the same 3-row preview cell 2 writes
    DATA = H84['real']['DATA']; TEST_CSV = _h4P(H84['real']['TEST_CSV']); V1_TEST_CSV = H84['real']['V1_TEST_CSV']
    EXPECTED_IDS = pd.read_csv(TEST_CSV, usecols=["id"], dtype={"id": str}).id.tolist()
    FAST_COMMIT = True
    pd.DataFrame({"id": [r[0] for r in PUBLIC_RECORDS], "model": "claude-fable-5"}).to_parquet(OUT, index=False)
'''


def cell(src):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': src.splitlines(keepends=True)}


raw = BASE_NB.read_bytes(); check('base sha', hashlib.sha256(raw).hexdigest() == SHA_BASE, hashlib.sha256(raw).hexdigest()[:12])
nb = json.loads(raw); base = nb['cells']; check('base 92 cells', len(base) == 92)
src = lambda i: ''.join(base[i]['source'])
check('anchors', src(2).startswith('MIX_FROM = 10') and src(33).startswith('if not FAST_COMMIT:\n    LAYERS') and 'v1_stage.py' in src(61)
      and 'Checking sibling models' in src(64) and 'run_kimi' in src(71) and '_clm_member' in src(74) and 'compare_final_pairs' in src(86)
      and src(88).startswith('result = validate_submission(OUT)'))
INSERT = {3: R0, 33: R1, 34: R2, 62: R3, 71: R4, 74: R5, 86: R6, 87: R7}   # before base index k (after inserting earlier ones)
cells = []
for i, c in enumerate(base):
    if i in INSERT:
        cells.append(cell(INSERT[i]))
    cells.append(c)
nb['cells'] = cells
new = [c for c in cells if not any(c is b for b in base)]
check('8 new cells', len(new) == 8)
check('92 base cells byte-identical, same order', [json.dumps(c, sort_keys=True) for c in cells if any(c is b for b in base)]
      == [json.dumps(c, sort_keys=True) for c in base])
for k, c in enumerate(new):
    try:
        compile(''.join(c['source']), f'R{k}', 'exec'); check(f'R{k} compiles', True)
    except SyntaxError as e:
        check(f'R{k} compiles', False, repr(e))
pos = {i: next(j for j, c in enumerate(cells) if c is base[i]) for i in (2, 33, 61, 64, 71, 74, 86, 88)}
order = [cells.index(c) for c in new]
check('positions', order == [pos[2] + 1, pos[33] - 1, pos[33] + 1, pos[61] + 1, pos[71] - 1, pos[74] - 1, pos[86] - 1, pos[86] + 1], (order, pos))
check('metadata kept', nb['metadata'] == json.loads(raw)['metadata'])
check('stand-in roundtrip', len(B64) < 120_000, f'{len(B64)} b64 chars')

out_dir = HERE / ('kernel_rehearsal' if len(sys.argv) < 3 else sys.argv[2]); out_dir.mkdir(exist_ok=True)
meta = json.loads((BASE_DIR / 'kernel-metadata.json').read_text())
meta.update(id=f'blkbeansoymilk/{SLUG}', title=SLUG, code_file=f'{SLUG}.ipynb')
for k in ('dataset_sources', 'kernel_sources', 'model_sources', 'competition_sources'):
    check(f'inputs {k} kept', meta[k] == json.loads((BASE_DIR / 'kernel-metadata.json').read_text())[k], len(meta[k]))
(out_dir / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
body = json.dumps(nb, indent=1, ensure_ascii=False) + '\n'
(out_dir / f'{SLUG}.ipynb').write_text(body)
print('ipynb', out_dir / f'{SLUG}.ipynb', 'sha', hashlib.sha256(body.encode()).hexdigest()[:12], 'cells', len(cells))
print('== MAKE H84', 'PASS' if ok else 'FAIL', '==')
sys.exit(0 if ok else 1)
