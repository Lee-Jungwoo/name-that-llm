"""v21-H76 build (design 783faa2 2장): kernel_Av734q38b = Av734q38 (H37, sha d0724c3e7d34) with
  cell 29 (q38r): (1) anytime guard: run iff elapsed + 1.1·(LOAD_S + 200·S_ROW)/3600 <= 6.975 h; the reader's deadline (6.975 h − 120 s) and
                  shortest-first stop decide the cover; (2) [--bnb-fix] bitsandbytes for the reader env only (q38b_common.BNB_SNIPPET, the P75b
                  bytes); (3) Q38R_PROOF dict (status, rows selected/scored, weight, changed, times, reader load_s · s/row);
  cell 40 (audit): variant-proof.json gets q38r=Q38R_PROOF.
Everything else byte for byte (25 % rows, w 1.2, R54, failure = A unchanged, 49 inputs).

    .venv/bin/python -I analysis_v21/H76_q38b/make_h76.py --load-s <P75 load_s> --s-row <P75 s/row> --bnb-fix <yes|no> | tee analysis_v21/H76_q38b/logs/make_h76.log
"""
import argparse, hashlib, io, contextlib, json, math, os, sys, tempfile, textwrap, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]; HERE = ROOT / 'analysis_v21/H76_q38b'
sys.path.insert(0, str(HERE)); from q38b_common import BNB_SNIPPET_P75B as BNB_SNIPPET, fake_wheel  # noqa: E402  (P75b bytes)
BASE_DIR = ROOT / 'analysis_v21/H37_q38r/kernel_Av734q38'; BASE_NB = BASE_DIR / 'ntl-v21-h37-av734q38.ipynb'
SHA_BASE = 'd0724c3e7d34e58f78d0ed6ba7b81100a01bc26e2e9cd5e5510b825fd32fa6e3'
SLUG = 'ntl-v21-h76-av734q38b'; MIN_ROWS = 200
ok = True


def check(name, cond, info=''):
    global ok; ok &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name + (f'  [{info}]' if info else ''), flush=True)


def rep1(s, old, new, what):
    assert s.count(old) == 1, (what, s.count(old)); return s.replace(old, new)


def patch29(s, load_s, s_row, bnb):
    s = rep1(s, "    Q38R_EOS, Q38R_S_ROW, Q38R_LOAD_S = 248046, 0.9274, 300.0     # P0 (ntl-v21-h37-q38r-p0)\n",
             f"    Q38R_EOS, Q38R_S_ROW, Q38R_LOAD_S = 248046, {s_row!r}, {load_s!r}     # ours v21-H76: P75 (ntl-v21-h76-q38rp75, 2x T4 --rows path)\n"
             f"    Q38R_MIN_ROWS = {MIN_ROWS}                                          # ours v21-H76 anytime guard: run if this many rows fit\n"
             "    Q38R_PROOF = dict(status='started')                               # ours v21-H76: written into variant-proof.json (cell 40)\n", 'consts')
    s = rep1(s, "        _qest = 1.1 * (Q38R_LOAD_S + len(_qsel) * Q38R_S_ROW) / 3600\n",
             "        _qest = 1.1 * (Q38R_LOAD_S + min(len(_qsel), Q38R_MIN_ROWS) * Q38R_S_ROW) / 3600     # ours v21-H76: anytime\n"
             "        _qest_all = 1.1 * (Q38R_LOAD_S + len(_qsel) * Q38R_S_ROW) / 3600\n", 'est')
    s = rep1(s, "        print(f'Q38R plan: {len(_qsel)}/{len(_qids)} rows, elapsed {_qel:.2f} h, estimate {_qest:.2f} h, V1 must start by {_qstop:.3f} h', flush=True)\n",
             "        Q38R_PROOF.update(rows_test=len(_qids), rows_selected=len(_qsel), elapsed_h=round(_qel, 4), est_min_h=round(_qest, 4), est_all_h=round(_qest_all, 4),\n"
             "                          v1_start_by_h=round(_qstop, 4), s_row=Q38R_S_ROW, load_s=Q38R_LOAD_S)\n"
             "        print(f'Q38R plan: {len(_qsel)}/{len(_qids)} rows, elapsed {_qel:.2f} h, estimate {Q38R_MIN_ROWS} rows {_qest:.2f} h (all {_qest_all:.2f} h), V1 must start by {_qstop:.3f} h', flush=True)\n",
             'plan')
    cmd_old = "        _qcmd = [_qsys.executable, '-u', _qreader, '--rows', _qrows, '--out', _qout, '--deadline-epoch', repr(_qdead), '--eos', str(Q38R_EOS)]\n"
    s = rep1(s, cmd_old, (BNB_SNIPPET if bnb else "        _qenv = None\n") + cmd_old, 'cmd')
    s = rep1(s, "        _qrc = _qs.run(_qcmd, timeout=max(60.0, _qdead - _qt.time() + 600)).returncode\n",
             "        Q38R_PROOF['status'] = 'reader started'\n"
             "        _qrc = _qs.run(_qcmd, timeout=max(60.0, _qdead - _qt.time() + 600), env=_qenv).returncode\n"
             "        Q38R_PROOF['reader_rc'] = _qrc\n", 'run')
    s = rep1(s, "        _quse = _qsel[_qsc]\n",
             "        _quse = _qsel[_qsc]\n"
             "        Q38R_PROOF['rows_scored'] = int(_qsc.sum())\n"
             "        try:\n"
             "            _qrec = _qj.loads(str(_qr['rec'])); Q38R_PROOF.update(reader_load_s=_qrec.get('load_s'), reader_score=_qrec.get('score'))\n"
             "        except Exception:\n"
             "            pass\n", 'scored')
    s = rep1(s, "        print(f'Q38R used: rows {len(_quse)}/{len(_qsel)} scored",
             "        Q38R_PROOF.update(status='used', weight=_qw, changed=int((_qN.argmax(1) != _qold).sum()), changed_share=round(_qc, 4), agree=round(_qagree, 4),\n"
             "                          minutes=round((_qt.time() - _q_t0) / 60, 2))\n"
             "        print(f'Q38R used: rows {len(_quse)}/{len(_qsel)} scored", 'used')
    s = rep1(s, "        print('Q38R SKIPPED:', repr(_qx)[:300]",
             "        Q38R_PROOF.update(status='skipped', reason=repr(_qx)[:300], minutes=round((_qt.time() - _q_t0) / 60, 2))\n"
             "        print('Q38R SKIPPED:', repr(_qx)[:300]", 'skip')
    return s


C40_OLD = "rows=len(frame),sha256=hashlib.sha256(artifact.read_bytes()).hexdigest())))"
C40_NEW = ("rows=len(frame),sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),"
           "q38r=globals().get('Q38R_PROOF','not run (FAST_COMMIT)' if FAST_COMMIT else 'cell not reached'))))")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--load-s', type=float, required=True); ap.add_argument('--s-row', type=float, required=True)
    ap.add_argument('--bnb-fix', choices=['yes', 'no'], required=True); ap.add_argument('--src', default='P75 ntl-v21-h76-q38rp75 v1')
    a = ap.parse_args(); bnb = a.bnb_fix == 'yes'
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    check('Av734q38 (H37) sha', sha(BASE_NB) == SHA_BASE, sha(BASE_NB)[:12])
    nb = json.loads(BASE_NB.read_text(encoding='utf-8')); out = json.loads(json.dumps(nb)); src = lambda c: ''.join(c['source'])
    c29 = src(nb['cells'][29]); assert c29.startswith('if not FAST_COMMIT:\n    # ---- ours v21-H37: q38r')
    n29 = patch29(c29, a.load_s, a.s_row, bnb); out['cells'][29]['source'] = n29.splitlines(keepends=True)
    c40 = src(nb['cells'][40]); out['cells'][40]['source'] = rep1(c40, C40_OLD, C40_NEW, 'c40').splitlines(keepends=True)
    diff = [i for i in range(len(nb['cells'])) if nb['cells'][i] != out['cells'][i]]
    check('changed cells vs Av734q38 = 29 · 40 only', diff == [29, 40] and len(out['cells']) == len(nb['cells']), diff)
    check('metadata of the base notebook kept', out['metadata'] == nb['metadata'])
    for i in (29, 40):
        compile(src(out['cells'][i]), f'cell{i}', 'exec')
    check('cells 29 · 40 compile', True)
    stop = 8.8 - 1.825; s10_max = stop - 1.1 * (a.load_s + MIN_ROWS * a.s_row) / 3600
    print('numbers', dict(load_s=a.load_s, s_row=a.s_row, bnb_fix=bnb, src=a.src, runs_if_s10_end_le_h=round(s10_max, 4),
                          old_guard_s10_end_le_h_N4053=round(stop - 1.1 * (300 + 1014 * 0.9274) / 3600, 4)))
    cell_tests(src(out['cells'][29]), bnb, a)
    test40(src(out['cells'][40]))
    dst = HERE / 'kernel_Av734q38b'; dst.mkdir(exist_ok=True)
    meta = json.loads((BASE_DIR / 'kernel-metadata.json').read_text()); meta.update(id=f'blkbeansoymilk/{SLUG}', title=SLUG, code_file=f'{SLUG}.ipynb')
    n_in = len(meta['dataset_sources']) + len(meta['kernel_sources']) + len(meta['model_sources']) + len(meta['competition_sources'])
    check('inputs = 49 (Av734q38 unchanged)', n_in == 49, n_in)
    wh = [d for d in meta['dataset_sources'] if d in ('dhruvtibarewal/nlm-offline-wheels', 'lightningv08/ntl-olmo2-native24-final-inference-assets')]
    check('both bitsandbytes wheel inputs still attached (A cell 9 behaviour unchanged)', len(wh) == 2, wh)
    for f in dst.glob('*.ipynb'):
        f.unlink()
    (dst / f'{SLUG}.ipynb').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    (dst / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    nsha = sha(dst / f'{SLUG}.ipynb'); print('wrote', dst, 'sha', nsha[:12])
    req = dict(requester_name='S1', requester_dispatch='ctx_e33261833b1a', kind='kaggle_kernel', job_id='v21_h76_av734q38b',
               title=(f'v21-H76 Av734q38b FAST_COMMIT (T4x2, S1이 넣음): Av734q38 + anytime 가드(200행 들어가면 돎, 덮개는 남은 시간) '
                      f'{"+ 판독기 env bitsandbytes " if bnb else ""}+ variant-proof q38r 기록. s/행 {a.s_row} · 올리기 {a.load_s:.0f} s ({a.src}). 입력 49'),
               kernel_dir='analysis_v21/H76_q38b/kernel_Av734q38b', download_dir='out/v21/H76/kernel_out_Av734q38b',
               outputs=['out/v21/H76/kernel_out_Av734q38b/submission.parquet', 'out/v21/H76/kernel_out_Av734q38b/variant-proof.json'],
               done_marker='rows: [245586] (v20 = 245,586)', fail_marker='Q38R commit check FAIL', timeout_h=8.0)
    sub = dict(title='v21-H76 Av734q38b 제출 (S1 결정 때만): Av734q38 + q38r anytime 가드. LB 문턱(결과 전): ≥0.736 채택 · 0.735 v22 · 0.733~0.734 묶음 · ≤0.732 닫음',
               requester_name='S1', requester_dispatch='ctx_e33261833b1a', kind='kaggle_submit', job_id='v21_h76_av734q38b_submit', s1_decision=True,
               competition='name-that-llm', kernel=f'blkbeansoymilk/{SLUG}', kernel_version=1, file='submission.parquet',
               message='v21-H76 Av734q38b: Av734p20 (public 0.734 copy) + gauss pre-pass + q38r 27B late reader, anytime guard, reader-env bitsandbytes')
    (HERE / 'req').mkdir(exist_ok=True)
    (HERE / 'req/av734q38b.json').write_text(json.dumps(req, ensure_ascii=False, indent=2) + '\n')
    (HERE / 'req/submit_av734q38b.json').write_text(json.dumps(sub, ensure_ascii=False, indent=2) + '\n')
    sys.path.insert(0, str(ROOT / 'tools/exp_queue')); import expq
    cfg = expq.Config(repo_root=str(ROOT))
    errs = [e for f in ('av734q38b.json', 'submit_av734q38b.json') for e in expq.validate(json.loads((HERE / 'req' / f).read_text()), cfg)[0]]
    check('expq.validate 0 errors (both)', not errs, errs)
    json.dump(dict(base=str(BASE_NB.relative_to(ROOT)), base_sha=SHA_BASE, ipynb_sha256=nsha, load_s=a.load_s, s_row=a.s_row, bnb_fix=bnb, src=a.src,
                   min_rows=MIN_ROWS, runs_if_s10_end_le_h=round(s10_max, 4), inputs=n_in), open(HERE / 'build_h76.json', 'w'), indent=1)
    print('== MAKE H76', 'PASS' if ok else 'FAIL', '==')


def cell_tests(cell, bnb, a):
    """Cell 29 on CPU: fake FINAL_LOGITS (4,053 x 18), fake reader, fake /kaggle/input with A's two same-byte wheels."""
    labels = sorted(['claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5', 'gemini-3.1-pro-preview',
                     'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash', 'glm-5.3', 'glm-5.3-flash', 'gpt-5.5', 'gpt-5.6-luna',
                     'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra', 'kimi-k3', 'qwen3.8-max'])
    fake_reader = textwrap.dedent('''
        import argparse, json, numpy as np, pandas as pd, os, time
        ap = argparse.ArgumentParser(); [ap.add_argument(x) for x in ('--rows', '--out', '--deadline-epoch', '--eos')]; a = ap.parse_args()
        mode = os.environ.get('FAKE_MODE', 'ok')
        if mode == 'crash': raise SystemExit(3)
        if os.environ.get('FAKE_NEED_BNB') == '1':
            import bitsandbytes
        r = pd.read_csv(a.rows, dtype={'id': str}); rng = np.random.default_rng(1)
        lab = %r[::-1]
        lp = rng.normal(0, 1, (len(r), 18)); lp -= np.log(np.exp(lp).sum(1, keepdims=True))
        if mode == 'strong': lp = lp * 40
        sc = np.ones(len(r), bool)
        n_ok = int(os.environ.get('FAKE_N_SCORED', len(r))); sc[n_ok:] = False
        rec = dict(load_s=111.0, score=dict(scored=int(sc.sum()), s_per_row=0.8, deadline_hit=bool(n_ok < len(r))))
        np.savez(a.out, ids=r.id.values.astype('U'), labels=np.array(lab), lp=lp, scored=sc, rec=np.asarray(json.dumps(rec)))
    ''' % (labels,))
    rng = np.random.default_rng(0); n = 4053; n_sel = math.ceil(0.25 * n)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); (td / 'fake_reader.py').write_text(fake_reader)
        for d in ('input/datasets/dhruvtibarewal/nlm-offline-wheels', 'input/datasets/lightningv08/x/qwen38-offline-linux'):
            (td / d).mkdir(parents=True); fake_wheel(td / d / 'bitsandbytes-0.50.2-py3-none-any.whl')
        (td / 'temp').mkdir()
        ids = np.array([f'{i:012x}' for i in range(n)]); L = rng.normal(0, 2, (n, 18)); L -= np.log(np.exp(L).sum(1, keepdims=True))
        (td / 'data').mkdir(); pd.DataFrame({'id': ids, 'text': ['t'] * n}).to_csv(td / 'data/test.csv', index=False)
        srt = np.sort(L, 1); sel = set(np.argsort(srt[:, -1] - srt[:, -2], kind='stable')[:n_sel].tolist())

        def run(mode, elapsed_h, n_scored=None):
            import shutil
            shutil.rmtree(td / 'temp/q38r_bnb', ignore_errors=True)
            fl = td / 'final-logits.npz'; outp = td / 'sub.parquet'
            np.savez(fl, ids=ids.astype('U'), labels=np.array(labels), logits=L)
            pd.DataFrame({'id': ids, 'model': [labels[i] for i in L.argmax(1)]}).to_parquet(outp, index=False)
            code = cell.replace("'/kaggle/", f"'{td}/")
            g = dict(FAST_COMMIT=False, np=np, pd=pd, os=os, FINAL_LOGITS=str(fl), OUT=str(outp), DATA=str(td / 'data'),
                     NB_T0=time.time() - elapsed_h * 3600, Q38R_READER=str(td / 'fake_reader.py'))
            os.environ['FAKE_MODE'] = mode; os.environ['FAKE_NEED_BNB'] = '1' if bnb else '0'
            os.environ['FAKE_N_SCORED'] = str(n_scored if n_scored is not None else n_sel)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(compile(code, 'cell29', 'exec'), g)
            z = np.load(fl); sub = pd.read_parquet(outp)
            return buf.getvalue(), z['logits'], sub, g.get('Q38R_PROOF')

        log_, L2, sub, pr = run('ok', 1.0)
        ch = set(np.flatnonzero(np.abs(L2 - L).max(1) > 0).tolist())
        check('ok path: only selected rows change, OUT = argmax, proof used + rows_scored', ch <= sel and len(ch) == n_sel and pr['status'] == 'used'
              and pr['rows_scored'] == n_sel and pr['rows_selected'] == n_sel and pr['reader_load_s'] == 111.0
              and (sub.model.values == np.array(labels)[L2.argmax(1)]).all(), {k: pr.get(k) for k in ('status', 'rows_selected', 'rows_scored', 'changed')})
        if bnb:
            check('bnb fix: reader env got bitsandbytes from one of the two same-byte wheels (fake reader imports it)', 'Q38R bnb for the reader' in log_
                  and "'installed': True" in log_ and pr['reader_rc'] == 0)
        log_, L2, sub, pr = run('strong', 1.0)
        check('R54 path: weight halved once', 'R54 guard' in log_ and pr['status'] == 'used' and pr['weight'] == 0.6, pr.get('weight'))
        el = 6.975 - 1.1 * (a.load_s + 0.5 * (MIN_ROWS + n_sel) * a.s_row) / 3600      # between the two guards
        log_, L2, sub, pr = run('ok', el, n_scored=400)
        check(f'anytime: elapsed {el:.3f} h (old full-estimate guard skips) runs, partial cover 400 rows used', pr['status'] == 'used' and pr['rows_scored'] == 400
              and el + pr['est_all_h'] > pr['v1_start_by_h'] and len(set(np.flatnonzero(np.abs(L2 - L).max(1) > 0).tolist())) == 400, pr.get('est_all_h'))
        el2 = 6.975 - 1.1 * (a.load_s + 0.5 * MIN_ROWS * a.s_row) / 3600
        log_, L2, sub, pr = run('ok', el2)
        check(f'time guard: elapsed {el2:.3f} h (< 200 rows fit) skipped, FINAL_LOGITS unchanged, proof skipped', pr['status'] == 'skipped'
              and 'not enough time' in pr['reason'] and np.array_equal(L2, L))
        log_, L2, sub, pr = run('crash', 1.0)
        check('reader crash: skipped, FINAL_LOGITS and OUT unchanged, proof reader_rc 3', pr['status'] == 'skipped' and pr.get('reader_rc') == 3
              and np.array_equal(L2, L) and (sub.model.values == np.array(labels)[L.argmax(1)]).all(), pr.get('reason'))


def test40(cell):
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); (td / 'w').mkdir()
        tr = pd.DataFrame({'id': ['a', 'b'], 'model': ['gpt-5.5', 'kimi-k3']}); tr.to_csv(td / 'train.csv', index=False)
        pd.DataFrame({'id': ['a', 'b'], 'text': ['x', 'y']}).to_csv(td / 'test.csv', index=False)
        pd.DataFrame({'id': ['a', 'b'], 'model': ['gpt-5.5', 'gpt-5.5']}).to_parquet(td / 'sub.parquet', index=False)
        code = cell.replace("'/kaggle/working/", f"'{td}/w/")
        res = {}
        for fc, proof in ((False, dict(status='used', rows_scored=17)), (True, None)):
            g = dict(OUT=str(td / 'sub.parquet'), V1_TEST_CSV=str(td / 'test.csv'), DATA=str(td), FAST_COMMIT=fc)
            if proof:
                g['Q38R_PROOF'] = proof
            exec(compile(code, 'cell40', 'exec'), g); res[fc] = json.loads((td / 'w/variant-proof.json').read_text())
        check('cell 40: variant-proof carries q38r (scoring: proof dict; FAST_COMMIT: "not run")', res[False]['q38r'] == {'status': 'used', 'rows_scored': 17}
              and res[True]['q38r'] == 'not run (FAST_COMMIT)' and res[False]['rows'] == 2, res)


if __name__ == '__main__':
    main()
