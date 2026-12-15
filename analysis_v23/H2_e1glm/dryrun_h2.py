"""v23-H2 R80 CPU dry-run of the P0 kernel (H74 dry-run pattern): the notebook cell by cell on a fake /kaggle tree, no GPU.
Fake inputs = the H56 dry-run tree (GLM INT4 store at real sizes with real headers / tokenizer / config, siddhant code) + Flash
segments 6, an ntl-segrun + lib/libcublasLt.so.13, lumibee PB-115, competition train.csv. Only the two GPU programs are stubbed
(analysis_v21/H74_streamprobe/stub_h74.py). Checks: A end to end (1,980 INT4 rows, 600 Flash rows kept, all outputs),
B eval_h2 runs (stub scores must fail 5, --self-check must pass 5), C INT4 raise -> fallback status, D wall kill.
    PYTHONPATH=<lightgbm dir if needed> OMP_NUM_THREADS=1 nice -n 10 out/venv_torch/venv/bin/python -I -W ignore analysis_v23/H2_e1glm/dryrun_h2.py <scratch>
"""
import json, os, shutil, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; HERE = ROOT / 'analysis_v23/H2_e1glm'; STUB = ROOT / 'analysis_v21/H74_streamprobe'
SC = Path(sys.argv[1]).resolve()
sys.argv = [sys.argv[0], str(SC)]
sys.path.insert(0, str(ROOT / 'analysis_v21/H56_kimint4'))
import dryrun_h56 as D  # noqa: E402  (fake tree builder; its module code only reads sys.argv[1])
K = D.FAKE; IN = D.IN
D_SHA = 'a9e071e1529b46f2c79b11a1c0466a83e897bfd01bd0d3fc28f3a859626f25b0'
NB = HERE / 'kernel_P0/ntl-v23-h2-p0cover.ipynb'
ok = True


def check(name, cond, info=''):
    global ok; ok &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name + (f'  [{info}]' if info else ''), flush=True)


def build():
    D.build_fake()
    comp = IN / 'competitions/name-that-llm'; comp.mkdir(parents=True); os.symlink(D.DATA / 'train.csv', comp / 'train.csv')
    fl = IN / 'datasets/jinghengwu/ntl-flash-iq3xxs-segs'; fl.mkdir(parents=True)
    for i in range(6):
        (fl / f'flash_iq3xxs-seg{i:02d}-of-06-x.gguf').write_bytes(b'GGUF')
    pb = IN / 'datasets/lumibee/ntl-prefixb-full-115'; pb.mkdir(parents=True)
    for f in ('spec.json', 'paired_token_features.parquet'):
        os.symlink(D.PB115 / f, pb / f)
    nb = IN / 'kernels/estopadilla/ntl-glm-prefix-ab/ntl-bin'; (nb / 'lib').mkdir(parents=True)
    (nb / 'ntl-segrun').write_text('#!/bin/sh\necho fake ntl-segrun\n'); (nb / 'lib/libcublasLt.so.13').write_bytes(b'')
    import hashlib
    return hashlib.sha256((nb / 'ntl-segrun').read_bytes()).hexdigest()


def run_nb(tag, fake_sha, mode, wall=None):
    out = K / 'working/probe'; shutil.rmtree(out, ignore_errors=True); shutil.rmtree(K / 'temp', ignore_errors=True)
    os.environ.update(H2_KAGGLE=str(K), H2_STUB_DIR=str(STUB), H74_STUB_MODE=mode)
    nb = json.loads(NB.read_text())
    g = {'__name__': '__main__'}; n_w = 0
    for c in nb['cells']:
        if c['cell_type'] != 'code':
            continue
        s = ''.join(c['source'])
        if s.startswith('%%writefile'):
            head, body = s.split('\n', 1); p = Path(head.split(None, 1)[1].replace('/kaggle', str(K), 1))
            p.parent.mkdir(parents=True, exist_ok=True); p.write_text(body); n_w += 1
            continue
        s2 = s.replace(D_SHA, fake_sha)
        if wall is not None:
            s2 = s2.replace('WALL = 4500', f'WALL = {wall}')
        exec(compile(s2, f'{tag}-cell', 'exec'), g)
    rep = json.loads((out / 'report.json').read_text())
    print(f'  [{tag}] {n_w} files written | status {rep.get("status")} | exit {rep.get("driver_exit")} | requested {rep.get("requested")} '
          f'kept {rep.get("n_kept")} | history {[h["status"] for h in rep["history"]]} | reason {str(rep.get("streamed_reason"))[:160]}', flush=True)
    return rep, out


def main():
    fake_sha = build()
    rep, out = run_nb('ok', fake_sha, 'ok')
    check('A end to end (stubbed GPU programs): paired_complete, exit 0, INT4 1,980 requested, Flash 600 kept, outputs present, token_limit 280,000',
          rep['status'] == 'paired_complete' and rep['driver_exit'] == 0 and rep['requested'] == 1980 and rep['n_kept'] == 600
          and rep['token_limit'] == 280_000
          and all((out / f).exists() for f in ('int4_scores.npz', 'flash_scores.npz', 'XT.npy', 'll.npy', 'ids_kept.txt', 'driver.log', 'vram.json')),
          dict(text_tokens=rep.get('text_tokens'), flash_positions=rep.get('flash_positions'), left0=rep['history'][0].get('seconds_left')))
    st = [h['status'] for h in rep['history']]
    want = ['started', 'reading_int4', 'copied_int4_scores', 'reading_flash', 'flash_subset', 'flash_returned', 'copied_flash_scores', 'fit_done', 'paired_complete']
    check('A status order', st == want, st)
    check('A INT4 rows_scored = requested = 1,980; Flash rows_scored 600 of 1,980 (kept prefix)',
          [(h.get('rows_scored'), h.get('rows_requested')) for h in rep['history'] if h['status'].startswith('copied_')] == [(1980, 1980), (600, 1980)])
    keep = SC / 'probe_ok'; shutil.rmtree(keep, ignore_errors=True); shutil.copytree(out, keep)
    rp = json.loads((keep / 'report.json').read_text()); rp['int4_seconds'] = 1188.0; rp['flash_seconds'] = 1911.0   # fake times for the judge path
    (keep / 'report.json').write_text(json.dumps(rp))
    for extra, want5 in (([], False), (['--self-check'], True)):
        r = subprocess.run([sys.executable, '-I', '-W', 'ignore', str(HERE / 'eval_h2.py'), str(keep), *extra, '--json', str(SC / f'eval{len(extra)}.json')],
                           capture_output=True, text=True)
        print('\n'.join('    ' + l for l in (r.stdout + r.stderr[-800:]).splitlines()[-4:]), flush=True)
        res = json.loads((SC / f'eval{len(extra)}.json').read_text())
        check(f'B eval_h2 {" ".join(extra) or "(stub scores)"}: 5 = {want5}; 1-4 computed (fake int4 1,188 s · flash 1,911 s)',
              r.returncode == 0 and res['c5'] is want5 and res['c1'] and res['c2'] and res['k'] is not None and res['v1_50_s'] is not None,
              {k: res.get(k) for k in ('c1', 'c2', 'c3', 'c4', 'c5', 'k', 'flash50_s', 'v1_50_s', 'glm53_rho_median', 'verdict')})
    rep, out = run_nb('raise', fake_sha, 'raise_int4')
    check("C INT4 reader raises -> 'use_iq3_fallback' with the reason, exit 0, no int4 npz",
          rep['status'] == 'use_iq3_fallback' and 'stub: INT4 reader failed' in rep['streamed_reason'] and rep['driver_exit'] == 0
          and not (out / 'int4_scores.npz').exists())
    rep, out = run_nb('wall', fake_sha, 'sleep', wall=40)
    check("D wall: process group killed, report keeps reading_int4, exit 'wall'",
          rep['driver_exit'] == 'wall' and rep['status'] == 'reading_int4' and rep['driver_wall_s'] < 60, dict(wall_s=rep['driver_wall_s']))
    shutil.rmtree(K, ignore_errors=True)
    print('== DRYRUN H2', 'PASS' if ok else 'FAIL', '==', flush=True)


if __name__ == '__main__':
    main()
