"""v21-H74 R80 CPU dry-run (design 5c5e1b2 4장): the probe notebook cell by cell on a fake /kaggle tree, no GPU.
Fake inputs = the H56 dry-run tree (GLM INT4 store at real sizes with real headers/tokenizer/config, siddhant code) + Flash segments 6,
an ntl-segrun + lib/libcublasLt.so.13, lumibee PB-115 (spec.json + parquet), competition train.csv. Only the two GPU programs are stubbed.
    PYTHONPATH=<scratch>/lgb OMP_NUM_THREADS=1 nice -n 10 out/venv_torch/venv/bin/python -I -W ignore analysis_v21/H74_streamprobe/dryrun_h74.py <scratch>
"""
import hashlib, json, os, shutil, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; HERE = ROOT / 'analysis_v21/H74_streamprobe'
SC = Path(sys.argv[1]).resolve()
sys.argv = [sys.argv[0], str(SC)]
sys.path.insert(0, str(ROOT / 'analysis_v21/H56_kimint4'))
import dryrun_h56 as D  # noqa: E402  (fake tree builder; its module code only reads sys.argv[1])
K = D.FAKE; IN = D.IN
ok = True


def check(name, cond, info=''):
    global ok; ok &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name + (f'  [{info}]' if info else ''), flush=True)


def build():
    D.build_fake()
    comp = IN / 'competitions/name-that-llm'; comp.mkdir(parents=True); os.symlink(D.DATA / 'train.csv', comp / 'train.csv')
    fl = IN / 'datasets/tbn12321/glm53-flash-iq3xxs-segs-mirror2'; fl.mkdir(parents=True)
    for i in range(6):
        (fl / f'flash_iq3xxs-seg{i:02d}-of-06-x.gguf').write_bytes(b'GGUF')
    pb = IN / 'datasets/lumibee/ntl-prefixb-full-115'; pb.mkdir(parents=True)
    for f in ('spec.json', 'paired_token_features.parquet'):
        os.symlink(D.PB115 / f, pb / f)
    nb = IN / 'kernels/estopadilla/ntl-glm-prefix-ab/ntl-bin'; (nb / 'lib').mkdir(parents=True)
    (nb / 'ntl-segrun').write_text('#!/bin/sh\necho fake ntl-segrun\n'); (nb / 'lib/libcublasLt.so.13').write_bytes(b'')
    return hashlib.sha256((nb / 'ntl-segrun').read_bytes()).hexdigest()


def run_nb(tag, fake_sha, mode, wall=None):
    out = K / 'working/probe'; shutil.rmtree(out, ignore_errors=True); shutil.rmtree(K / 'temp', ignore_errors=True)
    os.environ.update(H74_KAGGLE=str(K), H74_STUB_DIR=str(HERE), H74_STUB_MODE=mode)
    nb = json.loads((HERE / 'kernel_probe/ntl-v21-h74-streamprobe.ipynb').read_text())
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
          f'kept {rep.get("n_kept")} | history {[h["status"] for h in rep["history"]]} | reason {str(rep.get("streamed_reason"))[:120]}', flush=True)
    return rep, out


D_SHA = 'a9e071e1529b46f2c79b11a1c0466a83e897bfd01bd0d3fc28f3a859626f25b0'


def main():
    fake_sha = build()
    rep, out = run_nb('ok', fake_sha, 'ok')
    check('A notebook end to end (stubbed GPU programs): paired_complete, driver exit 0, 600 of 600 rows, int4/flash npz + XT + ll + ids',
          rep['status'] == 'paired_complete' and rep['driver_exit'] == 0 and rep['n_kept'] == 600 and rep['requested'] == 600
          and all((out / f).exists() for f in ('int4_scores.npz', 'flash_scores.npz', 'XT.npy', 'll.npy', 'ids_kept.txt', 'driver.log')),
          dict(window=rep['window_s'], left0=rep['history'][0].get('seconds_left'), int4_s=rep.get('int4_seconds'), text_tokens=rep.get('text_tokens')))
    st = [h['status'] for h in rep['history']]
    check('A status order: started -> reading_int4 -> copied_int4 -> reading_flash -> copied_flash -> fit_done -> paired_complete',
          st == ['started', 'reading_int4', 'copied_int4_scores', 'reading_flash', 'copied_flash_scores', 'fit_done', 'paired_complete'], st)
    check('A scoring window: seconds_left at start 7,981 (8,161 - 180)', abs(rep['history'][0]['seconds_left'] - 7981) < 5)
    keep = SC / 'probe_ok'; shutil.rmtree(keep, ignore_errors=True); shutil.copytree(out, keep)
    for extra, want in (([], 'FAIL'), (['--self-check'], 'PASS')):
        r = subprocess.run([sys.executable, '-W', 'ignore', str(HERE / 'eval_h74.py'), str(keep), *extra, '--json', str(SC / f'eval{len(extra)}.json')],
                           capture_output=True, text=True, env=os.environ)
        print('\n'.join('    ' + l for l in (r.stdout + r.stderr[-800:]).splitlines()), flush=True)
        res = json.loads((SC / f'eval{len(extra)}.json').read_text())
        exp3 = want == 'PASS'
        check(f'B eval_h74 {" ".join(extra) or "(stub scores)"}: 3 = {want} (random stub scores must fail, the siddhant rows themselves must pass), 4 computed',
              r.returncode == 0 and res['c3'] is exp3 and res['c1'] and res['c2'] and res.get('ba_glm_bin') is not None,
              {k: res.get(k) for k in ('c3', 'rho_min', 'rho_median', 'ba_glm_bin', 'ba_glm_bin_ref_sidd', 'verdict')})
    rep, out = run_nb('raise', fake_sha, 'raise_int4')
    check("C INT4 reader raises -> 'use_iq3_fallback' with the reason, driver exit 0, int4 npz not copied",
          rep['status'] == 'use_iq3_fallback' and 'stub: INT4 reader failed' in rep['streamed_reason'] and rep['driver_exit'] == 0 and not (out / 'int4_scores.npz').exists())
    rep, out = run_nb('wall', fake_sha, 'sleep', wall=40)
    check("D wall: the driver's process group is killed at the wall, report keeps the last status (reading_int4), exit 'wall'",
          rep['driver_exit'] == 'wall' and rep['status'] == 'reading_int4' and rep['driver_wall_s'] < 60, dict(wall_s=rep['driver_wall_s']))
    shutil.rmtree(K, ignore_errors=True)
    print('== DRYRUN H74', 'PASS' if ok else 'FAIL', '==', flush=True)


if __name__ == '__main__':
    main()
