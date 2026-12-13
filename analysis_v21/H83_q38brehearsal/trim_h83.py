"""v21-H83: the QUEUED fix (memory 12-13 03:5x, H19 rcc): ipynb metadata.kaggle trimmed to {accelerator, isInternetEnabled, language,
sourceType, isGpuEnabled} (no dockerImageVersionId 31523, no dataSources). Cells byte for byte, kernel-metadata.json inputs unchanged.

  kernel_rehearsal_c  : the rehearsal (make_h83 build, sha 3845784bd7c5 cells) under slug ntl-v21-h83-q38brehearsalc
  kernel_Av734q38b2   : Av734q38b (H76, sha 368917966b03 cells) under slug ntl-v21-h83-av734q38b2 — for S1 (push · submit are S1's)

    .venv/bin/python -I analysis_v21/H83_q38brehearsal/trim_h83.py | tee analysis_v21/H83_q38brehearsal/logs/trim_h83.log
"""
import hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; HERE = ROOT / 'analysis_v21/H83_q38brehearsal'
KEEP = ('accelerator', 'isInternetEnabled', 'language', 'sourceType', 'isGpuEnabled')
ok = True


def check(name, cond, info=''):
    global ok; ok &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name + (f'  [{info}]' if info else ''), flush=True)


def trim(src_dir, src_nb, dst_dir, slug):
    nb = json.loads((src_dir / src_nb).read_text(encoding='utf-8')); out = json.loads(json.dumps(nb))
    k = nb['metadata']['kaggle']; out['metadata']['kaggle'] = {x: k[x] for x in KEEP if x in k}
    out['metadata']['kaggle']['isGpuEnabled'] = True
    check(f'{slug}: cells byte for byte', out['cells'] == nb['cells'])
    check(f'{slug}: metadata.kaggle trimmed', out['metadata']['kaggle'] == dict(accelerator='nvidiaTeslaT4', isInternetEnabled=False, language='python',
                                                                               sourceType='notebook', isGpuEnabled=True), out['metadata']['kaggle'])
    meta = json.loads((src_dir / 'kernel-metadata.json').read_text()); old_in = {x: meta[x] for x in ('dataset_sources', 'kernel_sources', 'model_sources', 'competition_sources')}
    meta.update(id=f'blkbeansoymilk/{slug}', title=slug, code_file=f'{slug}.ipynb')
    check(f'{slug}: kernel-metadata inputs unchanged (49), no docker_image', sum(len(v) for v in old_in.values()) == 49 and 'docker_image' not in meta)
    dst_dir.mkdir(exist_ok=True)
    for f in dst_dir.glob('*.ipynb'):
        f.unlink()
    p = dst_dir / f'{slug}.ipynb'; p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    (dst_dir / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    sha = hashlib.sha256(p.read_bytes()).hexdigest(); print('wrote', p.relative_to(ROOT), 'sha', sha[:12]); return sha


def main():
    sys.path.insert(0, str(ROOT / 'tools/exp_queue')); import expq
    cfg = expq.Config(repo_root=str(ROOT)); res = {}
    res['rehearsal_c'] = trim(HERE / 'kernel_rehearsal', 'ntl-v21-h83-q38brehearsal.ipynb', HERE / 'kernel_rehearsal_c', 'ntl-v21-h83-q38brehearsalc')
    res['av734q38b2'] = trim(ROOT / 'analysis_v21/H76_q38b/kernel_Av734q38b', 'ntl-v21-h76-av734q38b.ipynb', HERE / 'kernel_Av734q38b2', 'ntl-v21-h83-av734q38b2')
    r = json.loads((HERE / 'req/rehearsal.json').read_text())
    r.update(job_id='v21_h83_rehearsal_c', kernel_dir='analysis_v21/H83_q38brehearsal/kernel_rehearsal_c', download_dir='out/v21/H83/kernel_out_c',
             outputs=['out/v21/H83/kernel_out_c/q38r_rehearsal/report.json', 'out/v21/H83/kernel_out_c/variant-proof.json'],
             title='(QUEUED 고침: ipynb metadata.kaggle 다듬음, 이미지 핀 31523 뺌, 셀 바이트 그대로, 슬러그 q38brehearsalc) ' + r['title'])
    q = json.loads((ROOT / 'analysis_v21/H76_q38b/req/av734q38b.json').read_text())
    q.update(job_id='v21_h83_av734q38b2', kernel_dir='analysis_v21/H83_q38brehearsal/kernel_Av734q38b2', download_dir='out/v21/H83/kernel_out_Av734q38b2',
             outputs=['out/v21/H83/kernel_out_Av734q38b2/submission.parquet', 'out/v21/H83/kernel_out_Av734q38b2/variant-proof.json'],
             title='(H83: Av734q38b 셀 바이트 그대로 + ipynb metadata.kaggle 다듬음(이미지 핀 31523 뺌) = 리허설 q38brehearsalc와 같은 이미지) ' + q['title'])
    s = json.loads((ROOT / 'analysis_v21/H76_q38b/req/submit_av734q38b.json').read_text())
    s.update(job_id='v21_h83_av734q38b2_submit', kernel='blkbeansoymilk/ntl-v21-h83-av734q38b2', kernel_version=1,
             title='(H83 다듬은 판 av734q38b2) ' + s['title'])
    for name, d in (('rehearsal_c.json', r), ('av734q38b2.json', q), ('submit_av734q38b2.json', s)):
        (HERE / 'req' / name).write_text(json.dumps(d, ensure_ascii=False, indent=2) + '\n')
        errs = expq.validate(d, cfg)[0]; check(f'expq.validate {name}', not errs, errs)
    json.dump(res, open(HERE / 'build_trim_h83.json', 'w'), indent=1)
    print('== TRIM H83', 'PASS' if ok else 'FAIL', '==')


if __name__ == '__main__':
    main()
