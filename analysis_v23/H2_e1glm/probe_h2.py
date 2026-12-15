"""v23-H2 P0 driver (design 2cbc34e 3장): the streamed V1 reader of the S1 kernel (its paired_reader.py / stream_author.py cells,
TOKEN_LIMIT 280,000 · group_limit 145,000) on 1,980 train rows in the test's place = the 50 % scoring queue (274,041 INT4 positions).
Calls paired_reader.paired_read exactly as `v1_stage --streamed` does (no IQ3 fallback, no Kimi: NTL_KIMI=0, base_logits=None).
Rehearsal switch (the only difference to a scoring run): Flash IQ3 reads the first FLASH_ROWS rows of the same locked INT4 token queue
(all 6 segments, no shrink); check_scores takes them as a kept prefix (allow_shrink), so the 115 features, the fit and every check run
on the real path. The Flash time of the whole 50 % queue is extrapolated with the linear author model (k = measured / plan).
Writes into --out: report.json, int4_scores.npz, flash_scores.npz, flash_timing.json, XT.npy, ll.npy, ids_kept.txt, vram.json.
"""
import argparse, json, os, shutil, subprocess, sys, threading, time, traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

FLASH_ROWS = 600


def vram_poll(out, stop, every=5.0):
    peak = {}
    while not stop.is_set():
        try:
            r = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,memory.total', '--format=csv,noheader,nounits'],
                               capture_output=True, text=True, timeout=20).stdout
            for line in r.strip().splitlines():
                i, used, total = [x.strip() for x in line.split(',')]
                p = peak.setdefault(i, dict(max_used_mib=0, total_mib=int(total)))
                p['max_used_mib'] = max(p['max_used_mib'], int(used))
            (out / 'vram.json').write_text(json.dumps(peak, indent=1))
        except Exception as e:  # CPU dry-run has no nvidia-smi
            (out / 'vram.json').write_text(json.dumps(dict(error=repr(e)[:200])))
        stop.wait(every)


def main(argv=None, root=Path('/kaggle/input')):
    ap = argparse.ArgumentParser()
    for k in ('--mods', '--rows', '--train-csv', '--pb115-dir', '--bin', '--flash-segs', '--work', '--out'):
        ap.add_argument(k, required=True)
    ap.add_argument('--window', type=float, default=8700.0)   # internal clock only: queue_size admits all 1,980 rows (needs >= 8,360)
    ap.add_argument('--reserve', type=float, default=180.0)
    ap.add_argument('--flash-rows', type=int, default=FLASH_ROWS)
    ap.add_argument('--root', default=str(root))
    a = ap.parse_args(argv)
    root = Path(a.root)
    sys.path.insert(0, a.mods)
    import paired_reader as PR
    import v1_stage as V
    if os.environ.get('H2_STUB_DIR'):   # CPU dry-run only: stand-ins for the two GPU programs (H74 stubs)
        sys.path.insert(0, os.environ['H2_STUB_DIR'])
        import stub_h74
        stub_h74.install(PR)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    stop = threading.Event(); th = threading.Thread(target=vram_poll, args=(out, stop), daemon=True); th.start()
    t0 = time.monotonic(); deadline = t0 + a.window
    rep = dict(design='2cbc34e', window_s=a.window, reserve_s=a.reserve, flash_rows=a.flash_rows,
               token_limit=PR.TOKEN_LIMIT, history=[])

    def left():
        return deadline - time.monotonic() - a.reserve

    def save(**kw):
        kw = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in kw.items()}
        rep.update(kw)
        rep['history'].append(dict(t=round(time.monotonic() - t0, 1), **{k: v for k, v in kw.items() if not isinstance(v, (dict, list))}))
        (out / 'report.json').write_text(json.dumps(rep, indent=1, default=str))
        print('H2', json.dumps({k: v for k, v in kw.items() if not isinstance(v, dict)}, default=str), flush=True)

    tr = pd.read_csv(a.train_csv, dtype={'id': str})
    ids = Path(a.rows).read_text().split()
    frame = tr.set_index('id').loc[ids].reset_index()[['id', 'text']]
    frame['text'] = frame.text.fillna('').astype(str)
    labels = sorted(tr.model.unique())
    ns = SimpleNamespace(pb115_dir=a.pb115_dir, train_csv=a.train_csv, max_cover=1.0, fixed_s_flash=638.4, row_s_flash=0.01172,
                         min_texts=50, work=a.work, pipeline=str(Path(a.mods) / 'run_pipeline.py'), bin=a.bin, flash_segs=a.flash_segs)
    orig_check, orig_flash = PR.check_scores, PR.flash_command

    def check_scores(path, inputs, ids_, allow_shrink=False):
        name = 'flash_scores.npz' if allow_shrink else 'int4_scores.npz'
        shutil.copyfile(path, out / name)
        if allow_shrink and (Path(path).parent / 'flash_timing.json').exists():
            shutil.copyfile(Path(path).parent / 'flash_timing.json', out / 'flash_timing.json')
        res = orig_check(path, inputs, ids_, allow_shrink)
        save(status=f'copied_{name[:-4]}', rows_scored=len(res), rows_requested=len(inputs), seconds_left=left())
        return res

    def flash_command(a_, work, inputs, frame_, timeout):   # rehearsal switch: Flash reads the first FLASH_ROWS rows of the queue
        import segio
        rows = segio.read_tokens(inputs)[: a.flash_rows]
        sub = Path(work) / 'flash-p0.bin'; segio.write_tokens(sub, rows)
        sigma = int(sum(len(x) for x, p in rows))   # Flash positions incl. prefix = the author plan's unit
        save(status='flash_subset', flash_rows_requested=len(rows), flash_positions=sigma, flash_timeout=timeout)
        t = time.monotonic()
        try:
            return orig_flash(a_, work, sub, frame_.iloc[: a.flash_rows], timeout)
        finally:
            save(status='flash_returned', flash_wall_s=time.monotonic() - t)
            if (Path(work) / 'flash_timing.json').exists():
                shutil.copyfile(Path(work) / 'flash_timing.json', out / 'flash_timing.json')

    PR.check_scores, PR.flash_command = check_scores, flash_command

    def predict(X, y, XT, n):
        np.save(out / 'XT.npy', XT)
        t = time.monotonic(); ll = V.predict_pb115(X, y, XT, n)
        np.save(out / 'll.npy', ll)
        save(status='fit_done', fit_s=time.monotonic() - t)
        return ll

    save(status='started', n_rows=len(frame), seconds_left=left(), gpus=os.environ.get('CUDA_VISIBLE_DEVICES', 'all'))
    try:
        sel, ll, timing = PR.paired_read(ns, frame, np.arange(len(frame)), labels, left, save, predict, root=root, base_logits=None)
        kept = frame.id.iloc[sel].tolist()
        (out / 'ids_kept.txt').write_text('\n'.join(kept) + '\n')
        save(status='paired_complete', n_kept=len(kept), timing=timing, flash_seconds=timing['flash'], labels=labels, seconds_left=left())
    except Exception as exc:
        save(status='use_iq3_fallback', streamed_reason=repr(exc)[:600], traceback=traceback.format_exc()[-3000:], seconds_left=left())
    stop.set(); th.join(30)
    print('H2 PROBE END', rep['status'], flush=True)


if __name__ == '__main__':
    main()
