"""v21-H74 probe P driver (design 5c5e1b2 1장): the streamed V1 reader of H56 (mods/paired_reader.paired_read, the function
`v1_stage --streamed` calls) on 600 train rows in the test's place, with the scoring V1 window (left = 7,981 s at the start).
No IQ3 fallback, no APEX, no Kimi (NTL_KIMI=0, base_logits=None). Writes into --out:
  report.json  status history with times (reading_int4 -> reading_flash -> paired_complete | use_iq3_fallback + reason)
  int4_scores.npz / flash_scores.npz  copies of the two score files, taken just before check_scores reads them
  XT.npy, ids_kept.txt, ll.npy  the 115-column features built here and the in-sample PB-115 vote (path check only)
"""
import argparse, json, os, shutil, sys, time, traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


def main(argv=None, root=Path('/kaggle/input')):
    ap = argparse.ArgumentParser()
    ap.add_argument('--mods', required=True)
    ap.add_argument('--rows', required=True)
    ap.add_argument('--train-csv', required=True)
    ap.add_argument('--pb115-dir', required=True)
    ap.add_argument('--bin', required=True)
    ap.add_argument('--flash-segs', required=True)
    ap.add_argument('--work', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--window', type=float, default=8161.0)   # V1 start 6.533 h -> A's V1 deadline 8.8 h
    ap.add_argument('--reserve', type=float, default=180.0)   # v1_stage --reserve-s default (A does not pass it)
    ap.add_argument('--root', default=str(root))
    a = ap.parse_args(argv)
    root = Path(a.root)
    sys.path.insert(0, a.mods)
    import paired_reader as PR
    import v1_stage as V
    if os.environ.get('H74_STUB_DIR'):   # CPU dry-run only: stand-ins for the two GPU programs
        sys.path.insert(0, os.environ['H74_STUB_DIR'])
        import stub_h74
        stub_h74.install(PR)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic(); deadline = t0 + a.window
    rep = dict(design='5c5e1b2', window_s=a.window, reserve_s=a.reserve, history=[])

    def left():
        return deadline - time.monotonic() - a.reserve

    def save(**kw):
        kw = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in kw.items()}
        rep.update(kw)
        rep['history'].append(dict(t=round(time.monotonic() - t0, 1), **{k: v for k, v in kw.items() if not isinstance(v, (dict, list))}))
        (out / 'report.json').write_text(json.dumps(rep, indent=1, default=str))
        print('H74', json.dumps({k: v for k, v in kw.items() if not isinstance(v, dict)}, default=str), flush=True)

    tr = pd.read_csv(a.train_csv, dtype={'id': str})
    ids = Path(a.rows).read_text().split()
    frame = tr.set_index('id').loc[ids].reset_index()[['id', 'text']]
    frame['text'] = frame.text.fillna('').astype(str)
    labels = sorted(tr.model.unique())
    ns = SimpleNamespace(pb115_dir=a.pb115_dir, train_csv=a.train_csv, max_cover=1.0, fixed_s_flash=638.4, row_s_flash=0.01172,
                         min_texts=50, work=a.work, pipeline=str(Path(a.mods) / 'run_pipeline.py'), bin=a.bin, flash_segs=a.flash_segs)
    orig = PR.check_scores

    def check_scores(path, inputs, ids_, allow_shrink=False):
        name = 'flash_scores.npz' if allow_shrink else 'int4_scores.npz'
        shutil.copyfile(path, out / name)
        save(status=f'copied_{name[:-4]}', seconds_left=left())
        return orig(path, inputs, ids_, allow_shrink)

    PR.check_scores = check_scores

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
    print('H74 PROBE END', rep['status'], flush=True)


if __name__ == '__main__':
    main()
