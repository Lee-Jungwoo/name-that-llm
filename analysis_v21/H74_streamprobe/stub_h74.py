"""v21-H74 CPU dry-run only (never in the kernel): stand-ins for the two GPU programs of paired_reader, same file formats
(H56 dryrun stubs), selected by H74_STUB_MODE = ok | raise_int4 | sleep. LightGBM forced to one thread."""
import os, time
import numpy as np


def install(PR):
    import segio, lightgbm
    _L = lightgbm.LGBMClassifier

    class L1(_L):
        def __init__(self, **kw):
            kw['n_jobs'] = 1; super().__init__(**kw)
    lightgbm.LGBMClassifier = L1
    mode = os.environ.get('H74_STUB_MODE', 'ok')

    def stream(inputs, scores, roots, timeout):
        if mode == 'sleep':
            time.sleep(600)
        seqs = segio.read_tokens(inputs); rs = np.random.RandomState(len(seqs))
        toks = np.concatenate([a[p:] for a, p in seqs]); m = len(toks)
        vals = np.column_stack([-np.abs(rs.normal(1.5, 1, m)), np.abs(rs.normal(2, 1, m)), np.abs(rs.normal(4, 1, m)), (rs.rand(m) < .5).astype(float)])
        off = np.concatenate([[0], np.cumsum([len(a) - p for a, p in seqs])])
        np.savez(scores, scores=vals.astype(np.float32), offsets=off, tokens=toks)
        print(f'stub INT4: {len(seqs)} rows, {m} tokens, timeout {timeout:.0f}', flush=True)
        if mode == 'raise_int4':
            raise RuntimeError('stub: INT4 reader failed')

    def flash(a, work, inputs, frame, timeout):
        seqs = segio.read_tokens(inputs); rs = np.random.RandomState(7)
        toks = np.concatenate([x[p:] for x, p in seqs]); m = len(toks)
        vals = np.column_stack([-np.abs(rs.normal(1.6, 1, m)), np.abs(rs.normal(2, 1, m)), np.abs(rs.normal(4, 1, m)), rs.randint(0, 20, m).astype(float)])
        off = np.concatenate([[0], np.cumsum([len(x) - p for x, p in seqs])])
        np.savez(work / 'flash_scores.npz', scores=vals.astype(np.float32), offsets=off, tokens=toks, ids=frame.id.to_numpy(dtype=str))
        print(f'stub Flash: {len(seqs)} rows, budget {timeout:.0f}', flush=True)

    PR.stream_command, PR.flash_command = stream, flash
