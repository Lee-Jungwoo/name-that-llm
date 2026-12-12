"""v21-H8 probe wrapper (v19-H7 probe_run.py + /proc/meminfo samples): run the V1 payload's run_pipeline.py unchanged, with every ntl-segrun call timed.

    python probe_run.py PROBE_JSON <run_pipeline.py arguments...>

The payload directory is H7_V1_DIR (env). For every ntl-segrun call this records the time until the binary prints
"context ready" (load: weights read and offloaded) and the rest (compute). A thread samples nvidia-smi every second
(memory used, utilization per GPU). Everything goes to PROBE_JSON; the exit code is run_pipeline's (3 = budget).
"""
import json
import os
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.environ['H8_V1_DIR'])
import run_pipeline as rp  # noqa: E402

CALLS = []
SAMPLES = []
MEM = []
_STOP = threading.Event()
_orig_run = rp.run


def _timed_run(cmd, log, timeout=None, on_ready=None):
    t0 = time.time()
    model = cmd[cmd.index('--model') + 1] if '--model' in cmd else ''
    rec = {'sub': cmd[1], 'model': os.path.basename(model), 't0': t0, 'pack': '--pack' in cmd,
           'seq_batch': cmd[cmd.index('--seq-batch') + 1] if '--seq-batch' in cmd else None}

    def ready():
        rec['ready_s'] = time.time() - t0
        if on_ready is not None:
            on_ready()
    try:
        dt = _orig_run(cmd, log, timeout, ready)
    except BaseException as e:
        rec['error'] = repr(e)[:400]
        rec['dt'] = time.time() - t0
        CALLS.append(rec)
        raise
    rec['dt'] = dt
    CALLS.append(rec)
    return dt


rp.run = _timed_run


def _sampler():
    q = ['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu', '--format=csv,noheader,nounits']
    while not _STOP.is_set():
        try:
            out = subprocess.run(q, capture_output=True, text=True, timeout=10).stdout
            t = time.time()
            for line in out.strip().splitlines():
                i, m, u = [x.strip() for x in line.split(',')]
                SAMPLES.append((t, int(i), float(m), float(u)))
        except Exception:
            pass
        try:
            kv = {}
            with open('/proc/meminfo') as f:
                for line in f:
                    k, v = line.split(':', 1)
                    kv[k] = int(v.split()[0])
            MEM.append((time.time(), kv['MemTotal'], kv['MemAvailable'], kv.get('Cached', 0)))
        except Exception:
            pass
        _STOP.wait(1.0)


def main():
    probe_json = sys.argv[1]
    sys.argv = [rp.__file__] + sys.argv[2:]
    th = threading.Thread(target=_sampler, daemon=True)
    th.start()
    t0 = time.time()
    code, err = 0, None
    try:
        rp.main()
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 1
    except BaseException as e:  # noqa: BLE001 - record, then fail
        code, err = 1, repr(e)[:800]
    _STOP.set()
    th.join(5)
    with open(probe_json, 'w') as f:
        json.dump({'t0': t0, 't1': time.time(), 'code': code, 'error': err, 'argv': sys.argv[1:],
                   'calls': CALLS, 'gpu_samples': SAMPLES, 'mem_samples': MEM}, f)
    print(f'probe_run: code {code}, {len(CALLS)} calls, {len(SAMPLES)} gpu samples, {time.time() - t0:.0f} s', flush=True)
    sys.exit(code)


if __name__ == '__main__':
    main()
