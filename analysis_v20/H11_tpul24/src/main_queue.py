# ---- the queue: the model prepared in the background, every job 'model:fold' = its own process on a free chip ----
import threading
try:
    import psutil
    def ram_free_gb(): return psutil.virtual_memory().available / 1e9
except Exception:
    def ram_free_gb(): return float(open('/proc/meminfo').read().split('MemAvailable:')[1].split()[0]) / 1e6
def du_gb(p): return sum(os.path.getsize(f) for f in glob.glob(p + '/**/*', recursive=True) if os.path.isfile(f)) / 1e9
def chip_env(i, n):
    e = dict(os.environ, TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4', PJRT_DEVICE='TPU', PT_XLA_DEBUG_LEVEL='1')   # the reason of every compilation in the job log
    if n > 1:
        port = 8476 + 10 * i
        e.update(TPU_VISIBLE_CHIPS=str(i), TPU_VISIBLE_DEVICES=str(i), TPU_CHIPS_PER_PROCESS_BOUNDS='1,1,1', TPU_PROCESS_BOUNDS='1,1,1',
                 TPU_PROCESS_PORT=str(port), TPU_PROCESS_ADDRESSES='localhost:%d' % port, CLOUD_TPU_TASK_ID='0')
    return e

# probe: can every chip be used by its own process?
NCH = N_WORKERS or max(1, len(CHIPS))
if NCH > 1:
    _pp = [subprocess.Popen([sys.executable, 'ntl_tpu.py', WORK + '/cfg.json', 'probe', str(i)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=chip_env(i, NCH)) for i in range(NCH)]
    _rc = [p.wait() for p in _pp]
    print('probe exit codes:', _rc)
    if any(_rc):
        print('per-chip start failed -> one chip only'); print(_pp[_rc.index(next(r for r in _rc if r))].stdout.read().decode()[-1500:]); NCH = 1

STATUS = {m: 'queued' for m in MODELS}; MCFG = {}; LOCK = threading.Lock()
def preparer():
    for m in MODELS:
        while True:
            with LOCK: live = sum(1 for s in STATUS.values() if s in ('ready', 'preparing'))
            if (live < PREP_AHEAD and shutil.disk_usage(WORK).free / 1e9 > DISK_MIN_FREE_GB) or time.time() > T0 + TIME_LIMIT_H * 3600: break
            time.sleep(10)
        if time.time() > T0 + TIME_LIMIT_H * 3600: return
        with LOCK: STATUS[m] = 'preparing'
        try:
            mc = prep_model(m)
            with LOCK: MCFG[m] = mc; STATUS[m] = 'ready'
        except Exception as e:
            print('!!! PREP FAILED %s: %s' % (m, str(e)[:500]), flush=True); shutil.rmtree(WORK + '/hf_' + m, ignore_errors=True)
            with LOCK: STATUS[m] = 'prep_failed'
TH = threading.Thread(target=preparer, daemon=True); TH.start()

QUEUE = [m + ':' + f for m in MODELS for f in FOLDS]; TRIES = {j: 0 for j in QUEUE}
RUNNING = {}; FREE = list(range(NCH)); DONE, FAILED = [], []
MAX_PAR = NCH; last_start = 0.0; last_sum = time.time(); DEADLINE = T0 + TIME_LIMIT_H * 3600

def finish_model(m):
    if os.path.exists(WORK + '/meta_%s.npz' % m): os.remove(WORK + '/meta_%s.npz' % m)
    with LOCK: STATUS[m] = 'finished'
    stage('MODEL FINISHED %s | jobs done %d/%d | output %.1f GB' % (m, sum(j.startswith(m + ':') for j in DONE), len(FOLDS), du_gb(KW)))

def startable():
    with LOCK:
        for i, j in enumerate(QUEUE):
            if STATUS[j.split(':')[0]] == 'ready': return i
    return None
def stream(rec):
    try: txt = open(rec['log']).read()
    except Exception: return
    for line in txt[rec['pos']:].splitlines():
        if line.startswith('[c') or 'Error' in line or 'Traceback' in line or 'Killed' in line or 'RESOURCE_EXHAUSTED' in line: print(line, flush=True)
    rec['pos'] = len(txt)

stage('queue: %d jobs on %d chips' % (len(QUEUE), NCH))
while True:
    now = time.time()
    with LOCK: bad = [m for m, s in STATUS.items() if s == 'prep_failed']
    for j in [j for j in QUEUE if j.split(':')[0] in bad]: QUEUE.remove(j); FAILED.append(j)
    for m in bad:
        with LOCK: STATUS[m] = 'finished'
    i = startable()
    if i is not None and FREE and len(RUNNING) < MAX_PAR and now - last_start > START_GAP_S and ram_free_gb() > RAM_MIN_FREE_GB and now < DEADLINE - 300:
        j = QUEUE.pop(i); chip = FREE.pop(0); TRIES[j] += 1
        lp = '%s/logs/%s_try%d.log' % (WORK, j.replace(':', '_'), TRIES[j]); lf = open(lp, 'w')
        p = subprocess.Popen([sys.executable, 'ntl_tpu.py', WORK + '/cfg.json', 'train', str(chip), j, str(TRIES[j])], stdout=lf, stderr=subprocess.STDOUT, env=chip_env(chip, NCH))
        RUNNING[chip] = dict(p=p, job=j, log=lp, lf=lf, pos=0, t=now); last_start = now
        print('[%.2f h] START %s on chip %d (try %d) | RAM free %.0f GB | running %d' % (hours(), j, chip, TRIES[j], ram_free_gb(), len(RUNNING)), flush=True)
    for chip in list(RUNNING):
        rec = RUNNING[chip]; stream(rec); rc = rec['p'].poll()
        if rc is None: continue
        rec['lf'].close(); stream(rec); del RUNNING[chip]; j = rec['job']; m, f = j.split(':')
        ok = rc == 0 and os.path.exists('%s/%s/job_%s.npz' % (OUT, m, f)) and os.path.exists('%s/%s/%s/heads.pt' % (WSTAGE, m, A_NAME + ('' if f == 'full' else '_' + f)))
        if ok: DONE.append(j)
        else:
            txt = open(rec['log']).read()
            oom = 'RESOURCE_EXHAUSTED' in txt or 'out of memory' in txt.lower() or rc in (-9, 137)
            print('!!! [%.2f h] FAILED %s on chip %d, exit %s, try %d%s. Last lines:\n%s' % (hours(), j, chip, rc, TRIES[j], ' (OUT OF MEMORY)' if oom else '', '\n'.join(txt.splitlines()[-20:])), flush=True)
            if rc == 3: FAILED.append(j); print('!!! %s stopped by the recompilation guard: not retried' % j, flush=True)
            elif TRIES[j] < MAX_TRIES and time.time() < DEADLINE - 600: QUEUE.insert(0, j)
            else: FAILED.append(j)
        time.sleep(10); FREE.append(chip)
        if not any(x.startswith(m + ':') for x in QUEUE) and not any(r['job'].startswith(m + ':') for r in RUNNING.values()): finish_model(m)
    if now - last_sum > 600:
        last_sum = now
        with LOCK: st = dict(STATUS)
        print('[%.2f h] SUMMARY done %d | running %d %s | queued %d | failed %d | RAM free %.0f GB | output %.1f GB | models %s' % (
            hours(), len(DONE), len(RUNNING), [r['job'] for r in RUNNING.values()], len(QUEUE), len(FAILED), ram_free_gb(), du_gb(KW), {k: v for k, v in st.items() if v != 'finished'}), flush=True)
    with LOCK: pending_prep = any(s in ('queued', 'preparing') for s in STATUS.values())
    if not RUNNING and (not QUEUE or time.time() > DEADLINE - 300) and not (QUEUE and pending_prep and time.time() < DEADLINE - 300): break
    time.sleep(5)
for m in MODELS:
    with LOCK: s = STATUS[m]
    if s == 'ready': finish_model(m)
stage('queue over | done %d | failed %d %s | not started %d %s' % (len(DONE), len(FAILED), FAILED, len(QUEUE), QUEUE))
