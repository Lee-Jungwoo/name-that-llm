# ---- the queue (v20-H12): models prepared in the background; per run: stage 1 ONCE, data parallel over every chip (ntl_dp.py),
#      then stage 2 = 6 jobs '<run>:<fold>' (ntl_tpu.py), one process per chip. Runs after the first are fitted to the time left (R58). ----
import threading
try:
    import psutil
    def ram_free_gb(): return psutil.virtual_memory().available / 1e9
except Exception:
    def ram_free_gb(): return float(open('/proc/meminfo').read().split('MemAvailable:')[1].split()[0]) / 1e6
def du_gb(p): return sum(os.path.getsize(f) for f in glob.glob(p + '/**/*', recursive=True) if os.path.isfile(f)) / 1e9
PJRT = ENV('H12_PJRT_DEVICE', 'TPU')   # CPU only for the Kaggle CPU check of the torch_xla code path
def chip_env(i, n):
    e = dict(os.environ, TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4', PJRT_DEVICE=PJRT, PT_XLA_DEBUG_LEVEL='1')   # the reason of every compilation in the job log
    if n > 1:
        port = 8476 + 10 * i
        e.update(TPU_VISIBLE_CHIPS=str(i), TPU_VISIBLE_DEVICES=str(i), TPU_CHIPS_PER_PROCESS_BOUNDS='1,1,1', TPU_PROCESS_BOUNDS='1,1,1',
                 TPU_PROCESS_PORT=str(port), TPU_PROCESS_ADDRESSES='localhost:%d' % port, CLOUD_TPU_TASK_ID='0')
    return e
def dp_env():   # every chip visible: torch_xla.launch starts one process per chip
    return dict(os.environ, TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4', PJRT_DEVICE=PJRT, PT_XLA_DEBUG_LEVEL='1', H12_THREADS='4')

# probe: can every chip be used by its own process? (stage-2 jobs)
NCH = N_WORKERS or max(1, len(CHIPS))
if NCH > 1:
    _pp = [subprocess.Popen([sys.executable, 'ntl_tpu.py', WORK + '/cfg.json', 'probe', str(i)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=chip_env(i, NCH)) for i in range(NCH)]
    _rc = [p.wait() for p in _pp]
    print('probe exit codes:', _rc)
    if any(_rc):
        print('per-chip start failed -> one chip only'); print(_pp[_rc.index(next(r for r in _rc if r))].stdout.read().decode()[-1500:]); NCH = 1
DP_BACKEND = 'xla' if REQUIRE_XLA else ENV('H12_CPU_BACKEND', 'gloo')          # CPU test: gloo processes = the same code path
DP_WORLD = len(CHIPS) if REQUIRE_XLA else int(ENV('H12_CPU_WORLD', '2'))
if REQUIRE_XLA and len(CHIPS) < 2: DP_BACKEND, DP_WORLD = 'single', 1
if ENV('H12_DP_BACKEND'): DP_BACKEND = ENV('H12_DP_BACKEND'); DP_WORLD = int(ENV('H12_DP_WORLD', '1'))   # Kaggle CPU check: xla on PJRT CPU
print('stage 1 backend %s, world %d | stage 2 chips %d' % (DP_BACKEND, DP_WORLD, NCH), flush=True)

STATUS = {m: 'queued' for m in MODELS}; MCFG = {}; LOCK = threading.Lock(); DEADLINE = T0 + TIME_LIMIT_H * 3600
def preparer():
    for m in MODELS:
        while True:
            with LOCK: live = sum(1 for s in STATUS.values() if s in ('ready', 'preparing'))
            if (live < PREP_AHEAD and shutil.disk_usage(WORK).free / 1e9 > DISK_MIN_FREE_GB) or time.time() > DEADLINE: break
            time.sleep(10)
        if time.time() > DEADLINE: return
        with LOCK: STATUS[m] = 'preparing'
        try:
            mc = prep_model(m)
            with LOCK: MCFG[m] = mc; STATUS[m] = 'ready'
        except Exception as e:
            print('!!! PREP FAILED %s: %s' % (m, str(e)[:500]), flush=True); shutil.rmtree(WORK + '/hf_' + m, ignore_errors=True)
            with LOCK: STATUS[m] = 'prep_failed'
TH = threading.Thread(target=preparer, daemon=True); TH.start()

def left_h(): return (DEADLINE - time.time()) / 3600
def wait_model(m):
    while True:
        with LOCK: st = STATUS[m]
        if st == 'ready': return True
        if st == 'prep_failed' or time.time() > DEADLINE - 600: return False
        time.sleep(10)
def stream(rec):
    try: txt = open(rec['log']).read()
    except Exception: return
    for line in txt[rec['pos']:].splitlines():
        if line.startswith('[c') or line.startswith('[dp') or 'Error' in line or 'Traceback' in line or 'Killed' in line or 'RESOURCE_EXHAUSTED' in line: print(line, flush=True)
    rec['pos'] = len(txt)
def tail(p, n=25):
    try: return '\n'.join(open(p).read().splitlines()[-n:])
    except Exception: return '(no log)'

MEAS = {}; DONE, FAILED, SKIPPED = [], [], []
def run_stage1(rd, epochs, s2_reserve_h):
    """stage 1 of one run: data parallel (2 tries: batch BS, then BS_RETRY); if both fail -> one chip ('single', time-fitted)"""
    run = rd['name']; s1p = '%s/stage1/%s_s1.pt' % (WORK, run)
    modes = [(DP_BACKEND, DP_WORLD, 1, 1), (DP_BACKEND, DP_WORLD, 1, 2)] + ([('single', 1, 1, 1)] if DP_BACKEND != 'single' else [])
    for n_try, (be, world, accum, tr) in enumerate(modes, 1):
        ep = epochs
        if be == 'single' and DP_BACKEND != 'single':   # the fallback: global batch BS instead of world x BS -> fit the epochs to the time left
            sp = MEAS.get('_dp_rows_per_s_chip', 8.0 if REQUIRE_XLA else 1.0)
            ep = min(epochs, max(0.05, (left_h() - s2_reserve_h * 1.3 - 0.3) * 3600 * sp / NPOOL))
        R = dict(MODEL=rd['model'], A_NAME=rd['a_name'], EPOCHS1=ep, LR_SCALE=rd['lr_mult'] if be != 'single' else rd['lr_mult'] / 2.0,
                 INIT=('%s/stage1/%s_s1.pt' % (WORK, rd['init'])) if rd['init'] else '', S1_PATH=s1p, SEED_ADD=rd['seed_add'],
                 S1_DEADLINE=DEADLINE - (s2_reserve_h * 1.3 * 3600 + 600), MODE=be)
        json.dump(R, open('%s/runs/%s.json' % (WORK, run), 'w'))
        for f in (s1p, '%s/runs/%s_s1_done.json' % (WORK, run)):
            if os.path.exists(f): os.remove(f)
        lp = '%s/logs/%s_s1_try%d.log' % (WORK, run, n_try); lf = open(lp, 'w')
        env = dp_env() if be == 'xla' else (chip_env(0, NCH) if REQUIRE_XLA else dict(os.environ))
        stage('START stage 1 %s: backend %s, world %d, accum %d, try %d, epochs %.3f, lr x %.2f | left %.2f h | stage-1 stop at %.2f h' % (
            run, be, world, accum, tr, ep, R['LR_SCALE'], left_h(), (R['S1_DEADLINE'] - T0) / 3600))
        p = subprocess.Popen([sys.executable, 'ntl_dp.py', WORK + '/cfg.json', run, str(tr), be, str(world), str(accum)], stdout=lf, stderr=subprocess.STDOUT, env=env)
        rec = dict(log=lp, pos=0); last_size, last_change = 0, time.time()
        while p.poll() is None:
            stream(rec); sz = os.path.getsize(lp)
            if sz != last_size: last_size, last_change = sz, time.time()
            if time.time() > DEADLINE - 120 or (time.time() > R['S1_DEADLINE'] + 1800 and time.time() - last_change > 1800):
                print('!!! stage 1 %s past its time (or silent 30 min after its stop time) -> killed' % run, flush=True); p.kill(); break
            time.sleep(10)
        p.wait(); lf.close(); stream(rec)
        ok = p.returncode == 0 and os.path.exists(s1p) and os.path.exists('%s/runs/%s_s1_done.json' % (WORK, run))
        if ok:
            d = json.load(open('%s/runs/%s_s1_done.json' % (WORK, run)))
            if be != 'single': MEAS['_dp_rows_per_s_chip'] = d['rows_per_s'] / max(1, d['world'])
            stage('stage 1 %s done: %.2f h, %d / %d steps%s, %.1f rows/s, BA_zero %s' % (run, d['hours'], d['steps'], d['total'], ' (STOPPED)' if d['stopped'] else '', d['rows_per_s'], d['bz']))
            return d
        print('!!! [%.2f h] stage 1 %s FAILED (backend %s, try %d, exit %s). Last lines:\n%s' % (hours(), run, be, tr, p.returncode, tail(lp)), flush=True)
        if os.path.exists('%s/runs/%s_guard_stop' % (WORK, run)): print('!!! %s stopped by the recompilation guard: not retried' % run, flush=True); return None
        if left_h() < s2_reserve_h * 1.3 + 0.5: return None
    return None

def run_stage2(rd):
    run = rd['name']; queue = [run + ':' + f for f in FOLDS]; tries = {j: 0 for j in queue}; running = {}; free = list(range(NCH)); last_start = 0.0; t0 = time.time()
    done = []
    while queue or running:
        now = time.time()
        if queue and free and now - last_start > START_GAP_S and ram_free_gb() > RAM_MIN_FREE_GB and now < DEADLINE - 300:
            j = queue.pop(0); chip = free.pop(0); tries[j] += 1
            lp = '%s/logs/%s_try%d.log' % (WORK, j.replace(':', '_'), tries[j]); lf = open(lp, 'w')
            p = subprocess.Popen([sys.executable, 'ntl_tpu.py', WORK + '/cfg.json', 'train', str(chip), j, str(tries[j])], stdout=lf, stderr=subprocess.STDOUT, env=chip_env(chip, NCH))
            running[chip] = dict(p=p, job=j, log=lp, lf=lf, pos=0, t=now); last_start = now
            print('[%.2f h] START %s on chip %d (try %d) | RAM free %.0f GB | running %d' % (hours(), j, chip, tries[j], ram_free_gb(), len(running)), flush=True)
        for chip in list(running):
            rec = running[chip]; stream(rec); rc = rec['p'].poll()
            if rc is None: continue
            rec['lf'].close(); stream(rec); del running[chip]; j = rec['job']; f = j.split(':')[1]
            ok = rc == 0 and os.path.exists('%s/%s/job_%s.npz' % (OUT, run, f)) and os.path.exists('%s/%s/%s/heads.pt' % (WSTAGE, run, rd['a_name'] + ('' if f == 'full' else '_' + f)))
            if ok: done.append(j); DONE.append(j)
            else:
                txt = open(rec['log']).read(); oom = 'RESOURCE_EXHAUSTED' in txt or 'out of memory' in txt.lower() or rc in (-9, 137)
                print('!!! [%.2f h] FAILED %s on chip %d, exit %s, try %d%s. Last lines:\n%s' % (hours(), j, chip, rc, tries[j], ' (OUT OF MEMORY)' if oom else '', '\n'.join(txt.splitlines()[-20:])), flush=True)
                if tries[j] < MAX_TRIES and time.time() < DEADLINE - 600: queue.insert(0, j)
                else: FAILED.append(j)
            time.sleep(10); free.append(chip)
        if time.time() > DEADLINE - 300 and queue:
            for j in queue: FAILED.append(j); print('!!! %s not started: no time left' % j, flush=True)
            queue = []
        time.sleep(5)
    return (time.time() - t0) / 3600, done

stage('queue: runs %s, %d jobs each | stage 1 %s x %d | stage 2 on %d chips | time limit %.2f h' % ([r['name'] for r in RUNS], len(FOLDS), DP_BACKEND, DP_WORLD, NCH, TIME_LIMIT_H))
QUICK_FORCE = QUICK and ENV('H12_QUICK_FORCE', '1') == '1'
for rd in RUNS:
    run = rd['name']
    if rd['init'] and rd['init'] not in MEAS: SKIPPED.append((run, 'no stage 1 of %s' % rd['init'])); stage('SKIP %s: %s' % SKIPPED[-1]); continue
    if not wait_model(rd['model']): SKIPPED.append((run, 'model %s not ready (%s)' % (rd['model'], STATUS[rd['model']]))); stage('SKIP %s: %s' % SKIPPED[-1]); continue
    ref = MEAS.get('q8v5'); slow = rd.get('slow', 1.0)
    s2_est = (ref['s2_h'] * slow) if ref else (0.6 if REQUIRE_XLA else 0.05)
    left = left_h() - RESULTS_H
    if rd['epochs'] is not None or QUICK_FORCE: ep = rd['epochs'] if rd['epochs'] is not None else rd['max_epochs']
    elif left < rd['min_left_h']: SKIPPED.append((run, 'left %.2f h < %.1f h' % (left, rd['min_left_h']))); stage('SKIP %s: %s' % SKIPPED[-1]); continue
    elif not ref: SKIPPED.append((run, 'no measured q8v5 speed')); stage('SKIP %s: %s' % SKIPPED[-1]); continue
    else:
        h_per_ep = NPOOL / (ref['rows_per_s'] / slow) / 3600
        ep = min(rd['max_epochs'], (left - s2_est * 1.3 - 0.35) / h_per_ep)
        if ep < rd['min_epochs']: SKIPPED.append((run, 'only %.2f epochs fit in %.2f h' % (ep, left))); stage('SKIP %s: %s' % SKIPPED[-1]); continue
        stage('PLAN %s: %.2f h left, stage 1 %.3f epochs (%.2f h/epoch from q8v5 x %.2f), stage 2 about %.2f h' % (run, left, ep, h_per_ep, slow, s2_est))
    d = run_stage1(rd, ep, s2_est)
    if d is None: FAILED.append(run + ':stage1'); continue
    s2h, done = run_stage2(rd)
    MEAS[run] = dict(rows_per_s=d['rows_per_s'], s1_h=d['hours'], s2_h=s2h, done=len(done))
    stage('RUN FINISHED %s | stage 1 %.2f h | stage 2 %.2f h, jobs done %d / %d | output %.1f GB | left %.2f h' % (run, d['hours'], s2h, len(done), len(FOLDS), du_gb(KW), left_h()))
    json.dump(MEAS, open(OUT + '/measured.json', 'w'), indent=1)
stage('queue over | done %d | failed %s | skipped %s' % (len(DONE), FAILED, SKIPPED))
