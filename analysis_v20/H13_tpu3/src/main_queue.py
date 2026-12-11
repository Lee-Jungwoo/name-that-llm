# ---- the queue (v20-H13): the model prepared in the background; per run ONE process (ntl_spmd.py) owns every chip:
#      stage 1 once (SPMD mesh data x model), then the 6 stage-2 jobs one after the other. A retry re-uses what is done. R58: runs after the
#      first are fitted to the time left (measured speed of q14v5). ----
import threading
PJRT = ENV('H12_PJRT_DEVICE', 'TPU')   # CPU only for the Kaggle CPU check of the torch_xla code path
def run_env():
    return dict(os.environ, TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='8', PJRT_DEVICE=PJRT, PT_XLA_DEBUG_LEVEL='1', H12_THREADS=ENV('H12_THREADS', '8'))
if REQUIRE_XLA and SPMD_BACKEND == 'cpu': raise RuntimeError('REQUIRE_XLA with the cpu backend')
print('backend %s | TP %d | chips seen %d' % (SPMD_BACKEND, TP, len(CHIPS)), flush=True)

STATUS = {m: 'queued' for m in MODELS}; MCFG = {}; LOCK = threading.Lock(); DEADLINE = T0 + TIME_LIMIT_H * 3600
def preparer():
    for m in MODELS:
        if time.time() > DEADLINE: return
        with LOCK: STATUS[m] = 'preparing'
        try:
            mc = prep_model(m)
            with LOCK: MCFG[m] = mc; STATUS[m] = 'ready'
        except Exception as e:
            print('!!! PREP FAILED %s: %s' % (m, str(e)[:500]), flush=True)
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
        if line.startswith('[sp') or 'Error' in line or 'Traceback' in line or 'Killed' in line or 'RESOURCE_EXHAUSTED' in line: print(line, flush=True)
    rec['pos'] = len(txt)
def tail(p, n=25):
    try: return '\n'.join(open(p).read().splitlines()[-n:])
    except Exception: return '(no log)'

MEAS = {}; DONE, FAILED, SKIPPED = [], [], []
def run_one(rd, epochs, s2_reserve_h):
    """one run = stage 1 + 6 stage-2 jobs in one ntl_spmd.py process; try 2 (BS_RETRY slices) re-uses the done stage 1 / jobs"""
    run = rd['name']; s1p = '%s/stage1/%s_s1.pt' % (WORK, run)
    for tr in range(1, MAX_TRIES + 1):
        R = dict(MODEL=rd['model'], A_NAME=rd['a_name'], EPOCHS1=epochs, LR_SCALE=rd['lr_mult'], INIT=('%s/stage1/%s_s1.pt' % (WORK, rd['init'])) if rd['init'] else '',
                 S1_PATH=s1p, SEED_ADD=rd['seed_add'], S1_DEADLINE=DEADLINE - (s2_reserve_h * 1.3 * 3600 + 600), MODE=SPMD_BACKEND)
        json.dump(R, open('%s/runs/%s.json' % (WORK, run), 'w'))
        lp = '%s/logs/%s_try%d.log' % (WORK, run, tr); lf = open(lp, 'w')
        stage('START %s: backend %s, try %d, stage-1 epochs %.3f, lr x %.2f | left %.2f h | stage-1 stop at %.2f h' % (run, SPMD_BACKEND, tr, epochs, R['LR_SCALE'], left_h(), (R['S1_DEADLINE'] - T0) / 3600))
        p = subprocess.Popen([sys.executable, 'ntl_spmd.py', WORK + '/cfg.json', run, str(tr), SPMD_BACKEND], stdout=lf, stderr=subprocess.STDOUT, env=run_env())
        rec = dict(log=lp, pos=0)
        while p.poll() is None:
            stream(rec)
            if time.time() > DEADLINE - 120: print('!!! %s past the time limit -> killed' % run, flush=True); p.kill(); break
            time.sleep(10)
        p.wait(); lf.close(); stream(rec)
        jobs = [f for f in FOLDS if os.path.exists('%s/runs/%s_%s_done' % (WORK, run, f))]
        s1ok = os.path.exists('%s/runs/%s_s1_done.json' % (WORK, run))
        if p.returncode == 0 and s1ok and len(jobs) == len(FOLDS): return True
        txt = open(lp).read(); oom = 'RESOURCE_EXHAUSTED' in txt or 'out of memory' in txt.lower() or p.returncode in (-9, 137)
        print('!!! [%.2f h] %s try %d: exit %s%s | stage 1 %s | jobs done %s. Last lines:\n%s' % (hours(), run, tr, p.returncode, ' (OUT OF MEMORY)' if oom else '', 'done' if s1ok else 'not done', jobs, tail(lp)), flush=True)
        if os.path.exists('%s/runs/%s_guard_stop' % (WORK, run)): print('!!! %s stopped by the recompilation guard: not retried' % run, flush=True); return False
        if left_h() < 0.5: return False
    return False

stage('queue: runs %s, %d jobs each | backend %s, TP %d | time limit %.2f h' % ([r['name'] for r in RUNS], len(FOLDS), SPMD_BACKEND, TP, TIME_LIMIT_H))
QUICK_FORCE = QUICK and ENV('H12_QUICK_FORCE', '1') == '1'
for rd in RUNS:
    run = rd['name']
    if rd['init'] and rd['init'] not in MEAS: SKIPPED.append((run, 'no stage 1 of %s' % rd['init'])); stage('SKIP %s: %s' % SKIPPED[-1]); continue
    if not wait_model(rd['model']): SKIPPED.append((run, 'model %s not ready (%s)' % (rd['model'], STATUS[rd['model']]))); stage('SKIP %s: %s' % SKIPPED[-1]); continue
    ref = MEAS.get('q14v5')
    s2_est = ref['s2_h'] if ref else (0.9 if REQUIRE_XLA else 0.1)
    left = left_h() - RESULTS_H
    if rd['epochs'] is not None or QUICK_FORCE: ep = rd['epochs'] if rd['epochs'] is not None else rd['max_epochs']
    elif left < rd['min_left_h']: SKIPPED.append((run, 'left %.2f h < %.1f h' % (left, rd['min_left_h']))); stage('SKIP %s: %s' % SKIPPED[-1]); continue
    elif not ref: SKIPPED.append((run, 'no measured q14v5 speed')); stage('SKIP %s: %s' % SKIPPED[-1]); continue
    else:
        h_per_ep = ref['s1_h'] / max(1e-6, ref['s1_epochs'])
        ep = min(rd['max_epochs'], (left - s2_est * 1.3 - 0.35) / h_per_ep)
        if ep < rd['min_epochs']: SKIPPED.append((run, 'only %.2f epochs fit in %.2f h' % (ep, left))); stage('SKIP %s: %s' % SKIPPED[-1]); continue
        stage('PLAN %s: %.2f h left, stage 1 %.3f epochs (%.2f h/epoch from q14v5), stage 2 about %.2f h' % (run, left, ep, h_per_ep, s2_est))
    ok = run_one(rd, ep, s2_est)
    jobs = [f for f in FOLDS if os.path.exists('%s/runs/%s_%s_done' % (WORK, run, f))]; DONE += ['%s:%s' % (run, f) for f in jobs]
    if not ok: FAILED.append('%s (jobs done %d / %d)' % (run, len(jobs), len(FOLDS)))
    p1, p2 = '%s/runs/%s_s1_done.json' % (WORK, run), '%s/runs/%s_s2_done.json' % (WORK, run)
    if os.path.exists(p1):
        d1 = json.load(open(p1)); d2 = json.load(open(p2)) if os.path.exists(p2) else dict(hours=float('nan'))
        if not d1['stopped'] or run == 'q14v5':
            MEAS[run] = dict(rows_per_s=d1['rows_per_s'], s1_h=d1['hours'], s1_epochs=d1['epochs'] * d1['steps'] / max(1, d1['total']), s2_h=d2['hours'], done=len(jobs))
        stage('RUN FINISHED %s | stage 1 %.2f h (%d / %d steps, %.1f rows/s) | stage 2 %.2f h, jobs done %d / %d | output %.1f GB | left %.2f h' % (
            run, d1['hours'], d1['steps'], d1['total'], d1['rows_per_s'], d2['hours'], len(jobs), len(FOLDS), du_gb(KW), left_h()))
    json.dump(MEAS, open(OUT + '/measured.json', 'w'), indent=1)
stage('queue over | jobs done %d | failed %s | skipped %s' % (len(DONE), FAILED, SKIPPED))
