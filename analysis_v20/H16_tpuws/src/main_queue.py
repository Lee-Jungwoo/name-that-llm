# ---- the queue (v20-H16, design 4.1): models prepared in the background in run order; items in priority order:
#      one-chip jobs '<run>:<fold>' (8B cells, ntl_ws.py xla1, one process per chip) and SPMD items '<run>' (q14v5: all 6 jobs in one process
#      over every chip). An SPMD item starts only when every chip is free; while it waits, a later one-chip job may fill an idle chip if it
#      ends <= the latest end of the jobs running when the (ready) SPMD item first waited + BACKFILL_H (fixed then: backfills do not chain past it).
#      An item starts only if the time left >= its estimate x 1.2 + 0.1 h. ----
import threading, ctypes
try:
    import psutil
    def ram_free_gb(): return psutil.virtual_memory().available / 1e9
except Exception:
    def ram_free_gb(): return float(open('/proc/meminfo').read().split('MemAvailable:')[1].split()[0]) / 1e6
PJRT = ENV('H12_PJRT_DEVICE', 'TPU')   # CPU only for the Kaggle CPU check of the torch_xla code path
def chip_env(i, n):
    e = dict(os.environ, TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4', PJRT_DEVICE=PJRT, PT_XLA_DEBUG_LEVEL='1')
    if n > 1 and PJRT == 'TPU':
        port = 8476 + 10 * i
        e.update(TPU_VISIBLE_CHIPS=str(i), TPU_VISIBLE_DEVICES=str(i), TPU_CHIPS_PER_PROCESS_BOUNDS='1,1,1', TPU_PROCESS_BOUNDS='1,1,1',
                 TPU_PROCESS_PORT=str(port), TPU_PROCESS_ADDRESSES='localhost:%d' % port, CLOUD_TPU_TASK_ID='0')
    return e
def all_env():   # every chip visible (SPMD)
    return dict(os.environ, TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='8', PJRT_DEVICE=PJRT, PT_XLA_DEBUG_LEVEL='1', H12_THREADS='8')
ONE_BACKEND = 'xla1' if REQUIRE_XLA else ENV('H16_CPU_ONE', 'cpu')
SP_BACKEND = 'spmd' if REQUIRE_XLA else ENV('H16_CPU_SP', 'cpu')
NCH = max(1, len(CHIPS)) if (REQUIRE_XLA and PJRT == 'TPU') else int(ENV('H16_CPU_SLOTS', '2'))   # CPU test / XLA-on-CPU check: scheduling slots only
if REQUIRE_XLA and PJRT == 'TPU' and NCH > 1:
    with open(WORK + '/probe.py', 'w') as fh:
        fh.write("import sys, torch_xla.core.xla_model as xm, torch\nd = xm.xla_device(); x = torch.randn(64, 64, device=d); v = float((x @ x).abs().mean().cpu()); print('probe ok', sys.argv[1], d, v)\n")
    _pp = [subprocess.Popen([sys.executable, WORK + '/probe.py', str(i)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=chip_env(i, NCH)) for i in range(NCH)]
    _rc = [p.wait() for p in _pp]
    print('probe exit codes:', _rc, flush=True)
    if any(_rc):
        print('per-chip start failed -> one chip at a time'); print(_pp[_rc.index(next(r for r in _rc if r))].stdout.read().decode()[-1500:]); NCH_ONE = 1
    else: NCH_ONE = NCH
else: NCH_ONE = NCH
print('one-chip backend %s on %d chips | SPMD backend %s over %d | runs %s' % (ONE_BACKEND, NCH_ONE, SP_BACKEND, NCH, [r['name'] for r in RUNS]), flush=True)

STATUS = {}; LOCK = threading.Lock(); DEADLINE = T0 + TIME_LIMIT_H * 3600
for rd in RUNS: STATUS.setdefault(rd['model'], 'queued')
def preparer():
    for m in list(STATUS):
        if time.time() > DEADLINE - 1800: return
        with LOCK: STATUS[m] = 'preparing'
        try:
            prep_model(m)
            with LOCK: STATUS[m] = 'ready'
        except Exception as e:
            print('!!! PREP FAILED %s: %s' % (m, str(e)[:500]), flush=True)
            with LOCK: STATUS[m] = 'prep_failed'
TH = threading.Thread(target=preparer, daemon=True); TH.start()
def left_h(): return (DEADLINE - time.time()) / 3600
def stream(rec):
    try: txt = open(rec['log']).read()
    except Exception: return
    for line in txt[rec['pos']:].splitlines():
        if line.startswith('[ws') or 'Error' in line or 'Traceback' in line or 'Killed' in line or 'RESOURCE_EXHAUSTED' in line: print(line, flush=True)
    rec['pos'] = len(txt)
def tail(p, n=25):
    try: return '\n'.join(open(p).read().splitlines()[-n:])
    except Exception: return '(no log)'
def job_status(run, f):
    p = '%s/%s/job_%s.json' % (OUT, run, f)
    try: return json.load(open(p)).get('status', '?')
    except Exception: return None

# items in priority order
ITEMS = []
for rd in RUNS:
    if rd['mode'] == 'spmd': ITEMS.append(dict(kind='spmd', run=rd['name'], rd=rd, jobs=list(FOLDS), tries=0))
    else: ITEMS += [dict(kind='one', run=rd['name'], rd=rd, jobs=[f], tries=0) for f in FOLDS]
SCALE = {}       # measured / estimated hours per cell
def est_h(it):
    return it['rd']['est_h'] * SCALE.get(it['rd']['cell'], 1.0)
RUNNING = {}     # chip(s) tuple -> rec
DONE, FAILED, SKIPPED = [], [], []
def free_chips(): return [c for c in range(NCH) if not any(c in k for k in RUNNING)]
def start(it, chips):
    it['tries'] += 1; tag = it['run'] + ':' + ','.join(it['jobs']) if it['kind'] == 'one' else it['run']
    lp = '%s/logs/%s_try%d.log' % (WORK, tag.replace(':', '_').replace(',', '-'), it['tries']); lf = open(lp, 'w')
    backend = ONE_BACKEND if it['kind'] == 'one' else SP_BACKEND
    env = chip_env(chips[0], NCH_ONE) if (it['kind'] == 'one' and REQUIRE_XLA) else (all_env() if REQUIRE_XLA else dict(os.environ))
    p = subprocess.Popen([sys.executable, 'ntl_ws.py', WORK + '/cfg.json', it['run'], ','.join(it['jobs']), str(it['tries']), backend], stdout=lf, stderr=subprocess.STDOUT, env=env)
    RUNNING[tuple(chips)] = dict(p=p, it=it, log=lp, lf=lf, pos=0, t=time.time(), end=time.time() + est_h(it) * 3600)
    print('[%.2f h] START %s on chip(s) %s (try %d, backend %s) | est %.2f h | left %.2f h | RAM free %.0f GB | disk free %.0f GB' % (
        hours(), tag, list(chips), it['tries'], backend, est_h(it), left_h(), ram_free_gb(), shutil.disk_usage(WORK).free / 1e9), flush=True)
def finish(chips, rec):
    it = rec['it']; rc = rec['p'].poll(); rec['lf'].close(); stream(rec); del RUNNING[chips]
    sts = {f: job_status(it['run'], f) for f in it['jobs']}
    crashed = [f for f, s in sts.items() if s is None]
    for f, s in sts.items():
        if s == 'done': DONE.append(it['run'] + ':' + f)
    h = (time.time() - rec['t']) / 3600
    if it['kind'] == 'one' and sts[it['jobs'][0]] == 'done' and it['rd']['cell'] not in SCALE:
        SCALE[it['rd']['cell']] = max(0.5, min(3.0, h / it['rd']['est_h'])); print('[%.2f h] measured %s: %.2f h per job -> estimates x %.2f' % (hours(), it['rd']['cell'], h, SCALE[it['rd']['cell']]), flush=True)
    if it['kind'] == 'spmd' and sts.get('f0') == 'done' and it['rd']['cell'] not in SCALE:
        try:
            jh = json.load(open('%s/%s/job_f0.json' % (OUT, it['run'])))['hours']; SCALE[it['rd']['cell']] = max(0.5, min(3.0, jh * 6 / it['rd']['est_h']))
        except Exception: pass
    print('[%.2f h] END %s exit %s | %.2f h | jobs %s' % (hours(), it['run'], rc, h, sts), flush=True)
    if crashed:
        txt = open(rec['log']).read(); oom = 'RESOURCE_EXHAUSTED' in txt or 'out of memory' in txt.lower() or 'hbm' in txt.lower() or rc in (-9, 137)
        print('!!! [%.2f h] %s crashed for %s, exit %s, try %d%s. Last lines:\n%s' % (hours(), it['run'], crashed, rc, it['tries'], ' (OUT OF MEMORY)' if oom else '', tail(rec['log'], 20)), flush=True)
        if it['tries'] < MAX_TRIES and left_h() > est_h(it) * 0.5 + 0.2: it['jobs'] = crashed if it['kind'] == 'one' else it['jobs']; ITEMS.insert(0, it)
        else: FAILED.extend(it['run'] + ':' + f for f in crashed)
    for f, s in sts.items():
        if s and s != 'done': FAILED.append('%s:%s (%s)' % (it['run'], f, s))
    try: ctypes.CDLL('libc.so.6').malloc_trim(0)
    except Exception: pass

stage('queue: %d items | one-chip slots %d | SPMD over %d | time limit %.2f h' % (len(ITEMS), NCH_ONE, NCH, TIME_LIMIT_H))
last_start = 0.0; last_sum = time.time(); BARRIER = {}
while ITEMS or RUNNING:
    for chips in list(RUNNING):
        rec = RUNNING[chips]; stream(rec)
        if rec['p'].poll() is not None: finish(chips, rec)
    now = time.time()
    if ITEMS and now - last_start > START_GAP_S and ram_free_gb() > RAM_MIN_FREE_GB:
        free = free_chips()
        for i, it in enumerate(ITEMS):
            with LOCK: st = STATUS.get(it['rd']['model'])
            if st == 'prep_failed':
                SKIPPED.append((it['run'], it['jobs'], 'model prep failed')); ITEMS.pop(i); break
            if left_h() - RESULTS_H < est_h(it) * 1.2 + 0.1:
                SKIPPED.append((it['run'], it['jobs'], 'left %.2f h < est %.2f h x 1.2 + 0.1' % (left_h(), est_h(it)))); print('[%.2f h] SKIP %s %s: %s' % ((hours(),) + SKIPPED[-1]), flush=True); ITEMS.pop(i); break
            if st != 'ready': continue          # a later item of a ready model may go (the queue never waits on one model's preparation)
            if it['kind'] == 'one':
                if not free or len(RUNNING) >= NCH_ONE: break
                blocker = next((x for x in ITEMS[:i] if x['kind'] == 'spmd' and STATUS.get(x['rd']['model']) in ('ready', 'preparing', 'queued')), None)
                if blocker is not None and RUNNING:
                    latest = max(r_['end'] for r_ in RUNNING.values())
                    if STATUS.get(blocker['rd']['model']) == 'ready':   # the bound is fixed when the ready SPMD item first waits (no chain of backfills past it)
                        latest = BARRIER.setdefault(blocker['run'], latest)
                    if now + est_h(it) * 3600 > latest + BACKFILL_H * 3600: continue     # would delay the waiting SPMD item too much
                ITEMS.pop(i); start(it, [free[0]]); last_start = now; break
            else:
                if len(free) < NCH: continue     # waits for every chip (later one-chip jobs may backfill, above)
                ITEMS.pop(i); start(it, list(range(NCH))); last_start = now; break
    if time.time() - last_sum > 600:
        last_sum = time.time()
        stage('SUMMARY running %s | queued %d | done %d | failed %s | models %s | RAM free %.0f GB | disk free %.0f GB | output %.1f GB | left %.2f h' % (
            ['%s:%s' % (r_['it']['run'], ','.join(r_['it']['jobs'])) for r_ in RUNNING.values()], len(ITEMS), len(DONE), FAILED, STATUS, ram_free_gb(),
            shutil.disk_usage(WORK).free / 1e9, du_gb(KW), left_h()))
    if time.time() > DEADLINE - 60:
        for chips, rec in list(RUNNING.items()): print('!!! deadline: killing %s' % rec['it']['run'], flush=True); rec['p'].kill(); rec['p'].wait(); finish(chips, rec)
        break
    time.sleep(10)
stage('queue over | done %d %s | failed %s | skipped %s | scale %s' % (len(DONE), DONE, FAILED, SKIPPED, SCALE))
