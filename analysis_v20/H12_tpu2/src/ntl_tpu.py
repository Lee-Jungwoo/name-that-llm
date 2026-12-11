# one process = one job 'model:fK' on one TPU chip; mode 'probe' checks the chip.
# stage 1: the pool, 1 epoch; stage 2: the competition passages of the training folds, 2 epochs, a new optimiser, lr / 2.
# Batches = same-prompt groups of up to 3 (LoRA24 GroupSampler); loss = CE(plain) + CE(centred), class weights, no smoothing.
# v20-H11 (ours): job 'full' (all competition rows, no held-out), final_norm switch, empty optimiser groups skipped,
# stage 1 weights to the temp disk only, stage 2 exported in A's l24 format (cl6_load.export_a).
# v20-H12 (ours): job = '<run>:<fold>'; stage 1 is NOT run here: it was done once, data parallel (ntl_dp.py), and its weights
# (runs/<run>.json S1_PATH) are loaded before stage 2. Output folders per run (q8v5, ll8v5, q8v5e2) with the run's A name.
import os, sys, json, time, math, gc, shutil
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.getcwd())
C = json.load(open(sys.argv[1])); MODE = sys.argv[2]; CHIP = int(sys.argv[3]); JOB = sys.argv[4] if len(sys.argv) > 4 else ''
T_START = time.time()
def log(*a): print('[c%d %s | %.2f h]' % (CHIP, JOB or 'probe', (time.time() - T_START) / 3600), *a, flush=True)
def loud(m): log('!!! ' + m)
try:
    import torch_xla, torch_xla.core.xla_model as xm
    DEV = xm.xla_device(); XLA = True
except Exception as e:
    if C['REQUIRE_XLA']: raise
    DEV = torch.device('cpu'); XLA = False; log('no torch_xla (%s): CPU test mode' % str(e)[:80])
def sync():
    if XLA: xm.mark_step()
def n_compiles():
    if not XLA: return 0
    try:
        import torch_xla.debug.metrics as met; d = met.metric_data('CompileTime'); return int(d[0]) if d else 0
    except Exception: return -1
def chip_mem():
    if not XLA: return 'chip memory: cpu'
    try:
        d = xm.get_memory_info(DEV)
        if 'bytes_used' in d and 'bytes_limit' in d:
            s = 'chip memory used %.2f / %.2f GB' % (d['bytes_used'] / 1e9, d['bytes_limit'] / 1e9)
            if 'peak_bytes_used' in d: s += ' | peak %.2f GB' % (d['peak_bytes_used'] / 1e9)
            return s
        if 'kb_total' in d: return 'chip memory used %.2f / %.2f GB' % ((d['kb_total'] - d['kb_free']) / 1e6, d['kb_total'] / 1e6)
        return 'chip memory %s' % d
    except Exception as e: return 'chip memory n/a (%s)' % str(e)[:80]
if MODE == 'probe':
    x = torch.randn(256, 256, device=DEV); v = (x @ x).float().abs().mean(); sync()
    log('probe ok | device %s | value %.3f' % (DEV, float(v.cpu()))); sys.exit(0)

import cl6_load as CL
TRY = int(sys.argv[5]) if len(sys.argv) > 5 else 1
NC, BS = C['NC'], (C['BS'] if TRY <= 1 else C.get('BS_RETRY', C['BS'])); BUCKETS = np.array(C['BUCKETS'])   # a retry (after a crash, e.g. out of chip memory) uses the smaller batch
log('try %d | batch %d' % (TRY, BS))
run, job = JOB.split(':'); RUN = json.load(open('%s/runs/%s.json' % (C['WORK'], run))); mname = RUN['MODEL']
MC = json.load(open('%s/models/%s.json' % (C['WORK'], mname))); D, START, END, PAD = MC['D'], MC['START'], MC['END'], MC['PAD']
M = np.load('%s/meta_%s.npz' % (C['WORK'], mname)); IDS = M['ids']; LEN = M['LEN']; OFF = M['OFF']; YALL = M['YALL']; FOLD = M['FOLD']; GRP = M['GRP']
model = CL.load_base(MC['MODEL_PATH'], END, dtype=torch.bfloat16 if XLA else torch.float32)
net, n_lora = CL.make_net(model, START, END, MC['DEPTHS'], D, NC, C['LORA_R'], C['LORA_ALPHA'], C['LORA_DROPOUT'], MC['DROP_FIRST'], final_norm=MC.get('FINAL_NORM', False))
n_s1 = CL.load_state(net, torch.load(RUN['S1_PATH'], map_location='cpu'), START, END)   # the shared stage-1 weights (data-parallel run)
S1D = json.load(open('%s/runs/%s_s1_done.json' % (C['WORK'], run)))
CK = CL.enable_checkpointing(model, END, XLA)
net = net.to(DEV)
P_LORA, P_TOP, P_HEAD = CL.param_groups(net, START, END)
log('%s on %s | LoRA on layers 0..%d (%d modules, %.1fM) | fully trained layers %d..%d (%.1fM) | heads %.2fM | final norm %s | depths %s | first token excluded %s | checkpointing: %s' % (
    mname, DEV, START - 1, n_lora, sum(p.numel() for p in P_LORA) / 1e6, START, END - 1, sum(p.numel() for p in P_TOP) / 1e6,
    sum(p.numel() for p in P_HEAD) / 1e6, 'on' if MC.get('FINAL_NORM') else 'off', MC['DEPTHS'], MC['DROP_FIRST'], CK))

def batch_tensors(ix, gid=None):
    """fixed shapes: BS rows (missing rows repeat row 0 with weight 0) x bucket length; A = the centring matrix of the groups"""
    ix = list(ix); n = len(ix); w = np.zeros(BS, np.float32); w[:n] = 1.0
    rows = ix + [ix[0]] * (BS - n); Lb = int(BUCKETS[np.searchsorted(BUCKETS, max(LEN[j] for j in ix))])
    ids = np.full((BS, Lb), PAD, np.int64); am = np.zeros((BS, Lb), np.int64)
    for r, j in enumerate(rows): ids[r, :LEN[j]] = IDS[OFF[j]:OFF[j] + LEN[j]]; am[r, :LEN[j]] = 1
    A = np.zeros((BS, BS), np.float32); keep = np.zeros(BS, np.float32)
    if gid is not None:
        g = np.asarray(list(gid) + [-1 - q for q in range(BS - n)])
        same = (g[:, None] == g[None, :]).astype(np.float32); cnt = same.sum(1)
        A = same / cnt[:, None]; keep = (cnt >= 2).astype(np.float32) * w
    t = lambda a: torch.from_numpy(a).to(DEV)
    return t(ids), t(am), t(w), t(YALL[rows]), t(A), t(keep)

def features(ids, am):
    with torch.autocast('xla' if XLA else 'cpu', dtype=torch.bfloat16, enabled=XLA):
        hs = net.hidden(ids, am)
    return net.pool(hs, am)

@torch.no_grad()
def predict(idx):
    net.eval(); idx = np.asarray(idx); G = np.zeros((len(idx), NC), 'float32'); pos = {int(j): n for n, j in enumerate(idx)}
    o = idx[np.argsort(-LEN[idx], kind='stable')]; outs = []
    def flush():
        sync()
        for bb, lg in outs:
            lg = lg.cpu().numpy()
            for r, j in enumerate(bb): G[pos[int(j)]] = lg[r]
        outs.clear()
    for s in range(0, len(o), BS):
        b = o[s:s + BS]; ids, am, _, _, _, _ = batch_tensors(b); outs.append((b, net.plain(features(ids, am)).float().log_softmax(-1)))
        if len(outs) >= 8: flush()
    flush(); net.train()
    return G

def ba_zero(yv, G):
    pg = np.exp(G - G.max(1, keepdims=True)); H = [np.array(h) for h in C['H_IDX']]
    hp = np.stack([pg[:, h].sum(1) for h in H], 1).argmax(1); pred = G.argmax(1).copy()
    for i, h in enumerate(H):
        r = hp == i
        if r.any(): pred[r] = h[G[r][:, h].argmax(1)]
    return float(np.mean([np.mean(pred[yv == q] == q) for q in np.unique(yv)]))

def class_weights(labels):
    """balanced CE weights N / (K n_c), capped at CW_CAP, mean 1 (lora24.py class_weights, power 1)"""
    cnt = np.bincount(labels, minlength=NC).astype(np.float64); cnt[cnt == 0] = 1.0
    w = np.clip(cnt.sum() / (NC * cnt), 1.0 / C['CW_CAP'], C['CW_CAP']); return (w / w.mean()).astype(np.float32)

class GroupSampler:
    """lora24.py GroupSampler: groups drawn with probability ~ min(size, 3); each group gives min(3, size) distinct rows"""
    def __init__(s, rows, seed):
        s.rng = np.random.default_rng(seed); by = {}
        for r in rows: by.setdefault(int(GRP[r]), []).append(int(r))
        s.keys = np.array(list(by)); s.pool = {k: np.array(v) for k, v in by.items()}
        wt = np.array([min(len(s.pool[k]), 3) for k in s.keys], np.float64); s.wt = wt / wt.sum()
        s.single = sum(1 for v in by.values() if len(v) == 1)
    def batch(s):
        idx, gid = [], []
        while len(idx) < BS:
            k = int(s.keys[s.rng.choice(len(s.keys), p=s.wt)]); rows = s.pool[k]
            for r in s.rng.choice(rows, size=min(3, len(rows)), replace=False)[:BS - len(idx)]: idx.append(int(r)); gid.append(k)
        return idx, gid

def warmup_cosine(step, total):
    warm = max(1, int(round(total * C['WARMUP'])))
    if step < warm: return (step + 1) / warm
    t = min(1.0, (step - warm) / max(1, total - warm)); return C['MIN_LR_RATIO'] + (1.0 - C['MIN_LR_RATIO']) * 0.5 * (1.0 + math.cos(math.pi * t))

OUTD = '%s/%s' % (C['OUT'], run); WS = '%s/%s' % (C['WSTAGE'], run); os.makedirs(OUTD, exist_ok=True); os.makedirs(WS, exist_ok=True)
POOL_IX = np.where(FOLD < 0)[0]; COMP_IX = np.where(FOLD >= 0)[0]
k = -1 if job == 'full' else int(job[1:]); tr_comp = COMP_IX[FOLD[COMP_IX] != k]; ev = COMP_IX[FOLD[COMP_IX] == k]   # full: k = -1 -> every row trains, no held-out
seed = C['SEED'] + int(RUN.get('SEED_ADD', 0)) + (k if k >= 0 else 9); torch.manual_seed(seed)
REC = dict(ev=ev, s1_steps=[], s1_G=[], s1_bz=[], s2_G=[], s2_bz=[], loss1=[], loss2=[], stop1=bool(S1D['stopped']), stop2=False)
def _stack(a):
    return np.array(a, np.float32).reshape(-1, len(ev), NC) if len(ev) and len(a) else np.zeros((0, len(ev), NC), np.float32)
def save_job():
    np.savez('%s/job_%s.npz' % (OUTD, job), ev=ev, s1_steps=np.array(REC['s1_steps']), s1_G=_stack(REC['s1_G']),
             s1_bz=np.array(REC['s1_bz']), s2_G=_stack(REC['s2_G']), s2_bz=np.array(REC['s2_bz']),
             loss1=np.array(REC['loss1'], np.float32), loss2=np.array(REC['loss2'], np.float32), stop1=REC['stop1'], stop2=REC['stop2'])

STAGE2_STEPS = int(round(math.ceil(len(tr_comp) / BS) * C['EPOCHS2']))
def run_stage(st, rows, epochs, scale, n_eval):
    cw = torch.from_numpy(class_weights(YALL[rows])).to(DEV)
    sampler = GroupSampler(rows, seed + 1000 * st)
    total = max(1, int(round(math.ceil(len(rows) / BS) * epochs)))
    ev_steps = sorted(set(int(round(total * (c + 1) / n_eval)) for c in range(n_eval)))
    base = [C['LR_LORA'] * scale, C['LR_TOP'] * scale, C['LR_HEAD'] * scale]
    groups = [(g_, b_) for g_, b_ in zip([{'params': P_LORA, 'lr': base[0], 'weight_decay': 0.0}, {'params': P_TOP, 'lr': base[1], 'weight_decay': C['WD']},
                                          {'params': P_HEAD, 'lr': base[2], 'weight_decay': C['WD']}], base) if len(g_['params'])]   # no fully trained layer -> no empty group
    opt = torch.optim.AdamW([g_ for g_, _ in groups], betas=(0.9, 0.95), eps=1e-8); base = [b_ for _, b_ in groups]
    cwv = cw.cpu().numpy()
    log('stage %d | rows %d | groups %d (singletons %d = %.0f %%: plain head only) | epochs %.2f | steps %d | batch %d | lr LoRA %.1e, layers %.1e, heads %.1e | class weights min/max %.2f/%.2f | evals at %s' % (
        st, len(rows), len(sampler.keys), sampler.single, 100.0 * sampler.single / max(1, len(sampler.keys)), epochs, total, BS, C['LR_LORA'] * scale, C['LR_TOP'] * scale, C['LR_HEAD'] * scale, cwv.min(), cwv.max(), ev_steps))
    net.train(); lbuf, lastp, t0, stopped = [], 0, time.time(), False
    for step in range(1, total + 1):
        f = warmup_cosine(step - 1, total)
        for g_, b_ in zip(opt.param_groups, base): g_['lr'] = b_ * f
        idx, gid = sampler.batch()
        ids, am, w, yb, A, keep = batch_tensors(idx, gid)
        z = features(ids, am)
        lp = F.cross_entropy(net.plain(z), yb, weight=cw, reduction='none')
        lc = F.cross_entropy(net.centred(z - A @ z), yb, weight=cw, reduction='none')
        loss = (lp * w).sum() / w.sum() + C['CENTRED_W'] * (lc * keep).sum() / keep.sum().clamp(min=1.0)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(P_LORA + P_TOP + P_HEAD, C['GRAD_CLIP']); opt.step(); sync()
        lbuf.append(loss.detach())
        if step in (1, 2, 3, 10, 50): log('stage %d step %d | %s | XLA compiles %d' % (st, step, chip_mem(), n_compiles()))
        # recompilation guard (stage 1): after the warm-up no new shape appears, so the number of compilations must not grow
        if st == 1 and step == C['GUARD_FROM']: guard_c = n_compiles(); guard_t = time.time()
        if st == 1 and step == C['GUARD_TO']:
            dc = n_compiles() - guard_c
            log('recompilation guard: steps %d..%d -> %d new compilations | %.1f rows/s' % (C['GUARD_FROM'], C['GUARD_TO'], dc, (C['GUARD_TO'] - C['GUARD_FROM']) * BS / (time.time() - guard_t)))
            if dc >= 5:                                   # up to 4 rare batch lengths seen for the first time are fine; the broken run made ~+8 per 200 steps
                loud('RECOMPILING EVERY FEW STEPS (%d new compilations in %d steps): this job would be slow and fill the host RAM -> STOPPED, not retried. The reason is in the "Compilation Analysis" lines of this log.' % (dc, C['GUARD_TO'] - C['GUARD_FROM']))
                sys.exit(3)
        if len(lbuf) >= 100 or step == total:
            REC['loss%d' % st].append(float(torch.stack(lbuf).mean().cpu())); lbuf = []
        el = time.time() - t0
        if time.time() - lastp > 300:
            lastp = time.time()
            log('stage %d step %d / %d | loss %.4f | %.1f rows/s | stage eta %.2f h | %s | XLA compiles %d' % (
                st, step, total, REC['loss%d' % st][-1] if REC['loss%d' % st] else float('nan'), step * BS / el, (total - step) * el / step / 3600, chip_mem(), n_compiles()))
        # safety stop before the platform limit; in stage 1 the time stage 2 needs (measured speed) is kept free
        reserve = 0.0 if st == 2 else (STAGE2_STEPS * el / step * 1.3 + 900 if step >= 50 else 1800)
        late = time.time() > C['DEADLINE'] - reserve
        if (step in ev_steps or late) and len(ev):
            G = predict(ev); bz = ba_zero(YALL[ev], G); bp = float(np.mean([np.mean(G[YALL[ev] == q].argmax(1) == q) for q in np.unique(YALL[ev])]))
            REC['s%d_G' % st].append(G); REC['s%d_bz' % st].append(bz)
            if st == 1: REC['s1_steps'].append(step)
            save_job()
            log('stage %d eval at step %d / %d | loss %.4f | held-out BA_zero %.4f | plain argmax BA %.4f' % (st, step, total, REC['loss%d' % st][-1] if REC['loss%d' % st] else float('nan'), bz, bp))
        elif (step in ev_steps or late):
            save_job(); log('stage %d checkpoint step %d / %d | loss %.4f (no held-out rows: full job)' % (st, step, total, REC['loss%d' % st][-1] if REC['loss%d' % st] else float('nan')))
        if late:
            loud('SAFETY STOP of stage %d at step %d / %d (platform limit%s)' % (st, step, total, '; the time of stage 2 is kept' if st == 1 else '')); stopped = True; break
    REC['stop%d' % st] = stopped; save_job()
    if st == 1:
        os.makedirs(C['WORK'] + '/stage1', exist_ok=True); wp = '%s/stage1/%s_%s_stage1.pt' % (C['WORK'], mname, job); torch.save(CL.state_of(net, START, END), wp)
    else:
        wp = '%s/%s' % (WS, RUN['A_NAME'] + ('' if job == 'full' else '_' + job))
        torch.save(CL.state_of(net, START, END), '%s/%s_stage2.pt' % (WS, job))   # raw trained weights too: a converter fix stays possible offline
        n_exp = CL.export_a(net, wp, C['CLASSES'], C['LORA_R'], C['LORA_ALPHA'], MC.get('REPO') or '', extra=dict(job=job, run=run, model=mname, stage1=dict(steps=S1D['steps'], total=S1D['total'], world=S1D['world'], batch=S1D['batch'], bz=S1D['bz']), held_out=int(len(ev)), stage2_bz=REC['s2_bz'], stop1=REC['stop1'], stop2=REC['stop2']))
        log('A format: %d LoRA modules + heads -> %s' % (n_exp, wp))
    log('stage %d done | %.2f h | held-out BA_zero %s | weights -> %s' % (st, (time.time() - t0) / 3600, ['%.4f' % x for x in REC['s%d_bz' % st]], wp))
    del opt; gc.collect()

log('run %s | stage 1 shared (data parallel: %d / %d steps, world %d, BA_zero %s, %d LoRA modules loaded from %s) | competition (training folds) %d rows | held-out %d' % (
    run, S1D['steps'], S1D['total'], S1D['world'], ['%.4f' % x for x in S1D['bz']], n_s1, RUN['S1_PATH'], len(tr_comp), len(ev)))
run_stage(2, tr_comp, C['EPOCHS2'], C['LR2_SCALE'], 1)
log('done | run %s | stage 2 BA_zero %s | total %.2f h | XLA compiles %d' % (run, ['%.4f' % x for x in REC['s2_bz']], (time.time() - T_START) / 3600, n_compiles()))
