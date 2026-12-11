# v20-H12 (ours): stage 1 ONCE, data parallel over every TPU chip (one process per chip, torch_xla.launch / xmp.spawn),
# instead of once per fold job (v20-H11 tpul24: 6 chips x the same pool). Same model / loss / heads as ntl_tpu.py (cl6 + LoRA24 recipe).
#   python ntl_dp.py <cfg.json> <run> <try> <backend> [world] [accum]
#   backend xla   : one process per chip (all chips of the host); gradients averaged by xm.reduce_gradients
#           gloo  : CPU test, <world> processes on localhost (torch.distributed gloo) - the same code path as xla
#           single: one process (one chip or CPU), the global batch done as <accum> micro-batches (gradient accumulation)
# Every rank draws THE SAME global batch (same sampler seed): world x accum slices of BS rows (whole same-prompt groups),
# from ONE length band (band drawn with its weight, then groups within the band: each group's marginal probability is the
# LoRA24 GroupSampler's), padded to the bucket of the global longest row -> every rank runs the same graph (shape).
# Rank r computes slices r*accum .. (r+1)*accum-1. So "xla/gloo world W" == "single accum W" up to float order (CPU test).
# Stage-1 evaluations: every competition row (stage 1 sees only the pool), rows split over the ranks, merged by rank 0.
# Rank 0 saves the stage-1 weights (cl6_load.state_of) and <run>_s1.npz (evaluations, loss curve, speed).
import os, sys, json, time, math, gc
import numpy as np, torch, torch.nn.functional as F


def main(index, argv):
    C = json.load(open(argv[1])); RUN = argv[2]; TRY = int(argv[3]); BACKEND = argv[4]
    WORLD_ARG = int(argv[5]) if len(argv) > 5 else 1; ACCUM = int(argv[6]) if len(argv) > 6 else 1
    R = json.load(open('%s/runs/%s.json' % (C['WORK'], RUN)))
    T_START = time.time()
    if BACKEND == 'xla':
        import torch_xla, torch_xla.core.xla_model as xm
        try:
            import torch_xla.runtime as xr; RANK, WORLD = xr.global_ordinal(), xr.world_size()
        except Exception:
            RANK, WORLD = xm.get_ordinal(), xm.xrt_world_size()
        DEV = xm.xla_device(); XLA = True
    elif BACKEND == 'gloo':
        import torch.distributed as dist
        RANK, WORLD = index, WORLD_ARG
        dist.init_process_group('gloo', init_method='tcp://127.0.0.1:%d' % int(os.environ.get('H12_GLOO_PORT', '29533')), rank=RANK, world_size=WORLD)
        DEV = torch.device('cpu'); XLA = False
    else:
        RANK, WORLD = 0, 1; XLA = False; DEV = torch.device('cpu')
        if C['REQUIRE_XLA']:
            import torch_xla, torch_xla.core.xla_model as xm; DEV = xm.xla_device(); XLA = True
    if C['REQUIRE_XLA'] and not XLA: raise RuntimeError('torch_xla required')
    torch.set_num_threads(int(os.environ.get('H12_THREADS', '4')))

    def log(*a):
        if RANK == 0 or a and str(a[0]).startswith('!!!'): print('[dp r%d/%d %s | %.2f h]' % (RANK, WORLD, RUN, (time.time() - T_START) / 3600), *a, flush=True)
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
    # ---- the collectives (all ranks call them in the same order) ----
    def barrier(tag):
        if BACKEND == 'xla': xm.rendezvous(tag)
        elif BACKEND == 'gloo': dist.barrier()
    def agree_max(tag, v):
        if BACKEND == 'xla': return float(xm.mesh_reduce(tag, float(v), max))
        if BACKEND == 'gloo':
            t = torch.tensor([float(v)], dtype=torch.float64); dist.all_reduce(t, op=dist.ReduceOp.MAX); return float(t[0])
        return float(v)
    def broadcast_trainable(params):
        if BACKEND == 'xla':
            try:
                with torch.no_grad(): xm.collective_broadcast(params, root_ordinal=0)
                sync(); return 'collective_broadcast'
            except Exception as e: return 'none (same seed init; broadcast: %s)' % str(e)[:80]
        if BACKEND == 'gloo':
            for p in params: dist.broadcast(p.data, 0)
            return 'gloo broadcast'
        return 'single'
    def reduce_grads(opt, params):
        if WORLD == 1: return
        if BACKEND == 'xla': xm.reduce_gradients(opt); return
        for p in params:
            if p.grad is not None: dist.all_reduce(p.grad); p.grad.div_(WORLD)

    sys.path.insert(0, os.getcwd()); import cl6_load as CL
    mname = R['MODEL']
    NC, BS = C['NC'], (C['BS'] if TRY <= 1 else C.get('BS_RETRY', C['BS'])); BUCKETS = np.array(C['BUCKETS'])
    MC = json.load(open('%s/models/%s.json' % (C['WORK'], mname))); D, START, END, PAD = MC['D'], MC['START'], MC['END'], MC['PAD']
    M = np.load('%s/meta_%s.npz' % (C['WORK'], mname)); IDS = M['ids']; LEN = M['LEN']; OFF = M['OFF']; YALL = M['YALL']; FOLD = M['FOLD']; GRP = M['GRP']
    seed = C['SEED'] + int(R.get('SEED_ADD', 0))
    torch.manual_seed(seed)                       # identical LoRA / head init on every rank (CPU init, before .to(DEV))
    model = CL.load_base(MC['MODEL_PATH'], END, dtype=torch.bfloat16 if XLA else torch.float32)
    net, n_lora = CL.make_net(model, START, END, MC['DEPTHS'], D, NC, C['LORA_R'], C['LORA_ALPHA'], C['LORA_DROPOUT'], MC['DROP_FIRST'], final_norm=MC.get('FINAL_NORM', False))
    if R.get('INIT'):
        n_in = CL.load_state(net, torch.load(R['INIT'], map_location='cpu'), START, END); log('init from %s (%d LoRA modules)' % (R['INIT'], n_in))
    CK = CL.enable_checkpointing(model, END, XLA)
    net = net.to(DEV)
    P_LORA, P_TOP, P_HEAD = CL.param_groups(net, START, END); P_ALL = P_LORA + P_TOP + P_HEAD
    how = broadcast_trainable(P_ALL)
    torch.manual_seed(seed + 7919 * (RANK + 1))   # dropout masks differ per rank
    if XLA: xm.set_rng_state(seed + 7919 * (RANK + 1))
    log('%s on %s | world %d x accum %d x batch %d = global %d | LoRA %d modules %.1fM | heads %.2fM | final norm %s | init broadcast: %s | checkpointing: %s' % (
        mname, DEV, WORLD, ACCUM, BS, WORLD * ACCUM * BS, n_lora, sum(p.numel() for p in P_LORA) / 1e6, sum(p.numel() for p in P_HEAD) / 1e6,
        MC.get('FINAL_NORM'), how, CK))

    def batch_tensors(ix, gid=None, Lb=None):
        ix = list(ix); n = len(ix); w = np.zeros(BS, np.float32); w[:n] = 1.0
        rows = ix + [ix[0]] * (BS - n)
        if Lb is None: Lb = int(BUCKETS[np.searchsorted(BUCKETS, max(LEN[j] for j in ix))])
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
        cnt = np.bincount(labels, minlength=NC).astype(np.float64); cnt[cnt == 0] = 1.0
        w = np.clip(cnt.sum() / (NC * cnt), 1.0 / C['CW_CAP'], C['CW_CAP']); return (w / w.mean()).astype(np.float32)

    class BandSampler:
        """LoRA24 GroupSampler (group weight min(size, 3), min(3, size) distinct rows per group), drawn band by band:
        band b with probability = its share of the group weight, then groups of that band with their weights
        -> the marginal probability of every group is unchanged; one global batch = one length band (little padding)."""
        def __init__(s, rows, seed_):
            s.rng = np.random.default_rng(seed_); by = {}
            for r in rows: by.setdefault(int(GRP[r]), []).append(int(r))
            s.pool = {k: np.array(v) for k, v in by.items()}; keys = np.array(list(by))
            wt = np.array([min(len(s.pool[k]), 3) for k in keys], np.float64)
            band = np.array([int(np.searchsorted(BUCKETS, LEN[s.pool[k]].max())) for k in keys])
            s.bands = sorted(set(band.tolist())); s.bkeys = {b: keys[band == b] for b in s.bands}
            s.bw = {b: wt[band == b] / wt[band == b].sum() for b in s.bands}
            s.bp = np.array([wt[band == b].sum() for b in s.bands]); s.bp = s.bp / s.bp.sum()
            s.n_groups = len(keys); s.single = sum(1 for v in by.values() if len(v) == 1)
        def global_batch(s, n_slices):
            b = s.bands[int(s.rng.choice(len(s.bands), p=s.bp))]; keys, w = s.bkeys[b], s.bw[b]; out = []
            for _ in range(n_slices):
                idx, gid = [], []
                while len(idx) < BS:
                    k = int(keys[s.rng.choice(len(keys), p=w)]); rows = s.pool[k]
                    for r in s.rng.choice(rows, size=min(3, len(rows)), replace=False)[:BS - len(idx)]: idx.append(int(r)); gid.append(k)
                out.append((idx, gid))
            Lb = int(BUCKETS[np.searchsorted(BUCKETS, max(LEN[j] for ix, _ in out for j in ix))])
            return out, Lb

    def warmup_cosine(step, total):
        warm = max(1, int(round(total * C['WARMUP'])))
        if step < warm: return (step + 1) / warm
        t = min(1.0, (step - warm) / max(1, total - warm)); return C['MIN_LR_RATIO'] + (1.0 - C['MIN_LR_RATIO']) * 0.5 * (1.0 + math.cos(math.pi * t))

    POOL_IX = np.where(FOLD < 0)[0]; EV = np.where(FOLD >= 0)[0]          # stage 1 = the pool only -> every competition row is held out
    my_ev = EV[RANK::WORLD]; OUTD = '%s/%s' % (C['OUT'], RUN); os.makedirs(OUTD, exist_ok=True); EVD = '%s/s1eval/%s' % (C['WORK'], RUN)
    if RANK == 0: os.makedirs(EVD, exist_ok=True)
    barrier('mk')
    GB = WORLD * ACCUM * BS
    total = max(1, int(round(math.ceil(len(POOL_IX) / GB) * float(R['EPOCHS1']))))
    ev_steps = sorted(set(int(round(total * (c + 1) / C['N_EVAL1'])) for c in range(C['N_EVAL1'])))
    gfrom, gto = int(C['DP_GUARD_FROM']), int(C['DP_GUARD_TO'])
    if not C.get('QUICK'): assert gto < ev_steps[0], 'guard window must end before the first evaluation (%d)' % ev_steps[0]
    scale = float(R['LR_SCALE']); base = [C['LR_LORA'] * scale, C['LR_TOP'] * scale, C['LR_HEAD'] * scale]
    groups = [(g_, b_) for g_, b_ in zip([{'params': P_LORA, 'lr': base[0], 'weight_decay': 0.0}, {'params': P_TOP, 'lr': base[1], 'weight_decay': C['WD']},
                                          {'params': P_HEAD, 'lr': base[2], 'weight_decay': C['WD']}], base) if len(g_['params'])]
    opt = torch.optim.AdamW([g_ for g_, _ in groups], betas=(0.9, 0.95), eps=1e-8); base = [b_ for _, b_ in groups]
    cw = torch.from_numpy(class_weights(YALL[POOL_IX])).to(DEV)
    sampler = BandSampler(POOL_IX, seed + 1000)
    REC = dict(steps=[], G=[], bz=[], bp=[], loss=[], stop=False, rows_per_s=float('nan'))
    log('stage 1 (data parallel) | rows %d | groups %d (singletons %d) | bands %s (p %s) | epochs %.3f | steps %d | global batch %d | lr LoRA %.1e, heads %.1e | evals at %s on %d rows | guard %d..%d' % (
        len(POOL_IX), sampler.n_groups, sampler.single, [int(BUCKETS[b]) for b in sampler.bands], np.round(sampler.bp, 3).tolist(), float(R['EPOCHS1']), total, GB,
        base[0], base[-1], ev_steps, len(EV), gfrom, gto))

    def evaluate(step):
        G = predict(my_ev); np.save('%s/r%d.npy' % (EVD, RANK), G); barrier('ev%d' % step)
        if RANK == 0:
            Gall = np.zeros((len(EV), NC), np.float32)
            for r in range(WORLD): Gall[r::WORLD] = np.load('%s/r%d.npy' % (EVD, r))
            yv = YALL[EV]; bz = ba_zero(yv, Gall); bp = float(np.mean([np.mean(Gall[yv == q].argmax(1) == q) for q in np.unique(yv)]))
            REC['steps'].append(step); REC['G'].append(Gall); REC['bz'].append(bz); REC['bp'].append(bp); save()
            log('stage 1 eval at step %d / %d | loss %.4f | %d competition rows: BA_zero %.4f | plain argmax BA %.4f' % (step, total, REC['loss'][-1] if REC['loss'] else float('nan'), len(EV), bz, bp))
        barrier('ev%d_done' % step)

    def save():
        np.savez('%s/%s_s1.npz' % (OUTD, RUN), ev=EV, steps=np.array(REC['steps']), G=np.array(REC['G'], np.float32).reshape(-1, len(EV), NC),
                 bz=np.array(REC['bz']), bp=np.array(REC['bp']), loss=np.array(REC['loss'], np.float32), stop=REC['stop'], rows_per_s=REC['rows_per_s'],
                 world=WORLD, accum=ACCUM, batch=BS, epochs=float(R['EPOCHS1']), total=total)

    deadline = float(R['S1_DEADLINE']); net.train(); lbuf, lastp, t0 = [], 0, time.time(); guard_c = 0; guard_t = time.time(); stopped = False
    for step in range(1, total + 1):
        f = warmup_cosine(step - 1, total)
        for g_, b_ in zip(opt.param_groups, base): g_['lr'] = b_ * f
        slices, Lb = sampler.global_batch(WORLD * ACCUM)
        opt.zero_grad(set_to_none=True)
        for a in range(ACCUM):
            idx, gid = slices[RANK * ACCUM + a]
            ids, am, w, yb, A, keep = batch_tensors(idx, gid, Lb)
            z = features(ids, am)
            lp = F.cross_entropy(net.plain(z), yb, weight=cw, reduction='none')
            lc = F.cross_entropy(net.centred(z - A @ z), yb, weight=cw, reduction='none')
            loss = (lp * w).sum() / w.sum() + C['CENTRED_W'] * (lc * keep).sum() / keep.sum().clamp(min=1.0)
            (loss / ACCUM).backward(); lbuf.append(loss.detach())
        reduce_grads(opt, P_ALL)
        torch.nn.utils.clip_grad_norm_(P_ALL, C['GRAD_CLIP']); opt.step(); sync()
        if step in (1, 2, 3, 10, 50): log('stage 1 step %d | bucket %d | %s | XLA compiles %d' % (step, Lb, chip_mem(), n_compiles()))
        if step == gfrom: guard_c = n_compiles(); guard_t = time.time()
        if step == gto:
            dc = agree_max('guard', n_compiles() - guard_c); REC['rows_per_s'] = (gto - gfrom) * GB / (time.time() - guard_t)
            log('recompilation guard: steps %d..%d -> %d new compilations (max over ranks) | %.1f rows/s global = %.1f rows/s/chip' % (gfrom, gto, dc, REC['rows_per_s'], REC['rows_per_s'] / WORLD))
            if dc >= 5:
                log('!!! RECOMPILING EVERY FEW STEPS (%d new compilations in %d steps) -> STOPPED, not retried' % (dc, gto - gfrom))
                if RANK == 0: save(); open('%s/runs/%s_guard_stop' % (C['WORK'], RUN), 'w').write(str(dc))
                barrier('guard_stop'); sys.exit(3)
        if len(lbuf) >= 50 * ACCUM or step == total:
            REC['loss'].append(float(torch.stack(lbuf).mean().cpu())); lbuf = []
        if RANK == 0 and time.time() - lastp > 300:
            lastp = time.time(); el = time.time() - t0
            log('stage 1 step %d / %d | loss %.4f | %.1f rows/s global | eta %.2f h | %s | XLA compiles %d' % (
                step, total, REC['loss'][-1] if REC['loss'] else float('nan'), step * GB / el, (total - step) * el / step / 3600, chip_mem(), n_compiles()))
        late = False
        if step % 10 == 0 or step in ev_steps: late = agree_max('late%d' % step, float(time.time() > deadline)) > 0   # all ranks stop at the same step
        if step in ev_steps or late: evaluate(step)
        if late:
            log('!!! SAFETY STOP of stage 1 at step %d / %d (the time of stage 2 is kept)' % (step, total)); stopped = True; break
    REC['stop'] = stopped
    if np.isnan(REC['rows_per_s']): REC['rows_per_s'] = step * GB / max(1e-6, time.time() - t0)
    if RANK == 0:
        save(); sd = CL.state_of(net, START, END); torch.save(sd, R['S1_PATH'])
        json.dump(dict(run=RUN, hours=(time.time() - t0) / 3600, steps=step, total=total, stopped=stopped, rows_per_s=REC['rows_per_s'], world=WORLD, accum=ACCUM, batch=BS,
                       bz=REC['bz'], bp=REC['bp']), open('%s/runs/%s_s1_done.json' % (C['WORK'], RUN), 'w'))
        log('stage 1 done | %.2f h | steps %d / %d | BA_zero %s | weights -> %s' % ((time.time() - t0) / 3600, step, total, ['%.4f' % x for x in REC['bz']], R['S1_PATH']))
    barrier('end')
    if BACKEND == 'gloo': dist.destroy_process_group()


def _mp_fn(index, argv):
    main(index, argv)


if __name__ == '__main__':
    argv = sys.argv; backend = argv[4]
    if backend == 'xla':
        import torch_xla
        if hasattr(torch_xla, 'launch'): torch_xla.launch(_mp_fn, args=(argv,))
        else:
            import torch_xla.distributed.xla_multiprocessing as xmp
            xmp.spawn(_mp_fn, args=(argv,), start_method='spawn')
    elif backend == 'gloo':
        import torch.multiprocessing as mp
        mp.spawn(_mp_fn, args=(argv,), nprocs=int(argv[5]), join=True)
    else:
        main(0, argv)
