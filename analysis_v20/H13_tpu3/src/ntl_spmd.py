# v20-H13 (ours): ONE process drives every TPU chip with torch_xla SPMD, mesh (data = chips / TP, model = TP).
# The model is split over TP chips by sharding annotations only (Megatron style: q,k,v,gate,up split on the output dim,
# o,down on the input dim, embeddings on the vocab dim); the batch is split over the data groups. GSPMD keeps the values of the
# one-chip program: the annotations change memory and speed, not the math.
#   stage 1 = TPU2 ntl_dp.py math: a global batch = S slices of BS rows (BandSampler, same seed), the loss of every slice as in
#             ntl_dp.py, the mean over the slices (= xm.reduce_gradients over S ranks), lr x LR_SCALE, evaluations on every
#             competition row, the stage-1 weights + <run>_s1.npz + runs/<run>_s1_done.json (as ntl_dp.py).
#   stage 2 = TPU2 ntl_tpu.py jobs f0..f4, full ONE AFTER THE OTHER (the base stays on the chips): per job the LoRA + heads are
#             reset to the stage-1 weights, a new optimiser, BS rows (GroupSampler, same seed as ntl_tpu.py) + zero-weight pad rows
#             to a multiple of the data groups; the export in A's l24 format and job_<f>.npz as ntl_tpu.py.
#   python ntl_spmd.py <cfg.json> <run> <try> <backend>
#   backend spmd : torch_xla SPMD over every device (TPU chips, or PJRT CPU virtual devices for the CPU check)
#           xla1 : one XLA device, no split          cpu : plain torch on the CPU (no XLA; the CPU test path)
# A retry (try >= 2) uses BS_RETRY rows per stage-1 slice. Done parts (stage 1, jobs) are skipped on a retry.
import os, sys, json, time, math, gc
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F


def main(argv):
    C = json.load(open(argv[1])); RUN = argv[2]; TRY = int(argv[3]); BACKEND = argv[4]
    R = json.load(open('%s/runs/%s.json' % (C['WORK'], RUN)))
    T_START = time.time(); FP32 = os.environ.get('H13_FP32', '0') == '1'
    XLA = BACKEND in ('spmd', 'xla1'); mesh = None; xs = None; ND = 1
    if XLA:
        import torch_xla, torch_xla.core.xla_model as xm, torch_xla.runtime as xr
        if BACKEND == 'spmd':
            xr.use_spmd()
            import torch_xla.distributed.spmd as xs
            ND = xr.global_runtime_device_count(); TP = int(C['TP'])
            assert ND >= TP and ND % TP == 0, 'SPMD needs a multiple of %d devices, found %d' % (TP, ND)
            mesh = xs.Mesh(np.arange(ND), (ND // TP, TP), ('data', 'model'))
        DEV = xm.xla_device()
    else:
        if C['REQUIRE_XLA']: raise RuntimeError('torch_xla required')
        DEV = torch.device('cpu')
    torch.set_num_threads(int(os.environ.get('H12_THREADS', '4')))
    AMP = XLA and not FP32
    NDATA = (ND // int(C['TP'])) if mesh is not None else 1
    PADM = max(int(C['PAD_MULT']), NDATA)                   # every batch is padded to a multiple of this (same shapes on every backend)
    assert PADM % NDATA == 0

    def log(*a): print('[sp %s %s | %.2f h]' % (BACKEND, RUN, (time.time() - T_START) / 3600), *a, flush=True)
    def sync():
        if XLA: xm.mark_step()
    def n_compiles():
        if not XLA: return 0
        try:
            import torch_xla.debug.metrics as met; d = met.metric_data('CompileTime'); return int(d[0]) if d else 0
        except Exception: return -1
    def chip_mem():
        if not XLA: return 'chip memory: cpu'
        out = []
        try:
            for i in range(min(ND, 8)) if mesh is not None else [None]:
                d = xm.get_memory_info(torch_xla.device(i) if i is not None else DEV)
                if 'bytes_used' in d:
                    out.append('%.2f%s' % (d['bytes_used'] / 1e9, ('/%.2f' % (d['peak_bytes_used'] / 1e9)) if 'peak_bytes_used' in d else ''))
                elif 'kb_total' in d: out.append('%.2f' % ((d['kb_total'] - d['kb_free']) / 1e6))
            lim = d.get('bytes_limit', 0) / 1e9 if isinstance(d, dict) else 0
            return 'chip memory used(/peak) GB %s of %.2f' % (' '.join(out), lim)
        except Exception as e: return 'chip memory n/a (%s)' % str(e)[:80]

    sys.path.insert(0, os.getcwd()); import cl6_load as CL
    mname = R['MODEL']; NC = C['NC']; BUCKETS = np.array(C['BUCKETS'])
    BS1 = C['BS'] if TRY <= 1 else C.get('BS_RETRY', C['BS']); S1N = int(C['S1_SLICES']); BS2 = C['BS']; EB = int(C['EVAL_BS'])
    MC = json.load(open('%s/models/%s.json' % (C['WORK'], mname))); D, START, END, PAD = MC['D'], MC['START'], MC['END'], MC['PAD']
    M = np.load('%s/meta_%s.npz' % (C['WORK'], mname)); IDS = M['ids']; LEN = M['LEN']; OFF = M['OFF']; YALL = M['YALL']; FOLD = M['FOLD']; GRP = M['GRP']
    seed = C['SEED'] + int(R.get('SEED_ADD', 0))
    S1P = R['S1_PATH']; S1DONE = '%s/runs/%s_s1_done.json' % (C['WORK'], RUN)
    OUTD = '%s/%s' % (C['OUT'], RUN); WS = '%s/%s' % (C['WSTAGE'], RUN); os.makedirs(OUTD, exist_ok=True); os.makedirs(WS, exist_ok=True)
    s1_needed = not (os.path.exists(S1P) and os.path.exists(S1DONE))

    # ---- the model: same init as ntl_dp.py (seed before load / LoRA init), placed parameter by parameter with its annotation ----
    torch.manual_seed(seed)
    model = CL.load_base(MC['MODEL_PATH'], END, dtype=torch.bfloat16 if AMP else torch.float32)
    net, n_lora = CL.make_net(model, START, END, MC['DEPTHS'], D, NC, C['LORA_R'], C['LORA_ALPHA'], C['LORA_DROPOUT'], MC['DROP_FIRST'], final_norm=MC.get('FINAL_NORM', False))
    if s1_needed and R.get('INIT'):
        n_in = CL.load_state(net, torch.load(R['INIT'], map_location='cpu'), START, END); log('init from %s (%d LoRA modules)' % (R['INIT'], n_in))
    CK = CL.enable_checkpointing(model, END, XLA, amp=AMP)
    COL = ('q_proj', 'k_proj', 'v_proj', 'gate_proj', 'up_proj'); ROW = ('o_proj', 'down_proj')
    def spec_of(mod_name, pname):
        parts = mod_name.split('.'); last = parts[-1]; kind = parts[-2] if last == 'base' and len(parts) > 1 else last
        if last == 'embed_tokens' and pname == 'weight': return ('model', None)
        if kind in COL: return {'weight': ('model', None), 'bias': ('model',), 'lora_B': ('model', None)}.get(pname)
        if kind in ROW: return {'weight': (None, 'model'), 'lora_A': (None, 'model')}.get(pname)
        return None
    n_sh = 0; t_pl = time.time()
    for mod_name, mod in net.named_modules():
        for pname, p in list(mod._parameters.items()):
            if p is None: continue
            q = nn.Parameter(p.data.to(DEV), requires_grad=p.requires_grad); mod._parameters[pname] = q; del p
            sp = spec_of(mod_name, pname) if mesh is not None else None
            if sp is not None: xs.mark_sharding(q, mesh, sp); n_sh += 1
        for bname, b in list(mod._buffers.items()):
            if b is not None: mod._buffers[bname] = b.to(DEV)
    gc.collect(); sync()
    P_LORA, P_TOP, P_HEAD = CL.param_groups(net, START, END); P_ALL = P_LORA + P_TOP + P_HEAD
    log('%s on %s | backend %s | devices %d, mesh %s (data x model) | %d tensors split | placed in %.0f s | LoRA %d modules %.1fM | heads %.2fM | final norm %s | %s | checkpointing: %s | %s' % (
        mname, DEV, BACKEND, ND, None if mesh is None else '%dx%d' % (NDATA, int(C['TP'])), n_sh, time.time() - t_pl, n_lora, sum(p.numel() for p in P_LORA) / 1e6,
        sum(p.numel() for p in P_HEAD) / 1e6, MC.get('FINAL_NORM'), 'fp32' if not AMP else 'bf16 trunk + autocast', CK, chip_mem()))

    def put(a, spec):
        t = torch.from_numpy(a).to(DEV)
        if mesh is not None and spec is not None: xs.mark_sharding(t, mesh, spec)
        return t

    def batch_tensors(slices, Lb=None, with_groups=True):
        """slices = [(idx, gid), ...] of the same length each -> one batch, padded (weight 0, own group) to a multiple of PADM.
        gid unique per slice (the centring matrix A never mixes slices, as on separate ranks)."""
        rows, w, g = [], [], []
        for s, (ix, gid) in enumerate(slices):
            rows += list(ix); w += [1.0] * len(ix); g += ([s * 10 ** 9 + int(k) for k in gid] if gid is not None else [-(10 ** 12) - len(g) - q for q in range(len(ix))])
        n = len(rows); NB = int(math.ceil(n / PADM) * PADM)
        rows += [rows[0]] * (NB - n); w += [0.0] * (NB - n); g += [-1 - q for q in range(NB - n)]
        w = np.asarray(w, np.float32); g = np.asarray(g, np.int64)
        if Lb is None: Lb = int(BUCKETS[np.searchsorted(BUCKETS, max(LEN[j] for j in rows[:n]))])
        ids = np.full((NB, Lb), PAD, np.int64); am = np.zeros((NB, Lb), np.int64)
        for r, j in enumerate(rows): ids[r, :LEN[j]] = IDS[OFF[j]:OFF[j] + LEN[j]]; am[r, :LEN[j]] = 1
        if with_groups:
            same = (g[:, None] == g[None, :]).astype(np.float32); cnt = same.sum(1)
            A = same / cnt[:, None]; keep = (cnt >= 2).astype(np.float32) * w
        else: A = np.zeros((NB, NB), np.float32); keep = np.zeros(NB, np.float32)
        return put(ids, ('data', None)), put(am, ('data', None)), put(w, ('data',)), put(YALL[rows].astype(np.int64), ('data',)), put(A, None), put(keep, ('data',)), NB

    def features(ids, am):
        with torch.autocast('xla' if XLA else 'cpu', dtype=torch.bfloat16, enabled=AMP):
            hs = net.hidden(ids, am)
        return net.pool(hs, am)

    def slice_loss(z, yb, w, A, keep, cw, S):
        """ntl_dp.py / ntl_tpu.py loss of every slice (padding rows: weight 0), then the mean over the S slices"""
        lp = F.cross_entropy(net.plain(z), yb, weight=cw, reduction='none')
        lc = F.cross_entropy(net.centred(z - A @ z), yb, weight=cw, reduction='none')
        if S == 1:
            return (lp * w).sum() / w.sum() + C['CENTRED_W'] * (lc * keep).sum() / keep.sum().clamp(min=1.0)
        lp, lc, w2, k2 = lp.view(S, -1), lc.view(S, -1), w.view(S, -1), keep.view(S, -1)
        per = (lp * w2).sum(1) / w2.sum(1) + C['CENTRED_W'] * (lc * k2).sum(1) / k2.sum(1).clamp(min=1.0)
        return per.mean()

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
        for s in range(0, len(o), EB):
            b = o[s:s + EB]; ids, am, _, _, _, _, _ = batch_tensors([(list(b), None)], with_groups=False)
            outs.append((b, net.plain(features(ids, am)).float().log_softmax(-1)))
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
    def ba_plain(yv, G): return float(np.mean([np.mean(G[yv == q].argmax(1) == q) for q in np.unique(yv)]))

    def class_weights(labels):
        cnt = np.bincount(labels, minlength=NC).astype(np.float64); cnt[cnt == 0] = 1.0
        w = np.clip(cnt.sum() / (NC * cnt), 1.0 / C['CW_CAP'], C['CW_CAP']); return (w / w.mean()).astype(np.float32)

    def warmup_cosine(step, total):
        warm = max(1, int(round(total * C['WARMUP'])))
        if step < warm: return (step + 1) / warm
        t = min(1.0, (step - warm) / max(1, total - warm)); return C['MIN_LR_RATIO'] + (1.0 - C['MIN_LR_RATIO']) * 0.5 * (1.0 + math.cos(math.pi * t))

    def make_opt(scale):
        base = [C['LR_LORA'] * scale, C['LR_TOP'] * scale, C['LR_HEAD'] * scale]
        groups = [(g_, b_) for g_, b_ in zip([{'params': P_LORA, 'lr': base[0], 'weight_decay': 0.0}, {'params': P_TOP, 'lr': base[1], 'weight_decay': C['WD']},
                                              {'params': P_HEAD, 'lr': base[2], 'weight_decay': C['WD']}], base) if len(g_['params'])]
        return torch.optim.AdamW([g_ for g_, _ in groups], betas=(0.9, 0.95), eps=1e-8), [b_ for _, b_ in groups]

    POOL_IX = np.where(FOLD < 0)[0]; EV = np.where(FOLD >= 0)[0]
    guard_stopped = False

    # =========================== stage 1 (once; the TPU2 data-parallel math, S slices in one batch) ===========================
    if s1_needed:
        class BandSampler:   # = ntl_dp.py BandSampler (same seed -> the same rows)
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
                    while len(idx) < BS1:
                        k = int(keys[s.rng.choice(len(keys), p=w)]); rows = s.pool[k]
                        for r in s.rng.choice(rows, size=min(3, len(rows)), replace=False)[:BS1 - len(idx)]: idx.append(int(r)); gid.append(k)
                    out.append((idx, gid))
                Lb = int(BUCKETS[np.searchsorted(BUCKETS, max(LEN[j] for ix, _ in out for j in ix))])
                return out, Lb
        torch.manual_seed(seed + 7919)                     # dropout masks (ntl_dp.py rank 0)
        if XLA: xm.set_rng_state(seed + 7919)
        GB = S1N * BS1; assert GB % PADM == 0, (GB, PADM)
        total = max(1, int(round(math.ceil(len(POOL_IX) / GB) * float(R['EPOCHS1']))))
        ev_steps = sorted(set(int(round(total * (c + 1) / C['N_EVAL1'])) for c in range(C['N_EVAL1'])))
        gfrom, gto = int(C['DP_GUARD_FROM']), int(C['DP_GUARD_TO'])
        if not C.get('QUICK'): assert gto < ev_steps[0], 'guard window must end before the first evaluation (%d)' % ev_steps[0]
        opt, base = make_opt(float(R['LR_SCALE']))
        cw = put(class_weights(YALL[POOL_IX]), None)
        sampler = BandSampler(POOL_IX, seed + 1000)
        REC = dict(steps=[], G=[], bz=[], bp=[], loss=[], stop=False, rows_per_s=float('nan'))
        log('stage 1 | try %d | rows %d | groups %d (singletons %d) | bands %s (p %s) | epochs %.3f | steps %d | global batch %d = %d slices x %d (%d per data group) | lr LoRA %.1e, heads %.1e | evals at %s on %d rows | guard %d..%d' % (
            TRY, len(POOL_IX), sampler.n_groups, sampler.single, [int(BUCKETS[b]) for b in sampler.bands], np.round(sampler.bp, 3).tolist(), float(R['EPOCHS1']), total, GB, S1N, BS1,
            GB // NDATA, base[0], base[-1], ev_steps, len(EV), gfrom, gto))
        def save1():
            np.savez('%s/%s_s1.npz' % (OUTD, RUN), ev=EV, steps=np.array(REC['steps']), G=np.array(REC['G'], np.float32).reshape(-1, len(EV), NC),
                     bz=np.array(REC['bz']), bp=np.array(REC['bp']), loss=np.array(REC['loss'], np.float32), stop=REC['stop'], rows_per_s=REC['rows_per_s'],
                     world=S1N, accum=1, batch=BS1, epochs=float(R['EPOCHS1']), total=total, mesh=np.array([NDATA, int(C['TP']) if mesh is not None else 1]), backend=BACKEND)
        def evaluate1(step):
            G = predict(EV); yv = YALL[EV]; bz = ba_zero(yv, G); bp = ba_plain(yv, G)
            REC['steps'].append(step); REC['G'].append(G); REC['bz'].append(bz); REC['bp'].append(bp); save1()
            log('stage 1 eval at step %d / %d | loss %.4f | %d competition rows: BA_zero %.4f | plain argmax BA %.4f | %s' % (
                step, total, REC['loss'][-1] if REC['loss'] else float('nan'), len(EV), bz, bp, chip_mem()))
        deadline = float(R['S1_DEADLINE']); net.train(); lbuf, lastp, t0 = [], 0, time.time(); guard_c = 0; guard_t = time.time(); stopped = False
        for step in range(1, total + 1):
            f = warmup_cosine(step - 1, total)
            for g_, b_ in zip(opt.param_groups, base): g_['lr'] = b_ * f
            slices, Lb = sampler.global_batch(S1N)
            opt.zero_grad(set_to_none=True)
            ids, am, w, yb, A, keep, NB = batch_tensors(slices, Lb)
            loss = slice_loss(features(ids, am), yb, w, A, keep, cw, S1N)
            loss.backward(); lbuf.append(loss.detach())
            torch.nn.utils.clip_grad_norm_(P_ALL, C['GRAD_CLIP']); opt.step(); sync()
            if step in (1, 2, 3, 10, 50): log('stage 1 step %d | bucket %d | %s | XLA compiles %d' % (step, Lb, chip_mem(), n_compiles()))
            if step == gfrom: guard_c = n_compiles(); guard_t = time.time()
            if step == gto:
                dc = n_compiles() - guard_c; REC['rows_per_s'] = (gto - gfrom) * GB / (time.time() - guard_t)
                log('recompilation guard: steps %d..%d -> %d new compilations | %.1f rows/s global = %.2f rows/s/chip' % (gfrom, gto, dc, REC['rows_per_s'], REC['rows_per_s'] / max(1, ND)))
                if dc >= 5:
                    log('!!! RECOMPILING EVERY FEW STEPS (%d new compilations in %d steps) -> STOPPED, not retried' % (dc, gto - gfrom))
                    save1(); open('%s/runs/%s_guard_stop' % (C['WORK'], RUN), 'w').write(str(dc)); sys.exit(3)
            if len(lbuf) >= 50 or step == total:
                REC['loss'].append(float(torch.stack(lbuf).mean().cpu())); lbuf = []
            if time.time() - lastp > 300:
                lastp = time.time(); el = time.time() - t0
                log('stage 1 step %d / %d | loss %.4f | %.1f rows/s global | eta %.2f h | %s | XLA compiles %d' % (
                    step, total, REC['loss'][-1] if REC['loss'] else float('nan'), step * GB / el, (total - step) * el / step / 3600, chip_mem(), n_compiles()))
            late = time.time() > deadline if (step % 10 == 0 or step in ev_steps) else False
            if step in ev_steps or late: evaluate1(step)
            if late: log('!!! SAFETY STOP of stage 1 at step %d / %d (the time of stage 2 is kept)' % (step, total)); stopped = True; break
        REC['stop'] = stopped
        if np.isnan(REC['rows_per_s']): REC['rows_per_s'] = step * GB / max(1e-6, time.time() - t0)
        save1(); sd = CL.state_of(net, START, END); torch.save(sd, S1P)
        json.dump(dict(run=RUN, hours=(time.time() - t0) / 3600, steps=step, total=total, stopped=stopped, rows_per_s=REC['rows_per_s'], world=S1N, accum=1, batch=BS1,
                       epochs=float(R['EPOCHS1']), devices=ND, mesh=[NDATA, int(C['TP']) if mesh is not None else 1], bz=REC['bz'], bp=REC['bp']), open(S1DONE, 'w'))
        log('stage 1 done | %.2f h | steps %d / %d | BA_zero %s | weights -> %s' % ((time.time() - t0) / 3600, step, total, ['%.4f' % x for x in REC['bz']], S1P))
        del opt; gc.collect()
    else:
        log('stage 1 already done (%s): skipped' % S1DONE)

    # =========================== stage 2 (ntl_tpu.py jobs, one after the other, the base stays on the chips) ===========================
    S1D = json.load(open(S1DONE)); SD1 = torch.load(S1P, map_location='cpu')
    COMP_IX = np.where(FOLD >= 0)[0]; t2 = time.time(); done2 = []

    class GroupSampler:   # = ntl_tpu.py GroupSampler
        def __init__(s, rows, seed_):
            s.rng = np.random.default_rng(seed_); by = {}
            for r in rows: by.setdefault(int(GRP[r]), []).append(int(r))
            s.keys = np.array(list(by)); s.pool = {k: np.array(v) for k, v in by.items()}
            wt = np.array([min(len(s.pool[k]), 3) for k in s.keys], np.float64); s.wt = wt / wt.sum()
            s.single = sum(1 for v in by.values() if len(v) == 1)
        def batch(s):
            idx, gid = [], []
            while len(idx) < BS2:
                k = int(s.keys[s.rng.choice(len(s.keys), p=s.wt)]); rows = s.pool[k]
                for r in s.rng.choice(rows, size=min(3, len(rows)), replace=False)[:BS2 - len(idx)]: idx.append(int(r)); gid.append(k)
            return idx, gid

    for job in C['FOLDS']:
        mark = '%s/runs/%s_%s_done' % (C['WORK'], RUN, job)
        if os.path.exists(mark): log('job %s already done: skipped' % job); done2.append(job); continue
        if time.time() > C['DEADLINE'] - 300: log('!!! job %s not started: no time left' % job); continue
        tj = time.time()
        k = -1 if job == 'full' else int(job[1:]); tr_comp = COMP_IX[FOLD[COMP_IX] != k]; ev = COMP_IX[FOLD[COMP_IX] == k]
        sj = C['SEED'] + int(R.get('SEED_ADD', 0)) + (k if k >= 0 else 9); torch.manual_seed(sj)
        if XLA: xm.set_rng_state(sj)
        n_s1 = CL.load_state(net, SD1, START, END); sync()                 # LoRA + heads back to the shared stage-1 weights
        REC2 = dict(s2_G=[], s2_bz=[], loss2=[], stop2=False)
        cw = put(class_weights(YALL[tr_comp]), None); sampler = GroupSampler(tr_comp, sj + 2000)
        total = max(1, int(round(math.ceil(len(tr_comp) / BS2) * C['EPOCHS2'])))
        opt, base = make_opt(C['LR2_SCALE'])
        log('job %s | stage 2 | rows %d | groups %d (singletons %d) | epochs %.2f | steps %d | batch %d (+ pad to %d) | lr LoRA %.1e, heads %.1e | held-out %d | %d LoRA modules reset to stage 1' % (
            job, len(tr_comp), len(sampler.keys), sampler.single, C['EPOCHS2'], total, BS2, int(math.ceil(BS2 / PADM) * PADM), base[0], base[-1], len(ev), n_s1))
        net.train(); lbuf, stopped = [], False
        for step in range(1, total + 1):
            f = warmup_cosine(step - 1, total)
            for g_, b_ in zip(opt.param_groups, base): g_['lr'] = b_ * f
            idx, gid = sampler.batch()
            ids, am, w, yb, A, keep, NB = batch_tensors([(idx, gid)])
            loss = slice_loss(features(ids, am), yb, w, A, keep, cw, 1)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(P_ALL, C['GRAD_CLIP']); opt.step(); sync()
            lbuf.append(loss.detach())
            if job == C['FOLDS'][0] and step in (1, 2, 3, 10, 50): log('stage 2 step %d | %s | XLA compiles %d' % (step, chip_mem(), n_compiles()))
            if len(lbuf) >= 100 or step == total: REC2['loss2'].append(float(torch.stack(lbuf).mean().cpu())); lbuf = []
            if time.time() > C['DEADLINE']: log('!!! SAFETY STOP of job %s at step %d / %d (platform limit)' % (job, step, total)); stopped = True; break
        REC2['stop2'] = stopped
        if len(ev):
            G = predict(ev); bz = ba_zero(YALL[ev], G); REC2['s2_G'].append(G); REC2['s2_bz'].append(bz)
            log('job %s stage 2 eval | loss %.4f | held-out BA_zero %.4f | plain argmax BA %.4f' % (job, REC2['loss2'][-1], bz, ba_plain(YALL[ev], G)))
        G2 = np.array(REC2['s2_G'], np.float32).reshape(-1, len(ev), NC) if len(ev) and REC2['s2_G'] else np.zeros((0, len(ev), NC), np.float32)
        np.savez('%s/job_%s.npz' % (OUTD, job), ev=ev, s1_steps=np.array([]), s1_G=np.zeros((0, len(ev), NC), np.float32), s1_bz=np.array([]), s2_G=G2,
                 s2_bz=np.array(REC2['s2_bz']), loss1=np.array([], np.float32), loss2=np.array(REC2['loss2'], np.float32), stop1=bool(S1D['stopped']), stop2=stopped)
        wp = '%s/%s' % (WS, R['A_NAME'] + ('' if job == 'full' else '_' + job))
        torch.save(CL.state_of(net, START, END), '%s/%s_stage2.pt' % (WS, job))
        n_exp = CL.export_a(net, wp, C['CLASSES'], C['LORA_R'], C['LORA_ALPHA'], MC.get('REPO') or '', extra=dict(
            job=job, run=RUN, model=mname, stage1=dict(steps=S1D['steps'], total=S1D['total'], world=S1D['world'], batch=S1D['batch'], bz=S1D['bz'], mesh=S1D.get('mesh')),
            held_out=int(len(ev)), stage2_bz=REC2['s2_bz'], stop1=bool(S1D['stopped']), stop2=stopped, a_keep=MC.get('A_KEEP')))
        open(mark, 'w').write('%.4f' % ((time.time() - tj) / 3600)); done2.append(job)
        log('job %s done | %.2f h | A format: %d LoRA modules + heads -> %s | XLA compiles %d' % (job, (time.time() - tj) / 3600, n_exp, wp, n_compiles()))
        del opt; gc.collect()
    json.dump(dict(run=RUN, hours=(time.time() - t2) / 3600, done=done2), open('%s/runs/%s_s2_done.json' % (C['WORK'], RUN), 'w'))
    log('stage 2 over | %.2f h | jobs done %s | total %.2f h | XLA compiles %d' % ((time.time() - t2) / 3600, done2, (time.time() - T_START) / 3600, n_compiles()))
    if len(done2) < len(C['FOLDS']): sys.exit(4)


if __name__ == '__main__':
    main(sys.argv)
