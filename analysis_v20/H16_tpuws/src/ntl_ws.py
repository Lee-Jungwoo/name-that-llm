# v20-H16 (ours): warm start of A's L24 cells from the public v5 adapters (dhruvtibarewal/nlm-l24-adapters-v5, MIT), the #4 recipe
# (v20-H10 q8ws.py): public <cell>_fk -> extra rows (Open Pool v20, 5,004) x EXTRA_EPOCHS -> competition rows of B0 folds != k x 1
# (full: public <cell> -> extra -> every competition row). Export in the public file set (cl6_load.export_public_form).
#   python ntl_ws.py <cfg.json> <run> <jobs, e.g. f0 or f0,f1,f2,f3,f4,full> <try> <backend>
#   backend xla1 : one XLA device (one TPU chip per process; 8B cells)
#           spmd : torch_xla SPMD over every device, mesh (data = devices / TP, model = TP) (q14v5; code of v20-H13 ntl_spmd.py)
#           cpu  : plain torch on the CPU (CPU test path; no XLA)
# Recipe (H10 3장): micro = up to 3 rows of one prompt group; update = 6 micros (accum 6); per micro CE(plain(drop z)) mean
# + CE(centered(drop(z - micro mean))) mean if >= 2 rows, / micros in the update; head dropout 0.1; AdamW(0.9, 0.999, wd 0.01)
# LoRA 5e-5 / heads 5e-4, warm-up 10 % -> cosine to 0, clip 1.0; a new optimiser per phase. TPU form: every micro has 3 slots
# (missing slots: weight 0, own group); a chunk = CHUNK_MICROS micros (8B: 3 = 9 rows, x 2 chunks per update; SPMD: 6 = 18 rows + pad);
# the gradients of the chunks of one update are summed before the step (= the H10 update). K0 gate before any update (design 3.2).
import os, sys, json, time, math, gc
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F


def main(argv):
    C = json.load(open(argv[1])); RUN = argv[2]; JOBS = argv[3].split(','); TRY = int(argv[4]); BACKEND = argv[5]
    R = json.load(open('%s/runs/%s.json' % (C['WORK'], RUN)))
    T_START = time.time(); FP32 = os.environ.get('H16_FP32', '0') == '1'
    XLA = BACKEND in ('spmd', 'xla1'); mesh = None; xs = None; ND = 1
    if XLA:
        import torch_xla, torch_xla.core.xla_model as xm, torch_xla.runtime as xr
        if BACKEND == 'spmd':
            xr.use_spmd()
            import torch_xla.distributed.spmd as xs
            ND = xr.global_runtime_device_count(); TP = int(R['TP'])
            assert ND >= TP and ND % TP == 0, 'SPMD needs a multiple of %d devices, found %d' % (TP, ND)
            mesh = xs.Mesh(np.arange(ND), (ND // TP, TP), ('data', 'model'))
        DEV = xm.xla_device()
    else:
        if C['REQUIRE_XLA']: raise RuntimeError('torch_xla required')
        DEV = torch.device('cpu')
    torch.set_num_threads(int(os.environ.get('H12_THREADS', '4')))
    AMP = XLA and not FP32
    NDATA = (ND // int(R['TP'])) if mesh is not None else 1
    PADM = max(int(R.get('PAD_MULT', 1)), NDATA)
    CM = int(R['CHUNK_MICROS']) if TRY <= 1 else int(R['CHUNK_MICROS_RETRY'])     # micros per chunk (a retry after a crash: smaller chunks)
    MS = 3                                                                         # slots per micro (= H10 micro 3)
    ACC = int(C['ACCUM'])                                                          # micros per update (H10 accum 6)
    assert ACC % CM == 0, (ACC, CM)
    EB = int(C['EVAL_BS'])
    EQ_DUMP = os.environ.get('H16_EQUIV_DUMP', '')

    def log(*a): print('[ws %s %s %s | %.2f h]' % (BACKEND, RUN, ','.join(JOBS), (time.time() - T_START) / 3600), *a, flush=True)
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
            for i in (range(min(ND, 8)) if mesh is not None else [None]):
                d = xm.get_memory_info(torch_xla.device(i) if i is not None else DEV)
                if 'bytes_used' in d: out.append('%.2f%s' % (d['bytes_used'] / 1e9, ('/%.2f' % (d['peak_bytes_used'] / 1e9)) if 'peak_bytes_used' in d else ''))
                elif 'kb_total' in d: out.append('%.2f' % ((d['kb_total'] - d['kb_free']) / 1e6))
            lim = d.get('bytes_limit', 0) / 1e9 if isinstance(d, dict) else 0
            return 'chip memory used(/peak) GB %s of %.2f' % (' '.join(out), lim)
        except Exception as e: return 'chip memory n/a (%s)' % str(e)[:80]

    sys.path.insert(0, os.getcwd()); import cl6_load as CL
    mname = R['MODEL']; NC = C['NC']; BUCKETS = np.array(C['BUCKETS'])
    MC = json.load(open('%s/models/%s.json' % (C['WORK'], mname))); D, START, END, PAD = MC['D'], MC['START'], MC['END'], MC['PAD']
    M = np.load('%s/meta_%s.npz' % (C['WORK'], mname)); IDS = M['ids']; LEN = M['LEN']; OFF = M['OFF']; YALL = M['YALL']; FOLD = M['FOLD']; GRP = M['GRP']
    PUB = np.load('%s/pub_%s.npy' % (C['WORK'], R['CELL']))       # public honest B0 OOF log-probs of this cell, competition rows (A LABELS order)
    OUTD = '%s/%s' % (C['OUT'], RUN); WS = '%s/%s' % (C['WSTAGE'], RUN); os.makedirs(OUTD, exist_ok=True); os.makedirs(WS, exist_ok=True)
    COMP_IX = np.where(FOLD >= 0)[0]; EXTRA_IX = np.where(FOLD < 0)[0]
    NCOMP = len(COMP_IX); assert (COMP_IX == np.arange(NCOMP)).all(), 'competition rows first'

    # ---- the model, once per process (SPMD: placed parameter by parameter with its annotation, as v20-H13) ----
    torch.manual_seed(C['SEED'])
    model = CL.load_base(MC['MODEL_PATH'], END, dtype=torch.bfloat16 if AMP else torch.float32)
    net, n_lora = CL.make_net(model, START, END, MC['DEPTHS'], D, NC, C['LORA_R'], C['LORA_ALPHA'], C['LORA_DROPOUT'], MC['DROP_FIRST'], final_norm=MC.get('FINAL_NORM', False))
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
    P_LORA, P_TOP, P_HEAD = CL.param_groups(net, START, END); P_ALL = P_LORA + P_HEAD
    assert not P_TOP, 'no fully trained layer in the A format'
    log('%s on %s | backend %s | devices %d, mesh %s | %d tensors split | placed in %.0f s | LoRA %d modules %.1fM | heads %.2fM | final norm %s | %s | chunk %d micros x %d slots, %d micros per update | checkpointing: %s | %s' % (
        mname, DEV, BACKEND, ND, None if mesh is None else '%dx%d' % (NDATA, int(R['TP'])), n_sh, time.time() - t_pl, n_lora, sum(p.numel() for p in P_LORA) / 1e6,
        sum(p.numel() for p in P_HEAD) / 1e6, MC.get('FINAL_NORM'), 'fp32' if not AMP else 'bf16 trunk + autocast', CM, MS, ACC, CK, chip_mem()))

    def put(a, spec):
        t = torch.from_numpy(a).to(DEV)
        if mesh is not None and spec is not None: xs.mark_sharding(t, mesh, spec)
        return t

    def chunk_tensors(micros, n_upd_micros):
        """micros = [rows of one micro (<= 3)] * (<= CM) -> CM*3 slots (+ pad to PADM); weight 1 / (rows of the micro x micros in the update);
        centring matrix A inside a micro only; keep = micro has >= 2 rows."""
        rows, w, g, kp = [], [], [], []
        for mi in range(CM):
            mic = list(micros[mi]) if mi < len(micros) else []
            n = len(mic)
            for s in range(MS):
                if s < n: rows.append(int(mic[s])); w.append(1.0 / (n * n_upd_micros)); g.append(mi); kp.append(1.0 if n >= 2 else 0.0)
                else: rows.append(-1); w.append(0.0); g.append(-1 - len(g)); kp.append(0.0)
        NB = int(math.ceil(len(rows) / PADM) * PADM)
        while len(rows) < NB: rows.append(-1); w.append(0.0); g.append(-1 - len(g)); kp.append(0.0)
        real = [j for j in rows if j >= 0]; fill = real[0]
        rows = [j if j >= 0 else fill for j in rows]
        Lb = int(BUCKETS[np.searchsorted(BUCKETS, max(LEN[j] for j in real))])
        ids = np.full((NB, Lb), PAD, np.int64); am = np.zeros((NB, Lb), np.int64)
        for r, j in enumerate(rows): ids[r, :LEN[j]] = IDS[OFF[j]:OFF[j] + LEN[j]]; am[r, :LEN[j]] = 1
        g = np.asarray(g); same = (g[:, None] == g[None, :]).astype(np.float32); A = same / same.sum(1, keepdims=True)
        w = np.asarray(w, np.float32); keep = np.asarray(kp, np.float32) * (w > 0)
        return (put(ids, ('data', None)), put(am, ('data', None)), put(w, ('data',)), put(YALL[rows].astype(np.int64), ('data',)), put(A, None),
                put(keep, ('data',)), Lb, len(real))

    def eval_tensors(b):
        n = len(b); NB = int(math.ceil(n / PADM) * PADM); rows = list(b) + [b[0]] * (NB - n)
        Lb = int(BUCKETS[np.searchsorted(BUCKETS, max(LEN[j] for j in b))])
        ids = np.full((NB, Lb), PAD, np.int64); am = np.zeros((NB, Lb), np.int64)
        for r, j in enumerate(rows): ids[r, :LEN[j]] = IDS[OFF[j]:OFF[j] + LEN[j]]; am[r, :LEN[j]] = 1
        return put(ids, ('data', None)), put(am, ('data', None))

    def features(ids, am):
        with torch.autocast('xla' if XLA else 'cpu', dtype=torch.bfloat16, enabled=AMP):
            hs = net.hidden(ids, am)
        return net.pool(hs, am)

    HEAD_DROP = float(C['HEAD_DROP'])
    def chunk_loss(z, yb, w, A, keep):
        lp = F.cross_entropy(net.plain(F.dropout(z, HEAD_DROP, net.training)), yb, reduction='none')
        lc = F.cross_entropy(net.centred(F.dropout(z - A @ z, HEAD_DROP, net.training)), yb, reduction='none')
        return (lp * w).sum() + (lc * w * keep).sum()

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
            b = o[s:s + EB]; ids, am = eval_tensors(list(b))
            outs.append((b, net.plain(features(ids, am)).float().log_softmax(-1)))
            if len(outs) >= 8: flush()
        flush(); net.train()
        return G

    def ba_plain(yv, G): return float(np.mean([np.mean(G[yv == q].argmax(1) == q) for q in np.unique(yv)]))
    def cos_centered(p, q):
        p = p - p.mean(1, keepdims=True); q = q - q.mean(1, keepdims=True)
        return (p * q).sum(1) / (np.linalg.norm(p, axis=1) * np.linalg.norm(q, axis=1) + 1e-12)

    def micro_batches(rows, rng):
        """v20-H10 micro_batches: per prompt group (shuffled), rows shuffled, cut in 3s (1 - 2 left as they are); all micros shuffled"""
        by = {}
        for r in rows: by.setdefault(int(GRP[r]), []).append(int(r))
        groups = [np.array(by[k]) for k in sorted(by)]
        out = []
        for gi in rng.permutation(len(groups)):
            rr = rng.permutation(groups[gi]); out += [rr[i:i + MS] for i in range(0, len(rr), MS)]
        return [out[i] for i in rng.permutation(len(out))]

    def train_phase(tag, micros, ev, n_checks, rec, deadline):
        updates = math.ceil(len(micros) / ACC); warm = max(1, math.ceil(updates * 0.10))
        opt = torch.optim.AdamW([{'params': P_LORA, 'lr': C['LR_LORA']}, {'params': P_HEAD, 'lr': C['LR_HEAD']}], weight_decay=C['WD'])
        base = [C['LR_LORA'], C['LR_HEAD']]
        check_at = set(int(round(updates * (i + 1) / n_checks)) for i in range(n_checks)) if (n_checks and len(ev)) else set()
        st = dict(tag=tag, updates=0, planned=updates, micros=len(micros), rows=0, slots=0, loss=[], curve=[], stopped='', seconds=0.0)
        lbuf = []; t0 = time.time(); tl = 0.0; lastp = time.time()
        log('%s phase | %d micros (%d rows) | %d updates of %d micros | warm-up %d | checks at %s | %s' % (tag, len(micros), sum(len(m) for m in micros), updates, ACC, warm, sorted(check_at), chip_mem()))
        net.train()
        for u in range(updates):
            f = (u + 1) / warm if u < warm else 0.5 * (1 + math.cos(math.pi * (u - warm) / max(1, updates - warm)))
            for g_, b_ in zip(opt.param_groups, base): g_['lr'] = b_ * f
            grp = micros[u * ACC:(u + 1) * ACC]; nm = len(grp)
            opt.zero_grad(set_to_none=True); tot = None
            for c0 in range(0, nm, CM):
                ids, am, w, yb, A, keep, Lb, nreal = chunk_tensors(grp[c0:c0 + CM], nm)
                loss = chunk_loss(features(ids, am), yb, w, A, keep)
                loss.backward(); sync()
                tot = loss.detach() if tot is None else tot + loss.detach()
                st['rows'] += nreal; st['slots'] += ids.shape[0]
            torch.nn.utils.clip_grad_norm_(P_ALL, 1.0); opt.step(); sync()
            st['updates'] += 1; lbuf.append(tot)
            if EQ_DUMP and tag == 'extra' and u + 1 == 3:   # design 5 (b) H10-formula equivalence test only (env H16_EQUIV_DUMP)
                torch.save(dict(lora=[p.detach().cpu().clone() for p in P_LORA], head=[p.detach().cpu().clone() for p in P_HEAD], micros=[[int(x) for x in m] for m in micros[:3 * ACC]],
                                updates=updates, warm=warm, chunk=CM, padm=PADM, loss=[float(x) for x in torch.stack(lbuf).cpu()]), EQ_DUMP)
                log('equivalence dump after 3 updates -> %s' % EQ_DUMP); sys.exit(0)
            if u in (0, 1, 2) and rec.get('first_log', True): log('%s update %d | bucket %d | %s | XLA compiles %d' % (tag, u + 1, Lb, chip_mem(), n_compiles()))
            if len(lbuf) >= 10 or u == updates - 1:
                vals = torch.stack(lbuf).float().cpu().numpy(); lbuf = []; st['loss'] += [float(x) for x in vals]
                if not np.isfinite(vals).all():
                    log('!!! %s: nonfinite loss at update <= %d (H10 rule: a nonfinite loss stops the job)' % (tag, u + 1)); st['stopped'] = 'nonfinite'; break
            if (u + 1) in check_at:
                tc = time.time(); G = predict(ev); ba = ba_plain(YALL[ev], G); tl += time.time() - tc
                st['curve'].append(dict(update=u + 1, rows=st['rows'], ba=ba)); rec['curve'].append(dict(phase=tag, update=u + 1, ba=ba)); rec['G_curve'].append(G)
                log('%s CURVE update %d / %d | rows %d | fold BA %.4f | loss(last 10) %s' % (tag, u + 1, updates, st['rows'], ba, ('%.4f' % float(np.mean(st['loss'][-10:]))) if st['loss'] else '-'))
            if time.time() - lastp > 300:
                lastp = time.time(); el = time.time() - t0 - tl
                log('%s update %d / %d | loss %s | %.2f rows/s (%.2f slots/s) | phase eta %.2f h | %s | XLA compiles %d' % (
                    tag, u + 1, updates, ('%.4f' % st['loss'][-1]) if st['loss'] else '-', st['rows'] / max(el, 1e-6), st['slots'] / max(el, 1e-6),
                    (updates - u - 1) * el / (u + 1) / 3600, chip_mem(), n_compiles()))
            if time.time() > deadline:
                log('!!! %s: SAFETY STOP at update %d / %d (platform limit)' % (tag, u + 1, updates)); st['stopped'] = 'time'; break
        st['seconds'] = time.time() - t0 - tl; st['rows_per_s'] = st['rows'] / max(st['seconds'], 1e-6); st['slots_per_s'] = st['slots'] / max(st['seconds'], 1e-6)
        rec['first_log'] = False
        del opt; gc.collect()
        return st

    K0_COS, K0_ARG = float(R['K0_COS']), float(R['K0_ARG'])
    done = []
    for job in JOBS:
        mark = '%s/runs/%s_%s_done' % (C['WORK'], RUN, job)
        if os.path.exists(mark): log('job %s already done: skipped' % job); done.append(job); continue
        _jp = '%s/job_%s.json' % (OUTD, job)
        if os.path.exists(_jp) and json.load(open(_jp)).get('status', '') in ('k0_fail',) or (os.path.exists(_jp) and json.load(open(_jp)).get('status', '').startswith('partial')):
            log('job %s already settled (%s): skipped' % (job, json.load(open(_jp))['status'])); continue
        tj = time.time(); k = -1 if job == 'full' else int(job[1:])
        deadline = C['DEADLINE'] - 120
        if time.time() > deadline - 300: log('!!! job %s not started: no time left' % job); continue
        tr_comp = COMP_IX[FOLD[COMP_IX] != k]; ev = COMP_IX[FOLD[COMP_IX] == k]
        sj = C['SEED'] + int(R.get('SEED_ADD', 0)) + (k if k >= 0 else 5); torch.manual_seed(sj)
        if XLA: xm.set_rng_state(sj)
        rng = np.random.default_rng(sj)
        pub_dir = R['PUB'][job]; psd, pH, pcfg = CL.read_public(pub_dir)
        n_in, n_left = CL.load_public(net, psd, pH, START, END); sync()
        rec = dict(curve=[], G_curve=[], first_log=(job == JOBS[0]))
        res = dict(run=RUN, job=job, cell=R['CELL'], pub=pub_dir, loaded_modules=n_in, public_tensors_kept=n_left, held_out=int(len(ev)), backend=BACKEND, try_=TRY, chunk_micros=CM)
        log('job %s | public %s -> %d LoRA modules loaded (%d public tensors above layer %d kept as they are) | competition train %d | held-out %d | extra %d x %.0f' % (
            job, pub_dir, n_in, n_left, END - 1, len(tr_comp), len(ev), len(EXTRA_IX), float(R['EXTRA_EPOCHS'])))
        # ---- K0 gate (design 3.2) ----
        G0 = None
        if len(ev):
            t0_ = time.time(); G0 = predict(ev); P0 = PUB[ev]
            cc = cos_centered(G0, P0); agree = float((G0.argmax(1) == P0.argmax(1)).mean())
            k0 = dict(rows=int(len(ev)), cos_median=float(np.median(cc)), cos_min=float(cc.min()), cos_p05=float(np.quantile(cc, 0.05)), argmax_agree=agree,
                      ba_ours=ba_plain(YALL[ev], G0), ba_public=ba_plain(YALL[ev], P0), thr_cos=K0_COS, thr_arg=K0_ARG, seconds=time.time() - t0_)
            k0['pass'] = bool(k0['cos_median'] >= K0_COS and agree >= K0_ARG)
            rec['curve'].append(dict(phase='start', update=0, ba=k0['ba_ours'])); rec['G_curve'].append(G0)
            log('K0 %s %s | cos median %.6f (min %.6f, p05 %.6f) | argmax agree %.4f | BA ours %.4f vs public OOF %.4f | %s (thr cos %.4f, argmax %.3f) | %.0f s' % (
                RUN, job, k0['cos_median'], k0['cos_min'], k0['cos_p05'], agree, k0['ba_ours'], k0['ba_public'], 'PASS' if k0['pass'] else 'FAIL', K0_COS, K0_ARG, k0['seconds']))
        else:   # full: no honest OOF -> the K0 of the fold jobs of this run (design 3.2)
            t_w = time.time()
            while True:
                fs = [json.load(open(p_)) for p_ in ['%s/k0_%s_%s.json' % (OUTD, RUN, f) for f in ('f0', 'f1', 'f2', 'f3', 'f4')] if os.path.exists(p_)]
                if any(x['pass'] for x in fs) or (len(fs) == 5) or time.time() - t_w > float(C.get('FULL_K0_WAIT_S', 1200)): break
                time.sleep(15)
            k0 = dict(rows=0, from_folds=len(fs), folds_pass=sum(1 for x in fs if x['pass']))
            k0['pass'] = bool(k0['folds_pass'] > 0 or not fs); k0['unconfirmed'] = not fs
            log('K0 %s full | fold K0 files %d, PASS %d -> %s%s' % (RUN, len(fs), k0['folds_pass'], 'go' if k0['pass'] else 'STOP', ' (K0 unconfirmed)' if not fs else ''))
        res['k0'] = k0; json.dump(k0, open('%s/k0_%s_%s.json' % (OUTD, RUN, job), 'w'), indent=1)
        if not k0['pass']:
            res['status'] = 'k0_fail'; json.dump(res, open('%s/job_%s.json' % (OUTD, job), 'w'), indent=1, default=float)
            np.savez('%s/job_%s.npz' % (OUTD, job), ev=ev, G0=G0 if G0 is not None else np.zeros((0, NC), np.float32), G=np.zeros((0, NC), np.float32))
            log('!!! job %s STOPPED by the K0 gate (no export)' % job); continue
        # ---- phases: extra x EXTRA_EPOCHS, then competition x 1 ----
        phases = []
        ex_m = [m for _ in range(int(R['EXTRA_EPOCHS'])) for m in micro_batches(EXTRA_IX, rng)]
        if C.get('MAX_MICROS'): ex_m = ex_m[:int(C['MAX_MICROS'])]
        phases.append(train_phase('extra', ex_m, ev, 2, rec, deadline))
        if not phases[-1]['stopped']:
            co_m = micro_batches(tr_comp, rng)
            if C.get('MAX_MICROS'): co_m = co_m[:int(C['MAX_MICROS'])]
            phases.append(train_phase('official', co_m, ev, 3, rec, deadline))
        complete = len(phases) == 2 and not phases[-1]['stopped'] and phases[-1]['updates'] == phases[-1]['planned']
        res['phases'] = [{kk: vv for kk, vv in p_.items() if kk != 'loss'} for p_ in phases]; res['loss'] = {p_['tag']: p_['loss'] for p_ in phases}
        res['curve'] = rec['curve']; res['complete'] = bool(complete)
        G = predict(ev) if len(ev) else np.zeros((0, NC), np.float32)
        if len(ev): res['final_ba'] = ba_plain(YALL[ev], G); res['final_vs_public_cos_median'] = float(np.median(cos_centered(G, PUB[ev])))
        np.savez('%s/job_%s.npz' % (OUTD, job), ev=ev, G0=G0 if G0 is not None else np.zeros((0, NC), np.float32), G=G,
                 G_curve=np.array(rec['G_curve'], np.float32) if rec['G_curve'] else np.zeros((0, len(ev), NC), np.float32),
                 curve_ba=np.array([c_['ba'] for c_ in rec['curve']], np.float32))
        if complete:
            wp = '%s/%s' % (WS, R['A_NAME'] + ('' if job == 'full' else '_' + job))
            n_ex, n_kept = CL.export_public_form(net, wp, psd, pH, pcfg, extra_meta=dict(run=RUN, job=job, cell=R['CELL'], public=pub_dir, k0=k0, curve=rec['curve'],
                                                 phases=res['phases'], final_ba=res.get('final_ba'), recipe='v20-H16 = v20-H10 #4 recipe, extra x %s' % R['EXTRA_EPOCHS']))
            res['export'] = dict(path=wp, modules=n_ex, public_kept=n_kept); res['status'] = 'done'
            open(mark, 'w').write('%.4f' % ((time.time() - tj) / 3600)); done.append(job)
        else:
            res['status'] = 'partial:' + ','.join(p_['stopped'] or 'ok' for p_ in phases)
        res['hours'] = (time.time() - tj) / 3600
        json.dump(res, open('%s/job_%s.json' % (OUTD, job), 'w'), indent=1, default=float)
        log('job %s %s | %.2f h | start BA %s -> final BA %s | %s | XLA compiles %d' % (job, res['status'], res['hours'], ('%.4f' % k0.get('ba_ours')) if 'ba_ours' in k0 else '-',
            ('%.4f' % res['final_ba']) if 'final_ba' in res else '-', ' | '.join('%s %.2f rows/s %d/%d upd' % (p_['tag'], p_['rows_per_s'], p_['updates'], p_['planned']) for p_ in phases), n_compiles()))
        gc.collect()
    log('over | jobs done %s of %s | total %.2f h | XLA compiles %d' % (done, JOBS, (time.time() - T_START) / 3600, n_compiles()))
    if len(done) < len(JOBS): sys.exit(4)


if __name__ == '__main__':
    main(sys.argv)
