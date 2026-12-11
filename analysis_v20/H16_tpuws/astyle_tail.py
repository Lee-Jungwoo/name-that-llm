    last_unit = None
    for (key, rows, ai, ad) in spec['pairs']:
        enc = [enc_all[i] for i in rows]
        lp_arr, done_arr, _ = RES[key]
        if True:
            est = last_unit if last_unit is not None else 0.12 * len(rows) * 1.25
            if time.time() + est > STOP_AT - 60:
                STATE['stopped'] = f'guard before {key} a{ai} (est {est:.0f}s)'
                log('TIME GUARD:', STATE['stopped']); return
            tu = time.time()
            adp = os.path.join(ad, 'adapter') if os.path.exists(os.path.join(ad, 'adapter', 'adapter_config.json')) else ad
            acfg = json.load(open(os.path.join(adp, 'adapter_config.json'))); scale = acfg['lora_alpha'] / acfg['r']
            sd = load_file(os.path.join(adp, 'adapter_model.safetensors')); deltas = []
            for k, v in sd.items():
                if '.lora_A.' not in k: continue
                name = k.replace('base_model.model.', '', 1).split('.lora_A.')[0]
                if name not in mods and ('model.' + name) in mods: name = 'model.' + name
                B = sd[k.replace('.lora_A.', '.lora_B.')]
                for _md in _mods:
                    W = _md[name].weight
                    W += ((B.to(W.device, torch.float32) @ v.to(W.device, torch.float32)) * scale).to(W.dtype)
                    deltas.append((W, B, v))
            if os.path.exists(os.path.join(ad, 'heads.pt')): H = torch.load(os.path.join(ad, 'heads.pt'), map_location='cpu')
            else: H = dict(load_file(os.path.join(ad, 'heads.safetensors')))
            if os.path.exists(os.path.join(ad, 'meta.json')):
                _lab = json.load(open(os.path.join(ad, 'meta.json')))['labels']; _perm = [_lab.index(l) for l in LABELS]
                for _p in ('plain', 'centered'): H[f'{_p}.weight'] = H[f'{_p}.weight'][_perm]; H[f'{_p}.bias'] = H[f'{_p}.bias'][_perm]
            hid = H['norms.0.weight'].shape[0]
            norms = [torch.nn.LayerNorm(hid) for _ in L]
            for i, nm in enumerate(norms): nm.load_state_dict({'weight': H[f'norms.{i}.weight'], 'bias': H[f'norms.{i}.bias']})
            Z = featurize(enc, norms, hid)
            for W, B, A_ in deltas:
                W -= ((B.to(W.device, torch.float32) @ A_.to(W.device, torch.float32)) * scale).to(W.dtype)
            torch.cuda.empty_cache()
            del deltas, sd; gc.collect()
            hd = lambda p, X: lsm(X @ H[f'{p}.weight'].float().numpy().T + H[f'{p}.bias'].float().numpy())
            lp_arr[rows] = hd('plain', Z)
            done_arr[ai] = True; last_unit = time.time() - tu
            save()
            c = np.exp(lp_arr[rows, y[rows]]); ba = float(np.mean([np.mean(lp_arr[rows][y[rows] == q].argmax(1) == q) for q in np.unique(y[rows])]))
            log(f'  l24 {spec["name"]}: {key} adapter {os.path.basename(ad)} done {last_unit:.0f}s ({len(rows)} rows, '
                f'{last_unit/len(rows):.3f} s/row, bf16 redo batches {sum(OVF)}) | mean correct-prob {c.mean():.4f} | BA {ba:.4f}')
    del m, mods, _ms, _mods; gc.collect(); torch.cuda.empty_cache()


FOLDS = ['f0', 'f1', 'f2', 'f3', 'f4']
runs = [r for r in a.runs.split(',') if r]
try:
    for cell in ('q8v5', 'll8v5', 'q14v5'):
        pairs = []
        mine = [r for r in runs if r.replace('x2', '') == cell and os.path.isdir(os.path.join(WROOT, r))]
        for r in mine:
            ads = [os.path.join(WROOT, r, f'{cell}_{f}') for f in FOLDS]
            RES[f'astyle_{r}'] = (np.full((N, 18), np.nan, np.float32), np.zeros(5, bool), ads)
            for k, ad in enumerate(ads):
                if os.path.exists(os.path.join(ad, 'heads.pt')): pairs.append((f'astyle_{r}', np.where(FOLD == k)[0], k, ad))
                else: log(f'  {r} {cell}_f{k}: no folder (job not done)')
        if not pairs: log(f'{cell}: nothing to do'); continue
        RES[f'pub_f0_{cell}'] = (np.full((N, 18), np.nan, np.float32), np.zeros(1, bool), [pub_dir(f'{cell}_f0')])
        pairs.append((f'pub_f0_{cell}', np.where(FOLD == 0)[0], 0, pub_dir(f'{cell}_f0')))
        path, keep, bs, dp = CELL[cell]
        SPEC = {"name": cell, "type": "l24", "path": path, "keep": keep, "layers": [2, 4, 6, 8, 12, 16, 20, 24], "bs": bs, "max_len": a.max_len, "twin": 0.35, "dp": dp, "pairs": pairs, "adapters": [p_[3] for p_ in pairs]}
        log(f'{cell}: {len(pairs)} units ({mine}) | base {path} | keep {keep} bs {bs}')
        l24_probe(SPEC, train.text.values, None)
        save()
    print('== ASTYLE DONE' + (f' (time stop: {STATE["stopped"]})' if STATE['stopped'] else ''), flush=True)
except Exception as e:
    import traceback; traceback.print_exc()
    try: save()
    except Exception: pass
    print('== ASTYLE FAIL', repr(e)[:300], flush=True); sys.exit(1)
