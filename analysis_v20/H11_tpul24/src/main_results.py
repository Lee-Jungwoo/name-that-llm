# ---- results: per job and out-of-fold (B0 folds), after stage 1 and after stage 2; the A-format folders ----
for m in MODELS:
    mc = json.load(open('%s/models/%s.json' % (WORK, m))) if os.path.exists('%s/models/%s.json' % (WORK, m)) else {}
    G1 = np.zeros((n_tr, NC), np.float32); G2 = np.zeros((n_tr, NC), np.float32); h1 = np.zeros(n_tr, bool); h2 = np.zeros(n_tr, bool); rows = []
    for f in FOLDS:
        p = '%s/%s/job_%s.npz' % (OUT, m, f)
        if not os.path.exists(p): rows.append(dict(job=f, stage1='-', stage2='-')); continue
        z = np.load(p); ev = z['ev']
        if len(ev) and len(z['s1_G']): G1[ev] = z['s1_G'][-1]; h1[ev] = True
        if len(ev) and len(z['s2_G']): G2[ev] = z['s2_G'][-1]; h2[ev] = True
        rows.append(dict(job=f, stage1=' '.join('%.4f@%d' % (b_, s_) for b_, s_ in zip(z['s1_bz'], z['s1_steps'])) + (' STOPPED' if bool(z['stop1']) else ''),
                         stage2=' '.join('%.4f' % b_ for b_ in z['s2_bz']) + (' STOPPED' if bool(z['stop2']) else ''),
                         loss1_last=float(z['loss1'][-1]) if len(z['loss1']) else float('nan'), loss2_last=float(z['loss2'][-1]) if len(z['loss2']) else float('nan')))
    print('\n==== %s: held-out BA_zero per job (stage 1: at its evaluation steps; stage 2: at its end) ====' % m)
    print(pd.DataFrame(rows).to_string(index=False))
    for tag, G, h in (('stage 1', G1, h1), ('stage 2', G2, h2)):
        if h.any():
            print('OOF %s (%d rows): plain argmax BA %.4f | BA_zero %.4f | per fold plain %s' % (tag, h.sum(), ba(y[h], decide(G[h])), ba(y[h], decide(G[h], True)),
                  ['%.4f' % ba(y[h & (FOLD == k)], decide(G[h & (FOLD == k)])) if (h & (FOLD == k)).any() else '-' for k in range(5)]))
    print('REFERENCE public q8v5 fold adapters on the same B0 folds (out/v20/H7/judge/q8v5_oof_B0.npz): plain argmax BA 0.6142')
    np.savez('%s/%s/oof.npz' % (OUT, m), ids=train.id.values.astype(str), y=y, fold=FOLD, labels=np.array(CLASSES), have1=h1, have2=h2,
             stage1=G1, stage2=G2, note='log-probs (plain head), columns = labels (A order, sorted); B0 folds; rows without a done job are 0 with have*=False')
    print('A-format folders:', sorted(os.path.basename(x) for x in glob.glob('%s/%s/%s*' % (WSTAGE, m, A_NAME))))
for f in ('cl6_load.py', 'ntl_tpu.py'): shutil.copy(f, OUT + '/' + f)
os.makedirs(OUT + '/logs', exist_ok=True)
for f in glob.glob(WORK + '/logs/*.log'): shutil.copy(f, OUT + '/logs/')
stage('done | output %.1f GB: %s (results, logs), %s (A-format weights) -> make a dataset from the output' % (du_gb(KW), OUT, WSTAGE))
