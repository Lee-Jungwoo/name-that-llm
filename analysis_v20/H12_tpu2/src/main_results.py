# ---- results per run: stage 1 (data parallel, every competition row) and the out-of-fold stage 2 (B0 folds); the A-format folders ----
REFS = {'q8v5': ('public q8v5 fold adapters, same B0 folds (out/v20/H7/judge/q8v5_oof_B0.npz)', 0.6142),
        'q8v5e2': ('public q8v5 fold adapters, same B0 folds (out/v20/H7/judge/q8v5_oof_B0.npz)', 0.6142),
        'll8v5': ('public ll8v5 (amanatar bank m_ll8v5, v5 author folds = B0 assumed)', 0.5968)}
for rd in RUNS:
    run = rd['name']; od = '%s/%s' % (OUT, run)
    if not os.path.isdir(od): print('\n==== %s: not run ====' % run); continue
    G1 = np.zeros((n_tr, NC), np.float32); G2 = np.zeros((n_tr, NC), np.float32); h1 = np.zeros(n_tr, bool); h2 = np.zeros(n_tr, bool); rows = []
    s1p = '%s/%s_s1.npz' % (od, run)
    if os.path.exists(s1p):
        z = np.load(s1p)
        if len(z['G']): G1[z['ev']] = z['G'][-1]; h1[z['ev']] = True
        print('\n==== %s stage 1 (data parallel, world %d x batch %d, %d steps of %.3f epochs%s, %.1f rows/s): BA_zero on %d competition rows %s | plain BA %s ====' % (
            run, int(z['world']), int(z['batch']), int(z['total']), float(z['epochs']), ' STOPPED' if bool(z['stop']) else '', float(z['rows_per_s']), len(z['ev']),
            ' '.join('%.4f@%d' % (b_, s_) for b_, s_ in zip(z['bz'], z['steps'])), ' '.join('%.4f' % b_ for b_ in z['bp'])))
    for f in FOLDS:
        p = '%s/job_%s.npz' % (od, f)
        if not os.path.exists(p): rows.append(dict(job=f, stage2='-')); continue
        z = np.load(p); ev = z['ev']
        if len(ev) and len(z['s2_G']): G2[ev] = z['s2_G'][-1]; h2[ev] = True
        rows.append(dict(job=f, stage2=' '.join('%.4f' % b_ for b_ in z['s2_bz']) + (' STOPPED' if bool(z['stop2']) else ''),
                         loss2_last=float(z['loss2'][-1]) if len(z['loss2']) else float('nan')))
    print('==== %s: held-out BA_zero per stage-2 job ====' % run)
    print(pd.DataFrame(rows).to_string(index=False))
    for tag, G, h in (('stage 1', G1, h1), ('stage 2', G2, h2)):
        if h.any():
            print('OOF %s %s (%d rows): plain argmax BA %.4f | BA_zero %.4f | per fold plain %s' % (run, tag, h.sum(), ba(y[h], decide(G[h])), ba(y[h], decide(G[h], True)),
                  ['%.4f' % ba(y[h & (FOLD == k)], decide(G[h & (FOLD == k)])) if (h & (FOLD == k)).any() else '-' for k in range(5)]))
    print('REFERENCE %s: plain argmax BA %.4f' % REFS.get(run, ('-', float('nan'))))
    np.savez('%s/oof.npz' % od, ids=train.id.values.astype(str), y=y, fold=FOLD, labels=np.array(CLASSES), have1=h1, have2=h2,
             stage1=G1, stage2=G2, note='%s: log-probs (plain head), columns = labels (A order, sorted); B0 folds; stage1 = the shared data-parallel stage 1 (all rows held out); rows without a done job are 0 with have*=False' % run)
    print('A-format folders:', sorted(os.path.basename(x) for x in glob.glob('%s/%s/%s*' % (WSTAGE, run, rd['a_name']))))
for f in ('cl6_load.py', 'ntl_tpu.py', 'ntl_dp.py'): shutil.copy(f, OUT + '/' + f)
os.makedirs(OUT + '/logs', exist_ok=True)
for f in glob.glob(WORK + '/logs/*.log'): shutil.copy(f, OUT + '/logs/')
for f in glob.glob(WORK + '/runs/*.json'): shutil.copy(f, OUT + '/logs/')
stage('done | output %.1f GB: %s (results, logs), %s (A-format weights per run) -> make a dataset from the output' % (du_gb(KW), OUT, WSTAGE))
