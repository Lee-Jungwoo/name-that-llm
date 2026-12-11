# ---- results per run (v20-H16): K0 per job, the out-of-fold training-form (bf16) predictions of the warm-started fold adapters (B0),
#      vs the public honest B0 OOF of the same cell. The judgement input is the A-style fp16 re-inference (kernel ntl-v20-h16-astyle, design 6). ----
def wba(yt, yp, k=18):
    sup = np.bincount(yt, minlength=k); hit = np.bincount(yt, weights=(yp == yt).astype(float), minlength=k); m = sup > 0
    return float(np.mean(hit[m] / sup[m])) if m.any() else float('nan')
SUMMARY = {}
for rd in RUNS:
    run = rd['name']; od = '%s/%s' % (OUT, run)
    if not os.path.isdir(od): print('\n==== %s: not run ====' % run); continue
    PUBL = np.load(WORK + '/pub_%s.npy' % rd['cell'])
    G = np.zeros((n_tr, NC), np.float32); G0 = np.zeros((n_tr, NC), np.float32); have = np.zeros(n_tr, bool); have0 = np.zeros(n_tr, bool); rows = []
    for f in FOLDS:
        jp = '%s/job_%s.json' % (od, f)
        if not os.path.exists(jp): rows.append(dict(job=f, status='-')); continue
        J = json.load(open(jp)); k0 = J.get('k0', {})
        r_ = dict(job=f, status=J.get('status'), k0='%s cos %.5f arg %.3f' % ('PASS' if k0.get('pass') else 'FAIL', k0.get('cos_median', float('nan')), k0.get('argmax_agree', float('nan'))) if f != 'full' else
                  ('go' if k0.get('pass') else 'stop') + (' (unconfirmed)' if k0.get('unconfirmed') else ''),
                  curve=' '.join('%s:%.4f' % (c_['phase'][0], c_['ba']) for c_ in J.get('curve', [])), hours='%.2f' % J.get('hours', float('nan')),
                  speed=' '.join('%s %.1f r/s' % (p_['tag'], p_['rows_per_s']) for p_ in J.get('phases', [])))
        rows.append(r_)
        z = np.load('%s/job_%s.npz' % (od, f)); ev = z['ev']
        if len(ev) and len(z['G0']): G0[ev] = z['G0']; have0[ev] = True
        if len(ev) and len(z['G']) and J.get('status') == 'done': G[ev] = z['G']; have[ev] = True
    print('\n==== %s (cell %s, extra x %d) ====' % (run, rd['cell'], rd['extra_epochs']))
    print(pd.DataFrame(rows).to_string(index=False))
    if have.any():
        bo = wba(y[have], G[have].argmax(1)); bp = wba(y[have], PUBL[have].argmax(1))
        print('OOF %s training form (bf16), %d rows (folds %s): plain BA %.4f vs public %.4f on the same rows -> delta %+.4f | per fold %s' % (
            run, have.sum(), sorted(set(FOLD[have].tolist())), bo, bp, bo - bp,
            ' '.join('f%d %.4f/%.4f' % (k_, wba(y[have & (FOLD == k_)], G[have & (FOLD == k_)].argmax(1)), wba(y[have & (FOLD == k_)], PUBL[have & (FOLD == k_)].argmax(1))) for k_ in range(5) if (have & (FOLD == k_)).any())))
        SUMMARY[run] = dict(rows=int(have.sum()), ba=bo, ba_public=bp, delta=bo - bp)
    np.savez('%s/oof.npz' % od, ids=np.array([str(x) for x in train.id.values], dtype='U'), y=y, fold=FOLD, labels=np.array(CLASSES), have=have, have0=have0, G=G, G0=G0, pub=PUBL,
             note='%s: plain log-probs, columns = A LABELS (sorted); B0 folds; G = after warm start (training form, bf16 on TPU), G0 = public adapter before any update (K0); pub = public honest OOF' % run)
    print('A-format folders:', sorted(os.path.basename(x) for x in glob.glob('%s/%s/*' % (WSTAGE, run))))
json.dump(SUMMARY, open(OUT + '/summary.json', 'w'), indent=1)
for f in ('cl6_load.py', 'ntl_ws.py'): shutil.copy(f, OUT + '/' + f)
os.makedirs(OUT + '/logs', exist_ok=True)
for f in glob.glob(WORK + '/logs/*.log'): shutil.copy(f, OUT + '/logs/')
for f in glob.glob(WORK + '/runs/*.json') + glob.glob(WORK + '/models/*.json'): shutil.copy(f, OUT + '/logs/')
stage('done | output %.1f GB: %s (results, logs), %s (A-format weights per run) -> next: kernel ntl-v20-h16-astyle (A-style fp16 OOF, design 6)' % (du_gb(KW), OUT, WSTAGE))
