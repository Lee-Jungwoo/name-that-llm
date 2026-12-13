"""v21-H56 R80 CPU dry-run (design 92944f7 6장) of the built modules (mods/) and notebook cells, no GPU.
    PYTHONPATH=<scratch>/lgb nice -n 10 out/venv_torch/venv/bin/python -I -W ignore analysis_v21/H56_kimint4/dryrun_h56.py <scratch dir> \
        | tee analysis_v21/H56_kimint4/logs/dryrun_h56.log
Fake /kaggle/input: every file of the two weight stores at its real size (sparse, no data), with the real small files
(GLM tokenizer · config, Kimi manifests · config · tiktoken.model) and the real safetensors headers we fetched
(GLM 4 of 79 files: layer 0 · 3 · 77 · top; Kimi all 94); siddhantrajhans code and probe as published.
Only the two GPU programs are stubbed: stream_author (GLM INT4) / run_pipeline (Flash) write score files of the real format
on the real token stream, and the Kimi layer runner returns pooled states and log-probs of the real shapes.
"""
import contextlib, hashlib, io, json, os, re, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]; HERE = ROOT / 'analysis_v21/H56_kimint4'; MODS = HERE / 'mods'
SC = Path(sys.argv[1]).resolve(); FAKE = SC / 'h56fake'; IN = FAKE / 'input'
SID = ROOT / 'out/v21/H35/ext/sidd_code'; SIDW = ROOT / 'out/v21/H35/ext/sidd_w'; KM = ROOT / 'out/v21/H35/ext/kimi_meta'; R76 = ROOT / 'out/v21/H36/r76'
DATA = ROOT / 'data/name-that-llm'; PB115 = ROOT / 'out/v20/H5/pb115_public'
sys.path.insert(0, str(MODS))
ok = True


def check(name, cond, info=''):
    global ok; ok &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name + (f'  [{info}]' if info else ''), flush=True)


def sparse(p, size, head=b''):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'wb') as f:
        f.write(head); f.truncate(size)


def st_header(h, size):
    """safetensors header bytes for a file of `size` bytes, padded to the original header length."""
    end = max(v['data_offsets'][1] for k, v in h.items() if k != '__metadata__')
    n = size - 8 - end; b = json.dumps(h, separators=(',', ':')).encode()
    assert len(b) <= n, (len(b), n)
    return len(b).to_bytes(8, 'little') if False else n.to_bytes(8, 'little') + b + b' ' * (n - len(b))


def build_fake():
    if FAKE.exists():
        shutil.rmtree(FAKE)
    glm = IN / 'models/rameshln/ntl-glm53-int4-store/pytorch'; hdr = {}
    for f in R76.glob('hdr_p*_*.safetensors.json'):
        hdr[f.name.split('_', 2)[2][:-5]] = json.loads(f.read_text())
    n_hdr = 0
    for i in range(1, 7):
        d = glm / f'int4-g64-p{i}/1'
        for _, r in pd.read_csv(R76 / f'files_p{i}.csv').iterrows():
            name, size = r['name'], int(r['size'])
            if name == 'tokenizer.json':
                b = (SID / 'glm53__tokenizer.json').read_bytes(); assert len(b) == size; d.mkdir(parents=True, exist_ok=True); (d / name).write_bytes(b)
            elif name == 'config.json':
                b = (SID / 'glm53__config.json').read_bytes(); assert len(b) == size; (d / name).write_bytes(b)
            elif name in hdr:
                sparse(d / name, size, st_header(hdr[name], size)); n_hdr += 1
            else:
                sparse(d / name, size)
    km = IN / 'models/andy2709/kimi-k3-int3-t4/pytorch'; n_k = 0
    for i in range(8):
        src = KM / f'int3-t4-p{i}'; d = km / f'int3-t4-p{i}/{2 if i == 7 else 1}'; d.mkdir(parents=True)
        man = json.loads((src / 'manifest.json').read_text()); shutil.copyfile(src / 'manifest.json', d / 'manifest.json')
        for name in ('config.json', 'tiktoken.model'):
            if (src / name).is_file():
                shutil.copyfile(src / name, d / name)
        for h in (src / 'headers').glob('*.safetensors.json'):
            name = h.name[:-5]; sparse(d / name, man[name]['bytes'], st_header(json.loads(h.read_text()), man[name]['bytes'])); n_k += 1
    code = IN / 'datasets/siddhantrajhans/name-that-llm-pipeline-code'; code.mkdir(parents=True)
    for f in ('pb_train_int4_d9.parquet', 'glm_prefix_ids.txt', 'kimi_prefix.txt', 'kint3_fusion_d9i_top3_kp69.json'):
        os.symlink(SID / f, code / f)
    w = IN / 'datasets/siddhantrajhans/name-that-llm-pipeline-weights'; w.mkdir(parents=True); os.symlink(SIDW / 'kprobe_d9_69_c01.npz', w / 'kprobe_d9_69_c01.npz')
    used = sum(p.stat().st_blocks * 512 for p in FAKE.rglob('*') if p.is_file() and not p.is_symlink())
    print(f'fake input: GLM files {sum(1 for _ in glm.rglob("*") if _.is_file())} ({n_hdr} with real headers), Kimi shards {n_k} (all real headers), '
          f'disk used {used / 2**20:.1f} MB', flush=True)


# ------------------------------------------------------------------ 1 imports
def step_imports():
    import importlib
    mods = ['segio', 'features', 'v1_token_features', 'run_pipeline', 'glm_reader', 'stream_author', 'paired_reader', 'v1_stage', 'kimi_plan',
            'kimi_reader', 'kimi_worker', 'kimi_apply']
    bad = []
    for m in mods:
        try: importlib.import_module(m)
        except Exception as e: bad.append((m, repr(e)[:120]))
    import torch, tokenizers, sklearn, lightgbm, safetensors
    check(f'1 imports: {len(mods)} modules (torch {torch.__version__}, tokenizers {tokenizers.__version__}, lightgbm {lightgbm.__version__}; '
          f'tiktoken absent here -> kimi_reader.Tok pure-Python fallback, Kaggle image has it per v21-H35 P0)', not bad, bad)
    for m in mods:
        check(f'1 module file is mods/{m}.py', Path(sys.modules[m].__file__).resolve() == (MODS / f'{m}.py').resolve())


# ------------------------------------------------------------------ 2 locate + hashes
def step_locate():
    import paired_reader as PR, kimi_plan as KP
    data, roots, tok = PR.assets(IN)
    check('2 paired_reader.assets: 6 INT4 roots, 78 layers + top, tokenizer sha, siddhant code sha', len(roots) == 6 and tok.name == 'tokenizer.json', str(data))
    kr, kd, kw = KP.verify_inputs(IN)
    check('2 kimi_plan.verify_inputs: 8 manifests sha, 94 shard sizes, config + tiktoken sha, 3 artifacts sha', len(kr) == 8)
    spec = KP.contrast_spec(kd)
    pub = json.loads((SID / 'kint3_fusion_d9i_top3_kp69.json').read_text())
    check('2 contrast_spec: our json sha pinned, same features/labels/tail/target/topk as public',
          all(spec[k] == pub[k] for k in ('features', 'labels', 'tail_from', 'target', 'topk')) and np.array(spec['W']).shape == (4, 18), spec['n_fit'])
    # negative: one Kimi shard short -> verify_inputs raises
    p = next((IN / 'models/andy2709/kimi-k3-int3-t4/pytorch/int3-t4-p3/1').glob('*.safetensors')); s = p.stat().st_size
    os.truncate(p, s - 1)
    try: KP.verify_inputs(IN); neg = False
    except ValueError: neg = True
    os.truncate(p, s)
    check('2 negative: a Kimi shard one byte short is refused', neg)
    return data, roots, tok, kr, kd, kw


# ------------------------------------------------------------------ 3 keys
def step_keys(roots, kr):
    import glm_reader as G, kimi_reader as K
    cfg = G.GCfg(json.loads((roots[0] / 'config.json').read_text()))
    sub = SC / 'h56glmhdr'; shutil.rmtree(sub, ignore_errors=True); sub.mkdir()
    real = [p for r in roots for p in r.glob('*.safetensors') if p.stat().st_blocks > 0]
    for p in real:
        os.symlink(p, sub / p.name)
    st = G.Store([str(sub)])
    lay = sorted(int(p.stem[6:]) for p in real if p.stem.startswith('layer_'))
    miss = []
    for i in lay:
        names = set(st.loc)
        for _, keys in G.layer_plan(st, cfg, i, 32):
            for k in keys:
                kk = k[0] if isinstance(k, tuple) else k
                if kk not in names: miss.append(kk)
    lits = sorted(set(re.findall(r'pre \+ "([A-Za-z0-9_.]+)"', (MODS / 'glm_reader.py').read_text())))
    used_miss = [(i, s) for i in lay for s in lits if not any(n.startswith(G.lp(i) + s) for n in st.loc)
                 and not (s.startswith('mlp.') and (('experts' in s or 'gate' in s or 'shared' in s) != cfg.is_moe(i)))]
    top = [k for k in st.loc if not k.startswith(G.lp(0)[:-2])]
    check(f'3 GLM INT4 keys: layer_plan of real-header layers {lay} finds every tensor ({sum(len(v) for v in [st.loc])} tensors); top {len(top)} tensors',
          not miss and lay == [0, 3, 77] and len(top) >= 3, miss[:5])
    print(f'  GLM forward literals ({len(lits)}): missing on real-header layers -> {used_miss[:8]}', flush=True)
    st.close() if hasattr(st, 'close') else None
    shutil.rmtree(sub)
    kcfg = K.Cfg(json.loads((kr[0] / 'config.json').read_text())['text_config'])
    ks = K.Store([str(r) for r in kr], many=True)
    kmiss = []
    for i in range(kcfg.L):
        for _, keys in K.layer_plan(ks, kcfg, i, 16):
            for k, _ in keys:
                if k not in ks.loc: kmiss.append(k)
    check(f'3 Kimi keys: all {kcfg.L} layers, layer_plan finds every tensor ({len(ks.loc)} tensors in 94 real headers), cfg (L, H, E) = {(kcfg.L, kcfg.H, kcfg.E)}',
          not kmiss and (kcfg.L, kcfg.H, kcfg.E) == (93, 7168, 896), kmiss[:5])
    ks.close() if hasattr(ks, 'close') else None


# ------------------------------------------------------------------ 4 V1 streamed path
def fake_test(n=4000):
    tr = pd.read_csv(DATA / 'train.csv', dtype={'id': str})
    rs = np.random.RandomState(0); extra = tr.sample(n - len(tr), random_state=1, replace=True).copy()
    extra['id'] = [f'fake{i:05d}' for i in range(len(extra))]
    te = pd.concat([tr, extra])[['id', 'text']].sample(frac=1, random_state=2).reset_index(drop=True)
    p = FAKE / 'test.csv'; te.to_csv(p, index=False)
    labels = sorted(tr.model.unique()); z = rs.normal(0, 1.6, (n, 18))
    g = [labels.index('glm-5.3'), labels.index('glm-5.3-flash')]; z[: n // 3, g[0]] += 2.0
    fl = FAKE / 'final-logits.npz'; np.savez(fl, ids=te.id.to_numpy(dtype=str), labels=np.array(labels), logits=z)
    return te, labels, z, p, fl


CALLS = {}


def stub_stream(inputs, scores, roots, timeout):
    import segio
    seqs = segio.read_tokens(inputs); rs = np.random.RandomState(len(seqs))
    toks = np.concatenate([a[p:] for a, p in seqs]); m = len(toks)
    vals = np.column_stack([-np.abs(rs.normal(1.5, 1, m)), np.abs(rs.normal(2, 1, m)), np.abs(rs.normal(4, 1, m)), (rs.rand(m) < .5).astype(float)])
    off = np.concatenate([[0], np.cumsum([len(a) - p for a, p in seqs])])
    np.savez(scores, scores=vals.astype(np.float32), offsets=off, tokens=toks)
    CALLS['int4'] = dict(rows=len(seqs), tokens=int(m), timeout=round(timeout))
    if CALLS.get('raise_int4'):
        raise RuntimeError('stub: INT4 reader failed')


def stub_flash(a, work, inputs, frame, timeout):
    import segio
    seqs = segio.read_tokens(inputs); rs = np.random.RandomState(7)
    toks = np.concatenate([x[p:] for x, p in seqs]); m = len(toks)
    vals = np.column_stack([-np.abs(rs.normal(1.6, 1, m)), np.abs(rs.normal(2, 1, m)), np.abs(rs.normal(4, 1, m)), rs.randint(0, 20, m).astype(float)])
    off = np.concatenate([[0], np.cumsum([len(x) - p for x, p in seqs])])
    np.savez(work / 'flash_scores.npz', scores=vals.astype(np.float32), offsets=off, tokens=toks, ids=frame.id.to_numpy(dtype=str))
    CALLS['flash'] = dict(rows=len(seqs), timeout=round(timeout))


def run_v1(tag, te_csv, fl, seconds, env_kimi='1', fail_int4=False):
    import v1_stage as V, paired_reader as PR
    PR.stream_command, PR.flash_command = stub_stream, stub_flash
    out = FAKE / f'v1_{tag}'; shutil.rmtree(out, ignore_errors=True); out.mkdir()
    work = FAKE / 'temp/v1-work'; shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)
    os.environ['NTL_KIMI'] = env_kimi; os.environ['NTL_KIMI_RES'] = '1860'
    PR.paired_read.__defaults__ = (IN, None)        # root, base_logits (v1_stage passes base_logits, not root)
    import kimi_plan as KP
    KP.verify_inputs.__defaults__ = (IN,)
    argv = ['v1_stage.py', '--test-csv', str(te_csv), '--final-logits', str(fl), '--post-logits', str(out / 'prefix-votes.npz'),
            '--pb115-dir', str(PB115), '--train-csv', str(DATA / 'train.csv'), '--hybrid-alpha', '0.50', '--max-cover', '0.40',
            '--out', str(out / 'submission.parquet'), '--report', str(out / 'report.json'), '--bin', '/nonexistent/ntl-segrun',
            '--pipeline', str(MODS / 'run_pipeline.py'), '--flash-segs', '/nonexistent/*.gguf', '--glm53-segs', '/nonexistent/*.gguf',
            '--model', str(ROOT / 'analysis_v21/H41_kirilltym/nbfiles/ll_model.json'), '--work', str(work), '--outdir', str(out),
            '--deadline-mono', repr(time.monotonic() + seconds), '--seq-batch', '8', '--ubatch-div', '1', '--priority-order', '--shrink',
            '--fixed-s-flash', '638.4', '--row-s-flash', '0.01172', '--fixed-s-glm53', '1325.7', '--row-s-glm53', '0.019489', '--streamed']
    CALLS.clear(); CALLS['raise_int4'] = fail_int4
    old = sys.argv; sys.argv = argv
    real_call = V.subprocess.call; V.subprocess.call = lambda *a, **k: 3     # IQ3 pipeline (A's path) -> 'time budget exceeded' exit code
    t = time.time()
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            V.main()
    finally:
        sys.argv = old; V.subprocess.call = real_call
    rep = json.loads((out / 'report.json').read_text())
    lines = [l for l in buf.getvalue().splitlines() if l.startswith(('V1', 'Using', 'Kimi', 'No Kimi'))]
    print(f'  [{tag}] {time.time() - t:.0f}s | ' + ' || '.join(l[:230] for l in lines[-6:]), flush=True)
    return rep, out, work


def step_v1(te, labels, z, te_csv, fl):
    import paired_reader as PR, kimi_plan as KP
    v1s = (8.8 - 6.533) * 3600 + 180          # deadline-mono: V1 starts at the B nominal S10 end
    rep, out, work = run_v1('a_share', te_csv, fl, v1s)
    ref = work / 'kimi_reference.npz'
    check('4a V1 streamed, R43 guard passes (B nominal 6.533h): Kimi reserve 1,860 s, references saved, PB-115 fit, OUT + prefix-votes',
          rep['status'] == 'applied' and rep.get('kimi_reserve_s') == 1860.0 and ref.is_file() and rep['member_mode'] == 'int4_512_flash_iq3_pb115'
          and (out / 'submission.parquet').is_file() and (out / 'prefix-votes.npz').is_file(),
          dict(status=rep['status'], reserve=rep.get('kimi_reserve_s'), requested=rep.get('requested'), extra=rep.get('extra_references'),
               cover=round(rep.get('actual_coverage', 0), 4), int4=CALLS.get('int4'), flash=CALLS.get('flash')))
    cov_a = rep.get('actual_coverage', 0)
    with np.load(ref) as r:
        nref = len(r['rows'])
    sub = pd.read_parquet(out / 'submission.parquet')
    check('4a OUT ids = test order, labels valid; V1 cover >= 0.20', sub.id.tolist() == te.id.tolist() and sub.model.isin(labels).all() and cov_a >= 0.20,
          dict(cover=round(cov_a, 4), kimi_reference_rows=nref, changed_vs_S10=int((sub.model.values != np.array(labels)[z.argmax(1)]).sum())))
    keep = dict(rep=rep, out=out, work=work)
    # (a2) share on, but fewer than 24 Kimi references -> reserve released, queue recomputed without it
    real = KP.extra_references; KP.extra_references = lambda *a, **k: ([], [])
    try:
        rep2, _, w2 = run_v1('a2_release', te_csv, fl, v1s)
    finally:
        KP.extra_references = real
    check('4a2 share on but no Kimi references: reserve released (0), V1 queue grows back, no reference file',
          rep2['status'] == 'applied' and rep2.get('kimi_reserve_s') == 0.0 and rep2.get('extra_references') == 0 and not (w2 / 'kimi_reference.npz').exists()
          and rep2.get('requested', 0) > rep.get('requested', 0), dict(requested=rep2.get('requested'), vs=rep.get('requested'), cover=round(rep2.get('actual_coverage', 0), 4)))
    # (b) q38r 0.289 h -> guard refuses -> no reserve, full V1 queue, no references
    rep3, _, w3 = run_v1('b_guard', te_csv, fl, (8.8 - 6.822) * 3600 + 180)
    check('4b R43 guard refuses (A plan, q38r 0.289h): no reserve, no Kimi references, V1 applied on its full queue',
          rep3['status'] == 'applied' and rep3.get('kimi_reserve_s') == 0.0 and not (w3 / 'kimi_reference.npz').exists(),
          dict(cover=round(rep3.get('actual_coverage', 0), 4), requested=rep3.get('requested')))
    # (c) INT4 reader fails -> use_iq3_fallback -> A's IQ3 path (stubbed exit 3 -> fallback_s10, OUT untouched)
    rep4, out4, _ = run_v1('c_int4_fail', te_csv, fl, v1s, fail_int4=True)
    check("4c INT4 failure -> 'use_iq3_fallback' then A's IQ3 path (its own fallback here), no OUT written by the streamed path",
          'stub: INT4 reader failed' in rep4.get('streamed_reason', '') and rep4['status'] == 'fallback_s10' and not (out4 / 'submission.parquet').exists(),
          dict(status=rep4['status'], reason=rep4.get('streamed_reason', '')[:80]))
    # (d) NTL_KIMI=0 -> V27 behaviour without Kimi
    rep5, _, w5 = run_v1('d_kimi_off', te_csv, fl, v1s, env_kimi='0')
    check('4d NTL_KIMI=0: no reserve, no references, V1 applied', rep5['status'] == 'applied' and rep5.get('kimi_reserve_s') == 0.0
          and not (w5 / 'kimi_reference.npz').exists(), dict(cover=round(rep5.get('actual_coverage', 0), 4)))
    # restore (a) work dir for the Kimi stage
    rep, out, work = run_v1('a_share_again', te_csv, fl, v1s)
    return dict(rep=rep, out=out, work=work)


# ------------------------------------------------------------------ 5 Kimi stage
def fake_runner_factory(mode):
    def runner(roots, reader, cfg, prefix, seqs, splits, final):
        import torch
        if mode == 'fail':
            raise RuntimeError('stub: Kimi reader failed')
        rs = np.random.RandomState(3); P = np.load(SIDW / 'kprobe_d9_69_c01.npz')
        out = []
        for _, block in splits:
            pooled = [torch.tensor((P['mu'] + P['sd'] * rs.normal(0, 1, cfg.H)).astype(np.float16)) for _ in block]
            logp = [np.minimum(-np.abs(rs.normal(1.9, 1.0, len(seqs[j]) - 1)), 0.0) for j in block] if final else []
            out.append(dict(pooled={69: pooled}, logp=logp))
        CALLS['kimi_runner'] = dict(rows=sum(len(b) for _, b in splits), positions=int(sum(len(s) for s in seqs)), final=final)
        return out
    return runner


def step_kimi(te, labels, z, te_csv, v1):
    import kimi_apply as KA, kimi_worker as KW, kimi_plan as KP
    out_src = v1['out'] / 'submission.parquet'
    with np.load(v1['out'] / 'prefix-votes.npz') as pv:
        post = pv['logits'][:, [pv['labels'].astype(str).tolist().index(c) for c in labels]]
    refined = z + np.random.RandomState(5).normal(0, .05, z.shape)
    scratch = FAKE / 'temp'; ids = te.id.tolist()

    def validate(path):
        f = pd.read_parquet(path); assert f.columns.tolist() == ['id', 'model'] and f.id.tolist() == ids and f.model.isin(labels).all(); return f

    def fake_run(mode):
        def run(cmd, check=True, timeout=None, env=None):
            a = dict(zip(cmd[3::2], cmd[4::2]))
            roots, data, weights = KP.verify_inputs(Path(a['--root']))
            frame = pd.read_csv(a['--test'], dtype={'id': str}); frame['text'] = frame.text.fillna('').astype(str)
            ref = KP.load_reference(Path(a['--reference']), frame)
            with np.load(a['--request'], allow_pickle=False) as p:
                res = KW.compute(frame, p['ids'].tolist(), p['labels'].tolist(), p['scores'], p['current'], p['locked'], ref, roots, data, weights,
                                 float(a['--deadline']) - time.monotonic(), ['cuda:0', 'cuda:1'], runner=fake_runner_factory(mode))
            np.savez(a['--output'], **res)
            CALLS['kimi_worker'] = dict(rows=len(res['rows']), contrast=int(res['contrast'].sum()), shift_nonzero=int((res['shift'] != 0).any(1).sum()))
        return run

    def go(tag, started_h_ago, mode='ok', probe_w=None):
        o = FAKE / f'kimi_{tag}.parquet'; shutil.copyfile(out_src, o); before = o.read_bytes()
        KA.subprocess.run = fake_run(mode); CALLS.pop('kimi_worker', None); CALLS.pop('kimi_runner', None)
        old_pw = KP.PROBE_WEIGHT
        if probe_w is not None: KP.PROBE_WEIGHT = probe_w
        t = time.time()
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rep = KA.run(te_csv, o, labels, z, refined, post, time.time() - started_h_ago * 3600, validate, root=IN, scratch=scratch)
        finally:
            KP.PROBE_WEIGHT = old_pw; KA.subprocess.run = subprocess.run
        after = pd.read_parquet(o); changed = np.flatnonzero(after.model.values != pd.read_parquet(out_src).model.values)
        print(f'  [{tag}] {time.time() - t:.0f}s | report {rep} | worker {CALLS.get("kimi_worker")} | runner {CALLS.get("kimi_runner")} | '
              + ' || '.join(l[:160] for l in buf.getvalue().splitlines() if l.startswith('Kimi ') and 'rows' in l), flush=True)
        return rep, o.read_bytes() == before, changed

    # (k1) full pass: window 0.8 h left
    rep, same, ch = go('k1_full', 8.0)
    sc, locked = KP.decision_scores(refined, z, labels, post)
    cur = np.array([labels.index(m) for m in pd.read_parquet(out_src).model])
    q, _ = KP.candidates(sc, labels, cur, locked, KP.load_reference(v1['work'] / 'kimi_reference.npz', te))
    check('5 k1 Kimi full pass (0.8 h left >= FULL 2,700 s): applied, changed rows inside the queue, no locked (GLM) row changed, <= 25 % of read rows',
          rep.get('status') == 'applied' and not same and set(ch) <= set(q) and not locked[ch].any() and rep['changed'] <= 0.25 * rep['read'],
          dict(read=rep.get('read'), paired=rep.get('paired'), changed=rep.get('changed'), queue=len(q)))
    rep, same, ch = go('k2_probe', 8.15)
    check('5 k2 probe-only pass (0.65 h left: >= PROBE 2,000 s, < FULL 2,700 s): contrast off, probe vote only',
          CALLS.get('kimi_runner', {}).get('final') is False and rep.get('status') == 'applied' and rep.get('paired') == 0, dict(rep=rep))
    rep, same, ch = go('k3_late', 8.3)
    check('5 k3 too late (0.5 h left < PROBE 2,000 s): skipped, OUT bytes unchanged', rep.get('status') == 'skipped' and same and 'Insufficient time' in rep.get('reason', ''), rep)
    rep, same, ch = go('k4_fail', 8.0, mode='fail')
    check('5 k4 Kimi reader fails: skipped, OUT bytes unchanged', rep.get('status') == 'skipped' and same, rep.get('reason', '')[:100])
    rep, same, ch = go('k5_guard', 8.0, probe_w=1000.0)
    check('5 k5 vote changes too many rows (probe weight forced to 1,000): guard -> skipped, OUT bytes unchanged',
          rep.get('status') == 'skipped' and same and 'Too many changes' in rep.get('reason', ''), rep.get('reason', '')[:100])
    return validate, post, refined


# ------------------------------------------------------------------ 6 notebook cells
def step_notebook(te, labels, z, te_csv, v1, post, refined):
    build = json.loads((HERE / 'build_h56.json').read_text())
    import kimi_apply as KA
    for plan, b in build['builds'].items():
        nb = json.loads((ROOT / b['nb']).read_text())
        wf = {c['source'][0].split()[1].rsplit('/', 1)[1]: ''.join(c['source'][1:]) for c in nb['cells'] if c['source'] and c['source'][0].startswith('%%writefile /kaggle/working/h56/')}
        same = all((MODS / f).read_text() == t for f, t in wf.items()) and len(wf) == 13
        check(f'6 {plan}: the 13 %%writefile bodies equal mods/ byte for byte', same, sorted(wf))
        src = {k: ''.join(c['source']) for k, c in enumerate(nb['cells'])}
        chk = next(s for s in src.values() if s.startswith('# ---- ours v21-H56: GLM-5.3 INT4'))
        kim = next(s for s in src.values() if 'ours v21-H56: one Kimi-K3 INT3 pass' in s)
        for fast in (True, False):
            g = dict(FAST_COMMIT=fast, Path=Path)
            s = chk.replace("'/kaggle/working/h56'", repr(str(MODS))).replace("Path('/kaggle/input')", f'Path({str(IN)!r})')
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(compile(s, 'check_cell', 'exec'), g)
            check(f'6 {plan}: H56 input-check cell on the fake input (FAST_COMMIT={fast}) -> PASS', g['H56_INPUTS'] == 'PASS', buf.getvalue().strip()[:200])
        g = dict(FAST_COMMIT=True, Path=Path); s = chk.replace("'/kaggle/working/h56'", repr(str(MODS))).replace("Path('/kaggle/input')", f'Path({str(SC / "empty")!r})')
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(s, 'check_cell', 'exec'), g)
            raised = False
        except Exception:
            raised = True
        check(f'6 {plan}: input-check cell with the weights missing stops a commit (FAST_COMMIT=True raises)', raised)
        o = FAKE / f'cell_{plan}.parquet'; shutil.copyfile(v1['out'] / 'submission.parquet', o)
        vout = FAKE / f'cell_{plan}_v1'; vout.mkdir(exist_ok=True)
        g = dict(FAST_COMMIT=False, H56_USE_KIMI=True, V1_DIR=MODS, V1_TEST_CSV=str(te_csv), OUT=str(o), labels=labels, base_lp=z, refined_lp=refined,
                 _post=post, _report={'status': 'applied'}, NB_T0=time.time() - 8.0 * 3600, V1_OUT=vout, sys=sys, pd=pd, json=json, Path=Path, np=np)
        s = kim.replace("Path('/kaggle/input')", f'Path({str(IN)!r})').replace("Path('/kaggle/temp')", f'Path({str(FAKE / "temp")!r})')

        def run_ok(cmd, check=True, timeout=None, env=None):
            import kimi_worker as KW, kimi_plan as KP
            a = dict(zip(cmd[3::2], cmd[4::2])); roots, data, weights = KP.verify_inputs(Path(a['--root']))
            frame = pd.read_csv(a['--test'], dtype={'id': str}); frame['text'] = frame.text.fillna('').astype(str)
            with np.load(a['--request'], allow_pickle=False) as p:
                res = KW.compute(frame, p['ids'].tolist(), p['labels'].tolist(), p['scores'], p['current'], p['locked'],
                                 KP.load_reference(Path(a['--reference']), frame), roots, data, weights, float(a['--deadline']) - time.monotonic(),
                                 ['cuda:0', 'cuda:1'], runner=fake_runner_factory('ok'))
            np.savez(a['--output'], **res)
        KA.subprocess.run = run_ok
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(s, 'kimi_cell', 'exec'), g)
        finally:
            KA.subprocess.run = subprocess.run
        r = g['kimi_report']
        check(f'6 {plan}: Kimi notebook cell (exec with the fake input): applied, report written, changed_vs_before = changed',
              r.get('status') == 'applied' and (vout / 'kimi_report.json').is_file() and r.get('changed_vs_before') == r.get('changed'), r)


def main():
    t0 = time.time()
    build_fake()
    step_imports()
    data, roots, tok, kr, kd, kw = step_locate()
    step_keys(roots, kr)
    te, labels, z, te_csv, fl = fake_test()
    v1 = step_v1(te, labels, z, te_csv, fl)
    validate, post, refined = step_kimi(te, labels, z, te_csv, v1)
    step_notebook(te, labels, z, te_csv, v1, post, refined)
    shutil.rmtree(FAKE)
    print(f'deleted the fake input ({time.time() - t0:.0f}s total)')
    print('== DRYRUN H56', 'PASS' if ok else 'FAIL', '==')


if __name__ == '__main__':
    main()
