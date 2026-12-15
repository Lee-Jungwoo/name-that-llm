"""v23-H2 build (design 2cbc34e 1 · 3 · 5장): no network, no push.
  kernel_H2/  S1 LB candidate = koz51 ipynb (v22-H9 kernel_H9, sha efc9e983) with three constant lines changed:
              cell 46 --max-cover "0.40" -> "0.50", paired_reader.py TOKEN_LIMIT 184_000 -> 280_000,
              stream_author.py score(group_limit=100_000) -> 145_000. Metadata = koz51's (inputs 35, metadata.kaggle 5 keys).
  kernel_P0/  private probe: the S1 kernel's V1 module cells (bytes) + probe_h2.py + rows_h2.txt, inputs = a subset of koz51's.
  req/        p0.json · commit.json · submit.json (expq.validate).
    .venv/bin/python -I -W ignore analysis_v23/H2_e1glm/make_h2.py | tee analysis_v23/H2_e1glm/logs/make_h2.log
"""
import ast, difflib, hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; HERE = ROOT / 'analysis_v23/H2_e1glm'
KOZ = ROOT / 'analysis_v22/H9_areebbb/kernel_H9'; KOZ_NB = KOZ / 'ntl-v22-h9-koz51.ipynb'
KOZ_SHA = 'efc9e983adc2'
SLUG, SLUG_P0 = 'ntl-v23-h2-cover50', 'ntl-v23-h2-p0cover'
S1_DISPATCH = 'ctx_e33261833b1a'   # S1 pushes after the 12-16 15:00 reset (this T1 ends at worker_done)
WALL = 4500
EDITS = [  # (cell header or None, old, new) -- each old must occur exactly once in its cell
    ('%%writefile paired_reader.py', 'TOKEN_LIMIT = 184_000\n', 'TOKEN_LIMIT = 280_000\n'),
    ('%%writefile stream_author.py', 'def score(store, cfg, inputs, devices, dtype, group_limit=100_000, log=print):',
     'def score(store, cfg, inputs, devices, dtype, group_limit=145_000, log=print):'),
    ('_cmd = [', '            "--max-cover",\n            "0.40",\n', '            "--max-cover",\n            "0.50",\n'),
]
MODS = ['segio.py', 'features.py', 'v1_token_features.py', 'run_pipeline.py', 'glm_reader.py', 'stream_author.py', 'paired_reader.py', 'v1_stage.py']
SEGRUN_SHA = 'a9e071e1529b46f2c79b11a1c0466a83e897bfd01bd0d3fc28f3a859626f25b0'
ok = True


def check(name, cond, info=''):
    global ok; ok &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name + (f'  [{info}]' if info else ''), flush=True)


sha = lambda b: hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()
src = lambda c: ''.join(c['source'])
code_cells = lambda nb: [src(c) for c in nb['cells'] if c['cell_type'] == 'code']


def code(s):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': s.splitlines(keepends=True)}


def build_s1():
    raw = KOZ_NB.read_bytes(); check('koz51 ipynb sha = v22-H9 build (efc9e983adc2)', sha(raw).startswith(KOZ_SHA), sha(raw)[:12])
    nb = json.loads(raw)
    for head, old, new in EDITS:
        hits = [c for c in nb['cells'] if c['cell_type'] == 'code' and (src(c).startswith(head) if head.startswith('%%') else head in src(c))
                and old in src(c)]
        check(f'edit target unique: {old.strip()[:40]!r}', len(hits) == 1 and src(hits[0]).count(old) == 1, len(hits))
        s = src(hits[0]).replace(old, new); hits[0]['source'] = s.splitlines(keepends=True)
    text = json.dumps(nb, ensure_ascii=False, indent=1) + '\n'
    d = HERE / 'kernel_H2'; d.mkdir(exist_ok=True); (d / f'{SLUG}.ipynb').write_text(text, encoding='utf-8')
    meta = json.loads((KOZ / 'kernel-metadata.json').read_text())
    meta.update(id=f'blkbeansoymilk/{SLUG}', title=SLUG, code_file=f'{SLUG}.ipynb', is_private=True)
    (d / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False) + '\n')
    # ---- R80 CPU checks ----
    base = json.loads(raw); built = json.loads(text)
    check('cell count/types == koz51', [c['cell_type'] for c in built['cells']] == [c['cell_type'] for c in base['cells']], len(built['cells']))
    a, b = '\n'.join(code_cells(base)).split('\n'), '\n'.join(code_cells(built)).split('\n')
    dl = [l for l in difflib.unified_diff(a, b, lineterm='', n=0) if l[:1] in '+-' and not l.startswith(('+++', '---'))]
    want = ['-TOKEN_LIMIT = 184_000', '-def score(store, cfg, inputs, devices, dtype, group_limit=100_000, log=print):', '-            "0.40",',
            '+TOKEN_LIMIT = 280_000', '+def score(store, cfg, inputs, devices, dtype, group_limit=145_000, log=print):', '+            "0.50",']
    check('code diff vs koz51 = exactly the 3 constant lines (-3 +3)', sorted(dl) == sorted(want), dl)
    md = [src(c) for c in built['cells'] if c['cell_type'] == 'markdown'] == [src(c) for c in base['cells'] if c['cell_type'] == 'markdown']
    check('markdown cells byte-equal', md)
    check('metadata.kaggle == koz51 (5 keys)', built['metadata']['kaggle'] == base['metadata']['kaggle'], json.dumps(built['metadata']['kaggle']))
    km = json.loads((KOZ / 'kernel-metadata.json').read_text())
    check('inputs == koz51 (datasets/models/kernels/comp, 35)', all(sorted(meta[k]) == sorted(km[k]) for k in
          ('dataset_sources', 'model_sources', 'kernel_sources', 'competition_sources')) and 'docker_image' not in meta,
          sum(len(meta[k]) for k in ('dataset_sources', 'model_sources', 'kernel_sources')) + 1)
    n = 0
    for c in built['cells']:
        if c['cell_type'] != 'code':
            continue
        s = src(c)
        if s.startswith('%%writefile'):
            if s.split('\n', 1)[0].endswith('.py'):
                ast.parse(s.split('\n', 1)[1]); n += 1
            continue
        ast.parse('\n'.join(l for l in s.split('\n') if not l.lstrip().startswith(('!', '%')))); n += 1
    check('python cells parse', True, n)
    mods = {}
    for c in built['cells']:
        s = src(c)
        if c['cell_type'] == 'code' and s.startswith('%%writefile '):
            name = s.split('\n', 1)[0].split()[1]
            if name in MODS:
                mods[name] = s.split('\n', 1)[1]
    check('8 V1 modules found in the S1 kernel', sorted(mods) == sorted(MODS), sorted(mods))
    # the constants as the modules will see them
    ns = {}; exec(compile(mods['paired_reader.py'].split('def assets')[0].replace('from features import one', '').replace(
        'from v1_token_features import _paired_token_features, _single_extra', '').replace('import segio', ''), 'pr', 'exec'), ns)
    check('paired_reader TOKEN_LIMIT = 280,000 (GPT_RESERVE 960, STREAM_PLAN 1450 unchanged)',
          ns['TOKEN_LIMIT'] == 280_000 and ns['GPT_RESERVE'] == 960 and ns['STREAM_PLAN'] == 1450)
    tree = ast.parse(mods['stream_author.py']); f = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == 'score'][0]
    check('stream_author.score group_limit default = 145,000', ast.literal_eval(f.args.defaults[-2]) == 145_000)
    nsb = {}; exec(compile(ast.Module(body=[x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == 'balanced_splits'] , type_ignores=[]),
                           'sa', 'exec'), {'np': __import__('numpy')}, nsb)
    return text, meta, mods, nsb['balanced_splits']


INTRO = f"""# v23-H2 P0: V1 GLM cover 50 % rehearsal (private, never submitted)

Runs `paired_reader.paired_read` from the S1 kernel `{SLUG}` (koz51 + TOKEN_LIMIT 280,000 · group_limit 145,000 · max-cover 0.50)
on 1,980 train rows in the test's place = the 50 % scoring queue (274,041 INT4 positions, B0 GLM-mass order, one INT4 pass).
Rehearsal switch: Flash IQ3 reads the first 600 rows of the same locked queue (kept prefix); its 50 % time is extrapolated. Wall {WALL} s.
"""

SETUP = f"""# ---- v23-H2 setup: inputs found the way koz51's V1 setup cell does (binary sha + CUDA 13 lib, 6 Flash segments), PB-115 spec
import glob, hashlib, json, os, shutil, signal, subprocess, sys, threading, time
from pathlib import Path
K = Path(os.environ.get('H2_KAGGLE', '/kaggle'))      # the CPU dry-run points this at a fake tree
IN = K / 'input'; H2 = K / 'working/h2'; OUTD = K / 'working/probe'; TEMP = K / 'temp'
for _d in (H2, OUTD, TEMP):
    _d.mkdir(parents=True, exist_ok=True)
DATA = next(p for p in (IN / 'competitions/name-that-llm', IN / 'name-that-llm') if (p / 'train.csv').is_file())
PB115 = Path(sorted(glob.glob(str(IN / '**/paired_token_features.parquet'), recursive=True))[0]).parent
assert (PB115 / 'spec.json').is_file(), PB115

def _sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

SEGRUN_SHA = '{SEGRUN_SHA}'
_cands = sorted(glob.glob(str(IN / '**/ntl-bin/ntl-segrun'), recursive=True))
_ok = [p for p in _cands if _sha(p) == SEGRUN_SHA and Path(p).with_name('lib').joinpath('libcublasLt.so.13').exists()]
assert _ok, f'no ntl-segrun with the expected sha256 and a lib/ folder among {{_cands}}'
BIN = TEMP / 'h2-bin'; BIN.mkdir(exist_ok=True)
shutil.copy(_ok[0], BIN / 'ntl-segrun'); os.chmod(BIN / 'ntl-segrun', 0o755)
LIB = Path(_ok[0]).with_name('lib')
_seen = {{}}
for _p in sorted(glob.glob(str(IN / '**/flash_iq3xxs-seg*-of-06-*.gguf'), recursive=True)):
    _seen.setdefault(os.path.basename(_p), _p)
assert len(_seen) == 6, sorted(_seen)
FLASH = TEMP / 'h2-segs-flash'; FLASH.mkdir(exist_ok=True)
for _b, _p in _seen.items():
    if not (FLASH / _b).exists():
        (FLASH / _b).symlink_to(_p)
try:
    _g = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
except Exception as _e:
    _g = repr(_e)
_du = shutil.disk_usage(str(TEMP))
print('H2 setup: data', DATA, '| pb115', PB115, '| segrun', _ok[0], '| flash segments', len(_seen), '| gpus', _g.replace(chr(10), ' ; '),
      '| temp free GB', round(_du.free / 1e9, 1), flush=True)
"""

RUN = f"""# ---- v23-H2 run: the driver in its own process group, killed at the wall
WALL = {WALL}
env = dict(os.environ, LD_LIBRARY_PATH=str(LIB) + ':' + os.environ.get('LD_LIBRARY_PATH', ''), NTL_KIMI='0',
           NTL_ORIGINAL_LIBS=os.environ.get('LD_LIBRARY_PATH', ''))
cmd = [sys.executable, str(H2 / 'probe_h2.py'), '--mods', str(H2), '--rows', str(H2 / 'rows_h2.txt'), '--train-csv', str(DATA / 'train.csv'),
       '--pb115-dir', str(PB115), '--bin', str(BIN), '--flash-segs', str(FLASH / '*.gguf'), '--work', str(TEMP / 'h2-work'),
       '--out', str(OUTD), '--root', str(IN)]
_t = time.time(); _log = open(OUTD / 'driver.log', 'w')
_p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)

def _pump():
    for _line in _p.stdout:
        _log.write(_line); _log.flush(); print(_line, end='', flush=True)

_th = threading.Thread(target=_pump, daemon=True); _th.start()
try:
    _code = _p.wait(timeout=WALL)
except subprocess.TimeoutExpired:
    os.killpg(_p.pid, signal.SIGKILL); _p.wait(); _code = 'wall'
_th.join(30); _log.close()
_rp = OUTD / 'report.json'
_rep = json.loads(_rp.read_text()) if _rp.exists() else {{}}
_rep.update(driver_exit=_code, driver_wall_s=round(time.time() - _t, 1), wall_s=WALL)
_rp.write_text(json.dumps(_rep, indent=1, default=str))
print(json.dumps({{k: v for k, v in _rep.items() if k not in ('history', 'traceback')}}, indent=1, default=str), flush=True)
print('H2 KERNEL END', _rep.get('status'), _code, flush=True)
"""


def build_p0(base_meta, mods, splits):
    drv = (HERE / 'probe_h2.py').read_text(); rows = (HERE / 'rows_h2.txt').read_text()
    check('rows_h2.txt sha = select_h2 log (cba7f777...)', sha(rows).startswith('cba7f777'), sha(rows)[:12])
    cells = [{'cell_type': 'markdown', 'metadata': {}, 'source': INTRO.splitlines(keepends=True)}, code(SETUP)]
    cells += [code(f'%%writefile /kaggle/working/h2/{f}\n' + mods[f]) for f in MODS]
    cells += [code('%%writefile /kaggle/working/h2/probe_h2.py\n' + drv), code('%%writefile /kaggle/working/h2/rows_h2.txt\n' + rows), code(RUN)]
    for k, c in enumerate(cells):
        if c['cell_type'] == 'code':
            s = src(c); body = s.split('\n', 1)[1] if s.startswith('%%writefile') else s
            if not s.startswith('%%writefile') or s.split('\n', 1)[0].endswith('.py'):
                compile(body, f'cell{k}', 'exec')
    koz = json.loads(KOZ_NB.read_text())
    nb = dict(cells=cells, metadata=dict(koz['metadata']), nbformat=koz['nbformat'], nbformat_minor=koz['nbformat_minor'])
    d = HERE / 'kernel_P0'; d.mkdir(exist_ok=True)
    text = json.dumps(nb, indent=1, ensure_ascii=False) + '\n'; (d / f'{SLUG_P0}.ipynb').write_text(text)
    pick = lambda xs, *keys: [x for x in xs if any(k in x for k in keys)]
    meta = {"id": f"blkbeansoymilk/{SLUG_P0}", "title": SLUG_P0, "code_file": f"{SLUG_P0}.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "keywords": [],
            "dataset_sources": pick(base_meta['dataset_sources'], 'siddhantrajhans/name-that-llm-pipeline-code', 'jinghengwu/ntl-flash-iq3xxs-segs',
                                    'lumibee/ntl-prefixb-full-115'),
            "kernel_sources": list(base_meta['kernel_sources']), "competition_sources": ["name-that-llm"],
            "model_sources": pick(base_meta['model_sources'], 'rameshln/ntl-glm53-int4-store'), "machine_shape": "NvidiaTeslaT4"}
    (d / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    check('P0 inputs: 3 datasets + ntl-glm-prefix-ab + 6 INT4 parts, every one an input of koz51 (same slug/version)',
          len(meta['dataset_sources']) == 3 and len(meta['model_sources']) == 6 and meta['kernel_sources'] == ['estopadilla/ntl-glm-prefix-ab'],
          meta['dataset_sources'] + meta['model_sources'])
    check('P0 kernel: module cells = S1 kernel module bytes', all(src(cells[2 + i]).split('\n', 1)[1] == mods[f] for i, f in enumerate(MODS)))
    check('P0 metadata.kaggle = koz51 5 keys (T4, internet off, GPU), private, no docker pin',
          nb['metadata']['kaggle'] == koz['metadata']['kaggle'] and meta['is_private'] and 'docker_image' not in meta)
    import pandas as pd
    sd = pd.read_parquet(ROOT / 'out/v21/H35/ext/sidd_code/pb_train_int4_d9.parquet').set_index('id')
    L = (sd.loc[rows.split(), 'glm53:n_tok'].to_numpy() + 1).tolist()
    sp = splits(L, ['cuda:0', 'cuda:1']); loads = [sum(L[j] for j in r) for _, r in sp]
    check('the real balanced_splits on the P0 queue: max device load <= 145,000 (S1) and > 100,000 (S0 limit would refuse)',
          max(loads) <= 145_000 and max(loads) > 100_000, loads)
    return text, meta


def reqs(nb_s1, nb_p0):
    sys.path.insert(0, str(ROOT / 'tools/exp_queue')); import expq
    R = {
        'p0': dict(title=f'v23-H2 P0 (T4x2, GPU ≈ 1.1h, 벽 {WALL} s, 제출 없음): S1 판 V1 모듈 바이트로 GLM 덮개 50 % 큐(train 1,980행 · INT4 274k 위치 한 패스, '
                         f'Flash IQ3는 같은 큐 앞 600행 리허설) — design 3장 문턱. 12-16 15:00 리셋 뒤 S1 push',
                   requester_name='S1 (v23-H2 빌드)', requester_dispatch=S1_DISPATCH, kind='kaggle_kernel', job_id='v23_h2_p0cover',
                   kernel_dir='analysis_v23/H2_e1glm/kernel_P0', download_dir='out/v23/H2/kernel_out_p0',
                   outputs=['out/v23/H2/kernel_out_p0/probe/report.json'], done_marker='H2 KERNEL END', timeout_h=1.6),
        'commit': dict(title='v23-H2 S1 판 커밋(koz51 + V1 덮개 상수 3줄: max-cover 0.50 · TOKEN_LIMIT 280k · group_limit 145k). FAST_COMMIT 짧은 경로, hard 0.5h, T4×2. '
                             'P0 PASS ∧ design 2장 커밋 규칙(S10 5.66h에서 Kimi full ∧ +30 %) 뒤에만',
                       requester_name='S1 (v23-H2 빌드)', requester_dispatch=S1_DISPATCH, kind='kaggle_kernel', job_id='v23_h2_cover50',
                       kernel_dir='analysis_v23/H2_e1glm/kernel_H2', download_dir='out/v23/H2/kernel_out_s1',
                       outputs=['out/v23/H2/kernel_out_s1/submission.parquet'],
                       done_marker='Public example only. Three placeholders check the file format.', fail_marker='Traceback (most recent call last)',
                       timeout_h=0.5),
        'submit': dict(title='v23-H2 S1 판 제출(E1 첫 단계 GLM 덮개 50 %, LB 문턱 ≤ 0.741 닫음 · 0.742 두 번 읽기 · ≥ 0.743 둘째 단계)',
                       requester_name='S1 (v23-H2 빌드)', requester_dispatch=S1_DISPATCH, kind='kaggle_submit', job_id='v23_h2_cover50_submit',
                       s1_decision=True, competition='name-that-llm', kernel=f'blkbeansoymilk/{SLUG}', kernel_version=1, file='submission.parquet',
                       message='E1 stage 1: koz51 (kozykappa V51 byte copy) + V1 GLM cover constants (max-cover 0.50, INT4 token limit 280k)'),
    }
    (HERE / 'req').mkdir(exist_ok=True)
    for k, r in R.items():
        (HERE / f'req/{k}.json').write_text(json.dumps(r, ensure_ascii=False, indent=2) + '\n')
        errs = expq.validate(r, expq.Config(repo_root=str(ROOT)))[0]
        check(f'expq.validate req/{k}.json: 0 errors', not errs, errs)
    json.dump(dict(design='2cbc34e', s1_nb=f'kernel_H2/{SLUG}.ipynb', s1_sha=sha(nb_s1), p0_nb=f'kernel_P0/{SLUG_P0}.ipynb', p0_sha=sha(nb_p0),
                   driver=sha((HERE / 'probe_h2.py').read_text())[:16], rows=sha((HERE / 'rows_h2.txt').read_text())[:16], wall=WALL),
              open(HERE / 'build_h2.json', 'w'), indent=1)


def main():
    nb_s1, meta, mods, splits = build_s1()
    nb_p0, _ = build_p0(meta, mods, splits)
    reqs(nb_s1, nb_p0)
    print('S1 ipynb sha256', sha(nb_s1)[:16], '| P0 ipynb sha256', sha(nb_p0)[:16])
    print('== MAKE H2', 'PASS' if ok else 'FAIL', '==')


if __name__ == '__main__':
    main()
