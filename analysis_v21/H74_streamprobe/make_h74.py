"""v21-H74 build of the probe kernel (design 5c5e1b2 4장): kernel_probe/ = one private T4x2 notebook that runs probe_h74.py
(the H56 streamed V1 reader on 600 train rows, scoring window) under a 4,500 s wall. Modules = H56 mods/ byte for byte.
    .venv/bin/python -I -W ignore analysis_v21/H74_streamprobe/make_h74.py | tee analysis_v21/H74_streamprobe/logs/make_h74.log
"""
import hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; HERE = ROOT / 'analysis_v21/H74_streamprobe'; MODS = ROOT / 'analysis_v21/H56_kimint4/mods'
SLUG = 'ntl-v21-h74-streamprobe'; KDIR = HERE / 'kernel_probe'
FILES = ['segio.py', 'features.py', 'v1_token_features.py', 'run_pipeline.py', 'glm_reader.py', 'stream_author.py', 'paired_reader.py', 'v1_stage.py']
KAGGLE_META = {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": False, "language": "python", "sourceType": "notebook", "isGpuEnabled": True}
SEGRUN_SHA = 'a9e071e1529b46f2c79b11a1c0466a83e897bfd01bd0d3fc28f3a859626f25b0'
WALL = 4500
ok = True


def check(name, cond, info=''):
    global ok; ok &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name + (f'  [{info}]' if info else ''), flush=True)


def sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()


def code(src):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': src.splitlines(keepends=True)}


INTRO = f"""# v21-H74 probe P: GLM-5.3 INT4 streamed V1 on 600 train rows

Private diagnostic, never submitted. Runs `paired_reader.paired_read` (kirilltym V27, Apache-2.0, with our v21-H56 marks) exactly as
`v1_stage --streamed` would in a scoring run, on 600 train rows put in the test's place and with the scoring V1 window
(7,981 s left at the start). Records the time of the INT4 pass and of Flash, the two score files and the 115 paired features,
which are compared on our server with the public training table `pb_train_int4_d9` (siddhantrajhans). Wall {WALL} s.
"""

SETUP = f"""# ---- v21-H74 setup: inputs found the same way as A's V1 setup cell (binary sha + CUDA 13 lib, 6 Flash segments), PB-115 spec
import glob, hashlib, json, os, shutil, signal, subprocess, sys, threading, time
from pathlib import Path
K = Path(os.environ.get('H74_KAGGLE', '/kaggle'))      # the CPU dry-run points this at a fake tree
IN = K / 'input'; H74 = K / 'working/h74'; OUTD = K / 'working/probe'; TEMP = K / 'temp'
for _d in (H74, OUTD, TEMP):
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
BIN = TEMP / 'h74-bin'; BIN.mkdir(exist_ok=True)
shutil.copy(_ok[0], BIN / 'ntl-segrun'); os.chmod(BIN / 'ntl-segrun', 0o755)
LIB = Path(_ok[0]).with_name('lib')
_seen = {{}}
for _p in sorted(glob.glob(str(IN / '**/flash_iq3xxs-seg*-of-06-*.gguf'), recursive=True)):
    _seen.setdefault(os.path.basename(_p), _p)
assert len(_seen) == 6, sorted(_seen)
FLASH = TEMP / 'h74-segs-flash'; FLASH.mkdir(exist_ok=True)
for _b, _p in _seen.items():
    if not (FLASH / _b).exists():
        (FLASH / _b).symlink_to(_p)
try:
    _g = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
except Exception as _e:
    _g = repr(_e)
_du = shutil.disk_usage(str(TEMP))
print('H74 setup: data', DATA, '| pb115', PB115, '| segrun', _ok[0], '| flash segments', len(_seen), '| gpus', _g.replace(chr(10), ' ; '),
      '| temp free GB', round(_du.free / 1e9, 1), flush=True)
"""

RUN = f"""# ---- v21-H74 run: the driver in its own process group, killed at the wall (design: killed = 2 FAIL (time))
WALL = {WALL}
env = dict(os.environ, LD_LIBRARY_PATH=str(LIB) + ':' + os.environ.get('LD_LIBRARY_PATH', ''), NTL_KIMI='0',
           NTL_ORIGINAL_LIBS=os.environ.get('LD_LIBRARY_PATH', ''))
cmd = [sys.executable, str(H74 / 'probe_h74.py'), '--mods', str(H74), '--rows', str(H74 / 'rows_h74.txt'), '--train-csv', str(DATA / 'train.csv'),
       '--pb115-dir', str(PB115), '--bin', str(BIN), '--flash-segs', str(FLASH / '*.gguf'), '--work', str(TEMP / 'h74-work'),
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
print('H74 KERNEL END', _rep.get('status'), _code, flush=True)
"""


def main():
    srcs = {f: (MODS / f).read_text() for f in FILES}
    build = json.loads((ROOT / 'analysis_v21/H56_kimint4/build_h56.json').read_text())
    check('8 modules = H56 mods/ bytes (sha16 vs build_h56.json)', all(sha(srcs[f].encode())[:16] == build['mods'][f] for f in FILES),
          {f: sha(srcs[f].encode())[:12] for f in FILES})
    drv = (HERE / 'probe_h74.py').read_text(); rows = (HERE / 'rows_h74.txt').read_text()
    check('rows_h74.txt sha = design (51a9bec6...)', sha(rows).startswith('51a9bec6'), sha(rows)[:16])
    cells = [{'cell_type': 'markdown', 'metadata': {}, 'source': INTRO.splitlines(keepends=True)}, code(SETUP)]
    cells += [code(f'%%writefile /kaggle/working/h74/{f}\n' + srcs[f]) for f in FILES]
    cells += [code('%%writefile /kaggle/working/h74/probe_h74.py\n' + drv), code('%%writefile /kaggle/working/h74/rows_h74.txt\n' + rows), code(RUN)]
    for k, c in enumerate(cells):
        if c['cell_type'] == 'code':
            s = ''.join(c['source']); body = s.split('\n', 1)[1] if s.startswith('%%writefile') else s
            if not s.startswith('%%writefile') or s.split('\n', 1)[0].endswith('.py'):
                compile(body, f'cell{k}', 'exec')
    base = json.loads((ROOT / 'analysis_v21/H56_kimint4/kernel_Av734tpkim/ntl-v21-h56-av734tpkim.ipynb').read_text())
    nb = dict(cells=cells, metadata=dict(base['metadata']), nbformat=base['nbformat'], nbformat_minor=base['nbformat_minor'])
    nb['metadata']['kaggle'] = dict(KAGGLE_META)
    KDIR.mkdir(exist_ok=True)
    text = json.dumps(nb, indent=1, ensure_ascii=False) + '\n'; (KDIR / f'{SLUG}.ipynb').write_text(text)
    meta = {"id": f"blkbeansoymilk/{SLUG}", "title": SLUG, "code_file": f"{SLUG}.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "keywords": [],
            "dataset_sources": ["siddhantrajhans/name-that-llm-pipeline-code", "tbn12321/glm53-flash-iq3xxs-segs-mirror2", "lumibee/ntl-prefixb-full-115"],
            "kernel_sources": ["estopadilla/ntl-glm-prefix-ab"], "competition_sources": ["name-that-llm"],
            "model_sources": [f"rameshln/ntl-glm53-int4-store/PyTorch/int4-g64-p{i}/1" for i in range(1, 7)], "machine_shape": "NvidiaTeslaT4"}
    (KDIR / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    h56 = json.loads((ROOT / 'analysis_v21/H56_kimint4/kernel_Av734tpkim/kernel-metadata.json').read_text())
    srcs_all = meta['dataset_sources'] + meta['kernel_sources'] + meta['model_sources']
    check('every probe input is also an input of the H56 kernel that already mounted (same slugs/versions)',
          all(s in h56['dataset_sources'] + h56['kernel_sources'] + h56['model_sources'] for s in srcs_all))
    check(f'kernel: {len(cells)} cells, metadata.kaggle 5 keys, private, GPU T4x2, internet off, no docker pin, inputs {len(srcs_all) + 1}',
          nb['metadata']['kaggle'] == KAGGLE_META and meta['is_private'] and 'docker_image' not in meta)
    req = dict(title='v21-H74 탐침 P (T4x2, GPU ≤ 1.3h, 제출 없음): H56 streamed V1(INT4 + Flash IQ3 같은 토큰)을 train 600행 · 채점 V1 창 7,981 s로. 벽시계 4,500 s',
               requester_name='T1 v21-H74', requester_dispatch='ctx_2f12e83b36f7', kind='kaggle_kernel', job_id='v21_h74_probe',
               kernel_dir='analysis_v21/H74_streamprobe/kernel_probe', download_dir='out/v21/H74/kernel_out_probe',
               outputs=['out/v21/H74/kernel_out_probe/probe/report.json'], done_marker='H74 KERNEL END', timeout_h=1.6)
    (HERE / 'req').mkdir(exist_ok=True); (HERE / 'req/probe.json').write_text(json.dumps(req, ensure_ascii=False, indent=2) + '\n')
    sys.path.insert(0, str(ROOT / 'tools/exp_queue')); import expq
    errs = expq.validate(req, expq.Config(repo_root=str(ROOT)))[0]
    check('expq.validate req/probe.json: 0 errors', not errs, errs)
    json.dump(dict(design='5c5e1b2', nb=f'kernel_probe/{SLUG}.ipynb', nb_sha=sha(text.encode()), mods={f: sha(srcs[f].encode())[:16] for f in FILES},
                   driver=sha(drv.encode())[:16], rows=sha(rows)[:16], wall=WALL), open(HERE / 'build_h74.json', 'w'), indent=1)
    print('== MAKE H74', 'PASS' if ok else 'FAIL', '==')


if __name__ == '__main__':
    main()
