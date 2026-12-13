"""v21-H76 P75 probe build (design 783faa2 1장): kernel_p75/ntl-v21-h76-q38rp75.ipynb + kernel-metadata.json + req/p75.json.

P75a: A's cell 9 wheel line byte for byte, then the scoring cell's reader command (q38r_reader.py --rows ... --deadline-epoch ... --eos 248046)
on 1,014 train rows (sample(32, random_state=1) + 982). P75b (only if a fails gate 1): same command with bitsandbytes for the reader env only
(q38b_common.BNB_SNIPPET, the bytes Av734q38b will carry). Gates 1-5 (H75 3.2) on the arm that ran last.

    .venv/bin/python -I analysis_v21/H76_q38b/make_p75.py | tee analysis_v21/H76_q38b/logs/make_p75.log
"""
import hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; HERE = ROOT / 'analysis_v21/H76_q38b'
sys.path.insert(0, str(HERE)); from q38b_common import BNB_SNIPPET  # noqa: E402
SLUG = 'ntl-v21-h76-q38rp75'
A_NB = ROOT / 'analysis_v21/H37_q38r/kernel_Av734q38/ntl-v21-h37-av734q38.ipynb'
A_SHA = 'd0724c3e7d34e58f78d0ed6ba7b81100a01bc26e2e9cd5e5510b825fd32fa6e3'
CELL9_WHEEL = """    wheels = glob.glob('/kaggle/input/**/bitsandbytes-*.whl', recursive=True)
    if wheels:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '-q'] + wheels, capture_output=True, text=True)
"""

C_SETUP = r'''# v21-H76 P75 (design 783faa2): the q38r reader `--rows` path (A's scoring-cell command) on 2x T4, 1,014 train rows.
import glob, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
T0 = time.time()
P = Path('/kaggle/working/p75'); P.mkdir(parents=True, exist_ok=True)
REP = dict(design='783faa2', slug='__SLUG__')
def save():
    (P / 'report.json').write_text(json.dumps(REP, indent=1, default=str))
try:
    REP['gpus'] = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout.strip().splitlines()
    SMI = subprocess.Popen(['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits', '-lms', '1000'],
                           stdout=open(P / 'smi.csv', 'w'), stderr=subprocess.DEVNULL)
except FileNotFoundError:
    REP['gpus'], SMI = [], None
print('GPUs', REP['gpus'], flush=True)
DATA = next(root for root in ('/kaggle/input/competitions/name-that-llm', '/kaggle/input/name-that-llm') if (Path(root) / 'train.csv').is_file())
tr = pd.read_csv(Path(DATA) / 'train.csv', dtype={'id': str})
probe = tr.sample(32, random_state=1); rest = tr.drop(probe.index).sample(982, random_state=2); rows = pd.concat([probe, rest])
Path('/kaggle/temp').mkdir(parents=True, exist_ok=True); ROWS = '/kaggle/temp/q38r_rows.csv'
pd.DataFrame({'id': rows.id.values, 'text': rows.text.fillna('').values}).to_csv(ROWS, index=False)
TRUTH = dict(zip(rows.id, rows.model)); PROBE_IDS = set(probe.id)
READER = sorted(glob.glob('/kaggle/input/**/q38r_reader.py', recursive=True))[0]
REP.update(rows=len(rows), n_probe=len(PROBE_IDS), reader=READER, reader_sha=hashlib.sha256(open(READER, 'rb').read()).hexdigest(),
           probe_ids_head=sorted(PROBE_IDS)[:3])
print('rows', len(rows), 'reader', READER, REP['reader_sha'][:12], flush=True); save()
'''

C_A_PIP = '''# P75a environment: A's cell 9 wheel line, byte for byte (every wheel in one pip call, output captured), in this main process.
if True:
__CELL9__
_bi = subprocess.run([sys.executable, '-c', 'import bitsandbytes as b; print(b.__version__)'], capture_output=True, text=True)
REP['a_env'] = dict(wheels=wheels, bnb_import_rc=_bi.returncode, bnb=_bi.stdout.strip(), err=_bi.stderr.strip()[-300:])
_pv = subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '-q', '--dry-run'] + wheels, capture_output=True, text=True) if wheels else None
REP['a_env']['pip_dry_rc'] = None if _pv is None else _pv.returncode; REP['a_env']['pip_dry_err'] = None if _pv is None else _pv.stderr[-600:]
print('P75a env', REP['a_env'], flush=True); save()
'''

C_FUNCS = r'''def smi_pos():
    return os.path.getsize(P / 'smi.csv') if SMI is not None else 0
def smi_peak(pos0):
    if SMI is None:
        return {}
    pk = {}
    with open(P / 'smi.csv') as f:
        f.seek(pos0)
        for line in f:
            p = [x.strip() for x in line.split(',')]
            if len(p) == 2 and p[0].isdigit() and p[1].isdigit():
                pk[int(p[0])] = max(pk.get(int(p[0]), 0), int(p[1]))
    return pk
def clean_stage():
    for d in ('/kaggle/tmp/q38r_nf4', '/kaggle/temp/q38r_base'):
        shutil.rmtree(d, ignore_errors=True)
def run_reader(tag, env=None):
    """The scoring cell's command (cell 29 of Av734q38): same argv, deadline = start + 2,400 s, timeout as there."""
    clean_stage()
    out = f'/kaggle/temp/q38r_lp_{tag}.npz'
    if os.path.exists(out):
        os.remove(out)
    t = time.time(); dead = t + 2400; pos = smi_pos()
    cmd = [sys.executable, '-u', READER, '--rows', ROWS, '--out', out, '--deadline-epoch', repr(dead), '--eos', str(248046)]
    with open(P / f'{tag}_reader.log', 'w') as lf:
        try:
            rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, timeout=max(60.0, dead - time.time() + 600)).returncode
        except subprocess.TimeoutExpired:
            rc = 'timeout'
    R = dict(rc=rc, wall_s=round(time.time() - t, 1), smi_peak_mib=smi_peak(pos))
    lines = (P / f'{tag}_reader.log').read_text(errors='replace').replace('\r', '\n').splitlines()
    R['log_tail'] = [l[-300:] for l in lines if 'Loading weights' not in l and l.strip()][-30:]
    R['bnb_error'] = any('bitsandbytes' in l.lower() and ('error' in l.lower() or 'require' in l.lower() or 'not' in l.lower()) for l in lines)
    if rc == 0 and os.path.exists(out):
        z = np.load(out, allow_pickle=False); rec = json.loads(str(z['rec'])); st = rec.get('score', {})
        ids = z['ids'].astype(str); lab = z['labels'].astype(str); sc = z['scored'].astype(bool); pred = lab[z['lp'].argmax(1)]
        truth = np.array([TRUTH[i] for i in ids]); isp = np.array([i in PROBE_IDS for i in ids])
        R.update(load_s=rec.get('load_s'), stage=rec.get('stage'), versions=rec.get('versions'), transformers_from=rec.get('transformers_from'),
                 alloc_after_load_gib=rec.get('gpu_alloc_after_load_gib'), total_s=rec.get('total_s'), score=st, rows=len(ids), scored=int(sc.sum()),
                 n32=int((isp & sc).sum()), acc32=float((pred[isp & sc] == truth[isp & sc]).mean()) if (isp & sc).any() else None,
                 acc_all_in_sample=float((pred[sc] == truth[sc]).mean()) if sc.any() else None)
        shutil.copy(out, P / f'lp_{tag}.npz')
    clean_stage()
    return R
def gates(R):
    pk = R.get('smi_peak_mib') or {}; s = (R.get('score') or {}).get('s_per_row')
    return {'1_rc0_all_scored_1014': R['rc'] == 0 and R.get('scored') == 1014,
            '2_load_s_le_600': R.get('load_s') is not None and R['load_s'] <= 600,
            '3_s_row_le_0.95': s is not None and s <= 0.95,
            '4_acc32_ge_0.90': R.get('n32') == 32 and R.get('acc32') is not None and R['acc32'] >= 0.90,
            '5_gpu_peak_le_14336MiB': bool(pk) and max(pk.values()) <= 14336}
def show(tag):
    R = REP[tag]
    print(f'P75{tag}', json.dumps({k: v for k, v in R.items() if k != 'log_tail'}, default=str), flush=True)
    print('\n'.join('   | ' + l for l in R['log_tail']), flush=True)
    print(f'P75{tag} gates', REP[f'{tag}_gates'], flush=True)
'''

C_RUN_A = '''REP['a'] = run_reader('a'); REP['a_gates'] = gates(REP['a']); save(); show('a')
'''

C_RUN_B = '''if not REP['a_gates']['1_rc0_all_scored_1014']:
    def _bnb_env():
        import glob as _qg, subprocess as _qs, sys as _qsys
__SNIPPET__
        return _qenv, _qbnb_info
    ENV_B, REP['b_bnb'] = _bnb_env()
    _bi = subprocess.run([sys.executable, '-c', 'import bitsandbytes as b; print(b.__version__, b.__file__)'], capture_output=True, text=True, env=ENV_B)
    REP['b_env'] = dict(bnb_import_rc=_bi.returncode, bnb=_bi.stdout.strip(), err=_bi.stderr.strip()[-300:]); print('P75b env', REP['b_env'], flush=True)
    REP['b'] = run_reader('b', env=ENV_B); REP['b_gates'] = gates(REP['b']); save(); show('b')
    USED = 'b'
else:
    USED = 'a'
'''

C_END = '''G = REP[f'{USED}_gates']; REP['gates_on'] = USED; REP['PASS'] = bool(all(G.values()))
A = REP['a']
REP['h37_diagnosis'] = ('reader ok with A environment' if REP['a_gates']['1_rc0_all_scored_1014'] else
                        ('reader fails in A environment: bitsandbytes' if A['bnb_error'] or REP['a_env']['bnb_import_rc'] != 0 else
                         f"reader fails in A environment: other (rc {A['rc']})"))
REP['total_s'] = round(time.time() - T0, 1)
if SMI is not None:
    SMI.terminate()
save()
print('P75 gates on', USED, G, flush=True)
print('H37 diagnosis:', REP['h37_diagnosis'], flush=True)
print(f"== H76 P75 END {'PASS' if REP['PASS'] else 'FAIL'} used={USED} == {REP['total_s']}s", flush=True)
'''


C_SKIP_A = '''# P75c (R55 re-probe): arm a is known from P75b v1 (A environment: pip ResolutionImpossible -> reader ImportError bitsandbytes); not rerun.
REP['a'] = dict(rc='not rerun (P75b: ImportError bitsandbytes)', bnb_error=True, log_tail=[]); REP['a_gates'] = {'1_rc0_all_scored_1014': False}
print('P75a not rerun (P75b result)', flush=True)
'''


def main():
    ap = __import__('argparse').ArgumentParser(); ap.add_argument('--slug', default='ntl-v21-h76-q38rp75'); ap.add_argument('--only-b', action='store_true')
    ap.add_argument('--job', default='v21_h76_p75'); ap.add_argument('--kdir', default='kernel_p75'); a = ap.parse_args()
    global SLUG; SLUG = a.slug
    ok = True
    anb = json.loads(A_NB.read_text()); assert hashlib.sha256(A_NB.read_bytes()).hexdigest() == A_SHA
    c9 = ''.join(anb['cells'][9]['source']); assert c9.count(CELL9_WHEEL) == 1, 'cell 9 wheel line moved'
    print('PASS cell 9 wheel line found byte for byte in Av734q38 (sha d0724c3e7d34)')
    tmpl = json.loads((ROOT / 'analysis_v21/H74_streamprobe/kernel_probe/ntl-v21-h74-streamprobe.ipynb').read_text())
    meta = tmpl['metadata']
    assert meta['kaggle'] == {'accelerator': 'nvidiaTeslaT4', 'isInternetEnabled': False, 'language': 'python', 'sourceType': 'notebook', 'isGpuEnabled': True}
    srcs = [('markdown', '# v21-H76 P75: q38r reader `--rows` path on 2x T4 (ours, design 783faa2)\n\nA = A\'s environment byte for byte; '
             'b = bitsandbytes for the reader env only (if a fails). Gates: rc 0 and 1,014 scored, load <= 600 s, s/row <= 0.95, 32-row accuracy >= 0.90, GPU peak <= 14 GiB.'),
            ('code', C_SETUP.replace('__SLUG__', SLUG)), ('code', C_A_PIP.replace('__CELL9__\n', CELL9_WHEEL)), ('code', C_FUNCS),
            ('code', C_SKIP_A if a.only_b else C_RUN_A), ('code', C_RUN_B.replace('__SNIPPET__\n', BNB_SNIPPET)), ('code', C_END)]
    cells = []
    for kind, s in srcs:
        c = {'cell_type': kind, 'metadata': {}, 'source': s.splitlines(keepends=True)}
        if kind == 'code':
            c.update(execution_count=None, outputs=[]); compile(s if kind == 'code' else '', 'cell', 'exec')
        cells.append(c)
    nb = dict(cells=cells, metadata=meta, nbformat=4, nbformat_minor=4)
    dst = HERE / a.kdir; dst.mkdir(exist_ok=True)
    (dst / f'{SLUG}.ipynb').write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    km = dict(id=f'blkbeansoymilk/{SLUG}', title=SLUG, code_file=f'{SLUG}.ipynb', language='python', kernel_type='notebook', is_private=True,
              enable_gpu=True, enable_tpu=False, enable_internet=False, keywords=[],
              dataset_sources=['blkbeansoymilk/ntl-v21-h37-q38r-ds', 'lightningv08/ntl-olmo2-native24-final-inference-assets', 'dhruvtibarewal/nlm-offline-wheels'],
              kernel_sources=[], competition_sources=['name-that-llm'], model_sources=[], machine_shape='NvidiaTeslaT4')
    a_meta = json.loads((ROOT / 'analysis_v21/H37_q38r/kernel_Av734q38/kernel-metadata.json').read_text())
    miss = [d for d in km['dataset_sources'] if d not in a_meta['dataset_sources']]
    print(('PASS' if not miss else 'FAIL'), 'probe inputs are all A (Av734q38) inputs', miss); ok &= not miss
    (dst / 'kernel-metadata.json').write_text(json.dumps(km, indent=2) + '\n')
    sha = hashlib.sha256((dst / f'{SLUG}.ipynb').read_bytes()).hexdigest()
    req = dict(title=('(P75c R55 다시 탐침: b 팔만, 판독기 env에 PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.8) ' if a.only_b else '') + 'v21-H76 탐침 P75 (T4x2, GPU ≤ 1.0h, 제출 없음): q38r 판독기 --rows 길(채점 셀 명령) train 1,014행 · a = A 바퀴 그대로, a 실패면 b = 판독기 env 바퀴. 문턱 ①~⑤ (design 783faa2)',
               requester_name='T1 v21-H76', requester_dispatch='ctx_9684262b74ca', kind='kaggle_kernel', job_id=a.job,
               kernel_dir=f'analysis_v21/H76_q38b/{a.kdir}', download_dir=f'out/v21/H76/kernel_out_{a.job[8:]}',
               outputs=[f'out/v21/H76/kernel_out_{a.job[8:]}/p75/report.json'], done_marker='== H76 P75 END', timeout_h=1.6)
    (HERE / 'req').mkdir(exist_ok=True); (HERE / f'req/{a.job[8:]}.json').write_text(json.dumps(req, ensure_ascii=False, indent=2) + '\n')
    sys.path.insert(0, str(ROOT / 'tools/exp_queue')); import expq
    errs = expq.validate(req, expq.Config(repo_root=str(ROOT)))[0]
    print(('PASS' if not errs else 'FAIL'), 'expq.validate', errs); ok &= not errs
    print('wrote', dst / f'{SLUG}.ipynb', 'sha', sha[:12])
    print('== MAKE P75', 'PASS' if ok else 'FAIL', '==')


if __name__ == '__main__':
    main()
