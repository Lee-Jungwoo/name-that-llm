# v21-H37 P0 gates on one T4 — t44 = t43 + reader keys (config / tokdir) — t43 KeyError 'reference'; was: t43 = t42 + lightningv08 assets (qwen38-27b-nf4) instead of run6a bundle (S1 08:4x; t41 env FAIL: no bitsandbytes) (machine_shape NvidiaTeslaP100 gives one T4 now, S1 07:4x) (design 덧붙임 3): env check -> 27B NF4 bundle in two 32-layer parts -> R · C · P + T (LoRA ratio).
import glob, json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path
T0 = time.time(); OUT = Path('/kaggle/working/p0_t41.json'); REC = {}
def done(tag):
    OUT.write_text(json.dumps(REC, indent=1, default=str)); print(f'== H37 T44 END {tag} == {time.time() - T0:.0f}s', flush=True); sys.exit(0)
try:
    ds = Path(sorted(glob.glob('/kaggle/input/**/q38r_split.py', recursive=True))[0]).parent
    for f in ('q38r_reader.py', 'q38r_split.py'):
        shutil.copy(ds / f, f'/kaggle/working/{f}')
    sys.path.insert(0, '/kaggle/working')
    print(subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout, flush=True)
    whl = sorted(glob.glob('/kaggle/input/**/bitsandbytes-*.whl', recursive=True))
    print('bnb wheels', whl[:3], flush=True)
    if whl:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', whl[-1]], check=False)
    try:
        import torch, transformers, bitsandbytes as bnb
        REC['env'] = dict(torch=torch.__version__, transformers=transformers.__version__, bnb=bnb.__version__, gpu=torch.cuda.get_device_name(0),
                          cap=torch.cuda.get_device_capability(0), arch=torch.cuda.get_arch_list(), gib=round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 2))
        print('env', REC['env'], flush=True)
        x = torch.randn(64, 64, device='cuda', dtype=torch.float16); float((x @ x).float().sum())
        lin = bnb.nn.Linear4bit(64, 64, compute_dtype=torch.float16, quant_type='nf4').cuda(); float(lin(x).float().sum())
        import transformers.models.qwen3_5.modeling_qwen3_5  # noqa: F401
        REC['env']['ok'] = True
    except Exception as e:
        REC['env'] = dict(REC.get('env', {}), ok=False, error=repr(e)[:500]); print('ENV FAIL', REC['env'], flush=True); done('FAIL env')
    import q38r_reader as Q, q38r_split as S
    loc = Q.locate('/kaggle/input'); REC['inputs'] = {k: str(v) for k, v in loc.items() if k not in ('shards', 'wheels')}
    parts = Path('/kaggle/temp/q38r_parts'); parts.parent.mkdir(parents=True, exist_ok=True)
    REC['free_gb_temp'] = round(shutil.disk_usage(parts.parent).free / 1e9, 1); t = time.time()
    S.make_halves(loc['shards'], loc['config'], parts); REC['make_parts_s'] = round(time.time() - t, 1)
    print('parts made', REC['make_parts_s'], 's', flush=True)
    train = sorted(glob.glob('/kaggle/input/**/train.csv', recursive=True), key=len)[0]
    rc = subprocess.run([sys.executable, '-u', '/kaggle/working/q38r_split.py', 'p0', '--halves', str(parts), '--code', str(loc['full'].parent),
                         '--train', train, '--tokenizer', str(loc['tokdir']), '--out', '/kaggle/working/p0_gates.json', '--bs', '4',
                         '--timing', '200'], timeout=3000).returncode
    REC['p0_rc'] = rc
    if rc == 0 and Path('/kaggle/working/p0_gates.json').exists():
        g = json.loads(Path('/kaggle/working/p0_gates.json').read_text()); REC.update(g)
        REC['P0_PASS'] = bool(g['RCP_PASS'] and isinstance(g['T'], dict) and g['T']['pass_'])
        print('R', json.dumps(g['R'])[:800]); print('C', g['C']['verdict'], g['C']['best_cos'], g['C']['best_min_over_refs']); print('P', g['P']); print('T', g['T'], flush=True)
        shutil.rmtree(parts, ignore_errors=True)
        done(('PASS' if REC['P0_PASS'] else 'FAIL') + f" RCP={'PASS' if g['RCP_PASS'] else 'FAIL'}")
    shutil.rmtree(parts, ignore_errors=True); done(f'FAIL p0 rc {rc}')
except SystemExit:
    raise
except Exception:
    REC['crash'] = traceback.format_exc()[-2000:]; print(REC['crash'], flush=True)
    OUT.write_text(json.dumps(REC, indent=1, default=str)); print('H37 T41 CRASH', flush=True)
