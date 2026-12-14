"""v22-H7 R80 C2 (design 3장): run the built notebook cell on a fake /kaggle tree.

Tree: three part folders of a tiny random qwen3_5_moe_text store with 25 layers (L0-7 / L8-16 / L17-24, the real part split), the
real Qwen tokenizer.json in p1 (vocab 248,320), the real train.csv. Devices: two CPU 'devices'. NTL_MAX_ROWS limits the rows read.
Pass: the notebook reaches '== H7 DONE' with pooled L06/L12/L18/L20 for every row read.

    out/venv_torch/venv/bin/python analysis_v22/H7_qwen24t/dryrun_h7.py | tee analysis_v22/H7_qwen24t/logs/dryrun_h7.log
"""
import json, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path.insert(0, str(HERE))
import check_c1 as C  # noqa: E402

SCR = C.SCR / 'dry7'
TOK = C.SCR / 'meta/tokenizer.json'


def main():
    if SCR.exists():
        shutil.rmtree(SCR)
    cfg = C.tiny_cfg(248320); cfg['num_hidden_layers'] = 25
    cfg['layer_types'] = ['full_attention' if (i + 1) % 4 == 0 else 'linear_attention' for i in range(25)]
    orig = C.tiny_cfg
    C.tiny_cfg = lambda v: cfg
    c, m, st = C.build(248320)
    C.tiny_cfg = orig
    store = SCR / 'input/ntl-qwen24t-q2-store/pytorch'
    roots = C.write_store(store / 'tmp', c, m, st, parts=(tuple(range(0, 8)), tuple(range(8, 17)), tuple(range(17, 25))),
                          extra={'tokenizer.json': TOK})
    for k, r in enumerate(roots):
        dst = store / f'q2-g64-p{k + 1}/1'; dst.parent.mkdir(parents=True, exist_ok=True); shutil.move(r, dst)
    shutil.rmtree(store / 'tmp')
    comp = SCR / 'input/competitions/name-that-llm'; comp.mkdir(parents=True)
    shutil.copy(ROOT / 'data/name-that-llm/train.csv', comp / 'train.csv')
    if os.environ.get('H7_DRY_SRC'):                 # 1-T4 script kernel (design 8장)
        code = (HERE / os.environ['H7_DRY_SRC']).read_text()
    else:
        nb = json.loads((HERE / 'kernel_h7/ntl-v22-h7-qwen24t.ipynb').read_text()); code = ''.join(nb['cells'][0]['source'])
    (SCR / 'cell.py').write_text(code)
    env = dict(os.environ, NTL_KAGGLE_ROOT=str(SCR), NTL_DRYRUN='1', NTL_MAX_ROWS=os.environ.get('NTL_MAX_ROWS', '160'), OMP_NUM_THREADS='1')
    p = subprocess.run([sys.executable, str(SCR / 'cell.py')], env=env, capture_output=True, text=True, timeout=1200)
    print(p.stdout[-6000:]); print(p.stderr[-3000:])
    out = SCR / 'working/h7'
    print((out / 'reader_0.log').read_text()[-3000:] if (out / 'reader_0.log').exists() else 'no reader log')
    ok = '== H7 DONE' in p.stdout
    if ok:
        z = np.load(out / 'pooled.npz'); ok = sorted(k for k in z.files if k.startswith('L')) == ['L06', 'L12', 'L18', 'L20'] \
            and all(np.isfinite(z[k].astype(np.float32)).all() for k in ('L06', 'L12', 'L18', 'L20'))
        rep = json.loads((out / 'report_0.json').read_text())
        print('report: done_upto', rep['done_upto'], 'rows', rep['rows'], 'tokens', rep['tokens'], 'layers', len(rep['layers']),
              'read_s L0', rep['layers'][0]['read_s'], 'T_pass', rep['T_pass'])
        ok = ok and rep['done_upto'] == 20 and len(rep['layers']) == 21
    print('C2', 'PASS' if ok else 'FAIL')


if __name__ == '__main__':
    main()
