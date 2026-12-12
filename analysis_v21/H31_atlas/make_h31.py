#!/usr/bin/env python3
"""v21-H31 P0 kernel builder: ATLAS (josephadamski91/ntl-atlas-qwen3-8b-v1) R75 probe + timing + standalone BA.

Rows (fixed here, RandomState(0)):
  E = 180 Open Pool v20 rows (10 per label), outside ATLAS training (adapter saw only the official 2,699 rows).
  T = 180 official train rows (10 per label) = in-sample reference only.
The kernel writes pipe.py and atlas_infer.py with the exact bytes of Av734p20 cells 12 and 14, then
  (1) R75: unpatched atlas_infer.Scorer on the bundle (expected KeyError('config') -> 'ATLAS SKIPPED' in A),
  (2) patched Scorer (cfg = meta.get('config') or meta['training_config']), full 18-source run on E+T (A defaults bs 4, chunk 3, workers 2),
  (3) lite top-6 run_candidates on E (timing + mean_lp code-match vs the full run).
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SRC = ROOT / 'analysis_v20/H19_av734/kernel_Av734p20/ntl-v20-h19-av734p20.ipynb'
POOL = ROOT / 'out/v20/T/pool20/ntl_open_pool.parquet'
TRAIN = ROOT / 'data/name-that-llm/train.csv'
SLUG = sys.argv[1] if len(sys.argv) > 1 else 'ntl-v21-h31-atlasp0'
KDIR = HERE / ('kernel_' + SLUG.replace('ntl-v21-h31-', ''))
PER = 10


def pick_rows():
    pool = pd.read_parquet(POOL)
    assert len(pool) == 245586
    tr = pd.read_csv(TRAIN)
    labels = sorted(tr.model.unique())
    assert len(labels) == 18
    lo, hi = np.percentile(tr.text.str.split().str.len(), [5, 95])
    ok = (~pool.flag_kb_proxy_after_ruling) & (~pool.flag_train_prompt_regen) & (~pool.flag_near_train_prompt) \
        & (pool.max_cos_train.fillna(1.0) < 0.3) & (~pool.source_dataset.fillna('').str.contains('ystsuji')) \
        & pool.n_words.between(lo, hi) & pool.model.isin(labels) & (pool.text.fillna('').str.len() > 0) \
        & (~pool.text.isin(set(tr.text)))
    cand = pool[ok]
    rs = np.random.RandomState(0)
    E = []
    for lab in labels:
        c = cand[cand.model == lab].drop_duplicates('prompt_group')
        E.append(c.iloc[rs.permutation(len(c))[:PER]])
    E = pd.concat(E)
    T = []
    for lab in labels:
        c = tr[tr.model == lab]
        T.append(c.iloc[rs.permutation(len(c))[:PER]])
    T = pd.concat(T)
    return E, T, labels, dict(pool_ok=int(ok.sum()), words_lo=float(lo), words_hi=float(hi))


def cell(src):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': src.splitlines(True)}


MAIN = r'''
# v21-H31 P0: ATLAS bundle R75 probe, timing on T4x2, standalone 18-way readout on 180 pool rows (outside ATLAS training) + 180 train rows (in-sample)
import glob, json, os, re, sys, time, traceback
import numpy as np, pandas as pd, torch
T0 = time.time()
def log(*x): print(f'[{time.time()-T0:7.0f}s]', *x, flush=True)
sys.path.insert(0, os.getcwd())
E_IDS = __E_IDS__
T_IDS = __T_IDS__
try:
    DATA = next(r for r in ('/kaggle/input/competitions/name-that-llm', '/kaggle/input/name-that-llm') if os.path.exists(os.path.join(r, 'train.csv')))
    B8 = os.path.dirname(next(p for p in glob.glob('/kaggle/input/**/config.json', recursive=True) if '/qwen-3/' in p and '/8b-base/' in p))
    ATL = os.path.dirname(next(iter(glob.glob('/kaggle/input/**/atlas_bundle.json', recursive=True))))
    POOLF = next(iter(glob.glob('/kaggle/input/**/ntl_open_pool.parquet', recursive=True)))
    log('paths', DATA, B8, ATL, POOLF, 'gpus', torch.cuda.device_count())
    meta = json.load(open(os.path.join(ATL, 'atlas_bundle.json')))
    log('R76 bundle keys', sorted(meta), '| files', sorted(os.listdir(ATL)))
    log('R76 head files: atlas_head.json', os.path.exists(os.path.join(ATL, 'atlas_head.json')), '| atlas_head_meanlp.json', os.path.exists(os.path.join(ATL, 'atlas_head_meanlp.json')))
    import hashlib
    h = hashlib.sha256()
    with open(os.path.join(ATL, 'adapters.safetensors'), 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    log('R76 adapters sha256', h.hexdigest(), 'match', h.hexdigest() == meta['files']['adapters.safetensors'])
    # (1) R75: the attached bundle under the unpatched Av734p20 code (what --atlas_mode would hit)
    import atlas_infer
    try:
        atlas_infer.Scorer(B8, ATL, log=log)
        log('R75 unpatched Scorer: LOADED (switch alone would run)')
    except Exception as e:
        log('R75 unpatched Scorer: ' + repr(e) + ' -> infer.py logs ATLAS SKIPPED, rows changed 0')
    torch.cuda.empty_cache()
    # (2) patched copy: one key fallback only
    src = open('atlas_infer.py').read()
    assert src.count("cfg = meta['config']") == 1
    open('atlas_infer_h31.py', 'w').write(src.replace("cfg = meta['config']", "cfg = meta.get('config') or meta['training_config']"))
    import atlas_infer_h31 as AI
    pool = pd.read_parquet(POOLF, columns=['id', 'text', 'model'])
    assert len(pool) == 245586
    pool = pool.set_index('id').loc[E_IDS].reset_index()
    tr = pd.read_csv(os.path.join(DATA, 'train.csv')).set_index('id').loc[T_IDS].reset_index()
    texts = list(pool.text) + list(tr.text)
    labs = list(pool.model) + list(tr.model)
    split = np.array([0] * len(pool) + [1] * len(tr))
    t1 = time.time()
    sc = AI.Scorer(B8, ATL, log=log)
    t_load = time.time() - t1
    y = np.array([sc.labels.index(l) for l in labs])
    enc = sc.encode(texts)
    ntok = np.array([len(e) for e in enc])
    log('loaded in', round(t_load), 's; max_len', sc.max_len, '; tokens mean', ntok.mean().round(1), 'p95', np.percentile(ntok, 95))
    t1 = time.time()
    out, done = sc.run(enc, np.arange(len(enc)), deadline=T0 + 50 * 60, batch=4, chunk=3, workers=2)
    t_full = time.time() - t1
    log('FULL18', int(done.sum()), '/', len(enc), 'rows in', round(t_full), 's')
    Ei = np.where(split == 0)[0]
    cand = np.argsort(-out[Ei, :, 0], 1)[:, :6]
    t1 = time.time()
    lite_lp, ldone = sc.run_candidates([enc[i] for i in Ei], cand, T0 + 62 * 60, workers=2)
    t_lite = time.time() - t1
    log('LITE6', int(ldone.sum()), '/', len(Ei), 'rows in', round(t_lite), 's')
    ok = done[Ei] & ldone
    full_at = np.take_along_axis(out[Ei, :, 0], cand, 1)
    dmax = float(np.abs(lite_lp[ok] - full_at[ok]).max()) if ok.any() else float('nan')
    log('code match lite vs full mean_lp max|d|', dmax)
    sc.close()
    os.makedirs('h31', exist_ok=True)
    np.savez('h31/atlas_p0.npz', ids=np.array(list(pool.id) + list(tr.id)).astype('U'), split=split, y=y, labels=np.array(sc.labels),
             out=out, done=done, ntok=ntok, cand=cand, lite_lp=lite_lp, lite_done=ldone)
    summ = dict(t_load=t_load, t_full=t_full, t_lite=t_lite, n_full=int(done.sum()), n_lite=int(ldone.sum()), rows=len(enc),
                tok_full=int(ntok[done].sum()), tok_lite=int(ntok[Ei][ldone].sum()), lite_vs_full_maxabs=dmax,
                gpu=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], torch=torch.__version__,
                transformers=__import__('transformers').__version__, wall=time.time() - T0)
    json.dump(summ, open('h31/h31_summary.json', 'w'), indent=1)
    log('summary', summ)
    print('== H31 P0 DONE ==', flush=True)
except Exception:
    traceback.print_exc()
    print('H31 P0 FAIL', flush=True)
'''


def main():
    E, T, labels, info = pick_rows()
    nb = json.load(open(SRC))
    c12 = ''.join(nb['cells'][12]['source'])
    c14 = ''.join(nb['cells'][14]['source'])
    assert c12.startswith('%%writefile pipe.py') and c14.startswith('%%writefile atlas_infer.py')
    main_src = MAIN.replace('__E_IDS__', json.dumps(list(E.id.astype(str)))).replace('__T_IDS__', json.dumps(list(T.id.astype(str))))
    out = {'cells': [cell(c12), cell(c14), cell(main_src.lstrip())],
           'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                        'language_info': {'name': 'python', 'pygments_lexer': 'ipython3'},
                        'kaggle': {'accelerator': 'nvidiaTeslaT4', 'isInternetEnabled': False, 'language': 'python',
                                   'sourceType': 'notebook', 'isGpuEnabled': True}},
           'nbformat': 4, 'nbformat_minor': 4}
    KDIR.mkdir(exist_ok=True)
    fn = KDIR / f'{SLUG}.ipynb'
    fn.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    km = {'id': f'blkbeansoymilk/{SLUG}', 'title': SLUG, 'code_file': fn.name, 'language': 'python', 'kernel_type': 'notebook',
          'is_private': True, 'enable_gpu': True, 'enable_tpu': False, 'enable_internet': False, 'keywords': [],
          'dataset_sources': ['josephadamski91/ntl-atlas-qwen3-8b-v1', 'blkbeansoymilk/ntl-open-pool-v20'],
          'kernel_sources': [], 'competition_sources': ['name-that-llm'],
          'model_sources': ['qwen-lm/qwen-3/Transformers/8b-base/1'], 'machine_shape': 'NvidiaTeslaT4'}
    (KDIR / 'kernel-metadata.json').write_text(json.dumps(km, indent=2))
    rec = dict(slug=SLUG, nb_sha256=hashlib.sha256(fn.read_bytes()).hexdigest(),
               pipe_sha256=hashlib.sha256(c12.encode()).hexdigest(), atlas_infer_sha256=hashlib.sha256(c14.encode()).hexdigest(),
               E_ids=list(E.id.astype(str)), T_ids=list(T.id.astype(str)),
               E_sources=E.source_dataset.value_counts().to_dict(), E_words=E.n_words.describe().round(1).to_dict(), **info)
    (HERE / 'logs').mkdir(exist_ok=True)
    (HERE / 'logs' / f'make_{SLUG}.json').write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in rec.items() if not k.endswith('_ids')}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
