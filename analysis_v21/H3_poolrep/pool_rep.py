"""v21-H3 Pool 단계 재현기 (design.md 2장).

(b) static: 사본 노트북에서 pool 의존 출력이 블렌드에 닿는 길을 기계로 뽑는다.
(a) cell9 <ver> <pool.parquet>: 셀 9의 pool 블록을 글자 그대로 떼어 돌리고 벽시계 · 최대 RSS를 잰다.
"""
import hashlib
import json
import re
import sys
import time

NB = 'analysis_v20/H19_av734/kernel_Av734p20/ntl-v20-h19-av734p20.ipynb'
NB_H9 = 'analysis_v19/H9_av22/kernel_Av22c/ntl-v19-h9-av22c.ipynb'
OUT = 'out/v21/H3'


def cells(path):
    return [''.join(c['source']) for c in json.load(open(path))['cells']]


def pool_block(src):
    s = [c for c in src if "open_pool = pd.read_parquet(first('/kaggle/input/**/ntl_open_pool.parquet'" in c]
    assert len(s) == 1
    lines = s[0].split('\n')
    i = next(k for k, l in enumerate(lines) if 'open_pool = pd.read_parquet(' in l)
    j = next(k for k, l in enumerate(lines) if 'del open_pool, extra' in l)
    return '\n'.join(l[4:] for l in lines[i:j + 1])  # 'if not FAST_COMMIT:' 들여쓰기 4칸 벗김


def static(path):
    src = cells(path)
    rep = {'notebook': path, 'n_cells': len(src)}
    defcell = next(i for i, c in enumerate(src) if "POOL = '/kaggle/working/open_pool.parquet'" in c)
    rep['pool_def_cell'] = defcell
    refs = []
    for i, c in enumerate(src):
        if i == defcell:
            continue
        written = c.startswith('%%writefile')
        for n, l in enumerate(c.split('\n')):
            for pat in [r'\bPOOL\b', r'(?<![\w\[])EXTRA\b(?!_)', r'open_pool\.parquet', r'extra_matched\.parquet', r'NTL_POOL', r'comp_stack\.py']:
                if re.search(pat, l):
                    refs.append({'cell': i, 'line': n, 'writefile': c.split('\n')[0] if written else '', 'pat': pat, 'text': l.strip()[:160]})
    rep['refs_outside_def_cell'] = refs
    run = next(i for i, c in enumerate(src) if "[sys.executable, 'infer.py'" in c)
    rc = src[run]
    rep['infer_call_cell'] = run
    arg = lambda k: (re.search(r"'%s',\s*'([^']*)'" % re.escape(k), rc) or [None, None])[1]
    rep['infer_args'] = {k: arg(k) for k in ['--tfidf_w', '--distort_w', '--svc_w', '--comp_w', '--prefit_core']}
    rep['infer_args']['--pool_passed'] = "'--pool'" in rc
    rep['infer_args']['--extra_passed'] = "'--extra'" in rc
    rep['infer_args']['--prefit_core'] = 'PREFIT' if "'--prefit_core', PREFIT" in rc else None
    m = [re.search(r'COMP_SEC\s*=\s*([0-9.]+)', c) for c in src]
    rep['COMP_SEC'] = [float(x[1]) for x in m if x]
    rep['comp_stack_executed'] = any('comp_stack.py' in c and not c.startswith('%%writefile comp_stack.py') for c in src)
    prov = re.search(r"provenance\['pool_rows'\] == (\d+) and provenance\['dataset_version'\] == (\d+)", '\n'.join(src))
    rep['prefit_core_pool'] = {'pool_rows': int(prov[1]), 'dataset_version': int(prov[2])} if prov else None
    a = rep['infer_args']
    consumers = []
    if a['--pool_passed'] and float(a['--svc_w'] or 0) > 0:
        consumers.append('infer.svc4(--pool)')
    if a['--extra_passed'] and any(float(a[k] or 0) > 0 for k in ['--tfidf_w', '--svc_w', '--distort_w']):
        consumers.append('infer.tfidf/svc4/distort(--extra)')
    if rep['comp_stack_executed'] and max(rep['COMP_SEC'] or [0]) > 0 and float(a['--comp_w'] or 0) > 0:
        consumers.append('comp_stack')
    live = [r for r in refs if not r['writefile'] and r['pat'] in (r'\bPOOL\b', r'(?<![\w\[])EXTRA\b(?!_)')]
    if live:
        consumers.append('notebook-cell refs: %s' % sorted({r['cell'] for r in live}))
    rep['blend_reaching_pool_outputs'] = consumers
    return rep, src


def cell9(ver, pool_path):
    import resource
    import numpy as np  # noqa: F401  (블록이 씀)
    import pandas as pd  # noqa: F401
    import glob as _glob
    src = cells(NB)
    block = pool_block(src)
    work = f'{OUT}/rep_{ver}'
    import os
    os.makedirs(work, exist_ok=True)
    block = block.replace('/kaggle/working/', work + '/')
    files = {'/kaggle/input/**/ntl_open_pool.parquet': pool_path,
             '/kaggle/input/**/nlm_matched_clean.parquet': 'data/nlm-matched-clean/nlm_matched_clean.parquet'}

    def first(pattern):
        return files[pattern]
    g = {'first': first, 'np': np, 'pd': pd, 'glob': _glob}
    r0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t0 = time.time()
    exec(compile(block, 'cell9_pool_block', 'exec'), g)
    wall = time.time() - t0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out = {'ver': ver, 'pool_file': pool_path, 'wall_s': round(wall, 2), 'peak_rss_gb': round(peak / 2**20, 3),
           'rss_before_gb': round(r0 / 2**20, 3)}
    for k in ['open_pool', 'extra_matched']:
        p = f'{work}/{k}.parquet'
        d = pd.read_parquet(p)
        out[k] = {'rows': len(d), 'sha256': hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16],
                  'by_model_top': d.model.value_counts().head(6).to_dict()}
    out['block_sha256'] = hashlib.sha256(pool_block(src).encode()).hexdigest()[:16]
    print(json.dumps(out, ensure_ascii=False))
    json.dump(out, open(f'{OUT}/cell9_{ver}.json', 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    if sys.argv[1] == 'static':
        allrep = {}
        for p in [NB, NB_H9]:
            rep, _ = static(p)
            allrep[p] = rep
            print(json.dumps({k: v for k, v in rep.items() if k != 'refs_outside_def_cell'}, ensure_ascii=False))
            for r in rep['refs_outside_def_cell']:
                print('  ref', r['cell'], r['line'], r['writefile'][:30], '|', r['text'][:110])
        json.dump(allrep, open(f'{OUT}/static.json', 'w'), ensure_ascii=False, indent=1)
        print('STATIC DONE')
    else:
        cell9(sys.argv[2], sys.argv[3])
