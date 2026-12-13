"""v21-H67(H29 diff_pub 복사): 공개 최신판 vs V46(Av734p20 원본) — %%writefile 모듈 + 그 밖 코드 셀 + 입력 diff. 읽기만(노트북 실행 안 함)."""
import json, re, difflib, sys, glob, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
V46 = ROOT / 'analysis_v20/H19_av734/src/0-734-qwen3-8-27b-glm-gpt-style-pairs.ipynb'
PULL = ROOT / 'out/v21/H67/pull'
OUT = ROOT / 'analysis_v21/H67_pubpart/logs'


def parse(p):
    nb = json.load(open(p)); files = {}; other = []; md = []
    for i, c in enumerate(nb['cells']):
        s = ''.join(c['source'])
        if c['cell_type'] != 'code': md.append(s); continue
        m = re.match(r'\s*%%writefile\s+(?:-a\s+)?(\S+)', s)
        if m: files[m.group(1)] = s.split('\n', 1)[1] if '\n' in s else ''
        else: other.append((i, s))
    return nb, files, other, md


def dstat(a, b):
    sm = difflib.SequenceMatcher(None, a.splitlines(), b.splitlines(), autojunk=False)
    return sum(max(i2 - i1, j2 - j1) for t, i1, i2, j1, j2 in sm.get_opcodes() if t != 'equal')


b_nb, b_f, b_o, _ = parse(V46)
b_meta = json.load(open(V46.parent / 'kernel-metadata.json'))
for d in sorted(PULL.iterdir()):
    nbs = list(d.glob('*.ipynb'))
    if not nbs: continue
    nb, f, o, md = parse(nbs[0]); meta = json.load(open(d / 'kernel-metadata.json'))
    name = d.name
    print(f'\n######## {name}  (cells {len(nb["cells"])}, writefile {len(f)}, other code {len(o)})')
    print('  md head:', (md[0][:300].replace('\n', ' | ') if md else '-'))
    for n in sorted(set(f) | set(b_f)):
        if n not in f: print(f'  {n}: only V46'); continue
        if n not in b_f: print(f'  {n}: NEW ({len(f[n].splitlines())} lines)'); continue
        if f[n] != b_f[n]: print(f'  {n}: {dstat(b_f[n], f[n])} lines changed')
    same = [n for n in set(f) & set(b_f) if f[n] == b_f[n]]
    print(f'  same modules: {len(same)}')
    oi = '\n'.join(s for _, s in o); ob = '\n'.join(s for _, s in b_o)
    print(f'  [other code] {dstat(ob, oi)} changed lines (pub {len(oi.splitlines())} / V46 {len(ob.splitlines())})')
    for key in ('dataset_sources', 'kernel_sources', 'model_sources'):
        a, b = set(b_meta.get(key, [])), set(meta.get(key, []))
        if a != b: print(f'  {key}: +{sorted(b - a)} -{sorted(a - b)}')
    with open(OUT / f'diff_{name}.diff', 'w') as w:
        for n in sorted(set(f) & set(b_f)):
            if f[n] != b_f[n]:
                w.write(f'##### {n}\n'); w.writelines(l + '\n' for l in difflib.unified_diff(b_f[n].splitlines(), f[n].splitlines(), 'V46', name, n=1, lineterm=''))
        for n in sorted(set(f) - set(b_f)):
            w.write(f'##### NEW {n}\n' + f[n] + '\n')
        w.write('##### other code cells\n')
        w.writelines(l + '\n' for l in difflib.unified_diff(ob.splitlines(), oi.splitlines(), 'V46', name, n=1, lineterm=''))
print('== DIFF PUB DONE ==')
