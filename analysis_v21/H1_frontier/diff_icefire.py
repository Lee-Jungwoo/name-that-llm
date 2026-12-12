"""v21-H1 (a): IceFire v4 vs V46 (H19 src) / V51 (H21 src) — %%writefile modules + other code cells + inputs. Read only."""
import json, re, difflib, sys
R = '../../'
NB = {
 'icefire': 'src_icefire-v4-ember-glm-0-55-class-lm-0-6/icefire-v4-ember-glm-0-55-class-lm-0-6.ipynb',
 'V46': R + 'analysis_v20/H19_av734/src/0-734-qwen3-8-27b-glm-gpt-style-pairs.ipynb',
 'V51': R + 'analysis_v20/H21_av734b/src/0-734-qwen3-8-27b-glm-gpt-style-pairs.ipynb',
}
META = {
 'icefire': 'src_icefire-v4-ember-glm-0-55-class-lm-0-6/kernel-metadata.json',
 'V46': R + 'analysis_v20/H19_av734/src/kernel-metadata.json',
 'V51': R + 'analysis_v20/H21_av734b/src/kernel-metadata.json',
}
def parse(p):
    nb = json.load(open(p)); files = {}; other = []
    for i, c in enumerate(nb['cells']):
        if c['cell_type'] != 'code': continue
        s = ''.join(c['source'])
        m = re.match(r'\s*%%writefile\s+(\S+)', s)
        if m: files[m.group(1)] = s.split('\n', 1)[1] if '\n' in s else ''
        else: other.append((i, s))
    return nb, files, other
P = {k: parse(v) for k, v in NB.items()}
for k, (nb, f, o) in P.items():
    print(f'{k}: cells {len(nb["cells"])}, writefile {len(f)}, other code {len(o)}')
def dstat(a, b):
    sm = difflib.SequenceMatcher(None, a.splitlines(), b.splitlines(), autojunk=False)
    ch = sum(max(i2 - i1, j2 - j1) for t, i1, i2, j1, j2 in sm.get_opcodes() if t != 'equal')
    return ch
for base in ('V46', 'V51'):
    print(f'\n== modules: icefire vs {base} (changed lines; 0 = byte same) ==')
    fi, fb = P['icefire'][1], P[base][1]
    for name in sorted(set(fi) | set(fb)):
        if name not in fi: print(f'  {name}: only {base}'); continue
        if name not in fb: print(f'  {name}: only icefire ({len(fi[name].splitlines())} lines)'); continue
        print(f'  {name}: {"same" if fi[name]==fb[name] else str(dstat(fb[name], fi[name]))+" lines"}')
    oi = '\n'.join(s for _, s in P['icefire'][2]); ob = '\n'.join(s for _, s in P[base][2])
    print(f'  [other code cells joined] {dstat(ob, oi)} changed lines (icefire {len(oi.splitlines())} / {base} {len(ob.splitlines())})')
# show detailed diffs vs V46 for modules that differ (short) and other cells
out = open('logs/icefire_vs_V46.diff', 'w')
for base in ('V46', 'V51'):
    fi, fb = P['icefire'][1], P[base][1]
    for name in sorted(set(fi) & set(fb)):
        if fi[name] != fb[name]:
            out.write(f'##### {name} ({base} -> icefire)\n')
            out.writelines(l + '\n' for l in difflib.unified_diff(fb[name].splitlines(), fi[name].splitlines(), base, 'icefire', n=1, lineterm=''))
    oi = '\n'.join(s for _, s in P['icefire'][2]).splitlines(); ob = '\n'.join(s for _, s in P[base][2]).splitlines()
    out.write(f'##### other code cells ({base} -> icefire)\n')
    out.writelines(l + '\n' for l in difflib.unified_diff(ob, oi, base, 'icefire', n=1, lineterm=''))
out.close()
print('\n== inputs ==')
M = {k: json.load(open(v)) for k, v in META.items()}
for key in ('dataset_sources', 'kernel_sources', 'model_sources'):
    for base in ('V46', 'V51'):
        a, b = set(M[base].get(key, [])), set(M['icefire'].get(key, []))
        print(f'  {key} icefire vs {base}: +{sorted(b-a)}  -{sorted(a-b)}  (n icefire {len(b)}, {base} {len(a)})')
print('  docker_image icefire', M['icefire'].get('docker_image'), '| machine', M['icefire'].get('machine_shape'))
print('== DIFF ICEFIRE DONE ==')
