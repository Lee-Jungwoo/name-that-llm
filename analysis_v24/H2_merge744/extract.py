"""v24-H2: extract %%writefile modules + non-writefile code from pulled public notebooks; module-level same/diff table."""
import json, sys, hashlib, os, glob
AP = 'out/v22/autopilot'
OUT = 'analysis_v24/H2_merge744/mods'
VERS = {
 'den42': 'dennis6886__name-that-llm-glm-review-and-sibling-odds_v42',
 'aik40': 'aikhmelnytskyy__0-744-qwen27b-kimi-paired-atlas-tiebreak-lora24-cl_v40',
 'aik38': 'aikhmelnytskyy__0-744-qwen27b-kimi-paired-atlas-tiebreak-lora24-cl_v38',
 'evg47': 'evgendvorkin__name-that-llm-deep-forensic-eda-with-analogie_v47',
 'evg46': 'evgendvorkin__name-that-llm-deep-forensic-eda-with-analogie_v46',
 'are47': 'areebbb__0-743-every-model-leaves-a-fingerprint_v47',
 'are46': 'areebbb__0-743-every-model-leaves-a-fingerprint_v46',
 'miz21': 'mizeroluckygall__name-that-llm-atlas-0-44-on-the-0-743-pipeline_v21',
 'miz20': 'mizeroluckygall__name-that-llm-atlas-0-44-on-the-0-743-pipeline_v20',
 'kis1': 'kishor1123__name-that-llm-v14-kimi-and-paired-atlas_v1',
 'ban11': 'banany338__name-that-llm-0-738-explained-readers-glm-kimi_v11',
 'ban7': 'banany338__name-that-llm-0-743-small-experiments-explained_v7',
 'kal5': 'kalidenaiarys__dual-family-prompt-matching-kimi-atlas_v5',
 'kal7': 'kalidenaiarys__dual-family-prompt-matching-kimi-atlas_v7',
 'lig65': 'lightningv08__0-743-qwen3-8-27b-kimi-paired-atlas_v65',
 'kir35': 'kirilltym__glm-kimi-atlas-which-vote-changed-the-score_v35',
}
def load(d):
    p = glob.glob(f'{AP}/{d}/pull/*.ipynb')
    if not p: p = [x for x in glob.glob(f'{AP}/{d}/*.ipynb')]
    nb = json.load(open(p[0]))
    mods, rest = {}, []
    for i, c in enumerate(nb['cells']):
        if c['cell_type'] != 'code': continue
        s = ''.join(c['source']) if isinstance(c['source'], list) else c['source']
        if s.startswith('%%writefile'):
            first, _, body = s.partition('\n')
            name = os.path.basename(first.split()[-1])
            mods[name] = body
        else:
            rest.append(s)
    return mods, rest
if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    allm = {}
    for k, d in VERS.items():
        m, r = load(d)
        allm[k] = m
        os.makedirs(f'{OUT}/{k}', exist_ok=True)
        for n, b in m.items(): open(f'{OUT}/{k}/{n}', 'w').write(b)
        open(f'{OUT}/{k}/_cells.py', 'w').write('\n# ---- cell ----\n'.join(r))
    h = lambda s: hashlib.sha1(s.encode()).hexdigest()[:8]
    names = sorted(set().union(*[set(m) for m in allm.values()]))
    keys = list(VERS)
    print('module'.ljust(26), ' '.join(k.rjust(8) for k in keys))
    for n in names:
        print(n.ljust(26), ' '.join((h(allm[k][n]) if n in allm[k] else '-').rjust(8) for k in keys))
    for base in ['ban7', 'kal5', 'lig65', 'den42']:
        print('vs', base, {k: sum(1 for n in allm[k] if allm[base].get(n) == allm[k][n]) for k in keys}, 'of', {k: len(allm[k]) for k in keys})
