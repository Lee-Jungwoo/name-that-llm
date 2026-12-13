"""v21-H55 R80 CPU dry-run (no torch on the server): for each member, every LoRA key of the 5 fold adapters must map to a base weight
that AutoModel loads with keep layers (same name rule as probe_l24.py), meta cfg equal across folds, heads.pt archive present, sha list complete.
Base weight names come from the HF index files (Qwen/Qwen3-8B-Base, zai-org/GLM-4-9B-0414 rev 645b8482).

    .venv/bin/python -I analysis_v21/H55_foldoof/dryrun_h55.py > analysis_v21/H55_foldoof/logs/dryrun_h55.log
"""
import json, re, struct, zipfile, urllib.request, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; IN = ROOT / 'out/v21/H55/pc_in'
BASES = {'q8v7': 'https://huggingface.co/Qwen/Qwen3-8B-Base/resolve/main/model.safetensors.index.json',
         'glm9v3': 'https://huggingface.co/zai-org/GLM-4-9B-0414/resolve/645b8482494e31b6b752272bf7f7f273ef0f3caf/model.safetensors.index.json'}
ok_all = True
for m, url in BASES.items():
    wm = json.load(urllib.request.urlopen(url, timeout=60))['weight_map']
    mods = {k[:-len('.weight')].replace('model.', '', 1) for k in wm if k.endswith('.weight')}     # AutoModel (base) module names
    cfg0 = None; n_keys = []; miss = []; beyond = 0
    for k in range(5):
        d = IN / f'{m}_f{k}'
        cfg = json.load(open(d / 'meta.json'))['cfg']; cfg0 = cfg0 or cfg; assert cfg == cfg0, (m, k)
        b = open(d / 'adapter_model.safetensors', 'rb'); n = struct.unpack('<Q', b.read(8))[0]; h = json.loads(b.read(n)); h.pop('__metadata__', None)
        a = [x for x in h if '.lora_A.' in x]; n_keys.append(len(a))
        for x in a:
            name = x.replace('base_model.model.', '', 1).split('.lora_A.')[0]
            if name.startswith('model.') and name not in mods: name = name[6:]
            li = re.search(r'layers\.(\d+)\.', name)
            if li and int(li.group(1)) >= cfg['keep']: beyond += 1; continue
            if name not in mods: miss.append(name)
            assert x.replace('.lora_A.', '.lora_B.') in h
        zn = zipfile.ZipFile(d / 'heads.pt').namelist(); assert any(z.endswith('data.pkl') for z in zn), (m, k)
    sha = (IN / f'SHA256SUMS_{m}').read_text().split('\n'); n_sha = sum(1 for s in sha if s.strip())
    n_layers_base = 1 + max(int(re.search(r'layers\.(\d+)\.', x).group(1)) for x in mods if 'layers.' in x)
    ok = not miss and n_sha == 20 and cfg0['keep'] <= n_layers_base and max(cfg0['layers']) <= cfg0['keep']
    ok_all &= ok
    print(m, 'cfg', cfg0, '| lora A keys per fold', n_keys, '| missing modules', len(miss), miss[:3], '| keys beyond keep', beyond,
          '| base layers', n_layers_base, '| sha lines', n_sha, '| OK' if ok else '| FAIL')
print('== H55 DRYRUN', 'PASS' if ok_all else 'FAIL'); sys.exit(0 if ok_all else 1)
