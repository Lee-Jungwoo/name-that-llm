"""v22-H5 P0-2 kernel builder (design.md 4장): the v21-H35/H58 Kimi notebook cell (nb_h35.py, same siddhant code sha, same 8 Kimi
instances, same guard, CAP_TOK 138,000 = one pass) over train rows NOT read by H35 or H58 (1,531 rows), RandomState(55) order.
The kernel keeps the order and cuts at 138k Kimi tokens (about 900 rows ~ 1,015 test rows at 136 positions a row). Labels are not sent.

    .venv/bin/python analysis_v22/H5_engine/make_h5k.py
"""
import base64, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
H35 = ROOT / 'analysis_v21/H35_kimi'
H58 = ROOT / 'analysis_v21/H58_kagglefill'
KD = HERE / 'kernel_kimi3'
NAME = 'ntl-v22-h5-kimi3'
SLUG = f'blkbeansoymilk/{NAME}'
SIDD = ROOT / 'out/v21/H35/ext/sidd_code'
FILES = ('kimi_reader.py', 'kimi_stage.py', 'kimi_prefix.txt')
GUARD_S, BUDGET_S, SEED = 4500, 4200, 55


def order():
    tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv', dtype={'id': str})
    old = set(json.load(open(H35 / 'ids.json'))['ids']) | set(json.load(open(H58 / 'ids_kimi2.json'))['ids'])
    assert len(old) == 1168
    free = np.array([i for i in tr.id if i not in old])
    ids = [str(x) for x in np.random.RandomState(SEED).permutation(free)]
    assert len(ids) == len(set(ids)) == len(tr) - 1168
    return ids


def main():
    ids = order()
    sha = {f: hashlib.sha256((SIDD / f).read_bytes()).hexdigest() for f in FILES}
    src = (H35 / 'nb_h35.py').read_text()
    src = (src.replace('@@GUARD_S@@', str(GUARD_S)).replace('@@BUDGET_S@@', str(BUDGET_S))
           .replace('@@IDS_B64@@', base64.b64encode(json.dumps(ids).encode()).decode()).replace('@@SHA_JSON@@', json.dumps(sha))
           .replace("/kaggle/working/h35", "/kaggle/working/h5k").replace("/kaggle/temp/h35", "/kaggle/temp/h5k")
           .replace('== H35 P0 DONE', '== H5K P0-2 DONE').replace('H35 P0 FAIL', 'H5K P0-2 FAIL')
           .replace("# v21-H35 P0 notebook", "# v22-H5 P0-2 (H35/H58 Kimi kernel, other train rows, one 138k-token pass) notebook"))
    assert '@@' not in src and 'H35 P0 DONE' not in src
    nb = {'cells': [{'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': src.splitlines(True)}],
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                       'language_info': {'name': 'python'},
                       'kaggle': {'accelerator': 'nvidiaTeslaT4', 'isInternetEnabled': False, 'language': 'python', 'sourceType': 'notebook', 'isGpuEnabled': True}},
          'nbformat': 4, 'nbformat_minor': 4}
    KD.mkdir(exist_ok=True)
    (KD / f'{NAME}.ipynb').write_text(json.dumps(nb, indent=1))
    meta = json.loads((H58 / 'kernel_kimi2/kernel-metadata.json').read_text())
    meta.update(id=SLUG, title=NAME, code_file=f'{NAME}.ipynb')
    (KD / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    (HERE / 'ids_kimi3.json').write_text(json.dumps({'ids': ids, 'seed': SEED}))
    print(f'{KD.name} written: {len(ids)} ids (kernel cuts at 138k tokens), sha {[(k, v[:12]) for k, v in sha.items()]}, models {len(meta["model_sources"])}')


if __name__ == '__main__':
    main()
